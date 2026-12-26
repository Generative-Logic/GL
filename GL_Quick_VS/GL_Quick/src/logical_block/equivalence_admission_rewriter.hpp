/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/statement_registry_operations.hpp"
#include "../memory.hpp"
#include "../memory_infra/replacement_key_index.hpp"
#include "../memory_infra/witness_names.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/watch_processor.hpp"
#include <algorithm>
#include <cstring>
namespace gl {
class RejectedSourceReplay;
namespace tests { struct EquivalenceAdmissionRewriterFixture; }
/// @brief Equivalence Admission Rewriter operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class EquivalenceAdmissionRewriter {
friend struct tests::EquivalenceAdmissionRewriterFixture;
public:
/// @brief Bind inputs for equivalence admission rewriter.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param rejectedSources Borrowed RejectedSourceMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
EquivalenceAdmissionRewriter(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const ProverParameters& parameters, RejectedSourceMemory& rejectedSources, CaseLedger& caseLedger, ProofHistory& proofHistory, RejectedSourceReplay& rejectedSourceReplay, WatchProcessor& watchProcessor) : canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), parameters(parameters), rejectedSources(rejectedSources), caseLedger(caseLedger), proofHistory(proofHistory), rejectedSourceReplay(rejectedSourceReplay), watchProcessor(watchProcessor) {}

//#pragma optimize("", off)


        // `applyEquivalenceClass` — the pairwise (class × statement) rewrite
        // driver — left the production tree with the statement batch; its
        // byte-twin survives as the test oracle `applyEquivalenceClassOracle`
        // (`tests/test_equi_reshuffle.cpp`), the D-193 survivorship rule.

        /// @brief Total per-LB dedup reset for a resent (equi-class-rewritten)
        ///        expression — the "delete" of delete -> send -> reabsorb.
        ///
        /// @details
        /// When an equivalence-class hook (`applyEquivalenceClassToRejectedMap` /
        /// `applyEquivalenceClassToRejectedMapIntegration`) canonicalises a
        /// compound's variables and resends the rewritten form on
        /// `sameIterationInternalMail`, that rewritten form may already sit in
        /// this LB's dedup registries (it arrived earlier as external mail and
        /// was never disintegrated). The plain absorb gate (`intStatementLevelsMap`)
        /// and Site F (`intKnownStatements`) would then dedup it away, so it is
        /// never disintegrated and its admission/rejection is never renewed. This
        /// helper erases the resent expression from every per-LB registry that
        /// would otherwise dedup the re-entry, so the plain absorb treats it as
        /// fresh and re-disintegrates it.
        ///
        /// History is preserved: `exprOriginMap` is NOT touched
        /// ([I-44](../../docs/agentic_swdd/30_invariants.md#i-44), Rule 16). The
        /// `localEncoded*` containers are NOT touched: the caller invokes this
        /// only for a NON-local expression (absent from
        /// `intLocalEncodedStatementsSet`), so it is already absent from them. The
        /// implication-specific `expandedImplications` erase done by
        /// `eradicateImplicationFromLB` is intentionally NOT
        /// mirrored — a resent compound is not an implication.
        ///
        /// @param mb           Owning LB.
        /// @param original     Expression text of the resent compound to reset.
        /// @param validityName Validity-scope name of the resent compound.
        /// @invariant Caller guarantees `(original, validityName)` is absent from
        ///            `mb.intLocalEncodedStatementsSet`.
        /// @see `applyEquivalenceClassToRejectedMap`,
        ///      `applyEquivalenceClassToRejectedMapIntegration` — callers.
        /// @see `eradicateImplicationFromLB` — implication-side per-expression erase.
void resetResentExpressionRegistries(Memory& mb,
                                                     StrSpan original,
                                                     StrSpan validityName) {
            const int64_t key = resetResentRegistryKeys(mb, original, validityName, nullptr, 0);
            eraseResentRows(mb, &key, 1);
        }

/// @brief The registry part of the resent-expression reset, without the
        ///        statement-list sweep; returns the expression's packed key.
        ///
        /// @details
        /// Mints the expression and its scope (deliberately, in that order),
        /// stages the known row's OR change and clears the negation watch of
        /// a row that was known. The rows themselves (levels, known,
        /// `intEncodedStatements`, `intExternalStatements`) leave in
        /// `eraseResentRows`, at once (`resetResentExpressionRegistries`) or
        /// for all the resets of one hook call together (the ordis hook's mail
        /// run, which reads none of those rows of the reset keys): each map
        /// is compacted once instead of once per key
        /// (D-843). A key reset earlier in the same run
        /// (@p earlierKeys) counts as gone, as it was when each reset erased
        /// its rows at once.
        ///
        /// @param mb           Owning LB.
        /// @param original     Expression text of the resent compound.
        /// @param validityName Validity-scope name of the resent compound.
        /// @param earlierKeys  Keys this run reset before (may be nullptr when @p earlierN is 0).
        /// @param earlierN     Their number (>= 0).
        /// @return `packStatementKey(original id, scope id)`.
        /// @invariant Caller guarantees `(original, validityName)` is absent
        ///            from `mb.intLocalEncodedStatementsSet`, and passes every
        ///            returned key to `eraseResentRows` before any reader of the
        ///            levels or known rows of those keys runs.
        /// @see resetResentExpressionRegistries, eraseResentRows.
int64_t resetResentRegistryKeys(Memory& mb,
                                                     StrSpan original,
                                                     StrSpan validityName,
                                                     const int64_t* earlierKeys,
                                                     int32_t earlierN) {
            RT_SCOPE_HERE("RESET_RESENT_REGISTRIES");
            // encode (not lookup) — deliberate: this call minted on a
            // never-seen expression before the migration too, and swapping it
            // for a non-minting lookup would shift the LB's id-assignment
            // order on that path. Same two mints (original, then validityName),
            // same order, same bytes as the former ExpressionWithValidity form.
            const NameId origId = mb.nameMap.encode(original);
            const NameId valId = mb.nameMap.encode(validityName);
            const int64_t key = packStatementKey(origId, valId);
            assert(earlierN >= 0 && (earlierN == 0 || earlierKeys != nullptr)
                && "resetResentRegistryKeys: an earlier-key run");
            // The levels and known rows leave in eraseResentRows; a key this
            // run reset before is gone already for every reader.
            bool resetBefore = false;
            for (int32_t i = 0; i < earlierN && !resetBefore; ++i) {
                resetBefore = earlierKeys[i] == key;
            }
            const bool wasKnown = !resetBefore && mb.intKnownStatements.find(
                StatementKey{ origId, valId }) != nullptr;
            // The OR staging of the known-row erase, in the order of the resets.
            StatementArrivals::stageOrFactChange(mb, key);
            watchProcessor.clearNegationWatchFor(mb, origId, valId, wasKnown);
            return key;
        }

/// @brief Remove the levels, known, statement-list and external-staging
        ///        rows of a set of reset expressions, one compacting pass per
        ///        container.
        ///
        /// @details
        /// The levels rows (`intStatementLevelsMap.eraseSetIf`) and known rows
        /// (`intKnownStatements.eraseIf`) of @p keys leave in one compaction
        /// each; a compaction keeps the survivors in order, so the maps end
        /// exactly as erasing the keys one by one would leave them
        /// (D-843), and a pass that matches nothing
        /// leaves its map and its dirty state untouched.
        /// A row leaves `intEncodedStatements` or `intExternalStatements`
        /// when its packed `(originalId, validityId)` is one of @p keys
        /// (sorted and deduplicated on the gen-scratch tier, then a binary
        /// search per row). `SharedExpressionList::eraseIf` compacts each
        /// list in one pass and leaves the survivors, their order and the
        /// dirty mark exactly as erasing the same rows one by one from back
        /// to front would. The external staging is a view of the registry for
        /// this burst's request generation: a row whose registry entry is gone
        /// must leave it too, or request generation keeps a mandatory
        /// ingredient that can no longer be a premise. As in the per-row form, the class waterlines are
        /// not repaired (an open weakness, equivalence-classes chapter).
        ///
        /// @param mb       Owning LB.
        /// @param keys     Packed keys from `resetResentRegistryKeys`.
        /// @param keyCount Number of @p keys (>= 0).
        /// @return Void.
        /// @invariant Allocates only on the caller slot's gen-scratch arena,
        ///            rewound on return.
        /// @see resetResentRegistryKeys, resetResentExpressionRegistries.
void eraseResentRows(Memory& mb, const int64_t* keys,
                                                     int32_t keyCount) {
            RT_SCOPE_HERE("RESET_VECTOR_SCANS");
            assert(keyCount >= 0 && (keyCount == 0 || keys != nullptr)
                && "eraseResentRows: a key run");
            if (keyCount == 0) return;
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            int64_t* sorted = allocScratchArray<int64_t>(arena, keyCount);
            std::copy(keys, keys + keyCount, sorted);
            std::sort(sorted, sorted + keyCount);
            const int64_t* sortedEnd = std::unique(sorted, sorted + keyCount);
            const auto resetKey = [&](const StatementKey& k) {
                return std::binary_search(static_cast<const int64_t*>(sorted), sortedEnd,
                    packStatementKey(k.orig, k.validity));
            };
            {
                RT_SCOPE_HERE("RESET_LEVELS_ERASE");
                mb.intStatementLevelsMap.eraseSetIf(resetKey);
                ++mb.lbMemory.statementLevelsMutEpoch;
            }
            {
                RT_SCOPE_HERE("RESET_KNOWN_ERASE");
                mb.intKnownStatements.eraseIf(resetKey);
            }
            const auto resent = [&](const IntEncodedExpr& row) {
                return std::binary_search(static_cast<const int64_t*>(sorted), sortedEnd,
                    packStatementKey(row.originalId, row.validityId));
            };
            mb.intEncodedStatements.eraseIf(resent, [](int32_t) {});
            mb.intExternalStatements.eraseIf(resent, [](int32_t) {});
        }

/// @brief Format an equality atom `(=[<from>,<to>])` onto @p strings.
/// @details Uses `concatScratch` to materialize one contiguous span without stack buffers.
/// @param strings String-tier scratch arena receiving the equality atom.
/// @param from    Replaced token span.
/// @param to      Canonical representative span.
/// @return Wrapped `ScratchString` containing `(=[<from>,<to>])`.
/// @invariant Zero heap; mints nothing.
/// @see appendClassPairLevels, rewriteParkedExistences, applyEquivalenceClassToRejectedMapOrdis2.
static inline ScratchString eqAtomScratch(ScratchArena& strings, StrSpan from, StrSpan to) {
    return concatScratch(strings, { StrSpan("(=[", 3), from, StrSpan(",", 1), to, StrSpan("])", 2) });
}

/// @brief Merge sorted derivation levels for equivalence pair `(from -> toId)` into @p levels.
/// @details Resolves @p from in @p nameMap, asserts both endpoint identifiers exist, and inserts each recorded class pair level into ascending-unique @p levels.
/// @tparam ClassT Read-only equivalence-class view exposing `forEachLevel`.
/// @param clss       Equivalence class owning pair derivation levels.
/// @param nameMap    Block name map resolving @p from to its `NameId`.
/// @param from       Replaced token span.
/// @param toId       Minted canonical target identifier.
/// @param levels     Caller-owned level buffer (capacity `256`).
/// @param levelCount In/out count of valid entries in @p levels.
/// @return Nothing.
/// @invariant Mints nothing; preserves sorted uniqueness of @p levels.
/// @see eqAtomScratch, rewriteParkedExistences, applyEquivalenceClassToRejectedMapOrdis2.
template <class ClassT>
static inline void appendClassPairLevels(const ClassT& clss, const NameMap& nameMap,
                                          StrSpan from, NameId toId,
                                          int* levels, int32_t& levelCount) {
    const NameId fromId = nameMap.lookup(from);
    assert(fromId != 0 && toId != 0
        && "EquivalenceAdmissionRewriter::appendClassPairLevels: class substitution member not interned");
    clss.forEachLevel(packEqPairKey(fromId, toId), [&](int lv) {
        levelCount = insertLevelSorted(levels, levelCount, lv, 256);
    });
}

/// @brief Visit each distinct substitution pair index matched in @p text in ascending index order.
/// @details Scans @p text once via `forEachSubstitutionToken` against @p index, deduplicating hits into a `uint64_t` bitmask when `pairCount <= 64` or an arena flag byte run when `pairCount > 64`, then yields matching pair indices in ascending `0..pairCount-1` order.
/// @tparam Fn Callable `void(int32_t pairIdx)` invoked per matched pair.
/// @param text      Expression or statement span scanned at `[` and `,` boundaries.
/// @param index     Prebuilt key index covering `[0, pairCount)`.
/// @param pairCount Number of pairs indexed in @p index.
/// @param arena     Gen-scratch arena used for the temporary byte flag array when `pairCount > 64`.
/// @param fn        Callback invoked once per matched pair index in ascending order.
/// @return Nothing.
/// @invariant Mints nothing; @p fn must not keep byte-bump allocations on @p arena past return.
/// @see ReplacementKeyIndex, rewriteParkedExistences, applyEquivalenceClassToRejectedMapOrdis2.
template <class Fn>
static inline void forEachMatchedSubstitutionPair(StrSpan text, const ReplacementKeyIndex& index,
                                                  int32_t pairCount, ScratchArena& arena, Fn&& fn) {
    if (pairCount <= 0) return;
    uint8_t stackSeen[64]{};
    ScratchScope scope(arena);
    uint8_t* seen = (pairCount <= 64) ? stackSeen : allocScratchArray<uint8_t>(arena, pairCount, true);
    forEachSubstitutionToken(text, [&](StrSpan token) {
        const int32_t j = index.find(token);
        if (j >= 0) {
            assert(j < pairCount && "forEachMatchedSubstitutionPair: index exceeds pairCount");
            seen[j] = 1;
        }
    });
    for (int32_t j = 0; j < pairCount; ++j)
        if (seen[j] != 0) fn(j);
}

private:
/// @brief Re-key parked sources and defer their equality provenance.
        /// @details The substitution-token scan filters keys and source arguments
        /// before sorting affected keys or constructing rewritten text. Source-only
        /// arguments remain covered. Each source applies only replacements for
        /// tokens it contains, in the original class-member order, so deferred
        /// provenance stays identical. All rewritten destination runs flush in
        /// one batch, empty old keys are compacted in one sweep, and
        /// `revisitRejected[Integration]2` runs once per distinct `changedKeys`
        /// entry in first-seen order.
        /// Rewritten parks retain generation and flags, except that an
        /// integration park only route 5 may admit (flag 16) drops that flag
        /// when the rewrite replaces the only algebra witness of its key by an
        /// ordinary value: the slot then has no algebra input, and its split
        /// asks routes 3, 4 and 5 (D-726). Admission
        /// is revalidated by the normal replay. No empty source key survives
        /// the call.
        /// @tparam Integration Select the integration demand index.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Class supplying substitutions and derivation levels.
        /// @param mb Owning memory block.
        /// @param validityName Class scope.
        /// @param buckets Scope index, refreshed after new keys appear.
        /// @param selected Optional subset of candidate keys, or nullptr.
        /// @return Number of source-index keys rewritten.
template <bool Integration, class ClassT>
        int32_t rewriteParkedExistences(const ClassT& clss, Memory& mb,
            StrSpan validityName, RejectedValidityBuckets& buckets,
            const TypedColdSet<int64_t>* selected = nullptr);

public:
/// @brief Apply class substitutions to parked existence sources.
        /// @details Retains deferred provenance and wakes the ordinary replay path.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Class supplying substitutions.
        /// @param memoryBlock Owning memory block.
        /// @param validityName Class scope.
        /// @param buckets Source-key scope index.
        /// @param selected Optional subset of candidate keys, or nullptr.
        /// @return Number of rewritten keys.
template <class ClassT>
int32_t applyEquivalenceClassToRejectedMapIntegration(const ClassT& clss, Memory& memoryBlock, StrSpan validityName,
            RejectedValidityBuckets& buckets,
            const TypedColdSet<int64_t>* selected = nullptr) {
            return rewriteParkedExistences<true>(clss, memoryBlock, validityName, buckets, selected);
        }

        /// @brief Apply canonical equivalence substitutions to `admissionMap` (D-106).
        /// @details Rewrites matching parenthesized non-anchor marker keys and `AdmissionMapValue` chains/arguments at @p validityName toward the class canonical representative, drops stale keys, inserts canonical entries preserving recursion status bits, and wakes matching parked sources via `revisitRejected2` after the batched erase.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Equivalence class supplying canonical substitutions.
        /// @param memoryBlock Owning logical block.
        /// @param validityName Target validity scope spelling.
        /// @param selected Optional candidate subset of packed statement keys, or nullptr.
        /// @return Nothing.
template <class ClassT>
        inline void applyEquivalenceClassToAdmissionMap(
            const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            const TypedColdSet<int64_t>* selected = nullptr);

        /// @brief Apply canonical equivalence substitutions to `admissionMapIntegration` (D-57, D-106, I-22).
        /// @details Strips the `u_` prefix from each key at @p validityName to obtain the bare marker key, rewrites matching bare/`u_`-augmented keys and `WorkInstruction` / `appliedVars` payloads toward the canonical representative, batches stale erasures, inserts canonical entries, and triggers `revisitRejectedIntegration2` plus wildcard/descendant park wakes.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Equivalence class supplying canonical substitutions.
        /// @param memoryBlock Owning logical block.
        /// @param validityName Target validity scope spelling.
        /// @param selected Optional candidate subset of packed statement keys, or nullptr.
        /// @return Nothing.
template <class ClassT>
        inline void applyEquivalenceClassToAdmissionMapIntegration(
            const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            const TypedColdSet<int64_t>* selected = nullptr);

/// @brief Apply class substitutions to parked existence sources.
        /// @details Retains deferred provenance and wakes the ordinary replay path.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Class supplying substitutions.
        /// @param memoryBlock Owning memory block.
        /// @param validityName Class scope.
        /// @param buckets Source-key scope index.
        /// @param selected Optional subset of candidate keys, or nullptr.
        /// @return Number of rewritten keys.
template <class ClassT>
int32_t applyEquivalenceClassToRejectedMap(const ClassT& clss, Memory& memoryBlock, StrSpan validityName,
            RejectedValidityBuckets& buckets,
            const TypedColdSet<int64_t>* selected = nullptr) {
            return rewriteParkedExistences<false>(clss, memoryBlock, validityName, buckets, selected);
        }

private:
/// @brief Scratch-arena setup and canonical substitution table shared by equivalence hooks.
/// @details Owns per-slot gen-scratch and string-scratch rewind guards plus bare
/// (and optional `u_`-prefixed) canonical replacement pairs without heap allocation.
/// Page-tier scratch containers (`PagedVector` / `ColdHashSet`) on `workerGenScratch()` may outlive this context; byte-bump allocations on `ctx.arena` or `ctx.strings` rewind on destruction.
struct RewriteContext {
    NameId scopeId = 0;
    NameId canonId = 0;
    ScratchArena& arena;
    ScratchArena& strings;
    ArenaOffset arenaMark;
    ArenaOffset stringsMark;
    DirtyState dirty = DirtyState::Clean;
    ScratchString validityCopy;
    StrReplacement* pairs = nullptr;
    int32_t subCount = 0;
    int32_t augCount = 0;

    /// @brief Construct scratch frame guards and canonical substitution pairs for a class.
    /// @details Looks up @p validityName, skips ignored scopes, picks the canonical
    /// representative, and builds non-canonical replacement pairs (plus `u_` forms when
    /// requested) on the per-slot gen-scratch arena with zero heap allocation.
    /// @tparam ClassT Read-only equivalence-class view.
    /// @param canonicalizer Complete-scope representative selector.
    /// @param clss Equivalence class supplying non-canonical members.
    /// @param mb Owning logical block.
    /// @param validityName Scope name of the class application.
    /// @param requireScopeId If true, asserts @p validityName is minted in `mb.nameMap`.
    /// @param buildAugmented If true, appends `u_<member> -> u_<canon>` pairs after bare pairs.
    /// @param copyToStrings If true, copies key and canonical spans onto `strings` (I-3 safety).
    /// @return Constructed rewrite context (`valid()` is true iff `subCount > 0`).
    template <class ClassT>
    RewriteContext(Canonicalizer& canonicalizer, const ClassT& clss, Memory& mb,
                   StrSpan validityName, bool requireScopeId,
                   bool buildAugmented, bool copyToStrings)
        : arena(workerGenScratch()),
          strings(workerStringScratch()),
          arenaMark(arena.cursor()),
          stringsMark(strings.cursor()) {
        scopeId = mb.nameMap.lookup(validityName);
        if (requireScopeId)
            assert(scopeId != 0 && "EquivalenceAdmissionRewriter: class validity is registered");
        if (scopeId != 0 && mb.phase3IgnoresScope(scopeId)) return;
        canonId = canonicalizer.chooseCanonicalId(clss, mb, validityName);
        if (canonId == 0) return;
        const int32_t memberN = clss.memberCount();
        if (memberN == 0) return;
        const StrSpan canonView = mb.nameMap.decodeView(canonId);
        const StrSpan canonSpan = copyToStrings
            ? StrSpan(ScratchString::copyFrom(strings, canonView.ptr, canonView.len))
            : canonView;
        pairs = allocScratchArray<StrReplacement>(arena, (buildAugmented ? 2 : 1) * memberN);
        for (int32_t i = 0; i < memberN; ++i) {
            const StrSpan mv = mb.nameMap.decodeView(clss.memberId(i));
            if (equalSpans(mv, canonView)) continue;
            const StrSpan keySpan = copyToStrings
                ? StrSpan(ScratchString::copyFrom(strings, mv.ptr, mv.len))
                : mv;
            pairs[subCount].key = keySpan;
            pairs[subCount].value = canonSpan;
            ++subCount;
        }
        if (subCount == 0) return;
        validityCopy = ScratchString::copyFrom(strings, validityName.ptr, validityName.len);
        if (buildAugmented) {
            const StrSpan uCanon = StrSpan(uPrefixScratch(arena, canonSpan));
            for (int32_t si = 0; si < subCount; ++si) {
                pairs[subCount + si].key = StrSpan(uPrefixScratch(arena, pairs[si].key));
                pairs[subCount + si].value = uCanon;
            }
            augCount = 2 * subCount;
        } else {
            augCount = subCount;
        }
    }

    /// @brief Rewind scratch arenas in reverse acquisition order.
    /// @details Pops the string scratch arena first and the gen-scratch arena second
    /// after caller containers declared later have been destroyed.
    /// @return None.
    ~RewriteContext() {
        strings.popTo(stringsMark);
        arena.popTo(arenaMark);
    }

    /// @brief Return whether any non-canonical substitution pair was built for an active scope.
    /// @details False whenever the scope is ignored, canonical representative is absent,
    /// or the equivalence class is empty/singleton.
    /// @return `true` when @ref subCount > 0.
    bool valid() const { return subCount > 0; }

    /// @brief Stable copy of the class scope spelling backed by @ref strings.
    /// @details Initialized whenever @ref valid() holds, immune to `NameMap` reallocation (`I-3`).
    /// @return `StrSpan` view of @ref validityCopy.
    StrSpan validitySpan() const { return StrSpan(validityCopy); }
};

/// @brief Collect live keys at @p scopeId from a template-keyed cold map in decoded template order.
/// @details Preserves the `selected == nullptr` full-map fallback and filters strictly
/// on `Codec<StatementKey>::decode(pk).validity == scopeId`. Distinct keys at one
/// scope sort deterministically by decoded template text (`I-84`).
/// @tparam MapT Cold map/blob-map keyed by packed `(templateId, validityId)`.
/// @param mb Owning logical block.
/// @param map Authoritative template-keyed cold container.
/// @param scopeId Minted scope identifier (`NameId`), or `0` to collect nothing.
/// @param selected Optional candidate subset from dependency index, or `nullptr` to scan @p map.
/// @param arena Page-tier gen-scratch arena backing @p outSortedKeys and sort temporaries.
/// @param outSortedKeys Destination vector appended in decoded template order.
/// @return Nothing.
template <class MapT>
static void collectAndSortTemplateKeys(const Memory& mb, const MapT& map, NameId scopeId,
                                       const TypedColdSet<int64_t>* selected, LbArena& arena,
                                       PagedVector<int64_t>& outSortedKeys) {
    if (scopeId == 0 || mb.phase3IgnoresScope(scopeId)) return;
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> rows(&arena, &dirty);
    const int32_t storedCount = selected == nullptr ? map.count() : selected->count();
    for (int32_t id = 1; id <= storedCount; ++id) {
        const int64_t pk = selected == nullptr ? map.keyAt(id) : selected->keyAt(id);
        if (map.lookup(pk) == 0) continue;
        if (Codec<StatementKey>::decode(pk).validity != scopeId) continue;
        rows.push_back(pk);
    }
    gl::sortTemplateKeysDecoded(mb, arena, rows, outSortedKeys);
}

/// @brief Collect, rewrite, batched-erase, and drain one template-keyed cold map under an equivalence class.
/// @details Guards empty map / invalid context, collects & sorts keys at `ctx.scopeId`, walks each key under a string `ScratchScope`, invokes @p inspectAndStage to stage rewritten payloads into caller containers and record dropped keys in @p eraseSet, performs one batched `eraseBlobIf`, and invokes @p drainStaged to insert canonical entries and fire wakes.
/// @tparam MapT            Template-keyed cold container supporting `count()`, `eraseBlobIf`, `keyAt`, `lookup`.
/// @tparam ClassT          Read-only equivalence-class view.
/// @tparam InspectStageFn  Callable `void(RewriteContext& ctx, const ReplacementKeyIndex& subIndex, const ReplacementKeyIndex& augIndex, int64_t pk, StrSpan markedKey, TypedColdSet<int64_t>& eraseSet)`.
/// @tparam DrainFn         Callable `void(RewriteContext& ctx)`.
/// @param map                 Cold map rewritten in place after the sorted read pass.
/// @param clss                Equivalence class driving canonicalization.
/// @param mb                  Owning logic block.
/// @param validityName        Class scope spelling.
/// @param selected            Optional candidate key subset, or `nullptr` to scan @p map.
/// @param buildSubIndex       True to build the bare-name `ReplacementKeyIndex` `subIndex`.
/// @param buildAugIndex       True to populate `u_`-prefixed replacement pairs and build the augmented `ReplacementKeyIndex` `augIndex`.
/// @param skipNonParenOrAnchor True to skip non-parenthesized keys and anchor predicates.
/// @param inspectAndStage     Callback inspecting each candidate key and staging canonical rewrites.
/// @param drainStaged         Callback committing staged rewrites and firing wakes after batched erase.
/// @return Nothing.
/// @invariant Batches deletion strictly between collection and drain; `I-84` deterministic order.
/// @see applyEquivalenceClassToAdmissionMap, applyEquivalenceClassToAdmissionMapIntegration, applyEquivalenceClassToAdmissionMapOrdis2.
template <class MapT, class ClassT, class InspectStageFn, class DrainFn>
inline void rekeyTemplateColdMap(MapT& map, const ClassT& clss, Memory& mb, StrSpan validityName,
                                 const TypedColdSet<int64_t>* selected, bool buildSubIndex,
                                 bool buildAugIndex, bool skipNonParenOrAnchor,
                                 InspectStageFn&& inspectAndStage, DrainFn&& drainStaged) {
    if (map.count() == 0) return;
    RewriteContext ctx(canonicalizer, clss, mb, validityName,
                       /*requireScopeId=*/false, /*buildAugmented=*/buildAugIndex, /*copyToStrings=*/false);
    if (!ctx.valid() || ctx.scopeId == 0) return;
    const ReplacementKeyIndex subIndex(&ctx.arena, ctx.pairs, buildSubIndex ? ctx.subCount : 0);
    const ReplacementKeyIndex augIndex(&ctx.arena, ctx.pairs, buildAugIndex ? ctx.augCount : 0);
    TypedColdSet<int64_t> eraseSet(&ctx.arena, &ctx.dirty);
    PagedVector<int64_t> keys(&ctx.arena, &ctx.dirty);
    collectAndSortTemplateKeys(mb, map, ctx.scopeId, selected, ctx.arena, keys);
    const int32_t keyCount = keys.size();
    for (int32_t i = 0; i < keyCount; ++i) {
        ScratchScope strScope(ctx.strings);
        const int64_t pk = keys[i];
        const StrSpan markedKey =
            mb.templateInterner.decodeView(Codec<StatementKey>::decode(pk).orig);
        if (skipNonParenOrAnchor && (markedKey.empty() || markedKey[0] != '(' || AdmissionPolicy::isAnchorSpan(markedKey)))
            continue;
        inspectAndStage(ctx, subIndex, augIndex, pk, markedKey, eraseSet);
    }
    if (!eraseSet.empty())
        map.eraseBlobIf([&eraseSet](int64_t k) { return eraseSet.contains(k); });
    drainStaged(ctx);
}

public:

/// @brief Ordis2 equi-class hook on `rejectedMapOrdis2` — I-37
        ///        verbatim for the second park index
        ///        (D-267).
        ///
        /// @details
        /// The `rejectedMapOrdis2` door of the parked-or hook: every
        /// same-scope park whose key text changes under the class is dropped
        /// and its rewritten or statement mailed onto `sameIterationInternalMail`
        /// with an `equality1` history line. Unchanged statements under a changed
        /// key are retained under the rewritten key. An eligible-disjunct key is a
        /// sub-text of the or statement itself, so a rewrite that fires on the
        /// key fires on the statement too. Both the parked-or hook and the
        /// demand hook run at the same `applyEquiClasses` seams, so the pair's
        /// ground-to-ground matching never desynchronizes.
        ///
        /// @tparam ClassT The equivalence-class read interface
        ///                (`memberCount` / `memberId` / `forEachLevel`).
        /// @param clss         The (delta) class driving the rewrite.
        /// @param memoryBlock  The owning LB.
        /// @param validityName The class's scope; only same-scope entries
        ///                     rewrite.
        /// @param buckets      The per-apply posting index over
        ///                     `rejectedMapOrdis2`.
        /// @param selected     Optional subset of candidate keys, or nullptr.
        /// @return (void)
        /// @invariant Never writes `rejectedMapOrdis2` directly except the
        ///            batched drop and unchanged-statement rekey (I-37); changed
        ///            statement insertions happen only through re-consumption of
        ///            the mailed statement. A class member name carries
        ///            neither `]` nor `,` (asserted).
        /// @see applyEquivalenceClassToRejectedMap,
        ///      RejectedValidityBuckets::ensureCurrent, applyEquiClasses.
template <class ClassT>
void applyEquivalenceClassToRejectedMapOrdis2(const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            RejectedValidityBuckets& buckets,
            const TypedColdSet<int64_t>* selected = nullptr) {

            auto& rmo = memoryBlock.overallHashMemory.rejectedMapOrdis2;
            const NameId classVid = memoryBlock.nameMap.lookup(validityName);
            assert(classVid != 0
                && "ordis hook: a class validity is always a minted name");
            if (memoryBlock.phase3IgnoresScope(classVid)) return;

            if (rmo.empty()) return;

            RewriteContext ctx(canonicalizer, clss, memoryBlock, validityName,
                               /*requireScopeId=*/true, /*buildAugmented=*/false, /*copyToStrings=*/false);
            if (!ctx.valid()) return;

            struct MailRec {
                int32_t postId, preId;
                int32_t lvlStart, lvlCount, eqStart, eqCount;
            };

            ScratchArena& rmoArena = ctx.arena;
            ScratchArena& rmoStrArena = ctx.strings;
            DirtyState& rmoDirty = ctx.dirty;
            const NameId canonId = ctx.canonId;
            const StrSpan validitySpan = ctx.validitySpan();
            TypedColdSet<int64_t> eraseSet(&rmoArena, &rmoDirty);
            StrReplacement* subPairs = ctx.pairs;
            const int32_t subCount = ctx.subCount;
            const ReplacementKeyIndex subIndex(&rmoArena, subPairs, subCount);
            ColdHashSet<BytesKeyStore> rmoStrings(&rmoArena, &rmoDirty);
            PagedVector<int64_t> rmoUnsorted(&rmoArena, &rmoDirty);
            PagedVector<int64_t> rmoKeys(&rmoArena, &rmoDirty);
            PagedVector<int32_t> mailLvlPool(&rmoArena, &rmoDirty);
            PagedVector<int32_t> mailEqPool(&rmoArena, &rmoDirty);
            PagedVector<MailRec> mailRecs(&rmoArena, &rmoDirty);
            struct RetainedPark { int32_t templateId, start, length; };
            PagedVector<RetainedPark> retained(&rmoArena, &rmoDirty);
            PagedVector<char> retainedBytes(&rmoArena, &rmoDirty);

            TypedColdSet<int64_t> candidateKeys(&rmoArena, &rmoDirty);
            if (selected != nullptr) {
                for (int32_t i = 1; i <= selected->count(); ++i) candidateKeys.mint(selected->keyAt(i));
            } else {
                buckets.ensureCurrent(rmo, memoryBlock.templateInterner, memoryBlock.nameMap);
                for (int32_t i = 0; i < clss.memberCount(); ++i) {
                    const NameId member = clss.memberId(i);
                    for (int32_t j = buckets.postBegin(classVid, member), end = buckets.postEnd(classVid, member); j < end; ++j)
                        candidateKeys.mint(buckets.pkAt(buckets.postAt(j)));
                }
            }
            for (int32_t i = 1; i <= candidateKeys.count(); ++i) {
                const int64_t key = candidateKeys.keyAt(i);
                const int32_t id = rmo.lookup(key);
                if (id == 0) continue;
                const StrSpan text = memoryBlock.templateInterner.decodeView(Codec<StatementKey>::decode(key).orig);
                bool changed = replaceKeysChangesIndexed(text, subPairs, subIndex);
                for (int32_t r = 0; r < rmo.runLen(id) && !changed; ++r) {
                    int32_t length = 0;
                    const char* bytes = rmo.peekRecordBytes(id, r, length, rmoArena);
                    const StrSpan source = memoryBlock.valueInterner.decodeView(RejectedOrdisValueBlobView(bytes, length).orStatementId());
                    changed = replaceKeysChangesIndexed(source, subPairs, subIndex);
                }
                if (changed) rmoUnsorted.push_back(key);
            }
            gl::sortTemplateKeysDecoded(memoryBlock, rmoArena, rmoUnsorted, rmoKeys);

            const int32_t rmoCount = rmoKeys.size();
            for (int32_t rmoII = 0; rmoII < rmoCount; ++rmoII) {
                ScratchScope rmoStrScope(rmoStrArena);
                const int64_t pk = rmoKeys[rmoII];
                const StrSpan oldKey = memoryBlock.templateInterner.decodeView(Codec<StatementKey>::decode(pk).orig);

                eraseSet.mint(pk);

                const ArenaOffset valMark = rmoArena.cursor();
                const RejectedOrdisRunSnapshot valSnap =
                    snapshotRejectedOrdisRun(rmo, pk, rmoArena);
                int32_t currentKeyTmplId = 0;
                for (int32_t vi = 0; vi < valSnap.count; ++vi) {
                    const RejectedOrdisValueBlobView& v = valSnap.views[vi];
                    const StrSpan vStatement =
                        memoryBlock.valueInterner.decodeView(v.orStatementId());
                    const ScratchString stmtPost = replaceKeysScratch(
                        rmoStrArena, vStatement, subPairs, subCount);
                    if (equalSpans(StrSpan(stmtPost), vStatement)) {
                        if (currentKeyTmplId == 0) {
                            const ScratchString currentKey = replaceKeysScratch(rmoStrArena, oldKey, subPairs, subCount);
                            currentKeyTmplId = rmoStrings.mint(StrSpan(currentKey));
                        }
                        const int32_t start = retainedBytes.size();
                        for (int32_t j = 0; j < v.len; ++j) retainedBytes.push_back(v.p[j]);
                        retained.push_back(RetainedPark{ currentKeyTmplId, start, v.len });
                        continue;
                    }

                    int lvBuf[256];
                    int32_t lvBufN = 0;
                    for (int32_t j = 0; j < v.levelCount(); ++j)
                        lvBufN = insertLevelSorted(lvBuf, lvBufN, v.levelAt(j), 256);

                    const int32_t eqStart = static_cast<int32_t>(mailEqPool.size());
                    forEachMatchedSubstitutionPair(vStatement, subIndex, subCount, rmoArena, [&](int32_t si) {
                        const ScratchString eq = eqAtomScratch(rmoStrArena, subPairs[si].key, subPairs[si].value);
                        mailEqPool.push_back(rmoStrings.mint(StrSpan(eq)));
                        appendClassPairLevels(clss, memoryBlock.nameMap, subPairs[si].key, canonId, lvBuf, lvBufN);
                    });
                    const int32_t eqCount = static_cast<int32_t>(mailEqPool.size()) - eqStart;

                    const int32_t lvlStart = static_cast<int32_t>(mailLvlPool.size());
                    for (int32_t j = 0; j < lvBufN; ++j)
                        mailLvlPool.push_back(lvBuf[j]);
                    const int32_t lvlCount = lvBufN;

                    mailRecs.push_back(MailRec{
                        rmoStrings.mint(StrSpan(stmtPost)),
                        rmoStrings.mint(vStatement),
                        lvlStart, lvlCount, eqStart, eqCount });
                }
                rmoArena.popTo(valMark);
            }

            rmo.eraseBlobIf([&eraseSet](int64_t k) { return eraseSet.contains(k); });
            for(int32_t i=0;i<retained.size();++i) {
                ScratchScope frame(rmoArena);
                const auto& row=retained[i];
                char* bytes=allocScratchArray<char>(rmoArena, row.length);
                for(int32_t j=0;j<row.length;++j) bytes[j]=retainedBytes[row.start+j];
                const int64_t key=mintTemplateKey(memoryBlock.templateInterner,memoryBlock.nameMap,
                    rmoStrings.keyAt(row.templateId),validitySpan);
                insertRejectedOrdisBlobSorted(rmo,key,bytes,row.length,memoryBlock.valueInterner,rmoArena);
                memoryBlock.lbMemory.canonicalUses.ordis2Sources.changed(key);
            }

            const int32_t mailRecN = static_cast<int32_t>(mailRecs.size());
            int64_t* resetKeys = mailRecN == 0 ? nullptr
                : allocScratchArray<int64_t>(rmoArena, mailRecN);
            int32_t resetN = 0;
            for (int32_t mi = 0; mi < mailRecN; ++mi) {
                const MailRec& m = mailRecs[static_cast<std::size_t>(mi)];
                const StrSpan postSpan = rmoStrings.keyAt(m.postId);
                int lvRun[256];
                assert(m.lvlCount <= 256
                    && "ordis-hook level run exceeds lvRun");
                for (int32_t j = 0; j < m.lvlCount; ++j)
                    lvRun[j] = mailLvlPool[static_cast<std::size_t>(m.lvlStart + j)];

                if (!isLocalEncodedStatement(memoryBlock.intLocalEncodedStatementsSet,
                        memoryBlock.nameMap, postSpan, validitySpan)) {
                    resetKeys[resetN] = resetResentRegistryKeys(memoryBlock, postSpan, validitySpan,
                                                                resetKeys, resetN);
                    ++resetN;
                }
                {
                    const NameId preOrigId = memoryBlock.nameMap.lookup(
                        rmoStrings.keyAt(m.preId));
                    if (preOrigId != 0) {
                        caseLedger.clearProcessedOr(memoryBlock, preOrigId, classVid);
                    }
                }
                insertInternalStatement(memoryBlock.sameIterationInternalMail,
                    memoryBlock.nameMap,
                    postSpan, validitySpan,
                    lvRun, m.lvlCount);

                if (parameters.trackHistory) {
                    OriginDep eqDeps[ExecutionParameters::kMaxOriginDeps];
                    int eqDepN = 0;
                    eqDeps[eqDepN++] = { rmoStrings.keyAt(m.preId), validitySpan };
                    for (int32_t j = 0; j < m.eqCount; ++j) {
                        assert(eqDepN < ExecutionParameters::kMaxOriginDeps && "equality1 origin chain exceeds kMaxOriginDeps");
                        const StrSpan equality=rmoStrings.keyAt(mailEqPool[static_cast<std::size_t>(m.eqStart+j)]);
                        const StrSpan originalScope=proofHistory.findEqualityCiteScope(memoryBlock,equality,validitySpan);
                        const ScratchString citeScope=ScratchString::copyFrom(rmoStrArena,originalScope.ptr,originalScope.len);
                        eqDeps[eqDepN++] = {equality,StrSpan(citeScope)};
                    }
                    addInternalMailOrigin(memoryBlock.sameIterationInternalMail,
                              memoryBlock.originInterner,
                              postSpan, validitySpan,
                              OriginTag::equality1, eqDeps, eqDepN,
                              (parameters.compressor_mode ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr));
                }
            }
            eraseResentRows(memoryBlock, resetKeys, resetN);
        }

/// @brief Equi-class hook for `admissionMapOrdis2` — drop-and-rekey
        ///        each demand key whose ground template the class rewrites
        ///        (D-267).
        ///
        /// @details
        /// Applies the admission-path drop-and-rekey discipline (D-106 form)
        /// to `admissionMapOrdis2` instead of drop-and-mail: a demand entry
        /// is not a statement — there is nothing to re-deposit — so the
        /// stale key's value blobs are copied verbatim, the key erased,
        /// and the blobs re-inserted under the rewritten (canonicalized)
        /// template at the same validity. Both sides of the
        /// ground-to-ground route-(c) match rewrite at this same seam (the
        /// parked-or hook runs beside it), so matching never
        /// desynchronizes. The walk is a decoded-lex-sorted key snapshot
        /// (I-84); mutation runs strictly after the walk. Blob-level: no
        /// record decode — `{sourceImplId, levels}` payloads transfer
        /// byte-verbatim.
        ///
        /// @tparam ClassT Equivalence-class view type (member-id surface).
        /// @param clss         The delta class driving the rewrite.
        /// @param memoryBlock  Owning LB.
        /// @param validityName The class scope; only demand keys at exactly
        ///        this validity rewrite (the ordis hook's same filter).
        /// @param selected     Optional subset of candidate keys, or nullptr.
        /// @return (void)
        /// @invariant Single-threaded seam only (I-83); the map's canonical
        ///            run order is preserved by the RMW re-insert (I-99).
        /// @see `applyEquivalenceClassToRejectedMapOrdis2` — the parked-or twin;
        ///      `consumeOrLeavesCohort` route (c) — the reader.
template <typename ClassT>
void applyEquivalenceClassToAdmissionMapOrdis2(const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            const TypedColdSet<int64_t>* selected = nullptr) {

            auto& cdm = memoryBlock.overallHashMemory.admissionMapOrdis2;
            struct CdReKey { int32_t newTmplId, blobStart, blobCount; };
            struct CdBlob { ArenaOffset off; int32_t len; };
            ScratchArena& poolArena = workerGenScratch();
            DirtyState poolDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> cdStrings(&poolArena, &poolDirty);
            PagedVector<CdReKey> cdReKeys(&poolArena, &poolDirty);
            PagedVector<CdBlob> cdBlobs(&poolArena, &poolDirty);

            rekeyTemplateColdMap(cdm, clss, memoryBlock, validityName, selected,
                /*buildSubIndex=*/true, /*buildAugIndex=*/false, /*skipNonParenOrAnchor=*/false,
                [&](RewriteContext& ctx, const ReplacementKeyIndex& subIndex, const ReplacementKeyIndex&,
                    int64_t curPk, StrSpan tmplSpan, TypedColdSet<int64_t>& eraseSet) {
                    if (!replaceKeysChangesIndexed(tmplSpan, ctx.pairs, subIndex)) return;
                    const ScratchString rewritten = replaceKeysScratch(
                        ctx.strings, tmplSpan, ctx.pairs, ctx.subCount);
                    assert(!equalSpans(StrSpan(rewritten), tmplSpan)
                        && "applyEquivalenceClassToAdmissionMapOrdis2: indexed hit must rewrite key");

                    eraseSet.mint(curPk);
                    const int32_t blobStart = cdBlobs.size();
                    const int32_t rid = cdm.lookup(curPk);
                    assert(rid != 0 && "ordis2-demand rekey: snapshot key vanished mid-walk");
                    const int32_t runN = cdm.runLen(rid);
                    assert(runN > 0
                        && "applyEquivalenceClassToAdmissionMapOrdis2: stored key has empty run");
                    for (int32_t j = 0; j < runN; ++j) {
                        int32_t bl = 0;
                        const char* bp = cdm.peekRecordBytes(rid, j, bl, ctx.arena);
                        const ArenaOffset coff = ctx.arena.alloc(bl, 1);
                        std::memcpy(ctx.arena.resolve(coff), bp, static_cast<std::size_t>(bl));
                        cdBlobs.push_back(CdBlob{ coff, bl });
                    }
                    cdReKeys.push_back(CdReKey{ cdStrings.mint(StrSpan(rewritten)), blobStart, runN });
                },
                [&](RewriteContext& ctx) {
                    const StrSpan validitySpan = ctx.validitySpan();
                    for (int32_t r = 0; r < cdReKeys.size(); ++r) {
                        const CdReKey& rk = cdReKeys[r];
                        const int64_t newPk = mintTemplateKey(memoryBlock.templateInterner,
                            memoryBlock.nameMap, cdStrings.keyAt(rk.newTmplId), validitySpan);
                        assert(rk.blobCount > 0
                            && "applyEquivalenceClassToAdmissionMapOrdis2: rekeyed entry must carry at least one blob");
                        ScratchScope batchFrame(ctx.arena);
                        StrSpan* batch = allocScratchArray<StrSpan>(ctx.arena, rk.blobCount);
                        for (int32_t j = 0; j < rk.blobCount; ++j) {
                            const CdBlob& b = cdBlobs[rk.blobStart + j];
                            batch[j] = StrSpan(
                                reinterpret_cast<const char*>(ctx.arena.resolve(b.off)), b.len);
                        }
                        insertColdBlobsSorted<AdmissionMapOrdis2Value, AdmissionOrdis2ValueBlobView>(
                            cdm, newPk, batch, rk.blobCount, memoryBlock.ruleInterner, ctx.arena,
                            [](const AdmissionOrdis2ValueBlobView& left,
                               const AdmissionOrdis2ValueBlobView& right,
                               const ValueInterner& interner) {
                                return admissionOrdis2BlobLess(left, right, interner);
                            });
                    }
                });
        }
private:
CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const ProverParameters& parameters;
RejectedSourceMemory& rejectedSources;
CaseLedger& caseLedger;
ProofHistory& proofHistory;
RejectedSourceReplay& rejectedSourceReplay;
WatchProcessor& watchProcessor;
};
}
#include "../logical_block/rejected_source_replay.hpp"
namespace gl {

//#pragma optimize("", off)

        // `applyEquivalenceClass` — the pairwise (class × statement) rewrite
        // driver — left the production tree with the statement batch; its
        // byte-twin survives as the test oracle `applyEquivalenceClassOracle`
        // (`tests/test_equi_reshuffle.cpp`), the D-193 survivorship rule.

/// @brief Re-key parked sources and defer their equality provenance.
        /// @details The substitution-token scan filters keys and source arguments
        /// before sorting affected keys or constructing rewritten text. Source-only
        /// arguments remain covered. Each source applies only replacements for
        /// tokens it contains, in the original class-member order, so deferred
        /// provenance stays identical. All rewritten destination runs flush in
        /// one batch, empty old keys are compacted in one sweep, and
        /// `revisitRejected[Integration]2` runs once per distinct `changedKeys`
        /// entry in first-seen order.
        /// Rewritten parks retain generation and flags, except that an
        /// integration park only route 5 may admit (flag 16) drops that flag
        /// when the rewrite replaces the only algebra witness of its key by an
        /// ordinary value: the slot then has no algebra input, and its split
        /// asks routes 3, 4 and 5 (D-726). Admission
        /// is revalidated by the normal replay. No empty source key survives
        /// the call.
        /// @tparam Integration Select the integration demand index.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Class supplying substitutions and derivation levels.
        /// @param mb Owning memory block.
        /// @param validityName Class scope.
        /// @param buckets Scope index, refreshed after new keys appear.
        /// @param selected Optional subset of candidate keys, or nullptr.
        /// @return Number of source-index keys rewritten.
template <bool Integration, class ClassT>
inline int32_t EquivalenceAdmissionRewriter::rewriteParkedExistences(const ClassT& clss, Memory& mb,
            StrSpan validityName, RejectedValidityBuckets& buckets,
            const TypedColdSet<int64_t>* selected) {
            const NameId checkedScope = mb.nameMap.lookup(validityName);
            assert(checkedScope != 0);
            if (mb.phase3IgnoresScope(checkedScope)) return 0;
            auto& map = [&]() -> auto& {
                if constexpr (Integration) return mb.overallHashMemory.rejectedMapIntegration;
                else return mb.overallHashMemory.rejectedMap;
            }();
            if (map.empty() && (Integration || mb.existenceReplays.empty())) return 0;
            RewriteContext ctx(canonicalizer, clss, mb, validityName,
                               /*requireScopeId=*/true, /*buildAugmented=*/false, /*copyToStrings=*/true);
            if (!ctx.valid()) return 0;
            const NameId scopeId = ctx.scopeId;
            const NameId canonicalId = ctx.canonId;
            ScratchArena& arena = ctx.arena;
            ScratchArena& strings = ctx.strings;
            StrReplacement* pairs = ctx.pairs;
            const int32_t pairCount = ctx.subCount;
            DirtyState& dirty = ctx.dirty;
            const ReplacementKeyIndex pairIndex(&arena, pairs, pairCount);
            PagedVector<int64_t> unsortedKeys(&arena, &dirty);
            if (selected != nullptr) {
                for (int32_t i = 1; i <= selected->count(); ++i) {
                    const int64_t key = selected->keyAt(i);
                    if (map.lookup(key) != 0) unsortedKeys.push_back(key);
                }
            } else {
                buckets.ensureCurrent(map, mb.templateInterner, mb.nameMap);
                for (int32_t i = buckets.runBegin(scopeId); i < buckets.runEnd(scopeId); ++i) {
                    const int64_t key = buckets.pkAt(i);
                    if (map.lookup(key) != 0) unsortedKeys.push_back(key);
                }
            }
            RT_SCOPE_HERE("SOURCE_REWRITE_ORDER_AND_APPLY");
            PagedVector<int64_t> keys(&arena, &dirty);
            gl::sortTemplateKeysDecoded(mb, arena, unsortedKeys, keys);
            ColdHashSet<BytesKeyStore> changedKeys(&arena, &dirty);
            ColdHashSet<BytesKeyStore> emptyKeys(&arena, &dirty);
            ColdHashSet<PodKeyStore<int64_t>> emptiedKeys(&arena, &dirty);
            ColdHashSet<PodKeyStore<int64_t>> clearedOldKeys(&arena, &dirty);
            StagedBlobBatch batch(&arena);
            int32_t changedCount = 0;
            for (int32_t i = 0; i < keys.size(); ++i) {
                ScratchScope rowFrame(arena);
                ScratchScope rowStrings(strings);
                const int64_t pk = keys[i];
                const StrSpan keyView = mb.templateInterner.decodeView(Codec<StatementKey>::decode(pk).orig);
                const ScratchString keyBefore = ScratchString::copyFrom(strings, keyView.ptr, keyView.len);
                const ScratchString keyAfter = replaceKeysScratch(strings, StrSpan(keyBefore), pairs, pairCount);
                const auto snapshot = snapshotRejectedRun(map, pk, arena);
                bool changed = !equalSpans(StrSpan(keyBefore), StrSpan(keyAfter));
                for (int32_t r = 0; r < snapshot.count && !changed; ++r) {
                    const StrSpan source = mb.valueInterner.decodeView(snapshot.views[r].sourceExpressionId());
                    changed = replaceKeysChangesIndexed(source, pairs, pairIndex);
                }
                if (!changed) continue;
                assert(snapshot.count > 0);
                // A park that only route 5 or only route 7 may admit (flag 16
                // or 32) belongs to a slot with exactly one algebra-witness
                // input, and that input is the only algebra witness its key
                // can hold: the key's other arguments are arguments of the
                // slot's source, every algebra witness among them an input
                // (I-268). When the rewrite replaces it by an ordinary value,
                // the slot has no algebra input left, the split of the
                // rewritten source asks every integration route, and so does
                // the rewritten park (I-302, D-726,
                // D-887). An input outside the key
                // stays unseen here, and its park keeps its flags.
                const auto holdsAlgebraWitness = [](StrSpan text) {
                    StrSpan arguments[ExecutionParameters::MAX_ARITY];
                    const int32_t argumentN = getArgsSpans(text, arguments, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < argumentN; ++a)
                        if (classifyWitnessName(arguments[a], false).kind == WitnessNameKind::Algebra) return true;
                    return false;
                };
                const bool inputLeftKey = Integration && holdsAlgebraWitness(StrSpan(keyBefore))
                    && !holdsAlgebraWitness(StrSpan(keyAfter));
                // Remove old lookup entries now; cleared keys and rewritten
                // destination runs are committed together below in one CSR pass.
                auto& sourceLookup = Integration ? mb.lbMemory.existenceLookups.integrationSources
                    : mb.lbMemory.existenceLookups.algebraSources;
                if (sourceLookup.built) {
                    const NameId sourceScope = Codec<StatementKey>::decode(pk).validity;
                    for (int32_t r = 0; r < snapshot.count; ++r)
                        sourceLookup.remove(packInt32Pair(rejectedSources.canonicalExistenceId(mb,
                            mb.valueInterner.decodeView(snapshot.views[r].sourceExpressionId()), sourceScope), sourceScope), pk);
                }
                clearedOldKeys.mint(pk);
                if (!equalSpans(StrSpan(keyBefore), StrSpan(keyAfter))) emptiedKeys.mint(pk);
                ++changedCount;
                changedKeys.mint(StrSpan(keyAfter));
                const int64_t destPk = mintTemplateKey(mb.templateInterner, mb.nameMap,
                    StrSpan(keyAfter), ctx.validitySpan());
                for (int32_t r = 0; r < snapshot.count; ++r) {
                    ScratchScope recordStrings(strings);
                    const auto& source = snapshot.views[r];
                    PagedVector<int32_t> rewrites(&arena, &dirty);
                    for (int32_t j = 0; j < source.rewriteCount(); ++j)
                        rewrites.push_back(source.rewriteId(j));
                    int levels[256];
                    assert(source.levelCount() <= 256);
                    source.copyLevels(levels);
                    int32_t levelCount = source.levelCount();
                    const StrSpan originalView = mb.valueInterner.decodeView(source.sourceExpressionId());
                    ScratchString current = ScratchString::copyFrom(strings, originalView.ptr, originalView.len);
                    forEachMatchedSubstitutionPair(StrSpan(current), pairIndex, pairCount, arena, [&](int32_t j) {
                        const ScratchString after = replaceKeysScratch(strings, StrSpan(current), &pairs[j], 1);
                        if (equalSpans(StrSpan(current), StrSpan(after))) return;
                        const ScratchString eq = eqAtomScratch(strings, pairs[j].key, pairs[j].value);
                        rewrites.push_back(mb.valueInterner.encode(StrSpan(current)));
                        rewrites.push_back(mb.valueInterner.encode(StrSpan(after)));
                        rewrites.push_back(mb.valueInterner.encode(StrSpan(eq)));
                        appendClassPairLevels(clss, mb.nameMap, pairs[j].key, canonicalId, levels, levelCount);
                        current = after;
                    });
                    const int32_t n = rewrites.size();
                    int32_t stackIds[32];
                    int32_t* ids = nullptr;
                    if (n > 0) {
                        ids = n <= 32 ? stackIds : allocScratchArray<int32_t>(arena, n);
                        for (int32_t j = 0; j < n; ++j) ids[j] = rewrites[j];
                    }
                    const int32_t flags = inputLeftKey
                        ? (source.flags() & ~(kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly))
                        : source.flags();
                    if constexpr (Integration) {
                        assert(source.integrationDepth() <= parameters.maxIntegrationDepth);
                        assert((flags & ~(15 | kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)) == 0);
                    } else {
                        assert((flags & ~15) == 0);
                    }
                    assert(!containsSpan(StrSpan(keyAfter), StrSpan("__gl_temporary_witness_", 23)));
                    assert(!containsSpan(StrSpan(current), StrSpan("__gl_temporary_witness_", 23)));
                    const int32_t sourceId = mb.valueInterner.encode(StrSpan(current));
                    const StrSpan blob = encodeRejectedBlobToArena(
                        arena, sourceId, source.iteration(), flags, ids, n,
                        levels, levelCount, source.integrationDepth());
                    batch.append(destPk, blob.ptr, blob.len);
                }
            }
            if (changedCount != 0) {
                {
                    RT_SCOPE_HERE("SOURCE_REWRITE_STORE");
                    rejectedSources.flushRejectedBatch<Integration>(mb, &clearedOldKeys, batch, arena);
                }
                batch.clear();
                if (!emptiedKeys.empty()) {
                    RT_SCOPE_HERE("SOURCE_REWRITE_COMPACT_EMPTY");
                    for (int32_t i = 1; i <= emptiedKeys.count(); ++i) {
                        const int32_t id = map.lookup(emptiedKeys.keyAt(i));
                        assert(id != 0 && map.runLen(id) == 0);
                    }
                    const int32_t removed = map.eraseBlobIf(
                        [&](int64_t key) { return emptiedKeys.contains(key); });
                    assert(removed == emptiedKeys.count());
                }
                for (int32_t i = 1; i <= changedKeys.count(); ++i) {
                    if constexpr (Integration) rejectedSourceReplay.revisitRejectedIntegration2(changedKeys.keyAt(i), mb, ctx.validitySpan());
                    else rejectedSourceReplay.revisitRejected2(changedKeys.keyAt(i), mb, ctx.validitySpan());
                }
            }
            if constexpr (Integration)
                rejectedSourceReplay.wakeParkedExistencesAtExistingDemands(mb, emptyKeys, changedKeys);
            else rejectedSourceReplay.wakeParkedExistencesAtExistingDemands(mb, changedKeys, emptyKeys);
            auto& sourceLookup = Integration ? mb.lbMemory.existenceLookups.integrationSources
                : mb.lbMemory.existenceLookups.algebraSources;
            if (sourceLookup.built) sourceLookup.postings.maintain();
            if (changedCount != 0) mb.mutatedThisBurst = true;
            return changedCount;
        }

        /// @brief Apply canonical equivalence substitutions to `admissionMap` (D-106).
        /// @details Rewrites matching parenthesized non-anchor marker keys and `AdmissionMapValue` chains/arguments at @p validityName toward the class canonical representative, drops stale keys, inserts canonical entries preserving recursion status bits, and wakes matching parked sources via `revisitRejected2` after the batched erase.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Equivalence class supplying canonical substitutions.
        /// @param memoryBlock Owning logical block.
        /// @param validityName Target validity scope spelling.
        /// @param selected Optional candidate subset of packed statement keys, or nullptr.
        /// @return Nothing.
template <class ClassT>
        inline void EquivalenceAdmissionRewriter::applyEquivalenceClassToAdmissionMap(
            const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            const TypedColdSet<int64_t>* selected) {

            auto& am = memoryBlock.overallHashMemory.admissionMap;
            struct AmInsertRec {
                int32_t keyTmplId;
                int32_t depth, sec, flag;
                int32_t keyStart, keyCount, remStart, remCount;
            };
            ScratchArena& poolArena = workerGenScratch();
            DirtyState poolDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> amStrings(&poolArena, &poolDirty);
            PagedVector<int32_t> amKeyPool(&poolArena, &poolDirty);
            PagedVector<int32_t> amRemPool(&poolArena, &poolDirty);
            PagedVector<AmInsertRec> amInserts(&poolArena, &poolDirty);

            rekeyTemplateColdMap(am, clss, memoryBlock, validityName, selected,
                /*buildSubIndex=*/true, /*buildAugIndex=*/true, /*skipNonParenOrAnchor=*/true,
                [&](RewriteContext& ctx, const ReplacementKeyIndex& subIndex,
                    const ReplacementKeyIndex& augIndex, int64_t pk, StrSpan markedKey,
                    TypedColdSet<int64_t>& eraseSet) {
                    const auto rowTouchesSubPairs = [&](const AdmissionValueBlobView& row) -> bool {
                        for (int32_t j = 0; j < row.keyCount(); ++j) {
                            const StrSpan kv = memoryBlock.valueInterner.decodeView(row.keyId(j));
                            if (!containsSpan(kv, StrSpan("[", 1))) {
                                if (augIndex.find(kv) >= 0) return true;
                            } else if (replaceKeysChangesIndexed(kv, ctx.pairs, augIndex)) {
                                return true;
                            }
                        }
                        for (int32_t j = 0; j < row.remCount(); ++j) {
                            if (subIndex.find(memoryBlock.valueInterner.decodeView(row.remId(j))) >= 0)
                                return true;
                        }
                        return false;
                    };
                    const auto normalizeValue = [&](const AdmissionValueBlobView& value,
                            StrSpan* chain, StrSpan* remaining, bool& excluded) {
                        assert(value.keyCount() <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                            && value.remCount() <= ExecutionParameters::MAX_ADMISSION_REM_ARGS);
                        StrSpan originalChain[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                        StrSpan originalRemaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                        for (int32_t i = 0; i < value.keyCount(); ++i)
                            originalChain[i] = memoryBlock.valueInterner.decodeView(value.keyId(i));
                        for (int32_t i = 0; i < value.remCount(); ++i)
                            originalRemaining[i] = memoryBlock.valueInterner.decodeView(value.remId(i));
                        return canonicalTemplates.canonicalAdmissionChain(memoryBlock, originalChain, value.keyCount(),
                            originalRemaining, value.remCount(), ctx.scopeId,
                            ctx.strings, chain, remaining, excluded, ctx.pairs, ctx.subCount, &subIndex);
                    };

                    const ScratchString rewrittenMarkedKey =
                        replaceKeysScratch(ctx.strings, markedKey, ctx.pairs, ctx.subCount);
                    const bool keyChanged = !equalSpans(StrSpan(rewrittenMarkedKey), markedKey);
                    ScratchScope amSnapScope(ctx.arena);
                    const AdmissionRunSnapshot amSnap = snapshotAdmissionRun(am, pk, ctx.arena);

                    const auto appendUnchangedRow = [&](const AdmissionValueBlobView& row) {
                        const int32_t kStart = static_cast<int32_t>(amKeyPool.size());
                        for (int32_t j = 0; j < row.keyCount(); ++j) amKeyPool.push_back(row.keyId(j));
                        const int32_t rStart = static_cast<int32_t>(amRemPool.size());
                        for (int32_t j = 0; j < row.remCount(); ++j) amRemPool.push_back(row.remId(j));
                        amInserts.push_back(AmInsertRec{
                            0, row.depth(), row.sec(), row.flagByte(),
                            kStart, row.keyCount(), rStart, row.remCount() });
                    };

                    const int32_t insertStart = static_cast<int32_t>(amInserts.size());
                    const int32_t keyPoolStart = static_cast<int32_t>(amKeyPool.size());
                    const int32_t remPoolStart = static_cast<int32_t>(amRemPool.size());
                    bool anyRowChanged = false;
                    bool srcHasStatus = false;
                    for (int32_t amSnapIx = 0; amSnapIx < amSnap.count; ++amSnapIx) {
                        const AdmissionValueBlobView& v = amSnap.views[amSnapIx];
                        srcHasStatus |= v.hasRecursionStatus();
                        if (!rowTouchesSubPairs(v)) {
                            appendUnchangedRow(v);
                            continue;
                        }
                        StrSpan normalizedKey[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                        StrSpan normalizedRemaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                        bool anchorChanged = false;
                        const int32_t normalizedRemainingN = normalizeValue(v, normalizedKey, normalizedRemaining, anchorChanged);
                        if (anchorChanged) {
                            if (!keyChanged) appendUnchangedRow(v);
                            continue;
                        }
                        bool rowChanged = normalizedRemainingN != v.remCount();
                        for (int32_t ke = 0; ke < v.keyCount() && !rowChanged; ++ke)
                            rowChanged = !equalSpans(normalizedKey[ke], memoryBlock.valueInterner.decodeView(v.keyId(ke)));
                        for (int32_t j = 0; j < normalizedRemainingN && !rowChanged; ++j)
                            rowChanged = !equalSpans(normalizedRemaining[j], memoryBlock.valueInterner.decodeView(v.remId(j)));
                        if (!rowChanged) {
                            appendUnchangedRow(v);
                            continue;
                        }
                        anyRowChanged = true;
                        const int32_t keyStart = static_cast<int32_t>(amKeyPool.size());
                        for (int32_t ke = 0; ke < v.keyCount(); ++ke)
                            amKeyPool.push_back(memoryBlock.valueInterner.encode(normalizedKey[ke]));
                        const int32_t keyCount = static_cast<int32_t>(amKeyPool.size()) - keyStart;
                        const int32_t remStart = static_cast<int32_t>(amRemPool.size());
                        for (int32_t j = 0; j < normalizedRemainingN; ++j)
                            amRemPool.push_back(memoryBlock.valueInterner.encode(normalizedRemaining[j]));
                        const int32_t remCount = static_cast<int32_t>(amRemPool.size()) - remStart;
                        amInserts.push_back(AmInsertRec{
                            0, v.depth(), v.sec(), v.flagByte(),
                            keyStart, keyCount, remStart, remCount });
                    }
                    if (!keyChanged && !anyRowChanged) {
                        amInserts.truncate(insertStart);
                        amKeyPool.truncate(keyPoolStart);
                        amRemPool.truncate(remPoolStart);
                        return;
                    }
                    const int32_t keyTmplId = amStrings.mint(StrSpan(rewrittenMarkedKey));
                    for (int32_t idx = insertStart; idx < static_cast<int32_t>(amInserts.size()); ++idx) {
                        AmInsertRec rec = amInserts[static_cast<std::size_t>(idx)];
                        rec.keyTmplId = keyTmplId;
                        amInserts.setAt(idx, rec);
                    }
                    eraseSet.mint(pk);
                    if (srcHasStatus) {
                        bool emittedStatus = false;
                        for (int32_t idx = insertStart; idx < static_cast<int32_t>(amInserts.size()); ++idx) {
                            if ((amInserts[static_cast<std::size_t>(idx)].flag
                                    & (kAdmissionRecursionFlag | kAdmissionRecursionStatusFlag)) != 0) {
                                emittedStatus = true;
                                break;
                            }
                        }
                        if (!emittedStatus && insertStart < static_cast<int32_t>(amInserts.size())) {
                            AmInsertRec promoted = amInserts[insertStart];
                            // Key status is added; the goal back tracking bit
                            // of the promoted value is kept.
                            promoted.flag = kAdmissionRecursionStatusFlag
                                | (promoted.flag & kAdmissionGoalBacktrackFlag);
                            amInserts.setAt(insertStart, promoted);
                        }
                    }
                },
                [&](RewriteContext& ctx) {
                    const bool wakesDeferred = memoryBlock.lbMemory.canonicalUses.deferWakes;
                    const StrSpan depSpan = ctx.validitySpan();
                    const int32_t amInsertN = static_cast<int32_t>(amInserts.size());
                    for (int32_t ii = 0; ii < amInsertN; ) {
                        const AmInsertRec& head = amInserts[static_cast<std::size_t>(ii)];
                        int32_t groupEnd = ii + 1;
                        while (wakesDeferred && groupEnd < amInsertN
                               && amInserts[static_cast<std::size_t>(groupEnd)].keyTmplId == head.keyTmplId)
                            ++groupEnd;
                        const StrSpan keySpan = amStrings.keyAt(head.keyTmplId);
                        const ArenaOffset dMark = ctx.arena.cursor();
                        const int32_t groupN = groupEnd - ii;
                        StrSpan* blobs = allocScratchArray<StrSpan>(ctx.arena, groupN);
                        bool groupHasRecursionStatus = false;
                        for (int32_t g = 0; g < groupN; ++g) {
                            const AmInsertRec& pi = amInserts[static_cast<std::size_t>(ii + g)];
                            if ((pi.flag & (kAdmissionRecursionFlag | kAdmissionRecursionStatusFlag)) != 0)
                                groupHasRecursionStatus = true;
                            int32_t* keyIds = (pi.keyCount > 0)
                                ? allocScratchArray<int32_t>(ctx.arena, pi.keyCount)
                                : nullptr;
                            for (int32_t j = 0; j < pi.keyCount; ++j)
                                keyIds[j] = amKeyPool[static_cast<std::size_t>(pi.keyStart + j)];
                            int32_t* remIds = (pi.remCount > 0)
                                ? allocScratchArray<int32_t>(ctx.arena, pi.remCount)
                                : nullptr;
                            for (int32_t j = 0; j < pi.remCount; ++j)
                                remIds[j] = amRemPool[static_cast<std::size_t>(pi.remStart + j)];
                            blobs[g] = serializeAdmissionIdsToArena(pi.depth, pi.sec,
                                static_cast<uint8_t>(pi.flag),
                                keyIds, pi.keyCount, remIds, pi.remCount, ctx.arena);
                        }
                        const int64_t newPk = mintTemplateKey(memoryBlock.templateInterner,
                            memoryBlock.nameMap, keySpan, depSpan);
                        insertAdmissionBlobsSorted(am, newPk, blobs, groupN, memoryBlock.valueInterner, ctx.arena);
                        if (groupHasRecursionStatus)
                            memoryBlock.lbMemory.hasRecursionAdmissionStatus = true;
                        ctx.arena.popTo(dMark);
                        memoryBlock.lbMemory.canonicalUses.algebraDemands.changed(newPk);
                        rejectedSourceReplay.revisitRejected2(keySpan, memoryBlock, depSpan);
                        ii = groupEnd;
                    }
                });
        }

        /// @brief Apply canonical equivalence substitutions to `admissionMapIntegration` (D-57, D-106, I-22).
        /// @details Strips the `u_` prefix from each key at @p validityName to obtain the bare marker key, rewrites matching bare/`u_`-augmented keys and `WorkInstruction` / `appliedVars` payloads toward the canonical representative, batches stale erasures, inserts canonical entries, and triggers `revisitRejectedIntegration2` plus wildcard/descendant park wakes.
        /// @tparam ClassT Read-only equivalence-class view.
        /// @param clss Equivalence class supplying canonical substitutions.
        /// @param memoryBlock Owning logical block.
        /// @param validityName Target validity scope spelling.
        /// @param selected Optional candidate subset of packed statement keys, or nullptr.
        /// @return Nothing.
template <class ClassT>
        inline void EquivalenceAdmissionRewriter::applyEquivalenceClassToAdmissionMapIntegration(
            const ClassT& clss,
            Memory& memoryBlock,
            StrSpan validityName,
            const TypedColdSet<int64_t>* selected) {

            auto& ami = memoryBlock.overallHashMemory.admissionMapIntegration;
            struct AmiInsertRec {
                int32_t uFormId, bareId;
                int32_t instrStart, instrLen;
                int32_t appStart, appCount;
                uint8_t bareChanged;
            };
            ScratchArena& poolArena = workerGenScratch();
            DirtyState poolDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> amiStrings(&poolArena, &poolDirty);
            PagedVector<int32_t> amiInstrPool(&poolArena, &poolDirty);
            PagedVector<int32_t> amiAppPool(&poolArena, &poolDirty);
            PagedVector<AmiInsertRec> amiInserts(&poolArena, &poolDirty);

            rekeyTemplateColdMap(ami, clss, memoryBlock, validityName, selected,
                /*buildSubIndex=*/false, /*buildAugIndex=*/true, /*skipNonParenOrAnchor=*/true,
                [&](RewriteContext& ctx, const ReplacementKeyIndex&,
                    const ReplacementKeyIndex& augIndex, int64_t pk, StrSpan markedKey,
                    TypedColdSet<int64_t>& eraseSet) {
                    ScratchScope amiKeyArenaScope(ctx.arena);
                    ArenaIntegrationMap innerMap(&ctx.arena, &memoryBlock.valueInterner);
                    {
                        RT_SCOPE_HERE("AMI_BUILD");
                        innerMap.buildFromCold(ami, pk);
                    }
                    const ScratchString bareKey = gl::DefinitionExpansion::removeUPrefixScratch(ctx.strings, markedKey);
                    const ScratchString rewrittenBareKey = replaceKeysScratch(ctx.strings, StrSpan(bareKey), ctx.pairs, ctx.subCount);
                    const bool bareChanged = !equalSpans(StrSpan(rewrittenBareKey), StrSpan(bareKey));
                    if (!bareChanged) {
                        RT_SCOPE_HERE("AMI_PROBE");
                        RT_NOTE_ITERATIONS_HERE(ctx.augCount);
                        bool changed = false;
                        int32_t probedTexts = 0;
                        const auto probe = [&](int32_t id) {
                            ++probedTexts;
                            changed = replaceKeysChangesIndexed(memoryBlock.valueInterner.decodeView(id), ctx.pairs, augIndex);
                        };
                        for (int32_t i = 0; i < innerMap.entries.size() && !changed; ++i) {
                            probe(innerMap.entries[i].markedGoalId);
                            if (!changed) probe(innerMap.entries[i].goalId);
                            if (!changed && innerMap.entries[i].pathVarsId != 0) probe(innerMap.entries[i].pathVarsId);
                        }
                        for (int32_t i = 0; i < innerMap.les.size() && !changed; ++i) probe(innerMap.les[i].sigId);
                        for (int32_t i = 0; i < innerMap.elemCol.size() && !changed; ++i) probe(innerMap.elemCol[i]);
                        for (int32_t i = 0; i < innerMap.valNodes.size() && !changed; ++i) probe(innerMap.valNodes[i].valueId);
                        {
                            RT_SCOPE_HERE("AMI_PROBE_TEXTS");
                            RT_NOTE_ITERATIONS_HERE(probedTexts);
                        }
                        if (!changed) return;
                    }

                    const ScratchString rewrittenUFormKey =
                        gl::DefinitionExpansion::addMissingUScratch(ctx.strings, StrSpan(rewrittenBareKey));
                    eraseSet.mint(pk);

                    RT_SCOPE_HERE("AMI_REWRITE");
                    int32_t innerOrderN = 0;
                    const int32_t* innerOrder = innerMap.sortedIndexArray(innerOrderN);
                    for (int32_t io = 0; io < innerOrderN; ++io) {
                        const int32_t innerIdx = innerOrder[io];
                        int32_t instrSecondN = 0;
                        const int32_t* instrSecond = innerMap.sortedValueArray(innerIdx, instrSecondN);
                        WorkInstruction wiSrc(&ctx.arena);
                        innerMap.loadInstructionInto(innerIdx, wiSrc, memoryBlock.valueInterner);
                        WorkInstruction newInstrWork(&ctx.arena);
                        for (int32_t ei = 0; ei < wiSrc.entityCount(); ++ei) {
                            const ScratchString newSig = replaceKeysScratch(ctx.strings, wiSrc.signature(ei), ctx.pairs, ctx.augCount);
                            const int32_t em = newInstrWork.elemMark();
                            const int32_t ec = wiSrc.elemCount(ei);
                            for (int32_t ej = 0; ej < ec; ++ej)
                                newInstrWork.addElement(StrSpan(replaceKeysScratch(
                                    ctx.strings, wiSrc.elemAt(ei, ej), ctx.pairs, ctx.augCount)));
                            newInstrWork.commitEntity(wiSrc.category(ei), StrSpan(newSig),
                                wiSrc.definedSet(ei), wiSrc.arity(ei), em);
                        }
                        newInstrWork.setMarkedGoal(StrSpan(replaceKeysScratch(
                            ctx.strings, wiSrc.markedGoal(), ctx.pairs, ctx.augCount)));
                        assert(!wiSrc.goal().empty()
                            && "applyEquivalenceClassToAdmissionMapIntegration: a stored instruction serves a non-empty original goal");
                        newInstrWork.setGoal(StrSpan(replaceKeysScratch(
                            ctx.strings, wiSrc.goal(), ctx.pairs, ctx.augCount)));
                        if (!wiSrc.pathVariables().empty()) {
                            const ScratchString replaced = replaceKeysScratch(
                                ctx.strings, wiSrc.pathVariables(), ctx.pairs, ctx.subCount);
                            StrSpan names[ExecutionParameters::MAX_PATH_VARIABLES];
                            const int32_t nameN = getArgsSpans(StrSpan(replaced), names,
                                ExecutionParameters::MAX_PATH_VARIABLES);
                            newInstrWork.setPathVariables(StrSpan(buildPathListScratch(ctx.strings, names, nameN)));
                        }
                        newInstrWork.forbidden = wiSrc.forbidden;

                        const ArenaIntegrationMap::FlatRange fr =
                            innerMap.flattenWorkInstructionInto(
                                newInstrWork, memoryBlock.valueInterner, amiInstrPool);
                        const int32_t appStart = static_cast<int32_t>(amiAppPool.size());
                        {
                            ScratchScope avScope(ctx.strings);
                            const int32_t avN = instrSecondN;
                            StrSpan* avMembers = (avN == 0) ? nullptr : allocScratchArray<StrSpan>(ctx.strings, avN);
                            for (int32_t i = 0; i < avN; ++i)
                                avMembers[i] = StrSpan(replaceKeysScratch(ctx.strings,
                                    memoryBlock.valueInterner.decodeView(instrSecond[i]), ctx.pairs, ctx.subCount));
                            const int32_t uniqueN = sortUniqueSpans(avMembers, avN);
                            for (int32_t i = 0; i < uniqueN; ++i)
                                amiAppPool.push_back(amiStrings.mint(avMembers[i]));
                        }
                        amiInserts.push_back(AmiInsertRec{
                            amiStrings.mint(StrSpan(rewrittenUFormKey)),
                            amiStrings.mint(StrSpan(rewrittenBareKey)),
                            fr.start, fr.len, appStart, static_cast<int32_t>(amiAppPool.size()) - appStart,
                            static_cast<uint8_t>(bareChanged ? 1 : 0) });
                    }
                },
                [&](RewriteContext& ctx) {
                    assert(memoryBlock.lbMemory.canonicalUses.deferWakes
                        && "applyEquivalenceClassToAdmissionMapIntegration: runs inside a canonical maintenance pass");
                    const StrSpan depSpan = ctx.validitySpan();
                    PagedVector<int64_t> servedParks(&ctx.arena, &ctx.dirty);
                    PagedVector<int64_t> visibleParks(&ctx.arena, &ctx.dirty);
                    if (amiInserts.size() > 0) {
                        rejectedSourceReplay.collectServedIntegrationParks(memoryBlock, ctx.scopeId, StrSpan(), servedParks);
                        rejectedSourceReplay.collectVisibleIntegrationParks(memoryBlock, ctx.scopeId, visibleParks);
                    }
                    const int32_t insertN = static_cast<int32_t>(amiInserts.size());
                    for (int32_t groupStart = 0; groupStart < insertN; ) {
                        int32_t groupEnd = groupStart + 1;
                        while (groupEnd < insertN
                            && amiInserts[groupEnd].uFormId == amiInserts[groupStart].uFormId)
                            ++groupEnd;
                        ArenaIntegrationMap innerMap(&ctx.arena, &memoryBlock.valueInterner);
                        int64_t newPk = 0;
                        for (int32_t ii = groupStart; ii < groupEnd; ++ii) {
                            const AmiInsertRec& pi = amiInserts[static_cast<std::size_t>(ii)];
                            const StrSpan uSpan = amiStrings.keyAt(pi.uFormId);
                            const StrSpan bareSpan = amiStrings.keyAt(pi.bareId);
                            {
                                RT_SCOPE_HERE("AMI_DRAIN_WRITE");
                                const int64_t insertPk = mintTemplateKey(memoryBlock.templateInterner,
                                    memoryBlock.nameMap, uSpan, depSpan);
                                if (ii == groupStart) {
                                    newPk = insertPk;
                                    innerMap.buildFromCold(ami, newPk);
                                }
                                assert(insertPk == newPk
                                    && "applyEquivalenceClassToAdmissionMapIntegration: one key per insert group");
                                int32_t targetEntry = 0;
                                {
                                    ScratchScope c3Scope(*innerMap.arena);
                                    int32_t* run = allocScratchArray<int32_t>(*innerMap.arena, pi.instrLen);
                                    for (int32_t k = 0; k < pi.instrLen; ++k)
                                        run[k] = amiInstrPool[static_cast<std::size_t>(pi.instrStart + k)];
                                    targetEntry = innerMap.findOrEmplaceFlattened(run, pi.instrLen);
                                }
                                for (int32_t j = 0; j < pi.appCount; ++j) {
                                    const StrSpan avSpan = amiStrings.keyAt(
                                        amiAppPool[static_cast<std::size_t>(pi.appStart + j)]);
                                    innerMap.insertValue(targetEntry, memoryBlock.valueInterner.encode(avSpan));
                                }
                                if (ii + 1 == groupEnd) {
                                    innerMap.writeToCold(ami, newPk);
                                    memoryBlock.lbMemory.canonicalUses.integrationDemands.changed(newPk);
                                }
                            }
                            const bool wildcardKey = exprHasExactArg(bareSpan, StrSpan("pi_", 3));
                            if (wildcardKey) memoryBlock.overallHashMemory.hasWildcardIntegrationKey = true;
                            {
                                RT_SCOPE_HERE("AMI_DRAIN_WAKES");
                                rejectedSourceReplay.revisitRejectedIntegration2(bareSpan, memoryBlock, depSpan);
                                if (wildcardKey)
                                    rejectedSourceReplay.wakeWildcardIntegrationParks(memoryBlock, bareSpan, depSpan, visibleParks);
                                rejectedSourceReplay.wakeDescendantIntegrationParks(memoryBlock, bareSpan, depSpan, servedParks);
                                if (pi.bareChanged != 0)
                                    rejectedSourceReplay.queueIntegrationKnownReplay(bareSpan, memoryBlock, depSpan);
                            }
                        }
                        groupStart = groupEnd;
                    }
                });
        }

}
