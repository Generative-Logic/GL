/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "canonicalizer.hpp"
#include "canonical_template_matcher.hpp"
#include "../memory_infra/witness_names.hpp"
#include <cstdlib>
#include <cstring>
namespace gl {
namespace tests { struct RejectedSourceMemoryFixture; }

/// @brief Copy a byte span onto @p stringArena as an owned `ScratchString`.
/// @details Wraps `ScratchString::copyFrom` so interner-backed views can be copied before mints (`I-3`).
/// @param stringArena String-tier scratch arena hosting the copy.
/// @param sourceSpan  Source span to duplicate (may be empty).
/// @return Owned `ScratchString` valid until the caller's `ScratchScope` rewinds.
/// @invariant Zero heap allocation; mints nothing.
/// @see copyDecodedNameToScratch.
GL_FORCEINLINE ScratchString copySpanToScratch(ScratchArena& stringArena, StrSpan sourceSpan) {
    return ScratchString::copyFrom(stringArena, sourceSpan.ptr, sourceSpan.len);
}

/// @brief Decode @p identifier from @p nameMap and copy its spelling onto @p stringArena.
/// @details Obtains a transient `decodeView` and immediately duplicates it before any subsequent mint (`I-3`).
/// @param nameMap     Interner owning @p identifier.
/// @param identifier  Interned name identifier to decode.
/// @param stringArena String-tier scratch arena hosting the copy.
/// @return Owned `ScratchString` valid until the caller's `ScratchScope` rewinds.
/// @invariant Zero heap allocation; mints nothing.
/// @see copySpanToScratch.
GL_FORCEINLINE ScratchString copyDecodedNameToScratch(
        const NameMap& nameMap, NameId identifier, ScratchArena& stringArena) {
    return copySpanToScratch(stringArena, nameMap.decodeView(identifier));
}

/// @brief Insert @p key into @p targetSet and report whether it was newly added.
/// @details Compares `targetSet.count()` before and after `mint(key)` so callers deduplicate in one call.
/// @param targetSet Destination 64-bit cold hash set.
/// @param key       Packed 64-bit key to mint.
/// @return `true` iff @p key was absent before this call and was newly inserted.
/// @invariant Zero heap allocation; leaves @p targetSet unchanged when @p key was already present.
GL_FORCEINLINE bool mintSetKeyIfAbsent(ColdHashSet<PodKeyStore<int64_t>>& targetSet, int64_t key) {
    const int32_t previousCount = targetSet.count();
    targetSet.mint(key);
    return targetSet.count() != previousCount;
}

/// @brief RAII guard that optionally binds a `Memory::CanonicalExistenceIdCache`
///        allocated on a caller-owned `ScratchArena` for the duration of a
///        replay/drain scope.
/// @details Allocates zeroed `keys` and `ids` arrays in the bound `ScratchArena`
///          only when the constructor enables caching and `mb.existenceIdCache` is
///          unbound; optionally asserts that no outer cache is already active
///          (`requireUnbound`), and restores `mb.existenceIdCache` and the bound
///          `arena` cursor on exit.
/// @invariant Non-copyable and non-movable; when active, destructs before any
///            earlier allocations in the bound `arena` are popped by callers.
/// @see RejectedSourceMemory::lookupCanonicalExistenceIdOfParked,
///      RejectedSourceMemory::canonicalExistenceIdOfParked.
struct ScopedExistenceIdCache {
    Memory& mb;
    ScratchArena& arena;
    ArenaOffset mark;
    Memory::CanonicalExistenceIdCache cache{};
    bool active = false;

    /// @brief Construct and optionally bind a scoped `CanonicalExistenceIdCache`.
    /// @details Records @p arena's cursor, checks @p requireUnbound if set, and
    ///          when @p enable is true and no cache is currently active,
    ///          allocates and zeroes the cache tables and binds `mb.existenceIdCache`.
    /// @param mb_             Memory block whose `existenceIdCache` pointer is managed.
    /// @param arena_          Scratch arena hosting the temporary cache arrays.
    /// @param requireUnbound  When true, asserts `mb.existenceIdCache == nullptr` on entry.
    /// @param enable          When true and no cache is bound, activates the cache.
    /// @return Constructed guard object.
    /// @invariant Heap-free; leaves `mb.existenceIdCache` untouched if inactive.
    /// @see ~ScopedExistenceIdCache.
    ScopedExistenceIdCache(Memory& mb_, ScratchArena& arena_, bool requireUnbound, bool enable)
        : mb(mb_), arena(arena_), mark(arena_.cursor()) {
        if (requireUnbound) assert(mb.existenceIdCache == nullptr);
        if (enable && mb.existenceIdCache == nullptr) {
            constexpr int32_t kSlots = Memory::CanonicalExistenceIdCache::kSlots;
            cache.keys = allocScratchArray<int64_t>(arena, kSlots, true);
            cache.ids = allocScratchArray<NameId>(arena, kSlots);
            cache.version = mb.lbMemory.canonicalUses.version;
            mb.existenceIdCache = &cache;
            active = true;
        }
    }

    /// @brief Unbind the managed cache and rewind @p arena if active.
    /// @details Asserts that `mb.existenceIdCache` still points to this guard's
    ///          cache, clears it to nullptr, and restores `arena` to `mark`.
    /// @return Nothing.
    /// @invariant No other scoped cache may remain bound inside an active guard.
    /// @see ScopedExistenceIdCache.
    ~ScopedExistenceIdCache() {
        if (active) {
            assert(mb.existenceIdCache == &cache);
            mb.existenceIdCache = nullptr;
            arena.popTo(mark);
        }
    }

    ScopedExistenceIdCache(const ScopedExistenceIdCache&) = delete;
    ScopedExistenceIdCache& operator=(const ScopedExistenceIdCache&) = delete;
};

/// The bits of a source/scope receipt value in `Memory::existenceReplays`: 1
/// and 2 the completed algebra and integration construction; 4 and 8 the
/// pending replay of each kind; 16 the inherited relay carrier; 32 and 64 (a
/// completed kind shifted by this amount) the statements of that completed
/// construction stand at the receipt's scope: the unfolding was published
/// there, the value was already named there (disable code 8), or it stands
/// at the scope above whose demand the delivery answered (disable code 9).
/// An unfolding whose subtree went to an int, induction or trial scope below
/// completes without this bit (D-1042).
inline constexpr int32_t kReceiptStandingShift = 5;
/// The bits that describe completed constructions (the completed kinds and
/// their standing bits); every writer that drops pending bits keeps these.
inline constexpr int32_t kReceiptCompletedBits = 3 | (3 << kReceiptStandingShift);

/// @brief Register parked sources and maintain their canonical completion records.
/// @details Operations preserve the owning block's storage, ordering and source identity.
class RejectedSourceMemory {
friend struct tests::RejectedSourceMemoryFixture;
public:
/// @brief Bind the readers needed by rejected-source storage operations.
/// @details The supplied block retains parked records, completion receipts and indices.
/// @param parameters Existing source-registration settings.
/// @param canonicalizer Canonical expression-view operations.
/// @param canonicalTemplates Canonical template and source-index operations.
/// @return Constructed rejected-source memory interface.
RejectedSourceMemory(const ProverParameters& parameters, Canonicalizer& canonicalizer, CanonicalTemplateMatcher& canonicalTemplates)
    : parameters(parameters), canonicalizer(canonicalizer), canonicalTemplates(canonicalTemplates) {}

private:
/// @brief Park an existence in either the algebra or integration rejected map
///        and maintain canonical source indices when inserted into `overallHashMemory`.
/// @details Shared implementation of `updateRejectedMap` (`Integration == false`)
///          and `updateRejectedMapIntegration` (`Integration == true`). Validates
///          absent temporary witnesses (and integration depth when `Integration`),
///          inserts the encoded source blob into the selected rejected map,
///          and updates canonical use postings and source lookups if the run grew.
/// @tparam Integration  True to target `rejectedMapIntegration` and integration
///                      lookups; false for `rejectedMap` and algebra lookups.
/// @param markedKey     Concrete marked demand key.
/// @param source        Source existence with concrete enclosing arguments.
/// @param iteration     Original firing generation.
/// @param flags         Root construction and OR processing flags.
/// @param levels        Ascending unique source levels.
/// @param levelCount    Number of levels.
/// @param hashMemory    Owning demand index.
/// @param mb            Owning memory block.
/// @param validityName  Source scope.
/// @param rewrites      Deferred before/after/equality identifiers.
/// @param rewriteCount  Number of rewrite identifiers.
/// @param integrationDepth Original expansion assignment retained for replay naming.
/// @return Nothing.
/// @invariant No temporary witness spans enter either rejected map; depth bound
///            is asserted for integration parks.
/// @see updateRejectedMap, updateRejectedMapIntegration.
template <bool Integration>
inline void updateRejectedMapImpl(StrSpan markedKey, StrSpan source,
            int iteration, int32_t flags, const int* levels, int32_t levelCount,
            HashMemory& hashMemory, Memory& mb, StrSpan validityName,
            const int32_t* rewrites, int32_t rewriteCount, int32_t integrationDepth) {
            if constexpr (Integration) assert(integrationDepth <= parameters.maxIntegrationDepth);
            assert(!containsSpan(markedKey, StrSpan("__gl_temporary_witness_", 23)));
            assert(!containsSpan(source, StrSpan("__gl_temporary_witness_", 23)));
            ScratchArena& arena = workerGenScratch();
            const int32_t sourceId = mb.valueInterner.encode(source);
            const int64_t key = mintTemplateKey(mb.templateInterner, mb.nameMap,
                markedKey, validityName);
            auto& map = [&]() -> auto& {
                if constexpr (Integration) return hashMemory.rejectedMapIntegration;
                else return hashMemory.rejectedMap;
            }();
            const bool inserted = insertRejectedIdsBlobIfNew<Integration>(map, key, sourceId,
                iteration, flags, rewrites, rewriteCount, levels, levelCount,
                mb.valueInterner, arena, integrationDepth);
            auto& lookup = Integration ? mb.lbMemory.existenceLookups.integrationSources
                                       : mb.lbMemory.existenceLookups.algebraSources;
            if (&hashMemory == &mb.overallHashMemory && inserted) {
                const NameId scope = Codec<StatementKey>::decode(key).validity;
                auto& uses = Integration ? mb.lbMemory.canonicalUses.integrationSources
                                         : mb.lbMemory.canonicalUses.algebraSources;
                const int32_t runId = map.lookup(key);
                assert(runId != 0);
                const int32_t runLen = map.runLen(runId);
                const bool alreadyLive = uses.contains(key);
                const bool pendingModified = uses.isPendingModified(key);
                const bool needFullRefresh = pendingModified || (runLen > 1 && !alreadyLive);
                const bool refreshExisting = !needFullRefresh && alreadyLive;
                if (!alreadyLive || pendingModified)
                    canonicalTemplates.indexCanonicalText(uses, key, scope,
                        mb.templateInterner.decodeView(Codec<StatementKey>::decode(key).orig));
                canonicalTemplates.indexCanonicalText(uses, key, scope, mb.valueInterner.decodeView(sourceId), refreshExisting);
                for (int32_t i = 0; i < rewriteCount; ++i)
                    canonicalTemplates.indexCanonicalText(uses, key, scope, mb.valueInterner.decodeView(rewrites[i]), refreshExisting);
                if (needFullRefresh) uses.changed(key);
                mb.lbMemory.canonicalUses.pass2Clean = false;
                if (lookup.built) lookup.add(packInt32Pair(canonicalExistenceId(mb,
                    mb.valueInterner.decodeView(sourceId), scope), scope), key);
            }
        }

public:
/// @brief Park an existence under one concrete marked demand key.
        /// @details The rejected expansion is not retained. Both indexes store
        /// source context and optional equality transformations only.
        /// @param markedKey Concrete marked demand key.
        /// @param source Source existence with concrete enclosing arguments.
        /// @param iteration Original firing generation.
        /// @param flags Root construction and OR processing flags.
        /// @param levels Ascending unique source levels.
        /// @param levelCount Number of levels.
        /// @param hashMemory Owning demand index.
        /// @param mb Owning memory block.
        /// @param validityName Source scope.
        /// @param rewrites Deferred before/after/equality identifiers.
        /// @param rewriteCount Number of rewrite identifiers.
        /// @param integrationDepth Original expansion assignment retained for replay naming.
        /// @return Void.
inline void updateRejectedMap(StrSpan markedKey, StrSpan source,
            int iteration, int32_t flags, const int* levels, int32_t levelCount,
            HashMemory& hashMemory, Memory& mb, StrSpan validityName,
            const int32_t* rewrites = nullptr, int32_t rewriteCount = 0, int32_t integrationDepth = 0) {
            updateRejectedMapImpl<false>(markedKey, source, iteration, flags, levels, levelCount,
                hashMemory, mb, validityName, rewrites, rewriteCount, integrationDepth);
        }

/// @brief Park an existence under one concrete marked demand key.
        /// @details The rejected expansion is not retained. Both indexes store
        /// source context and optional equality transformations only.
        /// @param markedKey Concrete marked demand key.
        /// @param source Source existence with concrete enclosing arguments.
        /// @param iteration Original firing generation.
        /// @param flags Root construction and OR processing flags.
        /// @param levels Ascending unique source levels.
        /// @param levelCount Number of levels.
        /// @param hashMemory Owning demand index.
        /// @param mb Owning memory block.
        /// @param validityName Source scope.
        /// @param rewrites Deferred before/after/equality identifiers.
        /// @param rewriteCount Number of rewrite identifiers.
        /// @param integrationDepth Original expansion assignment retained for replay naming.
        /// @return Void.
inline void updateRejectedMapIntegration(StrSpan markedKey, StrSpan source,
            int iteration, int32_t flags, const int* levels, int32_t levelCount,
            HashMemory& hashMemory, Memory& mb, StrSpan validityName,
            const int32_t* rewrites = nullptr, int32_t rewriteCount = 0, int32_t integrationDepth = 0) {
            updateRejectedMapImpl<true>(markedKey, source, iteration, flags, levels, levelCount,
                hashMemory, mb, validityName, rewrites, rewriteCount, integrationDepth);
        }

/// @brief Flush a staged batch of rejected-map insertions (and optional key
///        clears) into `mb.overallHashMemory` in one CSR rebuild pass.
/// @details Delegates canonical merge/dedup and single-pass column rebuild to
///          `gl::flushSortedBlobsBatch`, then indexes every newly inserted
///          record into `canonicalUses` and (when built) `existenceLookups`
///          exactly as `updateRejectedMapImpl` does on run-length growth, and
///          clears `pass2Clean`.
/// @tparam Integration Select `rejectedMapIntegration` when true, else `rejectedMap`.
/// @param mb             Owning memory block.
/// @param clearedOldKeys Optional set of keys cleared before merging @p batch.
/// @param batch          Staged `(pk, blob)` records serialized by `encodeRejectedBlobToArena`.
/// @param arena          Per-slot gen-scratch arena for rebuild scratch.
/// @return Number of newly inserted records.
/// @invariant Updates `canonicalUses` and `existenceLookups` once per newly
///            inserted record; leaves untouched keys byte-identical.
/// @see updateRejectedMapImpl, gl::flushSortedBlobsBatch.
template <bool Integration>
inline int32_t flushRejectedBatch(
            Memory& mb,
            const ColdHashSet<PodKeyStore<int64_t>>* clearedOldKeys,
            const StagedBlobBatch& batch,
            ScratchArena& arena) {
            auto& map = [&]() -> auto& {
                if constexpr (Integration) return mb.overallHashMemory.rejectedMapIntegration;
                else return mb.overallHashMemory.rejectedMap;
            }();
            using ViewT = std::conditional_t<Integration,
                RejectedIntegrationValueBlobView, RejectedValueBlobView>;
            auto& uses = Integration ? mb.lbMemory.canonicalUses.integrationSources
                                     : mb.lbMemory.canonicalUses.algebraSources;
            auto& lookup = Integration ? mb.lbMemory.existenceLookups.integrationSources
                                       : mb.lbMemory.existenceLookups.algebraSources;
            const int32_t inserted = flushSortedBlobsBatch<ViewT>(
                map, clearedOldKeys, batch, mb.valueInterner, arena,
                [](const ViewT& a, const ViewT& b, const ValueInterner& vi) {
                    return rejectedBlobLess(a, b, vi);
                },
                [&](int64_t key, StrSpan blob) {
                    const ViewT view(blob.ptr, blob.len);
                    const NameId scope = Codec<StatementKey>::decode(key).validity;
                    const int32_t sourceId = view.sourceExpressionId();
                    canonicalTemplates.indexCanonicalText(uses, key, scope,
                        mb.templateInterner.decodeView(Codec<StatementKey>::decode(key).orig));
                    canonicalTemplates.indexCanonicalText(uses, key, scope,
                        mb.valueInterner.decodeView(sourceId));
                    for (int32_t i = 0; i < view.rewriteCount(); ++i)
                        canonicalTemplates.indexCanonicalText(uses, key, scope,
                            mb.valueInterner.decodeView(view.rewriteId(i)));
                    uses.changed(key);
                    if (lookup.built) lookup.add(packInt32Pair(canonicalExistenceId(mb,
                        mb.valueInterner.decodeView(sourceId), scope), scope), key);
                });
            if (inserted > 0) mb.lbMemory.canonicalUses.pass2Clean = false;
            return inserted;
        }

        /// @brief Deposit or replace a batch of pre-serialized parked-source records
        ///        under one concrete marked demand key in a single CSR run write.
        ///
        /// @details
        /// Batch twin of `updateRejectedMap` / `updateRejectedMapIntegration` used
        /// when `EquivalenceAdmissionRewriter::rewriteParkedExistences` rewrites a
        /// key's run. Validates each serialized record's source identifier, flags,
        /// generation, and (when @p Integration is true) integration depth bound,
        /// merges or replaces through `mergeRejectedBlobsSorted` (one CSR run write
        /// instead of one per record), and maintains `canonicalUses` and
        /// `existenceLookups` for every newly written unique record.
        ///
        /// @tparam Integration True to target `rejectedMapIntegration` and integration lookups.
        /// @param markedKey Concrete marked demand key (must hold no temporary witness).
        /// @param blobs Pre-serialized record blobs produced by `serializeRejectedIdsToArena`.
        /// @param blobCount Number of blobs in @p blobs (`>= 1`).
        /// @param replaceExisting True to overwrite @p markedKey's existing run directly.
        /// @param hashMemory Owning demand index.
        /// @param mb Owning memory block.
        /// @param validityName Source scope.
        /// @param arena Caller-owned scratch arena used for sorting, merging, and inserted-span output.
        /// @return Number of unique records written as new (or all unique records when replacing).
        /// @invariant Final map state, `canonicalUses`, and `existenceLookups`
        ///            match calling `updateRejectedMap` /
        ///            `updateRejectedMapIntegration` once per record.
        /// @see `updateRejectedMap`, `updateRejectedMapIntegration`,
        ///      `mergeRejectedBlobsSorted`, `serializeRejectedIdsToArena`.
template <bool Integration>
inline int32_t updateRejectedMapBatch(StrSpan markedKey, const StrSpan* blobs, int32_t blobCount,
            bool replaceExisting, HashMemory& hashMemory, Memory& mb,
            StrSpan validityName, ScratchArena& arena) {
            assert(blobCount >= 1 && blobs != nullptr);
            assert(!containsSpan(markedKey, StrSpan("__gl_temporary_witness_", 23)));
            const int32_t allowedFlags = Integration
                ? (15 | kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)
                : 15;
            for (int32_t i = 0; i < blobCount; ++i) {
                assert(blobs[i].len >= 24 && blobs[i].ptr != nullptr);
                const RejectedValueBlobView view(blobs[i].ptr, blobs[i].len);
                if constexpr (Integration) assert(view.integrationDepth() <= parameters.maxIntegrationDepth);
                assert(view.sourceExpressionId() > 0 && view.iteration() >= 0
                    && (view.flags() & 3) != 0 && (view.flags() & ~allowedFlags) == 0);
                assert(!containsSpan(mb.valueInterner.decodeView(view.sourceExpressionId()),
                    StrSpan("__gl_temporary_witness_", 23)));
            }
            const int64_t key = mintTemplateKey(mb.templateInterner, mb.nameMap,
                markedKey, validityName);
            const ArenaOffset mark = arena.cursor();
            StrSpan* inserted = allocScratchArray<StrSpan>(arena, blobCount);
            int32_t insertedCount = 0;
            if constexpr (Integration) {
                mergeRejectedBlobsSorted(hashMemory.rejectedMapIntegration, key, blobs, blobCount,
                    replaceExisting, mb.valueInterner, arena, inserted, &insertedCount);
            } else {
                mergeRejectedBlobsSorted(hashMemory.rejectedMap, key, blobs, blobCount,
                    replaceExisting, mb.valueInterner, arena, inserted, &insertedCount);
            }
            auto& lookup = Integration ? mb.lbMemory.existenceLookups.integrationSources
                                       : mb.lbMemory.existenceLookups.algebraSources;
            if (&hashMemory == &mb.overallHashMemory && insertedCount > 0) {
                const NameId scope = Codec<StatementKey>::decode(key).validity;
                auto& uses = Integration ? mb.lbMemory.canonicalUses.integrationSources
                                         : mb.lbMemory.canonicalUses.algebraSources;
                auto& map = [&]() -> auto& {
                    if constexpr (Integration) return hashMemory.rejectedMapIntegration;
                    else return hashMemory.rejectedMap;
                }();
                const int32_t runId = map.lookup(key);
                assert(runId != 0);
                const int32_t runLen = map.runLen(runId);
                const bool alreadyLive = uses.contains(key);
                const bool pendingModified = uses.isPendingModified(key);
                const bool needFullRefresh = replaceExisting || pendingModified
                    || (runLen > insertedCount && !alreadyLive);
                const bool refreshExisting = !needFullRefresh && alreadyLive;
                if (!alreadyLive || needFullRefresh)
                    canonicalTemplates.indexCanonicalText(uses, key, scope,
                        mb.templateInterner.decodeView(Codec<StatementKey>::decode(key).orig));
                for (int32_t i = 0; i < insertedCount; ++i) {
                    const RejectedValueBlobView view(inserted[i].ptr, inserted[i].len);
                    const StrSpan sourceView = mb.valueInterner.decodeView(view.sourceExpressionId());
                    canonicalTemplates.indexCanonicalText(uses, key, scope, sourceView, refreshExisting);
                    for (int32_t j = 0; j < view.rewriteCount(); ++j) {
                        canonicalTemplates.indexCanonicalText(
                            uses, key, scope, mb.valueInterner.decodeView(view.rewriteId(j)), refreshExisting);
                    }
                    if (lookup.built) {
                        lookup.add(packInt32Pair(canonicalExistenceId(mb, sourceView, scope), scope), key);
                    }
                }
                if (needFullRefresh) uses.changed(key);
                mb.lbMemory.canonicalUses.pass2Clean = false;
            }
            arena.popTo(mark);
            return insertedCount;
        }

private:
/// @brief Update the canonical group of one actual queued receipt.
        /// @details Old reverse membership is removed before current pending bits
        /// are attached to the target-scope identity. The raw carrier is unchanged.
        /// @param mb Owning block with initialized target-scope classes.
        /// @param key Actual source/scope receipt key.
        /// @param state Current completed, pending and carrier-mode bits.
        /// @return Nothing.
inline void indexPendingExistence(Memory& mb, int64_t key, int32_t state) {
            auto& uses = mb.lbMemory.canonicalUses;
            const int64_t* previous = uses.pendingIdentity.find(key);
            const int64_t old = previous == nullptr ? 0 : *previous;
            int64_t current = 0;
            if ((state & 12) != 0) {
                const StatementKey source = Codec<StatementKey>::decode(key);
                current = packOriginKey(canonicalExistenceId(mb,
                    mb.nameMap.decodeView(source.orig), source.validity), source.validity);
            }
            if (old == current) return;
            if (old != 0) uses.pendingCarriers.erase(old, key);
            if (current != 0) uses.pendingCarriers.insert(current, key);
            uses.pendingIdentity.upsert(key, current);
        }

public:
/// @brief Synchronize receipt dependencies and initialize pending groups.
        /// @details Value-only production writes use writeExistenceState, so an
        /// unchanged authoritative key set needs no scope-wide receipt scan.
        /// @param mb Owning block.
        /// @param arena Caller-owned page-tier scratch.
        /// @return Nothing.
inline void ensureCanonicalReceiptUses(Memory& mb, ScratchArena& arena) {
            auto& uses = mb.lbMemory.canonicalUses;
            uses.receipts.synchronize(mb.existenceReplays, arena, [&](int64_t key) {
                const StatementKey source = Codec<StatementKey>::decode(key);
                canonicalTemplates.indexCanonicalText(uses.receipts, key, source.validity,
                    mb.nameMap.decodeView(source.orig));
                if (uses.pendingBuilt) indexPendingExistence(mb, key, *mb.existenceReplays.find(key));
            });
            if (!uses.pendingBuilt) {
                for (int32_t i = 1; i <= mb.existenceReplays.count(); ++i) {
                    const int64_t key = mb.existenceReplays.keyAt(i);
                    indexPendingExistence(mb, key, *mb.existenceReplays.find(key));
                }
                uses.pendingBuilt = true;
            }
        }

/// @brief Write construction state and maintain its derived dependencies.
        /// @details The authoritative raw receipt retains pending delivery bits;
        /// completed identity selection is the caller's target-scope contract.
        /// @param mb Owning block.
        /// @param key Authoritative source/scope identity.
        /// @param state Completed, pending and carrier-mode bits to retain.
        /// @return Nothing.
inline void writeExistenceState(Memory& mb, int64_t key, int32_t state) {
            mb.existenceReplays.upsert(key, state);
            const StatementKey source = Codec<StatementKey>::decode(key);
            canonicalTemplates.indexCanonicalText(mb.lbMemory.canonicalUses.receipts, key,
                source.validity, mb.nameMap.decodeView(source.orig));
            if (mb.lbMemory.canonicalUses.pendingBuilt) indexPendingExistence(mb, key, state);
        }

/// @brief Retire the pending receipt of a source-replay delivery that an
        ///        absorb drops unprocessed.
        ///
        /// @details
        /// A pending receipt (bits 2..3, relay bit 16) promises that an internal
        /// mail channel still holds the replay delivery carrying its integration
        /// assignment; readers of pending carriers ask that delivery for its
        /// depth. Phase 3 drops the internal mail of entry-resolved OR subtrees
        /// without absorbing it (I-232), so a replay queued there would leave a
        /// receipt that no delivery backs. The dropped delivery therefore
        /// consumes the receipt exactly as an absorbed one does: only the
        /// completed construction bits remain, and a later demand may queue the
        /// replay afresh — the state a facts clone also keeps.
        ///
        /// A delivery without an assignment (a regular arrival sharing the
        /// source key) does not consume the receipt, as in the absorb; a
        /// statement without a pending receipt is not a replay delivery and
        /// changes nothing.
        ///
        /// @param mb Owning block.
        /// @param key Packed (source, scope) NameMap identity of the dropped delivery.
        /// @param carriedDepth Integration depth the dropped delivery carries, -1 without one.
        /// @return Nothing.
        /// @invariant Every pending receipt is backed by an undelivered replay carrying its assignment.
        /// @see writeExistenceState, RejectedSourceReplay::queueSourceReplay, Memory::phase3IgnoresScope.
inline void retireDroppedReplay(Memory& mb, int64_t key, int32_t carriedDepth) {
            if (carriedDepth < 0) return;
            const int32_t* state = mb.existenceReplays.find(key);
            if (state == nullptr || (*state & 12) == 0) return;
            writeExistenceState(mb, key, *state & kReceiptCompletedBits);
        }

private:
/// @brief Erase a retired completion identity without losing queued work.
        /// @details Callers preserve pending carriers before selecting this door.
        /// Dependency and pending-group edges leave with the authoritative key.
        /// @param mb Owning block.
        /// @param key Existing receipt with no pending carrier bits.
        /// @param arena Caller-owned page-tier scratch.
        /// @return Nothing.
inline void eraseExistenceState(Memory& mb, int64_t key, ScratchArena& arena) {
            const int32_t* state = mb.existenceReplays.find(key);
            assert(state != nullptr && (*state & 12) == 0);
            indexPendingExistence(mb, key, 0);
            mb.lbMemory.canonicalUses.receipts.erase(key, arena);
            mb.existenceReplays.erase(key);
        }

/// @brief Resolve a construction source to its target-scope NameMap identity,
///        either minting or probing without mutation.
/// @details Fast-paths empty canonical-class scopes without copying spans or
///          invoking `canonicalFormAtScope`; otherwise computes canonical text
///          and calls `mb.nameMap.encode` (`Mint == true`) or `mb.nameMap.lookup`
///          (`Mint == false`).
/// @tparam Mint True to intern unknown canonical text; false to probe read-only.
/// @param mb     Owning block with initialized canonical classes at @p scope.
/// @param source Concrete construction source spelling.
/// @param scope  Target validity identifier (non-zero, asserted).
/// @return Resolved NameMap identifier, or 0 when `!Mint` and not yet interned.
/// @invariant Asserts @p scope != 0; never mints into `nameMap` when `!Mint`.
/// @see resolveCachedParkedExistenceId, canonicalExistenceId.
template <bool Mint>
inline NameId resolveCanonicalExistenceId(Memory& mb, StrSpan source, NameId scope) {
            assert(scope != 0);
            const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(scope);
            if (bucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0)
                return Mint ? mb.nameMap.encode(source) : mb.nameMap.lookup(source);
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const ScratchString text = copySpanToScratch(strings, source);
            const ScratchString validity = copyDecodedNameToScratch(mb.nameMap, scope, strings);
            int32_t count = 0;
            const CanonicalForm canonical = canonicalizer.canonicalFormAtScope(
                StrSpan(text), StrSpan(validity), mb, strings, nullptr, count, 0, false, false, false);
            return Mint ? mb.nameMap.encode(canonical.text) : mb.nameMap.lookup(canonical.text);
        }

/// @brief Resolve a parked source's canonical NameMap identity through
///        `mb.existenceIdCache` when bound, with optional minting.
/// @details Invalidates stale cache slots when `canonicalUses.version` changes,
///          returns cached hits for `(sourceValueId, scope)`, and on miss calls
///          `resolveCanonicalExistenceId<Mint>`. Non-minting lookups never cache 0.
/// @tparam Mint         True to mint on miss; false for read-only lookup.
/// @param mb            Owning block with initialized canonical classes at @p scope.
/// @param sourceValueId Identifier of @p source in `mb.valueInterner`.
/// @param source        Decoded source text (`valueInterner.decodeView(sourceValueId)`).
/// @param scope         Target validity identifier.
/// @return Canonical source identifier in `mb.nameMap`, or 0 when `!Mint` and absent.
/// @invariant Unconditionally asserts `sourceValueId > 0 && scope > 0` when `!Mint`,
///            and when `mb.existenceIdCache != nullptr` under `Mint`; never caches 0.
/// @see lookupCanonicalExistenceIdOfParked, canonicalExistenceIdOfParked.
template <bool Mint>
inline NameId resolveCachedParkedExistenceId(Memory& mb, int32_t sourceValueId, StrSpan source, NameId scope) {
            if constexpr (!Mint) assert(sourceValueId > 0 && scope > 0);
            Memory::CanonicalExistenceIdCache* const cache = mb.existenceIdCache;
            if (cache == nullptr) return resolveCanonicalExistenceId<Mint>(mb, source, scope);
            if constexpr (Mint) assert(sourceValueId > 0 && scope > 0);
            const int32_t version = mb.lbMemory.canonicalUses.version;
            if (cache->version != version) {
                std::memset(cache->keys, 0, sizeof(int64_t) * Memory::CanonicalExistenceIdCache::kSlots);
                cache->version = version;
            }
            const int64_t key = packInt32Pair(sourceValueId, scope);
            const uint32_t cacheSlot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ull) >> 40)
                & (Memory::CanonicalExistenceIdCache::kSlots - 1);
            if (cache->keys[cacheSlot] == key) return cache->ids[cacheSlot];
            const NameId identity = resolveCanonicalExistenceId<Mint>(mb, source, scope);
            if (Mint || identity != 0) {
                cache->keys[cacheSlot] = key;
                cache->ids[cacheSlot] = identity;
            }
            return identity;
        }

public:
/// @brief Resolve a construction source to its target-scope canonical identity.
        ///
        /// @details Reads the already maintained complete class set with the same
        /// chooser as expression entry (`collectEvidence = false`, `collectLevels = false`),
        /// bypassing string copies and `canonicalFormAtScope` when @p scope has no
        /// canonical equivalence classes. Source and validity spans are owned before
        /// the resulting NameMap identifier is minted. No classes are built here.
        /// @param mb Owning block with initialized canonical classes.
        /// @param source Concrete construction source spelling.
        /// @param scope Target validity identifier.
        /// @return Canonical source identifier in the owning NameMap.
        /// @invariant Completion and entry use the same target-scope representative.
inline NameId canonicalExistenceId(Memory& mb, StrSpan source, NameId scope) {
            return resolveCanonicalExistenceId<true>(mb, source, scope);
        }

/// @brief Non-minting canonical identity lookup for a parked source at @p scope,
        ///        using the active `existenceIdCache` when available.
        ///
        /// @details
        /// Non-minting counterpart of `canonicalExistenceIdOfParked`: reads
        /// `mb.existenceIdCache` (resetting it when `canonicalUses.version` has
        /// advanced), otherwise resolves canonical text (fast-pathing empty-class
        /// scopes) and probes `mb.nameMap.lookup` without minting. Only non-zero
        /// resolved identifiers are written into `cache`, so `0` is never cached and
        /// the NameMap is never mutated.
        ///
        /// @param mb            Owning block with initialized canonical classes at @p scope.
        /// @param sourceValueId The source's identifier in `valueInterner` (positive, asserted).
        /// @param source        The source's decoded text (`valueInterner.decodeView(sourceValueId)`).
        /// @param scope         Target validity identifier (positive, asserted).
        /// @return Existing canonical NameMap identifier, or 0 if never minted.
        /// @invariant Never mints into `nameMap`; cached non-zero entries match
        ///            `canonicalExistenceId(mb, source, scope)`.
        /// @see canonicalExistenceIdOfParked, canonicalExistenceId.
inline NameId lookupCanonicalExistenceIdOfParked(Memory& mb, int32_t sourceValueId, StrSpan source, NameId scope) {
            return resolveCachedParkedExistenceId<false>(mb, sourceValueId, source, scope);
        }

/// @brief `canonicalExistenceId` of a parked source through the cache of the
        ///        running algebra admission drain.
        ///
        /// @details One drain probes the same parked source for many demand
        /// keys (`RejectedSourceReplay::queueParkedExistence`), and its
        /// canonical identity at a scope stands while the class view stands.
        /// The cache (`Memory::existenceIdCache`, set by
        /// `AdmissionMemory::drainAdmissionKeysAlgebra`) holds one identity per
        /// slot under the pair (source value id, scope); a class-view version
        /// (`canonicalUses.version`) other than the one its entries were
        /// resolved under empties it. Without a running drain the identity is
        /// resolved directly. The identity is minted by the resolving call,
        /// as before: a hit names an identifier that call minted.
        /// @param mb Owning block with initialized canonical classes at @p scope.
        /// @param sourceValueId The source's identifier in the value interner.
        /// @param source The source's text, the decoding of @p sourceValueId.
        /// @param scope Target validity identifier.
        /// @return Canonical source identifier in the owning NameMap, equal to
        ///         `canonicalExistenceId(mb, source, scope)`.
        /// @invariant Unconditionally asserts `sourceValueId > 0 && scope > 0` when
///            `mb.existenceIdCache != nullptr`; a cached identity is the direct
///            resolution under the current class view.
        /// @see canonicalExistenceId, WatchProcessor::canonicalFormCached (the
        ///      same version rule).
inline NameId canonicalExistenceIdOfParked(Memory& mb, int32_t sourceValueId, StrSpan source, NameId scope) {
            return resolveCachedParkedExistenceId<true>(mb, sourceValueId, source, scope);
        }

/// @brief The canonical identity of a parked source at its park scope, as the
///        parked-depth scan of `RejectedSourceReplay::queueParkedExistence`
///        reads it.
///
/// @details
/// The scan reads the identity of the parked source and of every record whose
/// depth could lower its minimum. The identity comes through
/// `canonicalExistenceIdOfParked`: from the identity cache of D-814 when one
/// is bound (the park revisit of a disintegration, the canonical wake drain
/// and the algebra admission drain bind it), resolved directly otherwise. A
/// cached identity is the one its resolving call minted under the same class
/// version (`canonicalUses.version`; the cache empties on a change), so it
/// equals `canonicalExistenceId`, whose `encode` of the same canonical text
/// returns that id and mints nothing.
///
/// @param mb            Owning block with initialized canonical classes at @p scope.
/// @param sourceValueId The source's identifier in the value interner (positive).
/// @param source        The source's text, the decoding of @p sourceValueId.
/// @param scope         The park scope's NameMap identifier (positive).
/// @return The source's canonical identity at @p scope in the owning NameMap,
///         equal to `canonicalExistenceId(mb, source, scope)`.
/// @invariant Mints only what `canonicalExistenceId` mints; heap-free.
/// @see canonicalExistenceIdOfParked, canonicalExistenceId,
///      RejectedSourceReplay::queueParkedExistence.
inline NameId parkedSourceIdentity(Memory& mb, int32_t sourceValueId, StrSpan source, NameId scope) {
            assert(sourceValueId > 0 && scope > 0);
            return canonicalExistenceIdOfParked(mb, sourceValueId, source, scope);
        }

/// @brief Read completed and pending construction kinds at one scope.
        ///
        /// @details Completed bits live at the canonical identity. Pending bits
        /// are combined from equivalent raw carrier keys at exactly this scope;
        /// each carrier remains authoritative until its queued mail is consumed.
        /// @param mb Owning block and receipt index.
        /// @param canonical Canonical source identifier.
        /// @param scope Exact construction scope.
        /// @return Completed bits 0..1 and pending bits 2..3; no carrier-mode bit.
        /// @invariant Reads this scope's receipts only: ancestor and sibling
        ///            receipts never suppress the queueing of a replay here. A
        ///            delivery that answers a demand of a scope above, whose
        ///            unfolding is complete there, is refused when it is
        ///            disintegrated (`completedAndStandingAt`, disable code 9,
        ///            D-1042).
inline int32_t existenceStateAt(Memory& mb, NameId canonical, NameId scope) {
            const int32_t* completed = mb.existenceReplays.find(packOriginKey(canonical, scope));
            int32_t result = completed == nullptr ? 0 : *completed & 3;
            ScratchArena& arena = workerGenScratch();
            ensureCanonicalReceiptUses(mb, arena);
            mb.lbMemory.canonicalUses.pendingCarriers.forEach(packOriginKey(canonical, scope), [&](int64_t key) {
                const int32_t* state = mb.existenceReplays.find(key);
                assert(state != nullptr && (*state & 12) != 0);
                result |= *state & 12;
            });
            return result;
        }

/// @brief Whether the construction of a source is complete at one scope with
        ///        its statements standing there.
        ///
        /// @details Reads the completed receipt of @p source at @p scope, at the
        /// source's canonical identity there, looked up without minting (a
        /// canonical text that was never interned holds no receipt). It answers
        /// true when every kind of @p kinds is completed there and the standing
        /// bit of each kind is set (`kReceiptStandingShift`): the unfolding was
        /// published at @p scope, or its value was already named there, or it
        /// stands at a scope above whose demand that scope's delivery answered. A
        /// construction whose subtree went to an int, induction or trial scope
        /// below @p scope completes without the standing bit, because a sibling
        /// below @p scope cannot see those statements. This is the read of
        /// disable code 9 at the owner of the key that admits a delivery below
        /// (D-1042).
        ///
        /// @param mb Owning block whose canonical classes are initialized at @p scope.
        /// @param source Concrete source spelling without temporary witnesses.
        /// @param scope The scope whose receipt is read, a minted validity id.
        /// @param kinds Construction kind bits to test (1 algebra, 2 integration), nonzero.
        /// @return True iff @p scope holds a completed receipt of @p source with
        ///         every bit of @p kinds and the standing bit of each.
        /// @invariant Mints nothing and writes nothing.
        /// @see completedAtStrictAncestor, existenceStateAt,
        ///      DisintegrationProcessor::disintegrateExpr2.
inline bool completedAndStandingAt(Memory& mb, StrSpan source, NameId scope, int32_t kinds) {
            assert(scope != 0 && kinds != 0 && (kinds & ~3) == 0
                && "completedAndStandingAt: a minted scope and a nonempty set of construction kinds");
            if (mb.existenceReplays.empty()) return false;
            assert(mb.canonicalEquivalenceClassesMap.lookup(scope) != 0
                && "completedAndStandingAt: the classes of the scope are initialized");
            const NameId canonical = resolveCanonicalExistenceId<false>(mb, source, scope);
            if (canonical == 0) return false;
            const int32_t* state = mb.existenceReplays.find(packOriginKey(canonical, scope));
            const int32_t wanted = kinds | (kinds << kReceiptStandingShift);
            return state != nullptr && (*state & wanted) == wanted;
        }

/// @brief Whether the construction of a source is complete, with its
        ///        statements standing, at some strict ancestor of a scope.
        ///
        /// @details The cheap first test of disable code 9: it visits the strict
        /// ancestors of @p scope through the validity forest, innermost first,
        /// and asks `completedAndStandingAt` at each. Only when it answers true
        /// does `DisintegrationProcessor::disintegrateExpr2` look for the owners
        /// of the keys that admit the delivery, which costs probes. The classes
        /// of every ancestor are initialized together with the scope's own
        /// (`Canonicalizer::initializeCanonicalScope` initializes the parents
        /// first), which the caller guarantees by initializing @p scope
        /// (D-1042).
        ///
        /// @param mb Owning block whose canonical classes are initialized at @p scope.
        /// @param source Concrete source spelling without temporary witnesses.
        /// @param scope The delivery's scope, a minted validity id.
        /// @param kinds Construction kind bits to test (1 algebra, 2 integration), nonzero.
        /// @return True iff a strict ancestor of @p scope answers
        ///         `completedAndStandingAt` for @p source and @p kinds.
        /// @invariant Mints nothing and writes nothing; the receipt of @p scope
        ///            itself is not read (that is disable code 2).
        /// @see completedAndStandingAt, DisintegrationProcessor::disintegrateExpr2.
inline bool completedAtStrictAncestor(Memory& mb, StrSpan source, NameId scope, int32_t kinds) {
            assert(scope != 0 && kinds != 0 && (kinds & ~3) == 0
                && "completedAtStrictAncestor: a minted scope and a nonempty set of construction kinds");
            if (mb.existenceReplays.empty()) return false;
            for (NameId ancestor = mb.nameMap.parentOf(scope); ancestor != 0;
                 ancestor = mb.nameMap.parentOf(ancestor))
                if (completedAndStandingAt(mb, source, ancestor, kinds)) return true;
            return false;
        }

/// @brief Re-key completed constructions after the target classes settle.
        ///
        /// @details Moves only the completed bits (the completed kinds and their
        /// standing bits, `kReceiptCompletedBits`) to the target-scope canonical key.
        /// Pending kinds and source-mode bits remain on the actual queued carrier.
        /// Snapshot iteration preserves colliding completions without duplicating mail.
        /// @param mb Owning block with consolidated canonical classes.
        /// @param scope Exact scope to rewrite.
        /// @return Number of completed receipt identities changed.
        /// @invariant No ancestor-class substitution rewrites a descendant receipt.
inline int32_t rewriteExistenceCompletions(Memory& mb, NameId scope,
                const PagedVector<NameId>* members = nullptr) {
            RT_SCOPE_HERE("CANONICAL_EXISTENCE_COMPLETIONS");
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            ensureCanonicalReceiptUses(mb, arena);
            PagedVector<int64_t> keys(&arena, &dirty);
            TypedColdSet<int64_t> selected(&arena, &dirty);
            if (members == nullptr) {
                ensureReceiptLookupCurrent(mb);
                mb.lbMemory.existenceLookups.receipts.forEach(scope, [&](int64_t key) { selected.mint(key); });
            } else {
                for (int32_t i = 0; i < members->size(); ++i)
                    mb.lbMemory.canonicalUses.receipts.forEach(scope, mb.nameMap.decodeView((*members)[i]),
                        [&](int64_t key) { selected.mint(key); });
            }
            for (int32_t i = 1; i <= selected.count(); ++i) keys.push_back(selected.keyAt(i));
            const auto less = [&](int32_t a, int32_t b) {
                return compareSpans(mb.nameMap.decodeView(Codec<StatementKey>::decode(keys[a]).orig),
                    mb.nameMap.decodeView(Codec<StatementKey>::decode(keys[b]).orig)) < 0;
            };
            ChunkSortedOrdinals<decltype(less)> order(arena, keys.size(), 0, less);
            int32_t changed = 0;
            for (int32_t i = 0; i < keys.size(); ++i) {
                const int64_t key = keys[order.next()];
                const int32_t* found = mb.existenceReplays.find(key);
                assert(found != nullptr);
                const int32_t state = *found;
                indexPendingExistence(mb, key, state);
                if ((state & 3) == 0) continue;
                const NameId original = Codec<StatementKey>::decode(key).orig;
                const NameId canonical = canonicalExistenceId(mb, mb.nameMap.decodeView(original), scope);
                const int64_t target = packOriginKey(canonical, scope);
                if (target == key) continue;
                const int32_t* prior = mb.existenceReplays.find(target);
                const int32_t targetState = prior == nullptr ? 0 : *prior;
                writeExistenceState(mb, target, targetState | (state & kReceiptCompletedBits));
                if ((state & 12) != 0) writeExistenceState(mb, key, state & 28);
                else eraseExistenceState(mb, key, arena);
                ++changed;
            }
            return changed;
        }

private:
/// @brief Synchronize the per-scope receipt lookup index against `memoryBlock.existenceReplays`.
/// @details Maps every packed `StatementKey` receipt to its validity `NameId` bucket.
/// @param memoryBlock Owning logical block holding `existenceReplays` and `lbMemory.existenceLookups.receipts`.
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing into `nameMap`.
/// @see rewriteExistenceCompletions, retireCompletedExistences.
GL_FORCEINLINE void ensureReceiptLookupCurrent(Memory& memoryBlock) {
    memoryBlock.lbMemory.existenceLookups.receipts.ensureCurrent(memoryBlock.existenceReplays, [](int64_t key) {
        return static_cast<int64_t>(Codec<StatementKey>::decode(key).validity);
    });
}

/// @brief Replace dependency and canonical-source edges for one parked key.
        /// @details The authoritative source run is read without witness creation.
        /// Only this parked key's old edges are unlinked; other source indexes stay warm.
        /// @tparam Map Algebra or integration rejected-source map.
        /// @param mb Owning block with current complete scope classes.
        /// @param map Authoritative source records.
        /// @param uses Dependency index for these records.
        /// @param lookup Existing canonical-source lookup, possibly not yet built.
        /// @param key Marked expression/scope key to synchronize.
        /// @param arena Caller-owned page-tier scratch.
        /// @return Nothing.
template<class Map>
        inline void refreshCanonicalSourceKey(Memory& mb, const Map& map,
                CanonicalUseIndex& uses, ExistenceSourceLookup& lookup,
                int64_t key, ScratchArena& arena) {
            RT_SCOPE_HERE("CANONICAL_SOURCE_KEY_REFRESH");
            uses.erase(key, arena);
            if (lookup.built) lookup.eraseOwner(key, arena);
            const int32_t id = map.lookup(key);
            if (id == 0) return;
            const auto owner = Codec<StatementKey>::decode(key);
            canonicalTemplates.indexCanonicalText(uses, key, owner.validity, mb.templateInterner.decodeView(owner.orig));
            for (int32_t r = 0; r < map.runLen(id); ++r) {
                ScratchScope frame(arena);
                int32_t length = 0;
                const char* bytes = map.peekRecordBytes(id, r, length, arena);
                const RejectedValueBlobView source(bytes, length);
                canonicalTemplates.indexCanonicalText(uses, key, owner.validity,
                    mb.valueInterner.decodeView(source.sourceExpressionId()));
                for (int32_t j = 0; j < source.rewriteCount(); ++j)
                    canonicalTemplates.indexCanonicalText(uses, key, owner.validity, mb.valueInterner.decodeView(source.rewriteId(j)));
                if (lookup.built) lookup.add(packOriginKey(canonicalExistenceId(mb,
                    mb.valueInterner.decodeView(source.sourceExpressionId()), owner.validity), owner.validity), key);
            }
        }

public:
/// @brief Refresh only parked keys whose source dependencies changed.
        /// @details Source indexes remain built. Re-keying a complete class never
        /// clears unrelated source edges or reconstructs all source identities.
        /// @param mb Owning block.
        /// @param scope Exact scope of the changed complete class.
        /// @param members Names whose canonical text representative changed.
        /// An empty list still synchronizes authoritative source writes.
        /// @param arena Caller-owned page-tier scratch.
        /// @return Nothing.
inline void refreshCanonicalSourceUses(Memory& mb, NameId scope,
                const PagedVector<NameId>& members, ScratchArena& arena) {
            RT_SCOPE_HERE("CANONICAL_SOURCE_USES");
            DirtyState dirty = DirtyState::Clean;
            const auto refresh = [&](const auto& map, CanonicalUseIndex& uses, ExistenceSourceLookup& lookup) {
                uses.synchronize(map, arena, [&](int64_t key) {
                    refreshCanonicalSourceKey(mb, map, uses, lookup, key, arena);
                });
                TypedColdSet<int64_t> selected(&arena, &dirty);
                for (int32_t i = 0; i < members.size(); ++i)
                    uses.forEach(scope, mb.nameMap.decodeView(members[i]), [&](int64_t key) { selected.mint(key); });
                const auto less = [&](int32_t a, int32_t b) {
                    return compareSpans(mb.templateInterner.decodeView(Codec<StatementKey>::decode(selected.keyAt(a + 1)).orig),
                        mb.templateInterner.decodeView(Codec<StatementKey>::decode(selected.keyAt(b + 1)).orig)) < 0;
                };
                ChunkSortedOrdinals<decltype(less)> order(arena, selected.count(), 0, less);
                for (int32_t i = 0; i < selected.count(); ++i)
                    refreshCanonicalSourceKey(mb, map, uses, lookup, selected.keyAt(order.next() + 1), arena);
            };
            refresh(mb.overallHashMemory.rejectedMap, mb.lbMemory.canonicalUses.algebraSources,
                mb.lbMemory.existenceLookups.algebraSources);
            refresh(mb.overallHashMemory.rejectedMapIntegration, mb.lbMemory.canonicalUses.integrationSources,
                mb.lbMemory.existenceLookups.integrationSources);
        }

/// @brief Reconstruct source/scope postings from an authoritative map.
        /// @details The first lookup scans all source records. Later production
        /// inserts, replacements and retirements maintain the distinct edges.
        /// No expanded products, witness names or history decisions enter this index.
        /// @tparam Map An algebra or integration rejected-source map.
        /// @param map Resident authoritative source map.
        /// @param lookup Derived source index belonging to this map.
        /// @param arena Temporary storage for record peeks.
        /// @param mb Owning block supplying canonical source identities.
        /// @return Void.
template<class Map>
        inline void ensureExistenceSourceLookup(const Map& map,
            ExistenceSourceLookup& lookup, ScratchArena& arena, Memory& mb) {
            if (lookup.built) return;
            mb.lbMemory.canonicalUses.dirty=DirtyState::Restructured;
            for (int32_t id = 1; id <= map.count(); ++id) {
                const int64_t key = map.keyAt(id);
                const NameId scope = Codec<StatementKey>::decode(key).validity;
                for (int32_t r = 0; r < map.runLen(id); ++r) {
                    ScratchScope frame(arena);
                    int32_t length = 0;
                    const char* bytes = map.peekRecordBytes(id, r, length, arena);
                    const RejectedValueBlobView source(bytes, length);
                    lookup.add(packInt32Pair(canonicalExistenceId(mb,
                        mb.valueInterner.decodeView(source.sourceExpressionId()), scope), scope), key);
                }
            }
            lookup.built = true;
        }

/// @brief Remove completed source constructions from their own scope's parks.
        /// @details Receipt and source indexes select candidate keys. Candidates
        /// retain their original map order and use the unchanged receipt predicate.
        /// Ancestor parks and incomplete constructions survive in canonical order.
        /// @param mb Owning memory block.
        /// @param scopeId Scope whose successful materializations were recorded.
        /// @return Number of retired source records across both demand indexes.
inline int32_t retireCompletedExistences(Memory& mb, NameId scopeId) {
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            auto& indexes = mb.lbMemory.existenceLookups;
            ensureReceiptLookupCurrent(mb);
            PagedVector<int32_t> completedSources(&arena, &dirty);
            indexes.receipts.forEach(scopeId, [&](int64_t key) {
                const int32_t* state = mb.existenceReplays.find(key);
                assert(state != nullptr);
                if ((*state & 3) == 0) return;
                completedSources.push_back(Codec<StatementKey>::decode(key).orig);
            });
            int32_t retired = 0;
            const auto prune = [&](auto& map, ExistenceSourceLookup& lookup, CanonicalUseIndex& uses) {
                ensureExistenceSourceLookup(map, lookup, arena, mb);
                struct Candidate { int64_t key; int32_t ordinal; };
                PagedVector<Candidate> keys(&arena, &dirty);
                ColdHashSet<PodKeyStore<int64_t>> seen(&arena, &dirty);
                for (int32_t i = 0; i < completedSources.size(); ++i) {
                    lookup.postings.forEach(packInt32Pair(completedSources[i], scopeId),
                        [&](int64_t key) {
                            const int32_t ordinal = map.lookup(key);
                            assert(ordinal != 0);
                            if (mintSetKeyIfAbsent(seen, key)) keys.push_back(Candidate{key, ordinal});
                        });
                }
                const auto less = [&](int32_t a, int32_t b) { return keys[a].ordinal < keys[b].ordinal; };
                ChunkSortedOrdinals<decltype(less)> order(arena, keys.size(), 0, less);
                for (int32_t i = 0; i < keys.size(); ++i) {
                    ScratchScope rowFrame(arena);
                    const int64_t key = keys[order.next()].key;
                    const auto snapshot = snapshotRejectedRun(map, key, arena);
                    PagedVector<int32_t> survivors(&arena, &dirty);
                    PagedVector<NameId> recordCanonIds(&arena, &dirty);
                    for (int32_t r = 0; r < snapshot.count; ++r) {
                        const auto& source = snapshot.views[r];
                        const NameId sourceId = canonicalExistenceId(mb,
                            mb.valueInterner.decodeView(source.sourceExpressionId()), scopeId);
                        recordCanonIds.push_back(sourceId);
                        const int32_t* receipt = mb.existenceReplays.find(packOriginKey(sourceId, scopeId));
                        const int32_t kinds = source.flags() & 3;
                        if (receipt && (*receipt & kinds) == kinds) ++retired;
                        else survivors.push_back(r);
                    }
                    if (survivors.size() == snapshot.count) continue;
                    uses.changed(key);
                    for (int32_t r = 0; r < snapshot.count; ++r)
                        lookup.remove(packInt32Pair(recordCanonIds[r], scopeId), key);
                    if (survivors.empty()) {
                        map.eraseBlobIf([&](int64_t stored) { return stored == key; });
                    } else {
                        const int32_t id = map.inner().assignRun(key, nullptr, nullptr, 0);
                        for (int32_t r = 0; r < survivors.size(); ++r) {
                            const int32_t survivorIdx = survivors[r];
                            const auto& view = snapshot.views[survivorIdx];
                            map.inner().appendBlobToRun(id, view.p, view.len);
                            lookup.add(packInt32Pair(recordCanonIds[survivorIdx], scopeId), key);
                        }
                    }
                }
                lookup.postings.maintain();
            };
            prune(mb.overallHashMemory.rejectedMap, indexes.algebraSources, mb.lbMemory.canonicalUses.algebraSources);
            prune(mb.overallHashMemory.rejectedMapIntegration, indexes.integrationSources, mb.lbMemory.canonicalUses.integrationSources);
            return retired;
        }
private:
const ProverParameters& parameters;
Canonicalizer& canonicalizer;
CanonicalTemplateMatcher& canonicalTemplates;
};
}
