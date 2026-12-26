/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "typed_cold_map.hpp"

#include <cassert>
#include <cstdint>

namespace gl {

    /// @brief Derived arena-backed O(1) lookup index over `Memory::processedOrLedger`.
    ///
    /// @details
    /// Follows the derived-index contract (`I-117`, same as `OwnJoinRuleIndex`):
    /// lives on the block's `LbArena` with a private `dirty_` flag, never marks
    /// `LbMemory` dirty, is never enrolled in `LbMemory::visitContainers` or the
    /// canonical deload stream, is cleared on canonical release, canonical reload,
    /// discharge, teardown, and scope-wipe erasures, and is built lazily on demand.
    ///
    /// Maps `(valId, origId) -> canonId` (`canonId == 0` marks a tombstone/absent
    /// slot) and maintains reference counts `(valId, canonId) -> count` so
    /// erasures and recanonicalizations update both maps in O(1) via `upsert`
    /// without invoking `HashMap::erase`'s O(N) table compaction.
    ///
    /// @invariant 0% heap; every storage page comes from the owning `LbArena`.
    /// @see CaseLedger, LbMemory, OwnJoinRuleIndex.
    class ProcessedOrLookup {
    public:
        /// @brief Bind an empty derived lookup to the owning block's arena.
        /// @details Allocates no arena pages until `ensureBuilt` or a built mutation runs.
        /// @param arena Owning block's `LbArena` (non-null, asserted).
        /// @return Constructed empty `ProcessedOrLookup`.
        explicit ProcessedOrLookup(LbArena* arena)
            : origToCanon_(arena, &dirty_),
              canonCounts_(arena, &dirty_) {
            assert(arena != nullptr && "ProcessedOrLookup: null arena");
        }

        ProcessedOrLookup(const ProcessedOrLookup&) = delete;
        ProcessedOrLookup& operator=(const ProcessedOrLookup&) = delete;
        ProcessedOrLookup(ProcessedOrLookup&&) = delete;
        ProcessedOrLookup& operator=(ProcessedOrLookup&&) = delete;

        /// @brief Whether the derived lookup has been synchronized with the ledger.
        /// @details Mutators (`record`, `erase`, `recanonicalize`) only update the index
        ///          when already built; unbuilt blocks pay zero overhead until first probe.
        /// @return True iff `ensureBuilt` has completed since construction or `clear`.
        bool isBuilt() const noexcept { return built_; }

        /// @brief Build the derived index from `ledger` if not already built.
        /// @details Scans every scope run once on cold build and sets `rawDirty_` if
        ///          at least one ledger row populated derived arena pages.
        /// @param ledger Authoritative `Memory::processedOrLedger`.
        /// @return Nothing.
        void ensureBuilt(const TypedColdSetMap<NameId, int64_t>& ledger) {
            if (built_) return;
            const int32_t scopeN = ledger.count();
            for (int32_t row = 1; row <= scopeN; ++row) {
                const NameId valId = ledger.keyAt(row);
                const int32_t n = ledger.runLen(row);
                for (int32_t j = 0; j < n; ++j) {
                    const int64_t packed = ledger.valueAt(row, j);
                    const NameId canonId = static_cast<NameId>(
                        static_cast<uint64_t>(packed) >> 32);
                    const NameId origId = static_cast<NameId>(
                        static_cast<uint64_t>(packed) & 0xffffffffu);
                    recordBuilt_(valId, origId, canonId);
                }
            }
            built_ = true;
        }

        /// @brief Look up the current canonical id recorded for `(valId, origId)`.
        /// @details Returns `0` when absent or tombstone-erased.
        /// @param valId  Scope `NameId` in `nameMap`.
        /// @param origId Original expression `NameId` in `nameMap`.
        /// @return Stored `canonId`, or `0` if not present.
        NameId canonOfOriginal(NameId valId, NameId origId) const {
            assert(built_ && "ProcessedOrLookup::canonOfOriginal: call ensureBuilt first");
            if (valId <= 0 || origId <= 0) return 0;
            return origToCanon_.findOr(packInt32Pair(valId, origId), 0);
        }

        /// @brief Test whether `(valId, origId)` is recorded at `valId`.
        /// @param valId  Scope `NameId`.
        /// @param origId Original expression `NameId`.
        /// @return True iff recorded at `valId`.
        bool containsOriginal(NameId valId, NameId origId) const {
            return canonOfOriginal(valId, origId) != 0;
        }

        /// @brief Test whether any recorded OR at `valId` currently has canonical id `canonId`.
        /// @param valId   Scope `NameId`.
        /// @param canonId Canonical OR `NameId`.
        /// @return True iff `canonCounts_` holds a positive reference count for `(valId, canonId)`.
        bool containsCanonical(NameId valId, NameId canonId) const {
            assert(built_ && "ProcessedOrLookup::containsCanonical: call ensureBuilt first");
            if (valId <= 0 || canonId <= 0) return false;
            return canonCounts_.findOr(packInt32Pair(valId, canonId), 0) > 0;
        }

        /// @brief Index a newly recorded `(valId, origId) -> canonId` entry (when built).
        /// @details Idempotent when `origId` is already mapped to `canonId`; adjusts
        ///          refcounts cleanly if its canonical id changed.
        /// @param valId   Scope `NameId` (> 0).
        /// @param origId  Original expression `NameId` (> 0).
        /// @param canonId Canonical processing `NameId` (> 0).
        /// @return Nothing.
        void record(NameId valId, NameId origId, NameId canonId) {
            assert(built_ && "ProcessedOrLookup::record: index must be built");
            recordBuilt_(valId, origId, canonId);
        }

        /// @brief Remove `(valId, origId)` in O(1) via tombstone `0` and refcount decrement.
        /// @details Idempotent if already absent or cleared.
        /// @param valId   Scope `NameId` (> 0).
        /// @param origId  Original expression `NameId` (> 0).
        /// @param canonId Canonical `NameId` stored in the removed row (> 0).
        /// @return Nothing.
        void erase(NameId valId, NameId origId, NameId canonId) {
            assert(built_ && "ProcessedOrLookup::erase: index must be built");
            assert(valId > 0 && origId > 0 && canonId > 0
                && "ProcessedOrLookup::erase: ids must be positive");
            const int64_t origKey = packInt32Pair(valId, origId);
            const NameId prev = origToCanon_.findOr(origKey, 0);
            if (prev == 0) return;
            assert(prev == canonId
                && "ProcessedOrLookup::erase: stored canonical id mismatch");
            rawDirty_ = true;
            origToCanon_.upsert(origKey, 0);
            const int64_t canonKey = packInt32Pair(valId, prev);
            const int32_t c = canonCounts_.findOr(canonKey, 0);
            assert(c > 0 && "ProcessedOrLookup::erase: canonical refcount underflow");
            canonCounts_.upsert(canonKey, c - 1);
        }

        /// @brief Update `(valId, origId)` from `oldCanon` to `newCanon` in O(1).
        /// @details Decrements `oldCanon`'s refcount and increments `newCanon`'s refcount.
        /// @param valId    Scope `NameId` (> 0).
        /// @param origId   Original expression `NameId` (> 0).
        /// @param oldCanon Previous canonical `NameId` (> 0).
        /// @param newCanon Updated canonical `NameId` (> 0).
        /// @return Nothing.
        void recanonicalize(NameId valId, NameId origId,
            NameId oldCanon, NameId newCanon) {
            assert(built_ && "ProcessedOrLookup::recanonicalize: index must be built");
            assert(valId > 0 && origId > 0 && oldCanon > 0 && newCanon > 0
                && "ProcessedOrLookup::recanonicalize: ids must be positive");
            if (oldCanon == newCanon) return;
            const int64_t origKey = packInt32Pair(valId, origId);
            const NameId prev = origToCanon_.findOr(origKey, 0);
            assert(prev == oldCanon
                && "ProcessedOrLookup::recanonicalize: oldCanon mismatch");
            rawDirty_ = true;
            origToCanon_.upsert(origKey, newCanon);
            const int64_t oldKey = packInt32Pair(valId, oldCanon);
            const int32_t oldC = canonCounts_.findOr(oldKey, 0);
            assert(oldC > 0 && "ProcessedOrLookup::recanonicalize: old refcount underflow");
            canonCounts_.upsert(oldKey, oldC - 1);
            const int64_t newKey = packInt32Pair(valId, newCanon);
            canonCounts_.upsert(newKey, canonCounts_.findOr(newKey, 0) + 1);
        }

        /// @brief Free every derived page and reset the built flag.
        /// @details Marks `rawDirty_` if non-empty pages are released so raw deload skips no image.
        /// @return Nothing.
        void clear() {
            if (origToCanon_.count() > 0 || canonCounts_.count() > 0) {
                rawDirty_ = true;
            }
            origToCanon_.resetToFresh();
            canonCounts_.resetToFresh();
            built_ = false;
            dirty_ = DirtyState::Clean;
        }

        /// @brief Report whether derived pages changed since the last raw arena snapshot.
        /// @details Read by `Memory::dumpStaticContainersRaw` to gate skip-clean raw eviction.
        /// @return True iff a build, mutation, or non-empty `clear` modified pages since `markRawClean`.
        bool hasRawChanges() const noexcept { return rawDirty_; }

        /// @brief Acknowledge the derived pages after a raw arena snapshot is written.
        /// @details Leaves logical index contents intact.
        /// @return Nothing.
        void markRawClean() noexcept { rawDirty_ = false; }

        /// @brief Retained derived bytes for the memory census.
        /// @details Sums arena-backed page bytes across both derived maps.
        /// @return Total retained derived bytes.
        int64_t liveBytes() const {
            return peak_snapshot::measure("origToCanon_", origToCanon_,
                    [&] { return origToCanon_.liveBytes(); })
                + peak_snapshot::measure("canonCounts_", canonCounts_,
                    [&] { return canonCounts_.liveBytes(); });
        }

    private:
        void recordBuilt_(NameId valId, NameId origId, NameId canonId) {
            assert(valId > 0 && origId > 0 && canonId > 0
                && "ProcessedOrLookup::recordBuilt_: ids must be positive");
            const int64_t origKey = packInt32Pair(valId, origId);
            const NameId prev = origToCanon_.findOr(origKey, 0);
            if (prev == canonId) return;
            assert(prev == 0
                && "ProcessedOrLookup::recordBuilt_: stale canonical id for origId; recanonicalize first");
            rawDirty_ = true;
            origToCanon_.upsert(origKey, canonId);
            const int64_t canonKey = packInt32Pair(valId, canonId);
            canonCounts_.upsert(canonKey, canonCounts_.findOr(canonKey, 0) + 1);
        }

        DirtyState dirty_ = DirtyState::Clean;
        TypedColdMap<int64_t, NameId> origToCanon_;
        TypedColdMap<int64_t, int32_t> canonCounts_;
        bool built_ = false;
        bool rawDirty_ = false;
    };

} // namespace gl
