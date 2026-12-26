/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

// RuleIndexStaging -- the per-absorb staging of the rule-index writes of a
// block's overall HashMemory or of one of its premise-pattern indexes
// (D-333).
//
// A rule install writes, per multiplied copy, one owner into a cold blob
// map (the originals runs), and per copy and premise
// records into the premise-pattern map (the shape's u_ mask, the pattern's
// owner, the colour words). Written one at a time, each of those records is
// an in-place splice into a dense CSR pool, O(bytes behind the key), and the
// same key receives a record per permutation and per rule sharing it. The
// staging collects one absorb's records per map and per key; the flush
// (`HashRuleIndex::flushRuleIndexStaging`) then rewrites each touched
// map ONCE, in key-id order, merging the staged records into every key's run
// exactly as the sequential doors would have (sorted-unique owner runs),
// and mints the new keys in first-touch order -- so the
// cold bytes after the flush equal the bytes the sequential writes produce.
//
// Substrate: the stagings ride the WORKER SLOT's gen-scratch arena (page
// tier, zero heap), a fixed pool per slot, each bound to the rule index it
// currently serves (`RuleStagingRegistry::acquire`): the overall memory, or
// the local or new local premise patterns; nested installs across LBs hold
// one binding each until their window closes; a binding changes only at a
// window close (`closeRuleIndexStaging`: flush the LB's three indexes,
// release). A staging window never crosses a task (the absorb and apply
// windows close inside their `standardProcessing`; an install whose exit
// closes its LB's outermost window closes all three, since its nested
// rounds may have staged into any of them), so
// every staging of the slot is unbound at every task end and every seam a
// reader reaches (asserted), and its pages return to the slot's free list at
// the flush -- no LB arena grows by a window's staging.

#include "cold_hash_map.hpp"
#include "dirty_state.hpp"
#include "lb_arena.hpp"
#include "paged_vector.hpp"
#include "scratch_arena.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>

namespace gl {

    /// @brief One staged rule-index record: a node of its key's arrival-order
    ///        chain inside a `RuleIndexStagingSection`.
    ///
    /// @details
    /// A flat 16-byte POD (PagedVector element): the chain link and one
    /// staged record, a packed `RuleOwner` word -- an owner of the originals
    /// runs, or a premise-pattern record (a shape's mask, a pattern's owner,
    /// a colour word).
    struct StagedRuleItem {
        int32_t next;    ///< Next item of the same key in arrival order; -1 = last.
        int64_t owner;   ///< The staged record, a packed `RuleOwner` word.
    };

    static_assert(sizeof(StagedRuleItem) == 16,
                  "StagedRuleItem must stay a flat 16-byte POD (PagedVector element)");

    /// @brief The staged records of ONE cold map: key bytes interned in
    ///        first-touch order, per key an arrival-ordered chain of items.
    ///
    /// @details
    /// Three cooperating pieces, all on the section's arena page tier:
    /// - `keys_` -- a `ColdHashSet<BytesKeyStore>` interning each distinct
    ///   key's bytes to a dense ordinal (`1..keyCount()`), in the order the
    ///   keys are first staged. The flush mints the keys the cold map lacks in
    ///   exactly this order, which is the order the sequential writes minted
    ///   them (the first write of a key is its first staging).
    /// - `head_` / `tail_` -- per ordinal the first and last item of the key's
    ///   chain (`-1` = empty); appending at the tail keeps arrival order.
    /// - `items_` -- the chain nodes.
    ///
    /// The section carries its own `DirtyState`: it is never serialized, so
    /// its writes must not mark the LB dirty. `keyCount_` / `itemCount_` are
    /// plain integers, so `empty()` never touches the arena (safe on a
    /// deloaded LB -- the emptiness assert at the deload seam relies on it).
    /// Single-threaded write side (the install runs under the LB's worker
    /// claim, I-83); no reader during the parallel phases (the flush precedes
    /// them, asserted).
    ///
    /// @invariant `forEachItem(ord)` visits the key's items in the order they
    ///            were staged; `keyAt(ord)` for `ord` ascending is first-touch
    ///            order.
    /// @see `RuleIndexStaging`, `HashRuleIndex::flushRuleIndexStaging`.
    class RuleIndexStagingSection {
    public:
        /// @brief Bind the section to an arena, empty.
        ///
        /// @param arena The arena the section's pages come from (a worker
        ///              slot's gen-scratch arena in production); outlives the
        ///              section.
        explicit RuleIndexStagingSection(LbArena* arena)
            : keys_(arena, &dirty_), head_(arena, &dirty_), tail_(arena, &dirty_),
              items_(arena, &dirty_) {
            assert(arena != nullptr);
        }

        RuleIndexStagingSection(const RuleIndexStagingSection&) = delete;
        RuleIndexStagingSection& operator=(const RuleIndexStagingSection&) = delete;

        /// @brief Number of distinct keys staged (arena-free probe).
        /// @return The key count.
        int32_t keyCount() const { return keyCount_; }

        /// @brief Number of items staged across every key (arena-free probe).
        /// @return The item count.
        int32_t itemCount() const { return itemCount_; }

        /// @brief Whether nothing is staged (arena-free probe).
        /// @return `true` when no item is staged.
        bool empty() const { return itemCount_ == 0; }

        /// @brief Stage one record under a key.
        ///
        /// @details
        /// Interns the key on its first appearance (its ordinal is the next
        /// one) and appends the item at the tail of the key's chain. The key
        /// bytes are copied, so the caller's buffer may die on return.
        ///
        /// @param keyBytes The cold map's key bytes (the map's `Codec<K>`
        ///                 encoding), `len > 0`.
        /// @param owner    The record, a packed `RuleOwner` word.
        /// @return The key's ordinal (`>= 1`).
        int32_t stage(StrSpan keyBytes, int64_t owner) {
            assert(keyBytes.len > 0 && "RuleIndexStagingSection::stage: empty key");
            const int32_t ord = keys_.mint(keyBytes);
            assert(ord >= 1 && ord <= keyCount_ + 1
                && "RuleIndexStagingSection::stage: interner ordinal out of sequence");
            if (ord == keyCount_ + 1) {
                head_.push_back(-1);
                tail_.push_back(-1);
                ++keyCount_;
            }
            StagedRuleItem it;
            it.next = -1;
            it.owner = owner;
            const int32_t node = items_.size();
            items_.push_back(it);
            const int32_t last = tail_[ord - 1];
            if (last < 0) {
                head_.setAt(ord - 1, node);
            } else {
                StagedRuleItem prev = items_[last];
                assert(prev.next == -1
                    && "RuleIndexStagingSection::stage: chain tail is not the last item");
                prev.next = node;
                items_.setAt(last, prev);
            }
            tail_.setAt(ord - 1, node);
            ++itemCount_;
            return ord;
        }

        /// @brief The key bytes of ordinal @p ord (a view into the interner's
        ///        pool, valid until `clear`).
        /// @param ord A staged ordinal in `[1, keyCount()]`.
        /// @return The key bytes.
        StrSpan keyAt(int32_t ord) const {
            assert(ord >= 1 && ord <= keyCount_
                && "RuleIndexStagingSection::keyAt: ordinal out of range");
            return keys_.keyAt(ord);
        }

        /// @brief The ordinal of a key, `0` when it is not staged.
        /// @param keyBytes The key bytes.
        /// @return The ordinal or `0`.
        int32_t lookup(StrSpan keyBytes) const { return keys_.lookup(keyBytes); }

        /// @brief Visit the items of ordinal @p ord in arrival order.
        ///
        /// @tparam Fn Callable `void(const StagedRuleItem&)`.
        /// @param ord A staged ordinal in `[1, keyCount()]`.
        /// @param fn  The consumer.
        /// @return Nothing.
        template <typename Fn>
        void forEachItem(int32_t ord, Fn fn) const {
            assert(ord >= 1 && ord <= keyCount_
                && "RuleIndexStagingSection::forEachItem: ordinal out of range");
            for (int32_t n = head_[ord - 1]; n >= 0;) {
                const StagedRuleItem it = items_[n];
                fn(it);
                n = it.next;
            }
        }

        /// @brief Forget everything and return every page to the arena.
        /// @return Nothing.
        void clear() {
            keys_.release();
            head_.clear();
            tail_.clear();
            items_.clear();
            keyCount_ = 0;
            itemCount_ = 0;
            dirty_ = DirtyState::Clean;
        }

    private:
        DirtyState dirty_ = DirtyState::Clean;   // declared first: the containers take its address
        ColdHashSet<BytesKeyStore> keys_;
        PagedVector<int32_t> head_;
        PagedVector<int32_t> tail_;
        PagedVector<StagedRuleItem> items_;
        int32_t keyCount_ = 0;
        int32_t itemCount_ = 0;
    };

    /// @brief The two staging sections of one rule index -- one per owner
    ///        map the install writes.
    ///
    /// @details
    /// Section to map: `originals` -> `HashMemory::originals` (the
    /// sorted-unique owner runs; the overall memory only, a premise-pattern
    /// index stages none); `premisePatterns` -> the premise patterns (a
    /// second sorted-unique run map: shape keys carry `u_` slot masks,
    /// pattern keys carry scope-major owners).
    ///
    /// @see `RuleIndexStagingSection`, `RuleStagingRegistry`,
    ///      `HashRuleIndex::flushRuleIndexStaging`.
    struct RuleIndexStaging {
        /// @brief Bind every section to an arena, empty.
        /// @param arena The arena (a worker slot's gen-scratch arena in
        ///              production, a test arena in tests); outlives the staging.
        explicit RuleIndexStaging(LbArena* arena)
            : originals(arena), premisePatterns(arena) {}

        RuleIndexStaging(const RuleIndexStaging&) = delete;
        RuleIndexStaging& operator=(const RuleIndexStaging&) = delete;

        RuleIndexStagingSection originals;
        RuleIndexStagingSection premisePatterns;

        /// @brief The rule index the staged records belong to
        ///        (`nullptr` while empty) — set by `RuleStagingRegistry::acquire`,
        ///        cleared by `clear`; the flush asserts it matches its map.
        const void* boundTo = nullptr;

        /// @brief Whether every section is empty (arena-free probe).
        /// @return `true` when nothing is staged.
        bool empty() const {
            return originals.empty() && premisePatterns.empty();
        }

        /// @brief Forget every section's records, return their pages, unbind.
        /// @return Nothing.
        void clear() {
            originals.clear();
            premisePatterns.clear();
            boundTo = nullptr;
        }
    };

    /// @brief The per-worker-slot staging registry: a fixed pool of
    ///        `RuleIndexStaging` objects per gen-scratch slot, each bound to
    ///        the rule index it currently serves.
    ///
    /// @details
    /// Mirrors `ScratchArenaRegistry` (a `std::deque` for stable addresses,
    /// one program-start allocation). A window's installs `acquire` the
    /// staging bound to their target index — or an empty one, which they
    /// bind — and the window's closer flushes every bound staging of the slot
    /// (`HashRuleIndex::flushRuleIndexStaging`). An install may nest
    /// deposits into other LBs (an integration seed, a copy equality at an
    /// ancestor), each holding its own index's staging until its exit, so
    /// the pool covers the nesting depth: `kPerSlot` bindings live at once,
    /// the overflow asserts (the Rule-19 tripwire). The slot is the caller's gen-scratch slot
    /// (`WorkerContext::coreId()`, or the registry's last slot at a single-threaded
    /// seam), so the staging rides the same arena the install's other scratch
    /// does and dies with it.
    ///
    /// @invariant At every task end and every seam a reader of the rule
    ///            indexes reaches, every staging of the slot is empty
    ///            (`slotIsEmpty`) — a bound, non-empty staging outside its
    ///            window is a missed flush seam.
    /// @see `RuleIndexStaging`, `ScratchArenaRegistry`, `genScratchArenas`.
    class RuleStagingRegistry {
    public:
        /// @brief Stagings per slot — the bound on simultaneously bound
        ///        indexes (nested installs across LBs times an LB's three
        ///        indexes); overflow asserts.
        static constexpr int32_t kPerSlot = 32;

        /// @brief Create the stagings on the gen-scratch registry's arenas.
        /// @param gen The initialized gen-scratch registry.
        void init(ScratchArenaRegistry& gen) {
            assert(stagings_.empty() && "RuleStagingRegistry::init twice");
            assert(gen.initialized()
                && "RuleStagingRegistry::init before initGenScratchArenas");
            slots_ = gen.slotCount();
            for (unsigned s = 0; s < slots_; ++s)
                for (int32_t i = 0; i < kPerSlot; ++i)
                    stagings_.emplace_back(&gen.forSlot(s));
        }

        /// @brief Whether `init` ran.
        bool initialized() const { return !stagings_.empty(); }

        /// @brief The slot count (the gen-scratch registry's).
        unsigned slotCount() const { return slots_; }

        /// @brief The staging bound to @p hm on @p slot, or an empty one of the
        ///        slot bound to it now — the install's door.
        ///
        /// @param slot The caller's gen-scratch slot.
        /// @param hm   The target rule index (the overall memory or a
        ///             premise-pattern index).
        /// @return The staging serving @p hm; asserts when every staging of
        ///         the slot is bound elsewhere.
        RuleIndexStaging& acquire(unsigned slot, const void* hm) {
            assert(hm != nullptr);
            RuleIndexStaging* free = nullptr;
            for (int32_t i = 0; i < kPerSlot; ++i) {
                RuleIndexStaging& st = at(slot, i);
                if (st.boundTo == hm) return st;
                // Only an unbound staging is free: a bound one — even while
                // still empty — belongs to an open window's frame that will
                // stage into it; bindings change only at window closes.
                if (free == nullptr && st.boundTo == nullptr) free = &st;
            }
            assert(free != nullptr
                && "RuleStagingRegistry::acquire: every staging of the slot holds records for another index - install nesting deeper than kPerSlot");
            free->boundTo = hm;
            return *free;
        }

        /// @brief The staging bound to @p hm on @p slot (possibly still
        ///        empty: an open frame that has not staged yet), or `nullptr`.
        ///
        /// @param slot The caller's gen-scratch slot.
        /// @param hm   The rule index (the overall memory or a
        ///             premise-pattern index).
        /// @return The bound staging, or `nullptr` when none is bound to it.
        RuleIndexStaging* boundTo(unsigned slot, const void* hm) {
            for (int32_t i = 0; i < kPerSlot; ++i) {
                RuleIndexStaging& st = at(slot, i);
                if (st.boundTo == hm) return &st;
            }
            return nullptr;
        }

        /// @brief The i-th staging of a slot (the flush's enumeration).
        /// @param slot The slot; `< slotCount()`.
        /// @param i    `0 <= i < kPerSlot`.
        /// @return The staging.
        RuleIndexStaging& at(unsigned slot, int32_t i) {
            assert(initialized() && slot < slots_ && i >= 0 && i < kPerSlot
                && "RuleStagingRegistry::at out of range");
            return stagings_[static_cast<std::size_t>(slot) * kPerSlot
                             + static_cast<std::size_t>(i)];
        }

        /// @brief Whether every staging of @p slot is empty — the seam probe.
        /// @param slot The slot.
        /// @return `true` when nothing is staged on the slot.
        bool slotIsEmpty(unsigned slot) {
            for (int32_t i = 0; i < kPerSlot; ++i)
                if (!at(slot, i).empty()) return false;
            return true;
        }

    private:
        std::deque<RuleIndexStaging> stagings_;   // deque: stable element addresses
        unsigned slots_ = 0;
    };

    /// @brief The process-wide rule-staging registry, created on first use
    ///        from the initialized gen-scratch registry (a thread-safe
    ///        magic static).
    /// @return The registry.
    inline RuleStagingRegistry& ruleStagings() {
        static RuleStagingRegistry& registry = []() -> RuleStagingRegistry& {
            static RuleStagingRegistry r;
            r.init(genScratchArenas());
            return r;
        }();
        return registry;
    }

    /// @brief Return one slot's string-scratch and request-generation-scratch
    ///        blocks to the pool at the end of the slot's task.
    ///
    /// @details
    /// A scratch arena keeps every block it acquired until `releaseAll`: a
    /// `ScratchScope` rewind or an `ArenaStack` pop frees bytes and pages
    /// inside the held blocks, never the blocks. Without a release at each
    /// task end a slot therefore holds its lifetime high-water for the rest of
    /// the batch. Every executor that runs on a slot calls this at its single exit: the
    /// phase-1 and phase-3 bodies, the phase-2 executor and finalize, and
    /// `proveKernel` for the reserved single-threaded slot at iteration entry
    /// and exit. Both registries release, and both bump their generation, so a
    /// `ScratchString` or container view that escaped the task asserts at its
    /// next access.
    ///
    /// The slot's rule-index stagings ride its gen-scratch arena: every window
    /// flushed and cleared them before this point, so they hold no page.
    ///
    /// @param strings  The string-scratch registry (`scratchArenas()`).
    /// @param gen      The request-generation registry (`genScratchArenas()`).
    /// @param stagings The rule-index staging registry built on `gen`.
    /// @param slot     The slot whose task ended; `< slotCount()` of both
    ///                 registries.
    /// @return Nothing.
    /// @invariant The two registries have the same slot count (production:
    ///            `logicalCores + 1`); the slot's stagings are empty.
    /// @see `ScratchArena`, `ScratchArenaRegistry`, `RuleStagingRegistry`,
    ///      `LbArena::releaseAll`.
    inline void releaseSlotScratch(ScratchArenaRegistry& strings,
                                   ScratchArenaRegistry& gen,
                                   RuleStagingRegistry& stagings,
                                   unsigned slot) {
        assert(strings.slotCount() == gen.slotCount()
            && "releaseSlotScratch: the string and gen registries differ in slot count");
        assert(stagings.slotCount() == gen.slotCount()
            && "releaseSlotScratch: the staging registry is not built on this gen registry");
        assert(stagings.slotIsEmpty(slot)
            && "releaseSlotScratch: staged rule-index writes outlive their window");
        strings.forSlot(slot).releaseAll();
        gen.forSlot(slot).releaseAll();
        if (&gen == &genScratchArenas()) {
            assert(workQueueScratchArenas().initialized()
                && "releaseSlotScratch: workQueueScratchArenas not initialized alongside genScratchArenas");
            assert(workQueueScratchArenas().slotCount() == gen.slotCount()
                && "releaseSlotScratch: the work-queue and gen registries differ in slot count");
            workQueueScratchArenas().forSlot(slot).releaseAll();
        }
    }

}  // namespace gl
