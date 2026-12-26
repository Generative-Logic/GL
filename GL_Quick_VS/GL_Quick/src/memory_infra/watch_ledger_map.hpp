/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "typed_cold_map.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>

namespace gl {

    /// @brief Arena-backed per-key B+tree set-map for `Memory::negationLedger`
    ///        and `Memory::goalLedger` (`WatchLedger`).
    ///
    /// @details
    /// Replaces the flat CSR `TypedColdSetMap<int64_t, int64_t>` backing store
    /// for the watch ledgers. Under flat CSR, inserting one entry into a
    /// class-scope run shifted every subsequent run across all scopes, causing
    /// quadratic memmove traffic (`257.22` worker-s in `IncubatorFTA4`, `exp29`).
    /// Because `row.nameId` is the predicate name (e.g. `"preorder"`), single
    /// `(scope, predicate)` runs also grow to thousands of entries, so a flat
    /// per-run slice with scalar shifting regressed (`exp30`).
    ///
    /// Each key here owns an iterative, non-recursive B+tree of order `kOrder`
    /// (`32`) stored inside one `PagedVector<Node>` pool on the owning
    /// `LbArena`. Every lookup, `containsValue`, `lowerBoundValue`, and
    /// `insertSorted` uses ascending signed `<` ordering in `O(log_32(runLen))`
    /// with at most a `256`-byte key `memmove` (and up to a `124`-byte child
    /// `memmove` on internal splits/inserts) inside a single stack-copied
    /// `Node` (`392` bytes written back on mutation). Duplicate `insertSorted`
    /// probes read through a `const Node&` without copying. Freed nodes recycle
    /// through a single intrusive `freeNodeHead_` list (`nextLeaf` slot). Zero
    /// heap allocations (Rule 28) and zero recursion
    /// (`check_prover_no_recursion.py`).
    ///
    /// Thread-safety: `valueAt` updates the `mutable` sequential-scan cursor
    /// (`curId_`, `curLeaf_`, `curBase_`) without synchronization; callers must
    /// not invoke `valueAt` concurrently from multiple threads on one instance.
    ///
    /// @invariant For every minted key id `1 <= id <= count()`, `runs_[id - 1]`
    ///            holds a valid height-balanced B+tree of `len` strictly
    ///            ascending (`<`) unique `int64_t` values (`len == 0` iff
    ///            `root == -1` and `firstLeaf == -1` and `height == 0`). Each
    ///            internal node's `keys[i]` equals the exact maximum value in
    ///            subtree `children[i]`. Leaves are linked ascending through
    ///            `nextLeaf`. Packed rebuilds (`buildFromSorted`) may leave a
    ///            trailing node with `len == 1`.
    /// @see `WatchProcessor::importAncestorNegationsForClass`,
    ///      `WatchProcessor::recanonicalizeWatchLedgers`.
    class WatchLedgerMap {
    public:
        static constexpr int32_t kOrder = 32;
        static constexpr int32_t kMaxDepth = 10;

        /// @brief One B+tree node (leaf or internal) in `nodes_`.
        ///
        /// @details For a leaf (`isLeaf == 1`), `keys[0..len)` stores sorted
        ///          unique values and `nextLeaf` chains to the next leaf (`-1`
        ///          at end). For an internal node (`isLeaf == 0`), `keys[i]` is
        ///          the exact maximum value in `children[i]`. For a freed node,
        ///          `nextLeaf` stores the intrusive free-list link.
        struct Node {
            int64_t keys[kOrder];
            int32_t children[kOrder];
            int32_t nextLeaf = -1;
            int16_t len = 0;
            int16_t isLeaf = 0;
        };

        /// @brief Per-key root descriptor stored densely at `runs_[keyId - 1]`.
        ///
        /// @details Empty runs store `root = -1`, `firstLeaf = -1`, `len = 0`,
        ///          `height = 0`.
        struct RunDesc {
            int32_t root = -1;
            int32_t firstLeaf = -1;
            int32_t len = 0;
            int32_t height = 0;
        };

        /// @brief Construct an empty ledger bound to @p arena and @p dirty.
        ///
        /// @details All backing pages (`keys_`, `runs_`, `nodes_`) live on
        ///          @p arena and escalate @p dirty on mutation.
        ///
        /// @param arena Owning logical-block arena; outlives this ledger.
        /// @param dirty Shared aggregate dirty state for @p arena.
        WatchLedgerMap(LbArena* arena, DirtyState* dirty)
            : keys_(arena, dirty), runs_(arena, dirty), nodes_(arena, dirty) {}

        WatchLedgerMap(const WatchLedgerMap&) = delete;
        WatchLedgerMap& operator=(const WatchLedgerMap&) = delete;

        /// @brief Number of distinct keys currently stored.
        ///
        /// @details Equal to both `keys_.count()` and `runs_.size()`.
        ///
        /// @return Key count (`>= 0`).
        int32_t count() const { return keys_.count(); }

        /// @brief Whether the ledger holds zero keys.
        ///
        /// @details Equivalent to `count() == 0`.
        ///
        /// @return `true` when empty.
        bool empty() const { return keys_.count() == 0; }

        /// @brief Decode a minted key id back to its `int64_t` key.
        ///
        /// @details Non-mutating lookup mirroring `TypedColdSet::decodeKey`.
        ///
        /// @param id Minted key id (`1 <= id <= count()`).
        /// @return The stored key.
        int64_t decodeKey(int32_t id) const { return keys_.decodeKey(id); }

        /// @brief Non-minting key probe.
        ///
        /// @details Returns the key's dense 1-based id when present, or `0` on miss.
        ///
        /// @param key Key to probe.
        /// @return Dense id (`>= 1`) or `0`.
        int32_t lookup(int64_t key) const { return keys_.lookup(key); }

        /// @brief Number of live sorted values in key @p id's run.
        ///
        /// @details Reads `runs_[id - 1].len` in constant time.
        ///
        /// @param id Minted key id (`1 <= id <= count()`).
        /// @return Run length (`>= 0`).
        int32_t runLen(int32_t id) const {
            assert(id >= 1 && id <= runs_.size() && "WatchLedgerMap::runLen: id out of range");
            return runs_[id - 1].len;
        }

        /// @brief Total node slots currently allocated in `nodes_` (including free list).
        ///
        /// @details Diagnostic/test accessor confirming node recycling across
        ///          rebuilds without unbounded growth.
        ///
        /// @return Slot count in `nodes_`.
        int32_t nodePoolSize() const { return nodes_.size(); }

        /// @brief Read value @p j inside key @p id's sorted-unique run.
        ///
        /// @details Uses a single-threaded `mutable` leaf cursor so sequential
        ///          walks `0..runLen(id)-1` run in `O(1)` per element.
        ///          Invalidated by any mutation. Callers must not invoke
        ///          `valueAt` concurrently on the same instance without
        ///          external synchronization.
        ///
        /// @param id Minted key id (`1 <= id <= count()`).
        /// @param j  Position in `[0, runLen(id))`.
        /// @return Reference to the stored value (valid until next mutation or reset).
        const int64_t& valueAt(int32_t id, int32_t j) const {
            assert(id >= 1 && id <= runs_.size() && "WatchLedgerMap::valueAt: id out of range");
            const RunDesc r = runs_[id - 1];
            assert(j >= 0 && j < r.len && "WatchLedgerMap::valueAt: index out of range");
            int32_t leaf = r.firstLeaf;
            int32_t base = 0;
            if (curId_ == id && curLeaf_ >= 0 && j >= curBase_) {
                leaf = curLeaf_;
                base = curBase_;
            }
            for (;;) {
                assert(leaf >= 0 && "WatchLedgerMap::valueAt: corrupt leaf chain");
                const Node& n = nodes_[leaf];
                assert(n.isLeaf != 0 && "WatchLedgerMap::valueAt: non-leaf on chain");
                if (j < base + n.len) {
                    curId_ = id;
                    curLeaf_ = leaf;
                    curBase_ = base;
                    return n.keys[j - base];
                }
                base += n.len;
                leaf = n.nextLeaf;
            }
        }

        /// @brief Test whether key @p id's run contains @p value in `O(log_32 N)`.
        ///
        /// @details Pure `const` iterative descent with no cursor mutation.
        ///
        /// @param id    Minted key id (`1 <= id <= count()`).
        /// @param value Value to probe.
        /// @return `true` when present in the run.
        bool containsValue(int32_t id, int64_t value) const {
            int64_t found = 0;
            return lowerBoundValue(id, value, found) && found == value;
        }

        /// @brief Find the smallest value `>= probe` in key @p id's run.
        ///
        /// @details Pure `const` iterative descent in `O(log_32 N)`. Exploits
        ///          the exact subtree-max routing invariant on internal nodes.
        ///
        /// @param id    Minted key id (`1 <= id <= count()`).
        /// @param probe Lower-bound key to search for.
        /// @param out   Receives the first value `>= probe` on a hit.
        /// @return `true` if a value `>= probe` exists in the run.
        bool lowerBoundValue(int32_t id, int64_t probe, int64_t& out) const {
            assert(id >= 1 && id <= runs_.size() && "WatchLedgerMap::lowerBoundValue: id out of range");
            const RunDesc r = runs_[id - 1];
            if (r.len == 0) return false;
            int32_t cur = r.root;
            for (;;) {
                const Node& n = nodes_[cur];
                int32_t lo = 0;
                int32_t hi = n.len;
                while (lo < hi) {
                    const int32_t mid = lo + ((hi - lo) >> 1);
                    if (n.keys[mid] < probe) lo = mid + 1;
                    else hi = mid;
                }
                if (lo >= n.len) return false;
                if (n.isLeaf != 0) {
                    out = n.keys[lo];
                    return true;
                }
                cur = n.children[lo];
            }
        }

        /// @brief Insert @p value into @p key's ascending (`<`) sorted-unique B+tree.
        ///
        /// @details Mints @p key when absent. Descends and checks for
        ///          duplicates through `const Node&` references without copying
        ///          nodes; duplicates return with no write. On leaf or internal
        ///          overflow, splits evenly using stack buffers (`<= 33` keys)
        ///          and propagates the split and subtree-max updates
        ///          iteratively up the path. Ordering is fixed to signed `<`
        ///          to match `lowerBoundValue`, `containsValue`, `assignSet`,
        ///          and `eraseSetIf`.
        ///
        /// @param key   Target ledger key.
        /// @param value Value to insert.
        /// @return The key's dense id (`>= 1`).
        int32_t insertSorted(int64_t key, int64_t value) {
            int32_t id = keys_.lookup(key);
            if (id == 0) {
                curId_ = 0;
                id = keys_.mint(key);
                assert(id == runs_.size() + 1 && "WatchLedgerMap::insertSorted: key/run desync");
                const int32_t leafIdx = allocNode();
                Node leaf{};
                leaf.isLeaf = 1;
                leaf.len = 1;
                leaf.nextLeaf = -1;
                leaf.keys[0] = value;
                nodes_.setAt(leafIdx, leaf);
                runs_.push_back(RunDesc{ leafIdx, leafIdx, 1, 1 });
                return id;
            }
            RunDesc r = runs_[id - 1];
            if (r.len == 0) {
                curId_ = 0;
                const int32_t leafIdx = allocNode();
                Node leaf{};
                leaf.isLeaf = 1;
                leaf.len = 1;
                leaf.nextLeaf = -1;
                leaf.keys[0] = value;
                nodes_.setAt(leafIdx, leaf);
                runs_.setAt(id - 1, RunDesc{ leafIdx, leafIdx, 1, 1 });
                return id;
            }

            int32_t path[kMaxDepth];
            int32_t pos[kMaxDepth];
            int32_t depth = 0;
            int32_t cur = r.root;
            for (;;) {
                const Node& n = nodes_[cur];
                if (n.isLeaf != 0) break;
                assert(depth < kMaxDepth && "WatchLedgerMap::insertSorted: tree depth exceeded");
                int32_t lo = 0;
                int32_t hi = n.len;
                while (lo < hi) {
                    const int32_t mid = lo + ((hi - lo) >> 1);
                    if (n.keys[mid] < value) lo = mid + 1;
                    else hi = mid;
                }
                if (lo == n.len) lo = n.len - 1;
                path[depth] = cur;
                pos[depth] = lo;
                ++depth;
                cur = n.children[lo];
            }

            int32_t lo = 0;
            {
                const Node& leafRef = nodes_[cur];
                int32_t hi = leafRef.len;
                while (lo < hi) {
                    const int32_t mid = lo + ((hi - lo) >> 1);
                    if (leafRef.keys[mid] < value) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < leafRef.len && !(value < leafRef.keys[lo])) {
                    return id;
                }
            }

            Node leaf = nodes_[cur];
            curId_ = 0;
            if (leaf.len < kOrder) {
                const int32_t moveN = leaf.len - lo;
                if (moveN > 0) {
                    std::memmove(&leaf.keys[lo + 1], &leaf.keys[lo],
                        static_cast<std::size_t>(moveN) * sizeof(int64_t));
                }
                leaf.keys[lo] = value;
                ++leaf.len;
                nodes_.setAt(cur, leaf);
                if (lo == leaf.len - 1) {
                    propagateMaxUp(path, pos, depth, value);
                }
                ++r.len;
                runs_.setAt(id - 1, r);
                return id;
            }

            // Leaf split: kOrder + 1 keys divided leftN / rightN.
            int64_t tmpKeys[kOrder + 1];
            if (lo > 0) {
                std::memcpy(tmpKeys, leaf.keys,
                    static_cast<std::size_t>(lo) * sizeof(int64_t));
            }
            tmpKeys[lo] = value;
            if (lo < kOrder) {
                std::memcpy(tmpKeys + lo + 1, leaf.keys + lo,
                    static_cast<std::size_t>(kOrder - lo) * sizeof(int64_t));
            }
            const int32_t leftN = (kOrder + 1) / 2;
            const int32_t rightN = (kOrder + 1) - leftN;
            const int32_t rightIdx = allocNode();
            Node right{};
            right.isLeaf = 1;
            right.len = static_cast<int16_t>(rightN);
            right.nextLeaf = leaf.nextLeaf;
            std::memcpy(right.keys, tmpKeys + leftN,
                static_cast<std::size_t>(rightN) * sizeof(int64_t));
            leaf.len = static_cast<int16_t>(leftN);
            leaf.nextLeaf = rightIdx;
            std::memcpy(leaf.keys, tmpKeys,
                static_cast<std::size_t>(leftN) * sizeof(int64_t));
            nodes_.setAt(cur, leaf);
            nodes_.setAt(rightIdx, right);

            int32_t leftChild = cur;
            int64_t leftMax = leaf.keys[leftN - 1];
            int32_t rightChild = rightIdx;
            int64_t rightMax = right.keys[rightN - 1];
            bool splitPending = true;
            for (int32_t d = depth - 1; d >= 0; --d) {
                const int32_t pIdx = path[d];
                const int32_t s = pos[d];
                Node p = nodes_[pIdx];
                p.keys[s] = leftMax;
                if (p.len < kOrder) {
                    const int32_t moveN = p.len - (s + 1);
                    if (moveN > 0) {
                        std::memmove(&p.keys[s + 2], &p.keys[s + 1],
                            static_cast<std::size_t>(moveN) * sizeof(int64_t));
                        std::memmove(&p.children[s + 2], &p.children[s + 1],
                            static_cast<std::size_t>(moveN) * sizeof(int32_t));
                    }
                    p.keys[s + 1] = rightMax;
                    p.children[s + 1] = rightChild;
                    ++p.len;
                    nodes_.setAt(pIdx, p);
                    splitPending = false;
                    if (s + 1 == p.len - 1) {
                        propagateMaxUp(path, pos, d, rightMax);
                    }
                    break;
                }
                int64_t iKeys[kOrder + 1];
                int32_t iChildren[kOrder + 1];
                std::memcpy(iKeys, p.keys,
                    static_cast<std::size_t>(s + 1) * sizeof(int64_t));
                std::memcpy(iChildren, p.children,
                    static_cast<std::size_t>(s + 1) * sizeof(int32_t));
                iKeys[s + 1] = rightMax;
                iChildren[s + 1] = rightChild;
                const int32_t tailN = kOrder - (s + 1);
                if (tailN > 0) {
                    std::memcpy(iKeys + s + 2, p.keys + s + 1,
                        static_cast<std::size_t>(tailN) * sizeof(int64_t));
                    std::memcpy(iChildren + s + 2, p.children + s + 1,
                        static_cast<std::size_t>(tailN) * sizeof(int32_t));
                }
                const int32_t newRightIdx = allocNode();
                Node newRight{};
                newRight.isLeaf = 0;
                newRight.nextLeaf = -1;
                newRight.len = static_cast<int16_t>(rightN);
                std::memcpy(newRight.keys, iKeys + leftN,
                    static_cast<std::size_t>(rightN) * sizeof(int64_t));
                std::memcpy(newRight.children, iChildren + leftN,
                    static_cast<std::size_t>(rightN) * sizeof(int32_t));
                p.len = static_cast<int16_t>(leftN);
                std::memcpy(p.keys, iKeys,
                    static_cast<std::size_t>(leftN) * sizeof(int64_t));
                std::memcpy(p.children, iChildren,
                    static_cast<std::size_t>(leftN) * sizeof(int32_t));
                nodes_.setAt(pIdx, p);
                nodes_.setAt(newRightIdx, newRight);
                leftChild = pIdx;
                leftMax = p.keys[leftN - 1];
                rightChild = newRightIdx;
                rightMax = newRight.keys[rightN - 1];
            }
            if (splitPending) {
                const int32_t newRootIdx = allocNode();
                Node nr{};
                nr.isLeaf = 0;
                nr.nextLeaf = -1;
                nr.len = 2;
                nr.keys[0] = leftMax;
                nr.children[0] = leftChild;
                nr.keys[1] = rightMax;
                nr.children[1] = rightChild;
                nodes_.setAt(newRootIdx, nr);
                r.root = newRootIdx;
                ++r.height;
                assert(r.height <= kMaxDepth && "WatchLedgerMap::insertSorted: tree height exceeded");
            }
            ++r.len;
            runs_.setAt(id - 1, r);
            return id;
        }

        /// @brief Replace @p key's run with @p m strictly sorted unique values.
        ///
        /// @details Recycles the old subtree iteratively and constructs a
        ///          packed bottom-up B+tree in `O(m)` time with zero heap or
        ///          scratch allocations by temporarily linking each internal
        ///          level through `nextLeaf`.
        ///
        /// @param key  Target ledger key.
        /// @param vals Pointer to @p m ascending unique values (may be `nullptr` when `m == 0`).
        /// @param m    Value count (`>= 0`).
        /// @return The key's dense id (`>= 1`).
        int32_t assignSet(int64_t key, const int64_t* vals, int32_t m) {
            assert(m >= 0 && (m == 0 || vals != nullptr)
                && "WatchLedgerMap::assignSet: null buffer with non-zero length");
#ifndef NDEBUG
            for (int32_t j = 1; j < m; ++j) {
                assert(vals[j - 1] < vals[j]
                    && "WatchLedgerMap::assignSet: values must be strictly sorted and unique");
            }
#endif
            curId_ = 0;
            int32_t id = keys_.lookup(key);
            if (id != 0) {
                const RunDesc old = runs_[id - 1];
                freeSubtree(old.root, old.height);
                const RunDesc built = buildFromSorted([&](int32_t i) { return vals[i]; }, m);
                runs_.setAt(id - 1, built);
                return id;
            }
            id = keys_.mint(key);
            assert(id == runs_.size() + 1 && "WatchLedgerMap::assignSet: key/run desync");
            const RunDesc built = buildFromSorted([&](int32_t i) { return vals[i]; }, m);
            runs_.push_back(built);
            return id;
        }

        /// @brief Remove every key accepted by @p pred and rebuild densely.
        ///
        /// @details Returns `0` with no mutation when no key matches. Otherwise
        ///          stages surviving keys and sorted leaf values in @p scratch,
        ///          clears the ledger, and rebuilds packed B+trees in surviving
        ///          id order so `1..count()` stay contiguous.
        ///
        /// @tparam Pred Callable `bool(int64_t)`.
        /// @param pred    Predicate accepting keys to erase.
        /// @param scratch Transient arena used only when at least one key is erased.
        /// @return Number of keys removed.
        template <typename Pred>
        int32_t eraseSetIf(Pred pred, LbArena& scratch) {
            const int32_t oldCount = keys_.count();
            if (oldCount == 0) return 0;
            bool anyErased = false;
            for (int32_t id = 1; id <= oldCount; ++id) {
                if (pred(keys_.decodeKey(id))) {
                    anyErased = true;
                    break;
                }
            }
            if (!anyErased) return 0;

            DirtyState sDirty = DirtyState::Clean;
            PagedVector<int64_t> keepKeys(&scratch, &sDirty);
            PagedVector<int32_t> keepLens(&scratch, &sDirty);
            PagedVector<int64_t> keepVals(&scratch, &sDirty);
            for (int32_t id = 1; id <= oldCount; ++id) {
                const int64_t k = keys_.decodeKey(id);
                if (pred(k)) continue;
                const RunDesc r = runs_[id - 1];
                keepKeys.push_back(k);
                keepLens.push_back(r.len);
                int32_t leaf = r.firstLeaf;
                int32_t copied = 0;
                while (leaf >= 0) {
                    const Node& n = nodes_[leaf];
                    for (int32_t j = 0; j < n.len; ++j) keepVals.push_back(n.keys[j]);
                    copied += n.len;
                    leaf = n.nextLeaf;
                }
                assert(copied == r.len && "WatchLedgerMap::eraseSetIf: leaf chain length mismatch");
            }

            const int32_t keptCount = keepKeys.size();
            resetToFresh();
            int32_t cursor = 0;
            for (int32_t i = 0; i < keptCount; ++i) {
                const int32_t len = keepLens[i];
                const int32_t id = keys_.mint(keepKeys[i]);
                assert(id == i + 1 && "WatchLedgerMap::eraseSetIf: rebuild id desync");
                const RunDesc built = buildFromSorted([&](int32_t j) { return keepVals[cursor + j]; }, len);
                cursor += len;
                runs_.push_back(built);
            }
            assert(cursor == keepVals.size() && "WatchLedgerMap::eraseSetIf: cursor desync");
            return oldCount - keptCount;
        }

        /// @brief Wholesale reset to empty, releasing all arena pages.
        ///
        /// @details Invalidates every minted id and empties the node free list.
        void resetToFresh() {
            keys_.resetToFresh();
            runs_.clear();
            nodes_.clear();
            freeNodeHead_ = -1;
            curId_ = 0;
            curLeaf_ = -1;
            curBase_ = 0;
            assert(keys_.count() == 0 && runs_.empty() && nodes_.empty()
                && "WatchLedgerMap::resetToFresh: left residual state");
        }

    private:
        /// @brief Allocate one node slot, recycling from `freeNodeHead_` when possible.
        ///
        /// @details Appends a zeroed node to `nodes_` when the free list is empty.
        ///
        /// @return Valid index in `nodes_`.
        int32_t allocNode() {
            if (freeNodeHead_ >= 0) {
                const int32_t idx = freeNodeHead_;
                assert(idx >= 0 && idx < nodes_.size() && "WatchLedgerMap::allocNode: corrupt free head");
                freeNodeHead_ = nodes_[idx].nextLeaf;
                return idx;
            }
            assert(nodes_.size() < std::numeric_limits<int32_t>::max()
                && "WatchLedgerMap::allocNode: node pool exceeds int32");
            const int32_t idx = nodes_.size();
            Node empty{};
            nodes_.push_back(empty);
            return idx;
        }

        /// @brief Return node @p idx to the intrusive free list.
        ///
        /// @details Overwrites `nextLeaf` with the previous free-list head.
        ///
        /// @param idx Valid node index in `nodes_`.
        void freeNode(int32_t idx) {
            assert(idx >= 0 && idx < nodes_.size() && "WatchLedgerMap::freeNode: index out of range");
            Node recycled{};
            recycled.nextLeaf = freeNodeHead_;
            nodes_.setAt(idx, recycled);
            freeNodeHead_ = idx;
        }

        /// @brief Iteratively free every node in a subtree rooted at @p root.
        ///
        /// @details Uses a bounded stack of size `kMaxDepth` (no recursion).
        ///
        /// @param root   Subtree root index (`-1` for empty).
        /// @param height Subtree height (`0` for empty).
        void freeSubtree(int32_t root, int32_t height) {
            assert(((root < 0) == (height == 0))
                && "WatchLedgerMap::freeSubtree: mismatched root and height");
            if (root < 0) return;
            if (height == 1) {
                freeNode(root);
                return;
            }
            int32_t stack[kMaxDepth];
            int32_t nextChild[kMaxDepth];
            int32_t sp = 0;
            stack[sp] = root;
            nextChild[sp] = 0;
            ++sp;
            while (sp > 0) {
                const int32_t cur = stack[sp - 1];
                const int32_t ci = nextChild[sp - 1];
                int32_t child = -1;
                bool descend = false;
                {
                    const Node& n = nodes_[cur];
                    if (n.isLeaf == 0 && ci < n.len) {
                        child = n.children[ci];
                        descend = true;
                    }
                }
                if (descend) {
                    nextChild[sp - 1] = ci + 1;
                    assert(sp < kMaxDepth && "WatchLedgerMap::freeSubtree: depth exceeded");
                    stack[sp] = child;
                    nextChild[sp] = 0;
                    ++sp;
                } else {
                    --sp;
                    freeNode(cur);
                }
            }
        }

        /// @brief Propagate a strictly larger subtree maximum upward along @p path.
        ///
        /// @details Stops as soon as an updated slot is not the parent's
        ///          rightmost child. Reads through `const Node&` first so
        ///          unchanged ancestors are not copied or written back.
        ///
        /// @param path   Ancestor node indices from root (`0`) to parent (`depth - 1`).
        /// @param pos    Child slot indices corresponding to @p path.
        /// @param depth  Number of valid entries in @p path / @p pos.
        /// @param newMax New maximum value to record.
        void propagateMaxUp(const int32_t* path, const int32_t* pos, int32_t depth,
                            int64_t newMax) {
            for (int32_t d = depth - 1; d >= 0; --d) {
                const int32_t pIdx = path[d];
                const int32_t s = pos[d];
                bool needWrite = false;
                bool isLast = false;
                {
                    const Node& pRef = nodes_[pIdx];
                    needWrite = (pRef.keys[s] < newMax);
                    isLast = (s == pRef.len - 1);
                }
                if (needWrite) {
                    Node p = nodes_[pIdx];
                    p.keys[s] = newMax;
                    nodes_.setAt(pIdx, p);
                }
                if (!isLast) break;
            }
        }

        /// @brief Build a packed B+tree from @p m strictly ascending values in `O(m)`.
        ///
        /// @details Leaves are chained permanently via `nextLeaf`. Internal
        ///          levels borrow `nextLeaf` transiently while linking nodes
        ///          into parent groups of up to `kOrder`, then clear it.
        ///
        /// @tparam ValueAt Callable `int64_t(int32_t)`.
        /// @param get Value accessor for indices `[0, m)`.
        /// @param m   Number of values (`>= 0`).
        /// @return Constructed `RunDesc`.
        template <typename ValueAt>
        RunDesc buildFromSorted(ValueAt get, int32_t m) {
            if (m == 0) return RunDesc{};
            int32_t firstLeaf = -1;
            int32_t prevLeaf = -1;
            int32_t curCount = 0;
            for (int32_t base = 0; base < m; base += kOrder) {
                const int32_t cnt = std::min(kOrder, m - base);
                const int32_t idx = allocNode();
                Node leaf{};
                leaf.isLeaf = 1;
                leaf.len = static_cast<int16_t>(cnt);
                leaf.nextLeaf = -1;
                for (int32_t j = 0; j < cnt; ++j) leaf.keys[j] = get(base + j);
                nodes_.setAt(idx, leaf);
                if (prevLeaf >= 0) {
                    Node prev = nodes_[prevLeaf];
                    prev.nextLeaf = idx;
                    nodes_.setAt(prevLeaf, prev);
                } else {
                    firstLeaf = idx;
                }
                prevLeaf = idx;
                ++curCount;
            }
            int32_t curHead = firstLeaf;
            int32_t height = 1;
            while (curCount > 1) {
                int32_t nextHead = -1;
                int32_t nextTail = -1;
                int32_t nextCount = 0;
                int32_t node = curHead;
                while (node >= 0) {
                    Node parent{};
                    parent.isLeaf = 0;
                    parent.nextLeaf = -1;
                    int32_t j = 0;
                    while (j < kOrder && node >= 0) {
                        int32_t chNext = -1;
                        int64_t chMax = 0;
                        bool chInternal = false;
                        {
                            const Node& ch = nodes_[node];
                            chNext = ch.nextLeaf;
                            chMax = ch.keys[ch.len - 1];
                            chInternal = (ch.isLeaf == 0);
                        }
                        if (chInternal) {
                            Node cleared = nodes_[node];
                            cleared.nextLeaf = -1;
                            nodes_.setAt(node, cleared);
                        }
                        parent.keys[j] = chMax;
                        parent.children[j] = node;
                        node = chNext;
                        ++j;
                    }
                    parent.len = static_cast<int16_t>(j);
                    const int32_t pIdx = allocNode();
                    nodes_.setAt(pIdx, parent);
                    if (nextTail >= 0) {
                        Node prevP = nodes_[nextTail];
                        prevP.nextLeaf = pIdx;
                        nodes_.setAt(nextTail, prevP);
                    } else {
                        nextHead = pIdx;
                    }
                    nextTail = pIdx;
                    ++nextCount;
                }
                curHead = nextHead;
                curCount = nextCount;
                ++height;
                assert(height <= kMaxDepth && "WatchLedgerMap::buildFromSorted: tree height exceeded");
            }
            assert((height == 1 || nodes_[curHead].nextLeaf == -1)
                && "WatchLedgerMap::buildFromSorted: internal root must not retain nextLeaf");
            return RunDesc{ curHead, firstLeaf, m, height };
        }

        TypedColdSet<int64_t> keys_;
        PagedVector<RunDesc> runs_;
        PagedVector<Node> nodes_;
        int32_t freeNodeHead_ = -1;
        mutable int32_t curId_ = 0;
        mutable int32_t curLeaf_ = -1;
        mutable int32_t curBase_ = 0;
    };

}
