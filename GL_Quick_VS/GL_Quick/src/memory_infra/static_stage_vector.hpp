/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "dirty_state.hpp"
#include "global_memory_manager.hpp"
#include "lb_arena.hpp"
#include "paged_vector.hpp"

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace gl {

    /// @brief Trivially-copyable closure entry queued by parallel workers for the
    ///        post-join `updateGlobal` theorem drain.
    ///
    /// @details Replaces `std::tuple<int, uint64_t, int>` inside
    /// `StaticStageVector<UpdateGlobalTuple>` so the post-join collector queue
    /// stays trivially copyable and wholly inside pool-backed arena pages with
    /// zero heap allocation. Ordering matches `std::tuple<int, uint64_t, int>`
    /// lexicographically: `(auxyIndex, levelsMask, coreId)`.
    ///
    /// @invariant Trivially copyable; suitable for `PagedVector` raw page storage.
    struct UpdateGlobalTuple {
        int auxyIndex = 0;
        uint64_t levelsMask = 0;
        int coreId = 0;

        /// @brief Construct a default zero-initialized closure tuple.
        /// @details Produces the canonical sentinel `(0, 0, 0)` suitable for
        ///          default-constructed `PagedVector` slots prior to assignment.
        /// @return Default-initialized tuple `(0, 0, 0)`.
        UpdateGlobalTuple() = default;

        /// @brief Construct a closure tuple from its three fields.
        /// @details Stores the auxiliary index, premise level bitmask, and
        ///          originating worker slot verbatim without allocation.
        /// @param auxy   Auxiliary conjecture index to update.
        /// @param levels Bitmask of premise levels used by the closure.
        /// @param core   Worker slot identifier that produced the closure.
        /// @return Initialized tuple `(auxy, levels, core)`.
        UpdateGlobalTuple(int auxy, uint64_t levels, int core)
            : auxyIndex(auxy), levelsMask(levels), coreId(core) {}

        /// @brief Lexicographic less-than order matching `std::tuple<int, uint64_t, int>`.
        /// @details Compares `auxyIndex`, then `levelsMask`, then `coreId` so
        ///          barrier sorting matches the previous `std::tuple` order.
        /// @param other Right-hand tuple to compare against.
        /// @return True iff `*this` precedes `other`.
        bool operator<(const UpdateGlobalTuple& other) const {
            if (auxyIndex != other.auxyIndex) return auxyIndex < other.auxyIndex;
            if (levelsMask != other.levelsMask) return levelsMask < other.levelsMask;
            return coreId < other.coreId;
        }

        /// @brief Exact field-wise equality comparison.
        /// @details Returns true only when `auxyIndex`, `levelsMask`, and
        ///          `coreId` all compare equal.
        /// @param other Right-hand tuple to compare against.
        /// @return True iff all three fields match.
        bool operator==(const UpdateGlobalTuple& other) const {
            return auxyIndex == other.auxyIndex
                && levelsMask == other.levelsMask
                && coreId == other.coreId;
        }

        /// @brief Exact field-wise inequality comparison.
        /// @details Logical negation of `operator==`.
        /// @param other Right-hand tuple to compare against.
        /// @return True iff any field differs.
        bool operator!=(const UpdateGlobalTuple& other) const {
            return !(*this == other);
        }
    };
    static_assert(std::is_trivially_copyable<UpdateGlobalTuple>::value,
        "UpdateGlobalTuple must remain trivially copyable for PagedVector");

    /// @brief Pool-backed, zero-heap staging vector for post-join collector queues.
    ///
    /// @details Owns a lazy `LbArena` bound to `lbMemory()` (zero pool blocks
    /// until the first `push_back`), a `DirtyState`, and a `PagedVector<T>`
    /// holding trivially-copyable elements. Provides an in-place iterative
    /// heapsort (`sortWith`) so deterministic barrier ordering runs with zero
    /// heap allocation and zero call-stack recursion.
    ///
    /// @tparam T Trivially-copyable element type (e.g. `Memory*`, `UpdateGlobalTuple`).
    /// @invariant Member order declares `arena_` before `data_` so `data_`
    ///            destructs while `arena_` is still alive.
    /// @see PagedVector, LbArena, UpdateGlobalTuple.
    template <typename T>
    class StaticStageVector {
        static_assert(std::is_trivially_copyable<T>::value,
            "StaticStageVector elements must be trivially copyable");

    public:
        /// @brief Element type exposed for generic helpers.
        using value_type = T;

        /// @brief Construct an empty lazy staging vector bound to `lbMemory()`.
        /// @details Touches no pool blocks and does not require `lbMemory()` to
        ///          be initialized yet.
        /// @return Empty vector holding zero blocks.
        StaticStageVector() = default;

        StaticStageVector(const StaticStageVector&) = delete;
        StaticStageVector& operator=(const StaticStageVector&) = delete;
        StaticStageVector(StaticStageVector&&) = delete;
        StaticStageVector& operator=(StaticStageVector&&) = delete;

        /// @brief Append one element at the tail.
        /// @details Copies @p value into `data_`, allocating a pool page from
        ///          `arena_` lazily only when the current tail page is full.
        /// @param value Element copied into paged pool storage.
        /// @return Nothing.
        void push_back(const T& value) {
            data_.push_back(value);
        }

        /// @brief Construct and append one element at the tail.
        /// @details Materializes `T(args...)` on the stack and appends it to
        ///          `data_` with zero dynamic heap allocation.
        /// @tparam Args Constructor argument types for `T`.
        /// @param args Arguments forwarded to construct `T`.
        /// @return Nothing.
        template <typename... Args>
        void emplace_back(Args&&... args) {
            data_.push_back(T(std::forward<Args>(args)...));
        }

        /// @brief Number of staged elements.
        /// @details Forwards `PagedVector::size()` in O(1) time.
        /// @return Element count in `[0, INT32_MAX]`.
        int32_t size() const {
            return data_.size();
        }

        /// @brief Whether the vector currently holds zero elements.
        /// @details Forwards `PagedVector::empty()` in O(1) time.
        /// @return True iff `size() == 0`.
        bool empty() const {
            return data_.empty();
        }

        /// @brief Read the element at logical index @p index.
        /// @details Bounds-checked inside `PagedVector::operator[]`.
        /// @param index Zero-based index in `[0, size())`.
        /// @return Copy of the element stored at @p index.
        T operator[](int32_t index) const {
            return data_[index];
        }

        /// @brief Overwrite the element at logical index @p index.
        /// @details Bounds-checked inside `PagedVector::setAt`.
        /// @param index Zero-based index in `[0, size())`.
        /// @param value Replacement element value.
        /// @return Nothing.
        void setAt(int32_t index, const T& value) {
            data_.setAt(index, value);
        }

        /// @brief Shrink the vector to @p newSize elements, freeing emptied tail pages.
        /// @details Forwards `PagedVector::truncate(newSize)` without releasing
        ///          arena blocks back to `lbMemory()`.
        /// @param newSize Target count in `[0, size()]`.
        /// @return Nothing.
        void truncate(int32_t newSize) {
            data_.truncate(newSize);
        }

        /// @brief Drop every staged element and free held data pages back to the arena.
        /// @details Keeps arena blocks attached for fast reuse across bursts;
        ///          call `releaseAll()` to return blocks to `lbMemory()`.
        /// @return Nothing.
        void clear() {
            data_.clear();
        }

        /// @brief Drop every staged element and return all arena blocks to `lbMemory()`.
        /// @details Clears `data_`, calls `arena_.releaseAll()`, and resets
        ///          `dirty_` to `DirtyState::Clean`.
        /// @return Nothing.
        void releaseAll() {
            data_.clear();
            arena_.releaseAll();
            dirty_ = DirtyState::Clean;
        }

        /// @brief Pool blocks currently pinned by this vector's arena.
        /// @details Forwards `LbArena::blocksHeld()` for telemetry and tests.
        /// @return Held block count (0 when lazy/released).
        int64_t blocksHeld() const {
            return arena_.blocksHeld();
        }

        /// @brief Live bytes currently held by the underlying paged vector.
        /// @details Forwards `PagedVector::liveBytes()` across data and
        ///          directory pages.
        /// @return Byte count across held data and directory pages.
        int64_t bytesAllocated() const {
            return data_.liveBytes();
        }

        /// @brief Sort elements in place using iterative heapsort with zero heap
        ///        allocation and zero recursion.
        /// @details Deterministic across platforms and safe on non-contiguous
        ///          `PagedVector` storage. Callers needing tie-breaking beyond
        ///          `less` supply a total order comparator.
        /// @tparam Less Strict-weak-order callable `bool(const T&, const T&)`.
        /// @param less Comparator defining the ascending target order.
        /// @return Nothing.
        template <typename Less>
        void sortWith(Less&& less) {
            const int32_t n = data_.size();
            if (n <= 1) return;

            auto siftDown = [&](int32_t root, int32_t heapSize) {
                const T rootVal = data_[root];
                int32_t hole = root;
                while (true) {
                    const int64_t left64 = static_cast<int64_t>(hole) * 2 + 1;
                    if (left64 >= heapSize) break;
                    int32_t child = static_cast<int32_t>(left64);
                    T childVal = data_[child];
                    if (child + 1 < heapSize) {
                        const T rightVal = data_[child + 1];
                        if (less(childVal, rightVal)) {
                            ++child;
                            childVal = rightVal;
                        }
                    }
                    if (!less(rootVal, childVal)) break;
                    data_.setAt(hole, childVal);
                    hole = child;
                }
                if (hole != root) data_.setAt(hole, rootVal);
            };

            for (int32_t start = (n - 2) / 2; start >= 0; --start) {
                siftDown(start, n);
            }
            for (int32_t end = n - 1; end > 0; --end) {
                const T maxVal = data_[0];
                data_.setAt(0, data_[end]);
                data_.setAt(end, maxVal);
                siftDown(0, end);
            }
        }

    private:
        LbArena arena_{ &lbMemory() };
        DirtyState dirty_{ DirtyState::Clean };
        PagedVector<T> data_{ &arena_, &dirty_ };
    };

} // namespace gl
