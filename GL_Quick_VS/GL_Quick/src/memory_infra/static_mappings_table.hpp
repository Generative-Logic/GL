/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "global_memory_manager.hpp"
#include "lb_arena.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace gl {

    /// @brief Descriptor for one `(sourceSize, targetSize)` block of flattened
    ///        mixed-radix argument mappings inside `StaticMappingsTable`.
    ///
    /// @details Rows are laid out contiguously in the owning table's `values_`
    /// array starting at `offset`, with `rowCount` rows each of length `rowLen`
    /// (`targetSize ^ sourceSize` rows in Python `itertools.product` order).
    ///
    /// @invariant `offset >= 0`, `rowCount >= 0`, `rowLen >= 0`.
    struct StaticMappingSlice {
        int32_t offset = 0;
        int32_t rowCount = 0;
        int32_t rowLen = 0;
    };
    static_assert(std::is_trivially_copyable<StaticMappingSlice>::value,
        "StaticMappingSlice must remain trivially copyable");

    /// @brief Pool-backed, zero-heap flat table holding all finite argument
    ///        mappings for `1 <= i < maxSourceSize`, `1 <= j < maxTargetSize`.
    ///
    /// @details Replaces `std::map<int64_t, std::vector<std::vector<int>>>`
    /// (`allMappingsAna`) with a lazy `LbArena` bound to `staticMemory()` and two
    /// contiguous arrays: `slices_` (O(1) lookup by `(i, j)`) and `values_`
    /// (packed `int` entries). Allocations larger than one arena block route
    /// transparently through `LbArena::allocLarge` on `runMemory()`, which shares
    /// `staticMemory()`'s block size.
    ///
    /// @invariant Holds zero pool blocks before the first non-empty `build` and
    ///            after `clear()`. Read-only during parallel execution phases.
    /// @see StaticMappingSlice, LbArena, ProverInitialization::generateAllMappings.
    class StaticMappingsTable {
    public:
        /// @brief Construct an empty lazy mappings table bound to `staticMemory()`.
        /// @details Touches no pool blocks until a non-empty `build`.
        /// @return Empty table with zero blocks held.
        StaticMappingsTable() = default;

        StaticMappingsTable(const StaticMappingsTable&) = delete;
        StaticMappingsTable& operator=(const StaticMappingsTable&) = delete;
        StaticMappingsTable(StaticMappingsTable&&) = delete;
        StaticMappingsTable& operator=(StaticMappingsTable&&) = delete;

        /// @brief Build all mixed-radix mappings for `1 <= i < maxSourceSize`
        ///        and `1 <= j < maxTargetSize`.
        /// @details Clears any prior table first. Two-pass exact sizing checks
        ///          32-bit overflow before allocating `slices_` and `values_`
        ///          from the arena. Matches `ProverInitialization::generateAllMappings`
        ///          row-for-row: leftmost position changes slowest, rightmost fastest.
        /// @param maxSourceSize Exclusive upper bound on domain size (`>= 1`).
        /// @param maxTargetSize Exclusive upper bound on target size (`>= 1`).
        /// @return Nothing.
        void build(int maxSourceSize, int maxTargetSize) {
            assert(maxSourceSize >= 1 && "StaticMappingsTable::build: maxSourceSize must be >= 1");
            assert(maxTargetSize >= 1 && "StaticMappingsTable::build: maxTargetSize must be >= 1");
            clear();
            maxSourceSize_ = maxSourceSize;
            maxTargetSize_ = maxTargetSize;

            const int64_t rowsI = static_cast<int64_t>(maxSourceSize - 1);
            const int64_t colsJ = static_cast<int64_t>(maxTargetSize - 1);
            if (rowsI == 0 || colsJ == 0) return;

            const int64_t sliceCount64 = rowsI * colsJ;
            assert(sliceCount64 <= std::numeric_limits<int32_t>::max()
                && "StaticMappingsTable::build: slice count exceeds int32");
            const int64_t sliceBytes64 = sliceCount64 * static_cast<int64_t>(sizeof(StaticMappingSlice));
            assert(sliceBytes64 <= std::numeric_limits<int32_t>::max()
                && "StaticMappingsTable::build: slice bytes exceed int32");

            int64_t totalValues64 = 0;
            for (int i = 1; i < maxSourceSize; ++i) {
                for (int j = 1; j < maxTargetSize; ++j) {
                    int64_t total = 1;
                    for (int t = 0; t < i; ++t) {
                        assert(total <= std::numeric_limits<int64_t>::max() / j
                            && "StaticMappingsTable::build: j^i overflows int64");
                        total *= j;
                    }
                    assert(total <= std::numeric_limits<int32_t>::max()
                        && "StaticMappingsTable::build: slice rowCount exceeds int32");
                    assert(total <= std::numeric_limits<int64_t>::max() / i
                        && "StaticMappingsTable::build: slice value count overflows int64");
                    const int64_t sliceVals = total * i;
                    assert(totalValues64 <= std::numeric_limits<int32_t>::max() - sliceVals
                        && "StaticMappingsTable::build: totalValues exceeds int32");
                    totalValues64 += sliceVals;
                }
            }
            const int64_t valueBytes64 = totalValues64 * static_cast<int64_t>(sizeof(int));
            assert(valueBytes64 <= std::numeric_limits<int32_t>::max()
                && "StaticMappingsTable::build: value bytes exceed int32");

            const ArenaOffset slicesOff = arena_.alloc(
                static_cast<int32_t>(sliceBytes64), static_cast<int32_t>(alignof(StaticMappingSlice)));
            const ArenaOffset valuesOff = arena_.alloc(
                static_cast<int32_t>(valueBytes64), static_cast<int32_t>(alignof(int)));
            slices_ = reinterpret_cast<StaticMappingSlice*>(arena_.resolve(slicesOff));
            values_ = reinterpret_cast<int*>(arena_.resolve(valuesOff));
            sliceCount_ = static_cast<int32_t>(sliceCount64);
            totalValues_ = static_cast<int32_t>(totalValues64);
            bytesUsed_ = sliceBytes64 + valueBytes64;

            int32_t cursor = 0;
            int32_t sIdx = 0;
            for (int i = 1; i < maxSourceSize; ++i) {
                for (int j = 1; j < maxTargetSize; ++j) {
                    int32_t total = 1;
                    for (int t = 0; t < i; ++t) total *= j;
                    slices_[sIdx++] = StaticMappingSlice{ cursor, total, i };
                    for (int32_t rowIdx = 0; rowIdx < total; ++rowIdx) {
                        int32_t rem = rowIdx;
                        int* dst = values_ + cursor;
                        for (int pos = i - 1; pos >= 0; --pos) {
                            dst[pos] = rem % j;
                            rem /= j;
                        }
                        cursor += i;
                    }
                }
            }
            assert(sIdx == sliceCount_ && "StaticMappingsTable::build: slice fill count mismatch");
            assert(cursor == totalValues_ && "StaticMappingsTable::build: value fill count mismatch");
        }

        /// @brief Look up the mapping slice for `(i, j)` in O(1) time.
        /// @details Returns `nullptr` when unbuilt or when @p i or @p j lies
        ///          outside `[1, maxSourceSize_)` / `[1, maxTargetSize_)`.
        /// @param i Domain size (number of positions to substitute).
        /// @param j Target size (number of equivalence-class members).
        /// @return Pointer to the slice descriptor, or `nullptr` when unbuilt or out of range.
        const StaticMappingSlice* find(int i, int j) const {
            if (slices_ == nullptr) return nullptr;
            if (i < 1 || i >= maxSourceSize_ || j < 1 || j >= maxTargetSize_) return nullptr;
            const int64_t idx = static_cast<int64_t>(i - 1) * (maxTargetSize_ - 1) + (j - 1);
            assert(idx >= 0 && idx < sliceCount_);
            return &slices_[idx];
        }

        /// @brief Return a pointer to row @p rowIdx within @p slice.
        /// @details Asserts that `values_` is populated and `0 <= rowIdx < slice.rowCount`.
        /// @param slice  Descriptor previously returned by `find`.
        /// @param rowIdx Zero-based row index in `[0, slice.rowCount)`.
        /// @return Contiguous pointer to `slice.rowLen` target indices.
        const int* row(const StaticMappingSlice& slice, int32_t rowIdx) const {
            assert(values_ != nullptr && "StaticMappingsTable::row on empty table");
            assert(rowIdx >= 0 && rowIdx < slice.rowCount
                && "StaticMappingsTable::row: rowIdx out of range");
            return values_ + slice.offset + static_cast<int64_t>(rowIdx) * slice.rowLen;
        }

        /// @brief Exact structural and content equality comparison.
        /// @details Compares dimensions, slice counts, value counts, and raw
        ///          `memcmp` contents of `slices_` and `values_`.
        /// @param other Table to compare against.
        /// @return True iff bounds, slice descriptors, and all mapping values match.
        bool operator==(const StaticMappingsTable& other) const {
            if (maxSourceSize_ != other.maxSourceSize_
                || maxTargetSize_ != other.maxTargetSize_
                || sliceCount_ != other.sliceCount_
                || totalValues_ != other.totalValues_) {
                return false;
            }
            if (sliceCount_ > 0) {
                if (std::memcmp(slices_, other.slices_,
                        static_cast<std::size_t>(sliceCount_) * sizeof(StaticMappingSlice)) != 0) {
                    return false;
                }
            }
            if (totalValues_ > 0) {
                if (std::memcmp(values_, other.values_,
                        static_cast<std::size_t>(totalValues_) * sizeof(int)) != 0) {
                    return false;
                }
            }
            return true;
        }

        /// @brief Structural and content inequality comparison.
        /// @details Logical negation of `operator==`.
        /// @param other Table to compare against.
        /// @return True iff `*this` and `other` differ.
        bool operator!=(const StaticMappingsTable& other) const {
            return !(*this == other);
        }

        /// @brief Release all mapping storage back to `staticMemory()` / `runMemory()`.
        /// @details Zeroes bounds, pointers, counts, and `bytesUsed_` before
        ///          invoking `arena_.releaseAll()`.
        /// @return Nothing.
        void clear() {
            maxSourceSize_ = 0;
            maxTargetSize_ = 0;
            slices_ = nullptr;
            sliceCount_ = 0;
            values_ = nullptr;
            totalValues_ = 0;
            bytesUsed_ = 0;
            arena_.releaseAll();
        }

        /// @brief Payload bytes currently allocated in the arena.
        /// @details Returns the exact sum of `slices_` and `values_` byte sizes
        ///          recorded during the most recent `build`.
        /// @return Sum of `slices_` and `values_` byte sizes.
        int64_t bytesUsed() const {
            return bytesUsed_;
        }

        /// @brief Pool blocks currently pinned by this table's arena.
        /// @details Forwards `LbArena::blocksHeld()` for telemetry and tests.
        /// @return Held block count (0 when empty/cleared).
        int64_t blocksHeld() const {
            return arena_.blocksHeld();
        }

    private:
        LbArena arena_{ &staticMemory() };
        int32_t maxSourceSize_ = 0;
        int32_t maxTargetSize_ = 0;
        StaticMappingSlice* slices_ = nullptr;
        int32_t sliceCount_ = 0;
        int* values_ = nullptr;
        int32_t totalValues_ = 0;
        int64_t bytesUsed_ = 0;
    };

} // namespace gl
