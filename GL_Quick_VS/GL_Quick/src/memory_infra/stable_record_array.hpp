/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "global_memory_manager.hpp"

#include <cassert>
#include <cstdint>
#include <new>
#include <type_traits>

namespace gl {

    /// @brief Number of growth chunks a `StableRecordArray` can add beyond its
    ///        inline records.
    ///
    /// @details
    /// Chunk `k` holds `kInline << (k + 1)` records, so the array holds
    /// `kInline * (2^(kStableRecordChunks + 1) - 1)` records: more than any
    /// RAM limit can back for a record of even one byte. The RAM limit, not
    /// this count, ends growth ("RAM exhausted" from the run pool).
    inline constexpr int32_t kStableRecordChunks = 30;

    /// @brief An append-only array of fixed-size records whose addresses never
    ///        change, readable without a lock below a published count.
    ///
    /// @details
    /// The first `kInline` records live in the object itself; later records
    /// live in chunks of doubling size, each one contiguous run of blocks
    /// from the run pool (`runMemory()`), charged to the RAM budget and never
    /// moved or freed while the array lives. A record therefore keeps its
    /// address for the array's lifetime, which is what lets a writer publish
    /// a count with a release store while readers on other threads index
    /// every record below the count they acquired. The array has no capacity
    /// of its own; the RAM limit ends growth.
    ///
    /// The array does not count its records: the owner publishes its count.
    /// `slot(i)` is the writer's door, called under the owner's lock for the
    /// next index; it makes the chunk for `i` and returns the record to fill.
    /// `at(i)` is the reader's door for an index below a published count.
    /// Chunks stay allocated when the owner forgets its records (a count reset)
    /// and are reused by later writes.
    ///
    /// @tparam T       The record type: trivially copyable (records are copied
    ///                 and reused in place).
    /// @tparam kInline Records held inline (positive).
    /// @invariant `chunks_[k]` is null or a run of `chunkBlocks_[k]` run-pool
    ///            blocks holding `kInline << (k + 1)` constructed records.
    template <class T, int32_t kInline>
    class StableRecordArray {
        static_assert(kInline > 0, "StableRecordArray: at least one inline record");
        static_assert(std::is_trivially_copyable_v<T>,
            "StableRecordArray: records are copied and reused in place");

    public:
        /// @brief An empty array: the inline records, no chunk.
        ///
        /// @details No memory is drawn until a write passes the inline records.
        ///
        /// @return Nothing.
        StableRecordArray() = default;

        StableRecordArray(const StableRecordArray&) = delete;
        StableRecordArray& operator=(const StableRecordArray&) = delete;

        /// @brief Return every chunk to the run pool.
        ///
        /// @details For an owner that ends before the process does (a unit
        /// test's array). The process-wide registries never call it: they die
        /// at process exit, when the operating system reclaims the run pool's
        /// reservation, as it does every pool's outstanding blocks
        /// (`~GlobalMemoryManager`). Records past the inline ones end here;
        /// the owner's count must be reset with it.
        ///
        /// @return Nothing.
        void releaseChunks() {
            for (int32_t k = 0; k < kStableRecordChunks; ++k) {
                if (chunks_[k] == nullptr) continue;
                runMemory().releaseRun(reinterpret_cast<char*>(chunks_[k]), chunkBlocks_[k],
                    PoolPurpose::Registry);
                chunks_[k] = nullptr;
                chunkBlocks_[k] = 0;
            }
        }

        /// @brief The record at an index, for reading.
        ///
        /// @details The caller reads only below a count it acquired from the
        /// owner's release store; the record and its chunk were written before
        /// that store.
        ///
        /// @param index Record index, >= 0, inside an allocated chunk (asserted).
        /// @return The record.
        const T& at(int32_t index) const {
            if (index < kInline) {
                assert(index >= 0 && "StableRecordArray::at: negative index");
                return inline_[index];
            }
            int32_t chunk = 0;
            int32_t offset = 0;
            locate(index, chunk, offset);
            assert(chunks_[chunk] != nullptr && "StableRecordArray::at: index past every written record");
            return chunks_[chunk][offset];
        }

        /// @brief The record at an index, for the writer.
        ///
        /// @details Makes the chunk holding @p index when it does not exist yet:
        /// one run of contiguous run-pool blocks, every record constructed. The
        /// caller holds the owner's lock and publishes its count after filling
        /// the record.
        ///
        /// @param index Record index, >= 0.
        /// @return The record to fill.
        T& slot(int32_t index) {
            assert(index >= 0 && "StableRecordArray::slot: negative index");
            if (index < kInline) return inline_[index];
            int32_t chunk = 0;
            int32_t offset = 0;
            locate(index, chunk, offset);
            if (chunks_[chunk] == nullptr) makeChunk(chunk);
            return chunks_[chunk][offset];
        }

        /// @brief Number of records the array holds without drawing another
        ///        chunk.
        ///
        /// @details The inline records plus every allocated chunk's records
        /// (the chunks are made in order).
        ///
        /// @return The record count that fits.
        int64_t capacity() const {
            int64_t total = kInline;
            for (int32_t k = 0; k < kStableRecordChunks && chunks_[k] != nullptr; ++k)
                total += static_cast<int64_t>(kInline) << (k + 1);
            return total;
        }

    private:
        /// @brief The chunk and offset of an index past the inline records.
        ///
        /// @details Chunk `k` starts at `kInline * (2^(k + 1) - 1)` and holds
        /// `kInline << (k + 1)` records.
        ///
        /// @param index  Record index, >= kInline.
        /// @param chunk  [out] The chunk.
        /// @param offset [out] The record's position in the chunk.
        /// @return Nothing.
        static void locate(int32_t index, int32_t& chunk, int32_t& offset) {
            int64_t start = kInline;
            int64_t size = static_cast<int64_t>(kInline) * 2;
            chunk = 0;
            while (index >= start + size) {
                start += size;
                size *= 2;
                ++chunk;
            }
            assert(chunk < kStableRecordChunks && "StableRecordArray: index past the chunk table");
            offset = static_cast<int32_t>(index - start);
        }

        /// @brief Draw and construct one chunk.
        /// @param chunk The chunk number.
        /// @return Nothing; sets `chunks_[chunk]` and `chunkBlocks_[chunk]`.
        void makeChunk(int32_t chunk) {
            GlobalMemoryManager& pool = runMemory();
            const int64_t records = static_cast<int64_t>(kInline) << (chunk + 1);
            const int64_t bytes = records * static_cast<int64_t>(sizeof(T));
            const int64_t blockBytes = pool.blockBytes();
            const int64_t blocks = (bytes + blockBytes - 1) / blockBytes;
            assert(blocks <= INT32_MAX && "StableRecordArray: one chunk above the run-pool lease size");
            static_assert(alignof(T) <= 4096, "StableRecordArray: chunks are block aligned");
            char* base = pool.acquireRun(static_cast<int32_t>(blocks), PoolPurpose::Registry);
            T* records0 = reinterpret_cast<T*>(base);
            for (int64_t r = 0; r < records; ++r) ::new (static_cast<void*>(records0 + r)) T();
            chunks_[chunk] = records0;
            chunkBlocks_[chunk] = static_cast<int32_t>(blocks);
        }

        T inline_[kInline];
        T* chunks_[kStableRecordChunks] = {};
        int32_t chunkBlocks_[kStableRecordChunks] = {};
    };

}
