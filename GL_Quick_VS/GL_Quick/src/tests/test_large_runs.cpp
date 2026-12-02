/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// Allocations larger than one block: the contiguous-run pool and the arena
/// and sealed-page paths that spread one allocation over several blocks.

#include "test_harness.hpp"

#include "../memory_infra/global_memory_manager.hpp"
#include "../memory_infra/stable_record_array.hpp"
#include "../memory_infra/lb_arena.hpp"
#include "../memory_infra/ram_budget.hpp"
#include "../memory_infra/sealed_pages.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
    // 1 MiB pool of 256 KiB blocks: the production block size, which the
    // contiguous-run pool shares.
    const gl::StaticMemoryConfig kRunTestCfg{ 1 << 20, 1 << 18 };
    constexpr int32_t kBlock = 1 << 18;

    /// @brief Fill `n` bytes at `p` with a position-dependent pattern.
    void fillPattern(char* p, int64_t n, int salt) {
        for (int64_t i = 0; i < n; ++i)
            p[i] = static_cast<char>((i * 31 + salt) & 0x7F);
    }

    /// @brief Whether `n` bytes at `p` hold the `fillPattern` pattern.
    bool hasPattern(const char* p, int64_t n, int salt) {
        for (int64_t i = 0; i < n; ++i)
            if (p[i] != static_cast<char>((i * 31 + salt) & 0x7F)) return false;
        return true;
    }
}

// A run-directory pool hands out first-fit contiguous runs; the head names
// the length, continuation blocks report zero; returns refund the budget.
// The process's contiguous-run pool: the main pool's block size on the shared
// budget, and a repeated init with the same shape changes nothing.
TEST(large_runs, run_memory_is_initialized_beside_the_main_pool) {
    gl::GlobalMemoryManager& runs = gl::runMemory();
    ASSERT_TRUE(runs.initialized());
    ASSERT_EQ(runs.blockBytes(), gl::staticMemory().blockBytes());
    ASSERT_TRUE(runs.budget() == &gl::ramBudget());
    const int64_t total = runs.totalBlocks();
    gl::initRunMemory({ total * runs.blockBytes(), runs.blockBytes(), runs.pageBytes(),
                        gl::PoolKind::Run, &gl::ramBudget() });
    ASSERT_EQ(runs.totalBlocks(), total);
}

TEST(large_runs, run_pool_first_fit_and_head_lengths) {
    gl::RamBudget budget(int64_t(8) * kBlock);
    gl::GlobalMemoryManager runs;
    runs.init({ int64_t(8) * kBlock, kBlock, 2048, gl::PoolKind::Run, &budget });
    const int64_t directory = runs.blocksInUse();          // the run directory itself
    char* a = runs.acquireRun(3, gl::PoolPurpose::ScratchGen);
    char* b = runs.acquireRun(2, gl::PoolPurpose::Sealed);
    ASSERT_TRUE(runs.contains(a) && runs.contains(b + kBlock));
    ASSERT_EQ(runs.runLengthAt(a), 3);
    ASSERT_EQ(runs.runLengthAt(a + kBlock), 0);
    ASSERT_EQ(runs.runLengthAt(b), 2);
    ASSERT_EQ(runs.blocksInUse(), directory + 5);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Run), (directory + 5) * kBlock);
    runs.releaseRun(a, 3, gl::PoolPurpose::ScratchGen);
    char* c = runs.acquireRun(2, gl::PoolPurpose::ScratchGen);   // first fit: a's place
    ASSERT_TRUE(c == a);
    runs.releaseRun(c, 2, gl::PoolPurpose::ScratchGen);
    runs.releaseRun(b, 2, gl::PoolPurpose::Sealed);
    ASSERT_EQ(runs.blocksInUse(), directory);
    ASSERT_FALSE(runs.contains(nullptr));
}

// One arena allocation of 2.3 blocks is one contiguous object; small bytes
// continue in the run's last block, a rewind keeps the run for reuse, a later
// large allocation goes past it, and releaseAll returns every run whole.
TEST(large_runs, arena_allocation_spreads_over_a_contiguous_run) {
    gl::GlobalMemoryManager pool;
    pool.init(kRunTestCfg);
    gl::GlobalMemoryManager& runs = gl::runMemory();
    const int64_t runsBefore = runs.blocksInUse();
    {
        gl::LbArena a(&pool);
        const int32_t big = 2 * kBlock + kBlock / 3;
        const gl::ArenaOffset o = a.alloc(big);
        ASSERT_EQ(o, static_cast<gl::ArenaOffset>(0));
        char* p = a.resolve(o);
        fillPattern(p, big, 1);
        ASSERT_TRUE(hasPattern(a.resolve(o), big, 1));
        ASSERT_EQ(a.blocksHeld(), int64_t(3));
        ASSERT_EQ(runs.blocksInUse(), runsBefore + 3);
        ASSERT_EQ(pool.blocksInUse(), int64_t(0));

        // A small allocation after the run continues in the run's last block
        // (the run's blocks are ordinary byte-bump blocks of the arena).
        const gl::ArenaOffset s = a.alloc(64);
        ASSERT_TRUE(s >= static_cast<gl::ArenaOffset>(big)
            && s < static_cast<gl::ArenaOffset>(big + 16));
        ASSERT_EQ(pool.blocksInUse(), int64_t(0));
        ASSERT_EQ(a.blocksHeld(), int64_t(3));

        // Rewind to the front: the run is retained and reused by small bytes.
        a.popTo(0);
        const gl::ArenaOffset t = a.alloc(100);
        ASSERT_EQ(t, static_cast<gl::ArenaOffset>(0));
        ASSERT_EQ(runs.blocksInUse(), runsBefore + 3);

        // A second large allocation keeps the first run whole (its blocks
        // still back live bytes) and starts past it.
        const gl::ArenaOffset u = a.alloc(kBlock + 1);
        ASSERT_EQ(u, static_cast<gl::ArenaOffset>(3 * kBlock));
        ASSERT_EQ(pool.blocksInUse(), int64_t(0));
        ASSERT_EQ(runs.blocksInUse(), runsBefore + 5);
        fillPattern(a.resolve(u), kBlock + 1, 2);
        ASSERT_TRUE(hasPattern(a.resolve(u), kBlock + 1, 2));

        a.releaseAll();
        ASSERT_EQ(runs.blocksInUse(), runsBefore);
        ASSERT_EQ(a.blocksHeld(), int64_t(0));

        // After release the arena allocates large again from a clean state.
        const gl::ArenaOffset v = a.alloc(3 * kBlock);
        ASSERT_EQ(v, static_cast<gl::ArenaOffset>(0));
        fillPattern(a.resolve(v), 3 * kBlock, 3);
        ASSERT_TRUE(hasPattern(a.resolve(v), 3 * kBlock, 3));
    }
    // The destructor's releaseAll returned the last run.
    ASSERT_EQ(runs.blocksInUse(), runsBefore);
}

// A sealed page set allocates more than one block through its byte arena and
// returns the run when its pages are freed.
TEST(large_runs, sealed_allocation_spreads_over_a_contiguous_run) {
    gl::GlobalMemoryManager pool;
    pool.init(kRunTestCfg);
    gl::GlobalMemoryManager& runs = gl::runMemory();
    const int64_t runsBefore = runs.blocksInUse();
    gl::SealedPageSet set;
    set.bind(&pool);
    const int32_t big = kBlock + kBlock / 2;
    char* p = set.alloc(big);
    fillPattern(p, big, 4);
    ASSERT_EQ(runs.blocksInUse(), runsBefore + 2);
    set.seal();
    ASSERT_TRUE(hasPattern(p, big, 4));
    set.freePages();
    ASSERT_EQ(runs.blocksInUse(), runsBefore);
    ASSERT_EQ(pool.blocksInUse(), int64_t(0));
}

namespace {
struct SmallRecord {
    int32_t value = -1;
    int32_t twice = -1;
};
struct LargeRecord {
    int64_t value = -1;
    char payload[100 * 1024] = {};
};
}

// Records past the inline ones spread over doubling run-pool chunks; every
// record keeps the address it was written at, and the chunks return to the
// run pool on release.
TEST(large_runs, stable_record_array_grows_in_chunks_with_stable_addresses) {
    gl::GlobalMemoryManager& pool = gl::runMemory();
    const int64_t baseline = pool.blocksInUse();
    {
        gl::StableRecordArray<SmallRecord, 4> records;
        ASSERT_EQ(records.capacity(), int64_t(4));
        const int32_t n = 4 + 8 + 16 + 32 + 3;
        const SmallRecord* firstChunk = nullptr;
        for (int32_t i = 0; i < n; ++i) {
            SmallRecord& r = records.slot(i);
            ASSERT_EQ(r.value, -1);  // a fresh chunk's records are constructed
            r.value = i;
            r.twice = 2 * i;
            if (i == 4) firstChunk = &records.at(4);
        }
        ASSERT_EQ(records.capacity(), int64_t(4 + 8 + 16 + 32 + 64));
        ASSERT_TRUE(firstChunk == &records.at(4));
        for (int32_t i = 0; i < n; ++i) {
            ASSERT_EQ(records.at(i).value, i);
            ASSERT_EQ(records.at(i).twice, 2 * i);
        }
        ASSERT_TRUE(pool.blocksInUse() > baseline);
        records.releaseChunks();
        ASSERT_EQ(records.capacity(), int64_t(4));
        ASSERT_EQ(pool.blocksInUse(), baseline);
    }
    {
        // A chunk larger than one block is one contiguous run.
        gl::StableRecordArray<LargeRecord, 1> records;
        for (int32_t i = 0; i < 1 + 2 + 4; ++i) records.slot(i).value = i;
        for (int32_t i = 0; i < 1 + 2 + 4; ++i) ASSERT_EQ(records.at(i).value, int64_t(i));
        const char* a = reinterpret_cast<const char*>(&records.at(3));
        const char* b = reinterpret_cast<const char*>(&records.at(6));
        ASSERT_EQ(b - a, static_cast<std::ptrdiff_t>(3 * sizeof(LargeRecord)));
        records.releaseChunks();
        ASSERT_EQ(pool.blocksInUse(), baseline);
    }
}
