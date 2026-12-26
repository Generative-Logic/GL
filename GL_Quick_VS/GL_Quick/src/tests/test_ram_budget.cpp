/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "test_harness.hpp"

#include "../memory_infra/deload_disk_budget.hpp"
#include "../memory_infra/global_memory_manager.hpp"
#include "../memory_infra/ram_budget.hpp"
#include "../parameters.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace {
    // 1 MiB reservation of 256 KiB blocks (4 blocks), as in the static-memory
    // suite; a test attaches its own small budget.
    const gl::StaticMemoryConfig kBudgetTestCfg{ 1 << 20, 1 << 18 };
    constexpr int64_t kBlock = 1 << 18;

    /// @brief Set (or, with an empty value, remove) an environment variable.
    void setEnvironment(const char* name, const char* value) {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        if (value[0] == '\0') unsetenv(name);
        else setenv(name, value, 1);
#endif
    }

    /// @brief A fresh scratch directory under `.debug/`.
    std::filesystem::path freshDirectory(const std::string& name) {
        const std::filesystem::path dir = std::filesystem::path(".debug") / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        return dir;
    }

    /// @brief Write `bytes` zero bytes to `path`.
    void writeZeros(const std::filesystem::path& path, int64_t bytes) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        const std::string zeros(static_cast<std::size_t>(bytes), '\0');
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
}

// A reservation succeeds up to the limit and is refused one byte past it; the
// per-pool split, the total and the peak move together.
TEST(ram_budget, reserve_refuses_past_the_limit_and_tracks_pools) {
    gl::RamBudget budget(3 * kBlock);
    ASSERT_EQ(budget.limitBytes(), 3 * kBlock);
    ASSERT_TRUE(budget.tryReserve(kBlock, gl::RamBudgetPool::Main));
    ASSERT_TRUE(budget.tryReserve(2 * kBlock, gl::RamBudgetPool::Mail));
    ASSERT_FALSE(budget.tryReserve(1, gl::RamBudgetPool::Lb));
    ASSERT_EQ(budget.usedBytes(), 3 * kBlock);
    ASSERT_EQ(budget.freeBytes(), int64_t(0));
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Main), kBlock);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), 2 * kBlock);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Lb), int64_t(0));
    budget.release(2 * kBlock, gl::RamBudgetPool::Mail);
    ASSERT_EQ(budget.usedBytes(), kBlock);
    ASSERT_EQ(budget.peakUsedBytes(), 3 * kBlock);
    budget.release(kBlock, gl::RamBudgetPool::Main);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// Configuring the limit it already has is a no-op; an empty budget takes a
// new limit.
TEST(ram_budget, configure_sets_an_empty_budget_and_repeats_freely) {
    gl::RamBudget budget;
    ASSERT_EQ(budget.limitBytes(), gl::RamBudget::kDefaultLimitBytes);
    budget.configure(int64_t(2) << 30);
    ASSERT_EQ(budget.limitBytes(), int64_t(2) << 30);
    ASSERT_TRUE(budget.tryReserve(kBlock, gl::RamBudgetPool::Main));
    budget.configure(int64_t(2) << 30);
    ASSERT_EQ(budget.limitBytes(), int64_t(2) << 30);
    budget.release(kBlock, gl::RamBudgetPool::Main);
}

// Two pools on one budget: a commit in either lowers both pools' free blocks;
// a returned block stays committed and charged (its own pool can reuse it),
// and a trim refunds it.
TEST(ram_budget, pools_share_one_budget) {
    gl::RamBudget budget(3 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::StaticMemoryConfig mailCfg = kBudgetTestCfg;
    mailCfg.kind = gl::PoolKind::Mail;
    mailCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    gl::GlobalMemoryManager mailPool;
    mainPool.init(mainCfg);
    mailPool.init(mailCfg);
    ASSERT_TRUE(mainPool.budget() == &budget);
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(3));   // budget caps the 4-block reservation
    char* m = mainPool.acquireBlock();
    char* a = mailPool.acquireBlock();
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(1));
    ASSERT_EQ(mailPool.freeBlocks(), int64_t(1));
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), kBlock);
    mailPool.releaseBlock(a);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), kBlock);   // still committed
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(2));   // the mail pool's idle block counts: a relief trims it
    ASSERT_EQ(mailPool.freeBlocks(), int64_t(2));                    // its idle block + 1
    ASSERT_EQ(mailPool.trimIdleBlocks(), kBlock);
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(2));
    mainPool.releaseBlock(m);
    ASSERT_EQ(budget.usedBytes(), kBlock);
    ASSERT_EQ(mainPool.trimIdleBlocks(), kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
    ASSERT_EQ(mainPool.trimIdleBlocks(), int64_t(0));                // nothing idle

    // A pool without a budget reports its reservation's free blocks alone.
    gl::GlobalMemoryManager standalone;
    standalone.init(kBudgetTestCfg);
    ASSERT_TRUE(standalone.budget() == nullptr);
    ASSERT_EQ(standalone.freeBlocks(), int64_t(4));
}

// A grant from a never-deloaded pool runs the valve too, and a grant that does
// not fit keeps running it while it frees memory, then fits: each eviction's
// blocks become idle in the main pool and its trimmer returns them.
TEST(ram_budget, valve_runs_for_any_pool_and_relieves_until_the_grant_fits) {
    gl::RamBudget budget(4 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::StaticMemoryConfig mailCfg = kBudgetTestCfg;
    mailCfg.kind = gl::PoolKind::Mail;
    mailCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    gl::GlobalMemoryManager mailPool;
    mainPool.init(mainCfg);
    mailPool.init(mailCfg);
    char* held[3]{};
    mainPool.acquireBlocks(3, held);                // 1 block free
    int heldCount = 3;
    int calls = 0;
    // The valve plays the steward: each call "evicts" one main-pool block.
    budget.setPressureValve([&] {
        ++calls;
        if (heldCount == 0) return false;
        mainPool.releaseBlock(held[--heldCount]);
        return true;
    }, kBlock);
    char* pair[2]{};
    mailPool.acquireBlocks(2, pair);                // needs 2, 1 free
    ASSERT_EQ(calls, 1);                            // one relief made it fit
    ASSERT_EQ(heldCount, 2);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), 2 * kBlock);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Main), 2 * kBlock);

    char* quad[3]{};
    mailPool.releaseBlocks(pair, 2);                // idle in the mail pool, still charged
    mailPool.acquireBlocks(3, quad);                // reuses the 2, commits 1 of 0 free: one relief
    ASSERT_EQ(calls, 2);
    ASSERT_EQ(heldCount, 1);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), 3 * kBlock);
    budget.setPressureValve(nullptr, 0);
    mailPool.releaseBlocks(quad, 3);
    mainPool.releaseBlock(held[0]);
    ASSERT_EQ(mailPool.trimIdleBlocks() + mainPool.trimIdleBlocks(), 4 * kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// A main-pool grant whose relief evicts logic blocks into the main pool itself:
// the valve stops once the returned blocks cover the grant, and the grant
// measures again and takes them instead of reporting "RAM exhausted".
TEST(ram_budget, evictions_into_the_requesting_pool_cover_its_grant) {
    gl::RamBudget budget(4 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    mainPool.init(mainCfg);
    char* held[4]{};
    mainPool.acquireBlocks(4, held);                // the budget is full
    int heldCount = 4;
    int calls = 0;
    budget.setPressureValve([&] {                   // the steward: one main-pool block per eviction
        ++calls;
        if (heldCount == 0) return false;
        mainPool.releaseBlock(held[--heldCount]);
        return true;
    }, kBlock);
    char* pair[2]{};
    mainPool.acquireBlocks(2, pair);                // needs 2 new blocks; two evictions return 2
    ASSERT_EQ(calls, 2);
    ASSERT_EQ(heldCount, 2);
    ASSERT_TRUE(pair[0] != nullptr && pair[1] != nullptr);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Main), 4 * kBlock);   // nothing new was committed
    ASSERT_EQ(mainPool.blocksInUse(), int64_t(4));
    budget.setPressureValve(nullptr, 0);
    mainPool.releaseBlocks(pair, 2);
    mainPool.releaseBlocks(held, 2);
    ASSERT_EQ(mainPool.trimIdleBlocks(), 4 * kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// The free-memory answer counts the other pools' idle committed blocks: the
// next charge's relief trims them before any eviction.
TEST(ram_budget, free_blocks_count_idle_blocks_of_other_pools) {
    gl::RamBudget budget(4 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::StaticMemoryConfig mailCfg = kBudgetTestCfg;
    mailCfg.kind = gl::PoolKind::Mail;
    mailCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    gl::GlobalMemoryManager mailPool;
    mainPool.init(mainCfg);
    mailPool.init(mailCfg);
    char* mail[3]{};
    mailPool.acquireBlocks(3, mail);
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(1));
    ASSERT_EQ(budget.idleBytesExcept(&mainPool), int64_t(0));
    mailPool.releaseBlocks(mail, 3);                // idle in the mail pool, still charged
    ASSERT_EQ(budget.freeBytes(), kBlock);
    ASSERT_EQ(budget.idleBytesExcept(&mainPool), 3 * kBlock);
    ASSERT_EQ(budget.idleBytesExcept(&mailPool), int64_t(0));
    ASSERT_EQ(budget.idleBytesExcept(nullptr), 3 * kBlock);
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(4));
    ASSERT_EQ(mailPool.freeBlocks(), int64_t(4));   // its own 3 idle blocks + 1 free
    char* pair[2]{};
    mainPool.acquireBlocks(2, pair);                // the relief trims the mail pool's idle blocks
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), int64_t(0));
    ASSERT_EQ(budget.idleBytesExcept(&mainPool), int64_t(0));
    ASSERT_EQ(mainPool.freeBlocks(), int64_t(2));
    mainPool.releaseBlocks(pair, 2);
    ASSERT_EQ(mainPool.trimIdleBlocks(), 2 * kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// Relief runs the other pools' trimmers before any valve, skips the
// requester's own, and stops as soon as the charge fits; with nothing idle the
// valve runs once for the floor and again while the charge does not fit.
TEST(ram_budget, relief_trims_the_other_pools_first) {
    gl::RamBudget budget(4 * kBlock);
    ASSERT_TRUE(budget.tryReserve(4 * kBlock, gl::RamBudgetPool::Mail));
    int64_t idleA = 2 * kBlock;
    int trimsA = 0, trimsB = 0, valves = 0;
    int ownerA = 0, ownerB = 0;
    budget.attachIdleTrimmer(&ownerA, [&] {
        ++trimsA;
        const int64_t released = idleA;
        if (released > 0) budget.release(released, gl::RamBudgetPool::Mail);
        idleA = 0;
        return released;
    }, [&] { return idleA; });
    budget.attachIdleTrimmer(&ownerB, [&] { ++trimsB; return int64_t(0); }, [] { return int64_t(0); });
    budget.setPressureValve([&] { ++valves; return false; }, kBlock);
    ASSERT_EQ(budget.idleBytesExcept(&ownerB), 2 * kBlock);
    budget.relieveBeforeReserve(kBlock, &ownerB);   // wants 2 blocks free: A's trim gives them
    ASSERT_EQ(trimsA, 1);
    ASSERT_EQ(trimsB, 0);                           // the requester's own trimmer is skipped
    ASSERT_EQ(valves, 0);
    ASSERT_EQ(budget.freeBytes(), 2 * kBlock);
    ASSERT_EQ(budget.idleBytesExcept(nullptr), int64_t(0));
    budget.relieveBeforeReserve(4 * kBlock, nullptr);   // nothing idle: the valve runs and frees nothing
    ASSERT_EQ(trimsB, 2);                           // before and after the valve
    ASSERT_EQ(valves, 2);                           // once for the floor, once more while it does not fit
    budget.setPressureValve(nullptr, 0);
    budget.release(2 * kBlock, gl::RamBudgetPool::Mail);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// A charge that does not fit first returns another pool's idle committed
// blocks, before any valve: no eviction is needed while idle memory exists.
TEST(ram_budget, idle_blocks_of_another_pool_return_before_the_valve) {
    gl::RamBudget budget(3 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::StaticMemoryConfig mailCfg = kBudgetTestCfg;
    mailCfg.kind = gl::PoolKind::Mail;
    mailCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    gl::GlobalMemoryManager mailPool;
    mainPool.init(mainCfg);
    mailPool.init(mailCfg);
    int calls = 0;
    budget.setPressureValve([&calls] { ++calls; return false; }, kBlock);
    char* idle[2]{};
    mailPool.acquireBlocks(2, idle);
    mailPool.releaseBlocks(idle, 2);                // 2 idle mail blocks, charged
    char* held[2]{};
    mainPool.acquireBlocks(2, held);                // 1 free: the mail trimmer returns 2
    ASSERT_EQ(calls, 0);
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Mail), int64_t(0));
    ASSERT_EQ(budget.usedBytes(gl::RamBudgetPool::Main), 2 * kBlock);
    budget.setPressureValve(nullptr, 0);
    mainPool.releaseBlocks(held, 2);
    ASSERT_EQ(mainPool.trimIdleBlocks(), 2 * kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// The contiguous-run pool: a returned range stays committed and charged, a
// later lease reuses it without a new charge, and the idle trim refunds it.
TEST(ram_budget, run_pool_idle_blocks_stay_charged_until_trimmed) {
    const gl::PoolPurpose purpose = gl::PoolPurpose::ScratchGen;
    gl::RamBudget budget(16 * kBlock);
    gl::GlobalMemoryManager runs;
    runs.init(gl::StaticMemoryConfig{ 8 * kBlock, kBlock, 2048, gl::PoolKind::Run, &budget });
    const int64_t directory = budget.usedBytes();
    ASSERT_TRUE(directory > 0);
    char* r = runs.acquireRun(3, purpose);
    ASSERT_EQ(budget.usedBytes(), directory + 3 * kBlock);
    runs.releaseRun(r, 3, purpose);
    ASSERT_EQ(budget.usedBytes(), directory + 3 * kBlock);
    ASSERT_EQ(runs.commitment().currentBytes, directory + 3 * kBlock);
    char* s = runs.acquireRun(2, purpose);          // first fit: the committed blocks
    ASSERT_TRUE(s == r);
    ASSERT_EQ(budget.usedBytes(), directory + 3 * kBlock);
    runs.releaseRun(s, 2, purpose);
    ASSERT_EQ(runs.trimIdleBlocks(), 3 * kBlock);
    ASSERT_EQ(budget.usedBytes(), directory);
    ASSERT_EQ(runs.commitment().currentBytes, directory);
    ASSERT_EQ(runs.trimIdleBlocks(), int64_t(0));
    char* t = runs.acquireRun(1, purpose);          // recommits and charges again
    ASSERT_EQ(budget.usedBytes(), directory + kBlock);
    runs.releaseRun(t, 1, purpose);
    ASSERT_EQ(runs.trimIdleBlocks(), kBlock);
}

// relieveBeforeReserve returns true when headroom exists or relief frees memory,
// and false when neither trimmers nor the pressure valve release anything.
TEST(ram_budget, relieve_before_reserve_reports_progress_and_exhaustion) {
    gl::RamBudget budget(4 * kBlock);
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, nullptr));

    ASSERT_TRUE(budget.tryReserve(3 * kBlock, gl::RamBudgetPool::Mail));
    int64_t idleOther = kBlock;
    int otherOwner = 0;
    int otherOwnerB = 0;
    budget.attachIdleTrimmer(&otherOwner, [&] {
        const int64_t released = idleOther;
        if (released > 0) budget.release(released, gl::RamBudgetPool::Mail);
        idleOther = 0;
        return released;
    }, [&] { return idleOther; });
    budget.attachIdleTrimmer(&otherOwnerB, [] { return int64_t(0); }, [] { return int64_t(0); });
    ASSERT_TRUE(budget.tryReserve(kBlock, gl::RamBudgetPool::Main));
    ASSERT_EQ(budget.freeBytes(), int64_t(0));
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, &otherOwnerB));
    ASSERT_EQ(budget.freeBytes(), kBlock);

    ASSERT_TRUE(budget.tryReserve(kBlock, gl::RamBudgetPool::Main));
    ASSERT_EQ(budget.freeBytes(), int64_t(0));
    ASSERT_FALSE(budget.relieveBeforeReserve(kBlock, &otherOwnerB));

    int valveCalls = 0;
    budget.setPressureValve([&] { ++valveCalls; return false; }, kBlock);
    ASSERT_FALSE(budget.relieveBeforeReserve(kBlock, &otherOwnerB));
    ASSERT_EQ(valveCalls, 2);

    budget.setPressureValve([&] {
        ++valveCalls;
        budget.release(kBlock, gl::RamBudgetPool::Main);
        return true;
    }, kBlock);
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, &otherOwnerB));
    ASSERT_EQ(valveCalls, 3);

    budget.setPressureValve(nullptr, 0);
    budget.release(2 * kBlock, gl::RamBudgetPool::Mail);
    budget.release(kBlock, gl::RamBudgetPool::Main);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// A main-pool grant retries cleanly when a sibling thread steals the blocks
// evicted on the first relief wave before the second wave covers the request.
TEST(ram_budget, acquire_blocks_retries_when_relieved_blocks_are_stolen) {
    gl::RamBudget budget(4 * kBlock);
    gl::StaticMemoryConfig mainCfg = kBudgetTestCfg;
    mainCfg.budget = &budget;
    gl::GlobalMemoryManager mainPool;
    mainPool.init(mainCfg);
    char* held[4]{};
    mainPool.acquireBlocks(4, held);
    int heldCount = 4;
    int calls = 0;
    char* stolen = nullptr;
    budget.setPressureValve([&] {
        ++calls;
        if (heldCount == 0) return false;
        mainPool.releaseBlock(held[--heldCount]);
        if (calls == 1) {
            std::thread thief([&] { stolen = mainPool.acquireBlock(); });
            thief.join();
        }
        return true;
    }, kBlock);
    char* pair[2]{};
    mainPool.acquireBlocks(2, pair);
    ASSERT_GE(calls, 3);
    ASSERT_TRUE(pair[0] != nullptr && pair[1] != nullptr);
    ASSERT_TRUE(stolen != nullptr);
    budget.setPressureValve(nullptr, 0);
    mainPool.releaseBlock(stolen);
    mainPool.releaseBlocks(pair, 2);
    mainPool.releaseBlock(held[0]);
    ASSERT_EQ(mainPool.trimIdleBlocks(), 4 * kBlock);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// emergencyFallback never runs when room() >= bytes (floor-only deficit), runs
// until room() >= bytes when valve returns false under true exhaustion, and
// returns false from relieveBeforeReserve if both exhaust without progress.
TEST(ram_budget, emergency_fallback_runs_only_when_charge_cannot_fit) {
    gl::RamBudget budget(4 * kBlock);
    ASSERT_TRUE(budget.tryReserve(2 * kBlock, gl::RamBudgetPool::Main));
    int valveCalls = 0;
    int emergencyCalls = 0;
    bool allowEmergencyRelease = true;
    budget.setPressureValve(
        [&] {
            ++valveCalls;
            return false;
        },
        2 * kBlock,
        [&] {
            ++emergencyCalls;
            if (!allowEmergencyRelease) return false;
            budget.release(kBlock, gl::RamBudgetPool::Main);
            return true;
        });

    // (a) Floor-only deficit: used=2, free=2 >= bytes=1, free < wanted=3.
    ASSERT_FALSE(budget.relieveBeforeReserve(kBlock, nullptr));
    ASSERT_EQ(valveCalls, 1);
    ASSERT_EQ(emergencyCalls, 0);

    // (b) True exhaustion: fill remaining 2 blocks so free=0 < bytes=1.
    ASSERT_TRUE(budget.tryReserve(2 * kBlock, gl::RamBudgetPool::Main));
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, nullptr));
    ASSERT_EQ(valveCalls, 3);
    ASSERT_EQ(emergencyCalls, 1);
    ASSERT_EQ(budget.freeBytes(), kBlock);

    // (c) Both valves exhausted with free=0: returns false.
    ASSERT_TRUE(budget.tryReserve(kBlock, gl::RamBudgetPool::Main));
    allowEmergencyRelease = false;
    ASSERT_FALSE(budget.relieveBeforeReserve(kBlock, nullptr));
    ASSERT_EQ(valveCalls, 5);
    ASSERT_EQ(emergencyCalls, 2);

    budget.setPressureValve(nullptr, 0);
    budget.release(4 * kBlock, gl::RamBudgetPool::Main);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

TEST(ram_budget, suppress_emergency_fallback_scope_blocks_emergency_only) {
    gl::RamBudget budget(2 * kBlock);
    ASSERT_TRUE(budget.tryReserve(2 * kBlock, gl::RamBudgetPool::Main));
    int valveCalls = 0;
    int emergencyCalls = 0;
    budget.setPressureValve(
        [&] {
            ++valveCalls;
            return false;
        },
        kBlock,
        [&] {
            ++emergencyCalls;
            budget.release(kBlock, gl::RamBudgetPool::Main);
            return true;
        });

    ASSERT_FALSE(gl::RamBudget::isEmergencyFallbackSuppressed());
    {
        gl::RamBudget::SuppressEmergencyFallbackScope outer;
        ASSERT_TRUE(gl::RamBudget::isEmergencyFallbackSuppressed());
        {
            gl::RamBudget::SuppressEmergencyFallbackScope inner;
            ASSERT_TRUE(gl::RamBudget::isEmergencyFallbackSuppressed());
        }
        ASSERT_TRUE(gl::RamBudget::isEmergencyFallbackSuppressed());
        ASSERT_FALSE(budget.relieveBeforeReserve(kBlock, nullptr));
        ASSERT_TRUE(valveCalls > 0);
        ASSERT_EQ(emergencyCalls, 0);
    }
    ASSERT_FALSE(gl::RamBudget::isEmergencyFallbackSuppressed());
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, nullptr));
    ASSERT_EQ(emergencyCalls, 1);

    budget.setPressureValve(nullptr, 0);
    budget.release(kBlock, gl::RamBudgetPool::Main);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

TEST(ram_budget, in_relief_tracks_valve_callback) {
    gl::RamBudget budget(2 * kBlock);
    ASSERT_TRUE(budget.tryReserve(2 * kBlock, gl::RamBudgetPool::Main));
    bool sawInRelief = false;
    int valveCalls = 0;
    budget.setPressureValve(
        [&] {
            ++valveCalls;
            sawInRelief = gl::RamBudget::inRelief();
            budget.release(kBlock, gl::RamBudgetPool::Main);
            return true;
        },
        kBlock);

    ASSERT_FALSE(gl::RamBudget::inRelief());
    ASSERT_TRUE(budget.relieveBeforeReserve(kBlock, nullptr));
    ASSERT_FALSE(gl::RamBudget::inRelief());
    ASSERT_EQ(valveCalls, 1);
    ASSERT_TRUE(sawInRelief);

    budget.setPressureValve(nullptr, 0);
    budget.release(kBlock, gl::RamBudgetPool::Main);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// Memory-limit text: positive whole MiB in bytes, at most 2^46, digits only.
TEST(ram_budget, memory_limit_text_validation) {
    ASSERT_TRUE(gl::isValidMemoryLimitText("1048576"));
    ASSERT_TRUE(gl::isValidMemoryLimitText("17179869184"));
    ASSERT_TRUE(gl::isValidMemoryLimitText("70368744177664"));     // 2^46
    ASSERT_FALSE(gl::isValidMemoryLimitText(""));
    ASSERT_FALSE(gl::isValidMemoryLimitText("0"));
    ASSERT_FALSE(gl::isValidMemoryLimitText("1048577"));
    ASSERT_FALSE(gl::isValidMemoryLimitText("-1048576"));
    ASSERT_FALSE(gl::isValidMemoryLimitText("16GiB"));
    ASSERT_FALSE(gl::isValidMemoryLimitText("70368745226240"));    // 2^46 + 1 MiB
    ASSERT_FALSE(gl::isValidMemoryLimitText("99999999999999999999999"));
    ASSERT_EQ(gl::parseMemoryLimitText("17179869184"), int64_t(16) << 30);
}

// An absent variable selects the default; a present one is parsed.
TEST(ram_budget, memory_limit_from_environment) {
    const char* name = "GL_TEST_MEMORY_LIMIT_BYTES";
    setEnvironment(name, "");
    ASSERT_EQ(gl::memoryLimitFromEnvironment(name, int64_t(3) << 30), int64_t(3) << 30);
    setEnvironment(name, "2147483648");
    ASSERT_EQ(gl::memoryLimitFromEnvironment(name, int64_t(3) << 30), int64_t(2) << 30);
    setEnvironment(name, "");
}

// The production pools share the process budget, each reserving the RAM limit.
TEST(ram_budget, production_pools_share_the_process_budget) {
    const gl::ProverParameters defaults;
    gl::initBudgetedPools(defaults);                // the harness already did: no-op
    const int64_t limit = gl::ramBudget().limitBytes();
    ASSERT_TRUE(gl::staticMemory().budget() == &gl::ramBudget());
    ASSERT_TRUE(gl::persistentMemory().budget() == &gl::ramBudget());
    ASSERT_TRUE(gl::mailMemory().budget() == &gl::ramBudget());
    ASSERT_TRUE(gl::lbMemory().budget() == &gl::ramBudget());
    ASSERT_EQ(gl::staticMemory().totalBlocks() * gl::staticMemory().blockBytes(), limit);
    ASSERT_EQ(gl::lbMemory().totalBlocks() * gl::lbMemory().blockBytes(), limit);
    ASSERT_GE(gl::staticMemory().freeBlocks(), int64_t(0));
}

// Named files: a new file adds its size, a rewrite replaces the old size, a
// data file marks deload started, the registry does not, and the purge reset
// forgets the named share.
TEST(deload_disk_budget, named_files_and_purge) {
    const std::filesystem::path dir = freshDirectory("deload_budget_test");
    gl::DeloadDiskBudget budget(int64_t(1) << 20);
    budget.accountFileWrite(dir / "registry.txt", 100, /*isData=*/false);
    writeZeros(dir / "registry.txt", 100);
    ASSERT_EQ(budget.usedBytes(), int64_t(100));
    ASSERT_FALSE(budget.dataWritten());
    budget.accountFileWrite(dir / "lb1_1_of_1.bin", 1000, /*isData=*/true);
    writeZeros(dir / "lb1_1_of_1.bin", 1000);
    ASSERT_EQ(budget.usedBytes(), int64_t(1100));
    ASSERT_TRUE(budget.dataWritten());
    budget.accountFileWrite(dir / "lb1_1_of_1.bin", 400, /*isData=*/true);
    writeZeros(dir / "lb1_1_of_1.bin", 400);
    ASSERT_EQ(budget.usedBytes(), int64_t(500));
    ASSERT_EQ(budget.peakUsedBytes(), int64_t(1100));
    budget.accountResize(0, 4096);                  // an open positioned file
    budget.resetAfterPurge();
    ASSERT_EQ(budget.usedBytes(), int64_t(4096));   // only the open file remains
    ASSERT_FALSE(budget.dataWritten());
    budget.accountResize(4096, 0);
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
}

// markDataWritten records that logic-block data reached the SSD without any
// bytes of its own; a purge clears it.
TEST(deload_disk_budget, mark_data_written) {
    gl::DeloadDiskBudget budget(int64_t(1) << 20);
    ASSERT_FALSE(budget.dataWritten());
    budget.markDataWritten();
    ASSERT_TRUE(budget.dataWritten());
    ASSERT_EQ(budget.usedBytes(), int64_t(0));
    budget.resetAfterPurge();
    ASSERT_FALSE(budget.dataWritten());
}

// The pressure-deload count: each memory-driven deload adds one, a purge
// clears it, and it is independent of the data-written flag.
TEST(deload_disk_budget, pressure_deloads_count_and_purge) {
    gl::DeloadDiskBudget budget(int64_t(1) << 20);
    ASSERT_EQ(budget.pressureDeloads(), int64_t(0));
    budget.markDataWritten();                       // a routine dump: no pressure
    ASSERT_EQ(budget.pressureDeloads(), int64_t(0));
    budget.notePressureDeload();
    budget.notePressureDeload();
    ASSERT_EQ(budget.pressureDeloads(), int64_t(2));
    budget.resetAfterPurge();
    ASSERT_EQ(budget.pressureDeloads(), int64_t(0));
    ASSERT_FALSE(budget.dataWritten());
}

// The limit admits a total up to itself; configure behaves like the RAM
// budget's.
TEST(deload_disk_budget, limit_and_configure) {
    gl::DeloadDiskBudget budget;
    ASSERT_EQ(budget.limitBytes(), gl::DeloadDiskBudget::kDefaultLimitBytes);
    budget.configure(int64_t(1) << 30);
    ASSERT_TRUE(budget.withinLimit(int64_t(1) << 30));
    ASSERT_FALSE(budget.withinLimit((int64_t(1) << 30) + 1));
    ASSERT_EQ(budget.accountResize(0, int64_t(1) << 30), int64_t(1) << 30);
    budget.configure(int64_t(1) << 30);
    budget.accountResize(int64_t(1) << 30, 0);
}
