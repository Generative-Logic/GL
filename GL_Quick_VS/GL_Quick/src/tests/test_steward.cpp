/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the `MemorySteward` background custodian
///        (`memory_infra/steward.*`).
///
/// @details
/// Pins the barrier protocol: install does not start work, wake releases
/// exactly the installed list, quiesce blocks until the drain completes,
/// `drainedSinceInstall` reports the handoff state, and the grant
/// trigger's crossing callback is a valid wake source. LBs here are
/// bare `Memory` objects bound to the harness-initialized process pool;
/// dump directories land under `.debug/test_steward_*` (gitignored,
/// recreated per run).

#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "../memory_infra/deload_disk_budget.hpp"

#include "../infra/diagnostics_log.hpp"
#include "../memory.hpp"
#include "../memory_infra/deload_stats.hpp"
#include "../memory_infra/rule_index_staging.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../memory_infra/steward.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

    const gl::StaticMemoryConfig kStewardTestCfg{ 1 << 20, 1 << 18 };

    /// Minimal patterned row; value-initialized so the slots beyond the
    /// written fields are deterministic zero.
    gl::IntEncodedExpr stewardExpr(int16_t seed) {
        gl::IntEncodedExpr e{};
        e.nameId = seed;
        e.originalId = static_cast<int16_t>(seed + 1);
        e.validityId = 1;
        e.arity = 1;
        e.maxIteration = -1;
        return e;
    }

    /// Fresh per-test dump directory under .debug (name carries
    /// "deload" so the purge-safety assert holds if ever applied).
    std::string freshStewardDir(const std::string& name) {
        const std::filesystem::path dir =
            std::filesystem::path(".debug") / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        return dir.string();
    }

}

TEST(steward, start_stop_lifecycle_and_idle_quiesce) {
    gl::MemorySteward s;
    s.start();
    s.quiesce();                       // idle — immediate return
    ASSERT_FALSE(s.drainedSinceInstall());
    s.stop();
    s.start();                         // restartable after a clean stop
    s.quiesce();
    s.stop();
    s.stop();                          // defined no-op when not running
}

TEST(steward, diagnostics_log_appends_to_the_common_run_file) {
    const std::string marker = "[TEST-DIAG] steward unit marker "
        + std::to_string(std::chrono::steady_clock::now()
                             .time_since_epoch().count());
    gl::diagnosticsLog() << marker << std::endl;
    std::ifstream in(".debug/run_diagnostics.log");
    ASSERT_TRUE(in.is_open());
    bool found = false;
    std::string line;
    while (std::getline(in, line))
        if (line == marker) { found = true; break; }
    ASSERT_TRUE(found);
}

TEST(steward, reports_its_ssd_policy) {
    gl::MemorySteward paging(/*allowSsdDeload=*/true);
    gl::MemorySteward residentOnly(/*allowSsdDeload=*/false);
    ASSERT_TRUE(paging.allowsSsdDeload());
    ASSERT_FALSE(residentOnly.allowsSsdDeload());
}

TEST(steward, resident_only_mode_claims_without_deload_or_io_threads) {
    gl::Memory resident;
    resident.setExprKey("(test_steward_resident_only)");
    ((resident).intEncodedStatements).push_back(stewardExpr(9));
    std::vector<gl::Memory*> order{ &resident };
    std::atomic<std::size_t> cursor{ 0 };

    gl::MemorySteward s(/*allowSsdDeload=*/false);
    s.start(/*workers=*/4);
    s.beginPhaseWindow(/*phase=*/2, &cursor, gl::MemoryOrderView(order.data(), order.size()), /*workers=*/4,
                       ".debug/deload_resident_only_forbidden");
    s.maintainWorkingSet(&cursor, &order, /*workers=*/4);
    s.claimAndLoadForWork(resident, /*phase=*/2,
                          ".debug/deload_resident_only_forbidden");
    ASSERT_EQ(((resident).stewardClaim).load(),
              static_cast<uint8_t>(
                  gl::Memory::StewardClaim::WorkerOwned));
    ((resident).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    s.endPhaseWindow();
    s.quiesce();
    s.stop();

    ASSERT_TRUE(((resident).lbMemory).manager.resident());
    ASSERT_TRUE(((resident).deloadFiles).empty());
}

TEST(steward, install_wake_drains_in_order_and_reports) {
    const std::string dir =
        freshStewardDir("test_steward_deload_drain");
    gl::Memory a;
    a.setExprKey("(test_steward_lb_a)");
    gl::Memory b;
    b.setExprKey("(test_steward_lb_b)");
    for (int16_t i = 0; i < 40; ++i)
        ((a).intEncodedStatements).push_back(stewardExpr(i));
    for (int16_t i = 0; i < 7; ++i)
        ((b).intLocalEncodedStatements).push_back(stewardExpr(i));

    gl::MemorySteward s;
    s.start();
    s.installDischargeWork({ &a, &b }, dir);
    ASSERT_FALSE(s.drainedSinceInstall());
    s.wake();
    s.quiesce();
    ASSERT_TRUE(s.drainedSinceInstall());
    ASSERT_FALSE(((a).lbMemory).manager.resident());
    ASSERT_FALSE(((b).lbMemory).manager.resident());
    ASSERT_FALSE(((a).deloadFiles).empty());
    ASSERT_FALSE(((b).deloadFiles).empty());
    s.stop();

    // The image the steward wrote is a faithful canonical dump — the
    // normal reload path restores the exact content.
    a.ensureLoaded(dir);
    ASSERT_EQ(((a).intEncodedStatements).size(), 40);
    ASSERT_EQ(((a).intEncodedStatements)[39].nameId,
              static_cast<int16_t>(39));
}

TEST(steward, discharge_drain_trims_the_main_pool_once) {
    const std::string dir =
        freshStewardDir("test_steward_deload_trim");
    gl::Memory a;
    a.setExprKey("(test_steward_lb_trim)");
    for (int16_t i = 0; i < 40; ++i)
        ((a).intEncodedStatements).push_back(stewardExpr(i));
    const int64_t trimsBefore = gl::staticMemory().commitment().trimCalls;

    gl::MemorySteward s;
    s.start();
    s.installDischargeWork({ &a }, dir);
    s.wake();
    s.quiesce();
    s.stop();

    // The drained LB left RAM and the drain trimmed the main pool exactly
    // once, right after it (D-486).
    ASSERT_FALSE(((a).lbMemory).manager.resident());
    ASSERT_EQ(gl::staticMemory().commitment().trimCalls, trimsBefore + 1);
}

TEST(steward, install_without_wake_keeps_lbs_resident) {
    const std::string dir =
        freshStewardDir("test_steward_deload_idle");
    gl::Memory a;
    a.setExprKey("(test_steward_lb_c)");
    ((a).intEncodedStatements).push_back(stewardExpr(3));

    gl::MemorySteward s;
    s.start();
    s.installDischargeWork({ &a }, dir);
    s.quiesce();                       // install alone starts nothing
    ASSERT_TRUE(((a).lbMemory).manager.resident());
    ASSERT_FALSE(s.drainedSinceInstall());
    s.wake();                          // the below-watermark idle path
    s.quiesce();                       // ends when a later wake arrives
    ASSERT_FALSE(((a).lbMemory).manager.resident());
    ASSERT_TRUE(s.drainedSinceInstall());
    s.stop();
}

TEST(steward, eviction_pass_claims_planned_and_skips_worker_owned) {
    const std::string dir =
        freshStewardDir("test_steward_deload_evict");
    gl::Memory planned;
    planned.setExprKey("(test_steward_lb_e)");
    ((planned).intEncodedStatements).push_back(stewardExpr(5));
    ((planned).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Planned));
    gl::Memory workerOwned;
    workerOwned.setExprKey("(test_steward_lb_f)");
    ((workerOwned).intEncodedStatements).push_back(stewardExpr(6));
    ((workerOwned).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));

    gl::MemorySteward s;
    s.start();
    s.installEvictionWork({ &planned, &workerOwned }, dir);
    s.wake();
    s.quiesce();
    s.stop();

    // The Planned victim was claimed, dumped, released, and reports
    // Dumped; the WorkerOwned one was skipped untouched (the worker's
    // self-service owns its dump).
    ASSERT_EQ(((planned).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_FALSE(((planned).lbMemory).manager.resident());
    ASSERT_FALSE(((planned).deloadFiles).empty());
    ASSERT_EQ(((workerOwned).stewardClaim).load(),
              static_cast<uint8_t>(
                  gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((workerOwned).lbMemory).manager.resident());
    ASSERT_TRUE(((workerOwned).deloadFiles).empty());

    // The worker-side completion of the steward path: claim the Dumped
    // victim and reload it — the round-trip restores the content.
    uint8_t expected =
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped);
    ASSERT_TRUE(((planned).stewardClaim).compare_exchange_strong(
        expected,
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned)));
    planned.ensureLoaded(dir);
    ASSERT_EQ(((planned).intEncodedStatements).size(), 1);
    ASSERT_EQ(((planned).intEncodedStatements)[0].nameId,
              static_cast<int16_t>(5));
}

TEST(steward, discharge_protocol_captures_empties_and_returns_blocks) {
    gl::Memory lb;
    // Compaction scratch on an INDEPENDENT pool (production: the never-deloaded
    // LB-body pool, not the deloadable pool the discharge compacts).
    gl::GlobalMemoryManager gScr;
    gScr.init(kStewardTestCfg);
    gl::LbArena scratch(&gScr);
    lb.setExprKey("(test_steward_lb_i)");
    for (int16_t i = 0; i < 100; ++i)
        ((lb).intEncodedStatements).push_back(stewardExpr(i));
    for (int16_t i = 0; i < 50; ++i)
        ((lb).intLocalEncodedStatements).push_back(stewardExpr(i));
    ASSERT_TRUE(((lb).lbMemory).manager.blocksHeld() > 0);
    ((lb).isActive) = false;
    lb.dischargeStatementContent(scratch);
    // Flagged, resident, empty, zero blocks — the protocol's contract: the
    // copying compaction in reshuffle reclaims the emptied statement storage,
    // and this LB has no cold-string survivors, so every block returns.
    ASSERT_TRUE(((lb).dischargedForever));
    ASSERT_TRUE(((lb).lbMemory).manager.resident());
    ASSERT_EQ(((lb).lbMemory).manager.blocksHeld(), static_cast<int64_t>(0));
    ASSERT_EQ(((lb).intEncodedStatements).size(), 0);
    ASSERT_EQ(((lb).intLocalEncodedStatements).size(), 0);
    // The captured record answers exactly what the registry held:
    // stewardExpr(i) carries originalId = i + 1, validityId = 1.
    ASSERT_EQ(((lb).dischargedRegistryKeys).size(),
              static_cast<std::size_t>(100));
    ASSERT_TRUE(((lb).dischargedRegistryKeys).count(
                    gl::packStatementKey(static_cast<int16_t>(51),
                                         static_cast<int16_t>(1))) > 0);
    ASSERT_FALSE(((lb).dischargedRegistryKeys).count(
                     gl::packStatementKey(static_cast<int16_t>(101),
                                          static_cast<int16_t>(1))) > 0);
}

TEST(steward, forward_caching_window_prefetches_dumped) {
    const std::string dir =
        freshStewardDir("test_steward_deload_window");
    // A steward-dumped eviction victim, cold, awaiting its slot.
    gl::Memory dumped;
    dumped.setExprKey("(test_steward_lb_g)");
    ((dumped).intEncodedStatements).push_back(stewardExpr(7));
    dumped.deloadStaticContainers(dir);
    ((dumped).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    std::vector<gl::Memory*> order = { &dumped };
    std::atomic<std::size_t> cursor{ 0 };
    gl::MemorySteward s;
    s.start();
    // workers = 1: the unified prefetch region starts AT the cursor and spans
    // `workers + kLookaheadWorkerMultiple * workers` indices, so index 0 is
    // covered. (workers = 0 collapses the window to empty — the degenerate
    // case, never used in a real phase.)
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, 1, dir);
    // Bounded wait on the atomic claim: the scan pass prefetch-reloads the
    // dumped victim ahead of its slot. (The bump arena reclaims interior
    // holes through the copying compaction, not a steward reshuffle, so the
    // idle-LB reshuffle path is gone — see LbMemory::reshuffle.)
    for (int spin = 0; spin < 20000; ++spin) {
        if (((dumped).stewardClaim).load()
            == static_cast<uint8_t>(gl::Memory::StewardClaim::Idle))
            break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    s.endPhaseWindow();
    s.quiesce();
    s.stop();

    ASSERT_EQ(((dumped).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_TRUE(((dumped).lbMemory).manager.resident());
    ASSERT_EQ(((dumped).intEncodedStatements).size(), 1);
    ASSERT_EQ(((dumped).intEncodedStatements)[0].nameId,
              static_cast<int16_t>(7));
}

TEST(steward, grant_trigger_crossing_is_a_wake_source) {
    const std::string dir =
        freshStewardDir("test_steward_deload_trigger");
    gl::Memory a;
    a.setExprKey("(test_steward_lb_d)");
    ((a).intEncodedStatements).push_back(stewardExpr(9));

    gl::MemorySteward s;
    s.start();
    s.installDischargeWork({ &a }, dir);

    gl::GlobalMemoryManager g;
    g.init(kStewardTestCfg);
    g.armGrantTrigger(2, [&s]() { s.wake(); });
    char* b1 = g.acquireBlock();       // below threshold — no wake
    ASSERT_FALSE(s.drainedSinceInstall());
    char* b2 = g.acquireBlock();       // crossing grant wakes the steward
    s.quiesce();
    ASSERT_TRUE(s.drainedSinceInstall());
    ASSERT_FALSE(((a).lbMemory).manager.resident());
    g.releaseBlock(b1);
    g.releaseBlock(b2);
    s.stop();
}

TEST(steward, stuck_deadline_predicate) {
    // The stuck tripwire: a freshly-started wait is not stuck; a wait whose
    // start stamp is older than kStuckSeconds is. A worker on a Busy claim
    // stamps the start once and polls this each spin, asserting on a true
    // result instead of spinning forever (Rule 19 — no silent freeze).
    const auto now = std::chrono::steady_clock::now();
    ASSERT_FALSE(gl::steward::stuckDeadlineExceeded(now));
    const auto pastDeadline =
        now - std::chrono::seconds(gl::steward::kStuckSeconds + 1);
    ASSERT_TRUE(gl::steward::stuckDeadlineExceeded(pastDeadline));
    // Exactly at the boundary counts as stuck (the comparison is >=).
    const auto atDeadline =
        now - std::chrono::seconds(gl::steward::kStuckSeconds);
    ASSERT_TRUE(gl::steward::stuckDeadlineExceeded(atDeadline));
}

TEST(steward, pick_victim_two_tier_floor_preferred_then_floorless) {
    // The survival fix's two-tier victim selection: tier 1 is the
    // floor-preferred Belady scan; ONLY when no above-floor victim exists
    // does the floorless second scan run (both tiers are defined results —
    // survival trumps per-operation efficiency). Window [keepLo=3, keepHi=6),
    // cursor 4; out-of-window scan order (farthest first): 2, 1, 0, wrap 7, 6.
    gl::MemorySteward s;
    auto fill = [](gl::Memory& m, const std::string& key, int count) {
        m.setExprKey(key.c_str());
        ((m).isActive) = true;
        for (int i = 0; i < count; ++i)
            ((m).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(i)));
    };
    std::deque<gl::Memory> lbs;
    for (int i = 0; i < 8; ++i) {
        lbs.emplace_back();
        fill(lbs.back(), "(tt_" + std::to_string(i) + ")", 40);   // tiny
    }
    std::vector<gl::Memory*> order;
    for (int i = 0; i < 8; ++i) order.push_back(&lbs[i]);

    // A big LB at index 0 — NEARER to the cursor (smaller cyclic next-use
    // distance) than the farthest tiny LB at index 2.
    gl::Memory big;
    fill(big, "(tt_big)", 8000);
    order[0] = &big;
    const int64_t tinyHeld = ((lbs[2]).lbMemory).manager.blocksHeld();
    const int64_t bigHeld = ((big).lbMemory).manager.blocksHeld();
    ASSERT_TRUE(bigHeld > tinyHeld);          // the floor is meaningful
    // Floor above the tiny population: tier 1 sees only the big LB.
    s.setMinEvictBlocksForTest(bigHeld);

    // (a) FLOOR-PREFERRED: with an above-floor victim available, tier 1 wins
    // even though tiny lbs[2] is FARTHER behind the cursor — the size-floor
    // hygiene beats pure Belady distance while it can.
    ASSERT_TRUE(s.pickVictimTwoTier(&order, 4, 3, 6) == &big);

    // (b) FLOORLESS FALLBACK: no above-floor victim left (big in flight) ->
    // the second scan runs with a one-block floor and returns the FARTHEST
    // tiny LB. This is the survival branch: the post-pager 4 GiB run died
    // because a floor-only drain found no victim in the median-2-block
    // early-batch population while grants continued.
    ((big).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(s.pickVictimTwoTier(&order, 4, 3, 6) == &lbs[2]);

    // (c) NOTHING AT ALL: every out-of-window LB in flight -> nullptr in both
    // tiers (the defined working-set-fits result, never a failure).
    for (int i : { 1, 2, 6, 7 })
        ((lbs[i]).stewardClaim).store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(s.pickVictimTwoTier(&order, 4, 3, 6) == nullptr);
}

TEST(steward, claim_and_load_for_work_handshake) {
    // The unified per-worker handshake (all three phases). With no window
    // open and the process pool well under the watermark, evictOneForReload
    // is inert, so this exercises the claim + reload transitions: a cold
    // (Dumped) LB is reloaded and claimed; a resident Idle LB is claimed with
    // no reload; a WorkerOwned LB (a split sibling) returns untouched.
    const std::string dir = freshStewardDir("test_steward_claim_load");
    gl::MemorySteward s;

    gl::Memory cold;
    cold.setExprKey("(claim_cold)");
    ((cold).intEncodedStatements).push_back(stewardExpr(21));
    cold.deloadStaticContainers(dir);   // -> not resident
    ((cold).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    s.claimAndLoadForWork(cold, /*phase=*/1, dir);
    ASSERT_EQ(((cold).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((cold).lbMemory).manager.resident());
    ASSERT_EQ(((cold).intEncodedStatements).size(), 1);
    ASSERT_EQ(((cold).intEncodedStatements)[0].nameId,
              static_cast<int16_t>(21));

    gl::Memory warm;
    warm.setExprKey("(claim_warm)");
    ((warm).intEncodedStatements).push_back(stewardExpr(22));
    ASSERT_TRUE(((warm).lbMemory).manager.resident());
    s.claimAndLoadForWork(warm, /*phase=*/1, dir);
    ASSERT_EQ(((warm).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_EQ(((warm).intEncodedStatements).size(), 1);

    // Already WorkerOwned by THIS thread (the handshake above published the
    // holder) -> the re-entry is a no-op in a writing phase too.
    ASSERT_TRUE(((warm).claimHolder).load() == std::this_thread::get_id());
    s.claimAndLoadForWork(warm, /*phase=*/1, dir);
    ASSERT_EQ(((warm).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    s.claimAndLoadForWork(warm, /*phase=*/4, dir);
    ASSERT_EQ(((warm).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));

    // WorkerOwned by ANOTHER thread: a phase-2 split sibling returns untouched
    // (the LB is read-only there); the same call in phase 1 / 3 / 4 is the
    // two-writers contract violation and asserts (I-122) — not exercised here.
    gl::Memory sibling;
    sibling.setExprKey("(claim_sibling)");
    ((sibling).intEncodedStatements).push_back(stewardExpr(23));
    std::thread([&sibling, &s, &dir] {
        s.claimAndLoadForWork(sibling, /*phase=*/2, dir);
    }).join();
    ASSERT_TRUE(((sibling).claimHolder).load() != std::this_thread::get_id());
    s.claimAndLoadForWork(sibling, /*phase=*/2, dir);
    ASSERT_EQ(((sibling).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
}

TEST(steward, gen_scratch_registry_has_reserved_slot) {
    // Both per-slot scratch registries carry the worker slots PLUS one reserved
    // single-threaded slot, so a gl::WorkerContext::coreId() == -1 caller's fallback
    // (slotCount() - 1) is never a worker's arena: the gen registry used to be
    // one slot short, and its "reserved" slot was worker logicalCores-1's own
    // arena and rule-index staging pool.
    ASSERT_TRUE(gl::genScratchArenas().initialized());
    ASSERT_TRUE(gl::scratchArenas().initialized());
    ASSERT_EQ(gl::genScratchArenas().slotCount(), gl::scratchArenas().slotCount());
    ASSERT_TRUE(gl::genScratchArenas().slotCount() >= 2);
    ASSERT_EQ(gl::ruleStagings().slotCount(), gl::genScratchArenas().slotCount());
}

TEST(steward, unified_window_prefetched_lb_survives_same_pass) {
    // Window unification: the prefetch region and the keep window share an
    // end, so a freshly prefetched LB inside the window is NOT planned for
    // eviction by the same maintainWorkingSet pass. A small private pool held
    // empty of free blocks breaches the reserve and forces the drain plan;
    // planning + execution are driven synchronously (the planner thread and
    // the executors run the same two calls).
    const std::string dir = freshStewardDir("test_steward_unified_window");

    // Pressure source: a 4-block pool, all four held -> free 0.
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);            // 1 MiB / 256 KiB = 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());
    ASSERT_TRUE(pressure.blocksInUse() * 4 > pressure.totalBlocks() * 3);

    const unsigned workers = 3;
    const std::size_t cur = 5;
    // Unified keep window [cur-workers, cur+workers+kLookaheadWorkerMultiple*
    // workers) = [2, keepHi); the prefetch region [cur, keepHi) shares its END
    // with the keep window, so a freshly prefetched LB inside the window is NOT
    // planned for eviction the same pass — the window asymmetry the unification
    // fixes (the old split code prefetched an in-window index then evicted it
    // when workers exceeded the fixed lookahead). The geometry is computed from
    // the constant so the test tracks the lookahead tuning; victims sit OUTSIDE
    // the window (index < cur-workers, or index >= keepHi).
    const std::size_t keepHi =
        cur + workers + gl::steward::kLookaheadWorkerMultiple * workers;
    const std::size_t dumpedIdx = 10;    // inside [cur, keepHi)
    const std::size_t n = keepHi + 4;    // indices [keepHi, n) are ahead victims

    std::deque<gl::Memory> lbs;
    for (std::size_t i = 0; i < n; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(uw_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).intEncodedStatements).push_back(
            stewardExpr(static_cast<int16_t>(i)));
    }
    // The prefetch target: dumped + cold, at an in-window index.
    lbs[dumpedIdx].deloadStaticContainers(dir);
    ((lbs[dumpedIdx]).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    std::vector<gl::Memory*> order;
    for (std::size_t i = 0; i < n; ++i) order.push_back(&lbs[i]);

    std::atomic<std::size_t> cursor{ cur };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    // The small fixture LBs are below the production 4-block floor; lower it so
    // they qualify as victims (the floor itself is covered by the direct
    // pickVictimBehindCursor test). The tiny pool sits below the reserve
    // either way, so the drain plans evictions.
    s.setMinEvictBlocksForTest(1);
    // ONE synchronous planning pass + a synchronous ring drain (production
    // executes on the executor pool; the test seam applies the same tasks
    // deterministically). The window must be open: tasks bind to its
    // generation and re-validate at execution.
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, workers, dir);
    s.maintainWorkingSet(&cursor, &order, workers);
    s.drainIoRingsForTest();
    s.endPhaseWindow();
    s.setPressurePoolForTest(nullptr);

    // The prefetched LB (inside the unified window) was reloaded and NOT
    // drained: resident + Idle, content intact.
    ASSERT_TRUE(((lbs[dumpedIdx]).lbMemory).manager.resident());
    ASSERT_EQ(((lbs[dumpedIdx]).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_EQ(((lbs[dumpedIdx]).intEncodedStatements).size(), 1);

    // The drain really ran this pass: out-of-window victims were mass-evicted.
    ASSERT_FALSE(((lbs[0]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[n - 1]).lbMemory).manager.resident());
    ASSERT_EQ(((lbs[0]).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // An in-window LB that was not the prefetch target stayed resident.
    ASSERT_TRUE(((lbs[7]).lbMemory).manager.resident());

    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, pick_victim_behind_cursor_selects_and_skips) {
    // The reserve-target drain's victim selector — a pure function (no running
    // thread, no pool pressure). 8 small LBs; window [keepLo=3, keepHi=6),
    // cursor 4. Out-of-window indices in farthest-next-use order
    // (cyclic d = (i-4) mod 8): 2 (d=6), 1 (d=5), 0 (d=4), then WRAP past the
    // bottom to 7 (d=3), 6 (d=2).
    gl::MemorySteward s;
    auto fill = [](gl::Memory& m, const std::string& key, int count) {
        m.setExprKey(key.c_str());
        for (int i = 0; i < count; ++i)
            ((m).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(i)));
    };
    auto claim = [](gl::Memory& m, gl::Memory::StewardClaim c) {
        ((m).stewardClaim).store(static_cast<uint8_t>(c));
    };

    std::deque<gl::Memory> lbs;
    for (int i = 0; i < 8; ++i) {
        lbs.emplace_back();
        fill(lbs.back(), "(pv_" + std::to_string(i) + ")", 40);
    }
    std::vector<gl::Memory*> order;
    for (int i = 0; i < 8; ++i) order.push_back(&lbs[i]);

    // (a) BACKWARD / farthest-behind: the victim is the farthest-next-use
    // eligible LB behind the cursor — index 2, not the nearer 0/1, not the
    // wrap entries 6/7.
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == &lbs[2]);

    // (b) WRAP: with 2,1,0 in flight (WorkerOwned), the backward scan wraps
    // past the bottom to the top and returns index 7 (the next farthest).
    claim(lbs[2], gl::Memory::StewardClaim::WorkerOwned);
    claim(lbs[1], gl::Memory::StewardClaim::WorkerOwned);
    claim(lbs[0], gl::Memory::StewardClaim::WorkerOwned);
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == &lbs[7]);

    // (c) CLAIMED skip: index 7 also in flight -> falls through to 6.
    claim(lbs[7], gl::Memory::StewardClaim::WorkerOwned);
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == &lbs[6]);

    // (d) WINDOW EXCLUSION: every out-of-window LB in flight -> nullptr; an
    // in-window LB (3,4,5) is never returned.
    claim(lbs[6], gl::Memory::StewardClaim::WorkerOwned);
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == nullptr);
    for (int i : { 0, 1, 2, 6, 7 })
        claim(lbs[i], gl::Memory::StewardClaim::Idle);

    // (e) DISCHARGED / SPLIT skips, vs INACTIVE-NOT-DISCHARGED eligibility:
    // index 2 discharged, index 1 split -> the scan falls through to index 0;
    // when index 2 is merely inactive (!isActive, !dischargedForever), it
    // remains eligible for raw eviction.
    ((lbs[2]).isActive) = false;
    ((lbs[2]).dischargedForever) = true;
    ((lbs[1]).numberOfParts) = 4;
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == &lbs[0]);
    ((lbs[2]).dischargedForever) = false;
    ASSERT_TRUE(s.pickVictimBehindCursor(&order, 4, 3, 6, 1) == &lbs[2]);
    ((lbs[2]).isActive) = true;
    ((lbs[1]).numberOfParts) = 1;

    // (f) FLOOR skip: a below-floor LB at the farthest position is skipped in
    // favour of a larger one further along the scan. A big LB (several blocks)
    // sits at index 1; the floor is set above index 2's block count.
    gl::Memory big;
    fill(big, "(pv_big)", 8000);
    order[1] = &big;
    const int64_t smallHeld = ((lbs[2]).lbMemory).manager.blocksHeld();
    const int64_t bigHeld = ((big).lbMemory).manager.blocksHeld();
    ASSERT_TRUE(bigHeld > smallHeld);          // the floor is meaningful
    // Floor = bigHeld: index 2 (smallHeld < bigHeld) is skipped by the floor;
    // big at index 1 (blocksHeld == bigHeld) qualifies and is the first hit.
    ASSERT_TRUE(
        s.pickVictimBehindCursor(&order, 4, 3, 6, bigHeld) == &big);
}

TEST(steward, thrash_regime_reserve_target_evicts_the_deficit_not_the_set) {
    // The campaign's core regression guard. A fixture of N uniform LBs on
    // held-blocks-constrained free space; the reserve is set to the current
    // free plus a fixed deficit of 3 LBs. Sweeping the cursor over the order
    // twice must (a) always pick the farthest-behind eligible victims, (b)
    // never dump an in-window LB, and (c) evict only the DEFICIT — never the
    // whole working set (the old mass-evict would dump every out-of-window LB
    // each pass; the reserve model evicts at most the deficit per pass).
    const std::string dir = freshStewardDir("test_steward_thrash");
    const std::size_t n = 20;
    const unsigned workers = 1;              // window [cur-1, cur+3), size 4
    const int deficitLbs = 3;

    std::deque<gl::Memory> lbs;
    for (std::size_t i = 0; i < n; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(th_" + std::to_string(i) + ")").c_str());
        for (int k = 0; k < 200; ++k)
            ((lbs.back()).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(k)));
    }
    std::vector<gl::Memory*> order;
    for (std::size_t i = 0; i < n; ++i) order.push_back(&lbs[i]);

    // Uniform content -> uniform block count; the deficit is exactly
    // deficitLbs whole LBs.
    const int64_t b = ((lbs[0]).lbMemory).manager.blocksHeld();
    ASSERT_TRUE(b >= 1);
    for (std::size_t i = 0; i < n; ++i)
        ASSERT_EQ(((lbs[i]).lbMemory).manager.blocksHeld(), b);

    gl::MemorySteward s;
    // The pager's free memory: the main pool capped by the shared RAM budget.
    const int64_t free0 = gl::staticMemory().freeBlocks();
    s.setReserveBlocksForTest(free0 + deficitLbs * b);
    // The 1-block fixture LBs are below the production 4-block floor; lower it
    // so the deficit is exactly deficitLbs whole LBs (the floor is covered by
    // the direct pickVictimBehindCursor test).
    s.setMinEvictBlocksForTest(1);

    auto dumpedCount = [&]() {
        int c = 0;
        for (std::size_t i = 0; i < n; ++i)
            if (!((lbs[i]).lbMemory).manager.resident()) ++c;
        return c;
    };

    // Plan + drain one pass: open the window (tasks bind to its generation),
    // run one planning pass, execute the plan synchronously, close.
    // A lambda local to a covered test driver (Rule 18 exempt).
    std::atomic<std::size_t> cursor{ 0 };
    auto onePass = [&](std::size_t c) {
        cursor.store(c);
        s.beginPhaseWindow(/*phase=*/1, &cursor, &order, workers, dir);
        s.maintainWorkingSet(&cursor, &order, workers);
        s.drainIoRingsForTest();
        s.endPhaseWindow();
    };

    // First pass at cursor 0: the drain must evict EXACTLY the 3 farthest-behind
    // LBs (the highest indices, cyclic distance largest from cursor 0) — the
    // deficit — and nothing else.
    const int64_t evict0 = gl::deloadStats().evictCount.load();
    const int64_t pressure0 = gl::deloadDiskBudget().pressureDeloads();
    onePass(0);
    ASSERT_EQ(gl::deloadStats().evictCount.load() - evict0,
              static_cast<int64_t>(deficitLbs));
    ASSERT_EQ(gl::deloadDiskBudget().pressureDeloads() - pressure0,
              static_cast<int64_t>(deficitLbs));   // every pager eviction is a deload under pressure
    ASSERT_FALSE(((lbs[n - 1]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[n - 2]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[n - 3]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[n - 4]).lbMemory).manager.resident());   // 4th-farthest kept
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());       // window kept
    ASSERT_TRUE(((lbs[1]).lbMemory).manager.resident());
    ASSERT_EQ(dumpedCount(), deficitLbs);

    // Sweep the cursor over the order twice more. Each pass: no LB inside that
    // pass's window is ever dumped (b), and no single pass evicts more than the
    // deficit (c) — the reserve is the steady-state target, so evictions track
    // the (bounded) deficit, never the ~16 out-of-window eligible LBs a
    // mass-evict pass would dump.
    int64_t maxPerPass = deficitLbs;         // the first pass covered the deficit
    for (int lap = 0; lap < 2; ++lap) {
        for (std::size_t c = 0; c < n; ++c) {
            const int64_t before = gl::deloadStats().evictCount.load();
            onePass(c);
            const int64_t perPass = gl::deloadStats().evictCount.load() - before;
            if (perPass > maxPerPass) maxPerPass = perPass;
            // (b) the steward keeps the prefetch region [cursor, keepHi)
            // resident (it reloads any Dumped LB there and never drains a window
            // LB). The in-flight margin [keepLo, cursor) is the workers' job to
            // reload — not simulated here — so it is not asserted.
            const std::size_t keepHi = c + workers
                + gl::steward::kLookaheadWorkerMultiple * workers;
            for (std::size_t i = c; i < keepHi && i < n; ++i)
                ASSERT_TRUE(((lbs[i]).lbMemory).manager.resident());
        }
    }
    // (c) NO pass ever evicted more than the deficit — the discriminator vs the
    // old mass-evict (which would dump ~16 LBs in the very first pass).
    ASSERT_TRUE(maxPerPass <= static_cast<int64_t>(deficitLbs));
    // The pager also held the resident set near the working set + reserve, so
    // it never collapsed to "everything evicted": most LBs stay resident.
    ASSERT_TRUE(dumpedCount() < static_cast<int>(n) / 2);
}

TEST(steward, worker_reload_healthy_reserve_does_no_eviction) {
    // With a healthy reserve (the process pool's free blocks far above the
    // emergency floor), a worker reloading a cold LB does NO eviction — it
    // reloads straight into the reserve's free blocks; neither valve trigger
    // (emergency floor, reload fit) fires. emergencyEvictCount stays flat.
    const std::string dir = freshStewardDir("test_steward_worker_healthy");
    gl::MemorySteward s;
    gl::Memory cold;
    cold.setExprKey("(worker_healthy)");
    ((cold).intEncodedStatements).push_back(stewardExpr(31));
    cold.deloadStaticContainersRaw(dir);        // raw -> lastRawImageBytes > 0
    ((cold).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    const int64_t emg0 = gl::deloadStats().emergencyEvictCount.load();
    s.claimAndLoadForWork(cold, /*phase=*/1, dir);
    ASSERT_EQ(((cold).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((cold).lbMemory).manager.resident());
    ASSERT_EQ(((cold).intEncodedStatements).size(), 1);
    ASSERT_EQ(((cold).intEncodedStatements)[0].nameId, static_cast<int16_t>(31));
    // Zero worker-path evictions on the healthy path.
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0,
              static_cast<int64_t>(0));
}

TEST(steward, worker_reload_forced_exhaustion_fires_fallback_exactly_once) {
    // The widened valve under a genuine squeeze: free blocks (0) sit below
    // BOTH triggers — the emergency floor AND this reload's need — yet
    // exactly ONE counted eviction fires per claim (the per-claim guard) and
    // the reload completes. The victim is the two-tier Belady choice behind
    // the cursor, not a biggest-first pick.
    const std::string dir = freshStewardDir("test_steward_worker_exhaust");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());
    ASSERT_EQ(pressure.totalBlocks() - pressure.blocksInUse(),
              static_cast<int64_t>(0));

    // A resident, Idle, active, unsplit victim behind the window.
    gl::Memory victim;
    victim.setExprKey("(worker_exhaust_victim)");
    ((victim).isActive) = true;
    ((victim).intEncodedStatements).push_back(stewardExpr(41));
    ASSERT_TRUE(((victim).lbMemory).manager.resident());

    // The cold LB the worker must reload (raw-dumped -> lastRawImageBytes > 0).
    gl::Memory cold;
    cold.setExprKey("(worker_exhaust_cold)");
    ((cold).isActive) = true;
    ((cold).intEncodedStatements).push_back(stewardExpr(42));
    cold.deloadStaticContainersRaw(dir);
    ((cold).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // Window [keepLo=1, keepHi=5) at cursor 2 over {victim, filler}: index 0
    // is outside the kept range, so the two-tier Belady scan (backward from
    // keepLo - 1 = 0) selects the victim; the in-window filler is protected.
    gl::Memory filler;
    filler.setExprKey("(worker_exhaust_filler)");
    ((filler).isActive) = true;
    ((filler).intEncodedStatements).push_back(stewardExpr(43));
    std::vector<gl::Memory*> order = { &victim, &filler };
    std::atomic<std::size_t> cursor{ 2 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);

    const int64_t emg0 = gl::deloadStats().emergencyEvictCount.load();
    s.claimAndLoadForWork(cold, /*phase=*/1, dir);

    // The valve fired exactly once; the reload completed.
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0,
              static_cast<int64_t>(1));
    ASSERT_EQ(((cold).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((cold).lbMemory).manager.resident());
    ASSERT_EQ(((cold).intEncodedStatements).size(), 1);
    // The victim was the one evicted to make room; the in-window filler kept.
    ASSERT_FALSE(((victim).lbMemory).manager.resident());
    ASSERT_EQ(((victim).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(((filler).lbMemory).manager.resident());

    s.endPhaseWindow();
    s.setPressurePoolForTest(nullptr);
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, worker_valve_fires_below_emergency_floor_on_pure_grant_path) {
    // The WIDENED WORKER PRESSURE VALVE: free blocks below the emergency
    // floor (reserve / kEmergencyFloorDivisor) fire ONE counted eviction on
    // EVERY claim — here a claim of an already-RESIDENT LB (the pure-grant
    // path: the worker's task will grant scratch / statement blocks but needs
    // no reload), which the old own-reload-does-not-fit condition never
    // covered. The post-pager 4 GiB failure came through exactly this path.
    const std::string dir = freshStewardDir("test_steward_valve_floor");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    gl::Memory victim;
    victim.setExprKey("(valve_victim)");
    ((victim).isActive) = true;
    ((victim).intEncodedStatements).push_back(stewardExpr(51));
    gl::Memory warm;
    warm.setExprKey("(valve_warm)");
    ((warm).isActive) = true;
    ((warm).intEncodedStatements).push_back(stewardExpr(52));
    ASSERT_TRUE(((warm).lbMemory).manager.resident());

    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);

    // (a) NO WINDOW OPEN: the valve trips but has no victim source —
    // evictOneForReload returns false, nothing is counted, and the claim
    // completes normally (a defined result, not a failure).
    const int64_t emg0 = gl::deloadStats().emergencyEvictCount.load();
    s.claimAndLoadForWork(warm, /*phase=*/1, dir);
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0,
              static_cast<int64_t>(0));
    ASSERT_EQ(((warm).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ((warm).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));

    // (b) WINDOW OPEN: the same pure-grant claim now evicts the
    // behind-cursor victim exactly once (counted) even though the warm LB
    // needs NO reload; the warm LB itself sits inside the kept window and is
    // never its own victim.
    std::vector<gl::Memory*> order = { &victim, &warm };
    std::atomic<std::size_t> cursor{ 2 };   // keepLo=1: victim at 0 evictable
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.claimAndLoadForWork(warm, /*phase=*/1, dir);
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0,
              static_cast<int64_t>(1));
    ASSERT_FALSE(((victim).lbMemory).manager.resident());
    ASSERT_EQ(((victim).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_EQ(((warm).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((warm).lbMemory).manager.resident());
    s.endPhaseWindow();
    s.setPressurePoolForTest(nullptr);
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, grant_valve_evicts_one_behind_cursor_victim) {
    // relieveGrantPressure (D-422): no window open is a
    // no-op; with the window open it evicts the behind-cursor victim once,
    // counted like the claim-time valve, and never the kept LB.
    const std::string dir = freshStewardDir("test_steward_grant_valve");
    gl::Memory victim;
    victim.setExprKey("(grant_valve_victim)");
    ((victim).isActive) = true;
    ((victim).intEncodedStatements).push_back(stewardExpr(61));
    gl::Memory kept;
    kept.setExprKey("(grant_valve_kept)");
    ((kept).isActive) = true;
    ((kept).intEncodedStatements).push_back(stewardExpr(62));

    gl::MemorySteward s;
    ASSERT_EQ(s.emergencyFloorBlocks(),
              gl::steward::kReserveBlocks / gl::steward::kEmergencyFloorDivisor);
    s.setReserveBlocksForTest(40);
    ASSERT_EQ(s.emergencyFloorBlocks(), int64_t(40 / gl::steward::kEmergencyFloorDivisor));

    const int64_t emg0 = gl::deloadStats().emergencyEvictCount.load();
    const int64_t pressure0 = gl::deloadDiskBudget().pressureDeloads();
    s.relieveGrantPressure(dir);
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0, int64_t(0));
    ASSERT_EQ(gl::deloadDiskBudget().pressureDeloads() - pressure0, int64_t(0));
    ASSERT_TRUE(((victim).lbMemory).manager.resident());

    std::vector<gl::Memory*> order = { &victim, &kept };
    std::atomic<std::size_t> cursor{ 2 };   // keepLo = 1: victim at 0 evictable
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.relieveGrantPressure(dir);
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0, int64_t(1));
    ASSERT_EQ(gl::deloadDiskBudget().pressureDeloads() - pressure0, int64_t(1));   // a deload under pressure
    ASSERT_FALSE(((victim).lbMemory).manager.resident());
    ASSERT_EQ(((victim).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(((kept).lbMemory).manager.resident());
    // Nothing left to evict: a further call is a defined no-op.
    s.relieveGrantPressure(dir);
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0, int64_t(1));
    s.endPhaseWindow();
}

TEST(steward, grant_valve_picks_again_after_a_lost_claim) {
    // Every worker under pressure picks the same farthest victim. When
    // another worker claims it between this worker's pick and claim, the
    // valve evicts the next candidate; it answers "nothing evicted" only when
    // no candidate is left.
    const std::string dir = freshStewardDir("test_steward_grant_valve_lost_claim");
    gl::Memory first;
    first.setExprKey("(lost_claim_first)");
    ((first).isActive) = true;
    ((first).intEncodedStatements).push_back(stewardExpr(71));
    gl::Memory second;
    second.setExprKey("(lost_claim_second)");
    ((second).isActive) = true;
    ((second).intEncodedStatements).push_back(stewardExpr(72));
    gl::Memory kept;
    kept.setExprKey("(lost_claim_kept)");
    ((kept).isActive) = true;
    ((kept).intEncodedStatements).push_back(stewardExpr(73));

    gl::MemorySteward s;
    s.setReserveBlocksForTest(40);
    std::vector<gl::Memory*> order = { &first, &second, &kept };
    std::atomic<std::size_t> cursor{ 3 };   // keepLo = 2: the first two are evictable
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);

    // The other worker: claims the first victim the valve picks.
    gl::Memory* taken = nullptr;
    int picks = 0;
    s.setAfterVictimPickForTest([&](gl::Memory* picked) {
        ++picks;
        if (taken != nullptr) return;
        taken = picked;
        picked->stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Busy));
    });
    const int64_t emg0 = gl::deloadStats().emergencyEvictCount.load();
    ASSERT_TRUE(s.relieveGrantPressure(dir));
    ASSERT_EQ(picks, 2);
    ASSERT_TRUE(taken == &first || taken == &second);
    gl::Memory* const other = taken == &first ? &second : &first;
    ASSERT_EQ(gl::deloadStats().emergencyEvictCount.load() - emg0, int64_t(1));
    ASSERT_TRUE(((*taken).lbMemory).manager.resident());
    ASSERT_FALSE(((*other).lbMemory).manager.resident());
    ASSERT_EQ(((*other).stewardClaim).load(), static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(((kept).lbMemory).manager.resident());

    // The claimed block is still busy and the other is dumped: no candidate.
    ASSERT_FALSE(s.relieveGrantPressure(dir));
    // The other worker lets go: its block is the next victim.
    taken->stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_TRUE(s.relieveGrantPressure(dir));
    ASSERT_FALSE(((*taken).lbMemory).manager.resident());
    s.setAfterVictimPickForTest(nullptr);
    s.endPhaseWindow();
}

TEST(steward, io_thread_count_clamps_and_overrides) {
    // The executor-pool sizing policy: workers / kIoThreadsPerWorkers clamped
    // to [kIoThreadsMin, kIoThreadsMax]; a nonzero override forces the count
    // (the kIoThreadsOverride concurrency-isolation switch).
    ASSERT_EQ(gl::steward::ioThreadCountFor(0, 0), 2u);    // no hint -> floor
    ASSERT_EQ(gl::steward::ioThreadCountFor(8, 0), 2u);
    ASSERT_EQ(gl::steward::ioThreadCountFor(16, 0), 2u);
    ASSERT_EQ(gl::steward::ioThreadCountFor(32, 0), 4u);   // production
    ASSERT_EQ(gl::steward::ioThreadCountFor(64, 0), 8u);
    ASSERT_EQ(gl::steward::ioThreadCountFor(256, 0), 8u);  // ceiling
    ASSERT_EQ(gl::steward::ioThreadCountFor(32, 1), 1u);   // isolation switch
    ASSERT_EQ(gl::steward::ioThreadCountFor(0, 3), 3u);    // explicit force
}

TEST(steward, executor_lane_priority_flips_to_low_below_emergency_floor) {
    // Executors serve the HIGH (prefetch-load) lane first EXCEPT when free
    // blocks sit below the emergency floor — then the LOW (eviction) lane
    // goes first, so evictions never starve behind reloads with no blocks to
    // land in. Made observable through runOneIoTaskForTest, which pops with
    // the same rule the executors use.
    const std::string dir = freshStewardDir("test_steward_lane_flip");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    // A Dumped LB INSIDE the prefetch region -> a HIGH load task; an Idle
    // victim BEHIND the window -> a LOW eviction task.
    gl::Memory victim;
    victim.setExprKey("(flip_victim)");
    ((victim).isActive) = true;
    ((victim).intEncodedStatements).push_back(stewardExpr(61));
    gl::Memory filler;
    filler.setExprKey("(flip_filler)");
    ((filler).isActive) = true;
    ((filler).intEncodedStatements).push_back(stewardExpr(62));
    gl::Memory ahead;
    ahead.setExprKey("(flip_ahead)");
    ((ahead).isActive) = true;
    ((ahead).intEncodedStatements).push_back(stewardExpr(63));
    ahead.deloadStaticContainersRaw(dir);
    ((ahead).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // Window [keepLo=1, keepHi=5) at cursor 2 over {victim, filler, ahead}:
    // index 0 behind (eviction candidate), index 2 in the prefetch region.
    std::vector<gl::Memory*> order = { &victim, &filler, &ahead };
    std::atomic<std::size_t> cursor{ 2 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    // Reserve 4 -> emergency floor 1 (floors scale together); free is 0, so
    // the plan wants evictions AND the pop rule sees an emergency.
    s.setReserveBlocksForTest(4);
    s.setMinEvictBlocksForTest(1);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(1));
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(1));

    // free (0) < floor (1): the LOW lane goes first — the eviction runs.
    ASSERT_EQ(s.runOneIoTaskForTest(), 2);
    ASSERT_FALSE(((victim).lbMemory).manager.resident());

    // Pressure relieved: free (4) >= floor (1) — HIGH first again.
    for (char* b : held) pressure.releaseBlock(b);
    held.clear();
    ASSERT_EQ(s.runOneIoTaskForTest(), 1);
    ASSERT_TRUE(((ahead).lbMemory).manager.resident());
    ASSERT_EQ(((ahead).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_EQ(s.runOneIoTaskForTest(), 0);   // both rings empty

    s.endPhaseWindow();
    s.setPressurePoolForTest(nullptr);
}

TEST(steward, planner_enqueue_dedups_drops_count_and_stale_tasks_drop) {
    // Three ring contracts in one fixture. (1) DEDUP: a second planning pass
    // over an unchanged window re-enqueues nothing (ring depth unchanged).
    // (2) DROP: a victim population beyond kIoRingCapacity fills the LOW
    // ring; the first overflow ends the plan and is counted (the designed
    // load-shedding — the planner regenerates next pass). (3) STALE DROP:
    // closing the window invalidates the queued generation, so a drain
    // executes NOTHING — no eviction runs, every LB stays resident.
    const std::string dir = freshStewardDir("test_steward_ring_contracts");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    const std::size_t n = gl::steward::kIoRingCapacity + 44;   // 300
    std::deque<gl::Memory> lbs;
    for (std::size_t i = 0; i < n; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(ring_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        ((lbs.back()).intEncodedStatements).push_back(
            stewardExpr(static_cast<int16_t>(i % 1000)));
    }
    std::vector<gl::Memory*> order;
    for (std::size_t i = 0; i < n; ++i) order.push_back(&lbs[i]);

    // Cursor near the end: window [297, 302) over n=300; every index below
    // 297 is an eviction candidate (297 candidates > 256 slots).
    std::atomic<std::size_t> cursor{ 298 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.setReserveBlocksForTest(1 << 20);          // unreachable: wants them all
    s.setMinEvictBlocksForTest(1);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);

    const int64_t drop0 = gl::deloadStats().evictDroppedFullRing.load();
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(false), gl::steward::kIoRingCapacity);
    ASSERT_EQ(gl::deloadStats().evictDroppedFullRing.load() - drop0,
              static_cast<int64_t>(1));

    // (1) Re-plan without draining: every candidate is either queued
    // (Duplicate) or dropped once more at the full ring — depth unchanged.
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(false), gl::steward::kIoRingCapacity);
    ASSERT_EQ(gl::deloadStats().evictDroppedFullRing.load() - drop0,
              static_cast<int64_t>(2));

    // (3) Close the window, then drain: the queued generation is stale, so
    // every task drops — zero evictions, everything still resident.
    s.endPhaseWindow();
    const int64_t evict0 = gl::deloadStats().evictCount.load();
    s.drainIoRingsForTest();
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(0));
    ASSERT_EQ(gl::deloadStats().evictCount.load() - evict0,
              static_cast<int64_t>(0));
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[100]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[296]).lbMemory).manager.resident());

    s.setPressurePoolForTest(nullptr);
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, async_dump_publishes_dumped_only_after_blocks_returned) {
    // The async dump contract through the LIVE executor pool: an eviction
    // task holds the LB Busy and its blocks until the raw image write
    // completes, releases the blocks, and only THEN publishes Dumped — so
    // observing Dumped from another thread guarantees the image is complete
    // on disk and the blocks are back in the pool.
    const std::string dir = freshStewardDir("test_steward_async_dump");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    gl::Memory victim;
    victim.setExprKey("(async_dump_victim)");
    ((victim).isActive) = true;
    for (int16_t i = 0; i < 25; ++i)
        ((victim).intEncodedStatements).push_back(stewardExpr(i));
    gl::Memory filler;
    filler.setExprKey("(async_dump_filler)");
    ((filler).isActive) = true;
    ((filler).intEncodedStatements).push_back(stewardExpr(71));

    std::vector<gl::Memory*> order = { &victim, &filler };
    std::atomic<std::size_t> cursor{ 2 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.setMinEvictBlocksForTest(1);
    s.start(/*workers=*/8);                     // live planner + 2 executors
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);

    // The live planner plans the eviction on its poll; an executor runs it.
    bool dumped = false;
    for (int spin = 0; spin < 20000; ++spin) {
        if (((victim).stewardClaim).load(std::memory_order_acquire)
            == static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped)) {
            dumped = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    ASSERT_TRUE(dumped);
    // Dumped observed => blocks already returned, image already recorded,
    // and this (sole) dump's in-flight accounting already unwound.
    ASSERT_FALSE(((victim).lbMemory).manager.resident());
    ASSERT_EQ(static_cast<int>(((victim).deloadFiles).size()), 1);
    ASSERT_TRUE(std::filesystem::exists(
        std::filesystem::path(dir) / ((victim).deloadFiles).front()));
    ASSERT_EQ(s.inFlightBlocks(), static_cast<int64_t>(0));
    ASSERT_EQ(s.inFlightBytes(), static_cast<int64_t>(0));

    s.endPhaseWindow();
    s.quiesce();
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(0));
    s.stop();
    s.setPressurePoolForTest(nullptr);

    victim.ensureLoaded(dir);
    ASSERT_EQ(((victim).intEncodedStatements).size(), 25);
    ASSERT_EQ(((victim).intEncodedStatements)[24].nameId,
              static_cast<int16_t>(24));
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, prefetch_head_loads_next_iteration_head) {
    // The barrier head prefetch: one-shot HIGH-lane loads for the Dumped,
    // still-active LBs among order[0, count) — no window open (the tasks
    // carry the any-window sentinel). Skips: inactive (discharged this
    // barrier), claimed, resident (idempotence), and anything at or beyond
    // `count`.
    const std::string dir = freshStewardDir("test_steward_prefetch_head");
    auto fill = [](gl::Memory& m, const std::string& key, int16_t seed) {
        m.setExprKey(key.c_str());
        ((m).isActive) = true;
        ((m).intEncodedStatements).push_back(stewardExpr(seed));
    };
    gl::Memory coldHead;      // index 0: Dumped + active -> loaded
    fill(coldHead, "(ph_cold_head)", 81);
    coldHead.deloadStaticContainersRaw(dir);
    ((coldHead).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    gl::Memory warm;          // index 1: resident Idle -> untouched
    fill(warm, "(ph_warm)", 82);
    gl::Memory coldInactive;  // index 2: Dumped but INACTIVE -> skipped
    fill(coldInactive, "(ph_cold_inactive)", 83);
    coldInactive.deloadStaticContainersRaw(dir);
    ((coldInactive).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ((coldInactive).isActive) = false;
    gl::Memory claimed;       // index 3: WorkerOwned -> skipped
    fill(claimed, "(ph_claimed)", 84);
    ((claimed).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    gl::Memory coldTail;      // index 4: Dumped + active but BEYOND count
    fill(coldTail, "(ph_cold_tail)", 85);
    coldTail.deloadStaticContainersRaw(dir);
    ((coldTail).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    std::vector<gl::Memory*> order = {
        &coldHead, &warm, &coldInactive, &claimed, &coldTail };
    gl::MemorySteward s;
    s.prefetchHead(&order, /*count=*/4, dir);
    // Exactly one load enqueued: the Dumped active head inside [0, 4).
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(1));
    s.drainIoRingsForTest();

    ASSERT_TRUE(((coldHead).lbMemory).manager.resident());
    ASSERT_EQ(((coldHead).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_EQ(((coldHead).intEncodedStatements).size(), 1);
    ASSERT_EQ(((coldHead).intEncodedStatements)[0].nameId,
              static_cast<int16_t>(81));
    ASSERT_TRUE(((warm).lbMemory).manager.resident());
    ASSERT_FALSE(((coldInactive).lbMemory).manager.resident());
    ASSERT_EQ(((claimed).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_FALSE(((coldTail).lbMemory).manager.resident());

    // Idempotent when the head is warm: a second call enqueues nothing.
    s.prefetchHead(&order, /*count=*/4, dir);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
}

TEST(steward, prefetch_head_respects_budget) {
    // The PREFETCH BUDGET at the head-prefetch issue site: enqueueing stops
    // when the estimated blocks of the issued loads reach
    // reserveBlocks_ / kPrefetchBudgetDivisor. These loads execute with no
    // window open (no planner eviction can relieve them; the executor load
    // path has no valve), so pending loads must always fit inside the
    // reserve's free blocks — the unbudgeted burst was the 4 GiB teardown
    // wall. Six one-block dumped LBs against a budget of 4/2 = 2 blocks:
    // exactly two loads enqueue; the tail stays cold (a DEFINED stop — the
    // un-warmed tail self-loads through the phase-1 handshake).
    const std::string dir = freshStewardDir("test_steward_head_budget");
    std::deque<gl::Memory> lbs;
    for (int i = 0; i < 6; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(hb_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        for (int k = 0; k < 200; ++k)
            ((lbs.back()).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(k)));
        lbs.back().deloadStaticContainersRaw(dir);
        ((lbs.back()).stewardClaim).store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
        // The budget estimate comes from the raw image: one block each.
        ASSERT_TRUE(lbs.back().lastRawImageBytes() > 0);
        ASSERT_TRUE(lbs.back().lastRawImageBytes()
                    <= gl::staticMemory().blockBytes());
    }
    std::vector<gl::Memory*> order;
    for (int i = 0; i < 6; ++i) order.push_back(&lbs[i]);

    gl::MemorySteward s;
    s.setReserveBlocksForTest(4);            // budget = 4 / 2 = 2 blocks
    s.prefetchHead(&order, /*count=*/6, dir);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(2));
    s.drainIoRingsForTest();
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[1]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[2]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[5]).lbMemory).manager.resident());
}

TEST(steward, planner_prefetch_respects_budget) {
    // The PREFETCH BUDGET at the planner's per-pass HIGH-lane issue site:
    // pending queued load blocks plus this pass's issues never exceed the
    // budget — the load-side twin of the eviction projection. Six one-block
    // dumped LBs inside the prefetch region against a budget of 2: the pass
    // plans exactly two loads, and a re-plan adds nothing (the queued
    // blocks are counted under the mutex).
    const std::string dir = freshStewardDir("test_steward_planner_budget");
    std::deque<gl::Memory> lbs;
    for (int i = 0; i < 8; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(pb_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        for (int k = 0; k < 200; ++k)
            ((lbs.back()).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(k)));
    }
    // The first six go cold; the prefetch region [0, 6) covers exactly them.
    for (int i = 0; i < 6; ++i) {
        lbs[i].deloadStaticContainersRaw(dir);
        ((lbs[i]).stewardClaim).store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    }
    std::vector<gl::Memory*> order;
    for (int i = 0; i < 8; ++i) order.push_back(&lbs[i]);

    gl::MemorySteward s;
    s.setReserveBlocksForTest(4);            // budget = 2 blocks
    std::atomic<std::size_t> cursor{ 0 };    // region [0, 2 + 4) = [0, 6)
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/2, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/2);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(2));
    // A second planning pass adds nothing: the two queued loads already
    // fill the budget.
    s.maintainWorkingSet(&cursor, &order, /*workers=*/2);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(2));
    s.drainIoRingsForTest();
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[1]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[2]).lbMemory).manager.resident());
    s.endPhaseWindow();
}

TEST(steward, discard_queued_io_tasks_drops_everything_unstarted) {
    // prove()'s teardown load-shedding: discardQueuedIoTasks drops every
    // queued-but-unstarted task on both rings — after the last iteration
    // the head warm-up is pure waste, and with no window open nothing could
    // relieve its grants. A subsequent drain executes NOTHING.
    const std::string dir = freshStewardDir("test_steward_discard");
    std::deque<gl::Memory> lbs;
    for (int i = 0; i < 3; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(dq_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        ((lbs.back()).intEncodedStatements).push_back(
            stewardExpr(static_cast<int16_t>(60 + i)));
        lbs.back().deloadStaticContainersRaw(dir);
        ((lbs.back()).stewardClaim).store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    }
    std::vector<gl::Memory*> order;
    for (int i = 0; i < 3; ++i) order.push_back(&lbs[i]);

    gl::MemorySteward s;                     // default budget: all three fit
    s.prefetchHead(&order, /*count=*/3, dir);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(3));
    s.discardQueuedIoTasks();
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(0));
    s.drainIoRingsForTest();                 // nothing left to execute
    for (int i = 0; i < 3; ++i) {
        ASSERT_FALSE(((lbs[i]).lbMemory).manager.resident());
        ASSERT_EQ(((lbs[i]).stewardClaim).load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    }
}

TEST(steward, seam_door_phase4_reloads_claim_correct) {
    // The barrier-seam DOOR: a seam reload goes through the uniform
    // handshake with the phase-4 (barrier) telemetry bucket, so the claim
    // word ends consistent — Dumped-but-resident (the 4 GiB forensic
    // census's 290-LB anomaly, produced by direct ensureLoaded calls that
    // bypassed the claim word) is impossible by construction, and the
    // handshake's Dumped-implies-not-resident assert would catch any
    // bypass loudly. The assert's positive path runs in every round-trip
    // here; its firing path aborts the process and is untestable, like
    // every assert in this suite.
    const std::string dir = freshStewardDir("test_steward_seam_door");
    gl::MemorySteward s;
    gl::Memory recipient;
    recipient.setExprKey("(seam_recipient)");
    ((recipient).isActive) = true;
    ((recipient).intEncodedStatements).push_back(stewardExpr(95));
    recipient.deloadStaticContainersRaw(dir);       // -> cold
    ((recipient).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_FALSE(((recipient).lbMemory).manager.resident());

    // The door: claim + reload under phase 4 (the barrier bucket).
    s.claimAndLoadForWork(recipient, /*phase=*/4, dir);
    ASSERT_EQ(((recipient).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((recipient).lbMemory).manager.resident());
    ASSERT_EQ(((recipient).intEncodedStatements).size(), 1);
    ASSERT_EQ(((recipient).intEncodedStatements)[0].nameId,
              static_cast<int16_t>(95));
    // ... the seam writes its deposit here, under WorkerOwned ...
    ((recipient).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle),
        std::memory_order_release);
    // Claim-correct end state: Idle + resident (evictable again).
    ASSERT_EQ(((recipient).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_TRUE(((recipient).lbMemory).manager.resident());
}

TEST(steward, barrier_seam_window_pinned_cursor_keeps_head_evicts_tail) {
    // BARRIER SEAM WINDOW B semantics: between iterations the next use of
    // active[i] IS position i, so a window with the cursor PINNED AT 0 keeps
    // the next iteration's head resident and evicts everything else
    // farthest-first while the (random-access) drains churn. Recipient churn
    // is correct behavior: a door-reloaded recipient released to Idle is
    // immediately eligible again and the next planning pass re-evicts it.
    const std::string dir = freshStewardDir("test_steward_seam_window");
    const std::size_t n = 20;
    const unsigned workers = 1;          // pinned window [0, 3)
    const int deficitLbs = 3;

    std::deque<gl::Memory> lbs;
    for (std::size_t i = 0; i < n; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(sw_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        for (int k = 0; k < 200; ++k)
            ((lbs.back()).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(k)));
    }
    std::vector<gl::Memory*> order;
    for (std::size_t i = 0; i < n; ++i) order.push_back(&lbs[i]);
    const int64_t b = ((lbs[0]).lbMemory).manager.blocksHeld();
    ASSERT_TRUE(b >= 1);

    gl::MemorySteward s;
    // The pager's free memory: the main pool capped by the shared RAM budget.
    const int64_t free0 = gl::staticMemory().freeBlocks();
    s.setReserveBlocksForTest(free0 + deficitLbs * b);
    s.setMinEvictBlocksForTest(1);

    std::atomic<std::size_t> cursor{ 0 };   // PINNED — never advanced
    s.beginPhaseWindow(/*phase=*/4, &cursor, &order, workers, dir);
    s.maintainWorkingSet(&cursor, &order, workers);
    s.drainIoRingsForTest();

    // Farthest-first from the pinned origin: the TAIL evicts, exactly the
    // deficit; the head [0, 3) — the next iteration's first LBs — is kept.
    ASSERT_FALSE(((lbs[n - 1]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[n - 2]).lbMemory).manager.resident());
    ASSERT_FALSE(((lbs[n - 3]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[n - 4]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[1]).lbMemory).manager.resident());
    ASSERT_TRUE(((lbs[2]).lbMemory).manager.resident());

    // RECIPIENT CHURN: a random-access seam deposit door-reloads an evicted
    // tail LB, writes under WorkerOwned, releases Idle...
    s.claimAndLoadForWork(lbs[n - 1], /*phase=*/4, dir);
    ASSERT_EQ(((lbs[n - 1]).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    ASSERT_TRUE(((lbs[n - 1]).lbMemory).manager.resident());
    ((lbs[n - 1]).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle),
        std::memory_order_release);

    // ...and the next planning pass takes it right back (its reload consumed
    // reserve blocks; it is the farthest eligible victim behind the pinned
    // head) — the churn the design accepts as correct.
    s.maintainWorkingSet(&cursor, &order, workers);
    s.drainIoRingsForTest();
    ASSERT_FALSE(((lbs[n - 1]).lbMemory).manager.resident());
    ASSERT_EQ(((lbs[n - 1]).stewardClaim).load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(((lbs[0]).lbMemory).manager.resident());   // head still kept

    s.endPhaseWindow();
}

TEST(steward, exhaustion_reporter_census_runs_under_pool_mutex) {
    // The forensic exhaustion trap. The DEATH PATH ITSELF IS UNTESTABLE in
    // this harness: the real invocation site (grantLocked at the wall) is
    // immediately followed by an assert that aborts the whole process, and
    // the harness has no death-test support. What CAN be pinned is the exact
    // calling context: the manager's test seam takes the pool mutex and
    // invokes the installed reporter under it — precisely grantLocked's
    // context minus the abort. A census that re-entered the manager (any
    // mutex-taking call) would DEADLOCK here and fail the suite loudly; a
    // clean return proves the no-re-entry contract, and the captured
    // arguments prove the counters arrive from the held-mutex read.
    const std::string dir = freshStewardDir("test_steward_exhaustion");
    gl::GlobalMemoryManager pool;
    pool.init(kStewardTestCfg);                 // 4 blocks
    char* b1 = pool.acquireBlock();
    char* b2 = pool.acquireBlock();             // blocksInUse = 2

    // A small grid covering the census buckets: Idle+resident (an eligible
    // victim), Dumped (cold), WorkerOwned (pinned).
    gl::Memory idleLb;
    idleLb.setExprKey("(exh_idle)");
    ((idleLb).isActive) = true;
    ((idleLb).intEncodedStatements).push_back(stewardExpr(91));
    gl::Memory dumpedLb;
    dumpedLb.setExprKey("(exh_dumped)");
    ((dumpedLb).isActive) = true;
    ((dumpedLb).intEncodedStatements).push_back(stewardExpr(92));
    dumpedLb.deloadStaticContainersRaw(dir);
    ((dumpedLb).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    gl::Memory ownedLb;
    ownedLb.setExprKey("(exh_owned)");
    ((ownedLb).isActive) = true;
    ((ownedLb).intEncodedStatements).push_back(stewardExpr(93));
    ((ownedLb).stewardClaim).store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    std::vector<gl::Memory*> grid = { &idleLb, &dumpedLb, &ownedLb };

    gl::MemorySteward s;                        // census reads its atomics
    bool reported = false;
    int64_t seenInUse = -1;
    int64_t seenTotal = -1;
    pool.setExhaustionReporter(
        [&](int64_t inUse, int64_t total) {
            reported = true;
            seenInUse = inUse;
            seenTotal = total;
            // The production census body, under the held pool mutex — the
            // no-re-entry audit made executable.
            gl::printExhaustionCensus(grid, &s, inUse, total);
        });
    std::ostringstream report;
    auto* previousBuffer = std::cerr.rdbuf(report.rdbuf());
    pool.invokeExhaustionReporterForTest();
    std::cerr.rdbuf(previousBuffer);
    ASSERT_TRUE(report.str().find("[EXHAUSTION] census over 3 grid LBs") != std::string::npos);
    ASSERT_TRUE(report.str().find("scratch arenas:") != std::string::npos);
    // (The census's UNATTRIBUTED line goes negative in THIS fixture — the
    // grid LBs' blocks live on the process pool while the counters passed in
    // are the private pool's. In production both come from the same main
    // pool, so the residue is coherent; the test pins the call contract, not
    // the arithmetic.)

    ASSERT_TRUE(reported);
    ASSERT_EQ(seenInUse, static_cast<int64_t>(2));
    ASSERT_EQ(seenTotal, static_cast<int64_t>(4));

    pool.setExhaustionReporter(nullptr);        // the scope-guard lifecycle
    pool.releaseBlock(b1);
    pool.releaseBlock(b2);
}

TEST(steward, stress_concurrent_dump_load_disjoint_lbs_across_executors) {
    // The executor-pool stress: a live planner + executor pool continuously
    // evicts out-of-window LBs and reloads prefetch-region ones, while four
    // test worker threads concurrently claim, verify, and release DISJOINT
    // LB subsets through the production handshake (whose emergency valve
    // also fires on every claim — free blocks are pinned at 0). Repeated
    // concurrent dump/load traffic on the same claim words from executors,
    // the planner, and workers at once; the pass criterion is pure content
    // integrity plus a clean quiesce.
    const std::string dir = freshStewardDir("test_steward_stress");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);             // 4 blocks
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    const std::size_t n = 16;
    std::deque<gl::Memory> lbs;
    for (std::size_t i = 0; i < n; ++i) {
        lbs.emplace_back();
        lbs.back().setExprKey(("(st_" + std::to_string(i) + ")").c_str());
        ((lbs.back()).isActive) = true;
        // Distinct content signature per LB: 10 + i rows, seeded by i.
        for (int16_t k = 0; k < static_cast<int16_t>(10 + i); ++k)
            ((lbs.back()).intEncodedStatements).push_back(
                stewardExpr(static_cast<int16_t>(i * 100 + k)));
    }
    std::vector<gl::Memory*> order;
    for (std::size_t i = 0; i < n; ++i) order.push_back(&lbs[i]);

    // Window [7, 11) at a fixed cursor 8: indices 0..6 and 11..15 are the
    // executors' eviction hunting ground; 8..10 the prefetch region.
    std::atomic<std::size_t> cursor{ 8 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.setMinEvictBlocksForTest(1);
    s.start(/*workers=*/32);                    // 4 executors
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);

    // Four workers, four DISJOINT subsets of four LBs each; every claim
    // round-trips the production handshake and verifies content.
    std::atomic<int> contentErrors{ 0 };
    auto workerFn = [&](unsigned w) {
        for (int round = 0; round < 20; ++round) {
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t i = w * 4 + k;
                gl::Memory& lb = lbs[i];
                s.claimAndLoadForWork(lb, /*phase=*/(round % 3) + 1, dir);
                if (((lb).intEncodedStatements).size()
                        != static_cast<int32_t>(10 + i)
                    || ((lb).intEncodedStatements)[0].nameId
                           != static_cast<int16_t>(i * 100))
                    contentErrors.fetch_add(1);
                ((lb).stewardClaim).store(
                    static_cast<uint8_t>(gl::Memory::StewardClaim::Idle),
                    std::memory_order_release);
            }
        }
    };
    std::vector<std::thread> workers;
    for (unsigned w = 0; w < 4; ++w) workers.emplace_back(workerFn, w);
    for (std::thread& t : workers) t.join();

    s.endPhaseWindow();
    s.quiesce();
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(0));
    ASSERT_EQ(s.inFlightBlocks(), static_cast<int64_t>(0));
    s.stop();
    s.setPressurePoolForTest(nullptr);

    ASSERT_EQ(contentErrors.load(), 0);
    // The stress really moved dump/load traffic.
    ASSERT_TRUE(gl::deloadStats().rawDumpCount.load() > 0);
    // Final integrity sweep: every LB reloads to its exact signature.
    for (std::size_t i = 0; i < n; ++i) {
        lbs[i].ensureLoaded(dir);
        ASSERT_EQ(((lbs[i]).intEncodedStatements).size(),
                  static_cast<int32_t>(10 + i));
        ASSERT_EQ(((lbs[i]).intEncodedStatements)[0].nameId,
                  static_cast<int16_t>(i * 100));
    }
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, frozen_order_view_preserves_storage_and_empty_registration) {
    gl::MemoryOrderView closed;
    ASSERT_FALSE(closed.valid());
    gl::MemoryOrderView empty(nullptr, 0);
    ASSERT_TRUE(empty.valid());
    ASSERT_EQ(empty.size(), std::size_t(0));
    gl::Memory a, b;
    std::vector<gl::Memory*> pointers{&a, &b};
    gl::MemoryOrderView processor(&pointers);
    gl::MemoryOrderView pooled(pointers.data(), pointers.size());
    ASSERT_EQ(processor.size(), pooled.size());
    ASSERT_EQ(processor[0], &a);
    ASSERT_EQ(pooled[1], &b);
    const auto captured = pooled;
    pooled = gl::MemoryOrderView{};
    ASSERT_FALSE(pooled.valid());
    ASSERT_EQ(captured[0], &a);
}

TEST(steward, inactive_undischarged_lb_evicts_and_never_prefetches_while_discharged_stays_skipped) {
    // An LB that turned !isActive mid-burst (or in Phase 4) without yet being
    // discharged must be raw-evictable under reserve pressure, must NEVER be
    // evicted once dischargedForever is true, and must NEVER be prefetched.
    const std::string dir = freshStewardDir("test_steward_inactive_undischarged");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    gl::Memory discharged;
    discharged.setExprKey("(iu_discharged)");
    discharged.isActive = false;
    discharged.dischargedForever = true;
    discharged.intEncodedStatements.push_back(stewardExpr(101));

    gl::Memory inactiveResident;
    inactiveResident.setExprKey("(iu_inactive)");
    inactiveResident.isActive = false;
    inactiveResident.dischargedForever = false;
    inactiveResident.intEncodedStatements.push_back(stewardExpr(102));

    gl::Memory keptActive0;
    keptActive0.setExprKey("(iu_kept_0)");
    keptActive0.isActive = true;
    keptActive0.dischargedForever = false;
    keptActive0.intEncodedStatements.push_back(stewardExpr(103));

    gl::Memory keptActive1;
    keptActive1.setExprKey("(iu_kept_1)");
    keptActive1.isActive = true;
    keptActive1.dischargedForever = false;
    keptActive1.intEncodedStatements.push_back(stewardExpr(104));

    // Reserve = 100 blocks with 0 free in pressure pool so both laps want a victim.
    // With workers = 1 and cursor = 3, keepLo = 2 and keepHi = 6: the backward
    // Belady drain starts at i = 1 (&discharged, strictly behind keepLo and
    // skipped solely by lb->dischargedForever) before reaching i = 0
    // (&inactiveResident, evicted).
    std::vector<gl::Memory*> order = { &inactiveResident, &discharged, &keptActive0, &keptActive1 };
    std::atomic<std::size_t> cursor{ 3 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.setReserveBlocksForTest(100);
    s.setMinEvictBlocksForTest(1);

    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    s.drainIoRingsForTest();
    s.endPhaseWindow();

    ASSERT_FALSE(inactiveResident.lbMemory.manager.resident());
    ASSERT_EQ(inactiveResident.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(discharged.lbMemory.manager.resident());
    ASSERT_EQ(discharged.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));

    // Also verify Dumped inactive LBs are NEVER prefetched when inside [cursor, keepHi)
    // or during barrier prefetchHead (zero reserve so drain doesn't evict keptActive1).
    cursor.store(0);
    s.setReserveBlocksForTest(0);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(/*high=*/true), static_cast<std::size_t>(0));
    s.drainIoRingsForTest();
    s.endPhaseWindow();
    ASSERT_FALSE(inactiveResident.lbMemory.manager.resident());
    ASSERT_TRUE(keptActive0.lbMemory.manager.resident());
    ASSERT_TRUE(keptActive1.lbMemory.manager.resident());

    s.prefetchHead(&order, /*count=*/4, dir);
    ASSERT_EQ(s.ioRingDepthForTest(/*high=*/true), static_cast<std::size_t>(0));
    ASSERT_FALSE(inactiveResident.lbMemory.manager.resident());

    // Directly verify MemorySteward::executeIoTask (IoTask::Kind::Evict)
    // refuses to evict an LB whose dischargedForever flipped true while queued.
    s.setReserveBlocksForTest(100);
    gl::Memory lateDischarged;
    lateDischarged.setExprKey("(iu_late_discharged)");
    lateDischarged.isActive = false;
    lateDischarged.dischargedForever = false;
    lateDischarged.intEncodedStatements.push_back(stewardExpr(105));
    std::vector<gl::Memory*> lateOrder = { &lateDischarged, &keptActive0, &keptActive1 };
    cursor.store(2);   // keepLo = 1: lateDischarged at i = 0 is queued as an eviction victim
    s.beginPhaseWindow(/*phase=*/1, &cursor, &lateOrder, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &lateOrder, /*workers=*/1);
    ASSERT_GE(s.ioRingDepthForTest(/*high=*/false), static_cast<std::size_t>(1));
    lateDischarged.dischargedForever = true;
    s.drainIoRingsForTest();
    s.endPhaseWindow();
    ASSERT_TRUE(lateDischarged.lbMemory.manager.resident());
    ASSERT_EQ(lateDischarged.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));

    s.setPressurePoolForTest(nullptr);
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward, pick_victim_from_skipped_filters_eligibility) {
    const std::string dir = freshStewardDir("test_steward_skipped_filter");
    gl::MemorySteward s;
    ASSERT_TRUE(s.pickVictimFromSkipped(gl::MemoryOrderView{}, 1) == nullptr);
    ASSERT_TRUE(s.pickVictimFromSkipped(gl::MemoryOrderView(nullptr, 0), 1) == nullptr);

    gl::Memory discharged;
    discharged.setExprKey("(sk_discharged)");
    discharged.dischargedForever = true;
    discharged.intEncodedStatements.push_back(stewardExpr(201));

    gl::Memory splitLb;
    splitLb.setExprKey("(sk_split)");
    splitLb.numberOfParts = 2;
    splitLb.intEncodedStatements.push_back(stewardExpr(202));

    gl::Memory busyLb;
    busyLb.setExprKey("(sk_busy)");
    busyLb.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Busy));
    busyLb.intEncodedStatements.push_back(stewardExpr(203));

    gl::Memory dumpedLb;
    dumpedLb.setExprKey("(sk_dumped)");
    dumpedLb.intEncodedStatements.push_back(stewardExpr(204));
    dumpedLb.deloadStaticContainersRaw(dir);
    dumpedLb.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    gl::Memory tinyIdle;
    tinyIdle.setExprKey("(sk_tiny)");
    tinyIdle.intEncodedStatements.push_back(stewardExpr(205));

    std::vector<gl::Memory*> skipped{
        &discharged, &splitLb, &busyLb, &dumpedLb, &tinyIdle
    };
    ASSERT_TRUE(s.pickVictimFromSkipped(gl::MemoryOrderView(&skipped), 2) == nullptr);
    ASSERT_EQ(s.pickVictimFromSkipped(gl::MemoryOrderView(&skipped), 1), &tinyIdle);
}

TEST(steward, skipped_resident_lbs_evicted_without_prefetch) {
    const std::string dir = freshStewardDir("test_steward_skipped_evict");
    gl::GlobalMemoryManager pressure;
    pressure.init(kStewardTestCfg);
    std::vector<char*> held;
    for (int i = 0; i < 4; ++i) held.push_back(pressure.acquireBlock());

    gl::Memory kept0;
    kept0.setExprKey("(sk_kept_0)");
    kept0.isActive = true;
    kept0.intEncodedStatements.push_back(stewardExpr(301));

    gl::Memory kept1;
    kept1.setExprKey("(sk_kept_1)");
    kept1.isActive = true;
    kept1.intEncodedStatements.push_back(stewardExpr(302));

    gl::Memory skippedResident;
    skippedResident.setExprKey("(sk_res)");
    skippedResident.isActive = true;
    skippedResident.intEncodedStatements.push_back(stewardExpr(303));

    gl::Memory skippedDumped;
    skippedDumped.setExprKey("(sk_dmp)");
    skippedDumped.isActive = true;
    skippedDumped.intEncodedStatements.push_back(stewardExpr(304));
    skippedDumped.deloadStaticContainersRaw(dir);
    skippedDumped.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // All active order[0..1] sits inside [keepLo=0, keepHi=3), so only
    // skippedResident can relieve pressure.
    std::vector<gl::Memory*> order{ &kept0, &kept1 };
    std::vector<gl::Memory*> skipped{ &skippedDumped, &skippedResident };
    std::atomic<std::size_t> cursor{ 0 };
    gl::MemorySteward s;
    s.setPressurePoolForTest(&pressure);
    s.setReserveBlocksForTest(100);
    s.setMinEvictBlocksForTest(1);

    // Worker valve path: evicts skippedResident directly while kept0/kept1 stay resident.
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir, &skipped);
    ASSERT_TRUE(s.evictOneForReload(dir));
    s.endPhaseWindow();
    ASSERT_FALSE(skippedResident.lbMemory.manager.resident());
    ASSERT_EQ(skippedResident.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(kept0.lbMemory.manager.resident());
    ASSERT_TRUE(kept1.lbMemory.manager.resident());

    // Reload skippedResident to Idle, then verify planner drain evicts it while
    // neither skipped LB receives a HIGH-lane prefetch load.
    s.claimAndLoadForWork(skippedResident, /*phase=*/1, dir);
    skippedResident.stewardClaim.store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle),
        std::memory_order_release);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir, &skipped);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(/*high=*/true), static_cast<std::size_t>(0));
    ASSERT_GE(s.ioRingDepthForTest(/*high=*/false), static_cast<std::size_t>(1));
    s.drainIoRingsForTest();
    s.endPhaseWindow();

    ASSERT_FALSE(skippedResident.lbMemory.manager.resident());
    ASSERT_EQ(skippedResident.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_FALSE(skippedDumped.lbMemory.manager.resident());
    ASSERT_EQ(skippedDumped.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(kept0.lbMemory.manager.resident());
    ASSERT_TRUE(kept1.lbMemory.manager.resident());

    s.setPressurePoolForTest(nullptr);
    for (char* b : held) pressure.releaseBlock(b);
}

TEST(steward,
     evict_one_for_reload_falls_back_inside_window_when_only_victims_are_in_window) {
    const std::string dir = freshStewardDir("test_steward_in_window_fallback");
    gl::MemorySteward s;
    s.setMinEvictBlocksForTest(1);

    ASSERT_TRUE(s.pickVictimInsideWindow(gl::MemoryOrderView{}, 0, 0, 2, 1)
                == nullptr);

    gl::Memory behindDone0;
    behindDone0.setExprKey("(iw_behind_0)");
    behindDone0.intEncodedStatements.push_back(stewardExpr(401));

    gl::Memory workerActive;
    workerActive.setExprKey("(iw_cur_1)");
    workerActive.stewardClaim.store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
    workerActive.intEncodedStatements.push_back(stewardExpr(402));

    gl::Memory aheadNear;
    aheadNear.setExprKey("(iw_ahead_2)");
    aheadNear.intEncodedStatements.push_back(stewardExpr(403));

    gl::Memory aheadFar;
    aheadFar.setExprKey("(iw_ahead_3)");
    aheadFar.intEncodedStatements.push_back(stewardExpr(404));

    // With workers=2 and cur=1: keepLo=0, keepHi=1+2+2*2=7, clamped to n=4.
    // All four LBs sit inside [keepLo, keepHi) and there are no skipped LBs.
    std::vector<gl::Memory*> order{
        &behindDone0, &workerActive, &aheadNear, &aheadFar
    };
    std::atomic<std::size_t> cursor{ 1 };

    // Ordering check on pickVictimInsideWindow directly:
    // behindDone0 in [keepLo, cur) comes first, then aheadFar (farthest in
    // [cur, keepHi)), then aheadNear. workerActive is skipped because Busy/WO.
    ASSERT_EQ(s.pickVictimInsideWindow(&order, 1, 0, 7, 1), &behindDone0);
    ASSERT_EQ(s.pickVictimInsideWindow(&order, 1, 1, 7, 1), &aheadFar);
    ASSERT_TRUE(s.pickVictimInsideWindow(&order, 1, 0, 7, 2) == nullptr);

    // Normal mode (`allowInWindow=false`): protects [keepLo, keepHi).
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/2, dir);
    ASSERT_FALSE(s.evictOneForReload(dir));
    ASSERT_TRUE(behindDone0.lbMemory.manager.resident());
    ASSERT_TRUE(aheadNear.lbMemory.manager.resident());
    ASSERT_TRUE(aheadFar.lbMemory.manager.resident());

    // End-to-end evictOneForReload OOM fallback (`allowInWindow=true`):
    ASSERT_TRUE(s.evictOneForReload(dir, /*allowInWindow=*/true));
    ASSERT_FALSE(behindDone0.lbMemory.manager.resident());
    ASSERT_EQ(behindDone0.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    ASSERT_TRUE(s.evictOneForReload(dir, /*allowInWindow=*/true));
    ASSERT_FALSE(aheadFar.lbMemory.manager.resident());
    ASSERT_EQ(aheadFar.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    ASSERT_TRUE(s.evictOneForReload(dir, /*allowInWindow=*/true));
    ASSERT_FALSE(aheadNear.lbMemory.manager.resident());
    ASSERT_EQ(aheadNear.stewardClaim.load(),
              static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // Only workerActive remains resident: evictOneForReload cleanly returns false.
    ASSERT_FALSE(s.evictOneForReload(dir, /*allowInWindow=*/true));
    ASSERT_TRUE(workerActive.lbMemory.manager.resident());
    s.endPhaseWindow();
}

TEST(steward, prefetch_suppressed_below_emergency_floor_and_end_phase_waits_for_planner) {
    const std::string dir = freshStewardDir("test_steward_prefetch_floor_and_close");

    gl::Memory dumpedLb;
    dumpedLb.setExprKey("(pf_floor_0)");
    dumpedLb.isActive = true;
    for (int i = 0; i < 64; ++i) dumpedLb.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(i)));
    dumpedLb.deloadStaticContainersRaw(dir);
    dumpedLb.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    std::vector<gl::Memory*> order{ &dumpedLb };
    std::atomic<std::size_t> cursor{ 0 };

    gl::MemorySteward s;
    const int64_t curFree = gl::staticMemory().freeBlocks();
    // Set emergency floor (reserve / kEmergencyFloorDivisor) above curFree so
    // availPrefetchBlocks is 0 and both planner prefetch and executor Load drop cleanly.
    s.setReserveBlocksForTest((curFree + 16) * gl::steward::kEmergencyFloorDivisor);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
    s.endPhaseWindow();

    // Even when a Load task is already queued at sufficient reserve, executeIoTask
    // drops it without loading if staticMemory().freeBlocks() < floor + est.
    s.setReserveBlocksForTest(4);
    s.beginPhaseWindow(/*phase=*/1, &cursor, &order, /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor, &order, /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(1));
    s.setReserveBlocksForTest((curFree + 16) * gl::steward::kEmergencyFloorDivisor);
    s.drainIoRingsForTest();
    ASSERT_FALSE(dumpedLb.lbMemory.manager.resident());
    s.endPhaseWindow();

    // Start live steward threads and verify endPhaseWindow synchronizes cleanly
    // across a planner pass before returning while order/skipped go out of scope.
    s.setReserveBlocksForTest(4);
    s.start(/*workers=*/1);
    {
        std::vector<gl::Memory*> localOrder{ &dumpedLb };
        std::vector<gl::Memory*> localSkipped;
        std::atomic<std::size_t> localCursor{ 0 };
        s.beginPhaseWindow(/*phase=*/1, &localCursor,
            gl::MemoryOrderView(localOrder.data(), localOrder.size()),
            /*workers=*/1, dir,
            gl::MemoryOrderView(localSkipped.data(), localSkipped.size()));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        s.endPhaseWindow();
    }
    s.quiesce();
    s.stop();
}

// Derived-cache trimming advances canonicalUses.version monotonically, marks
// raw state dirty, refuses to leave stale entries when wakes are deferred, and
// lets steward eviction reclaim blocks in RAM before falling through to a raw
// SSD dump on a second pass.
TEST(steward, evict_trims_derived_caches_before_raw_dump) {
    gl::GlobalMemoryManager pool;
    pool.init(gl::StaticMemoryConfig{ 16ull << 20, 256ull << 10 });
    gl::LbArena scratch(&pool);

    gl::Memory lb;
    lb.setExprKey("(evict_trim_0)");
    lb.lbMemory.canonicalUses.version = 7;
    const int64_t targetBytes =
        3 * static_cast<int64_t>(gl::staticMemory().blockBytes());
    for (int64_t i = 1; i <= 200000; ++i) {
        lb.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lb.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lb.lbMemory.canonicalUses.canClear());
    ASSERT_TRUE(lb.lbMemory.derivedCacheBytes() >= targetBytes);
    lb.computedCompoundClassVersion = 7;

    // First trim clears caches, bumps version monotonically, marks raw dirty,
    // invalidates computedCompoundClassVersion, and returns blocks to the pool.
    const int64_t blocksBefore = lb.lbMemory.manager.blocksHeld();
    const int64_t freed = lb.trimDerivedCaches(scratch);
    ASSERT_TRUE(freed > 0);
    ASSERT_EQ(lb.lbMemory.canonicalUses.version, 8);
    ASSERT_TRUE(lb.lbMemory.canonicalUses.hasRawChanges());
    ASSERT_EQ(lb.computedCompoundClassVersion, -1);
    ASSERT_TRUE(lb.lbMemory.manager.blocksHeld() < blocksBefore);
    ASSERT_EQ(lb.lbMemory.canonicalUses.memberVersions.count(), 0);

    // Deferred wakes guard: canonicalUses is excluded while deferWakes is set.
    lb.lbMemory.canonicalUses.memberVersions.upsert(42, 42);
    lb.lbMemory.canonicalUses.deferWakes = true;
    ASSERT_FALSE(lb.lbMemory.canonicalUses.canClear());
    ASSERT_EQ(lb.lbMemory.derivedCacheBytes(), static_cast<int64_t>(0));
    ASSERT_EQ(lb.trimDerivedCaches(scratch), static_cast<int64_t>(0));
    ASSERT_EQ(lb.lbMemory.canonicalUses.memberVersions.count(), 1);
    lb.lbMemory.canonicalUses.deferWakes = false;
    lb.lbMemory.canonicalUses.memberVersions.resetToFresh();

    // Steward eviction path: first pass trims and stays resident+Idle; second
    // pass (now already trimmed) falls through to raw dump (Dumped).
    // Include one canonical statement so lb retains >= 1 block after trimming,
    // and two placeholder LBs so cursor = 2 with workers = 1 satisfies
    // keepLo <= cur < keepHi with lb behind keepLo = 1.
    lb.intEncodedStatements.push_back(stewardExpr(501));
    for (int64_t i = 1; i <= 200000; ++i) {
        lb.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lb.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lb.lbMemory.derivedCacheBytes() >= targetBytes);
    gl::Memory curLb0;
    curLb0.setExprKey("(evict_trim_cur0)");
    gl::Memory curLb1;
    curLb1.setExprKey("(evict_trim_cur1)");
    const std::string dir = freshStewardDir("evict_trim_before_dump");
    gl::MemorySteward s;
    std::vector<gl::Memory*> order{ &lb, &curLb0, &curLb1 };
    std::atomic<std::size_t> cursor{ 2 };
    s.setReserveBlocksForTest(gl::staticMemory().freeBlocks() + 1000);
    s.setMinEvictBlocksForTest(1);
    s.beginPhaseWindow(/*phase=*/1, &cursor,
        gl::MemoryOrderView(order.data(), order.size()), /*workers=*/1, dir);
    ASSERT_TRUE(s.evictOneForReload(dir));
    ASSERT_TRUE(lb.lbMemory.manager.resident());
    ASSERT_EQ(lb.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_EQ(lb.lbMemory.derivedCacheBytes(), static_cast<int64_t>(0));
    ASSERT_EQ(lb.lbMemory.canonicalUses.version, 9);

    ASSERT_TRUE(s.evictOneForReload(dir));
    ASSERT_FALSE(lb.lbMemory.manager.resident());
    ASSERT_EQ(lb.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    s.endPhaseWindow();

    // Also exercise executeIoTask(IoTask::Kind::Evict): first pass trims and
    // keeps lbIo resident+Idle; second pass falls through to raw dump.
    gl::Memory lbIo;
    lbIo.setExprKey("(evict_trim_io)");
    lbIo.intEncodedStatements.push_back(stewardExpr(502));
    for (int64_t i = 1; i <= 200000; ++i) {
        lbIo.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lbIo.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lbIo.lbMemory.derivedCacheBytes() >= targetBytes);
    std::vector<gl::Memory*> order2{ &lbIo, &curLb0, &curLb1 };
    s.setReserveBlocksForTest(gl::staticMemory().freeBlocks() + 1000);
    s.beginPhaseWindow(/*phase=*/1, &cursor,
        gl::MemoryOrderView(order2.data(), order2.size()), /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor,
        gl::MemoryOrderView(order2.data(), order2.size()), /*workers=*/1);
    s.drainIoRingsForTest();
    ASSERT_TRUE(lbIo.lbMemory.manager.resident());
    ASSERT_EQ(lbIo.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ASSERT_EQ(lbIo.lbMemory.derivedCacheBytes(), static_cast<int64_t>(0));

    s.maintainWorkingSet(&cursor,
        gl::MemoryOrderView(order2.data(), order2.size()), /*workers=*/1);
    s.drainIoRingsForTest();
    ASSERT_FALSE(lbIo.lbMemory.manager.resident());
    ASSERT_EQ(lbIo.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    s.endPhaseWindow();
}

TEST(steward, eviction_only_window_empty_order_evicts_skipped_without_prefetch) {
    const std::string dir = freshStewardDir("test_steward_eviction_only_window");

    gl::Memory dumpedLb;
    dumpedLb.setExprKey("(evict_only_dumped)");
    dumpedLb.isActive = true;
    for (int i = 0; i < 64; ++i)
        dumpedLb.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(700 + i)));
    dumpedLb.deloadStaticContainersRaw(dir);
    dumpedLb.stewardClaim.store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped),
        std::memory_order_release);

    gl::Memory skippedLb1;
    skippedLb1.setExprKey("(evict_only_skip1)");
    skippedLb1.isActive = true;
    for (int i = 0; i < 64; ++i)
        skippedLb1.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(800 + i)));

    gl::Memory skippedLb2;
    skippedLb2.setExprKey("(evict_only_skip2)");
    skippedLb2.isActive = true;
    for (int i = 0; i < 64; ++i)
        skippedLb2.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(900 + i)));

    std::vector<gl::Memory*> skipped{ &dumpedLb, &skippedLb1, &skippedLb2 };
    std::atomic<std::size_t> cursor{ 0 };
    gl::MemorySteward s;
    s.setReserveBlocksForTest(gl::staticMemory().freeBlocks() + 1000);
    s.setMinEvictBlocksForTest(1);

    // Planner path: empty dispatch order must enqueue zero prefetch loads and
    // drain resident skipped blocks on the LOW lane.
    s.beginPhaseWindow(/*phase=*/4, &cursor,
        gl::MemoryOrderView(nullptr, 0), /*workers=*/1, dir,
        gl::MemoryOrderView(skipped.data(), skipped.size()));
    s.maintainWorkingSet(&cursor, gl::MemoryOrderView(nullptr, 0), /*workers=*/1);
    ASSERT_EQ(s.ioRingDepthForTest(true), static_cast<std::size_t>(0));
    ASSERT_EQ(s.ioRingDepthForTest(false), static_cast<std::size_t>(2));
    s.drainIoRingsForTest();
    ASSERT_FALSE(dumpedLb.lbMemory.manager.resident());
    ASSERT_FALSE(skippedLb1.lbMemory.manager.resident());
    ASSERT_EQ(skippedLb1.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_FALSE(skippedLb2.lbMemory.manager.resident());
    ASSERT_EQ(skippedLb2.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    s.endPhaseWindow();

    // Valve path: evictOneForReload under an empty dispatch order evicts a
    // resident skipped block and returns false once none remain.
    gl::Memory skippedLb3;
    skippedLb3.setExprKey("(evict_only_skip3)");
    skippedLb3.isActive = true;
    for (int i = 0; i < 64; ++i)
        skippedLb3.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(1000 + i)));
    std::vector<gl::Memory*> skipped2{ &dumpedLb, &skippedLb3 };
    s.beginPhaseWindow(/*phase=*/4, &cursor,
        gl::MemoryOrderView(nullptr, 0), /*workers=*/1, dir,
        gl::MemoryOrderView(skipped2.data(), skipped2.size()));
    ASSERT_TRUE(s.evictOneForReload(dir));
    ASSERT_FALSE(skippedLb3.lbMemory.manager.resident());
    ASSERT_EQ(skippedLb3.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_FALSE(dumpedLb.lbMemory.manager.resident());
    ASSERT_FALSE(s.evictOneForReload(dir));
    ASSERT_FALSE(s.evictOneForReload(dir, /*allowInWindow=*/true));
    s.endPhaseWindow();
}

TEST(steward, derived_cache_trim_headroom_skips_trim_under_tight_budget) {
    ASSERT_TRUE(gl::lbMemory().budget() == &gl::ramBudget());
    const int64_t targetBytes =
        3 * static_cast<int64_t>(gl::staticMemory().blockBytes());
    const int64_t lbBlockBytes =
        static_cast<int64_t>(gl::lbMemory().blockBytes());

    // Construct all blocks and intern their exprKeys before tightening the
    // budget so Memory::setExprKey never allocates from skeletonInterner()
    // while freeBytes() is zero.
    gl::Memory curLb0;
    curLb0.setExprKey("(trim_headroom_cur0)");
    gl::Memory curLb1;
    curLb1.setExprKey("(trim_headroom_cur1)");

    gl::Memory lb;
    lb.setExprKey("(trim_headroom_valve)");
    lb.intEncodedStatements.push_back(stewardExpr(1101));
    lb.lbMemory.canonicalUses.version = 7;
    for (int64_t i = 1; i <= 200000; ++i) {
        lb.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lb.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lb.lbMemory.derivedCacheBytes() >= targetBytes);

    gl::Memory lbIo;
    lbIo.setExprKey("(trim_headroom_io)");
    lbIo.intEncodedStatements.push_back(stewardExpr(1102));
    lbIo.lbMemory.canonicalUses.version = 11;
    for (int64_t i = 1; i <= 200000; ++i) {
        lbIo.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lbIo.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lbIo.lbMemory.derivedCacheBytes() >= targetBytes);

    gl::Memory lbInRelief;
    lbInRelief.setExprKey("(trim_headroom_in_relief)");
    lbInRelief.intEncodedStatements.push_back(stewardExpr(1103));
    lbInRelief.lbMemory.canonicalUses.version = 13;
    for (int64_t i = 1; i <= 200000; ++i) {
        lbInRelief.lbMemory.canonicalUses.memberVersions.upsert(i, static_cast<int32_t>(i));
        if (lbInRelief.lbMemory.derivedCacheBytes() >= targetBytes && i >= 10000) break;
    }
    ASSERT_TRUE(lbInRelief.lbMemory.derivedCacheBytes() >= targetBytes);

    const std::string dir = freshStewardDir("test_steward_trim_headroom_tight");
    const int64_t needBlocks = gl::steward::derivedCacheTrimScratchBlocks(lb);
    ASSERT_GE(needBlocks, static_cast<int64_t>(1));
    ASSERT_LT(needBlocks, lb.lbMemory.manager.blocksHeld());

    // Positive case: ample budget headroom permits derived-cache trimming.
    ASSERT_TRUE(gl::steward::hasDerivedCacheTrimHeadroom(lb));

    struct BudgetReservationGuard {
        gl::RamBudget& budget;
        int64_t bytes = 0;
        void reserve(int64_t n) {
            ASSERT_EQ(bytes, static_cast<int64_t>(0));
            if (n > 0) {
                ASSERT_TRUE(budget.tryReserve(n, gl::RamBudgetPool::Main));
                bytes = n;
            }
        }
        void releaseAll() {
            if (bytes > 0) {
                budget.release(bytes, gl::RamBudgetPool::Main);
                bytes = 0;
            }
        }
        ~BudgetReservationGuard() { releaseAll(); }
    } guard{ gl::ramBudget() };

    // Own idle committed blocks on lbMemory() alone supply headroom even when
    // budget->freeBytes() == 0.
    {
        std::vector<char*> warmed(static_cast<std::size_t>(needBlocks), nullptr);
        gl::lbMemory().acquireBlocks(
            static_cast<int32_t>(needBlocks), warmed.data(), gl::PoolPurpose::LbState);
        gl::lbMemory().releaseBlocks(
            warmed.data(), static_cast<int32_t>(needBlocks), gl::PoolPurpose::LbState);
    }
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_EQ(gl::ramBudget().freeBytes(), static_cast<int64_t>(0));
    ASSERT_GE(gl::ramBudget().idleBytesOf(&gl::lbMemory()), needBlocks * lbBlockBytes);
    ASSERT_TRUE(gl::steward::hasDerivedCacheTrimHeadroom(lb));
    guard.releaseAll();

    // Exact whole-block threshold: a sub-block remainder (needBlocks * lbBlockBytes - 1)
    // must fail, and releasing 1 byte to reach needBlocks * lbBlockBytes must pass.
    gl::lbMemory().trimIdleBlocks();
    ASSERT_EQ(gl::ramBudget().idleBytesOf(&gl::lbMemory()), static_cast<int64_t>(0));
    const int64_t subBlockReserve =
        gl::ramBudget().freeBytes() - (needBlocks * lbBlockBytes - 1);
    ASSERT_TRUE(subBlockReserve > static_cast<int64_t>(0));
    guard.reserve(subBlockReserve);
    ASSERT_EQ(gl::ramBudget().freeBytes(), needBlocks * lbBlockBytes - 1);
    ASSERT_FALSE(gl::steward::hasDerivedCacheTrimHeadroom(lb));
    gl::ramBudget().release(1, gl::RamBudgetPool::Main);
    guard.bytes -= 1;
    ASSERT_EQ(gl::ramBudget().freeBytes(), needBlocks * lbBlockBytes);
    ASSERT_TRUE(gl::steward::hasDerivedCacheTrimHeadroom(lb));
    guard.releaseAll();

    // Zero headroom: both valve and executor paths skip trimDerivedCaches,
    // ignore other pools' idle bytes, leave lbMemory().blocksInUse() unchanged,
    // and raw-dump directly.
    gl::lbMemory().trimIdleBlocks();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_EQ(gl::ramBudget().idleBytesOf(&gl::lbMemory()), static_cast<int64_t>(0));
    ASSERT_FALSE(gl::steward::hasDerivedCacheTrimHeadroom(lb));
    ASSERT_FALSE(gl::steward::hasDerivedCacheTrimHeadroom(lbIo));
    const int64_t lbBlocksBefore = gl::lbMemory().blocksInUse();

    gl::MemorySteward s;
    std::atomic<std::size_t> cursor{ 2 };
    s.setReserveBlocksForTest(gl::staticMemory().freeBlocks() + 1000);
    s.setMinEvictBlocksForTest(1);

    std::vector<gl::Memory*> order{ &lb, &curLb0, &curLb1 };
    s.beginPhaseWindow(/*phase=*/1, &cursor,
        gl::MemoryOrderView(order.data(), order.size()), /*workers=*/1, dir);
    ASSERT_TRUE(s.evictOneForReload(dir));
    ASSERT_FALSE(lb.lbMemory.manager.resident());
    ASSERT_EQ(lb.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_EQ(lb.lbMemory.canonicalUses.version, 7);
    ASSERT_EQ(gl::lbMemory().blocksInUse(), lbBlocksBefore);
    s.endPhaseWindow();

    // lb's returned staticMemory() blocks now sit idle on another pool; they
    // must not satisfy headroom for lbIo.
    ASSERT_TRUE(gl::ramBudget().idleBytesExcept(&gl::lbMemory()) > static_cast<int64_t>(0));
    ASSERT_FALSE(gl::steward::hasDerivedCacheTrimHeadroom(lbIo));

    std::vector<gl::Memory*> order2{ &lbIo, &curLb0, &curLb1 };
    s.beginPhaseWindow(/*phase=*/1, &cursor,
        gl::MemoryOrderView(order2.data(), order2.size()), /*workers=*/1, dir);
    s.maintainWorkingSet(&cursor,
        gl::MemoryOrderView(order2.data(), order2.size()), /*workers=*/1);
    s.drainIoRingsForTest();
    ASSERT_FALSE(lbIo.lbMemory.manager.resident());
    ASSERT_EQ(lbIo.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_EQ(lbIo.lbMemory.canonicalUses.version, 11);
    ASSERT_EQ(gl::lbMemory().blocksInUse(), lbBlocksBefore);
    s.endPhaseWindow();

    guard.releaseAll();

    // End-to-end nested-relief gate: even with ~16 GiB free on gl::ramBudget(),
    // evictOneForReload running inside RamBudget::relieveBeforeReserve must
    // skip trimDerivedCaches and raw-dump directly.
    ASSERT_TRUE(gl::steward::hasDerivedCacheTrimHeadroom(lbInRelief));
    std::vector<gl::Memory*> order3{ &lbInRelief, &curLb0, &curLb1 };
    s.beginPhaseWindow(/*phase=*/1, &cursor,
        gl::MemoryOrderView(order3.data(), order3.size()), /*workers=*/1, dir);

    gl::RamBudget privateBudget(2 * lbBlockBytes);
    ASSERT_TRUE(privateBudget.tryReserve(2 * lbBlockBytes, gl::RamBudgetPool::Main));
    bool sawInRelief = false;
    bool headroomInsideRelief = true;
    bool evictedInsideRelief = false;
    privateBudget.setPressureValve(
        [&] {
            sawInRelief = gl::RamBudget::inRelief();
            headroomInsideRelief = gl::steward::hasDerivedCacheTrimHeadroom(lbInRelief);
            evictedInsideRelief = s.evictOneForReload(dir);
            privateBudget.release(lbBlockBytes, gl::RamBudgetPool::Main);
            return evictedInsideRelief;
        },
        lbBlockBytes);

    ASSERT_FALSE(gl::RamBudget::inRelief());
    ASSERT_TRUE(privateBudget.relieveBeforeReserve(lbBlockBytes, nullptr));
    ASSERT_FALSE(gl::RamBudget::inRelief());
    ASSERT_TRUE(sawInRelief);
    ASSERT_FALSE(headroomInsideRelief);
    ASSERT_TRUE(evictedInsideRelief);
    ASSERT_FALSE(lbInRelief.lbMemory.manager.resident());
    ASSERT_EQ(lbInRelief.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_EQ(lbInRelief.lbMemory.canonicalUses.version, 13);
    s.endPhaseWindow();

    privateBudget.setPressureValve(nullptr, 0);
    privateBudget.release(lbBlockBytes, gl::RamBudgetPool::Main);
    ASSERT_EQ(privateBudget.usedBytes(), static_cast<int64_t>(0));
}

TEST(steward, evict_one_parked_block_two_tier_reverse_and_filters) {
    const std::string dir = freshStewardDir("test_steward_evict_parked");
    const auto fill = [](gl::Memory& m, const std::string& key, int count) {
        m.setExprKey(key.c_str());
        for (int i = 0; i < count; ++i)
            m.intEncodedStatements.push_back(stewardExpr(static_cast<int16_t>(i)));
    };
    const auto setClaim = [](gl::Memory& m, gl::Memory::StewardClaim c) {
        m.stewardClaim.store(static_cast<uint8_t>(c), std::memory_order_release);
    };

    // Empty valid view returns false cleanly.
    ASSERT_FALSE(gl::steward::evictOneParkedBlock(
        gl::MemoryOrderView(nullptr, 0), dir));

    gl::Memory largeEarly;
    fill(largeEarly, "(parked_large_early)", 8000);
    gl::Memory smallTail;
    fill(smallTail, "(parked_small_tail)", 40);
    gl::Memory discharged;
    fill(discharged, "(parked_discharged)", 8000);
    discharged.dischargedForever = true;
    gl::Memory split;
    fill(split, "(parked_split)", 8000);
    split.numberOfParts = 2;
    gl::Memory busy;
    fill(busy, "(parked_busy)", 8000);
    setClaim(busy, gl::Memory::StewardClaim::Busy);
    gl::Memory workerOwned;
    fill(workerOwned, "(parked_worker)", 8000);
    setClaim(workerOwned, gl::Memory::StewardClaim::WorkerOwned);
    gl::Memory dumped;
    fill(dumped, "(parked_dumped)", 40);
    dumped.deloadStaticContainersRaw(dir);
    setClaim(dumped, gl::Memory::StewardClaim::Dumped);
    gl::Memory zeroBlock;
    zeroBlock.setExprKey("(parked_zero_block)");

    const int64_t largeHeld = largeEarly.lbMemory.manager.blocksHeld();
    const int64_t smallHeld = smallTail.lbMemory.manager.blocksHeld();
    ASSERT_TRUE(largeHeld > smallHeld);
    ASSERT_EQ(zeroBlock.lbMemory.manager.blocksHeld(), static_cast<int64_t>(0));

    // Ordering places smallTail after largeEarly so tier 1 must skip smallTail
    // and pick split (eligible even with numberOfParts > 1), then largeEarly;
    // tier 2 (floorless) then picks smallTail.
    std::vector<gl::Memory*> parked{
        &zeroBlock, &largeEarly, &smallTail, &discharged, &split,
        &busy, &workerOwned, &dumped
    };
    const gl::MemoryOrderView view(parked.data(), parked.size());

    ASSERT_TRUE(gl::steward::evictOneParkedBlock(view, dir, largeHeld));
    ASSERT_FALSE(split.lbMemory.manager.resident());
    ASSERT_EQ(split.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(largeEarly.lbMemory.manager.resident());
    ASSERT_TRUE(smallTail.lbMemory.manager.resident());

    ASSERT_TRUE(gl::steward::evictOneParkedBlock(view, dir, largeHeld));
    ASSERT_FALSE(largeEarly.lbMemory.manager.resident());
    ASSERT_EQ(largeEarly.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(smallTail.lbMemory.manager.resident());

    // Tier-2 floorless fallback evicts the remaining eligible smallTail.
    ASSERT_TRUE(gl::steward::evictOneParkedBlock(view, dir, largeHeld));
    ASSERT_FALSE(smallTail.lbMemory.manager.resident());
    ASSERT_EQ(smallTail.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));

    // No eligible victims remain: discharged, busy, workerOwned, dumped,
    // and zeroBlock are all skipped.
    ASSERT_FALSE(gl::steward::evictOneParkedBlock(view, dir, 1));
    ASSERT_TRUE(discharged.lbMemory.manager.resident());
    ASSERT_TRUE(busy.lbMemory.manager.resident());
    ASSERT_TRUE(workerOwned.lbMemory.manager.resident());
    ASSERT_FALSE(dumped.lbMemory.manager.resident());
    ASSERT_TRUE(zeroBlock.lbMemory.manager.resident());

    // All three evicted blocks reload cleanly from their raw images.
    split.ensureLoaded(dir);
    largeEarly.ensureLoaded(dir);
    smallTail.ensureLoaded(dir);
    ASSERT_EQ(split.intEncodedStatements.size(), static_cast<int32_t>(8000));
    ASSERT_EQ(largeEarly.intEncodedStatements.size(), static_cast<int32_t>(8000));
    ASSERT_EQ(smallTail.intEncodedStatements.size(), static_cast<int32_t>(40));

    // Restore claims for clean destruction.
    setClaim(busy, gl::Memory::StewardClaim::Idle);
    setClaim(workerOwned, gl::Memory::StewardClaim::Idle);
}
