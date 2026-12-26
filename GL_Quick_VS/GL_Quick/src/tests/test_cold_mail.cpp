/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for `ColdMail` — the per-LB internal-mail mailbox on the
///        deloadable arena (id-form columns).
///
/// @details
/// Exercises the three id-form columns in isolation on a private
/// `GlobalMemoryManager` + cold `LbArena`, with RAW interner ids (this low-level
/// test has no `NameMap` / `originInterner`): statement multiplicity (the whole
/// key incl. levels), an origins blob round trip, the `disintegrationSignals`
/// pack/unpack + read door, `clear`, and the scope-targeted `filterStatements`
/// sweep. The string-boundary wrappers (`insertInternalStatement` /
/// `addInternalMailOrigin` / `setInternalDisintegrationSignal` / `makeHeapMail`)
/// — which intern through a real LB's `NameMap` / `originInterner` — are tested in
/// `test_memory.cpp`; the deload round trip is in `test_lb_deload.cpp`.

#include "test_harness.hpp"

#include "../memory_infra/cold_mail.hpp"

#include <cstdint>
#include <set>
#include <vector>

namespace {
    // 1 MiB pool / 256 KiB block — the bump-arena substrate this branch uses.
    const gl::StaticMemoryConfig kColdMailCfg{ 1 << 20, 1 << 18 };

    // Pack an (originalId, validityId) pair the way packOriginKey does — the
    // origins / disintegrationSignals key form (memory.hpp is not included here,
    // so the helper is reproduced locally).
    int64_t pk(int32_t o, int32_t v) {
        return static_cast<int64_t>(
            (static_cast<uint64_t>(static_cast<uint32_t>(o)) << 32)
            | static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
}

// Whole key incl. levels: same (orig,valid) with different level sets stays
// distinct; the exact same triple collapses.
TEST(cold_mail, statement_multiplicity) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.insertStatement(1, 16, std::set<int>{ 1, 2 });
    cm.insertStatement(1, 16, std::set<int>{ 3 });
    cm.insertStatement(1, 16, std::set<int>{ 1, 2 });   // exact dup
    cm.insertStatement(2, 20, std::set<int>{ 1 });
    ASSERT_EQ(cm.statements_.count(), 3);               // dup collapsed

    // Collect the decoded id-form keys and check membership (id-insertion order,
    // not string order — the absorb sorts after decoding to strings).
    bool sawA12 = false, sawA3 = false, sawB1 = false;
    for (int32_t id = 1; id <= cm.statements_.count(); ++id) {
        const gl::IntMailStatementKey k = cm.statements_.decodeKey(id);
        if (k.originalId == 1 && k.validityId == 16
            && k.levels == std::vector<int32_t>{ 1, 2 }) sawA12 = true;
        if (k.originalId == 1 && k.validityId == 16
            && k.levels == std::vector<int32_t>{ 3 }) sawA3 = true;
        if (k.originalId == 2 && k.validityId == 20
            && k.levels == std::vector<int32_t>{ 1 }) sawB1 = true;
    }
    ASSERT_TRUE(sawA12 && sawA3 && sawB1);
}

// origins blob round trip: assignRun stores an IntMailOrigin run; recordsAt
// decodes it byte-identically (tag byte + packed dep keys).
TEST(cold_mail, origins_blob_round_trip) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    const int64_t key = pk(5, 16);
    const gl::IntMailOrigin r0{ 6 /*tag*/, std::vector<int64_t>{ pk(7, 16) } };
    const gl::IntMailOrigin r1{ 9 /*tag*/,
        std::vector<int64_t>{ pk(8, 16), pk(9, 20) } };
    cm.origins_.assignRun(key, std::vector<gl::IntMailOrigin>{ r0, r1 });

    const int32_t id = cm.origins_.lookup(key);
    ASSERT_TRUE(id != 0);
    const std::vector<gl::IntMailOrigin> got = cm.origins_.recordsAt(id);
    ASSERT_EQ(static_cast<int>(got.size()), 2);
    ASSERT_TRUE(got[0] == r0);
    ASSERT_TRUE(got[1] == r1);
}

// disintegrationSignals: bools + witness-generation iteration pack into one
// int32; on a hit the bools overwrite (last-write) while the iteration
// min-merges; the read doors unpack per key, a miss returns {false, false, -1}.
TEST(cold_mail, disintegration_signals_pack_unpack_overwrite_read) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.setDisintegrationSignal(pk(26, 16), /*dnd=*/false, /*aod=*/true, 0);
    cm.setDisintegrationSignal(pk(1, 16), /*dnd=*/true, /*aod=*/false, 3);
    cm.setDisintegrationSignal(pk(1, 16), /*dnd=*/true, /*aod=*/true, 5);  // flags overwrite
    ASSERT_EQ(cm.disintegrationSignals_.count(), 2);                       // upsert

    const std::pair<bool, bool> sa = cm.getDisintegrationSignal(pk(1, 16));
    ASSERT_TRUE(sa.first == true && sa.second == true);                    // overwritten
    const std::pair<bool, bool> sz = cm.getDisintegrationSignal(pk(26, 16));
    ASSERT_TRUE(sz.first == false && sz.second == true);
    // Miss: an unset key returns {false, false}.
    const std::pair<bool, bool> miss = cm.getDisintegrationSignal(pk(99, 16));
    ASSERT_TRUE(miss.first == false && miss.second == false);

    // Iteration half: min-merge on collision (3 then 5 keeps 3), -1 never
    // overrides a real generation, a real generation replaces -1, and a
    // miss reads -1.
    bool dnd = false, aod = false;
    int32_t it = -99;
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it);
    ASSERT_EQ(it, 3);
    cm.setDisintegrationSignal(pk(1, 16), true, true, -1);   // none: keeps 3
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it);
    ASSERT_EQ(it, 3);
    cm.setDisintegrationSignal(pk(1, 16), true, true, 1);    // min: 1
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it);
    ASSERT_EQ(it, 1);
    cm.setDisintegrationSignal(pk(30, 16), false, false, -1);
    cm.getDisintegrationSignal(pk(30, 16), dnd, aod, it);
    ASSERT_EQ(it, -1);                                       // carried nothing
    cm.setDisintegrationSignal(pk(30, 16), false, false, 4); // real replaces -1
    cm.getDisintegrationSignal(pk(30, 16), dnd, aod, it);
    ASSERT_EQ(it, 4);
    cm.getDisintegrationSignal(pk(99, 16), dnd, aod, it);
    ASSERT_EQ(it, -1);                                       // miss
    bool rh = false, continuation = false;
    cm.setDisintegrationSignal(pk(1, 16), true, false, 5, true, true);
    cm.setDisintegrationSignal(pk(1, 16), false, true, 2);
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh, &continuation);
    ASSERT_TRUE(!dnd && aod && !rh && continuation);
    ASSERT_EQ(it, 1);
    cm.getDisintegrationSignal(pk(99, 16), dnd, aod, it, &rh, &continuation);
    ASSERT_TRUE(!continuation);
}

// The forced-assumption bit (D-527) round-trips,
// sticks once set, leaves the integration depth and the low-word flags intact,
// and reads false on a key that never carried it and on a miss.
TEST(cold_mail, disintegration_signal_forced_bit_round_trips_and_sticks) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.setDisintegrationSignal(pk(1, 16), false, false, -1, false, false, 3, true);
    bool dnd = true, aod = true, rh = true, orSource = true, forced = false;
    int32_t it = -99, depth = -99;
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh, &orSource, &depth, &forced);
    ASSERT_TRUE(!dnd && !aod && !rh && !orSource && forced);
    ASSERT_EQ(it, -1);
    ASSERT_EQ(depth, 3);
    cm.setDisintegrationSignal(pk(1, 16), false, true, 2);   // forced sticks
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh, &orSource, &depth, &forced);
    ASSERT_TRUE(aod && forced);
    ASSERT_EQ(it, 2);
    ASSERT_EQ(depth, 3);
    cm.setDisintegrationSignal(pk(2, 16), true, false, 4, false, true);
    cm.getDisintegrationSignal(pk(2, 16), dnd, aod, it, &rh, &orSource, &depth, &forced);
    ASSERT_TRUE(dnd && orSource && !forced);
    ASSERT_EQ(depth, -1);
    cm.getDisintegrationSignal(pk(99, 16), dnd, aod, it, &rh, &orSource, &depth, &forced);
    ASSERT_TRUE(!forced);
    const int64_t packed = gl::ColdMail::packSignals(false, false, -1, false, false, 7, true);
    ASSERT_TRUE(gl::ColdMail::unpackForced(packed));
    ASSERT_EQ(gl::ColdMail::unpackIntegrationDepth(packed), 7);
    ASSERT_EQ(gl::ColdMail::unpackIteration(packed), -1);
}

// The out-param overload of getDisintegrationSignal is bit-identical to the
// pair-returning oracle for both a present key (each of the four bit patterns)
// and an absent key. The pair form is the oracle; the out-param door is the
// heap-free form the standardProcessing drain calls.
TEST(cold_mail, disintegration_signal_out_param_matches_pair) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    // Four keys, one per (dnd, aod) bit pattern with distinct iterations,
    // plus one deliberately-unset key.
    cm.setDisintegrationSignal(pk(1, 16), /*dnd=*/false, /*aod=*/false, -1);
    cm.setDisintegrationSignal(pk(2, 16), /*dnd=*/false, /*aod=*/true, 0);
    cm.setDisintegrationSignal(pk(3, 16), /*dnd=*/true, /*aod=*/false, 2);
    cm.setDisintegrationSignal(pk(4, 16), /*dnd=*/true, /*aod=*/true, 7);

    const int64_t keys[] = { pk(1, 16), pk(2, 16), pk(3, 16), pk(4, 16),
                             pk(99, 16) /*absent*/ };
    for (const int64_t key : keys) {
        const std::pair<bool, bool> oracle = cm.getDisintegrationSignal(key);
        bool dnd = true, aod = true;  // seed opposite of the absent default
        int32_t it = -99;
        cm.getDisintegrationSignal(key, dnd, aod, it);
        ASSERT_TRUE(dnd == oracle.first);
        ASSERT_TRUE(aod == oracle.second);
    }
}

// clear() empties all three columns; empty() reflects it.
TEST(cold_mail, clear_empties_all_columns) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.insertStatement(1, 16, std::set<int>{ 1 });
    cm.origins_.assignRun(pk(1, 16), std::vector<gl::IntMailOrigin>{
        gl::IntMailOrigin{ 6, std::vector<int64_t>{ pk(2, 16) } } });
    cm.setDisintegrationSignal(pk(1, 16), true, true, 0);
    ASSERT_TRUE(!cm.empty());

    cm.clear();
    ASSERT_TRUE(cm.empty());
    ASSERT_EQ(cm.statements_.count(), 0);
    ASSERT_EQ(cm.origins_.count(), 0);
    ASSERT_EQ(cm.disintegrationSignals_.count(), 0);
}

// filterStatements sweeps only the statements column, by predicate over the
// id-form key (the wipeSubtree scope sweep); origins untouched.
TEST(cold_mail, filter_statements_scope_sweep) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.insertStatement(1, 16, std::set<int>{ 1 });   // validity 16 (e.g. main)
    cm.insertStatement(2, 20, std::set<int>{ 1 });   // validity 20 (e.g. branchA)
    cm.insertStatement(3, 20, std::set<int>{ 2 });   // validity 20
    cm.origins_.assignRun(pk(2, 20), std::vector<gl::IntMailOrigin>{
        gl::IntMailOrigin{ 6, std::vector<int64_t>{ pk(4, 20) } } });

    const int removed = cm.filterStatements(
        [](const gl::IntMailStatementKey& k) { return k.validityId == 20; });
    ASSERT_EQ(removed, 2);
    ASSERT_EQ(cm.statements_.count(), 1);
    const gl::IntMailStatementKey kept = cm.statements_.decodeKey(1);
    ASSERT_TRUE(kept.originalId == 1 && kept.validityId == 16);
    ASSERT_EQ(cm.origins_.count(), 1);               // origins untouched
}

// filterOrigins: the disproof-cleanup origins twin of filterStatements — the
// predicate sees the packed (exprId, validityId) key (validity in the low
// half); accepted runs are erased whole, others keep their records.
TEST(cold_mail, filter_origins_scope_sweep) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    const gl::IntMailOrigin r0{ 6, std::vector<int64_t>{ pk(7, 16) } };
    cm.origins_.assignRun(pk(5, 16), std::vector<gl::IntMailOrigin>{ r0 });
    cm.origins_.assignRun(pk(5, 20), std::vector<gl::IntMailOrigin>{ r0 });
    cm.origins_.assignRun(pk(6, 16), std::vector<gl::IntMailOrigin>{ r0 });

    const int32_t removed = cm.filterOrigins([](int64_t k) {
        return (static_cast<uint64_t>(k) & 0xFFFFFFFFull) == 16u;
    });
    ASSERT_EQ(removed, 2);
    ASSERT_TRUE(cm.origins_.lookup(pk(5, 16)) == 0);
    ASSERT_TRUE(cm.origins_.lookup(pk(6, 16)) == 0);
    const int32_t keptId = cm.origins_.lookup(pk(5, 20));
    ASSERT_TRUE(keptId != 0);
    ASSERT_EQ(static_cast<int>(cm.origins_.recordsAt(keptId).size()), 1);
}

TEST(cold_mail, disintegration_signals_recursion_head_bit) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    // Bit 2 rides beside the two bools; the iteration half is unaffected.
    cm.setDisintegrationSignal(pk(1, 16), /*dnd=*/false, /*aod=*/true, 3, /*rh=*/true);
    cm.setDisintegrationSignal(pk(2, 16), /*dnd=*/true, /*aod=*/false, 7);          // default rh=false
    bool dnd = true, aod = false, rh = false;
    int32_t it = -99;
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh);
    ASSERT_TRUE(!dnd && aod && rh);
    ASSERT_EQ(it, 3);
    cm.getDisintegrationSignal(pk(2, 16), dnd, aod, it, &rh);
    ASSERT_TRUE(dnd && !aod && !rh);
    ASSERT_EQ(it, 7);

    // Last-write for the bit (like dnd/aod); min-merge for the iteration.
    cm.setDisintegrationSignal(pk(1, 16), false, true, 5, /*rh=*/false);
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh);
    ASSERT_FALSE(rh);
    ASSERT_EQ(it, 3);
    cm.setDisintegrationSignal(pk(1, 16), false, true, 1, /*rh=*/true);
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh);
    ASSERT_TRUE(rh);
    ASSERT_EQ(it, 1);

    // Miss: every field at its default, the bit included.
    rh = true;
    cm.getDisintegrationSignal(pk(99, 16), dnd, aod, it, &rh);
    ASSERT_TRUE(!dnd && !aod && !rh);
    ASSERT_EQ(it, -1);

    // The pair oracle still reads the two bools only.
    const std::pair<bool, bool> pr = cm.getDisintegrationSignal(pk(1, 16));
    ASSERT_TRUE(pr.first == false && pr.second == true);
}

// The D-771 implied-refusable origin bit (bit 61) round-trips, sticks once
// set, leaves bit 62 (forced), integration depth and the low word intact, and
// reads false on an unmarked key or miss.
TEST(cold_mail, disintegration_signal_implied_refusable_bit_round_trips_and_sticks) {
    gl::GlobalMemoryManager g;
    g.init(kColdMailCfg);
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdMail cm(&lb, &d);

    cm.setDisintegrationSignal(pk(1, 16), true, false, 4, false, false, 5, true, true);
    bool dnd = false, aod = true, rh = true, orSource = true, forced = false, impliedRefusable = false;
    int32_t it = -99, depth = -99;
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh, &orSource, &depth, &forced, &impliedRefusable);
    ASSERT_TRUE(dnd && !aod && !rh && !orSource && forced && impliedRefusable);
    ASSERT_EQ(it, 4);
    ASSERT_EQ(depth, 5);

    // Sticky once set: clearing on a subsequent write preserves it.
    cm.setDisintegrationSignal(pk(1, 16), false, true, 2, false, false, -1, false, false);
    cm.getDisintegrationSignal(pk(1, 16), dnd, aod, it, &rh, &orSource, &depth, &forced, &impliedRefusable);
    ASSERT_TRUE(!dnd && aod && forced && impliedRefusable);
    ASSERT_EQ(it, 2);
    ASSERT_EQ(depth, 5);

    // Unmarked key and miss read false.
    cm.setDisintegrationSignal(pk(2, 16), false, false, -1, false, false, 3, true, false);
    cm.getDisintegrationSignal(pk(2, 16), dnd, aod, it, &rh, &orSource, &depth, &forced, &impliedRefusable);
    ASSERT_TRUE(forced && !impliedRefusable);
    ASSERT_EQ(depth, 3);
    impliedRefusable = true;
    cm.getDisintegrationSignal(pk(99, 16), dnd, aod, it, &rh, &orSource, &depth, &forced, &impliedRefusable);
    ASSERT_FALSE(impliedRefusable);

    const int64_t packed = gl::ColdMail::packSignals(false, false, -1, false, false, 9, false, true);
    ASSERT_TRUE(gl::ColdMail::unpackImpliedRefusable(packed));
    ASSERT_FALSE(gl::ColdMail::unpackForced(packed));
    ASSERT_EQ(gl::ColdMail::unpackIntegrationDepth(packed), 9);
}
