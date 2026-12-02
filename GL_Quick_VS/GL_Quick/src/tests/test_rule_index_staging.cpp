/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
/// @file
/// @brief Differential tests for the rule-index staging
///        (D-333): every staging twin plus its flush
///        reproduces the sequential cold doors byte for byte.
///
/// @details
/// 1. `BlobCsrValueStore::rebuildRunsGenerated` (through
///    `HashMap::assignAllRunsGenerated`) rebuilds the value columns of a map
///    to the bytes a sequence of `assignRun` / `appendBlobToRun` splices left.
/// 2. Owner runs: random (key, owner) sequences through `addOwnerToRun`
///    versus `stageOwnerToRun` + `flushOwnerSection`, in two rounds so the
///    second flush merges into existing runs.
/// 6. An empty staging flushes as a no-op (nothing dirtied, nothing minted).
/// 7. The premise-pattern indexes of the rule pools: each pool names its
///    index and flag, the stagings bind per index, the index flush and the
///    owner-less sweep act on that index alone.
///
/// Every corpus comes from a fixed-seed linear congruential sequence, so the
/// tests are byte-reproducible across hosts and runs.

#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "hash_rule_installer_fixture.hpp"

#include "hash_request_generator_fixture.hpp"
#include "hash_rule_index_fixture.hpp"
#include "premise_pattern_fixture.hpp"

#include "../memory.hpp"
#include "../prover.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

    // Deterministic 32-bit source (high bits — an LCG's low bits cycle fast).
    uint32_t nextRandom(uint32_t& s) {
        s = s * 1664525u + 1013904223u;
        return s >> 16;
    }

    // Byte image of a blob map: the key count, every key's bytes in id order,
    // every run's blobs. Two maps with equal images are byte-identical.
    template <class Inner>
    std::vector<char> imageOf(const Inner& m) {
        std::vector<char> out;
        const auto put32 = [&](int32_t v) {
            const char* p = reinterpret_cast<const char*>(&v);
            out.insert(out.end(), p, p + 4);
        };
        put32(m.count());
        for (int32_t id = 1; id <= m.count(); ++id) {
            const gl::StrSpan k = m.keyAt(id);
            put32(k.len);
            out.insert(out.end(), k.ptr, k.ptr + k.len);
            const int32_t rl = m.runLen(id);
            put32(rl);
            for (int32_t j = 0; j < rl; ++j) {
                std::vector<char> b;
                m.blobAt(id, j, b);
                put32(static_cast<int32_t>(b.size()));
                out.insert(out.end(), b.begin(), b.end());
            }
        }
        return out;
    }

    // Byte image of the join records in one pool of a block's store, in
    // record order: each record's owner, rule owner and whether that rule
    // owns the copy in the pool, scope, premise and variable counts, premise
    // atoms and rule data. Two pools with equal images hold the same rules,
    // owned by the same rules, in the same order.
    std::vector<char> poolImage(const gl::JoinRuleStore& store, int32_t pool) {
        std::vector<char> out;
        const auto put = [&](const void* p, std::size_t n) {
            const char* c = static_cast<const char*>(p);
            out.insert(out.end(), c, c + n);
        };
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, pool)) continue;
            put(&r.owner, sizeof(r.owner));
            put(&r.ruleOwner, sizeof(r.ruleOwner));
            const bool owned = store.ownedIn(r, pool);
            put(&owned, sizeof(owned));
            put(&r.validityId, sizeof(r.validityId));
            put(&r.premiseCount, sizeof(r.premiseCount));
            put(&r.variableCount, sizeof(r.variableCount));
            std::vector<gl::JoinAtom> atoms(static_cast<std::size_t>(r.premiseCount));
            store.copyPremises(r, atoms.data());
            put(atoms.data(), atoms.size() * sizeof(gl::JoinAtom));
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            put(data.data(), data.size());
        }
        return out;
    }

    // The number of join records in one pool of a block's store.
    int32_t poolSize(const gl::JoinRuleStore& store, int32_t pool) {
        int32_t n = 0;
        for (int32_t i = 0; i < store.rules.size(); ++i)
            if (store.inPool(store.rules[i], pool)) ++n;
        return n;
    }

    // An `IdVecKey`'s cold key bytes (the key form of the owner-run maps) for
    // a small synthetic id run; @p buf holds at least 16 bytes.
    int32_t idVecKeyBytes(const int32_t* ids, int32_t n, char* buf) {
        return gl::encodeIdVecKeyInto(ids, n, buf, 16);
    }

}  // namespace

// Full compressor setup preserves index bytes and origin rows across windows.
TEST(rule_index_staging, compressor_setup_windows_match_per_install_flushes) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.compressor_mode = true;
    analyzer.parameters.ban_disintegration = true;
    const std::vector<std::string> rules{
        "(>[1,3](in[1,u_2])(>[](in[u_2,3])(in[1,3])))",
        "(>[1,3](in[1,u_2])(>[](in[u_2,3])(in[3,1])))",
        "(>[1,4](in[1,u_2])(>[](in[u_2,u_3])(>[](in[u_3,4])(in[1,4]))))",
        "(>[1,2](in[1,2])(in[2,1]))",
        "(>[1,3](in[1,u_2])(>[](in[u_2,3])(in[1,3])))"
    };
    const int derived[1] = {0};
    const int nonDerived[1] = {-1};
    gl::Memory* sequential = analyzer.lbStore.create<gl::Memory>();
    gl::Memory* batched = analyzer.lbStore.create<gl::Memory>();
    const auto load = [&](gl::Memory& block, bool grouped) {
        ((block).level) = 0;
        ((block).isActive) = true;
        block.setExprKey("CompressorSetupTest");
        if (grouped) ++((block).ruleStagingArmDepth);
        for (const auto& rule : rules) {
            gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t count = 0;
            gl::StrSpan head;
            ce::disintegrateImplicationSpans(gl::StrSpan(rule), head,
                [&](gl::StrSpan premise, const gl::StrSpan*, int32_t) {
                    ASSERT_TRUE(count < gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                    chain[count++] = premise;
                });
            analyzer.hashRuleInstaller.addToHashMemory(chain, count, head, nullptr, 0,
                block, gl::JoinRuleStore::kPoolAll, derived, 1, gl::StrSpan(rule),
                analyzer.parameters.maxIterationNumberVariable,
                analyzer.parameters.standardMaxSecondaryNumber, false,
                analyzer.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
                false, gl::StrSpan(rule));
            const int64_t key = gl::packStatementKey(
                ((block).nameMap).encode(rule), ((block).nameMap).encode("main"));
            ((block).intStatementLevelsMap).assignSetRange(key, nonDerived, nonDerived + 1);
            gl::upsertStatementKey(((block).intKnownStatements), key, true);
        }
        if (grouped) {
            ASSERT_EQ(((block).ruleStagingArmDepth), 1);
            --((block).ruleStagingArmDepth);
            gl::HashRuleIndex::closeRuleIndexStaging(block);
        }
        ASSERT_EQ(((block).ruleStagingArmDepth), 0);
        ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
    };
    const auto compare = [&]() {
        const int32_t pools[] = {gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal,
            gl::JoinRuleStore::kPoolNewLocal, gl::JoinRuleStore::kPoolMailed};
        for (const int32_t pool : pools) {
            ASSERT_TRUE(poolImage((*(sequential)).joinRules, pool)
                == poolImage((*(batched)).joinRules, pool));
            if (pool == gl::JoinRuleStore::kPoolMailed) continue;
            ASSERT_TRUE(imageOf((*(sequential)).lbMemory.premisePatternsOfPool(pool).inner())
                == imageOf((*(batched)).lbMemory.premisePatternsOfPool(pool).inner()));
        }
        ASSERT_TRUE(imageOf(((*(sequential)).overallHashMemory.originals).inner())
            == imageOf(((*(batched)).overallHashMemory.originals).inner()));
        ASSERT_TRUE(gl::decodeOriginMapSorted(((*(sequential)).exprOriginMap), ((*(sequential)).originInterner))
            == gl::decodeOriginMapSorted(((*(batched)).exprOriginMap), ((*(batched)).originInterner)));
    };
    load(*sequential, false);
    load(*batched, true);
    compare();

    const auto seed = [&](gl::Memory& block, bool grouped) {
        if (grouped) ++((block).ruleStagingArmDepth);
        const gl::TransientOrigin premise{true, gl::OriginTag::premise, nullptr, 0};
        for (const auto& text : {"(in[1,u_2])", "(in[u_2,3])"}) {
            const std::string expression(text);
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(expression), block, -1, 1,
                nonDerived, 1, premise, -1, -1, gl::StrSpan("main", 4), false);
        }
        const std::string head = "(in[1,3])";
        analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(head), block, -1, 2, derived, 1,
            gl::TransientOrigin{true, gl::OriginTag::goal, nullptr, 0},
            -1, -1, gl::StrSpan("main", 4), true);
        if (grouped) {
            ASSERT_EQ(((block).ruleStagingArmDepth), 1);
            --((block).ruleStagingArmDepth);
            gl::HashRuleIndex::closeRuleIndexStaging(block);
        }
        ASSERT_EQ(((block).ruleStagingArmDepth), 0);
        ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
    };
    seed(*sequential, false);
    seed(*batched, true);
    compare();
    analyzer.lbStore.destroy(sequential);
    analyzer.lbStore.destroy(batched);
}

TEST(rule_index_staging, compound_initial_deposit_matches_per_install_flushes) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory* sequential = analyzer.lbStore.create<gl::Memory>();
    gl::Memory* batched = analyzer.lbStore.create<gl::Memory>();
    const std::string expression = "(fXY[1,2,3])";
    const int levels[1] = {0};
    const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
    for (gl::Memory* block : {sequential, batched}) {
        ((*(block)).level) = 0;
        ((*(block)).parentMemory) = &analyzer.body;
        block->setExprKey(expression);
        if (block == batched) ++((*(block)).ruleStagingArmDepth);
        analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(expression), *block, 0, 0,
            levels, 1, origin, -1, -1, gl::StrSpan("main",4), false);
        if (block == batched) {
            --((*(block)).ruleStagingArmDepth);
            gl::HashRuleIndex::closeRuleIndexStaging(*block);
        }
        ASSERT_EQ(((*(block)).ruleStagingArmDepth), 0);
        ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
    }
    const int32_t pools[] = {gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal,
        gl::JoinRuleStore::kPoolNewLocal, gl::JoinRuleStore::kPoolMailed};
    ASSERT_TRUE(poolSize((*(sequential)).joinRules, gl::JoinRuleStore::kPoolAll) > 1);
    for (const int32_t pool : pools) {
        ASSERT_TRUE(poolImage((*(sequential)).joinRules, pool)
            == poolImage((*(batched)).joinRules, pool));
        if (pool == gl::JoinRuleStore::kPoolMailed) continue;
        ASSERT_TRUE(imageOf((*(sequential)).lbMemory.premisePatternsOfPool(pool).inner())
            == imageOf((*(batched)).lbMemory.premisePatternsOfPool(pool).inner()));
    }
    ASSERT_TRUE(imageOf(((*(sequential)).overallHashMemory.originals).inner())
        == imageOf(((*(batched)).overallHashMemory.originals).inner()));
    ASSERT_TRUE(gl::decodeOriginMapSorted(((*(sequential)).exprOriginMap), ((*(sequential)).originInterner))
        == gl::decodeOriginMapSorted(((*(batched)).exprOriginMap), ((*(batched)).originInterner)));
    analyzer.lbStore.destroy(sequential);
    analyzer.lbStore.destroy(batched);
}

// 1. One rebuild reproduces the columns a random splice sequence left; a
//    rebuild that reads the map's own runs is a fixed point; a key minted
//    after the last write receives its run.
TEST(rule_index_staging, rebuild_all_runs_matches_splice_sequence) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::LbArena lbA(&g);
    gl::LbArena lbB(&g);
    gl::LbArena scratch(&g);
    gl::DirtyState dA = gl::DirtyState::Clean;
    gl::DirtyState dB = gl::DirtyState::Clean;
    gl::HashMap<gl::BytesKeyStore, gl::BlobCsrValueStore> a(&lbA, &dA);
    gl::HashMap<gl::BytesKeyStore, gl::BlobCsrValueStore> b(&lbB, &dB);

    uint32_t seed = 20260903u;
    const char* keys[5] = { "alpha", "b", "gamma-key", "dd", "e5" };
    for (int t = 0; t < 300; ++t) {
        const int ki = static_cast<int>(nextRandom(seed) % 5u);
        const gl::StrSpan k(keys[ki], static_cast<int32_t>(std::strlen(keys[ki])));
        char blob[16];
        const int32_t len = 1 + static_cast<int32_t>(nextRandom(seed) % 15u);
        for (int32_t i = 0; i < len; ++i)
            blob[i] = static_cast<char>('a' + (nextRandom(seed) % 26u));
        const int32_t id = a.lookup(k);
        if (id != 0) a.appendBlobToRun(id, blob, len);
        else a.assignRun(k, blob, &len, 1);
    }
    ASSERT_EQ(a.count(), 5);

    // The runs first (for the five keys about to be minted), then the keys in
    // A's id order — the flush's own order.
    b.assignAllRunsGenerated(a.count(), [&](int32_t id, auto&& sink) {
        a.forEachBlobContiguous(id, scratch,
            [&](const char* p, int32_t l) { sink.blob(p, l); });
    }, scratch);
    for (int32_t id = 1; id <= a.count(); ++id) b.mint(a.keyAt(id));
    ASSERT_TRUE(imageOf(a) == imageOf(b));
    ASSERT_TRUE(dB == gl::DirtyState::Restructured);

    // Fixed point over its own runs through the wholesale copy (the range
    // 1..3, then key 5) and the record path (key 4), plus a late key with a
    // fresh run.
    const std::vector<char> before = imageOf(b);
    b.assignAllRunsGenerated(a.count() + 1, [&](int32_t id, auto&& sink) {
        if (id > a.count()) {
            sink.blob("zz", 2);
        } else if (id != 4) {
            sink.unchanged(id);
        } else {
            b.forEachBlobContiguous(id, scratch,
                [&](const char* p, int32_t l) { sink.blob(p, l); });
        }
    }, scratch);
    b.mint(gl::StrSpan("late", 4));
    ASSERT_EQ(b.count(), 6);
    {
        const std::vector<char> after = imageOf(b);
        ASSERT_TRUE(after.size() > before.size());
        ASSERT_TRUE(std::equal(before.begin() + 4, before.end(), after.begin() + 4));
    }
    ASSERT_EQ(b.runLen(6), 1);
    std::vector<char> late;
    b.blobAt(6, 0, late);
    ASSERT_EQ(static_cast<int>(late.size()), 2);
    ASSERT_TRUE(late[0] == 'z' && late[1] == 'z');
    for (int32_t id = 1; id <= 5; ++id) {
        ASSERT_EQ(a.runLen(id), b.runLen(id));
        for (int32_t j = 0; j < a.runLen(id); ++j) {
            std::vector<char> x, y;
            a.blobAt(id, j, x);
            b.blobAt(id, j, y);
            ASSERT_TRUE(x == y);
        }
    }
    (void)before;
}

// 2. Owner runs: two rounds of random (key, owner) pairs; the staged flush
//    equals the sequential doors after each round (merge into existing runs).
TEST(rule_index_staging, owner_section_flush_matches_sequential_doors) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::LbArena lbA(&g);
    gl::LbArena lbB(&g);
    gl::LbArena scratch(&g);
    gl::DirtyState dA = gl::DirtyState::Clean;
    gl::DirtyState dB = gl::DirtyState::Clean;
    gl::TypedColdBlobMap<gl::IdVecKey, gl::RuleOwnerRec> mapA(&lbA, &dA);
    gl::TypedColdBlobMap<gl::IdVecKey, gl::RuleOwnerRec> mapB(&lbB, &dB);
    gl::RuleIndexStagingSection section(&lbB);

    uint32_t seed = 20260904u;
    char keyBufs[6][16];
    int32_t keyLens[6];
    for (int32_t k = 0; k < 6; ++k) {
        const int32_t ids[2] = { 10 + k, 1 + (k % 3) };
        keyLens[k] = idVecKeyBytes(ids, 1 + (k % 2), keyBufs[k]);
    }
    for (int round = 0; round < 2; ++round) {
        for (int t = 0; t < 150; ++t) {
            const int32_t k = static_cast<int32_t>(nextRandom(seed) % 6u);
            const gl::RuleOwner owner = gl::packRuleOwner(
                static_cast<int32_t>(1 + nextRandom(seed) % 12u),
                static_cast<gl::NameId>(1 + nextRandom(seed) % 3u));
            const gl::StrSpan key(keyBufs[k], keyLens[k]);
            gl::HashRuleIndex::addOwnerToRun(mapA, key, owner, scratch);
            gl::HashRuleIndex::stageOwnerToRun(section, key, owner);
        }
        ASSERT_FALSE(section.empty());
        gl::tests::HashRuleIndexFixture::flushOwnerSection(mapB, section, scratch);
        section.clear();
        ASSERT_TRUE(section.empty());
        ASSERT_TRUE(imageOf(mapA.inner()) == imageOf(mapB.inner()));
    }
    ASSERT_EQ(mapB.count(), 6);
}

// 6. An empty staging flushes as a no-op: nothing minted, nothing dirtied.
TEST(rule_index_staging, empty_flush_is_a_no_op) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::HashMemory hm(&lb, &d);
    gl::LbArena stagingArena(&g);
    gl::RuleIndexStaging st(&stagingArena);
    ASSERT_TRUE(st.empty());
    gl::HashRuleIndex::flushRuleIndexStaging(hm, st);
    ASSERT_TRUE(d == gl::DirtyState::Clean);
    ASSERT_EQ(((hm).originals).count(), 0);
    ASSERT_EQ(((hm).premisePatterns).count(), 0);

    // One staged chain owner: the flush mints the key, writes the run,
    // empties the staging and keeps its binding (a window close releases it).
    const int32_t ids[2] = { 7, 0 };
    char key[16];
    const int32_t keyLength = idVecKeyBytes(ids, 2, key);
    st.boundTo = &hm;
    gl::HashRuleIndex::stageOwnerToRun(st.originals, gl::StrSpan(key, keyLength),
                                       gl::packRuleOwner(3, 1));
    ASSERT_FALSE(st.empty());
    gl::HashRuleIndex::flushRuleIndexStaging(hm, st);
    ASSERT_TRUE(st.empty());
    ASSERT_TRUE(st.boundTo == &hm);   // a flush keeps the binding; only a window close releases it
    ASSERT_EQ(((hm).originals).count(), 1);
    ASSERT_EQ(((hm).originals).runLen(1), 1);
    ASSERT_EQ(((hm).originals).recordAt(1, 0).owner, gl::packRuleOwner(3, 1));
    ASSERT_EQ(((hm).premisePatterns).count(), 0);
    hm.releaseAllCold();
}

// 7. Beyond one block: a map with more keys than one block of int32 slots
//    (the plan table) and one key with more staged items than one sort chunk
//    (the block-bounded sort) — both flush exactly, checked against a plain
//    sorted-unique oracle.
TEST(rule_index_staging, flush_scales_past_one_block) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 64 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::LbArena scratch(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::TypedColdBlobMap<gl::IdVecKey, gl::RuleOwnerRec> map(&lb, &d);
    gl::RuleIndexStagingSection section(&lb);

    // 70,000 distinct keys, one owner each: more plan-table entries than a
    // 256 KiB block holds.
    constexpr int32_t kKeys = 70000;
    for (int32_t k = 0; k < kKeys; ++k) {
        const int32_t ids[2] = { k & 0xFFFF, k >> 16 };
        char key[16];
        const int32_t keyLength = idVecKeyBytes(ids, 2, key);
        gl::HashRuleIndex::stageOwnerToRun(section, gl::StrSpan(key, keyLength),
                                           gl::packRuleOwner(k + 1, 1));
    }
    gl::tests::HashRuleIndexFixture::flushOwnerSection(map, section, scratch);
    section.clear();
    ASSERT_EQ(map.count(), kKeys);
    for (int32_t k = 0; k < kKeys; k += 9973) {
        const int32_t id = map.lookup(gl::IdVecKey{ { k & 0xFFFF, k >> 16 } });
        ASSERT_EQ(id, k + 1);
        ASSERT_EQ(map.runLen(id), 1);
        ASSERT_EQ(map.recordAt(id, 0).owner, gl::packRuleOwner(k + 1, 1));
    }

    // 140,000 staged owners under ONE existing key (id 1), drawn from 50,000
    // values: more ordinals than one sort chunk, with duplicates. Oracle: the
    // sorted-unique union with the key's existing owner.
    uint32_t seed = 20260908u;
    std::set<gl::RuleOwner> oracle{ gl::packRuleOwner(1, 1) };
    const int32_t first[2] = { 0, 0 };
    char firstKey[16];
    const int32_t firstKeyLength = idVecKeyBytes(first, 2, firstKey);
    for (int32_t i = 0; i < 140000; ++i) {
        const gl::RuleOwner o = gl::packRuleOwner(
            static_cast<int32_t>(2 + nextRandom(seed) % 50000u), 1);
        oracle.insert(o);
        gl::HashRuleIndex::stageOwnerToRun(section, gl::StrSpan(firstKey, firstKeyLength), o);
    }
    gl::tests::HashRuleIndexFixture::flushOwnerSection(map, section, scratch);
    section.clear();
    ASSERT_EQ(map.count(), kKeys);
    ASSERT_EQ(map.runLen(1), static_cast<int32_t>(oracle.size()));
    int32_t j = 0;
    for (const gl::RuleOwner o : oracle) {
        ASSERT_EQ(map.recordAt(1, j).owner, o);
        ++j;
    }
    ASSERT_EQ(map.runLen(2), 1);
    ASSERT_EQ(map.recordAt(2, 0).owner, gl::packRuleOwner(2, 1));
}

TEST(rule_index_staging, inplace_rebuild_carries_empty_trailing_runs) {
    for (bool grow : {false, true}) {
        gl::GlobalMemoryManager global;
        global.init(gl::StaticMemoryConfig{16 << 20, 1 << 18});
        gl::LbArena arena(&global), scratch(&global);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::HashMap<gl::BytesKeyStore,gl::BlobCsrValueStore> map(&arena,&dirty);
        const int32_t length = 1;
        map.assignRun(gl::StrSpan("a",1),"x",&length,1);
        map.assignRun(gl::StrSpan("b",1),nullptr,nullptr,0);
        map.assignRun(gl::StrSpan("c",1),nullptr,nullptr,0);
        const auto before = imageOf(map);
        map.assignAllRunsGenerated(3,[&](int32_t id,auto&& sink) {
            if (id == 1) {
                sink.blob("x",1);
                if (grow) sink.blob("y",1);
            } else sink.unchanged(id);
        },scratch);
        ASSERT_EQ(map.runLen(1),grow ? 2 : 1);
        ASSERT_EQ(map.runLen(2),0);
        ASSERT_EQ(map.runLen(3),0);
        if (!grow) ASSERT_TRUE(imageOf(map) == before);
        std::vector<char> blob;
        map.blobAt(1,grow ? 1 : 0,blob);
        ASSERT_EQ(blob.size(),1u);
        ASSERT_EQ(blob[0],grow ? 'y' : 'x');
    }
}

// 9. releaseSlotScratch returns exactly one slot's string-scratch and
//    request-generation-scratch blocks (byte tier and page tier) to the pool,
//    bumps both generations, leaves every other slot's blocks in place, and
//    the released slot refills lazily.
TEST(rule_index_staging, release_slot_scratch_returns_one_slots_blocks) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::ScratchArenaRegistry strings;
    gl::ScratchArenaRegistry gen;
    strings.init(&g, 3);
    gen.init(&g, 3);
    gl::RuleStagingRegistry stagings;
    stagings.init(gen);

    // Slot 1: three byte-tier blocks on the gen arena, one page-tier page,
    // one string block. Slot 2: one gen block that must survive.
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(gen.forSlot(1).allocBytes(200 << 10) != nullptr);
    ASSERT_GE(gen.forSlot(1).allocPage(), 0);
    ASSERT_TRUE(strings.forSlot(1).allocBytes(1000) != nullptr);
    ASSERT_TRUE(gen.forSlot(2).allocBytes(64) != nullptr);

    const int64_t slot1Blocks =
        gen.forSlot(1).blocksHeld() + strings.forSlot(1).blocksHeld();
    const int64_t slot2Blocks = gen.forSlot(2).blocksHeld();
    ASSERT_GE(slot1Blocks, static_cast<int64_t>(5));
    ASSERT_EQ(slot2Blocks, static_cast<int64_t>(1));
    const int64_t inUseBefore = g.blocksInUse();
    const uint64_t genGenerationBefore = gen.forSlot(1).generation();
    const uint64_t stringGenerationBefore = strings.forSlot(1).generation();

    gl::releaseSlotScratch(strings, gen, stagings, 1);

    ASSERT_EQ(gen.forSlot(1).blocksHeld(), static_cast<int64_t>(0));
    ASSERT_EQ(strings.forSlot(1).blocksHeld(), static_cast<int64_t>(0));
    ASSERT_EQ(g.blocksInUse(), inUseBefore - slot1Blocks);
    ASSERT_EQ(gen.forSlot(2).blocksHeld(), slot2Blocks);
    ASSERT_TRUE(gen.forSlot(1).generation() == genGenerationBefore + 1);
    ASSERT_TRUE(strings.forSlot(1).generation() == stringGenerationBefore + 1);

    // A release of an idle slot is a defined no-op on the pool.
    gl::releaseSlotScratch(strings, gen, stagings, 0);
    ASSERT_EQ(g.blocksInUse(), inUseBefore - slot1Blocks);

    // The released slot re-acquires lazily on its next fill.
    ASSERT_TRUE(gen.forSlot(1).allocBytes(64) != nullptr);
    ASSERT_EQ(gen.forSlot(1).blocksHeld(), static_cast<int64_t>(1));
}

// 10. Negative coverage driven by `.scripts/tests/test_native_scratch_release.py`:
//     with GL_TEST_INVALID_SCRATCH_RELEASE=nonempty_staging, releasing a slot
//     whose rule-index staging still holds a record must assert (a staged
//     write outliving its window). Without the variable the test is a no-op.
TEST(rule_index_staging, release_slot_scratch_nonempty_staging_asserts) {
    std::string mode;
#ifdef _WIN32
    char* value = nullptr; size_t length = 0;
    ASSERT_EQ(_dupenv_s(&value, &length, "GL_TEST_INVALID_SCRATCH_RELEASE"), 0);
    if (value != nullptr) { mode = value; std::free(value); }
#else
    if (const char* value = std::getenv("GL_TEST_INVALID_SCRATCH_RELEASE")) mode = value;
#endif
    if (mode.empty()) return;
    ASSERT_TRUE(mode == "nonempty_staging");
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::HashMemory hm(&lb, &d);
    gl::ScratchArenaRegistry strings;
    gl::ScratchArenaRegistry gen;
    strings.init(&g, 2);
    gen.init(&g, 2);
    gl::RuleStagingRegistry stagings;
    stagings.init(gen);
    gl::RuleIndexStaging& st = stagings.acquire(0, &hm);
    const int32_t ids[2] = { 7, 0 };
    char key[16];
    const int32_t keyLength = idVecKeyBytes(ids, 2, key);
    gl::HashRuleIndex::stageOwnerToRun(st.originals, gl::StrSpan(key, keyLength),
                                       gl::packRuleOwner(3, 1));
    ASSERT_FALSE(stagings.slotIsEmpty(0));
    gl::releaseSlotScratch(strings, gen, stagings, 0);   // asserts
}

TEST(rule_index_staging, sorted_unique_iterator_replays_and_reports_exhaustion) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{16 << 20, 1 << 18});
    gl::ScratchArena arena(&manager);
    const int values[] = {4, 1, 4, 3, 1, 2};
    auto less = [&](int32_t a, int32_t b) { return values[a] < values[b]; };
    auto equal = [&](int32_t a, int32_t b) { return values[a] == values[b]; };
    gl::StagedSortedUnique iterator(arena, 6, less, equal);
    for (int round = 0; round < 2; ++round) {
        for (int expected = 1; expected <= 4; ++expected) {
            int32_t ordinal = -1;
            ASSERT_TRUE(iterator.next(ordinal));
            ASSERT_EQ(values[ordinal], expected);
        }
        int32_t untouched = 99;
        ASSERT_FALSE(iterator.next(untouched));
        ASSERT_EQ(untouched, 99);
        iterator.reset();
    }
    gl::StagedSortedUnique empty(arena, 0, less, equal);
    int32_t untouched = 99;
    ASSERT_FALSE(empty.next(untouched));
    empty.reset();
    ASSERT_FALSE(empty.next(untouched));
    ASSERT_EQ(untouched, 99);
}

// Each rule pool with premise patterns names its index and its owner-less
// flag: the pool of all rules the overall memory's, the local and the new
// local pool their own (LbMemory::premisePatternsOfPool,
// LbMemory::premisePatternsOwnerlessPending).
TEST(rule_index_staging, pool_premise_pattern_indexes_name_each_pool) {
    gl::Memory m;
    gl::LbMemory& lb = m.lbMemory;
    using S = gl::JoinRuleStore;
    ASSERT_TRUE(&lb.premisePatternsOfPool(S::kPoolAll) == &m.overallHashMemory.premisePatterns);
    ASSERT_TRUE(&lb.premisePatternsOfPool(S::kPoolLocal) == &lb.localPremisePatterns);
    ASSERT_TRUE(&lb.premisePatternsOfPool(S::kPoolNewLocal) == &lb.localDeltaPremisePatterns);
    ASSERT_TRUE(&lb.premisePatternsOwnerlessPending(S::kPoolAll) == &m.overallHashMemory.ownerlessPending);
    ASSERT_TRUE(&lb.premisePatternsOwnerlessPending(S::kPoolLocal)
        == &lb.localPremisePatternsOwnerlessPending);
    ASSERT_TRUE(&lb.premisePatternsOwnerlessPending(S::kPoolNewLocal)
        == &lb.localDeltaPremisePatternsOwnerlessPending);
    // The two indexes start empty and unflagged.
    ASSERT_EQ(lb.localPremisePatterns.count(), 0);
    ASSERT_EQ(lb.localDeltaPremisePatterns.count(), 0);
    ASSERT_FALSE(lb.localPremisePatternsOwnerlessPending);
    ASSERT_FALSE(lb.localDeltaPremisePatternsOwnerlessPending);
}

// eraseEmptyRuns erases exactly the keys whose owner run is empty, keeps the
// survivors in their order, leaves a map without an empty run as it is, and
// returns the scratch it used.
TEST(rule_index_staging, erase_empty_runs_keeps_the_survivors_in_order) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 16 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::PremisePatternMap map(&lb, &d);
    gl::ScratchArena& scratch = gl::genScratchArenas().forSlot(gl::HashRuleIndex::currentGenSlot());
    char keys[3][16];
    int32_t lengths[3];
    for (int32_t k = 0; k < 3; ++k) {
        const int32_t ids[1] = { k + 1 };
        lengths[k] = idVecKeyBytes(ids, 1, keys[k]);
        ASSERT_TRUE(gl::HashRuleIndex::addOwnerToRun(map, gl::StrSpan(keys[k], lengths[k]),
            gl::packRuleOwner(k + 1, 1), scratch));
    }
    const gl::ArenaOffset before = scratch.cursor();
    gl::HashRuleIndex::eraseEmptyRuns(map, scratch);
    ASSERT_EQ(map.count(), 3);
    ASSERT_TRUE(scratch.cursor() == before);
    ASSERT_EQ(gl::HashRuleIndex::removeOwnerFromRun(map, gl::StrSpan(keys[1], lengths[1]),
        gl::packRuleOwner(2, 1), scratch), 0);
    ASSERT_EQ(map.count(), 3);
    gl::HashRuleIndex::eraseEmptyRuns(map, scratch);
    ASSERT_TRUE(scratch.cursor() == before);
    ASSERT_EQ(map.count(), 2);
    ASSERT_EQ(map.inner().lookup(gl::StrSpan(keys[1], lengths[1])), 0);
    ASSERT_EQ(map.inner().lookup(gl::StrSpan(keys[0], lengths[0])), 1);
    ASSERT_EQ(map.inner().lookup(gl::StrSpan(keys[2], lengths[2])), 2);
    ASSERT_EQ(map.recordAt(1, 0).owner, gl::packRuleOwner(1, 1));
    ASSERT_EQ(map.recordAt(2, 0).owner, gl::packRuleOwner(3, 1));
    map.release();
}

// The owner-less sweep of a premise-pattern index runs only when a removal
// flagged the index, and clears the flag.
TEST(rule_index_staging, owner_less_premise_pattern_sweep_runs_only_when_flagged) {
    gl::Memory m;
    gl::PremisePatternMap& patterns = m.lbMemory.localPremisePatterns;
    bool& pending = m.lbMemory.localPremisePatternsOwnerlessPending;
    gl::ScratchArena& scratch = gl::genScratchArenas().forSlot(gl::HashRuleIndex::currentGenSlot());
    char key[16];
    const int32_t ids[1] = { 4 };
    const int32_t length = idVecKeyBytes(ids, 1, key);
    ASSERT_TRUE(gl::HashRuleIndex::addOwnerToRun(patterns, gl::StrSpan(key, length),
        gl::packRuleOwner(4, 1), scratch));
    ASSERT_EQ(gl::HashRuleIndex::removeOwnerFromRun(patterns, gl::StrSpan(key, length),
        gl::packRuleOwner(4, 1), scratch), 0);
    ASSERT_FALSE(pending);
    gl::HashRuleIndex::eraseOwnerlessPremisePatterns(patterns, pending, scratch);
    ASSERT_EQ(patterns.inner().lookup(gl::StrSpan(key, length)), 1);
    pending = true;
    gl::HashRuleIndex::eraseOwnerlessPremisePatterns(patterns, pending, scratch);
    ASSERT_FALSE(pending);
    ASSERT_EQ(patterns.inner().lookup(gl::StrSpan(key, length)), 0);
    ASSERT_EQ(patterns.count(), 0);
}

// A staging's premise-pattern writes flush into the premise-pattern index it
// is bound to, merged sorted-unique; the staging empties and keeps its
// binding; an empty staging flushes as a no-op.
TEST(rule_index_staging, premise_pattern_index_flush_merges_and_keeps_the_binding) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId mainId = nm.encode("main");
    gl::PremisePatternMap& patterns = m.lbMemory.localDeltaPremisePatterns;
    gl::LbArena arena(&gl::staticMemory());
    gl::RuleIndexStaging st(&arena);
    gl::HashRuleIndex::flushRuleIndexStaging(patterns, st);
    ASSERT_EQ(patterns.count(), 0);
    st.boundTo = &patterns;
    const auto premise = gl::tests::premiseRowAt(nm, "(p[u_k,x])", mainId);
    gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, 0, nullptr, mainId, 9);
    gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, 0, nullptr, mainId, 5);
    gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, 0, nullptr, mainId, 5);
    gl::HashRuleIndex::flushRuleIndexStaging(patterns, st);
    ASSERT_TRUE(st.empty());
    ASSERT_TRUE(st.boundTo == &patterns);
    char key[gl::kMaxPremisePatternKeyBytes];
    const int32_t shapeLength = gl::premiseShapeKeyInto(premise, key, gl::kMaxPremisePatternKeyBytes);
    const int32_t shapeId = patterns.inner().lookup(gl::StrSpan(key, shapeLength));
    ASSERT_TRUE(shapeId != 0);
    ASSERT_EQ(patterns.runLen(shapeId), 1);
    ASSERT_EQ(gl::premisePatternRunValueAt(patterns, shapeId, 0), gl::packPremiseMaskRecord(1, 0));
    const int32_t patternLength = gl::premisePatternKeyInto(premise, 1, 0, nullptr, key,
        gl::kMaxPremisePatternKeyBytes);
    const int32_t patternId = patterns.inner().lookup(gl::StrSpan(key, patternLength));
    ASSERT_TRUE(patternId != 0);
    ASSERT_EQ(patterns.runLen(patternId), 2);
    ASSERT_EQ(gl::premisePatternRunValueAt(patterns, patternId, 0), gl::packPremisePatternOwner(mainId, 5));
    ASSERT_EQ(gl::premisePatternRunValueAt(patterns, patternId, 1), gl::packPremisePatternOwner(mainId, 9));
    // The other indexes received nothing.
    ASSERT_EQ(m.lbMemory.localPremisePatterns.count(), 0);
    ASSERT_EQ(m.overallHashMemory.premisePatterns.count(), 0);
    st.clear();
}

// acquireStagingOfPool binds the overall memory's staging for the pool of all
// rules and each premise-pattern index's own for the local and the new local
// pool, and hands back the bound staging on a repeat; flushRuleIndexStagingFor
// flushes the staging bound to an index on this slot and keeps its binding.
TEST(rule_index_staging, pool_stagings_bind_per_index_and_flush_for_the_index) {
    gl::Memory m;
    using S = gl::JoinRuleStore;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId mainId = nm.encode("main");
    const unsigned slot = gl::HashRuleIndex::currentGenSlot();
    ASSERT_TRUE(gl::ruleStagings().boundTo(slot, &m.lbMemory.localPremisePatterns) == nullptr);
    // No staging bound to the index: the flush is a no-op.
    gl::HashRuleIndex::flushRuleIndexStagingFor(m.lbMemory.localPremisePatterns);
    ASSERT_EQ(m.lbMemory.localPremisePatterns.count(), 0);
    gl::RuleIndexStaging& all = gl::HashRuleIndex::acquireStagingOfPool(m, S::kPoolAll, slot);
    gl::RuleIndexStaging& local = gl::HashRuleIndex::acquireStagingOfPool(m, S::kPoolLocal, slot);
    gl::RuleIndexStaging& delta = gl::HashRuleIndex::acquireStagingOfPool(m, S::kPoolNewLocal, slot);
    ASSERT_TRUE(all.boundTo == &m.overallHashMemory);
    ASSERT_TRUE(local.boundTo == &m.lbMemory.localPremisePatterns);
    ASSERT_TRUE(delta.boundTo == &m.lbMemory.localDeltaPremisePatterns);
    ASSERT_TRUE(&all != &local && &local != &delta && &all != &delta);
    ASSERT_TRUE(&gl::HashRuleIndex::acquireStagingOfPool(m, S::kPoolLocal, slot) == &local);
    const auto premise = gl::tests::premiseRowAt(nm, "(q[u_k,x])", mainId);
    gl::HashRuleIndex::stagePremisePattern(local.premisePatterns, premise, 0, nullptr, mainId, 7);
    ASSERT_FALSE(local.empty());
    gl::HashRuleIndex::flushRuleIndexStagingFor(m.lbMemory.localPremisePatterns);
    ASSERT_TRUE(local.empty());
    ASSERT_TRUE(local.boundTo == &m.lbMemory.localPremisePatterns);
    ASSERT_EQ(m.lbMemory.localPremisePatterns.count(), 2);   // the shape key and the pattern key
    ASSERT_EQ(m.lbMemory.localDeltaPremisePatterns.count(), 0);
    ASSERT_EQ(m.overallHashMemory.premisePatterns.count(), 0);
    all.clear();
    local.clear();
    delta.clear();
    ASSERT_TRUE(gl::ruleStagings().boundTo(slot, &m.lbMemory.localPremisePatterns) == nullptr);
    ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(slot));
}

// Negative coverage of the premise-pattern index doors, run as a subprocess
// by .scripts/tests/test_native_premise_pattern_index.py with the variable
// GL_TEST_INVALID_PREMISE_PATTERN_INDEX naming the invalid use. Without the
// variable the test is a no-op.
TEST(rule_index_staging, premise_pattern_index_doors_assert_on_invalid_use) {
    std::string mode;
#ifdef _WIN32
    char* value = nullptr; size_t length = 0;
    ASSERT_EQ(_dupenv_s(&value, &length, "GL_TEST_INVALID_PREMISE_PATTERN_INDEX"), 0);
    if (value != nullptr) { mode = value; std::free(value); }
#else
    if (const char* value = std::getenv("GL_TEST_INVALID_PREMISE_PATTERN_INDEX")) mode = value;
#endif
    if (mode.empty()) return;
    gl::Memory m;
    const gl::NameId mainId = m.nameMap.encode("main");
    const auto premise = gl::tests::premiseRowAt(m.nameMap, "(p[u_k,x])", mainId);
    gl::ScratchArena& scratch = gl::genScratchArenas().forSlot(gl::HashRuleIndex::currentGenSlot());
    gl::LbArena arena(&gl::staticMemory());
    gl::RuleIndexStaging st(&arena);
    if (mode == "mailed_pool") {
        m.lbMemory.premisePatternsOfPool(gl::JoinRuleStore::kPoolMailed);   // asserts
    } else if (mode == "mailed_flag") {
        m.lbMemory.premisePatternsOwnerlessPending(gl::JoinRuleStore::kPoolMailed);   // asserts
    } else if (mode == "staged_sweep") {
        gl::RuleIndexStaging& bound = gl::HashRuleIndex::acquireStagingOfPool(m,
            gl::JoinRuleStore::kPoolLocal, gl::HashRuleIndex::currentGenSlot());
        gl::HashRuleIndex::stagePremisePattern(bound.premisePatterns, premise, 0, nullptr, mainId, 3);
        gl::HashRuleIndex::eraseOwnerlessPremisePatterns(m.lbMemory.localPremisePatterns,
            m.lbMemory.localPremisePatternsOwnerlessPending, scratch);   // asserts
    } else if (mode == "foreign_flush") {
        st.boundTo = &m.overallHashMemory;
        gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, 0, nullptr, mainId, 3);
        gl::HashRuleIndex::flushRuleIndexStaging(m.lbMemory.localPremisePatterns, st);   // asserts
    } else {
        ASSERT_TRUE(mode == "chain_flush");
        st.boundTo = &m.lbMemory.localPremisePatterns;
        char key[16];
        const int32_t ids[1] = { 7 };
        const int32_t keyLength = idVecKeyBytes(ids, 1, key);
        gl::HashRuleIndex::stageOwnerToRun(st.originals, gl::StrSpan(key, keyLength),
                                           gl::packRuleOwner(7, 1));
        gl::HashRuleIndex::flushRuleIndexStaging(m.lbMemory.localPremisePatterns, st);   // asserts
    }
}
