/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
/// @brief Unit tests of the theorem store (D-663): a
///        store install equals a block's mail install, segments follow the
///        proof bursts, a block on the LB-body pool draws no main-pool block;
///        the mode switch, the name translation, the segment records, the
///        window sides, a store arrival, a store firing and the store's
///        premise cores.
#include "../memory.hpp"
#include "../prover.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../inference/join_firing.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "hash_rule_index_fixture.hpp"
#include "premise_pattern_fixture.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <string>
#include <vector>


namespace {

    const std::string kAddCommutes =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))";
    const std::string kMulCommutes =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,5])(in3[8,7,9,5])))";
    const std::string kAddZero =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(in3[7,2,7,4])))";

    /// @brief Compile a theorem to its closed implication compact, as the
    ///        broadcast does.
    /// @param ea      The prover fixture.
    /// @param theorem The theorem text.
    /// @return The compact `(implication<N>[])`.
    std::string compactOf(gl::tests::ProverFixture& ea, std::string theorem) {
        ea.structuralCompiler.precompileStructuralOperators(theorem);
        return ea.structuralCompiler.compileImplicationToCompact(theorem);
    }

    /// @brief Offer a compact to a block as the store offers it: status 3,
    ///        iteration -1, the empty level run, one zero-dependency
    ///        `broadcast` history line, at `main`.
    /// @param ea      The prover fixture.
    /// @param block   The receiving block.
    /// @param compact The compact text.
    void absorbAsMail(gl::tests::ProverFixture& ea, gl::Memory& block, const std::string& compact) {
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(compact), block, -1, 3,
            nullptr, 0, gl::TransientOrigin{ true, gl::OriginTag::broadcast, nullptr, 0 },
            -1, -1, gl::StrSpan("main", 4), false);
    }

    /// @brief Every key and every value blob of a cold blob map, in id order.
    /// @tparam M The typed cold blob map type.
    /// @param map The map.
    /// @return One byte vector per key then per blob of its run.
    template <typename M>
    std::vector<std::vector<char>> blobsOf(const M& map) {
        std::vector<std::vector<char>> out;
        for (int32_t id = 1; id <= map.count(); ++id) {
            for (int32_t j = 0; j < map.runLen(id); ++j) {
                std::vector<char> blob;
                map.inner().blobAt(id, j, blob);
                out.push_back(blob);
            }
        }
        return out;
    }

    /// @brief The rule data blobs of the join records in one pool of a
    ///        block's store, in record order.
    /// @param store The block's join rule store.
    /// @param pool  The pool bit.
    /// @return One blob per record the pool holds, read through
    ///         `gl::LmvBlobView`.
    std::vector<std::vector<char>> poolRuleData(const gl::JoinRuleStore& store, int32_t pool) {
        std::vector<std::vector<char>> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, pool)) continue;
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            out.push_back(data);
        }
        return out;
    }

    /// @brief The same for the pool of all rules of the block that owns an
    ///        overall memory.
    std::vector<std::vector<char>> poolRuleData(const gl::HashMemory& hm) {
        return poolRuleData(*hm.joinRules, hm.joinPool);
    }

    /// @brief Every join record in one pool of a block's store, in record
    ///        order: its owner, scope, premise and variable counts, premise
    ///        atoms and rule data.
    /// @param store The block's join rule store.
    /// @param pool  The pool bit.
    /// @return One byte vector per record the pool holds.
    std::vector<std::vector<char>> poolRecordsOf(const gl::JoinRuleStore& store, int32_t pool) {
        std::vector<std::vector<char>> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, pool)) continue;
            std::vector<char> bytes;
            const auto put = [&](const void* p, std::size_t n) {
                const char* c = static_cast<const char*>(p);
                bytes.insert(bytes.end(), c, c + n);
            };
            put(&r.owner, sizeof(r.owner));
            put(&r.validityId, sizeof(r.validityId));
            put(&r.premiseCount, sizeof(r.premiseCount));
            put(&r.variableCount, sizeof(r.variableCount));
            std::vector<gl::JoinAtom> atoms(static_cast<std::size_t>(r.premiseCount));
            store.copyPremises(r, atoms.data());
            put(atoms.data(), atoms.size() * sizeof(gl::JoinAtom));
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            put(data.data(), data.size());
            out.push_back(bytes);
        }
        return out;
    }

    /// @brief The copy ownership one pool of a block's store holds, in
    ///        record order.
    /// @details One pair per record whose rule owns the record's copy in the
    ///          pool, whether or not the record is still in the pool.
    /// @param store The block's join rule store.
    /// @param pool  The pool bit.
    /// @return The (copy owner, rule owner) pair of every owned record.
    std::vector<std::pair<int64_t, int64_t>> poolOwnershipOf(const gl::JoinRuleStore& store,
                                                             int32_t pool) {
        std::vector<std::pair<int64_t, int64_t>> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (store.ownedIn(r, pool)) out.emplace_back(r.owner, r.ruleOwner);
        }
        return out;
    }

    /// @brief The same for the pool of all rules of the block that owns an
    ///        overall memory.
    std::vector<std::pair<int64_t, int64_t>> poolOwnershipOf(const gl::HashMemory& hm) {
        return poolOwnershipOf(*hm.joinRules, hm.joinPool);
    }

    /// @brief The premise-pattern index of one pool of a block (the mailed
    ///        pool keeps none).
    const gl::PremisePatternMap& premisePatternsOf(const gl::Memory& block, int32_t pool) {
        if (pool == gl::JoinRuleStore::kPoolAll) return block.overallHashMemory.premisePatterns;
        return pool == gl::JoinRuleStore::kPoolLocal ? block.lbMemory.localPremisePatterns
                                                     : block.lbMemory.localDeltaPremisePatterns;
    }

    /// @brief The distinct copies a rule owns in the pool of all rules of a
    ///        block's join records.
    /// @param block The block.
    /// @return The packed copy owners, ascending.
    std::vector<int64_t> ownedCopiesOf(const gl::Memory& block) {
        const gl::JoinRuleStore& store = block.joinRules;
        std::vector<int64_t> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (store.ownedIn(r, gl::JoinRuleStore::kPoolAll)) out.push_back(r.owner);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    /// @brief How many rules own a copy in the pool of all rules of a
    ///        block's join records.
    /// @param block The block.
    /// @param copy  The packed copy owner.
    /// @return The number of owning rules.
    int32_t ownerCountOf(const gl::Memory& block, int64_t copy) {
        int64_t owners[gl::JoinRuleStore::kMaxCopyRuleOwners];
        return block.joinRules.copyRuleOwners(copy, gl::JoinRuleStore::kPoolAll, owners,
            gl::JoinRuleStore::kMaxCopyRuleOwners);
    }

    /// @brief Assert that two blocks hold the same rule index in one pool:
    ///        the same join records in the pool, owned by the same rules, and
    ///        for a pool with premise patterns equal premise patterns (for the
    ///        pool of all rules equal chains too), equal keys in id order and
    ///        byte-equal records.
    /// @param a    The first block.
    /// @param b    The second block.
    /// @param pool The pool bit; the mailed pool compares its join records
    ///             and their copy ownership only.
    void assertSameRuleIndex(const gl::Memory& a, const gl::Memory& b, int32_t pool) {
        ASSERT_TRUE(poolRecordsOf(a.joinRules, pool) == poolRecordsOf(b.joinRules, pool));
        ASSERT_TRUE(poolOwnershipOf(a.joinRules, pool) == poolOwnershipOf(b.joinRules, pool));
        if (pool == gl::JoinRuleStore::kPoolMailed) return;
        if (pool == gl::JoinRuleStore::kPoolAll) {
            const gl::HashMemory& ha = a.overallHashMemory;
            const gl::HashMemory& hb = b.overallHashMemory;
            ASSERT_EQ(ha.originals.count(), hb.originals.count());
            for (int32_t id = 1; id <= ha.originals.count(); ++id)
                ASSERT_TRUE(ha.originals.decodeKey(id) == hb.originals.decodeKey(id));
            ASSERT_TRUE(blobsOf(ha.originals) == blobsOf(hb.originals));
        }
        const gl::PremisePatternMap& pa = premisePatternsOf(a, pool);
        const gl::PremisePatternMap& pb = premisePatternsOf(b, pool);
        ASSERT_EQ(pa.count(), pb.count());
        ASSERT_TRUE(blobsOf(pa) == blobsOf(pb));
    }

} // namespace

TEST(theorem_store, block_on_the_lb_body_pool_draws_no_main_pool_block) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const int64_t mainBefore = gl::staticMemory().blocksInUse();
    const int64_t lbBefore = gl::lbMemory().blocksInUse();
    gl::Memory* block = ea.lbStore.create<gl::Memory>(&gl::lbMemory());
    for (int i = 0; i < 64; ++i)
        block->nameMap.encode("theorem_store_test_name_" + std::to_string(i));
    ASSERT_EQ(gl::staticMemory().blocksInUse(), mainBefore);
    ASSERT_TRUE(gl::lbMemory().blocksInUse() > lbBefore);
    ea.lbStore.destroy(block);
}

TEST(theorem_store, store_install_equals_a_block_mail_install) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string compact = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);

    // A fresh block absorbs the compact as mail; the store installs it.
    gl::Memory* block = ea.lbStore.create<gl::Memory>();
    block->level = 0;
    block->isActive = true;
    block->setExprKey("TheoremStoreTestBlock");
    absorbAsMail(ea, *block, compact);
    store.install(ea.body, gl::StrSpan(compact));

    const gl::Memory* storeBlock = store.storeBlock(ea.body);
    ASSERT_TRUE(storeBlock != nullptr);
    ASSERT_FALSE(poolRuleData(storeBlock->overallHashMemory).empty());
    // Only the store block is marked; its own premise-core set is never
    // refreshed, while the block's holds the premises of its rules.
    ASSERT_TRUE(storeBlock->theoremStoreBlock);
    ASSERT_FALSE(block->theoremStoreBlock);
    ASSERT_EQ(storeBlock->lbMemory.usedAsPremiseCorePairs.count(), 0);
    ASSERT_TRUE(block->lbMemory.usedAsPremiseCorePairs.count() > 0);
    // The same door from the same empty state: equal rule index, equal
    // segment rules, equal interned texts.
    assertSameRuleIndex(*block, *storeBlock, gl::JoinRuleStore::kPoolAll);
    assertSameRuleIndex(*block, *storeBlock, gl::JoinRuleStore::kPoolMailed);
    ASSERT_EQ(block->ruleInterner.table->count(), storeBlock->ruleInterner.table->count());
    for (int32_t id = 1; id <= block->ruleInterner.table->count(); ++id)
        ASSERT_TRUE(block->ruleInterner.decode(id) == storeBlock->ruleInterner.decode(id));
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(compact)));

    block->overallHashMemory.releaseAllCold();
    block->lbMemory.localPremisePatterns.release();
    block->lbMemory.localDeltaPremisePatterns.release();
    ea.lbStore.destroy(block);
    store.clear();
    ASSERT_TRUE(store.storeBlock(ea.body) == nullptr);
}

// D-750: each held compact keeps the tag of
// its first publication, also after later installs shift the sorted rows; a
// second publication of a held compact keeps the first tag.
TEST(theorem_store, publication_tag_keeps_the_first_publication) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string a = compactOf(ea, kAddCommutes);
    const std::string b = compactOf(ea, kMulCommutes);
    const std::string c = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::externallyProvidedTheorem);
    store.install(ea.body, gl::StrSpan(b));
    store.notePublicationTag(ea.body, gl::StrSpan(b), gl::OriginTag::theorem);
    store.install(ea.body, gl::StrSpan(c));
    store.notePublicationTag(ea.body, gl::StrSpan(c), gl::OriginTag::broadcast);
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::theorem);
    ASSERT_TRUE(store.publicationTag(ea.body, gl::StrSpan(a)) == gl::OriginTag::externallyProvidedTheorem);
    ASSERT_TRUE(store.publicationTag(ea.body, gl::StrSpan(b)) == gl::OriginTag::theorem);
    ASSERT_TRUE(store.publicationTag(ea.body, gl::StrSpan(c)) == gl::OriginTag::broadcast);
}

TEST(theorem_store, segments_follow_the_proof_bursts) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string a = compactOf(ea, kAddCommutes);
    const std::string b = compactOf(ea, kMulCommutes);
    const std::string c = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    ASSERT_EQ(store.latestSegment(ea.body), 0);
    ASSERT_FALSE(store.holds(ea.body, gl::StrSpan(a)));

    // Two installs of one seam window share a segment.
    store.install(ea.body, gl::StrSpan(a));
    store.install(ea.body, gl::StrSpan(b));
    ASSERT_EQ(store.latestSegment(ea.body), 1);
    ASSERT_EQ(store.theoremCount(ea.body), 2);
    const std::size_t segmentOneRules =
        poolRuleData(store.storeBlock(ea.body)->joinRules, gl::JoinRuleStore::kPoolMailed).size();
    ASSERT_TRUE(segmentOneRules > 0);

    // A repeated compact is a no-op.
    store.install(ea.body, gl::StrSpan(a));
    ASSERT_EQ(store.theoremCount(ea.body), 2);
    ASSERT_EQ(store.latestSegment(ea.body), 1);

    // After a burst the next install opens segment 2: the mailed pool holds
    // only the new theorem's rules, the overall pool all three.
    const std::size_t overallRulesBefore =
        poolRuleData(store.storeBlock(ea.body)->overallHashMemory).size();
    burst = 1;
    store.install(ea.body, gl::StrSpan(c));
    ASSERT_EQ(store.latestSegment(ea.body), 2);
    ASSERT_EQ(store.theoremCount(ea.body), 3);
    const gl::Memory* sb = store.storeBlock(ea.body);
    ASSERT_TRUE(poolRuleData(sb->joinRules, gl::JoinRuleStore::kPoolMailed).size() > 0);
    ASSERT_TRUE(poolRuleData(sb->overallHashMemory).size() > overallRulesBefore);
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(a)));
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(b)));
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(c)));

    // A second stream keeps its own store.
    gl::Memory* anchorLike = ea.lbStore.create<gl::Memory>();
    ASSERT_FALSE(store.holds(*anchorLike, gl::StrSpan(a)));
    store.install(*anchorLike, gl::StrSpan(a));
    ASSERT_TRUE(store.holds(*anchorLike, gl::StrSpan(a)));
    ASSERT_FALSE(store.holds(*anchorLike, gl::StrSpan(c)));
    ASSERT_EQ(store.latestSegment(*anchorLike), 1);
    ASSERT_TRUE(store.storeBlock(*anchorLike) != store.storeBlock(ea.body));

    store.clear();
    ASSERT_EQ(store.latestSegment(ea.body), 0);
    ASSERT_FALSE(store.holds(ea.body, gl::StrSpan(a)));
    ea.lbStore.destroy(anchorLike);
}

namespace {

    /// @brief Restores the theorem-store mode a test changed.
    struct StoreModeGuard {
        int previous;
        explicit StoreModeGuard(int mode) : previous(gl::setTheoremStoreMode(mode)) {}
        ~StoreModeGuard() { gl::setTheoremStoreMode(previous); }
    };

    /// @brief A fresh active level-0 block for a store test.
    /// @param ea  The prover fixture.
    /// @param key The block's key.
    /// @return The block, created in the fixture's block store.
    gl::Memory* makeTestBlock(gl::tests::ProverFixture& ea, const char* key) {
        gl::Memory* block = ea.lbStore.create<gl::Memory>();
        block->level = 0;
        block->isActive = true;
        block->setExprKey(key);
        return block;
    }

    /// @brief Release a test block's cold containers and destroy it.
    /// @param ea    The prover fixture.
    /// @param block The block.
    void releaseTestBlock(gl::tests::ProverFixture& ea, gl::Memory* block) {
        block->lbMemory.contradictionFacts.clear();
        block->overallHashMemory.releaseAllCold();
        block->lbMemory.localPremisePatterns.release();
        block->lbMemory.localDeltaPremisePatterns.release();
        ea.lbStore.destroy(block);
    }

    /// @brief Make a block read a stream's store with the arrival window
    ///        (before, cursor].
    void readStore(gl::Memory& block, const gl::TheoremStore& store, const gl::Memory& stream,
                   int32_t before, int32_t cursor) {
        block.theoremStore = &store;
        block.theoremStoreStream = &stream;
        block.theoremStoreCursorBefore = before;
        block.theoremStoreCursor = cursor;
    }

    /// @brief Deposit a fact into a block at main, status 0, level 0.
    void depositFact(gl::tests::ProverFixture& ea, gl::Memory& block, const std::string& fact) {
        const int levels[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(fact), block, 0, 0, levels, 1,
            gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
            -1, -1, gl::StrSpan("main", 4), false);
    }

    /// @brief The block's signed premise cores as sorted (name, polarity) texts.
    std::vector<std::string> coreTexts(const gl::Memory& block) {
        std::vector<std::string> out;
        const auto& set = block.lbMemory.usedAsPremiseCorePairs;
        for (int32_t id = 1; id <= set.count(); ++id) {
            const uint64_t packed = static_cast<uint64_t>(set.keyAt(id));
            const gl::NameId core = static_cast<gl::NameId>(static_cast<int32_t>(packed >> 32));
            const int32_t polarity = static_cast<int32_t>(static_cast<uint32_t>(packed & 0xffffffffu));
            out.push_back(block.nameMap.decode(core) + "|" + std::to_string(polarity));
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    /// @brief Every firing record the join fires on the block (reading the
    ///        block's theorem store when it reads one), as sorted texts.
    std::vector<std::string> firingTexts(gl::tests::ProverFixture& ea, gl::Memory& block) {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> doomLine{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(block, 0u, pages, doomLine);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        std::vector<std::string> out;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            std::string text = std::string(r.isMarker ? "M:" : (r.isOrdis2Demand ? "D:" : "H:"))
                + r.rplExpr2.toStdString() + "|" + r.validityName.toStdString();
            for (int32_t i = 0; i < r.originDeps.size(); ++i)
                text += "|" + r.originDeps[i].original.toStdString();
            out.push_back(text);
        });
        pages.freePages();
        std::sort(out.begin(), out.end());
        return out;
    }

} // namespace

TEST(theorem_store, shared_default_and_test_override) {
    ASSERT_EQ(gl::theoremStoreMode(), 1);
    const int before = gl::theoremStoreMode();
    {
        StoreModeGuard guard(2);
        ASSERT_EQ(gl::theoremStoreMode(), 2);
        ASSERT_EQ(gl::setTheoremStoreMode(1), 2);
        ASSERT_EQ(gl::theoremStoreMode(), 1);
    }
    ASSERT_EQ(gl::theoremStoreMode(), before);
}

TEST(theorem_store, segments_chain_ends_rules_and_cores) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string a = compactOf(ea, kAddCommutes);
    const std::string b = compactOf(ea, kMulCommutes);
    const std::string c = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 0), 0);
    store.install(ea.body, gl::StrSpan(a));
    store.install(ea.body, gl::StrSpan(b));
    burst = 1;
    store.install(ea.body, gl::StrSpan(c));
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(a)), 1);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(b)), 1);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(c)), 2);
    const gl::Memory* sb = store.storeBlock(ea.body);
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 0), 0);
    ASSERT_TRUE(store.chainEndOfSegment(ea.body, 1) > 0);
    ASSERT_TRUE(store.chainEndOfSegment(ea.body, 1) < store.chainEndOfSegment(ea.body, 2));
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 2), sb->overallHashMemory.originals.count());

    // Every installed copy is a held rule; another text is not.
    const std::vector<int64_t> copies = ownedCopiesOf(*sb);
    ASSERT_FALSE(copies.empty());
    for (const int64_t owner : copies) {
        const int32_t copyId = static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32);
        ASSERT_TRUE(store.holdsRule(ea.body, sb->ruleInterner.decodeView(copyId)));
    }
    ASSERT_FALSE(store.holdsRule(ea.body, gl::StrSpan("(>[x](in[x,y])(in[y,x]))", 24)));

    // Premise cores: segment 1's are a non-empty subset of segment 2's.
    std::vector<int64_t> one, two;
    store.forEachCoreUpTo(ea.body, 1, [&](gl::NameId core, int32_t polarity) {
        one.push_back(gl::packInt32Pair(core, polarity)); });
    store.forEachCoreUpTo(ea.body, 2, [&](gl::NameId core, int32_t polarity) {
        two.push_back(gl::packInt32Pair(core, polarity)); });
    ASSERT_TRUE(!one.empty() && one.size() <= two.size());
    for (int64_t core : one) ASSERT_TRUE(std::find(two.begin(), two.end(), core) != two.end());
    // The store's cores are the signed premises of its join records in the
    // pool of all rules, each recorded once.
    std::vector<int64_t> recordCores;
    const gl::JoinRuleStore& records = sb->joinRules;
    for (int32_t r = 0; r < records.rules.size(); ++r) {
        const gl::JoinRuleRecord record = records.rules[r];
        if (!records.inPool(record, gl::JoinRuleStore::kPoolAll)) continue;
        std::vector<gl::JoinAtom> atoms(static_cast<std::size_t>(record.premiseCount));
        records.copyPremises(record, atoms.data());
        for (const gl::JoinAtom& atom : atoms) {
            const int64_t core = gl::packInt32Pair(atom.nameId, atom.negation);
            if (std::find(recordCores.begin(), recordCores.end(), core) == recordCores.end())
                recordCores.push_back(core);
        }
    }
    ASSERT_EQ(recordCores.size(), two.size());
    for (int64_t core : recordCores) ASSERT_TRUE(std::find(two.begin(), two.end(), core) != two.end());
    store.clear();
}

TEST(theorem_store, window_and_cumulative_sides) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string a = compactOf(ea, kAddCommutes);
    const std::string c = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    gl::Memory* block = makeTestBlock(ea, "WindowBlock");
    readStore(*block, store, ea.body, 0, 0);
    ASSERT_FALSE(store.windowSide(*block).active());
    ASSERT_FALSE(store.cumulativeSide(*block).active());

    store.install(ea.body, gl::StrSpan(a));
    const gl::Memory* sb = store.storeBlock(ea.body);
    readStore(*block, store, ea.body, 0, 1);
    gl::StoreSide w = store.windowSide(*block);
    ASSERT_TRUE(w.active() && w.pool == gl::JoinRuleStore::kPoolMailed
        && w.cumulative == &sb->overallHashMemory);
    ASSERT_TRUE(w.names == &sb->nameMap && !w.shadow);
    ASSERT_TRUE(store.cumulativeSide(*block).pool == gl::JoinRuleStore::kPoolAll);

    burst = 1;
    store.install(ea.body, gl::StrSpan(c));
    readStore(*block, store, ea.body, 1, 2);
    ASSERT_TRUE(store.windowSide(*block).pool == gl::JoinRuleStore::kPoolMailed);
    readStore(*block, store, ea.body, 0, 2);
    ASSERT_TRUE(store.windowSide(*block).pool == gl::JoinRuleStore::kPoolAll);
    readStore(*block, store, ea.body, 2, 2);
    ASSERT_FALSE(store.windowSide(*block).active());

    // The gate combination: a union in mode 1, the block's answer in shadow.
    gl::StoreSide side = store.cumulativeSide(*block);
    ASSERT_TRUE(side.admits(false, true));
    ASSERT_FALSE(side.admits(false, false));
    side.shadow = true;
    ASSERT_TRUE(side.admits(true, true));
    ASSERT_TRUE(side.admits(true, false));
    ASSERT_FALSE(side.admits(false, false));
    releaseTestBlock(ea, block);
    store.clear();
}

TEST(theorem_store, arrival_writes_no_index_and_keeps_history) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string a = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);
    const gl::Memory* sb = store.storeBlock(ea.body);

    gl::Memory* reader = makeTestBlock(ea, "ArrivalReader");
    readStore(*reader, store, ea.body, 0, 1);
    gl::Memory* installer = makeTestBlock(ea, "ArrivalInstaller");
    absorbAsMail(ea, *reader, a);
    absorbAsMail(ea, *installer, a);

    // The installer holds the rules; the reader holds no index entry.
    ASSERT_FALSE(poolRuleData(installer->overallHashMemory).empty());
    ASSERT_TRUE(poolRuleData(reader->overallHashMemory).empty());
    ASSERT_EQ(reader->overallHashMemory.originals.count(), 0);
    ASSERT_TRUE(poolOwnershipOf(reader->overallHashMemory).empty());
    ASSERT_TRUE(poolRuleData(reader->joinRules, gl::JoinRuleStore::kPoolMailed).empty());
    ASSERT_TRUE(poolOwnershipOf(reader->joinRules, gl::JoinRuleStore::kPoolMailed).empty());

    // Its carrier records are store arrivals; the history rows are the same.
    bool sawArrival = false;
    for (int32_t id = 1; id <= reader->compactExpansions.count(); ++id) {
        for (int32_t j = 0; j < reader->compactExpansions.runLen(id); ++j) {
            std::vector<char> blob;
            reader->compactExpansions.inner().blobAt(id, j, blob);
            const gl::CompactExpansionRec rec =
                gl::Codec<gl::CompactExpansionRec>::deserialize(blob.data(), static_cast<int32_t>(blob.size()));
            ASSERT_TRUE(rec.kind == gl::RuleInstallKind::StoreArrival);
            sawArrival = true;
        }
    }
    ASSERT_TRUE(sawArrival);
    ASSERT_EQ(reader->exprOriginMap.count(), installer->exprOriginMap.count());

    // Every copy the store installed is minted in the reader's rule interner.
    for (const int64_t owner : ownedCopiesOf(*sb)) {
        const int32_t copyId = static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32);
        ASSERT_TRUE(reader->ruleInterner.lookup(sb->ruleInterner.decodeView(copyId)) != 0);
    }
    // The premise cores the reader sees equal the installer's own.
    ASSERT_TRUE(coreTexts(*reader) == coreTexts(*installer));
    releaseTestBlock(ea, reader);
    releaseTestBlock(ea, installer);
    store.clear();
}

TEST(theorem_store, store_firing_equals_block_firing) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string a = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);

    gl::Memory* reader = makeTestBlock(ea, "FiringReader");
    readStore(*reader, store, ea.body, 0, 1);
    gl::Memory* installer = makeTestBlock(ea, "FiringInstaller");
    for (gl::Memory* block : { reader, installer }) {
        absorbAsMail(ea, *block, a);
        depositFact(ea, *block, "(AnchorPeano[N,z,s,p,m,i])");
        depositFact(ea, *block, "(in3[x,y,w,p])");
    }
    const std::vector<std::string> fromStore = firingTexts(ea, *reader);
    const std::vector<std::string> fromBlock = firingTexts(ea, *installer);
    ASSERT_TRUE(!fromBlock.empty());
    ASSERT_TRUE(fromStore == fromBlock);
    bool commuted = false;
    for (const std::string& t : fromBlock)
        commuted = commuted || t.rfind("H:(in3[y,x,w,p])|main", 0) == 0;
    ASSERT_TRUE(commuted);
    releaseTestBlock(ea, reader);
    releaseTestBlock(ea, installer);
    store.clear();
}

TEST(theorem_store, store_premise_shape_is_read_through_the_predicate_name) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string compact = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(compact));
    gl::Memory* reader = makeTestBlock(ea, "StoreShapes");
    readStore(*reader, store, ea.body, 0, 1);
    const auto shape = [&](const char* text) {
        return gl::encodeExpression(gl::StrSpan(text, static_cast<int32_t>(std::strlen(text))),
            gl::StrSpan("main", 4), reader->nameMap);
    };
    gl::PremiseShapeEntry entries[8];
    const auto storeEntries = [&](const char* text) {
        int32_t n = 0;
        ASSERT_TRUE(gl::storeCollectPremiseShapeEntries(*reader, shape(text), entries, 8, n));
        return n;
    };
    // The stored theorem reads in3 with four distinct arguments; its sum
    // premise shares the operation with the anchor premise (slot 3), and
    // its three variables have the colours 1, 2 and 3.
    ASSERT_EQ(storeEntries("(in3[x,y,w,p])"), 1);
    ASSERT_EQ(gl::premiseRecordTieMask(entries[0].masks), int64_t{0b1000});
    ASSERT_EQ(gl::premiseRecordUMask(entries[0].masks), int64_t{0});
    ASSERT_EQ(entries[0].colours, int64_t{0x30321});
    const int64_t sumMasks = entries[0].masks;
    int32_t blockN = 0;
    ASSERT_TRUE(gl::collectPremiseShapeEntries(*reader, shape("(in3[x,y,w,p])"), entries, 8, blockN));
    ASSERT_EQ(blockN, 1);
    ASSERT_EQ(entries[0].colours, int64_t{0x30321});
    int32_t ownN = 0;
    ASSERT_TRUE(gl::collectPremiseShapeEntriesIn(reader->overallHashMemory.premisePatterns,
        shape("(in3[x,y,w,p])"),
        entries, 8, ownN));
    ASSERT_EQ(ownN, 0);
    // No premise repeats all four arguments, and a predicate the store does
    // not name is a miss.
    ASSERT_EQ(storeEntries("(in3[x,x,x,x])"), 0);
    ASSERT_EQ(storeEntries("(notInTheStore[x,y])"), 0);

    // The record's premise reads a sum whose operation an anchor statement
    // carries at slot 3, and no other.
    reader->intEncodedStatements.push_back(shape("(AnchorPeano[N,z,s,p,m,i])"));
    gl::ScratchArena& anchorArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DirtyState anchorDirty = gl::DirtyState::Clean;
    gl::PagedVector<uint32_t> anchorMasks(&anchorArena, &anchorDirty);
    gl::fillBlockAnchorSlotMasks(*reader, anchorMasks);
    const gl::BlockAnchorNames anchors = gl::blockAnchorNamesOf(anchorMasks);
    ASSERT_TRUE(gl::storePremiseRecordAdmits(*reader, shape("(in3[x,y,w,p])"), sumMasks, false, anchors));
    ASSERT_TRUE(gl::premiseRecordAdmits(*reader, shape("(in3[x,y,w,p])"), sumMasks, anchors));
    ASSERT_FALSE(gl::storePremiseRecordAdmits(*reader, shape("(in3[x,y,w,q])"), sumMasks, false, anchors));
    ASSERT_FALSE(gl::storePremiseRecordAdmits(*reader, shape("(in3[x,y,w,p])"), sumMasks, false,
        gl::BlockAnchorNames{}));
    ASSERT_FALSE(gl::storePremiseRecordAdmits(*reader, shape("(in3[x,y,w,p])"),
        gl::packPremiseMaskRecord(0b0001, 0), false, anchors));
    ASSERT_FALSE(gl::storePremiseRecordAdmits(*reader, shape("(notInTheStore[x,y])"), sumMasks, false, anchors));
    anchorMasks.release();
    releaseTestBlock(ea, reader);
}

TEST(theorem_store, store_block_takes_its_readers_anchor_element) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string a = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    gl::Memory* anchor = makeTestBlock(ea, "(AnchorPeano[1,2,3,4,5,6])");
    gl::Memory* reader = makeTestBlock(ea, "(in[7,1])");
    reader->parentMemory = anchor;
    gl::Memory* sibling = makeTestBlock(ea, "(in[8,1])");
    sibling->parentMemory = anchor;
    const gl::StrSpan anchorName("AnchorPeano", 11);
    // Two readers of one stream share the anchor element; the first is kept.
    store.noteStreamReader(ea.body, *reader, anchorName);
    store.noteStreamReader(ea.body, *sibling, anchorName);
    store.install(ea.body, gl::StrSpan(a));
    const gl::Memory* sb = store.storeBlock(ea.body);
    ASSERT_TRUE(sb->anchorContext == reader);
    gl::StrSpan readerArgs[gl::ExecutionParameters::MAX_ARITY];
    gl::StrSpan storeArgs[gl::ExecutionParameters::MAX_ARITY];
    const int32_t readerN = gl::ScopeSyntax::anchorArgumentSpans(*reader, anchorName, readerArgs,
        gl::ExecutionParameters::MAX_ARITY);
    const int32_t storeN = gl::ScopeSyntax::anchorArgumentSpans(*sb, anchorName, storeArgs,
        gl::ExecutionParameters::MAX_ARITY);
    ASSERT_EQ(readerN, 6);
    ASSERT_EQ(storeN, readerN);
    for (int32_t i = 0; i < readerN; ++i) ASSERT_TRUE(gl::equalSpans(readerArgs[i], storeArgs[i]));
    // A block outside every anchor chain has no anchor element.
    gl::Memory* stray = makeTestBlock(ea, "StrayBlock");
    ASSERT_EQ(gl::ScopeSyntax::anchorArgumentSpans(*stray, anchorName, readerArgs,
        gl::ExecutionParameters::MAX_ARITY), 0);
    store.clear();
    releaseTestBlock(ea, stray);
    releaseTestBlock(ea, sibling);
    releaseTestBlock(ea, reader);
    releaseTestBlock(ea, anchor);
}

// Two streams take their ordinals in the order of their first installs. A
// repeated compact changes nothing, and an ordinary install, also the first
// one after a proof burst, keeps the source identity a reader's premise
// refresh compares; only a withdrawal changes it.
TEST(theorem_store, ordinary_installs_keep_stream_order_and_source_identity) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(0);
    const std::string add = compactOf(ea, kAddCommutes);
    const std::string multiply = compactOf(ea, kMulCommutes);
    const std::string zero = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    ASSERT_EQ(store.streamCount(), 0);
    const auto invalid = gl::tests::testEnvironment("GL_TEST_THEOREM_STORE_STREAM");
    gl::Memory* second = makeTestBlock(ea, "SecondTheoremStream");
    store.install(ea.body, gl::StrSpan(add));
    store.install(*second, gl::StrSpan(zero));
    ASSERT_EQ(store.streamCount(), 2);
    ASSERT_TRUE(&store.blockAt(0) == store.storeBlock(ea.body));
    ASSERT_TRUE(&store.blockAt(1) == store.storeBlock(*second));
    if (invalid && *invalid == "stream")
        (void)store.blockAt(store.streamCount());
    const uint64_t identity = store.blockAt(0).seminaiveIdentity;
    const uint64_t secondIdentity = store.blockAt(1).seminaiveIdentity;

    store.install(ea.body, gl::StrSpan(add));
    ASSERT_EQ(store.theoremCount(ea.body), 1);
    ASSERT_EQ(store.blockAt(0).seminaiveIdentity, identity);

    ++burst;
    store.install(ea.body, gl::StrSpan(multiply));
    ASSERT_EQ(store.theoremCount(ea.body), 2);
    ASSERT_EQ(store.latestSegment(ea.body), 2);
    ASSERT_TRUE(&store.blockAt(0) == store.storeBlock(ea.body));
    ASSERT_EQ(store.blockAt(0).seminaiveIdentity, identity);
    ASSERT_EQ(store.blockAt(1).seminaiveIdentity, secondIdentity);
    store.clear();
    ASSERT_EQ(store.streamCount(), 0);
    releaseTestBlock(ea, second);
}

// The store's premise patterns join a reader's row filter: a reader without
// private patterns keeps the rows a stored premise reads, where an anchor
// statement stands beside the premise's anchor-tied slot; a row with another
// operation, a filter without anchor names, a predicate the store lacks and
// an empty arrival window keep the reader's own verdict.
TEST(theorem_store, store_premise_patterns_join_the_reader_row_filter) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string compact = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(compact));
    gl::Memory* reader = makeTestBlock(ea, "SharedPremisePatterns");
    if (gl::tests::testEnvironment("GL_TEST_THEOREM_STORE_PATTERN_UNBOUND"))
        (void)gl::storePremisePatternAdmits(*reader, gl::IntEncodedExpr{}, false,
            gl::BlockAnchorNames{});
    readStore(*reader, store, ea.body, 0, 1);
    // The rows are encoded directly, so no fact-side support rule gives the
    // reader private premise patterns before the filter reads the union.
    for (const std::string fact : {"(AnchorPeano[N,z,s,p,m,i])", "(in3[x,y,w,p])"})
        reader->intEncodedStatements.push_back(gl::encodeExpression(
            gl::StrSpan(fact), gl::StrSpan("main", 4), reader->nameMap));
    gl::refreshUsedAsPremise(*reader);
    gl::ScratchArena& anchorArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DirtyState anchorDirty = gl::DirtyState::Clean;
    gl::PagedVector<uint32_t> anchorMasks(&anchorArena, &anchorDirty);
    gl::fillBlockAnchorSlotMasks(*reader, anchorMasks);
    const gl::BlockAnchorNames anchors = gl::blockAnchorNamesOf(anchorMasks);
    ASSERT_EQ(anchors.slotsOf(reader->nameMap.lookup(gl::StrSpan("p", 1))), uint32_t{0b001000});
    int sharedRows = 0;
    for (int32_t index = 0; index < reader->intEncodedStatements.size(); ++index) {
        const auto& row = reader->intEncodedStatements[index];
        if (!gl::storePremisePatternAdmits(*reader, row, false, anchors)) continue;
        ++sharedRows;
        ASSERT_TRUE(gl::tests::premisePatternAdmitsRow(*reader, row));
        ASSERT_TRUE(!gl::premisePatternAdmitsIn(reader->overallHashMemory.premisePatterns, reader->nameMap, row,
            anchors));
    }
    ASSERT_TRUE(sharedRows >= 2);
    // The theorem's sum premise shares the operation with its anchor premise:
    // a row with another name at that slot has no anchor statement to stand
    // beside and is not read; without the anchor names no tied premise reads
    // a row.
    const std::string otherText = "(in3[x,y,w,q])";
    const gl::IntEncodedExpr otherOperation = gl::encodeExpression(
        gl::StrSpan(otherText), gl::StrSpan("main", 4), reader->nameMap);
    ASSERT_FALSE(gl::storePremisePatternAdmits(*reader, otherOperation, false, anchors));
    const std::string anchoredText = "(in3[x,y,w,p])";
    const gl::IntEncodedExpr anchoredSum = gl::encodeExpression(
        gl::StrSpan(anchoredText), gl::StrSpan("main", 4), reader->nameMap);
    ASSERT_TRUE(gl::storePremisePatternAdmits(*reader, anchoredSum, false, anchors));
    ASSERT_FALSE(gl::storePremisePatternAdmits(*reader, anchoredSum, false, gl::BlockAnchorNames{}));
    ASSERT_TRUE(poolRuleData(reader->joinRules, gl::JoinRuleStore::kPoolMailed).empty());
    // A predicate the store does not name is an ordinary miss; the reader's
    // own verdict stands.
    auto absent = reader->intEncodedStatements[0];
    absent.nameId = reader->nameMap.encode("missing_shared_pattern");
    ASSERT_FALSE(gl::storePremisePatternAdmits(*reader, absent, false, anchors));
    ASSERT_TRUE(gl::storePremisePatternAdmits(*reader, absent, true, anchors));
    // A reader that has received nothing reads no store pattern.
    readStore(*reader, store, ea.body, 0, 0);
    ASSERT_FALSE(gl::storePremisePatternAdmits(*reader, reader->intEncodedStatements[0], false, anchors));
    ASSERT_TRUE(gl::storePremisePatternAdmits(*reader, reader->intEncodedStatements[0], true, anchors));
    anchorMasks.release();
    releaseTestBlock(ea, reader);
    store.clear();
}

// A reader whose name and rule ids all differ from the store's fires the
// stored theorem through the join: the firing cites the rule by the text of
// a copy the store holds, which the reader's rule interner holds under its
// own id, and the firing writes no history line.
TEST(theorem_store, store_firing_preserves_block_provenance) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard guard(1);
    const std::string compact = compactOf(ea, kAddCommutes);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(compact));
    store.notePublicationTag(ea.body, gl::StrSpan(compact), gl::OriginTag::broadcast);
    const gl::Memory& shared = *store.storeBlock(ea.body);
    gl::Memory* reader = makeTestBlock(ea, "SharedFiringProvenance");
    for (int32_t i = 0; i < shared.ruleInterner.internedCount() + 7; ++i)
        reader->ruleInterner.encode("reader_rule_padding_" + std::to_string(i));
    for (int32_t i = 0; i < shared.nameMap.nameCount() + 7; ++i)
        reader->nameMap.encode("reader_name_padding_" + std::to_string(i));
    readStore(*reader, store, ea.body, 0, 1);
    absorbAsMail(ea, *reader, compact);
    ASSERT_TRUE(poolRuleData(reader->overallHashMemory).empty());
    depositFact(ea, *reader, "(AnchorPeano[N,z,s,p,m,i])");
    depositFact(ea, *reader, "(in3[x,y,w,p])");
    const auto historyCount = reader->exprOriginMap.count();
    ASSERT_TRUE(historyCount > 0);

    const std::vector<std::string> firings = firingTexts(ea, *reader);
    const std::string commutedPrefix = "H:(in3[y,x,w,p])|main|";
    bool commuted = false;
    for (const std::string& text : firings) {
        if (text.rfind(commutedPrefix, 0) != 0) continue;
        commuted = true;
        const size_t end = text.find('|', commutedPrefix.size());
        const std::string rule = text.substr(commutedPrefix.size(),
            end == std::string::npos ? std::string::npos : end - commutedPrefix.size());
        const int32_t storeId = shared.ruleInterner.lookup(gl::StrSpan(rule));
        const int32_t readerId = reader->ruleInterner.lookup(gl::StrSpan(rule));
        ASSERT_TRUE(storeId > 0 && readerId > 0 && storeId != readerId);
        ASSERT_TRUE(store.holdsRule(ea.body, gl::StrSpan(rule)));
    }
    ASSERT_TRUE(commuted);
    ASSERT_EQ(reader->exprOriginMap.count(), historyCount);
    releaseTestBlock(ea, reader);
    store.clear();
}

// One installation window over a seam's installs of two streams leaves
// exactly the rule indexes, name tables, rule interners, segments and chain
// ends that the same installs leave one by one, also across a proof burst;
// an empty window changes nothing.
TEST(theorem_store, publication_window_preserves_stream_indexes_and_segments) {
    StoreModeGuard guard(1);
    gl::tests::ProverFixture ea(std::string("Peano"));
    int burst = 0;
    gl::TheoremStore sequential(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    gl::TheoremStore batched(ea.lbStore, ea.statementMemory,
        ea.integrationProcessor, ea.parameters, burst);
    const std::string add = compactOf(ea, kAddCommutes);
    const std::string multiply = compactOf(ea, kMulCommutes);
    const std::string zero = compactOf(ea, kAddZero);
    const auto invalid = gl::tests::testEnvironment("GL_TEST_THEOREM_STORE_WINDOW");
    if (invalid) {
        if (*invalid == "close") batched.endInstallWindow();
        batched.beginInstallWindow();
        if (*invalid == "nested") batched.beginInstallWindow();
        if (*invalid == "clear") batched.clear();
        batched.install(ea.body, gl::StrSpan(add));
        if (*invalid == "reader") (void)batched.blockAt(0);
        if (*invalid == "burst") {
            ++burst;
            batched.install(ea.body, gl::StrSpan(multiply));
        }
        ASSERT_TRUE(false);
    }
    auto* second = makeTestBlock(ea, "PublicationWindowSecondStream");
    const std::vector<std::pair<const gl::Memory*, const std::string*>> inputs{
        {&ea.body, &add}, {second, &zero}, {&ea.body, &multiply},
        {second, &add}, {&ea.body, &add}};
    for (const auto& input : inputs)
        sequential.install(*input.first, gl::StrSpan(*input.second));
    batched.beginInstallWindow();
    for (const auto& input : inputs)
        batched.install(*input.first, gl::StrSpan(*input.second));
    batched.endInstallWindow();
    const auto compare = [&] {
        ASSERT_EQ(sequential.streamCount(), batched.streamCount());
        for (const gl::Memory* stream : {&ea.body, second}) {
            const auto& reference = *sequential.storeBlock(*stream);
            const auto& actual = *batched.storeBlock(*stream);
            assertSameRuleIndex(reference, actual, gl::JoinRuleStore::kPoolAll);
            assertSameRuleIndex(reference, actual, gl::JoinRuleStore::kPoolMailed);
            assertSameRuleIndex(reference, actual, gl::JoinRuleStore::kPoolLocal);
            assertSameRuleIndex(reference, actual, gl::JoinRuleStore::kPoolNewLocal);
            ASSERT_EQ(reference.nameMap.nameCount(), actual.nameMap.nameCount());
            for (gl::NameId id = 1; id <= reference.nameMap.nameCount(); ++id)
                ASSERT_TRUE(reference.nameMap.decode(id) == actual.nameMap.decode(id));
            ASSERT_EQ(reference.ruleInterner.internedCount(), actual.ruleInterner.internedCount());
            for (int32_t id = 1; id <= reference.ruleInterner.internedCount(); ++id)
                ASSERT_TRUE(reference.ruleInterner.decode(id) == actual.ruleInterner.decode(id));
            ASSERT_EQ(sequential.latestSegment(*stream), batched.latestSegment(*stream));
            ASSERT_EQ(sequential.theoremCount(*stream), batched.theoremCount(*stream));
            for (int32_t segment = 0; segment <= sequential.latestSegment(*stream); ++segment)
                ASSERT_EQ(sequential.chainEndOfSegment(*stream, segment),
                    batched.chainEndOfSegment(*stream, segment));
            ASSERT_EQ(actual.ruleStagingArmDepth, 0);
        }
    };
    compare();
    ++burst;
    sequential.install(ea.body, gl::StrSpan(zero));
    sequential.install(*second, gl::StrSpan(multiply));
    batched.beginInstallWindow();
    batched.install(ea.body, gl::StrSpan(zero));
    batched.install(*second, gl::StrSpan(multiply));
    batched.endInstallWindow();
    compare();
    batched.beginInstallWindow();
    batched.endInstallWindow();
    compare();
    sequential.clear();
    batched.clear();
    releaseTestBlock(ea, second);
}

// A compressor reader bound to the frozen source with its own theorem
// excluded keeps exactly the record occurrences another original installed
// and every copy shared by several originals, and reads no working arrival
// window.
TEST(theorem_store, compressor_exclusion_follows_record_and_copy_owners) {
    StoreModeGuard guard(1);
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.allow_multiplication = true;
    const auto invalid = gl::tests::testEnvironment("GL_TEST_THEOREM_EXCLUSION");
    if (invalid && *invalid == "inactive") {
        (void)ea.createCompressionTheoremStore();
        ASSERT_TRUE(false);
    }
    ea.setCompressionMode(true);
    auto empty = ea.createCompressionTheoremStore();
    empty->installCompressionPool({}, ea.hashRuleInstaller);
    ASSERT_TRUE(empty->hasCompressionExclusion());
    ASSERT_EQ(empty->streamCount(), 0);
    empty->clear();
    ASSERT_FALSE(empty->hasCompressionExclusion());
    const std::vector<std::string> rules{
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,4])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])(in3[10,9,11,5])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](strictOrder[1,4,9,10])(>[11](in3[9,11,10,4])!(=[2,11]))))",
        // Two rules whose multiplication shares the copy that identifies 1
        // and 3 (heads in3[1,3,5,4] and in3[3,1,5,4] both become
        // in3[1,1,5,4]); 1, 2, 3 and 5 are numbers, 4 an operation (I-267).
        "(>[1,2,3,4,5](=[1,2])(>[](=[2,3])(>[](in3[3,2,5,4])(in3[1,3,5,4]))))",
        "(>[1,2,3,4,5](=[1,2])(>[](=[2,3])(>[](in3[3,2,5,4])(in3[3,1,5,4]))))"
    };
    auto store = ea.createCompressionTheoremStore();
    store->installCompressionPool(rules, ea.hashRuleInstaller);
    ASSERT_TRUE(store->hasCompressionExclusion());
    ASSERT_EQ(store->streamCount(), 1);
    const auto& shared = store->blockAt(0);
    ASSERT_EQ(store->theoremCount(shared), static_cast<int32_t>(rules.size()));
    if (invalid && *invalid == "fresh") store->installCompressionPool(rules, ea.hashRuleInstaller);
    if (invalid && *invalid == "zero_copy")
        (void)gl::exclusiveTheoremOriginal(shared.joinRules, gl::StoreRuleId{});
    if (invalid && *invalid == "missing_copy")
        (void)gl::exclusiveTheoremOriginal(shared.joinRules,
            gl::StoreRuleId{shared.ruleInterner.internedCount() + 1});
    // A copy owned by several originals has no sole original; every other
    // copy has exactly one.
    const std::vector<int64_t> sharedCopies = ownedCopiesOf(shared);
    ASSERT_FALSE(sharedCopies.empty());
    const auto copyOf = [](int64_t packed) {
        ASSERT_EQ(static_cast<gl::NameId>(static_cast<uint64_t>(packed) & 0xffffffffu), gl::NameMap::MAIN_ID);
        return gl::StoreRuleId{static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32)};
    };
    int multipleOwners = 0;
    for (const int64_t packed : sharedCopies) {
        const auto sole = gl::exclusiveTheoremOriginal(shared.joinRules, copyOf(packed));
        if (ownerCountOf(shared, packed) > 1) {
            ++multipleOwners;
            ASSERT_EQ(sole.value, 0);
        } else ASSERT_TRUE(sole.value > 0);
    }
    ASSERT_TRUE(multipleOwners > 0);

    const int levels[1]{0};
    const auto arrive = [&](gl::Memory& block, const std::string& rule) {
        gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t count = 0;
        gl::StrSpan head;
        ce::disintegrateImplicationSpans(gl::StrSpan(rule), head,
            [&](gl::StrSpan premise, const gl::StrSpan*, int32_t) { chain[count++] = premise; });
        gl::RuleIndexOp op;
        op.kind = gl::RuleIndexOp::Kind::Arrival;
        ea.hashRuleInstaller.addToHashMemory(chain, count, head, nullptr, 0, block,
            gl::JoinRuleStore::kPoolAll, levels, 1, gl::StrSpan(rule),
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber,
            false, ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(rule), gl::StrSpan("main", 4), op);
    };
    for (size_t excluded = 0; excluded < rules.size(); ++excluded) {
        gl::Memory* reader = makeTestBlock(ea, "SharedCompressorTest");
        for (int i = 0; i < 19; ++i) {
            reader->ruleInterner.encode("padding_rule_" + std::to_string(i));
            reader->nameMap.encode("padding_name_" + std::to_string(i));
        }
        ++reader->ruleStagingArmDepth;
        for (size_t r = 0; r < rules.size(); ++r)
            if (r != excluded) arrive(*reader, rules[r]);
        --reader->ruleStagingArmDepth;
        gl::HashRuleIndex::closeRuleIndexStaging(*reader);
        if (invalid && *invalid == "unknown") store->bindCompressionReader(*reader, gl::StrSpan("unknown", 7));
        store->bindCompressionReader(*reader, gl::StrSpan(rules[excluded]));
        if (invalid && *invalid == "twice") store->bindCompressionReader(*reader, gl::StrSpan(rules[excluded]));
        if (invalid && *invalid == "window") {
            reader->theoremStoreCursorBefore = 0;
            (void)store->windowSide(*reader);
        }
        ASSERT_FALSE(store->windowSide(*reader).active());
        const auto side = store->cumulativeSide(*reader);
        ASSERT_TRUE(side.excludedOriginal.value > 0);
        for (const int64_t packed : sharedCopies) {
            const gl::StoreRuleId copy = copyOf(packed);
            const auto sole = gl::exclusiveTheoremOriginal(shared.joinRules, copy);
            ASSERT_EQ(side.allowsCopy(copy), sole.value != side.excludedOriginal.value);
            if (ownerCountOf(shared, packed) > 1) ASSERT_TRUE(side.allowsCopy(copy));
        }
        ASSERT_TRUE(poolRuleData(reader->overallHashMemory).empty());
        releaseTestBlock(ea, reader);
    }
    store->clear();
    ea.setCompressionMode(false);
}

// A copy with more premises than an install key holds keeps its owners on
// owner-only records in the compressor source. With the key bound at 0 no
// copy and no marker variant of the source gets a record with premises, yet
// every copy is cataloged and owned in the pool of all rules, a copy two
// originals share has no sole original, a reader keeps exactly the copies
// whose sole original is not its own theorem, and the source records no
// premise core.
TEST(theorem_store, compressor_exclusion_reads_owner_only_records) {
    StoreModeGuard guard(1);
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.allow_multiplication = true;
    ea.parameters.sizeAllPermutationsAna = 0;
    ea.setCompressionMode(true);
    const std::vector<std::string> rules{
        // Two rules whose multiplication shares the copy that identifies 1
        // and 3 (as in compressor_exclusion_follows_record_and_copy_owners).
        "(>[1,2,3,4,5](=[1,2])(>[](=[2,3])(>[](in3[3,2,5,4])(in3[1,3,5,4]))))",
        "(>[1,2,3,4,5](=[1,2])(>[](=[2,3])(>[](in3[3,2,5,4])(in3[3,1,5,4]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,4])))"
    };
    auto store = ea.createCompressionTheoremStore();
    store->installCompressionPool(rules, ea.hashRuleInstaller);
    const gl::Memory& shared = store->blockAt(0);
    // Every record of the source is an owner-only record of the pool of all
    // rules: no atom, no pool.
    const gl::JoinRuleStore& records = shared.joinRules;
    ASSERT_TRUE(records.rules.size() > 0);
    ASSERT_EQ(records.atoms.size(), 0);
    for (int32_t i = 0; i < records.rules.size(); ++i) {
        const gl::JoinRuleRecord r = records.rules[i];
        ASSERT_EQ(r.premiseCount, 0);
        ASSERT_FALSE(records.alive(r));
        ASSERT_EQ(r.ownerPools, gl::JoinRuleStore::kPoolAll);
    }
    int32_t cores = 0;
    store->forEachCoreUpTo(shared, 1, [&](gl::NameId, int32_t) { ++cores; });
    ASSERT_EQ(cores, 0);

    // Every copy is held and active; a shared copy has no sole original.
    const std::vector<int64_t> copies = ownedCopiesOf(shared);
    ASSERT_FALSE(copies.empty());
    const auto copyOf = [](int64_t packed) {
        ASSERT_EQ(static_cast<gl::NameId>(static_cast<uint64_t>(packed) & 0xffffffffu), gl::NameMap::MAIN_ID);
        return gl::StoreRuleId{static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32)};
    };
    int multipleOwners = 0;
    for (const int64_t packed : copies) {
        const gl::StoreRuleId copy = copyOf(packed);
        const gl::StrSpan copyText = shared.ruleInterner.decodeView(copy.value);
        ASSERT_TRUE(store->holdsRule(shared, copyText));
        ASSERT_TRUE(store->hasActiveRule(shared, copyText));
        const auto sole = gl::exclusiveTheoremOriginal(shared.joinRules, copy);
        if (ownerCountOf(shared, packed) > 1) {
            ++multipleOwners;
            ASSERT_EQ(sole.value, 0);
        } else ASSERT_TRUE(sole.value > 0);
    }
    ASSERT_TRUE(multipleOwners > 0);

    // A reader that excludes its own theorem keeps exactly the copies whose
    // sole original is another theorem, and every shared copy; the third
    // rule's reader loses that rule's own copies.
    for (size_t excluded = 0; excluded < rules.size(); ++excluded) {
        gl::Memory* reader = makeTestBlock(ea, "OwnerOnlyCompressorTest");
        store->bindCompressionReader(*reader, gl::StrSpan(rules[excluded]));
        const auto side = store->cumulativeSide(*reader);
        ASSERT_TRUE(side.excludedOriginal.value > 0);
        size_t kept = 0;
        for (const int64_t packed : copies) {
            const gl::StoreRuleId copy = copyOf(packed);
            const auto sole = gl::exclusiveTheoremOriginal(shared.joinRules, copy);
            ASSERT_EQ(side.allowsCopy(copy), sole.value != side.excludedOriginal.value);
            if (ownerCountOf(shared, packed) > 1) ASSERT_TRUE(side.allowsCopy(copy));
            if (side.allowsCopy(copy)) ++kept;
        }
        if (excluded == 2) ASSERT_TRUE(kept < copies.size());
        releaseTestBlock(ea, reader);
    }
    store->clear();
    ea.setCompressionMode(false);
}

// A theorem store block holds no equivalence class: after its installs every
// scope bucket of its classes and of its class view is empty, every deposit
// is registered with its own text, and the deposit canonicalization returns a
// store deposit unchanged. Registering an equality or creating a class in a
// store block asserts; GL_TEST_STORE_BLOCK_CLASS selects the invalid use
// (`equality`, `classes`), driven by
// .scripts/tests/test_native_owner_only_records_and_store_classes.py.
TEST(theorem_store, store_block_holds_no_equivalence_class) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> compacts{
        compactOf(ea, kAddCommutes), compactOf(ea, kMulCommutes), compactOf(ea, kAddZero) };
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(compacts[0]));
    store.install(ea.body, gl::StrSpan(compacts[1]));
    burst = 1;
    store.install(ea.body, gl::StrSpan(compacts[2]));
    // The store hands its block out read-only; this test writes it only in
    // its invalid uses, and the canonicalization reads it.
    gl::Memory& block = const_cast<gl::Memory&>(*store.storeBlock(ea.body));
    ASSERT_TRUE(block.theoremStoreBlock);
    for (int32_t id = 1; id <= block.equivalenceClassesMap.count(); ++id)
        ASSERT_EQ(block.equivalenceClassesMap.runLen(id), 0);
    for (int32_t id = 1; id <= block.canonicalEquivalenceClassesMap.count(); ++id)
        ASSERT_EQ(block.canonicalEquivalenceClassesMap.runLen(id), 0);

    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    for (const std::string& compact : compacts) {
        ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(compact)));
        gl::ScratchScope frame(strings);
        const gl::IntEncodedExpr row = gl::encodeExpression(gl::StrSpan(compact), gl::StrSpan("main", 4),
            block.nameMap);
        bool local = false;
        int levels[256] = { 0 };
        int32_t levelCount = 1;
        const gl::CanonicalForm form = ea.equalityPropagation.canonicalizeUnusedDeposit(row,
            gl::StrSpan(compact), gl::StrSpan("main", 4), block, local, levels, levelCount,
            gl::TransientOrigin{}, strings);
        ASSERT_FALSE(form.changed);
        ASSERT_TRUE(form.text.toStdString() == compact);
        ASSERT_EQ(levelCount, 1);
        ASSERT_FALSE(local);
    }

    const auto invalid = gl::tests::testEnvironment("GL_TEST_STORE_BLOCK_CLASS");
    if (invalid) {
        const int levels[1] = { 0 };
        if (*invalid == "equality") {
            ea.equivalenceProcessor.addEquality(gl::StrSpan("(=[a,b])", 8), block, true, levels, 1,
                gl::TransientOrigin{}, gl::StrSpan("main", 4));   // asserts
        } else {
            ASSERT_TRUE(*invalid == "classes");
            gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
            gl::DirtyState dirty = gl::DirtyState::Clean;
            gl::PagedVector<gl::IntEncodedExpr> newStatements(&genArena, &dirty);
            ea.equivalenceProcessor.updateEquivalenceClasses(block, gl::StrSpan("(=[a,b])", 8), levels, 1,
                gl::TransientOrigin{}, newStatements, gl::StrSpan("main", 4));   // asserts
        }
        ASSERT_TRUE(false);
    }
    store.clear();
}

// A composed unary rule whose text also arrives from the compressor source
// is marked shared-only unless the block installs the text independently as
// well; rebuilding the composed closure after another root is forgotten
// keeps that ownership: a shared-only rule gets no private copy owner.
TEST(theorem_store, unary_rebuild_preserves_shared_and_independent_ownership) {
    ASSERT_EQ(sizeof(gl::UnaryRuleInfo), size_t(24));
    StoreModeGuard guard(1);
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.allow_multiplication = false;
    ea.setCompressionMode(true);
    const std::string sharedRule = "(>[1,2,3](=[1,2])(>[](=[2,3])(in[1,3])))";
    const std::string ownRule = "(>[1,2,3](=[1,2])(>[](=[2,3])(in[3,1])))";
    const std::string otherRule = "(>[1,2](in[1,2])(in[2,1]))";
    auto source = ea.createCompressionTheoremStore();
    source->installCompressionPool({sharedRule, ownRule}, ea.hashRuleInstaller);
    const auto invalid = gl::tests::testEnvironment("GL_TEST_SHARED_UNARY_UNBOUND");
    const int levels[1]{0};
    const auto install = [&](gl::Memory& block, const std::string& rule, bool arrival) {
        gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t count = 0;
        gl::StrSpan head;
        ce::disintegrateImplicationSpans(gl::StrSpan(rule), head,
            [&](gl::StrSpan premise, const gl::StrSpan*, int32_t) { chain[count++] = premise; });
        gl::RuleIndexOp op;
        if (arrival) op.kind = gl::RuleIndexOp::Kind::Arrival;
        ea.hashRuleInstaller.addToHashMemory(chain, count, head, nullptr, 0, block,
            gl::JoinRuleStore::kPoolAll, levels, 1, gl::StrSpan(rule),
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber,
            false, ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(rule), gl::StrSpan("main", 4), op);
    };
    for (bool independent : {false, true}) {
        gl::Memory* reader = makeTestBlock(ea, "UnaryStoreRebuild");
        auto& unary = reader->lbMemory.unaryComposition;
        const int32_t ruleId = reader->ruleInterner.encode(sharedRule);
        const gl::RuleOwner owner = gl::packRuleOwner(ruleId, gl::NameMap::MAIN_ID);
        // A composed rule exists before the same text arrives as a shared input.
        unary.publishing = true;
        unary.publishingOwner = owner;
        install(*reader, sharedRule, false);
        unary.publishing = false;
        unary.generated.mint(owner);
        install(*reader, sharedRule, true);
        source->bindCompressionReader(*reader, gl::StrSpan(ownRule));
        if (independent) install(*reader, sharedRule, false);
        bool foundSupport = false;
        for (int32_t i = 0; i < unary.sourceInfo.size(); ++i) {
            const auto info = unary.sourceInfo[i];
            if (info.proof != ruleId) continue;
            foundSupport = true;
            ASSERT_TRUE((info.local & gl::UnaryRuleInfo::kLocal) != 0);
            ASSERT_EQ((info.local & gl::UnaryRuleInfo::kSharedOnly) != 0, !independent);
        }
        ASSERT_TRUE(foundSupport);
        // Losing another independent root rebuilds the composed closure.
        install(*reader, otherRule, false);
        ea.unaryMemory.forgetUnaryImplication(*reader, gl::StrSpan(otherRule), gl::StrSpan("main", 4));
        ASSERT_FALSE(unary.rebuild.empty());
        if (invalid && !independent) reader->theoremStore = nullptr;
        ea.unaryIntegrationProcessor.drainUnaryComposition(*reader, reader->sameIterationInternalMail);
        const bool privateCopy = ownerCountOf(*reader, owner) != 0;
        ASSERT_EQ(privateCopy, independent);
        ASSERT_TRUE(source->holdsRule(source->blockAt(0), gl::StrSpan(sharedRule)));
        bool retained = false;
        for (int32_t i = 0; i < unary.ruleInfo.size(); ++i) {
            const auto info = unary.ruleInfo[i];
            if (info.proof != ruleId) continue;
            retained = true;
            ASSERT_EQ((info.local & gl::UnaryRuleInfo::kSharedOnly) != 0, !independent);
        }
        ASSERT_TRUE(retained);
        releaseTestBlock(ea, reader);
    }
    source->clear();
    ea.setCompressionMode(false);
}

// Withdrawing arrived compacts rebuilds the source's active indexes from the
// surviving theorems in their original segments, gives the source a new
// identity and leaves its history, carriers, names and rule texts in place;
// readers lose withdrawn unary support and refresh their premise cores once,
// lazily; an empty withdrawal changes nothing, and a withdrawn compact that
// arrives again stays withdrawn.
TEST(theorem_store, withdrawal_preserves_history_and_original_segments) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard mode(1);
    const std::string a = compactOf(ea, kAddCommutes), b = compactOf(ea, kMulCommutes),
        c = compactOf(ea, kAddZero);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    ASSERT_FALSE(store.hasWithdrawals());
    ASSERT_FALSE(store.hasActiveRule(ea.body, gl::StrSpan(kMulCommutes)));
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);
    store.install(ea.body, gl::StrSpan(b));
    store.notePublicationTag(ea.body, gl::StrSpan(b), gl::OriginTag::broadcast);
    ++burst;
    store.install(ea.body, gl::StrSpan(c));
    store.notePublicationTag(ea.body, gl::StrSpan(c), gl::OriginTag::broadcast);
    const gl::Memory& source = store.blockAt(0);
    // The reference block shares the source's name and rule ids and absorbs
    // the theorems that survive the withdrawal of b, in their segments.
    gl::Memory* reference = makeTestBlock(ea, "RefillReference");
    for (gl::NameId id = 1; id <= source.nameMap.nameCount(); ++id)
        ASSERT_EQ(reference->nameMap.encode(source.nameMap.decodeView(id)), id);
    for (int32_t id = 1; id <= source.ruleInterner.internedCount(); ++id)
        ASSERT_EQ(reference->ruleInterner.encode(source.ruleInterner.decodeView(id)), id);
    absorbAsMail(ea, *reference, a);
    const int32_t firstChains = reference->overallHashMemory.originals.count();
    reference->joinRules.resetPool(gl::JoinRuleStore::kPoolMailed);
    absorbAsMail(ea, *reference, c);
    const auto history = blobsOf(source.exprOriginMap);
    const auto carriers = blobsOf(source.compactExpansions);
    const int unarySources = source.lbMemory.unaryComposition.sources.count();
    const int32_t names = source.nameMap.nameCount(), rules = source.ruleInterner.internedCount();
    const uint64_t identity = source.seminaiveIdentity;
    const std::vector<int64_t> sourceCopies = ownedCopiesOf(source);
    ASSERT_FALSE(sourceCopies.empty());
    const int64_t firstCopy = sourceCopies.front();
    const auto invalid = gl::tests::testEnvironment("GL_TEST_THEOREM_WITHDRAWAL");
    gl::Memory* early = makeTestBlock(ea, "RefillExistingUnaryReader");
    readStore(*early, store, ea.body, 0, 2);
    absorbAsMail(ea, *early, b);
    auto& unary = early->lbMemory.unaryComposition;
    if (invalid && *invalid == "premise_unbound") early->theoremStore = nullptr;
    if (invalid && *invalid == "premise_window") store.beginInstallWindow();
    store.refreshReaderPremisesAfterRefill(*early);
    ASSERT_EQ(early->theoremStorePremiseIdentity, source.seminaiveIdentity);
    ASSERT_TRUE(unary.ruleInfo.size() > 0);
    if (invalid && *invalid == "unary_index")
        (void)ea.unaryMemory.unaryRuleAvailable(*early, unary.ruleInfo.size() + 1);
    if (invalid && *invalid == "unary_unbound") early->theoremStore = nullptr;
    for (int32_t id = 1; id <= unary.ruleInfo.size(); ++id)
        ASSERT_TRUE(ea.unaryMemory.unaryRuleAvailable(*early, id));
    if (invalid && *invalid == "unknown")
        store.withdraw({"(implication999999[])"}, ea.hashRuleInstaller);
    if (invalid && *invalid == "lookup")
        (void)store.isWithdrawn(ea.body, gl::StrSpan("(implication999999[])"));
    if (invalid && *invalid == "window") store.beginInstallWindow();
    store.withdraw({b}, ea.hashRuleInstaller);
    ASSERT_TRUE(source.seminaiveIdentity != identity);
    assertSameRuleIndex(source, *reference, gl::JoinRuleStore::kPoolAll);
    assertSameRuleIndex(source, *reference, gl::JoinRuleStore::kPoolMailed);
    ASSERT_EQ(store.latestSegment(ea.body), 2);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(b)), 1);
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 1), firstChains);
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(b)));
    ASSERT_TRUE(store.isWithdrawn(ea.body, gl::StrSpan(b)));
    ASSERT_TRUE(source.nameMap.lookup(gl::StrSpan(b)) > 0);
    ASSERT_TRUE(store.hasWithdrawals());
    ASSERT_FALSE(store.hasActiveRule(ea.body, gl::StrSpan(kMulCommutes)));
    ASSERT_TRUE(store.hasActiveRule(ea.body, gl::StrSpan(kAddCommutes)));
    ASSERT_FALSE(store.hasActiveRule(ea.body, gl::StrSpan("unknown_copy")));
    for (int32_t id = 1; id <= unary.ruleInfo.size(); ++id)
        ASSERT_FALSE(ea.unaryMemory.unaryRuleAvailable(*early, id));
    // An independent local install with the same text reactivates its cached rule.
    const std::string independent = early->ruleInterner.decode(unary.ruleInfo[0].proof);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    {
        gl::ScratchScope frame(strings);
        gl::StrSpan chain[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS],
            remaining[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS], head;
        int32_t count = 0, remainingCount = 0;
        ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(independent), strings,
            chain, count, head, remaining, remainingCount);
        unary.pending.clear();
        unary.transferWalked = true;
        ea.hashRuleInstaller.addToHashMemory(chain, count, head, remaining, remainingCount,
            *early, gl::JoinRuleStore::kPoolAll, nullptr, 0, gl::StrSpan(independent),
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber,
            false, ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(independent), gl::StrSpan("main", 4));
    }
    ASSERT_TRUE(ea.unaryMemory.unaryRuleAvailable(*early, 1));
    ASSERT_FALSE(unary.pending.empty());
    ASSERT_FALSE(unary.transferWalked);
    ASSERT_FALSE(poolRuleData(early->overallHashMemory).empty());
    ASSERT_FALSE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    ASSERT_TRUE(store.holdsRule(ea.body, gl::StrSpan(kMulCommutes)));
    ASSERT_TRUE(blobsOf(source.exprOriginMap) == history);
    ASSERT_TRUE(blobsOf(source.compactExpansions) == carriers);
    ASSERT_EQ(source.lbMemory.unaryComposition.sources.count(), unarySources);
    ASSERT_EQ(source.nameMap.nameCount(), names);
    ASSERT_EQ(source.ruleInterner.internedCount(), rules);
    // A late reader records a withdrawn arrival without private indexes or unary support.
    gl::Memory* late = makeTestBlock(ea, "RefillLateReader");
    readStore(*late, store, ea.body, 0, 2);
    absorbAsMail(ea, *late, b);
    store.refreshReaderPremisesAfterRefill(*late);
    const auto premiseIdentity = late->theoremStorePremiseIdentity;
    const gl::NameId in3 = late->nameMap.lookup(gl::StrSpan("in3", 3));
    ASSERT_TRUE(in3 != 0 && gl::usedAsPremiseCore(*late, in3, 0));
    ASSERT_TRUE(poolRuleData(late->overallHashMemory).empty());
    ASSERT_EQ(late->lbMemory.unaryComposition.sources.count(), 0);
    ASSERT_TRUE(late->overallHashMemory.admissionMapIntegration.empty());
    ASSERT_TRUE(late->overallHashMemory.triggersForAdmissionSetIntegration.empty());
    ASSERT_TRUE(late->exprOriginMap.count() > 0);
    ASSERT_TRUE(late->expandedImplications.count() > 0);
    ASSERT_EQ(late->compactExpansions.recordAt(1, 0).kind, gl::RuleInstallKind::StoreArrival);
    store.withdraw({c}, ea.hashRuleInstaller);
    ASSERT_TRUE(poolRuleData(source.joinRules, gl::JoinRuleStore::kPoolMailed).empty());
    ASSERT_TRUE(poolOwnershipOf(source.joinRules, gl::JoinRuleStore::kPoolMailed).empty());
    ASSERT_EQ(store.latestSegment(ea.body), 2);
    store.withdraw({a}, ea.hashRuleInstaller);
    ASSERT_TRUE(poolRuleData(source.overallHashMemory).empty());
    ASSERT_TRUE(poolOwnershipOf(source.overallHashMemory).empty());
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 1), 0);
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 2), 0);
    ASSERT_TRUE(late->theoremStorePremiseIdentity == premiseIdentity);
    ASSERT_TRUE(late->theoremStorePremiseIdentity != source.seminaiveIdentity);
    ASSERT_TRUE(gl::usedAsPremiseCore(*late, in3, 0));
    const auto lateHistory = blobsOf(late->exprOriginMap);
    store.refreshReaderPremisesAfterRefill(*late);
    ASSERT_FALSE(gl::usedAsPremiseCore(*late, in3, 0));
    ASSERT_EQ(late->theoremStorePremiseIdentity, source.seminaiveIdentity);
    store.refreshReaderPremisesAfterRefill(*early);
    ASSERT_TRUE(gl::usedAsPremiseCore(*early,
        early->nameMap.lookup(gl::StrSpan("in3", 3)), 0));
    store.refreshReaderPremisesAfterRefill(*late);
    ASSERT_TRUE(blobsOf(late->exprOriginMap) == lateHistory);
    ASSERT_TRUE(store.holdsRule(ea.body, gl::StrSpan(kAddCommutes)));
    const uint64_t emptyIdentity = source.seminaiveIdentity;
    store.withdraw({}, ea.hashRuleInstaller);
    ASSERT_EQ(source.seminaiveIdentity, emptyIdentity);
    store.install(ea.body, gl::StrSpan(a));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);
    ASSERT_TRUE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    ASSERT_TRUE(poolRuleData(source.overallHashMemory).empty());
    ASSERT_EQ(ownerCountOf(source, firstCopy), 0);
    ASSERT_TRUE(source.nameMap.lookup(gl::StrSpan(b)) > 0);
    const std::string later = compactOf(ea,
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(in3[2,7,7,4])))");
    ++burst;
    store.install(ea.body, gl::StrSpan(later));
    store.notePublicationTag(ea.body, gl::StrSpan(later), gl::OriginTag::broadcast);
    ASSERT_EQ(store.latestSegment(ea.body), 3);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(later)), 3);
    ASSERT_FALSE(store.isWithdrawn(ea.body, gl::StrSpan(later)));
    ASSERT_FALSE(poolRuleData(source.overallHashMemory).empty());
    ASSERT_EQ(store.chainEndOfSegment(ea.body, 2), 0);
    store.withdraw({later}, ea.hashRuleInstaller);
    ASSERT_TRUE(poolRuleData(source.overallHashMemory).empty());
    ASSERT_EQ(store.latestSegment(ea.body), 3);
    store.clear();
    ASSERT_FALSE(store.hasWithdrawals());
    releaseTestBlock(ea, early);
    releaseTestBlock(ea, late);
    releaseTestBlock(ea, reference);
}

// Retiring a compressor input is remembered before its publication; a
// compact is withdrawn only once every spelling that published it is
// retired, on every stream that holds it, and a retired input that arrives
// later arrives withdrawn in its own segment; teardown forgets the
// retirements without compiling or allocating anything.
TEST(theorem_store, retired_inputs_wait_for_their_original_publication) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard mode(1);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    const auto definitionsBefore = ea.definitions.entries().size();
    const int64_t mainBefore = gl::staticMemory().blocksInUse();
    ASSERT_FALSE(store.inputRetired(gl::StrSpan(kAddZero)));
    store.retireInputs({kAddZero}, ea.hashRuleInstaller);
    ASSERT_TRUE(store.inputRetired(gl::StrSpan(kAddZero)));
    ASSERT_FALSE(store.inputRetired(gl::StrSpan(kAddCommutes)));
    ASSERT_EQ(ea.definitions.entries().size(), definitionsBefore);
    ASSERT_EQ(gl::staticMemory().blocksInUse(), mainBefore);
    ASSERT_EQ(store.streamCount(), 0);
    ASSERT_EQ(store.latestSegment(ea.body), 0);
    const std::string alias =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[10,11,12](in3[10,11,12,4])(in3[11,10,12,4])))";
    const std::string a = compactOf(ea, kAddCommutes), same = compactOf(ea, alias);
    ASSERT_EQ(a, same);
    const auto invalid = gl::tests::testEnvironment("GL_TEST_INPUT_RETIREMENT");
    if (invalid && *invalid == "window") {
        store.beginInstallWindow();
        store.retireInputs({kAddCommutes}, ea.hashRuleInstaller);
    }
    if (invalid && *invalid == "untracked")
        store.install(ea.body, gl::StrSpan(a));
    gl::Memory* second = makeTestBlock(ea, "RetiredInputSecondStream");
    store.beginInstallWindow();
    store.install(ea.body, gl::StrSpan(a), gl::StrSpan(kAddCommutes));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);
    store.install(ea.body, gl::StrSpan(same), gl::StrSpan(alias));
    store.notePublicationTag(ea.body, gl::StrSpan(same), gl::OriginTag::broadcast);
    store.install(*second, gl::StrSpan(a), gl::StrSpan(kAddCommutes));
    store.notePublicationTag(*second, gl::StrSpan(a), gl::OriginTag::broadcast);
    store.endInstallWindow();
    ASSERT_EQ(store.theoremCount(ea.body), 1);
    ASSERT_FALSE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    store.retireInputs({kAddCommutes}, ea.hashRuleInstaller);
    ASSERT_FALSE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    ASSERT_FALSE(store.isWithdrawn(*second, gl::StrSpan(a)));
    store.retireInputs({alias}, ea.hashRuleInstaller);
    ASSERT_TRUE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    ASSERT_TRUE(store.isWithdrawn(*second, gl::StrSpan(a)));
    ++burst;
    const std::string zero = compactOf(ea, kAddZero), b = compactOf(ea, kMulCommutes);
    store.beginInstallWindow();
    store.install(ea.body, gl::StrSpan(zero), gl::StrSpan(kAddZero));
    store.notePublicationTag(ea.body, gl::StrSpan(zero), gl::OriginTag::broadcast);
    store.install(ea.body, gl::StrSpan(b), gl::StrSpan(kMulCommutes));
    store.notePublicationTag(ea.body, gl::StrSpan(b), gl::OriginTag::broadcast);
    store.endInstallWindow();
    ASSERT_EQ(store.latestSegment(ea.body), 2);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(zero)), 2);
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(b)), 2);
    ASSERT_TRUE(store.holds(ea.body, gl::StrSpan(zero)));
    ASSERT_TRUE(store.isWithdrawn(ea.body, gl::StrSpan(zero)));
    ASSERT_FALSE(store.isWithdrawn(ea.body, gl::StrSpan(b)));
    ASSERT_TRUE(store.hasActiveRule(ea.body, gl::StrSpan(kMulCommutes)));
    ASSERT_FALSE(store.hasActiveRule(ea.body, gl::StrSpan(kAddZero)));
    gl::Memory* late = makeTestBlock(ea, "RetiredInputLateReader");
    readStore(*late, store, ea.body, 0, 2);
    absorbAsMail(ea, *late, zero);
    ASSERT_EQ(late->lbMemory.unaryComposition.sources.count(), 0);
    ASSERT_TRUE(poolRuleData(late->overallHashMemory).empty());
    ASSERT_TRUE(late->exprOriginMap.count() > 0);
    store.install(ea.body, gl::StrSpan(a), gl::StrSpan(alias));
    store.notePublicationTag(ea.body, gl::StrSpan(a), gl::OriginTag::broadcast);
    ASSERT_TRUE(store.isWithdrawn(ea.body, gl::StrSpan(a)));
    ASSERT_EQ(store.segmentOf(ea.body, gl::StrSpan(a)), 1);
    store.retireInputs({kMulCommutes}, ea.hashRuleInstaller);
    ASSERT_TRUE(poolRuleData(store.blockAt(0).overallHashMemory).empty());
    store.clear();
    ASSERT_FALSE(store.inputRetired(gl::StrSpan(kAddZero)));
    store.retireInputs({}, ea.hashRuleInstaller);
    store.clear();
    releaseTestBlock(ea, late);
    releaseTestBlock(ea, second);
}

// The prover reports an input as compressed out exactly when its own theorem
// store has retired that spelling; retiring the only spelling that published
// a compact withdraws the compact, and teardown forgets the retirement.
TEST(theorem_store, prover_reports_inputs_its_store_retired) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    StoreModeGuard mode(1);
    const std::string compact = compactOf(ea, kAddCommutes);
    ea.theoremStore.install(ea.body, gl::StrSpan(compact), gl::StrSpan(kAddCommutes));
    ASSERT_TRUE(ea.theoremStore.holds(ea.body, gl::StrSpan(compact)));
    ASSERT_FALSE(ea.inputWasCompressedOut(kAddCommutes));
    ASSERT_FALSE(ea.theoremStore.isWithdrawn(ea.body, gl::StrSpan(compact)));
    ea.theoremStore.retireInputs({kAddCommutes}, ea.hashRuleInstaller);
    ASSERT_TRUE(ea.inputWasCompressedOut(kAddCommutes));
    ASSERT_FALSE(ea.inputWasCompressedOut(kMulCommutes));
    ASSERT_TRUE(ea.theoremStore.isWithdrawn(ea.body, gl::StrSpan(compact)));
    ea.theoremStore.clear();
    ASSERT_FALSE(ea.inputWasCompressedOut(kAddCommutes));
}














