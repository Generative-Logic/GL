/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file test_two_target_install.cpp
/// @brief Differential test of the multi-pool rule install: one
///        `addToHashMemory` build writing several pools (the pool of all
///        rules and the mailed pool, the incubator's status-3 form; the pool
///        of all rules and the local pair) produces the same bytes in every
///        rule-index map and every pool as sequential single-pool installs
///        (D-333, idea D).

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "../prover.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "premise_pattern_fixture.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace {

    // A key's bytes: a byte-string key by length + bytes, a scalar key (the
    // admission map's int64) by its raw bytes.
    void putKey(std::vector<char>& out, const gl::StrSpan& k) {
        const int32_t len = k.len;
        const char* lp = reinterpret_cast<const char*>(&len);
        out.insert(out.end(), lp, lp + 4);
        out.insert(out.end(), k.ptr, k.ptr + k.len);
    }
    template <class Scalar>
    void putKey(std::vector<char>& out, const Scalar& k) {
        const char* p = reinterpret_cast<const char*>(&k);
        out.insert(out.end(), p, p + sizeof(Scalar));
    }

    // Byte image of a typed cold blob map's inner map: the key count, every
    // key in id order, every run's blobs. Equal images = identical.
    template <class Typed>
    std::vector<char> imageOf(const Typed& typed) {
        const auto& m = typed.inner();
        std::vector<char> out;
        const auto put32 = [&](int32_t v) {
            const char* p = reinterpret_cast<const char*>(&v);
            out.insert(out.end(), p, p + 4);
        };
        put32(m.count());
        for (int32_t id = 1; id <= m.count(); ++id) {
            putKey(out, m.keyAt(id));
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

    // The overall memory's chains and admission map, in a fixed order.
    std::vector<std::vector<char>> imagesOf(const gl::HashMemory& hm) {
        std::vector<std::vector<char>> v;
        v.push_back(imageOf(((hm).originals)));
        v.push_back(imageOf(((hm).admissionMap)));
        return v;
    }

    // Byte image of the join records in one pool of a block's store, in
    // record order: each record's owner, rule owner and whether that rule
    // owns the copy in the pool, scope, premise and variable counts, premise
    // atoms and rule data. Equal images = the pool holds the same rules,
    // owned by the same rules, in the same order, wherever their records sit
    // in the store.
    std::vector<char> poolImage(const gl::JoinRuleStore& store, int32_t pool) {
        std::vector<char> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, pool)) continue;
            putKey(out, r.owner);
            putKey(out, r.ruleOwner);
            putKey(out, store.ownedIn(r, pool));
            putKey(out, r.validityId);
            putKey(out, r.premiseCount);
            putKey(out, r.variableCount);
            std::vector<gl::JoinAtom> atoms(static_cast<std::size_t>(r.premiseCount));
            store.copyPremises(r, atoms.data());
            const char* ap = reinterpret_cast<const char*>(atoms.data());
            out.insert(out.end(), ap, ap + atoms.size() * sizeof(gl::JoinAtom));
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            out.insert(out.end(), data.begin(), data.end());
        }
        return out;
    }

    // How many join records of a store a rule owns in a pool.
    int32_t ownedRecordCount(const gl::JoinRuleStore& store, int32_t pool) {
        int32_t n = 0;
        for (int32_t i = 0; i < store.rules.size(); ++i)
            if (store.ownedIn(store.rules[i], pool)) ++n;
        return n;
    }

    // A two-premise rule with a u_ argument: its chain, admission variants
    // and join records (with their copy ownership) all get records.
    struct Rule {
        std::string chain0 = "(in3[1,2,3,u_4])";
        std::string chain1 = "(=[2,3])";
        std::string head = "(=[1,3])";
        std::string impl = "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))";
    };

    void install(gl::tests::ProverFixture& ea, const Rule& r, int32_t pools) {
        const int lv[1] = { 0 };
        const gl::StrSpan chainRun[2] = { gl::StrSpan(r.chain0), gl::StrSpan(r.chain1) };
        ea.hashRuleInstaller.addToHashMemory(chainRun, 2, gl::StrSpan(r.head), nullptr, 0,
            ea.body, pools, lv, 1, gl::StrSpan(r.impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            true, gl::StrSpan(r.impl), gl::StrSpan("main", 4), gl::RuleIndexOp{},
            false, false, true);
    }

} // namespace

// A local install's one build into the pool of all rules, the local and the
// new local pool (D-653) leaves the overall
// memory's rule-index map and admission map, every premise-pattern index and
// every pool byte-identical to three sequential single-pool installs.
TEST(two_target_install, one_build_matches_three_sequential_local_installs) {
    const Rule r;
    using S = gl::JoinRuleStore;

    gl::tests::ProverFixture one(std::string("IncubatorGauss3"));
    install(one, r, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);

    gl::tests::ProverFixture three(std::string("IncubatorGauss3"));
    install(three, r, S::kPoolAll);
    install(three, r, S::kPoolLocal);
    install(three, r, S::kPoolNewLocal);

    ASSERT_FALSE(poolImage(one.body.joinRules, S::kPoolNewLocal).empty());
    const auto a = imagesOf(one.body.overallHashMemory);
    const auto b = imagesOf(three.body.overallHashMemory);
    ASSERT_EQ(static_cast<int>(a.size()), 2);
    for (std::size_t i = 0; i < a.size(); ++i) ASSERT_TRUE(a[i] == b[i]);
    const int32_t pools[3] = { S::kPoolAll, S::kPoolLocal, S::kPoolNewLocal };
    for (const int32_t pool : pools) {
        ASSERT_TRUE(one.body.lbMemory.premisePatternsOfPool(pool).count() > 0);
        ASSERT_TRUE(imageOf(one.body.lbMemory.premisePatternsOfPool(pool))
            == imageOf(three.body.lbMemory.premisePatternsOfPool(pool)));
        ASSERT_TRUE(poolImage(one.body.joinRules, pool) == poolImage(three.body.joinRules, pool));
    }
    ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
}

TEST(two_target_install, one_build_matches_two_sequential_installs) {
    const Rule r;
    using S = gl::JoinRuleStore;

    gl::tests::ProverFixture one(std::string("IncubatorGauss3"));
    install(one, r, S::kPoolAll | S::kPoolMailed);

    gl::tests::ProverFixture two(std::string("IncubatorGauss3"));
    install(two, r, S::kPoolAll);
    install(two, r, S::kPoolMailed);

    // Something was installed on both sides.
    const std::vector<char> oneOverallPool = poolImage(one.body.joinRules, S::kPoolAll);
    ASSERT_FALSE(oneOverallPool.empty());
    ASSERT_TRUE(ownedRecordCount(one.body.joinRules, S::kPoolMailed) > 0);

    const auto oneOverall = imagesOf(((one.body).overallHashMemory));
    const auto twoOverall = imagesOf(((two.body).overallHashMemory));
    ASSERT_EQ(static_cast<int>(oneOverall.size()), 2);
    for (std::size_t i = 0; i < oneOverall.size(); ++i)
        ASSERT_TRUE(oneOverall[i] == twoOverall[i]);
    ASSERT_TRUE(imageOf(one.body.overallHashMemory.premisePatterns)
        == imageOf(two.body.overallHashMemory.premisePatterns));
    // Each pool of the block's join store holds the same rules after the one
    // build and after the two installs; the mailed pool holds the rules the
    // pool of all rules holds.
    const std::vector<char> oneMailedPool = poolImage(one.body.joinRules, S::kPoolMailed);
    ASSERT_TRUE(oneOverallPool == poolImage(two.body.joinRules, S::kPoolAll));
    ASSERT_TRUE(oneMailedPool == poolImage(two.body.joinRules, S::kPoolMailed));
    ASSERT_TRUE(oneMailedPool == oneOverallPool);
    // The mailed pool received the build's copy ownership (its image,
    // ownership included, equals the overall pool's above) and keeps no
    // premise patterns: the local indexes stay empty, the overall memory
    // holds the chains and premise patterns.
    ASSERT_EQ(one.body.lbMemory.localPremisePatterns.count(), 0);
    ASSERT_EQ(one.body.lbMemory.localDeltaPremisePatterns.count(), 0);
    ASSERT_TRUE(((((one.body).overallHashMemory)).originals).count() > 0);
    ASSERT_TRUE(((((one.body).overallHashMemory)).premisePatterns).count() > 0);

    // Both installs closed their windows: nothing staged on the seam.
    ASSERT_TRUE(gl::ruleStagings().slotIsEmpty(gl::HashRuleIndex::currentGenSlot()));
}

// A removal from the mailed pool finds the rule through its copies' join
// records and leaves no copy ownership or join record of the pool behind;
// the pool of all rules keeps the rule and no index is flagged.
TEST(two_target_install, mailed_pool_removal) {
    const Rule r;
    using S = gl::JoinRuleStore;
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    // Install from the rule's own decomposition, the one the removal uses,
    // as one build into the pool of all rules and the mailed pool.
    {
        gl::ScratchArena& kvArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope kvScope(kvArena);
        gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t chainRunN = 0;
        gl::StrSpan headSpan;
        gl::StrSpan remKeyRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        int32_t remKeyRunN = 0;
        ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(r.impl), kvArena,
            chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
        const int lv[1] = { 0 };
        ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
            ea.body, S::kPoolAll | S::kPoolMailed, lv, 1, gl::StrSpan(r.impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(r.impl), gl::StrSpan("main", 4), gl::RuleIndexOp{});
    }
    ASSERT_TRUE(ownedRecordCount(ea.body.joinRules, S::kPoolMailed) > 0);
    ASSERT_FALSE(poolImage(ea.body.joinRules, S::kPoolMailed).empty());
    const std::vector<char> overallChains = imageOf(ea.body.overallHashMemory.originals);
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
    gl::LbArena sets(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &d);
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(ea.body, S::kPoolMailed,
        gl::StrSpan(r.impl), gl::StrSpan("main", 4), visited));
    // A removal from the mailed pool flags no premise-pattern index.
    ASSERT_FALSE(ea.body.overallHashMemory.ownerlessPending);
    ASSERT_FALSE(ea.body.lbMemory.localPremisePatternsOwnerlessPending);
    ASSERT_FALSE(ea.body.lbMemory.localDeltaPremisePatternsOwnerlessPending);
    gl::HashRuleInstaller::finishRuleRemovals(ea.body, gArena);
    ASSERT_EQ(ownedRecordCount(ea.body.joinRules, S::kPoolMailed), 0);
    ASSERT_TRUE(poolImage(ea.body.joinRules, S::kPoolMailed).empty());
    // The pool of all rules keeps the rule, its chains untouched.
    ASSERT_TRUE(imageOf(ea.body.overallHashMemory.originals) == overallChains);
    ASSERT_TRUE(ownedRecordCount(ea.body.joinRules, S::kPoolAll) > 0);
    ASSERT_FALSE(poolImage(ea.body.joinRules, S::kPoolAll).empty());
}
