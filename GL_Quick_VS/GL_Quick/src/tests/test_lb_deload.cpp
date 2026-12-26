/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the LB deload machinery (`memory_infra/lb_deload.*`)
///        and the `LbMemory` aggregate it serializes.
///
/// @details
/// Pins the file format's determinism contracts: round-trip losslessness,
/// double-dump byte identity, canonical bytes after page-fragmenting
/// churn (the "straightening" property), multi-file splitting, the deload
/// ordinal (injective names, lifetime stability), registry ordering, and
/// the purge. Test files land under
/// `.debug/test_deload_*` directories (gitignored, recreated per run).

#include <cstddef>
#include <utility>
#include "test_harness.hpp"

#include "../memory_infra/lb_deload.hpp"
#include "../memory.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

    const gl::StaticMemoryConfig kDeloadTestCfg{ 1 << 20, 1 << 18 };

    /// Patterned statement row; value-initialized first so the arrays
    /// beyond the written slots are deterministic zero (IntEncodedExpr has
    /// no padding holes: 8 + 5*MAX_ARITY int16 fields).
    gl::IntEncodedExpr makeExpr(gl::NameId seed) {
        gl::IntEncodedExpr e{};
        e.nameId = seed;
        e.negation = static_cast<gl::NameId>(seed & 1);
        e.arity = 3;
        e.maxIteration = -1;
        e.originalId = static_cast<gl::NameId>(seed + 1);
        e.validityId = 1;
        e.isHypo = 0;
        e.isAnchor = 0;
        for (gl::NameId k = 0; k < gl::ExecutionParameters::MAX_ARITY; ++k) {
            e.argId[k] = static_cast<gl::NameId>(seed + k);
            e.argUnchangeable[k] = static_cast<int8_t>(k & 1);
            e.argIteration[k] = -1;
            e.argLevPlus1[k] = 0;
            e.argFullId[k] = static_cast<gl::NameId>(seed - k);
        }
        return e;
    }

    bool sameExpr(const gl::IntEncodedExpr& a, const gl::IntEncodedExpr& b) {
        return std::memcmp(&a, &b, sizeof(gl::IntEncodedExpr)) == 0;
    }

    std::vector<char> readFileBytes(const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
    }

    std::filesystem::path freshDir(const std::string& name) {
        const std::filesystem::path dir =
            std::filesystem::path(".debug") / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        return dir;
    }

}

TEST(static_memory, int_stmt_view_wraps_paged_vector) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbArena lb(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> source(&lb, &dirty);
    for (gl::NameId i = 0; i < 5; ++i) source.push_back(makeExpr(i));
    const gl::IntStmtView view(source);
    ASSERT_EQ(view.size(), 5);
    ASSERT_FALSE(view.empty());
    for (int32_t i = 0; i < view.size(); ++i)
        ASSERT_TRUE(sameExpr(view[i], source[i]));
    // Element pointers alias the viewed storage (the pointer-array
    // plumbing in the request generators relies on this).
    ASSERT_EQ(&view[0], &source[0]);
    const gl::IntStmtView emptyView;
    ASSERT_EQ(emptyView.size(), 0);
    ASSERT_TRUE(emptyView.empty());
}

TEST(lb_deload, file_name_shape) {
    // Base part: lb<ordinal>_<part>_of_<N>.bin (pure ordinal — no chain
    // prefix, no hash; the ordinal is the file's injective identity).
    ASSERT_EQ(gl::lbdeload::deloadFileName(7, 0, 2, 3),
              std::string("lb7_2_of_3.bin"));
    // Tail sets carry a t<k>_ component so they never collide with the
    // base image or each other.
    ASSERT_EQ(gl::lbdeload::deloadFileName(7, 4, 1, 1),
              std::string("lb7_t4_1_of_1.bin"));
}

TEST(lb_deload, or_sources_pending_events_and_discharge_roundtrip) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager);
    const gl::OrImplicationLeaf leaves[] = {{12, 13}, {4, 5}};
    const int levels[] = {3, 8};
    const int64_t key = gl::packInt32Pair(101, 7);
    ASSERT_TRUE(((source).orImplications).insert(key, 102, leaves, 2, levels, 2, true));
    ((source).orImplications).pendingFacts.push_back(gl::packInt32Pair(13, 1));
    ((source).orImplications).pendingClasses.push_back(gl::packInt32Pair(42, 7));
    const int64_t cacheKey = gl::packInt32Pair(13, 7);
    ((source).orImplicationMatches).publishCache(cacheKey, gl::OrCanonicalCache{13, 51, 0}, [](auto&&) {});
    ((source).orImplicationMatches).bindView(gl::OrViewIdentity::sourceLeaf(key, 7, 0), cacheKey, 101);
    ((source).orImplicationMatches).built = true;
    source.existenceLookups.algebraSources.postings.insert(cacheKey, key);
    source.existenceLookups.algebraSources.built = true;
    const std::filesystem::path dir = freshDir("test_deload_or_sources");
    const std::string chain = "or-source-storage";
    const auto files = gl::lbdeload::dumpLbMemory(
        source, chain, 0, dir, 1 << 18);
    gl::LbMemory restored(&manager);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    const gl::OrImplicationSource row = *((restored).orImplications).find(key);
    ASSERT_EQ(row.canonicalId, 102);
    ASSERT_EQ(row.leafCount, 2);
    ASSERT_EQ(((restored).orImplications).leaves[row.leafStart].literalId, 12);
    ASSERT_EQ(((restored).orImplications).leaves[row.leafStart + 1].complementId, 5);
    ASSERT_EQ(((restored).orImplications).levels[row.levelStart + 1], 8);
    ASSERT_EQ(((restored).orImplications).pendingSources[0], key);
    ASSERT_EQ(((restored).orImplications).pendingFacts[0], gl::packInt32Pair(13, 1));
    ASSERT_EQ(((restored).orImplications).pendingClasses[0], gl::packInt32Pair(42, 7));
    ASSERT_EQ(((restored).orImplicationMatches).liveBytes(), int64_t{0});
    ASSERT_FALSE(((restored).orImplicationMatches).built);
    ASSERT_FALSE(restored.existenceLookups.algebraSources.built);
    ASSERT_EQ(restored.existenceLookups.liveBytes(), int64_t{0});
    restored.existenceLookups.algebraSources.postings.insert(cacheKey, key);
    restored.existenceLookups.algebraSources.built = true;
    ((restored).orImplicationMatches).publishCache(cacheKey, gl::OrCanonicalCache{13, 51, 0}, [](auto&&) {});
    ((restored).orImplicationMatches).bindView(gl::OrViewIdentity::sourceLeaf(key, 7, 0), cacheKey, 101);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(((restored).orImplications).find(key) == nullptr);
    ASSERT_EQ(((restored).orImplications).liveBytes(), int64_t{0});
    ASSERT_EQ(((restored).orImplicationMatches).liveBytes(), int64_t{0});
    ASSERT_EQ(restored.existenceLookups.liveBytes(), int64_t{0});
}

TEST(lb_deload, file_name_carries_ordinal_not_hash) {
    // Two distinct ordinals yield distinct names — injective by
    // construction (the whole point of replacing the chain hash).
    const std::string a = gl::lbdeload::deloadFileName(5, 0, 1, 1);
    const std::string b = gl::lbdeload::deloadFileName(6, 0, 1, 1);
    ASSERT_EQ(a, std::string("lb5_1_of_1.bin"));
    ASSERT_NE(a, b);
    ASSERT_TRUE(a.find("lb5_") == 0);
}

TEST(lb_deload, unary_composition_preserves_roots_pending_work_and_receipts) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{32 << 20,1 << 18});
    gl::LbMemory source(&manager);
    auto& state=source.unaryComposition;
    const int32_t sourceKey[]={13,13,1,2,3,5};
    const int32_t ruleKey[]={11,12,1,2,3,5};
    const auto bytes=[](const int32_t* key){return gl::StrSpan(reinterpret_cast<const char*>(key),24);};
    state.sources.mint(bytes(sourceKey));state.sourceInfo.push_back({11,12,13,1,1,2});state.sourceActive.push_back(1);
    state.rules.mint(bytes(ruleKey));state.ruleInfo.push_back({11,12,13,1,1,2});state.pending.push_back(1);
    state.generated.mint(gl::packInt32Pair(13,1));
    state.heads.insertSorted(gl::packInt32Pair(21,2),1);
    state.premises.insertSorted(gl::packInt32Pair(22,2),1);
    char receipt[12];const int64_t demand=gl::packInt32Pair(31,1);const int32_t rule=1;
    std::memcpy(receipt,&demand,8);std::memcpy(receipt+8,&rule,4);
    state.admissionTransfers.mint(gl::StrSpan(receipt,12));
    state.consumerDemands.insertSorted(rule,demand);
    state.observedDemands.mint(demand);
    const int64_t goal=gl::packInt32Pair(41,1);
    state.consumerGoals.insertSorted(rule,goal);
    state.observedGoals.mint(goal);
    state.rebuild.push_back(1);
    const auto directory=freshDir("test_deload_unary_composition");
    const auto files=gl::lbdeload::dumpLbMemory(source,"unary-composition",0,directory,1<<18);
    gl::LbMemory restored(&manager);
    gl::lbdeload::loadLbMemory(restored,"unary-composition",files,directory);
    const auto& copy=restored.unaryComposition;
    ASSERT_EQ(copy.sources.lookup(bytes(sourceKey)),1);
    ASSERT_EQ(copy.sourceActive[0],uint8_t(1));
    ASSERT_EQ(copy.rules.lookup(bytes(ruleKey)),1);
    ASSERT_EQ(copy.ruleInfo[0].proof,13);
    ASSERT_EQ(copy.ruleInfo[0].premiseCount,2);
    ASSERT_EQ(copy.sourceInfo[0].premiseCount,2);
    ASSERT_EQ(copy.pending[0],1);
    ASSERT_EQ(copy.generated.count(),1);
    ASSERT_EQ(copy.heads.valueAt(copy.heads.lookup(gl::packInt32Pair(21,2)),0),1);
    ASSERT_EQ(copy.premises.valueAt(copy.premises.lookup(gl::packInt32Pair(22,2)),0),1);
    ASSERT_EQ(copy.admissionTransfers.lookup(gl::StrSpan(receipt,12)),1);
    ASSERT_EQ(copy.consumerDemands.valueAt(copy.consumerDemands.lookup(rule),0),demand);
    ASSERT_EQ(copy.observedDemands.lookup(demand),1);
    ASSERT_EQ(copy.consumerGoals.valueAt(copy.consumerGoals.lookup(rule),0),goal);
    ASSERT_EQ(copy.observedGoals.lookup(goal),1);
    ASSERT_EQ(copy.rebuild[0],uint8_t(1));
    ASSERT_TRUE(copy.liveBytes()>0);
    restored.clearDischargeableContainers();
    ASSERT_EQ(copy.liveBytes(),int64_t(0));
}

TEST(lb_deload, or_equality_support_retains_exact_sources_equalities_and_levels) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{32 << 20, 1 << 18});
    gl::LbMemory source(&manager);
    const gl::StatementKey target{11, 3};
    const int64_t fact = gl::packStatementKey(12, 3);
    const int64_t equality = gl::packStatementKey(13, 3);
    source.orSupportFacts.upsert(target, fact);
    source.orSupportEqualities.insertSorted(target, equality);
    source.closedOrGoalLevels.insertSorted(target, 5);
    const auto directory = freshDir("test_or_equality_support_deload");
    const auto files = gl::lbdeload::dumpLbMemory(source, "or-equality", 0, directory, 1 << 18);
    gl::LbMemory restored(&manager);
    gl::lbdeload::loadLbMemory(restored, "or-equality", files, directory);
    ASSERT_EQ(*restored.orSupportFacts.find(target), fact);
    ASSERT_EQ(restored.orSupportEqualities.valueAt(restored.orSupportEqualities.lookup(target), 0), equality);
    ASSERT_EQ(restored.closedOrGoalLevels.valueAt(restored.closedOrGoalLevels.lookup(target), 0), 5);
    restored.clearDischargeableContainers();
    ASSERT_EQ(restored.orSupportFacts.count(), 0);
    ASSERT_EQ(restored.orSupportEqualities.count(), 0);
}

TEST(lb_deload, memory_deload_reload_preserves_the_premise_patterns_and_every_pool) {
    // Regression for the hc-branch 182-check drop: the per-burst rule state
    // (the new local premise patterns, the new local and the mailed pool) rides
    // the cold arena and must survive an LB's deload/reload round-trip exactly
    // like the persistent state (the overall memory, the local premise
    // patterns, the pools of all rules and of the local rules). An evicted
    // LB's next-iteration Batch 5 reads the prior cycle's new local rules, so a
    // lossy reload here silently drops firings. Memory-level path
    // (deloadStaticContainers / ensureLoaded); the overall HashMemory and the
    // local and new local premise patterns are LbMemory members,
    // dumped/reloaded through lbMemory.visitContainers (D-147).
    const std::filesystem::path dir = freshDir("test_deload_hashmem_all_four");
    gl::Memory m;
    m.setExprKey("(test_deload_hashmem_lb)");
    for (gl::NameId i = 0; i < 8; ++i) ((m).intEncodedStatements).push_back(makeExpr(i));
    // Each premise-pattern index holds one run, its own owner on one key.
    const gl::IdVecKey patternKey{ { 7, 9 } };
    gl::PremisePatternMap* const indexes[3] = { &((m).overallHashMemory).premisePatterns,
                                                &((m).lbMemory).localPremisePatterns,
                                                &((m).lbMemory).localDeltaPremisePatterns };
    for (int32_t k = 0; k < 3; ++k) {
        (*(indexes[k])).assignRun(
            patternKey, std::vector<gl::RuleOwnerRec>{ { gl::packRuleOwner(10 + k, 1) } });
        ASSERT_EQ((*(indexes[k])).count(), 1);
    }
    // The block's rule records: one rule in the pool of all rules, the local
    // and the new local pool, one in the mailed pool, and one taken out of
    // every pool whose rule still owns its copy.
    {
        gl::JoinAtom premise{};
        premise.nameId = 5;
        premise.arity = 2;
        premise.variable[0] = 0;
        premise.variable[1] = 1;
        const char ruleData[2] = { 'r', 's' };
        ((m).joinRules).append(&premise, 1, 2, ruleData, 2, gl::packRuleOwner(3, 1),
            gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal
                | gl::JoinRuleStore::kPoolNewLocal, gl::packRuleOwner(5, 1));
        ((m).joinRules).append(&premise, 1, 2, ruleData, 2, gl::packRuleOwner(4, 1),
            gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolMailed, gl::packRuleOwner(6, 1));
        // A rule out of every pool: kill clears its pool bits, its rule
        // keeps owning the copy.
        ((m).joinRules).append(&premise, 1, 2, ruleData, 2, gl::packRuleOwner(7, 1),
            gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal
                | gl::JoinRuleStore::kPoolNewLocal, gl::packRuleOwner(8, 1));
        ASSERT_EQ(((m).joinRules).kill(gl::packRuleOwner(7, 1), gl::JoinRuleStore::kPoolAll
            | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal), 1);
        ASSERT_EQ(((m).joinRules).rules.size(), 3);
        ASSERT_EQ(((m).joinRules).atoms.size(), 3);
    }
    // admissionMapOrdis2 rides the appended band tags (base+63..66): one
    // demand record must survive the same round-trip.
    ((((m).overallHashMemory)).admissionMapOrdis2).assignRun(
        int64_t{ 88 }, std::vector<gl::AdmissionMapOrdis2Value>{
            gl::AdmissionMapOrdis2Value(6, std::set<int>{ 0, 2 }) });
    ASSERT_EQ(((((m).overallHashMemory)).admissionMapOrdis2).count(), 1);
    // rejectedMapOrdis2 + its revisit guard ride base+67..71: one filed
    // record and one guard key must survive the same round-trip.
    ((((m).overallHashMemory)).rejectedMapOrdis2).assignRun(
        int64_t{ 99 }, std::vector<gl::RejectedMapOrdisValue>{
            gl::RejectedMapOrdisValue(7, std::set<int>{ 2, 5 }) });
    ASSERT_EQ(((((m).overallHashMemory)).rejectedMapOrdis2).count(), 1);
    ((((m).overallHashMemory)).ordis2RevisitInProgress).mint(int64_t{ 123 });
    ASSERT_TRUE(((((m).overallHashMemory)).ordis2RevisitInProgress).contains(123));
    // rejectedMapSubproof + its revisit guard ride base+88..92: one parked
    // implication record and one guard key must survive the same round-trip.
    {
        gl::IntegrationEntry parked;
        gl::IntLogicalEntity implication;
        implication.category = 11;
        implication.signature = 12;
        implication.definedSet = 13;
        implication.arity = 2;
        implication.elements = { 14, 15 };
        parked.instruction.data.push_back(implication);
        parked.instruction.markedGoal = 16;
        ((((m).overallHashMemory)).rejectedMapSubproof).assignRun(
            int64_t{ 111 }, std::vector<gl::IntegrationEntry>{ parked });
    }
    ASSERT_EQ(((((m).overallHashMemory)).rejectedMapSubproof).count(), 1);
    ((((m).overallHashMemory)).subproofRevisitInProgress).mint(int64_t{ 222 });
    ASSERT_TRUE(((((m).overallHashMemory)).subproofRevisitInProgress).contains(222));
    // admissionMapIntegrationDouble rides base+98..99: one double-marker key
    // with its owning task must survive the same round-trip.
    ((((m).overallHashMemory)).admissionMapIntegrationDouble).insert(int64_t{ 333 }, int64_t{ 444 });
    ASSERT_EQ(((((m).overallHashMemory)).admissionMapIntegrationDouble).count(), 1);
    ((m).overallHashMemory).hasWildcardIntegrationKey = true;
    ((m).overallHashMemory).hasRelationFallbackIntegrationKey = true;

    m.deloadStaticContainers(dir.string());
    ASSERT_FALSE(((m).lbMemory).manager.resident());

    m.ensureLoaded(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());
    ASSERT_TRUE(((m).overallHashMemory).hasWildcardIntegrationKey);
    ASSERT_TRUE(((m).overallHashMemory).hasRelationFallbackIntegrationKey);
    // All three indexes must come back; the new local one is the regression
    // target.
    for (int32_t k = 0; k < 3; ++k) {
        ASSERT_EQ((*(indexes[k])).count(), 1);
        ASSERT_EQ((*(indexes[k])).lookup(patternKey), 1);
        ASSERT_EQ((*(indexes[k])).recordAt(1, 0).owner, gl::packRuleOwner(10 + k, 1));
    }
    // The rule records come back in every pool; the killed record is in
    // none.
    ASSERT_EQ(((m).joinRules).rules.size(), 3);
    ASSERT_EQ(((m).joinRules).atoms.size(), 3);
    const int32_t pools[4] = { gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal,
                               gl::JoinRuleStore::kPoolNewLocal, gl::JoinRuleStore::kPoolMailed };
    for (int32_t k = 0; k < 4; ++k) {
        int32_t inPool = 0;
        for (int32_t i = 0; i < ((m).joinRules).rules.size(); ++i)
            if (((m).joinRules).inPool(((m).joinRules).rules[i], pools[k])) ++inPool;
        ASSERT_EQ(inPool, 1);
    }
    {
        const gl::JoinRuleRecord first = ((m).joinRules).rules[0];
        ASSERT_EQ(first.owner, gl::packRuleOwner(3, 1));
        ASSERT_EQ(first.ruleOwner, gl::packRuleOwner(5, 1));
        ASSERT_EQ(first.ownerPools, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal
            | gl::JoinRuleStore::kPoolNewLocal);
        char ruleData[2] = {};
        ((m).joinRules).copyData(first, ruleData);
        ASSERT_TRUE(ruleData[0] == 'r' && ruleData[1] == 's');
    }
    {
        const gl::JoinRuleStore& store = (m).joinRules;
        const gl::JoinRuleRecord killed = store.rules[2];
        ASSERT_EQ(killed.owner, gl::packRuleOwner(7, 1));
        ASSERT_EQ(killed.ruleOwner, gl::packRuleOwner(8, 1));
        ASSERT_EQ(killed.premiseCount, 1);
        ASSERT_EQ(killed.dataLength, 2);
        ASSERT_EQ(killed.pools, 0);
        ASSERT_EQ(killed.ownerPools, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal
            | gl::JoinRuleStore::kPoolNewLocal);
        ASSERT_FALSE(store.alive(killed));
        int64_t owners[2] = {};
        ASSERT_EQ(store.copyRuleOwners(gl::packRuleOwner(7, 1), gl::JoinRuleStore::kPoolNewLocal, owners, 2), 1);
        ASSERT_EQ(owners[0], gl::packRuleOwner(8, 1));
    }
    ASSERT_EQ(((((m).overallHashMemory)).admissionMapOrdis2).count(), 1);
    {
        const int32_t did = ((((m).overallHashMemory)).admissionMapOrdis2).lookup(88);
        ASSERT_TRUE(did != 0);
        const gl::AdmissionMapOrdis2Value back =
            ((((m).overallHashMemory)).admissionMapOrdis2).recordAt(did, 0);
        ASSERT_EQ(back.sourceImplId, 6);
        ASSERT_TRUE((back.levels == std::set<int>{ 0, 2 }));
    }
    ASSERT_EQ(((((m).overallHashMemory)).rejectedMapOrdis2).count(), 1);
    {
        const int32_t rid2 = ((((m).overallHashMemory)).rejectedMapOrdis2).lookup(99);
        ASSERT_TRUE(rid2 != 0);
        const gl::RejectedMapOrdisValue back =
            ((((m).overallHashMemory)).rejectedMapOrdis2).recordAt(rid2, 0);
        ASSERT_EQ(back.orStatement, 7);
        ASSERT_TRUE((back.levels == std::set<int>{ 2, 5 }));
    }
    ASSERT_TRUE(((((m).overallHashMemory)).ordis2RevisitInProgress).contains(123));
    ASSERT_EQ(((((m).overallHashMemory)).rejectedMapSubproof).count(), 1);
    {
        const int32_t sid = ((((m).overallHashMemory)).rejectedMapSubproof).lookup(111);
        ASSERT_TRUE(sid != 0);
        const gl::IntegrationEntry back =
            ((((m).overallHashMemory)).rejectedMapSubproof).recordAt(sid, 0);
        ASSERT_EQ(back.instruction.data.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(back.instruction.data[0].signature, 12);
        ASSERT_TRUE((back.instruction.data[0].elements == std::vector<int32_t>{ 14, 15 }));
        ASSERT_EQ(back.instruction.markedGoal, 16);
        ASSERT_TRUE(back.valueIds.empty());
    }
    ASSERT_TRUE(((((m).overallHashMemory)).subproofRevisitInProgress).contains(222));
    {
        const int64_t* owner = ((((m).overallHashMemory)).admissionMapIntegrationDouble).find(int64_t{ 333 });
        ASSERT_TRUE(owner != nullptr);
        ASSERT_EQ(*owner, int64_t{ 444 });
    }
}

TEST(lb_deload, roundtrip_single_file_all_four_containers) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);
    for (gl::NameId i = 0; i < 100; ++i)
        ((src).intEncodedStatements).push_back(makeExpr(i));
    for (gl::NameId i = 0; i < 30; ++i)
        ((src).intLocalEncodedStatements).push_back(makeExpr(
            static_cast<gl::NameId>(200 + i)));
    for (gl::NameId i = 0; i < 7; ++i)
        ((src).intLocalEncodedStatementsDelta).push_back(makeExpr(
            static_cast<gl::NameId>(300 + i)));
    for (gl::NameId i = 0; i < 4; ++i)
        ((src).intExternalStatements).push_back(makeExpr(
            static_cast<gl::NameId>(400 + i)));

    const std::filesystem::path dir = freshDir("test_deload_roundtrip");
    const std::string chain = "(=[a,b])__(AnchorPeano[N])";
    const std::vector<std::string> files = gl::lbdeload::dumpLbMemory(
        src, chain, 0, dir, kDeloadTestCfg.blockBytes);
    ASSERT_EQ(files.size(), static_cast<size_t>(1));

    gl::LbMemory dst(&g);
    gl::lbdeload::loadLbMemory(dst, chain, files, dir);
    ASSERT_EQ(((dst).intEncodedStatements).size(), 100);
    for (int32_t i = 0; i < 100; ++i)
        ASSERT_TRUE(sameExpr(((dst).intEncodedStatements)[i],
                             ((src).intEncodedStatements)[i]));
    ASSERT_EQ(((dst).intLocalEncodedStatements).size(), 30);
    for (int32_t i = 0; i < 30; ++i)
        ASSERT_TRUE(sameExpr(((dst).intLocalEncodedStatements)[i],
                             ((src).intLocalEncodedStatements)[i]));
    ASSERT_EQ(((dst).intLocalEncodedStatementsDelta).size(), 7);
    for (int32_t i = 0; i < 7; ++i)
        ASSERT_TRUE(sameExpr(((dst).intLocalEncodedStatementsDelta)[i],
                             ((src).intLocalEncodedStatementsDelta)[i]));
    ASSERT_EQ(((dst).intExternalStatements).size(), 4);
    for (int32_t i = 0; i < 4; ++i)
        ASSERT_TRUE(sameExpr(((dst).intExternalStatements)[i],
                             ((src).intExternalStatements)[i]));
}

TEST(lb_deload, cold_string_table_roundtrip_with_tail) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);
    ((src).intEncodedStatements).push_back(makeExpr(1));
    const std::string base[] = { "(p[a,marker])",
                                 "(in2[u_x,int_0_1,u_z])",
                                 "(=[v1,zero])" };
    for (const std::string& s : base)
        src.templateStrings.intern(gl::StrSpan(s));

    const std::filesystem::path dir = freshDir("test_deload_cold_strings");
    const std::string chain = "(coldstr[chain])";
    std::vector<std::string> files = gl::lbdeload::dumpLbMemory(
        src, chain, 0, dir, kDeloadTestCfg.blockBytes);

    // Per-tag counts at the base — the production `deloadedCounts`
    // (for the bytes tag this is a BYTE total).
    std::vector<int32_t> counts;
    src.visitContainers(
        [&counts](gl::LbMemory::ContainerTag, const auto& c) {
            counts.push_back(c.size());
        });

    // Appended-only window: one more row, two more strings.
    ((src).intEncodedStatements).push_back(makeExpr(2));
    const std::string tailA = "(tail[one,marker])";
    const std::string tailB = "(tail[two])";
    src.templateStrings.intern(gl::StrSpan(tailA));
    src.templateStrings.intern(gl::StrSpan(tailB));
    const std::vector<std::string> tailFiles = gl::lbdeload::dumpLbMemoryTail(
        src, chain, 0, counts, 1, dir, kDeloadTestCfg.blockBytes);
    files.insert(files.end(), tailFiles.begin(), tailFiles.end());

    // Base + tail reproduce the table exactly: ids, bytes, lookups.
    gl::LbMemory dst(&g);
    gl::lbdeload::loadLbMemory(dst, chain, files, dir);
    ASSERT_EQ(((dst).intEncodedStatements).size(), 2);
    ASSERT_EQ(dst.templateStrings.count(), 5);
    for (int32_t id = 1; id <= 5; ++id) {
        ASSERT_TRUE(gl::equalSpans(dst.templateStrings.view(id),
                                   src.templateStrings.view(id)));
    }
    for (const std::string& s : base) {
        ASSERT_EQ(dst.templateStrings.lookup(gl::StrSpan(s)),
                  src.templateStrings.lookup(gl::StrSpan(s)));
    }
    ASSERT_EQ(dst.templateStrings.lookup(gl::StrSpan(tailA)), 4);
    ASSERT_EQ(dst.templateStrings.lookup(gl::StrSpan(tailB)), 5);
}

TEST(lb_deload, empty_aggregate_roundtrip_writes_header_only_file) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);
    // blockBytes() is read by the dump header, so the manager's global
    // must be initialized - but no block may be consumed by an empty dump.
    const std::filesystem::path dir = freshDir("test_deload_empty");
    const std::vector<std::string> files =
        gl::lbdeload::dumpLbMemory(src, "chain", 0, dir, 1000);
    ASSERT_EQ(files.size(), static_cast<size_t>(1));
    ASSERT_EQ(g.blocksInUse(), static_cast<int64_t>(0));
    gl::LbMemory dst(&g);
    gl::lbdeload::loadLbMemory(dst, "chain", files, dir);
    ASSERT_EQ(((dst).intEncodedStatements).size(), 0);
}

// The local and new local premise patterns ride their own tags: a dump and a
// load carry them, they survive the discharge emptying, and the retired band
// of the former hash memory instances does not.
TEST(lb_deload, local_premise_pattern_indexes_roundtrip_and_survive_discharge) {
    using Tag = gl::LbMemory::ContainerTag;
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory source(&g);
    const gl::IdVecKey key{ { 3, 4 } };
    source.localPremisePatterns.assignRun(
        key, std::vector<gl::RuleOwnerRec>{ { gl::packRuleOwner(5, 1) } });
    source.localDeltaPremisePatterns.assignRun(
        key, std::vector<gl::RuleOwnerRec>{ { gl::packRuleOwner(6, 1) } });
    const auto directory = freshDir("test_deload_local_premise_patterns");
    const auto files = gl::lbdeload::dumpLbMemory(
        source, "local-premise-patterns", 0, directory, kDeloadTestCfg.blockBytes);
    gl::LbMemory target(&g);
    gl::lbdeload::loadLbMemory(target, "local-premise-patterns", files, directory);
    ASSERT_EQ(target.localPremisePatterns.count(), 1);
    ASSERT_EQ(target.localPremisePatterns.lookup(key), 1);
    ASSERT_EQ(target.localPremisePatterns.recordAt(1, 0).owner, gl::packRuleOwner(5, 1));
    ASSERT_EQ(target.localDeltaPremisePatterns.count(), 1);
    ASSERT_EQ(target.localDeltaPremisePatterns.lookup(key), 1);
    ASSERT_EQ(target.localDeltaPremisePatterns.recordAt(1, 0).owner, gl::packRuleOwner(6, 1));
    for (int32_t tag = static_cast<int32_t>(Tag::LocalPremisePatternsLengths);
         tag <= static_cast<int32_t>(Tag::LocalDeltaPremisePatternsBlobPool); ++tag)
        ASSERT_TRUE(gl::LbMemory::survivesDischarge(static_cast<Tag>(tag)));
    ASSERT_EQ(static_cast<int32_t>(Tag::LocalDeltaPremisePatternsBlobPool)
        - static_cast<int32_t>(Tag::LocalPremisePatternsLengths), 9);
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(static_cast<Tag>(151)));
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(static_cast<Tag>(450)));
    target.clearDischargeableContainers();
    ASSERT_EQ(target.localPremisePatterns.count(), 1);
    ASSERT_EQ(target.localDeltaPremisePatterns.count(), 1);
}

TEST(lb_deload, closed_or_goal_levels_roundtrip_and_discharge) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory source(&g);
    const gl::StatementKey first{ 11, 23 };
    const gl::StatementKey second{ 12, 24 };
    const int levels[] = { 0, 2, 4 };
    const int nonDerived[] = { -1 };
    source.closedOrGoalLevels.assignSet(first, levels, 3);
    source.closedOrGoalLevels.assignSet(second, nonDerived, 1);
    const auto directory = freshDir("test_deload_closed_or_goal_levels");
    const auto files = gl::lbdeload::dumpLbMemory(
        source, "closed-or-goals", 0, directory, kDeloadTestCfg.blockBytes);
    gl::LbMemory target(&g);
    gl::lbdeload::loadLbMemory(target, "closed-or-goals", files, directory);
    ASSERT_EQ(target.closedOrGoalLevels.count(), 2);
    const int32_t row = target.closedOrGoalLevels.lookup(first);
    ASSERT_TRUE(row != 0);
    ASSERT_EQ(target.closedOrGoalLevels.runLen(row), 3);
    for (int32_t i = 0; i < 3; ++i)
        ASSERT_EQ(target.closedOrGoalLevels.valueAt(row, i), levels[i]);
    const int32_t nonDerivedRow = target.closedOrGoalLevels.lookup(second);
    ASSERT_TRUE(nonDerivedRow != 0);
    ASSERT_EQ(target.closedOrGoalLevels.valueAt(nonDerivedRow, 0), -1);
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(
        gl::LbMemory::ContainerTag::ClosedOrGoalLevelsKeys));
    target.clearDischargeableContainers();
    ASSERT_TRUE(target.closedOrGoalLevels.empty());
}

TEST(lb_deload, double_dump_is_byte_identical) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);
    for (gl::NameId i = 0; i < 64; ++i)
        ((src).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dirA = freshDir("test_deload_double_a");
    const std::filesystem::path dirB = freshDir("test_deload_double_b");
    const std::string chain = "double";
    const auto filesA =
        gl::lbdeload::dumpLbMemory(src, chain, 0, dirA, 1 << 18);
    const auto filesB =
        gl::lbdeload::dumpLbMemory(src, chain, 0, dirB, 1 << 18);
    ASSERT_EQ(filesA.size(), filesB.size());
    for (size_t i = 0; i < filesA.size(); ++i) {
        ASSERT_EQ(filesA[i], filesB[i]);
        const auto a = readFileBytes(dirA / filesA[i]);
        const auto b = readFileBytes(dirB / filesB[i]);
        ASSERT_EQ(a.size(), b.size());
        ASSERT_TRUE(std::memcmp(a.data(), b.data(), a.size()) == 0);
    }
}

TEST(lb_deload, churned_container_dumps_canonical_bytes) {
    // The "straightening" property: page-fragmenting churn must leave no
    // trace in the dumped bytes - they are a pure function of logical
    // content.
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);

    gl::LbMemory clean(&g);
    for (gl::NameId i = 0; i < 50; ++i)
        ((clean).intEncodedStatements).push_back(makeExpr(i));

    gl::LbMemory churned(&g);
    for (gl::NameId i = 0; i < 200; ++i)
        ((churned).intEncodedStatements).push_back(makeExpr(
            static_cast<gl::NameId>(1000 + i)));
    ((churned).intEncodedStatements).clear();
    for (gl::NameId i = 0; i < 50; ++i) {
        ((churned).intEncodedStatements).push_back(makeExpr(i));
        ((churned).intEncodedStatements).push_back(makeExpr(
            static_cast<gl::NameId>(500 + i)));
    }
    for (int32_t i = ((churned).intEncodedStatements).size(); i-- > 0;)
        if (((churned).intEncodedStatements)[i].nameId >= 500)
            ((churned).intEncodedStatements).erase(i);

    const std::filesystem::path dirA = freshDir("test_deload_clean");
    const std::filesystem::path dirB = freshDir("test_deload_churned");
    const std::string chain = "churn";
    const auto filesA =
        gl::lbdeload::dumpLbMemory(clean, chain, 0, dirA, 1 << 18);
    const auto filesB =
        gl::lbdeload::dumpLbMemory(churned, chain, 0, dirB, 1 << 18);
    ASSERT_EQ(filesA.size(), filesB.size());
    for (size_t i = 0; i < filesA.size(); ++i) {
        const auto a = readFileBytes(dirA / filesA[i]);
        const auto b = readFileBytes(dirB / filesB[i]);
        ASSERT_EQ(a.size(), b.size());
        ASSERT_TRUE(std::memcmp(a.data(), b.data(), a.size()) == 0);
    }
}

TEST(lb_deload, multi_file_split_and_roundtrip) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);
    for (gl::NameId i = 0; i < 5; ++i)
        ((src).intEncodedStatements).push_back(makeExpr(i));
    // 5 * 308 = 1540 payload bytes at 450 bytes per file = 4 parts.
    const std::filesystem::path dir = freshDir("test_deload_split");
    const std::string chain = "split";
    const std::vector<std::string> files =
        gl::lbdeload::dumpLbMemory(src, chain, 0, dir, 450);
    ASSERT_EQ(files.size(), static_cast<size_t>(4));
    ASSERT_TRUE(files[0].find("_1_of_4.bin") != std::string::npos);
    ASSERT_TRUE(files[3].find("_4_of_4.bin") != std::string::npos);

    gl::LbMemory dst(&g);
    gl::lbdeload::loadLbMemory(dst, chain, files, dir);
    ASSERT_EQ(((dst).intEncodedStatements).size(), 5);
    for (int32_t i = 0; i < 5; ++i)
        ASSERT_TRUE(sameExpr(((dst).intEncodedStatements)[i],
                             ((src).intEncodedStatements)[i]));
}

TEST(lb_deload, build_lb_chain_string_walks_to_root) {
    gl::Memory root; // root sentinel: empty exprKey, null parent
    gl::Memory child;
    child.setExprKey("(=[a,b])");
    ((child).parentMemory) = &root;
    gl::Memory grand;
    grand.setExprKey("(in2[x,N])");
    ((grand).parentMemory) = &child;
    ASSERT_EQ(gl::buildLbChainString(grand),
              std::string("(in2[x,N])__(=[a,b])__"));
    ASSERT_EQ(gl::buildLbChainString(child), std::string("(=[a,b])__"));
    ASSERT_EQ(gl::buildLbChainString(root), std::string(""));
}

TEST(lb_deload, memory_deload_reload_roundtrip) {
    gl::Memory m;
    m.setExprKey("(=[a,b])");
    for (gl::NameId i = 0; i < 80; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const gl::ExpressionWithValidity outgoing("(in[a,N])", "main");
    m.insertMailOutStatement(outgoing, std::set<int>{ 1, 4 });
    m.addMailOutOrigin(outgoing,
        std::make_pair("disintegration",
            std::vector<gl::ExpressionWithValidity>{
                gl::ExpressionWithValidity("(&[x,y])", "main") }),
        8);
    const int64_t mailBytesBefore = ((m).mailOutLiveBytes);
    ASSERT_TRUE(((m).mailOutPending));
    ASSERT_TRUE(mailBytesBefore > 0);
    ASSERT_TRUE(((m).lbMemory).manager.blocksHeld() > 0);

    const std::filesystem::path dir = freshDir("test_deload_memory");
    m.deloadStaticContainers(dir.string());
    ASSERT_FALSE(((m).lbMemory).manager.resident());
    ASSERT_EQ(((m).lbMemory).manager.blocksHeld(), static_cast<int64_t>(0));
    ASSERT_FALSE(((m).deloadFiles).empty());
    // Cold metadata path: size() is residency-asserted, so counts come
    // from the record made at deload.
    ASSERT_EQ(m.intEncodedStatementsCount(), 80);

    m.ensureLoaded(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());
    ASSERT_EQ(((m).intEncodedStatements).size(), 80);
    ASSERT_EQ(m.intEncodedStatementsCount(), 80); // resident branch
    for (gl::NameId i = 0; i < 80; ++i)
        ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[i], makeExpr(i)));
    ASSERT_TRUE(((m).mailOutPending));
    ASSERT_EQ(((m).mailOutLiveBytes), mailBytesBefore);
    const gl::Mail reloaded = gl::routingMailOutToHeap(
        ((m).mailOut), ((m).mailOutInterner));
    ASSERT_EQ(reloaded.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(reloaded.statements.count(
        std::make_pair(outgoing, std::set<int>{ 1, 4 })) == 1);
    ASSERT_EQ(((reloaded).exprOriginMap).at(outgoing).size(),
              static_cast<std::size_t>(1));
    ASSERT_EQ(((reloaded).exprOriginMap).at(outgoing)[0].first,
              std::string("disintegration"));

    // Resident no-op path (the touch points call unconditionally).
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 80);
    m.clearMailOut();
    ASSERT_FALSE(((m).mailOutPending));
    ASSERT_EQ(((m).mailOutLiveBytes), 0);
    ASSERT_TRUE(((m).mailOut).empty());
    ASSERT_EQ(((m).mailOutInterner).internedCount(), 0);
}

// NameMap validity metadata (the validityNodes parent-pointer forest)
// round-trips through a Memory deload + reload: ids stay stable and the
// ancestor/stack structure reproduces exactly.
TEST(lb_deload, namemap_metadata_roundtrip) {
    gl::Memory m;
    m.setExprKey("(=[a,b])");
    const gl::NameId mainId = ((m).nameMap).encode("main");
    const gl::NameId a = ((m).nameMap).encodePush(mainId, "a");
    const gl::NameId b = ((m).nameMap).encodePush(a, "b");        // main < a < b
    const gl::NameId c = ((m).nameMap).encodePush(mainId, "c");   // diverges from a/b
    ((m).intEncodedStatements).push_back(makeExpr(7));          // hold a block
    ASSERT_TRUE(((m).lbMemory).manager.blocksHeld() > 0);

    // Pre-deload structure.
    ASSERT_EQ(((m).nameMap).stackSize(), 5);                    // slot0 + main + a,b,c
    ASSERT_EQ(((m).nameMap).ancLen(b), 3);                      // {main, a, b}
    ASSERT_TRUE(((m).nameMap).comparable(a, b));
    ASSERT_FALSE(((m).nameMap).comparable(b, c));               // diverge

    const std::filesystem::path dir = freshDir("test_deload_namemap_meta");
    m.deloadStaticContainers(dir.string());
    ASSERT_FALSE(((m).lbMemory).manager.resident());

    m.ensureLoaded(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());

    // Ids stay stable (re-interned in id order) and the metadata reproduces.
    ASSERT_EQ(((m).nameMap).lookup("main_boundary_a"), a);
    ASSERT_EQ(((m).nameMap).lookup("main_boundary_a_boundary_b"), b);
    ASSERT_EQ(((m).nameMap).lookup("main_boundary_c"), c);
    ASSERT_EQ(((m).nameMap).stackSize(), 5);
    ASSERT_EQ(((m).nameMap).ancLen(b), 3);
    ASSERT_EQ(((m).nameMap).ancAt(b, 0), mainId);
    ASSERT_EQ(((m).nameMap).ancAt(b, 1), a);
    ASSERT_EQ(((m).nameMap).ancAt(b, 2), b);
    ASSERT_EQ(((m).nameMap).stackLen(b), 2);
    ASSERT_TRUE(((m).nameMap).comparable(a, b));
    gl::NameId v = 0;
    ASSERT_TRUE(((m).nameMap).verdict(a, b, v));
    ASSERT_EQ(v, static_cast<gl::NameId>(-1));                 // a is ancestor of b
    ASSERT_FALSE(((m).nameMap).comparable(b, c));               // still diverge
}

TEST(lb_deload, ensure_loaded_for_read_revives_discharged_lb) {
    // The sanctioned post-prove READ reload (D-158):
    // a discharged-and-drained LB's cold string content comes back for
    // the chapter walk; ensureLoaded itself stays forbidden there.
    gl::Memory m;
    m.setExprKey("__contradiction__(=[10,11])");
    const std::string origin = "!(=[10,11])";
    const std::string scope = "main";
    const int32_t exprId = ((m).originInterner).encode(origin);
    const int32_t scopeId = ((m).originInterner).encode(scope);
    ((m).intEncodedStatements).push_back(makeExpr(7));

    const std::filesystem::path dir = freshDir("test_deload_read_revive");
    ((m).dischargedForever) = true;            // discharged, then drained:
    m.deloadStaticContainers(dir.string());
    ASSERT_FALSE(((m).lbMemory).manager.resident());

    m.ensureLoadedForRead(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());
    // Ids and content reproduce exactly — the lookups the export's
    // hasOrigins probe makes now hit.
    ASSERT_EQ(((m).originInterner).lookup(origin), exprId);
    ASSERT_EQ(((m).originInterner).lookup(scope), scopeId);
    ASSERT_EQ(((m).originInterner).decode(exprId), origin);
    // Resident no-op path.
    m.ensureLoadedForRead(dir.string());
    ASSERT_EQ(((m).originInterner).internedCount(), 2);
}

TEST(lb_deload, read_only_reload_restores_origin_history) {
    // The read-only door reloads a discharged block for the chapter export,
    // whose walk reads origin history only.
    gl::Memory m;
    m.setExprKey("__contradiction__(=[20,21])");
    ((m).originInterner).encode("!(=[20,21])");
    ((m).intEncodedStatements).push_back(makeExpr(3));

    const std::filesystem::path dir = freshDir("test_deload_read_revindex");
    ((m).dischargedForever) = true;
    m.deloadStaticContainers(dir.string());
    ASSERT_FALSE(((m).lbMemory).manager.resident());

    m.ensureLoadedForRead(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());
    // Origin history — the only thing this door's callers read — is intact.
    ASSERT_EQ(((m).originInterner).decode(((m).originInterner).lookup("!(=[20,21])")),
              std::string("!(=[20,21])"));

    // A work-path reload needs its own LB: `ensureLoaded` is forbidden on a
    // discharged one (I-112), which is exactly why the export has a separate
    // door.
    gl::Memory w;
    w.setExprKey("(in3[i0,i1,v1,+])");
    ((w).originInterner).encode("(P)");
    ((w).intEncodedStatements).push_back(makeExpr(4));
    const std::filesystem::path wdir = freshDir("test_deload_work_revindex");
    w.deloadStaticContainers(wdir.string());
    ASSERT_FALSE(((w).lbMemory).manager.resident());
    w.ensureLoaded(wdir.string());
    ASSERT_TRUE(((w).lbMemory).manager.resident());
    ASSERT_EQ(((w).originInterner).decode(((w).originInterner).lookup("(P)")),
              std::string("(P)"));
}

TEST(lb_deload, memory_deload_reload_cycle_repeats) {
    gl::Memory m;
    m.setExprKey("(in3[i0,i1,v1,+])");
    for (gl::NameId i = 0; i < 40; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_cycle");
    for (int round = 0; round < 3; ++round) {
        m.deloadStaticContainers(dir.string());
        m.ensureLoaded(dir.string());
        // Containers keep working after each cycle.
        ((m).intEncodedStatements).push_back(
            makeExpr(static_cast<gl::NameId>(100 + round)));
    }
    ASSERT_EQ(((m).intEncodedStatements).size(), 43);
    ASSERT_EQ(((m).intEncodedStatements)[42].nameId,
              static_cast<gl::NameId>(102));
}

TEST(lb_deload, skip_unchanged_deload_keeps_files_and_content) {
    gl::Memory m;
    m.setExprKey("(in2[a,b,c])");
    for (gl::NameId i = 0; i < 25; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_skip");

    // Dump 1 (dirty -> writes), reload (RAM == disk, flag cleared).
    m.deloadStaticContainers(dir.string());
    m.ensureLoaded(dir.string());
    const auto writtenAt =
        std::filesystem::last_write_time(dir / ((m).deloadFiles).front());

    // No mutation: the second deload must SKIP the rewrite — the file's
    // write time stays byte-for-byte the dump-1 stamp.
    m.deloadStaticContainers(dir.string());
    ASSERT_TRUE(std::filesystem::last_write_time(
                    dir / ((m).deloadFiles).front()) == writtenAt);
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 25);
    for (gl::NameId i = 0; i < 25; ++i)
        ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[i], makeExpr(i)));

    // Mutation: the next deload must rewrite, and the reload must see
    // the new content.
    ((m).intEncodedStatements).push_back(makeExpr(99));
    m.deloadStaticContainers(dir.string());
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 26);
    ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[25], makeExpr(99)));
}

TEST(lb_deload, append_only_deload_writes_tail_and_roundtrips) {
    gl::Memory m;
    m.setExprKey("(in3[a,b,c,d])");
    for (gl::NameId i = 0; i < 40; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_tail");

    // Base dump, reload, append a few rows (AppendedOnly window).
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(1));
    m.ensureLoaded(dir.string());
    const auto baseWrittenAt =
        std::filesystem::last_write_time(dir / ((m).deloadFiles).front());
    for (gl::NameId i = 0; i < 5; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(
            static_cast<gl::NameId>(500 + i)));

    // Tail deload: one new tail file, base file untouched.
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(2));
    ASSERT_TRUE(((m).deloadFiles)[1].find("_t1_") != std::string::npos);
    ASSERT_TRUE(std::filesystem::last_write_time(
                    dir / ((m).deloadFiles).front()) == baseWrittenAt);

    // Reload = base + tail; content exact.
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 45);
    for (gl::NameId i = 0; i < 40; ++i)
        ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[i], makeExpr(i)));
    for (gl::NameId i = 0; i < 5; ++i)
        ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[40 + i],
                             makeExpr(static_cast<gl::NameId>(500 + i))));

    // A second appended-only window stacks a second tail.
    ((m).intEncodedStatements).push_back(makeExpr(600));
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(3));
    ASSERT_TRUE(((m).deloadFiles)[2].find("_t2_") != std::string::npos);
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 46);
    ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[45], makeExpr(600)));
}

TEST(lb_deload, restructure_forces_full_compaction) {
    gl::Memory m;
    m.setExprKey("(in2[x,y,z])");
    for (gl::NameId i = 0; i < 30; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_compact");
    m.deloadStaticContainers(dir.string());
    m.ensureLoaded(dir.string());
    ((m).intEncodedStatements).push_back(makeExpr(100));
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(2)); // base+tail
    m.ensureLoaded(dir.string());

    // An erase is a restructuring mutation: the next deload compacts to
    // a fresh single base image.
    ((m).intEncodedStatements).erase(0);
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(1));
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 30);
    ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[0], makeExpr(1)));
    ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[29], makeExpr(100)));
}

TEST(lb_deload, tail_volume_threshold_forces_compaction) {
    gl::Memory m;
    m.setExprKey("(in[q,N])");
    for (gl::NameId i = 0; i < 20; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_threshold");
    m.deloadStaticContainers(dir.string()); // base of 20 rows
    m.ensureLoaded(dir.string());
    // Appending >= base/4 rows exceeds the compaction fraction: the
    // deload must produce a fresh single base, not a tail.
    for (gl::NameId i = 0; i < 6; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(
            static_cast<gl::NameId>(700 + i)));
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(1));
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 26);
}

TEST(lb_deload, dump_without_release_keeps_resident_then_pressure_path) {
    gl::Memory m;
    m.setExprKey("(in2[r,s,t])");
    for (gl::NameId i = 0; i < 33; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_writethrough");

    // Write-through dump: image fresh, LB stays resident with blocks.
    m.dumpStaticContainers(dir.string());
    ASSERT_TRUE(((m).lbMemory).manager.resident());
    ASSERT_TRUE(((m).lbMemory).manager.blocksHeld() > 0);
    ASSERT_FALSE(((m).deloadFiles).empty());
    // ensureLoaded on the resident LB is a no-op; content untouched.
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 33);

    // Pressure path: release the (fresh-imaged) blocks, then reload.
    m.releaseStaticBlocks();
    ASSERT_FALSE(((m).lbMemory).manager.resident());
    ASSERT_EQ(((m).lbMemory).manager.blocksHeld(), static_cast<int64_t>(0));
    m.ensureLoaded(dir.string());
    ASSERT_EQ(((m).intEncodedStatements).size(), 33);
    for (gl::NameId i = 0; i < 33; ++i)
        ASSERT_TRUE(sameExpr(((m).intEncodedStatements)[i], makeExpr(i)));
}

TEST(lb_deload, purge_empties_and_recreates) {
    const std::filesystem::path dir = freshDir("test_deload_purge");
    std::ofstream(dir / "junk.bin", std::ios::binary) << "x";
    ASSERT_TRUE(std::filesystem::exists(dir / "junk.bin"));
    gl::lbdeload::purgeDeloadDirectory(dir);
    ASSERT_TRUE(std::filesystem::exists(dir));
    ASSERT_TRUE(std::filesystem::is_empty(dir));
}

TEST(lb_deload, registry_sorted_by_ordinal_with_extent_columns) {
    const std::filesystem::path dir = freshDir("test_deload_registry");
    std::map<int64_t, std::string> m;
    m[2] = "chainB";
    m[0] = "chainA";
    m[5] = "chainC";
    // Ordinal 2 owns an extent slab; 0 and 5 are slab-less (v3-only /
    // discharged / extent off) and write the -1/0 placeholder columns.
    std::map<int64_t, gl::SlabAllocation> slabs;
    slabs[2] = gl::SlabAllocation{ 262144, 524288 };
    gl::lbdeload::rewriteRegistry(m, slabs, dir);
    std::ifstream in(dir / "registry.txt");
    std::string line1, line2, line3;
    std::getline(in, line1);
    std::getline(in, line2);
    std::getline(in, line3);
    ASSERT_EQ(line1, std::string("0\t-1\t0\tchainA"));
    ASSERT_EQ(line2, std::string("2\t262144\t524288\tchainB"));
    ASSERT_EQ(line3, std::string("5\t-1\t0\tchainC"));
}

TEST(lb_deload, assign_deload_ordinal_is_monotone_unique) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    ASSERT_EQ(g.assignDeloadOrdinal(), static_cast<int64_t>(0));
    ASSERT_EQ(g.assignDeloadOrdinal(), static_cast<int64_t>(1));
    ASSERT_EQ(g.assignDeloadOrdinal(), static_cast<int64_t>(2));
    g.registerDeloadOrdinal(0, "chainA");
    g.registerDeloadOrdinal(2, "chainC");
    ASSERT_EQ(g.deloadRegistry().size(), static_cast<size_t>(2));
    ASSERT_EQ(g.deloadRegistry().at(0), std::string("chainA"));
    ASSERT_EQ(g.deloadRegistry().at(2), std::string("chainC"));
    // resetDeloadRegistry clears the map but NOT the counter (process-
    // monotonic, so a persisting LB never collides a reused number).
    g.resetDeloadRegistry();
    ASSERT_TRUE(g.deloadRegistry().empty());
    ASSERT_EQ(g.assignDeloadOrdinal(), static_cast<int64_t>(3));
}

TEST(lb_deload, deload_ordinal_stable_across_base_and_tail) {
    gl::Memory m;
    m.setExprKey("(ordinal[base,tail])");
    for (gl::NameId i = 0; i < 40; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_ord_tail");
    m.deloadStaticContainers(dir.string());
    const int64_t ord = ((m).deloadOrdinal);
    ASSERT_GE(ord, static_cast<int64_t>(0));
    m.ensureLoaded(dir.string());
    for (gl::NameId i = 0; i < 5; ++i)
        ((m).intEncodedStatements).push_back(
            makeExpr(static_cast<gl::NameId>(500 + i)));
    m.deloadStaticContainers(dir.string());  // AppendedOnly -> tail set
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(2));
    ASSERT_EQ(((m).deloadOrdinal), ord);  // stable across base + tail
    const std::string lb = "lb" + std::to_string(ord) + "_";
    for (const std::string& f : ((m).deloadFiles))
        ASSERT_TRUE(f.find(lb) == 0);
}

TEST(lb_deload, deload_ordinal_assigned_once_across_redump) {
    gl::Memory m;
    m.setExprKey("(ordinal[redump])");
    for (gl::NameId i = 0; i < 30; ++i)
        ((m).intEncodedStatements).push_back(makeExpr(i));
    const std::filesystem::path dir = freshDir("test_deload_ord_redump");
    m.deloadStaticContainers(dir.string());
    const int64_t ord = ((m).deloadOrdinal);
    m.ensureLoaded(dir.string());
    // A restructuring erase forces a full re-dump; the ordinal must NOT
    // change (assigned once, lifetime-stable identity).
    ((m).intEncodedStatements).erase(0);
    m.deloadStaticContainers(dir.string());
    ASSERT_EQ(((m).deloadOrdinal), ord);
    ASSERT_EQ(((m).deloadFiles).size(), static_cast<size_t>(1));  // fresh base
    const std::string lb = "lb" + std::to_string(ord) + "_";
    ASSERT_TRUE(((m).deloadFiles).front().find(lb) == 0);
}

// The two internal-mail ColdMail channels (tags 455..464 / 505..514) round-trip
// across deload: all three sameIter columns (statements + origins +
// disintegrationSignals — the column RoutingColdMail dropped) and the two nextIter
// columns, reconstructed in canonical order. Covers the "non-empty sameIter at
// the deload seam" reality (the equi-class hooks' mail routes write sameIter
// after the post-burst clear, so it must survive deload).
TEST(lb_deload, internal_mail_coldmail_roundtrip) {
    gl::GlobalMemoryManager g;
    g.init(kDeloadTestCfg);
    gl::LbMemory src(&g);

    // Raw id-form inserts (no NameMap in this low-level deload test): pack an
    // (originalId, validityId) pair like packOriginKey for the origins / signals
    // key form. The deload streams the raw ids; the round trip must preserve them.
    auto pk = [](int32_t o, int32_t v) {
        return static_cast<int64_t>(
            (static_cast<uint64_t>(static_cast<uint32_t>(o)) << 32)
            | static_cast<uint64_t>(static_cast<uint32_t>(v)));
    };
    src.sameInternalMail.insertStatement(1, 16, std::set<int>{ 1, 2 });
    src.sameInternalMail.insertStatement(2, 20, std::set<int>{ 3 });
    src.sameInternalMail.origins_.assignRun(pk(1, 16),
        std::vector<gl::IntMailOrigin>{
            gl::IntMailOrigin{ 6, std::vector<int64_t>{ pk(50, 16) } } });
    src.sameInternalMail.setDisintegrationSignal(pk(1, 16), /*dnd=*/true,
                                                 /*aod=*/false, 2);
    src.nextInternalMail.insertStatement(1, 16, std::set<int>{ 5 });
    src.nextInternalMail.origins_.assignRun(pk(1, 16),
        std::vector<gl::IntMailOrigin>{
            gl::IntMailOrigin{ 7, std::vector<int64_t>{ pk(51, 16) } } });

    const std::filesystem::path dir = freshDir("test_deload_internal_mail");
    const std::string chain = "(=[a,b])__(AnchorPeano[N])";
    const std::vector<std::string> files = gl::lbdeload::dumpLbMemory(
        src, chain, 0, dir, kDeloadTestCfg.blockBytes);

    gl::LbMemory dst(&g);
    gl::lbdeload::loadLbMemory(dst, chain, files, dir);

    // sameInternalMail: 2 statements, 1 origin run, 1 signal — all round-trip.
    ASSERT_EQ(dst.sameInternalMail.statements_.count(), 2);
    bool sawA = false, sawB = false;
    for (int32_t id = 1; id <= dst.sameInternalMail.statements_.count(); ++id) {
        const gl::IntMailStatementKey k =
            dst.sameInternalMail.statements_.decodeKey(id);
        if (k.originalId == 1 && k.validityId == 16
            && k.levels == std::vector<int32_t>{ 1, 2 }) sawA = true;
        if (k.originalId == 2 && k.validityId == 20
            && k.levels == std::vector<int32_t>{ 3 }) sawB = true;
    }
    ASSERT_TRUE(sawA && sawB);
    ASSERT_EQ(dst.sameInternalMail.origins_.count(), 1);
    {
        const int32_t oid = dst.sameInternalMail.origins_.lookup(pk(1, 16));
        ASSERT_TRUE(oid != 0);
        const std::vector<gl::IntMailOrigin> recs =
            dst.sameInternalMail.origins_.recordsAt(oid);
        ASSERT_TRUE(recs.size() == 1 && recs[0].tag == 6
            && recs[0].deps == std::vector<int64_t>{ pk(50, 16) });
    }
    {
        const std::pair<bool, bool> sig =
            dst.sameInternalMail.getDisintegrationSignal(pk(1, 16));
        ASSERT_TRUE(sig.first == true && sig.second == false);
        bool dnd = false, aod = false;
        int32_t it = -99;
        dst.sameInternalMail.getDisintegrationSignal(pk(1, 16), dnd, aod, it);
        ASSERT_EQ(it, 2);  // the witness-generation stamp survives deload
    }

    // nextInternalMail: 1 statement, 1 origin run, no signals.
    ASSERT_EQ(dst.nextInternalMail.statements_.count(), 1);
    {
        const gl::IntMailStatementKey k =
            dst.nextInternalMail.statements_.decodeKey(1);
        ASSERT_TRUE(k.originalId == 1 && k.validityId == 16
            && k.levels == std::vector<int32_t>{ 5 });
    }
    {
        const int32_t oid = dst.nextInternalMail.origins_.lookup(pk(1, 16));
        ASSERT_TRUE(oid != 0);
        const std::vector<gl::IntMailOrigin> recs =
            dst.nextInternalMail.origins_.recordsAt(oid);
        ASSERT_TRUE(recs.size() == 1 && recs[0].tag == 7);
    }
    ASSERT_TRUE(dst.nextInternalMail.disintegrationSignalsEmpty());
}

TEST(lb_deload, retained_usage_metadata_roundtrip) {
    gl::GlobalMemoryManager global;
    global.init(kDeloadTestCfg);
    gl::LbMemory source(&global);
    source.usedAsPremiseCorePairs.mint(gl::packInt32Pair(7, 1));
    source.appliedPremiseCorePairs.mint(gl::packInt32Pair(9, 0));
    const auto directory = freshDir("test_canonical_unused_roundtrip");
    const std::string chain = "canonical_unused";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0,
        directory, kDeloadTestCfg.blockBytes);
    gl::LbMemory target(&global);
    gl::lbdeload::loadLbMemory(target, chain, files, directory);
    ASSERT_TRUE(target.usedAsPremiseCorePairs.lookup(gl::packInt32Pair(7, 1)) != 0);
    ASSERT_TRUE(target.appliedPremiseCorePairs.lookup(gl::packInt32Pair(9, 0)) != 0);
    target.clearDischargeableContainers();
    ASSERT_TRUE(target.usedAsPremiseCorePairs.empty());
    ASSERT_TRUE(target.appliedPremiseCorePairs.empty());
}

TEST(lb_deload, parked_existences_and_replay_receipts_roundtrip) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    gl::RejectedMapValue record;
    record.sourceExpression = 41;
    record.iteration = 3;
    record.flags = 9;
    record.rewrites = {20,41,30};
    record.levels = {0,5};
    gl::RejectedMapIntegrationValue integration;
    static_cast<gl::RejectedMapValue&>(integration) = record;
    integration.flags = 10;
    const int64_t key = gl::packInt32Pair(7,3);
    const int64_t receipt = gl::packInt32Pair(41,3);
    ((((source).overallHashMemory)).rejectedMap).assignRun(key, {record});
    ((((source).overallHashMemory)).rejectedMapIntegration).assignRun(key, {integration});
    ((source).existenceReplays).upsert(receipt, 25);
    const auto dir = freshDir("test_deload_parked_existences");
    const std::string chain = "parked-existence-storage";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(*((restored).existenceReplays).find(receipt), 25);
    const auto after = ((((restored).overallHashMemory)).rejectedMap).recordAt(
        ((((restored).overallHashMemory)).rejectedMap).lookup(key),0);
    ASSERT_TRUE(gl::Codec<gl::RejectedMapValue>::serialize(after) == gl::Codec<gl::RejectedMapValue>::serialize(record));
    const auto afterIntegration = ((((restored).overallHashMemory)).rejectedMapIntegration).recordAt(
        ((((restored).overallHashMemory)).rejectedMapIntegration).lookup(key),0);
    ASSERT_TRUE(gl::Codec<gl::RejectedMapIntegrationValue>::serialize(afterIntegration)
        == gl::Codec<gl::RejectedMapIntegrationValue>::serialize(integration));
    restored.clearDischargeableContainers();
    ASSERT_TRUE(((restored).existenceReplays).empty());
    ASSERT_TRUE(((((restored).overallHashMemory)).rejectedMap).lookup(key) != 0);
}

// The slot the induction hypothesis ate at each scope
// (D-519) round-trips, the strong slot included, and is
// dischargeable.
TEST(lb_deload, induction_eats_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.inductionEats.insert(int64_t(3), 17);
    source.inductionEats.insert(int64_t(9), gl::Memory::kStrongInductionSlot);
    const auto dir = freshDir("test_deload_induction_eats");
    const std::string chain = "induction-eats";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.inductionEats.count(), 2);
    ASSERT_EQ(*restored.inductionEats.find(int64_t(3)), 17);
    ASSERT_EQ(*restored.inductionEats.find(int64_t(9)), gl::Memory::kStrongInductionSlot);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.inductionEats.empty());
}

// The registry of open contradiction scopes (D-560)
// round-trips with its bootstrap states and is dischargeable; the canonical
// load and the discharge clear the derived fact index.
TEST(lb_deload, contradiction_scopes_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.contradictionScopes.insert(int64_t(4), 0);
    source.contradictionScopes.insert(int64_t(11), 1);
    const auto dir = freshDir("test_deload_contradiction_scopes");
    const std::string chain = "contradiction-scopes";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    ASSERT_TRUE(restored.contradictionFacts.addFact(3));
    restored.contradictionFacts.fileUnder(gl::StrSpan("k", 1), 3);
    restored.contradictionFacts.markBuilt();
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.contradictionScopes.count(), 2);
    ASSERT_EQ(*restored.contradictionScopes.find(int64_t(4)), 0);
    ASSERT_EQ(*restored.contradictionScopes.find(int64_t(11)), 1);
    ASSERT_FALSE(restored.contradictionFacts.built());
    ASSERT_EQ(restored.contradictionFacts.factCount(), 0);
    ASSERT_TRUE(restored.contradictionFacts.addFact(5));
    restored.contradictionFacts.markBuilt();
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.contradictionScopes.empty());
    ASSERT_FALSE(restored.contradictionFacts.built());
    ASSERT_EQ(restored.contradictionFacts.factCount(), 0);
}

// The burst's induction firings and the settled induction roots
// (D-520) round-trip and are dischargeable.
TEST(lb_deload, induction_settlement_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.inductionFirings.mint(gl::NameId(7));
    source.inductionSettledRoots.mint(gl::NameId(1));
    source.inductionSettledRoots.mint(gl::NameId(4));
    const auto dir = freshDir("test_deload_induction_settlement");
    const std::string chain = "induction-settlement";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.inductionFirings.count(), 1);
    ASSERT_TRUE(restored.inductionFirings.lookup(gl::NameId(7)) != 0);
    ASSERT_EQ(restored.inductionSettledRoots.count(), 2);
    ASSERT_TRUE(restored.inductionSettledRoots.lookup(gl::NameId(1)) != 0);
    ASSERT_TRUE(restored.inductionSettledRoots.lookup(gl::NameId(4)) != 0);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.inductionFirings.empty());
    ASSERT_TRUE(restored.inductionSettledRoots.empty());
}

// The ORs staged for the flag-6 unconditional-ordis mail
// (D-528) round-trip and are dischargeable.
TEST(lb_deload, pending_unconditional_ordis_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.pendingUnconditionalOrdis.mint(gl::NameId(3));
    source.pendingUnconditionalOrdis.mint(gl::NameId(8));
    const auto dir = freshDir("test_deload_unconditional_ordis");
    const std::string chain = "unconditional-ordis";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.pendingUnconditionalOrdis.count(), 2);
    ASSERT_TRUE(restored.pendingUnconditionalOrdis.lookup(gl::NameId(3)) != 0);
    ASSERT_TRUE(restored.pendingUnconditionalOrdis.lookup(gl::NameId(8)) != 0);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.pendingUnconditionalOrdis.empty());
}

// The forced OR cohorts (D-527) round-trip and are
// dischargeable.
TEST(lb_deload, forced_or_cohorts_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.forcedOrCohorts.mint(int32_t(5));
    source.forcedOrCohorts.mint(int32_t(12));
    const auto dir = freshDir("test_deload_forced_or_cohorts");
    const std::string chain = "forced-or-cohorts";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.forcedOrCohorts.count(), 2);
    ASSERT_TRUE(restored.forcedOrCohorts.lookup(int32_t(5)) != 0);
    ASSERT_TRUE(restored.forcedOrCohorts.lookup(int32_t(12)) != 0);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.forcedOrCohorts.empty());
}

// The cohorts opened by the induction hypothesis's missing expression
// (D-575) round-trip and are dischargeable.
TEST(lb_deload, hypothesis_or_cohorts_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.hypothesisOrCohorts.mint(int32_t(7));
    source.hypothesisOrCohorts.mint(int32_t(19));
    const auto dir = freshDir("test_deload_hypothesis_or_cohorts");
    const std::string chain = "hypothesis-or-cohorts";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.hypothesisOrCohorts.count(), 2);
    ASSERT_TRUE(restored.hypothesisOrCohorts.lookup(int32_t(7)) != 0);
    ASSERT_TRUE(restored.hypothesisOrCohorts.lookup(int32_t(19)) != 0);
    ASSERT_TRUE(restored.forcedOrCohorts.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.hypothesisOrCohorts.empty());
}

// The scopes where the induction hypothesis shot
// (D-572) round-trip and are dischargeable.
TEST(lb_deload, hypothesis_shots_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.hypothesisShots.mint(gl::NameId(3));
    source.hypothesisShots.mint(gl::NameId(11));
    const auto dir = freshDir("test_deload_hypothesis_shots");
    const std::string chain = "hypothesis-shots";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.hypothesisShots.count(), 2);
    ASSERT_TRUE(restored.hypothesisShots.lookup(gl::NameId(3)) != 0);
    ASSERT_TRUE(restored.hypothesisShots.lookup(gl::NameId(11)) != 0);
    ASSERT_TRUE(restored.hypothesisOrCohorts.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.hypothesisShots.empty());
}

// The int-scope records (D-578)
// round-trip and are dischargeable.
TEST(lb_deload, int_scope_records_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.intScopes.insert(int64_t{17}, gl::packInt32Pair(5, 1));
    source.intScopes.insert(int64_t{19}, gl::packInt32Pair(5, 2));
    source.intScopeGroups.insert(int64_t{5}, int64_t{6} | gl::kIntScopeGroupPromoted);
    source.intScopeFirstFinish.insert(gl::packInt32Pair(5, 1), int64_t{17});
    source.intScopeFirstFinish.insert(gl::packInt32Pair(5, 2), int64_t{19});
    const auto dir = freshDir("test_deload_int_scope_records");
    const std::string chain = "int-scope-records";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.intScopes.count(), 2);
    ASSERT_EQ(*restored.intScopes.find(int64_t{17}), gl::packInt32Pair(5, 1));
    ASSERT_EQ(*restored.intScopes.find(int64_t{19}), gl::packInt32Pair(5, 2));
    ASSERT_EQ(*restored.intScopeGroups.find(int64_t{5}), int64_t{6} | gl::kIntScopeGroupPromoted);
    ASSERT_EQ(*restored.intScopeFirstFinish.find(gl::packInt32Pair(5, 1)), int64_t{17});
    ASSERT_EQ(*restored.intScopeFirstFinish.find(gl::packInt32Pair(5, 2)), int64_t{19});
    restored.clearDischargeableContainers();
    ASSERT_EQ(restored.intScopes.count(), 0);
    ASSERT_EQ(restored.intScopeGroups.count(), 0);
    ASSERT_EQ(restored.intScopeFirstFinish.count(), 0);
}

// The size markers of a weak step block
// (D-583) round-trip and are dischargeable.
TEST(lb_deload, size_markers_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.sizeMarkers.mint(int32_t{4});
    source.sizeMarkers.mint(int32_t{9});
    const auto dir = freshDir("test_deload_size_markers");
    const std::string chain = "size-markers";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.sizeMarkers.count(), 2);
    ASSERT_TRUE(restored.sizeMarkers.lookup(int32_t{4}) != 0);
    ASSERT_TRUE(restored.sizeMarkers.lookup(int32_t{9}) != 0);
    ASSERT_TRUE(restored.hypothesisShots.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.sizeMarkers.empty());
}

// The case-experiment cohorts of a twin block
// (D-588) round-trip and are dischargeable.
TEST(lb_deload, experiment_or_cohorts_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.experimentOrCohorts.mint(int32_t{3});
    source.experimentOrCohorts.mint(int32_t{17});
    const auto dir = freshDir("test_deload_experiment_or_cohorts");
    const std::string chain = "experiment-or-cohorts";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.experimentOrCohorts.count(), 2);
    ASSERT_TRUE(restored.experimentOrCohorts.lookup(int32_t{3}) != 0);
    ASSERT_TRUE(restored.experimentOrCohorts.lookup(int32_t{17}) != 0);
    ASSERT_TRUE(restored.sizeMarkers.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.experimentOrCohorts.empty());
}

TEST(lb_deload, integration_trial_records_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    gl::IntegrationTrialRec open;
    open.trialScope = 12;
    open.source = 41;
    open.generation = 6;
    open.integrationDepth = 1;
    open.flags = 4;
    open.groupCount = 2;
    open.groupEnd[0] = 1;
    open.groupEnd[1] = 3;
    open.gates[0] = 50;
    open.gates[1] = 51;
    open.gates[2] = 52;
    gl::IntegrationTrialRec passed = open;
    passed.trialScope = 13;
    passed.status = gl::IntegrationTrialRec::kPassed;
    passed.witnessCount = 2;
    passed.expressionCount = 1;
    const int64_t openKey = gl::packOriginKey(41, 3);
    const int64_t passedKey = gl::packOriginKey(42, 3);
    source.integrationTrials.insert(openKey, open);
    source.integrationTrials.insert(passedKey, passed);
    source.integrationTrialContents.insert(gl::packInt32Pair(13, 0), gl::packInt32Pair(0, 60));
    source.integrationTrialContents.insert(gl::packInt32Pair(13, 1), gl::packInt32Pair(2, 61));
    source.integrationTrialContents.insert(gl::packInt32Pair(13, 2),
        gl::packInt32Pair(gl::kIntegrationTrialRule, 62));
    const auto dir = freshDir("test_deload_integration_trials");
    const std::string chain = "integration-trial-storage";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.integrationTrials.count(), 2);
    const gl::IntegrationTrialRec* openBack = restored.integrationTrials.find(openKey);
    const gl::IntegrationTrialRec* passedBack = restored.integrationTrials.find(passedKey);
    ASSERT_TRUE(openBack != nullptr && passedBack != nullptr);
    ASSERT_TRUE(std::memcmp(openBack, &open, sizeof(gl::IntegrationTrialRec)) == 0);
    ASSERT_TRUE(std::memcmp(passedBack, &passed, sizeof(gl::IntegrationTrialRec)) == 0);
    ASSERT_EQ(restored.integrationTrialContents.count(), 3);
    for (int32_t i = 0; i < 3; ++i) {
        const int64_t* back = restored.integrationTrialContents.find(gl::packInt32Pair(13, i));
        const int64_t* original = source.integrationTrialContents.find(gl::packInt32Pair(13, i));
        ASSERT_TRUE(back != nullptr && original != nullptr && *back == *original);
    }
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.integrationTrials.empty());
    ASSERT_TRUE(restored.integrationTrialContents.empty());
}


TEST(lb_deload, canonical_and_application_classes_remain_separate_after_reload) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    gl::EquivalenceClass application, canonical;
    application.memberIds = {4,7};
    canonical.memberIds = {2,4,7};
    application.intEqualityLevelsMap[gl::packEqPairKey(4,7)] = {3};
    canonical.intEqualityLevelsMap = application.intEqualityLevelsMap;
    canonical.intEqualityLevelsMap[gl::packEqPairKey(2,7)] = {1,3};
    ((source).equivalenceClassesMap).assignRun(1, {application});
    ((source).canonicalEquivalenceClassesMap).assignRun(1, {canonical});
    ((source).canonicalEquivalenceClassesMap).assignRun(2, {});
    source.canonicalUses.statements.add(91,1,gl::StrSpan("a"));
    source.canonicalUses.statementMatches.forms.upsert(91,17);
    restored.canonicalUses.statements.add(92,1,gl::StrSpan("b"));
    const auto dir = freshDir("test_deload_canonical_classes");
    const std::string chain = "canonical-class-storage";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    int visits=0;
    restored.canonicalUses.statements.forEach(1,gl::StrSpan("b"),[&](int64_t){++visits;});
    ASSERT_EQ(visits,0);
    ASSERT_TRUE(restored.canonicalUses.statementMatches.forms.empty());
    ASSERT_TRUE(gl::serializeEquivalenceClass(((restored).equivalenceClassesMap).recordAt(
        ((restored).equivalenceClassesMap).lookup(1),0)) == gl::serializeEquivalenceClass(application));
    ASSERT_TRUE(gl::serializeEquivalenceClass(((restored).canonicalEquivalenceClassesMap).recordAt(
        ((restored).canonicalEquivalenceClassesMap).lookup(1),0)) == gl::serializeEquivalenceClass(canonical));
    ASSERT_TRUE(((restored).canonicalEquivalenceClassesMap).lookup(2) != 0);
    ASSERT_EQ(((restored).equivalenceClassesMap).lookup(2),0);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(((restored).canonicalEquivalenceClassesMap).empty());
    ASSERT_TRUE(((restored).equivalenceClassesMap).empty());
}


TEST(lb_deload, parked_and_queued_integration_depth_roundtrip) {
    gl::Memory memory;
    memory.setExprKey("integration-depth");
    const auto scope = ((memory).nameMap).encode("main");
    const auto sourceId = ((memory).nameMap).encode("(existence96[1,int_1_lev_2_0,3,4])");
    const auto key = gl::packOriginKey(sourceId, scope);
    const auto parkKey = gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap),
        "(in3[int_1_lev_2_0,3,marker,4])", "main");
    gl::RejectedMapIntegrationValue source;
    source.sourceExpression = ((memory).valueInterner).encode("(existence96[1,int_1_lev_2_0,3,4])");
    source.iteration = 3; source.flags = 2; source.integrationDepth = 1; source.levels = {0,2};
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedValue(((((memory).overallHashMemory)).rejectedMapIntegration),
        parkKey, source, ((memory).valueInterner), gArena);
    ((memory).sameIterationInternalMail).setDisintegrationSignal(key, false, true, 3, false, false, 1);
    const auto directory = freshDir("test_deload_integration_depth");
    memory.deloadStaticContainers(directory.string());
    ASSERT_FALSE(((memory).lbMemory).manager.resident());
    memory.ensureLoaded(directory.string());
    const auto restored = ((((memory).overallHashMemory)).rejectedMapIntegration).recordAt(
        ((((memory).overallHashMemory)).rejectedMapIntegration).lookup(parkKey), 0);
    ASSERT_EQ(restored.integrationDepth, 1);
    ASSERT_EQ(restored.levels.size(), size_t(2));
    bool dnd, aod; int32_t generation, depth;
    ((memory).sameIterationInternalMail).getDisintegrationSignal(key, dnd, aod, generation, nullptr, nullptr, &depth);
    ASSERT_EQ(depth, 1); ASSERT_EQ(generation, 3); ASSERT_TRUE(aod);
}


TEST(lb_deload, shared_expression_lists_reload_and_compact) {
    gl::GlobalMemoryManager manager; manager.init({1 << 23, 1 << 18, 2048});
    gl::LbMemory source(&manager);
    for (int i = 0; i < 120; ++i) {
        const auto row = makeExpr(i);
        ((source).intEncodedStatements).push_back(row);
        ((source).intLocalEncodedStatements).push_back(row);
        ((source).intLocalEncodedStatementsDelta).push_back(row);
        ((source).intExternalStatements).push_back(row);
    }
    const auto directory = freshDir("test_deload_shared_expressions");
    const auto files = gl::lbdeload::dumpLbMemory(source, "shared records", 0, directory, 262144);
    gl::LbMemory restored(&manager);
    gl::lbdeload::loadLbMemory(restored, "shared records", files, directory);
    ASSERT_EQ(restored.sharedExpressions.count(), 120);
    ASSERT_TRUE(&((restored).intEncodedStatements)[17] == &((restored).intLocalEncodedStatements)[17]);
    gl::LbArena scratch(&manager); restored.reshuffle(scratch);
    for (int i = 0; i < 120; ++i) ASSERT_TRUE(sameExpr(((restored).intEncodedStatements)[i], makeExpr(i)));
    gl::IntStmtView sharedView(((restored).intEncodedStatements));
    ASSERT_EQ(sharedView.size(), 120); ASSERT_FALSE(sharedView.empty());
    ASSERT_TRUE(sameExpr(sharedView[17], makeExpr(17)));
    gl::DirtyState scratchDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> flat(&scratch, &scratchDirty); flat.push_back(makeExpr(17));
    gl::IntStmtView flatView(flat); ASSERT_TRUE(sameExpr(flatView[0], sharedView[17]));
    ((restored).intEncodedStatements).clear(); ASSERT_EQ(restored.sharedExpressions.count(), 120);
    ((restored).intLocalEncodedStatements).clear(); ((restored).intLocalEncodedStatementsDelta).clear();
    ((restored).intExternalStatements).clear(); ASSERT_EQ(restored.sharedExpressions.count(), 0);
}


namespace {
    // Concatenated bytes of every file of one canonical deload image.
    std::vector<char> readDeloadImage(const std::filesystem::path& dir,
                                      const std::vector<std::string>& files) {
        std::vector<char> image;
        for (const std::string& name : files) {
            std::ifstream in(dir / name, std::ios::binary);
            ASSERT_TRUE(static_cast<bool>(in));
            image.insert(image.end(), std::istreambuf_iterator<char>(in),
                         std::istreambuf_iterator<char>());
        }
        return image;
    }
}

TEST(lb_deload, batch_byte_sharing_moves_recurring_bytes_and_keeps_canonical_images) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{32 << 20, 1 << 18});
    gl::BatchByteDictionary dictionary(&manager);
    dictionary.activate();
    gl::BatchByteCandidateRegistry candidates;
    candidates.init(&manager, 2);
    gl::ScratchArena scratch(&manager);
    {
        gl::LbMemory first(&manager), second(&manager);
        std::vector<std::string> names, rules, origins;
        for (int i = 0; i < 40; ++i) {
            names.push_back("name_" + std::to_string(i));
            rules.push_back("(implication" + std::to_string(i) + "[x_" + std::to_string(i) + "])");
            origins.push_back("origin/line/" + std::to_string(1000 + i));
        }
        for (gl::LbMemory* lb : { &first, &second }) {
            for (const std::string& s : names) lb->nameStrings.intern(gl::StrSpan(s));
            for (const std::string& s : rules) lb->ruleStrings.intern(gl::StrSpan(s));
            for (const std::string& s : origins) lb->originStrings.intern(gl::StrSpan(s));
            lb->sharedNativeKeys.intern(gl::StrSpan(rules[0]));
        }
        first.templateStrings.intern(gl::StrSpan("only-first", 10));
        int participating = 0;
        first.forEachBatchSharedStore([&](gl::BytesKeyStore&) { ++participating; });
        ASSERT_EQ(participating, 8);
        const std::string chain = "batch-byte-sharing";
        const std::filesystem::path beforeDir = freshDir("test_deload_batch_before");
        const auto beforeFiles = gl::lbdeload::dumpLbMemory(first, chain, 0, beforeDir, 1 << 18);
        const std::vector<char> beforeImage = readDeloadImage(beforeDir, beforeFiles);
        const int64_t beforeBytes = first.nameStrings.liveBytes() + first.ruleStrings.liveBytes()
            + first.originStrings.liveBytes() + first.sharedNativeKeys.liveBytes();

        first.shareBatchBytesAfterPhase1(scratch);
        first.shareBatchBytesAfterPhase3(candidates, scratch);
        second.shareBatchBytesAfterPhase3(candidates, scratch);
        ASSERT_TRUE(first.ruleStrings.view(1).ptr != second.ruleStrings.view(1).ptr);
        ASSERT_EQ(dictionary.promoteNominations(candidates), 120);
        first.shareBatchBytesAfterPhase1(scratch);
        second.shareBatchBytesAfterPhase1(scratch);
        for (int i = 0; i < 40; ++i) {
            ASSERT_EQ(first.nameStrings.view(i + 1).ptr, second.nameStrings.view(i + 1).ptr);
            ASSERT_EQ(first.ruleStrings.view(i + 1).ptr, second.ruleStrings.view(i + 1).ptr);
        }
        ASSERT_EQ(first.sharedNativeKeys.view(1).ptr, second.ruleStrings.view(1).ptr);
        const gl::StrSpan onlyFirst("only-first", 10);
        ASSERT_EQ(dictionary.referenceOf(onlyFirst, gl::coldKeyHash(onlyFirst)), 0);
        const int64_t afterBytes = first.nameStrings.liveBytes() + first.ruleStrings.liveBytes()
            + first.originStrings.liveBytes() + first.sharedNativeKeys.liveBytes();
        ASSERT_LT(afterBytes, beforeBytes);

        const std::filesystem::path afterDir = freshDir("test_deload_batch_after");
        const auto afterFiles = gl::lbdeload::dumpLbMemory(first, chain, 0, afterDir, 1 << 18);
        ASSERT_TRUE(readDeloadImage(afterDir, afterFiles) == beforeImage);

        gl::LbMemory restored(&manager);
        gl::lbdeload::loadLbMemory(restored, chain, afterFiles, afterDir);
        ASSERT_EQ(restored.templateStrings.decodeString(1), "only-first");
        for (int i = 0; i < 40; ++i) {
            ASSERT_EQ(restored.nameStrings.decodeString(i + 1), names[i]);
            ASSERT_EQ(restored.ruleStrings.decodeString(i + 1), rules[i]);
            ASSERT_EQ(restored.originStrings.decodeString(i + 1), origins[i]);
        }
        for (int i = 0; i < 40; ++i)
            ASSERT_EQ(restored.ruleStrings.view(i + 1).ptr, first.ruleStrings.view(i + 1).ptr);
    }
}

// The one-way witnesses (D-585) round-trip and are
// dischargeable.
TEST(lb_deload, one_way_witnesses_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.oneWayWitnesses.mint(int32_t{5});
    source.oneWayWitnesses.mint(int32_t{11});
    const auto dir = freshDir("test_deload_one_way_witnesses");
    const std::string chain = "one-way-witnesses";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.oneWayWitnesses.count(), 2);
    ASSERT_TRUE(restored.oneWayWitnesses.lookup(int32_t{5}) != 0);
    ASSERT_TRUE(restored.oneWayWitnesses.lookup(int32_t{11}) != 0);
    ASSERT_TRUE(restored.sizeMarkers.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.oneWayWitnesses.empty());
}

// The fired goal shots (D-892) round-trip and are
// dischargeable.
TEST(lb_deload, goal_shots_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.goalShots.mint(gl::packInt32Pair(5, 1));
    source.goalShots.mint(gl::packInt32Pair(9, 4));
    const auto dir = freshDir("test_deload_goal_shots");
    const std::string chain = "goal-shots";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.goalShots.count(), 2);
    ASSERT_TRUE(restored.goalShots.lookup(gl::packInt32Pair(5, 1)) != 0);
    ASSERT_TRUE(restored.goalShots.lookup(gl::packInt32Pair(9, 4)) != 0);
    ASSERT_TRUE(restored.goalDemandInstalls.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.goalShots.empty());
}

// The integrations prepared at an OR case for an ancestor goal's canonical
// form (D-921) round-trip and are
// dischargeable.
TEST(lb_deload, case_goal_integrations_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.caseGoalIntegrations.mint(gl::packStatementKey(7, 3));
    source.caseGoalIntegrations.mint(gl::packStatementKey(12, 5));
    const auto dir = freshDir("test_deload_case_goal_integrations");
    const std::string chain = "case-goal-integrations";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.caseGoalIntegrations.count(), 2);
    ASSERT_TRUE(restored.caseGoalIntegrations.lookup(gl::packStatementKey(7, 3)) != 0);
    ASSERT_TRUE(restored.caseGoalIntegrations.lookup(gl::packStatementKey(12, 5)) != 0);
    ASSERT_TRUE(restored.goalShots.empty());
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(gl::LbMemory::ContainerTag::CaseGoalIntegrations));
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.caseGoalIntegrations.empty());
}

// Depth-0 lemma-input counterexample witnesses recorded in a strong step block
// round-trip and are dischargeable.
TEST(lb_deload, lemma_counterexample_witnesses_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.lemmaCounterexampleWitnesses.mint(int32_t{17});
    source.lemmaCounterexampleWitnesses.mint(int32_t{42});
    const auto dir = freshDir("test_deload_lemma_counterexample_witnesses");
    const std::string chain = "lemma-counterexample-witnesses";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.lemmaCounterexampleWitnesses.count(), 2);
    ASSERT_TRUE(restored.lemmaCounterexampleWitnesses.lookup(int32_t{17}) != 0);
    ASSERT_TRUE(restored.lemmaCounterexampleWitnesses.lookup(int32_t{42}) != 0);
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(gl::LbMemory::ContainerTag::LemmaCounterexampleWitnesses));
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.lemmaCounterexampleWitnesses.empty());
}

// The catch gate rules' catcher keys and the permissions they fired
// (D-880) round-trip and are dischargeable.
TEST(lb_deload, catch_gate_tables_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.catchGateKeys.insertSorted(int32_t{7}, int32_t{3});
    source.catchGateKeys.insertSorted(int32_t{7}, int32_t{5});
    source.catchPermissions.insertSorted(gl::packInt32Pair(7, 2), int32_t{11});
    const auto dir = freshDir("test_deload_catch_gate");
    const std::string chain = "catch-gate";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    const int32_t keys = restored.catchGateKeys.lookup(int32_t{7});
    ASSERT_TRUE(keys != 0);
    ASSERT_EQ(restored.catchGateKeys.runLen(keys), 2);
    ASSERT_TRUE(restored.catchGateKeys.setContains(int32_t{7}, int32_t{5}));
    ASSERT_TRUE(restored.catchPermissions.setContains(gl::packInt32Pair(7, 2), int32_t{11}));
    restored.clearDischargeableContainers();
    ASSERT_EQ(restored.catchGateKeys.count(), 0);
    ASSERT_EQ(restored.catchPermissions.count(), 0);
}

// The inner witnesses of compound operators' integrations
// (D-886) round-trip and are dischargeable.
TEST(lb_deload, compound_internal_witnesses_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.compoundInternalWitnesses.mint(int32_t{3});
    source.compoundInternalWitnesses.mint(int32_t{17});
    const auto dir = freshDir("test_deload_compound_internal_witnesses");
    const std::string chain = "compound-internal-witnesses";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.compoundInternalWitnesses.count(), 2);
    ASSERT_TRUE(restored.compoundInternalWitnesses.lookup(int32_t{3}) != 0);
    ASSERT_TRUE(restored.compoundInternalWitnesses.lookup(int32_t{17}) != 0);
    ASSERT_TRUE(restored.oneWayWitnesses.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.compoundInternalWitnesses.empty());
}

// The goals integration rules serve
// (D-777) round-trip and are dischargeable.
TEST(lb_deload, integration_rule_goals_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.integrationRuleGoals.insert(gl::packRuleOwner(7, 1), 3);
    source.integrationRuleGoals.insert(gl::packRuleOwner(9, 4), 5);
    const auto dir = freshDir("test_deload_integration_rule_goals");
    const std::string chain = "integration-rule-goals";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.integrationRuleGoals.count(), 2);
    ASSERT_EQ(restored.integrationRuleGoals.findOr(gl::packRuleOwner(7, 1), 0), 3);
    ASSERT_EQ(restored.integrationRuleGoals.findOr(gl::packRuleOwner(9, 4), 0), 5);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.integrationRuleGoals.empty());
}

// The bracket records (the witnesses forced bracket heads minted, the
// forced bracket heads and the opened brackets, D-881)
// round-trip and are dischargeable.
TEST(lb_deload, bracket_records_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.bracketWitnesses.mint(11);
    source.bracketWitnesses.mint(3);
    source.bracketForcedHeads.mint(gl::packInt32Pair(6, 1));
    source.bracketsOpened.mint(gl::packInt32Pair(8, 1));
    source.bracketsOpened.mint(gl::packInt32Pair(12, 4));
    const auto dir = freshDir("test_deload_bracket_records");
    const std::string chain = "bracket-records";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.bracketWitnesses.count(), 2);
    ASSERT_TRUE(restored.bracketWitnesses.contains(11));
    ASSERT_TRUE(restored.bracketWitnesses.contains(3));
    ASSERT_EQ(restored.bracketForcedHeads.count(), 1);
    ASSERT_TRUE(restored.bracketForcedHeads.contains(gl::packInt32Pair(6, 1)));
    ASSERT_EQ(restored.bracketsOpened.count(), 2);
    ASSERT_TRUE(restored.bracketsOpened.contains(gl::packInt32Pair(8, 1)));
    ASSERT_TRUE(restored.bracketsOpened.contains(gl::packInt32Pair(12, 4)));
    ASSERT_TRUE(restored.markedPremiseGroups.empty());
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.bracketWitnesses.empty());
    ASSERT_TRUE(restored.bracketForcedHeads.empty());
    ASSERT_TRUE(restored.bracketsOpened.empty());
}

// Recorded implication-defined ground goal near-misses round-trip and are
// dischargeable.
TEST(lb_deload, goal_near_misses_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.goalNearMisses.mint(gl::packInt32Pair(11, 2));
    source.goalNearMisses.mint(gl::packInt32Pair(29, 7));
    const auto dir = freshDir("test_deload_goal_near_misses");
    const std::string chain = "goal-near-misses";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.goalNearMisses.count(), 2);
    ASSERT_TRUE(restored.goalNearMisses.lookup(gl::packInt32Pair(11, 2)) != 0);
    ASSERT_TRUE(restored.goalNearMisses.lookup(gl::packInt32Pair(29, 7)) != 0);
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(gl::LbMemory::ContainerTag::GoalNearMisses));
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.goalNearMisses.empty());
}

// The named values (the witnesses that a statement known at main names as the
// value of a compound operator,
// D-1038) round-trip and are
// dischargeable, like the bracket witnesses they follow.
TEST(lb_deload, named_value_ids_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    source.namedValueIds.mint(17);
    source.namedValueIds.mint(5);
    const auto dir = freshDir("test_deload_named_value_ids");
    const std::string chain = "named-value-ids";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.namedValueIds.count(), 2);
    ASSERT_TRUE(restored.namedValueIds.contains(17));
    ASSERT_TRUE(restored.namedValueIds.contains(5));
    ASSERT_TRUE(restored.bracketWitnesses.empty());
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(gl::LbMemory::ContainerTag::NamedValueIds));
    ASSERT_EQ(static_cast<int32_t>(gl::LbMemory::ContainerTag::NamedValueIds), 965);
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.namedValueIds.empty());
}
