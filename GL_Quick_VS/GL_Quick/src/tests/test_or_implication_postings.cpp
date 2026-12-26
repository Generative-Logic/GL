/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "../logical_block/statement_registry_operations.hpp"
#include "../logical_block/statement_arrivals.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <cstring>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "or_implication_processor_fixture.hpp"

#include "canonical_test_helpers.hpp"
#include "../memory_infra/or_implication_postings.hpp"
#include "../memory_infra/or_implications.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../prover.hpp"
#include "../inference/join_firing.hpp"

#include "../memory_infra/lb_deload.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
    int32_t stageReleasedSourceCohort(gl::tests::ProverFixture& analyzer,
        const std::string& source, const std::vector<std::string>& leaves,
        const std::string& scope = "main") {
        auto& memory = analyzer.body;
        ((memory).isActive) = true;
        ((memory).primedForContradiction) = true;
        ((memory).level) = 0;
        const int32_t cohort = gl::mintOrCohortId(((memory).lbStateInterner),
            ((memory).lbStateInterner).encode(gl::StrSpan(scope)),
            ((memory).lbStateInterner).encode(gl::StrSpan(source)));
        ((memory).orDisjunctCount).insert(cohort, static_cast<int>(leaves.size()));
        for (const auto& leaf : leaves) {
            const std::string wrapped = "(" + leaf + ")";
            ((memory).orPendingBranches).insertSorted(cohort,
                ((memory).lbStateInterner).encode(gl::StrSpan(wrapped)),
                gl::DecodedIdLess{&((memory).lbStateInterner)});
        }
        ((memory).orPendingLevels).insertSorted(cohort, 0,
            [](int32_t a, int32_t b) { return a < b; });
        ((memory).pendingOrReleases).mint(cohort);
        return cohort;
    }

    bool releasedSourceMainFact(gl::tests::ProverFixture& analyzer,
        const std::string& text) {
        auto& memory = analyzer.body;
        const gl::NameId original = ((memory).nameMap).lookup(text);
        if (original != 0 && ((memory).intKnownStatements).find(
                gl::StatementKey{original, gl::NameMap::MAIN_ID}) != nullptr) return true;
        for (const gl::ColdMail* mail : {&((memory).sameIterationInternalMail),
                                      &((memory).nextIterationInternalMail)}) {
            for (const auto& row : gl::decodeInternalMailStatements(*mail, ((memory).nameMap)))
                if (row.first.original == text && row.first.validityName == "main") return true;
        }
        return false;
    }
}

namespace {
    struct PostingRig {
        gl::GlobalMemoryManager manager;
        struct Init {
            Init(gl::GlobalMemoryManager& m) {
                m.init(gl::StaticMemoryConfig{8 << 20, 1 << 18});
            }
        } init{manager};
        gl::LbArena arena{&manager};
        gl::OrImplicationPostings index{&arena};
    };

    struct SourceRig {
        gl::GlobalMemoryManager manager;
        struct Init {
            Init(gl::GlobalMemoryManager& m) {
                m.init(gl::StaticMemoryConfig{8 << 20, 1 << 18});
            }
        } init{manager};
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::LbArena arena{&manager};
        gl::ScratchArena scratch{&manager};
        gl::OrImplications store{&arena, &dirty};
        gl::OrImplicationMatchIndex matching{&arena};
    };

    void publishTestCache(SourceRig& rig, int64_t key, gl::OrCanonicalCache value,
        std::initializer_list<gl::NameId> tokens = {}) {
        rig.matching.publishCache(key, value, [&](auto&& append) {
            for (gl::NameId token : tokens) append(token);
        });
    }

    std::set<int64_t> postingValues(const gl::OrImplicationMatchIndex& index,
        gl::OrPostingKind kind, int64_t key) {
        std::set<int64_t> result;
        index.postings().forEach(gl::orPostingKey(kind, key),
            [&](int64_t value) { result.insert(value); });
        return result;
    }

    std::vector<int64_t> values(const gl::OrImplicationPostings& index,
                                int64_t key) {
        std::vector<int64_t> result;
        index.forEach(key, [&](int64_t value) { result.push_back(value); });
        std::sort(result.begin(), result.end());
        return result;
    }

    void putOrClasses(gl::Memory& mb, gl::NameId scope,
        const std::vector<std::set<std::string>>& classes, bool initialize = true) {
        std::vector<char> bytes;
        std::vector<int32_t> lengths;
        for (const auto& members : classes) {
            gl::EquivalenceClass cls;
            cls.setMembersFromNames(members, ((mb).nameMap));
            const auto blob = gl::serializeEquivalenceClass(cls);
            bytes.insert(bytes.end(), blob.begin(), blob.end());
            lengths.push_back(static_cast<int32_t>(blob.size()));
        }
        ((mb).equivalenceClassesMap).inner().assignRun(scope, bytes.data(),
            lengths.data(), static_cast<int32_t>(lengths.size()));
        if(initialize) seedFixtureCanonicalClasses(mb);
    }

    std::string orViewText(gl::Memory& mb, const gl::OrImplicationMatchIndex& index,
        gl::OrViewIdentity identity) {
        const int32_t* id = index.viewIds.find(identity);
        assert(id != nullptr && *id >= 0);
        const auto* cache = index.caches().find(index.views[*id].cacheKey);
        assert(cache != nullptr && cache->templateId != 0);
        return ((mb).nameMap).decode(index.views[*id].canonicalId);
    }

    const gl::OrCanonicalCache& orViewCache(const gl::OrImplicationMatchIndex& index,
        gl::OrViewIdentity identity) {
        const int32_t* id = index.viewIds.find(identity);
        assert(id != nullptr && *id >= 0);
        const auto* cache = index.caches().find(index.views[*id].cacheKey);
        assert(cache != nullptr && cache->templateId != 0);
        return *cache;
    }

    // Deposit through the canonical door at main with the given mail status
    // (0 local, 3 mailed), level 0.
    void depositAtMain(gl::tests::ProverFixture& analyzer, const char* expr, int status) {
        const int lv[1] = { 0 };
        const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        analyzer.statementMemory.addExprToMemoryBlock(
            gl::StrSpan(expr, static_cast<int32_t>(std::strlen(expr))),
            analyzer.body, 0, status, lv, 1, origin, -1, -1,
            gl::StrSpan("main", 4), /*doNotDisintegrate=*/true,
            /*allowOrDisintegration=*/false, nullptr);
    }
}

namespace {
    std::string symmetricSourceOperator(gl::tests::ProverFixture& analyzer) {
        return analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in2[u_1,u_2,u_3])", "(=[u_1,u_2])", "(in2[u_2,u_1,u_3])"}, 3);
    }

    int64_t putFiringFact(gl::tests::ProverFixture& analyzer, const std::string& text,
        const std::string& scope = "main", bool source = false, bool local = true,
        int level = 0) {
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0), &dirty);
        const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
        analyzer.statementMemory.addStatement(gl::StrSpan(text), analyzer.body, local, &level, 1,
            origin, gl::StrSpan(scope), rows, source);
        return gl::packInt32Pair(((analyzer.body).nameMap).lookup(text),
            ((analyzer.body).nameMap).lookup(scope));
    }
    std::vector<gl::ExpressionWithValidity> firingHeads(gl::tests::ProverFixture& analyzer,
        const gl::ColdMail& mail) {
        const auto decoded = gl::makeHeapMail(mail, ((analyzer.body).nameMap),
            ((analyzer.body).originInterner));
        std::vector<gl::ExpressionWithValidity> heads;
        for (const auto& item : decoded.statements) heads.push_back(std::get<0>(item));
        return heads;
    }
}

TEST(or_implication_firing, binary_both_arrival_orders_retire_without_hash_rules) {
    for (bool factFirst : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
        const std::string source = "(" + name + "[a,N])";
        if (factFirst) putFiringFact(analyzer, "!(in[a,N])");
        const auto key = putFiringFact(analyzer, source, "main", true);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, ((analyzer.body).sameIterationInternalMail));
        if (!factFirst) {
            ASSERT_TRUE(((analyzer.body).sameIterationInternalMail).statementsEmpty());
            putFiringFact(analyzer, "!(in[a,N])");
            analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, ((analyzer.body).sameIterationInternalMail));
        }
        const auto heads = firingHeads(analyzer, ((analyzer.body).sameIterationInternalMail));
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, std::string("(in[N,a])"));
        ASSERT_EQ(heads[0].validityName, std::string("main"));
        ASSERT_TRUE(((analyzer.body).orImplications).find(key) == nullptr);
        ASSERT_EQ(((((analyzer.body).overallHashMemory)).originals).count(), 0);
        ASSERT_TRUE(!((analyzer.body).sameIterationInternalMail).exprOriginMapEmpty());
    }
}

TEST(or_implication_firing, residual_continues_with_disintegration_suppressed) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const auto key = putFiringFact(analyzer, "(" + name + "[a,b,c,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])");
    auto& mb = analyzer.body;
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{1});
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
    bool dnd, aod, rh, continuation;
    int32_t iteration;
    const auto mailKey = gl::packInt32Pair(((mb).nameMap).lookup(heads[0].original), gl::NameMap::MAIN_ID);
    ((mb).sameIterationInternalMail).getDisintegrationSignal(mailKey, dnd, aod, iteration, &rh, &continuation);
    ASSERT_TRUE(continuation && !aod);
    ((mb).sameIterationInternalMail).setDisintegrationSignal(mailKey, true, false, iteration);
    ((mb).intToBeProved).assignSet(gl::packInt32Pair(((mb).nameMap).encode("(in[unrelated,N])"),
        gl::NameMap::MAIN_ID), nullptr, 0);
    analyzer.logicBlockOperations.standardProcessing(mb, nullptr, ((mb).sameIterationInternalMail),
        ((mb).nextIterationInternalMail), -1);
    ASSERT_TRUE(((mb).orImplications).find(mailKey) != nullptr);
    ASSERT_TRUE(!analyzer.orImplicationProcessor.activateOrImplicationContinuation(mb,
        gl::StrSpan("(or_missing[a])", 15), gl::NameMap::MAIN_ID));
    ((mb).sameIterationInternalMail).clear();
    putFiringFact(analyzer, "!(in[b,N])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto final = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(final.size(), size_t{1});
    ASSERT_EQ(final[0].original, std::string("(in[c,N])"));
    ASSERT_EQ(((((mb).overallHashMemory)).originals).count(), 0);
}

TEST(or_implication_firing, sibling_scopes_stay_separate_and_parent_survives) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto left = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "left");
    const auto right = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "right");
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const auto key = putFiringFact(analyzer, "(" + name + "[a,b,c,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])", ((mb).nameMap).decode(left));
    putFiringFact(analyzer, "!(in[b,N])", ((mb).nameMap).decode(right));
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{2});
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    for (const auto& head : heads) {
        ASSERT_TRUE(head.original != "(in[c,N])");
        ASSERT_TRUE(head.validityName != "main");
    }
    ((mb).sameIterationInternalMail).clear();
    putFiringFact(analyzer, "!(in[a,N])");
    putFiringFact(analyzer, "!(in[b,N])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
    const auto last = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(last.size(), size_t{1});
    ASSERT_EQ(last[0].original, std::string("(in[c,N])"));
    ASSERT_EQ(last[0].validityName, std::string("main"));
}

TEST(or_implication_firing, refuted_branch_scope_selects_no_reduction) {
    // A refuter in an OR branch fires there while the branch lives; once the
    // branch's case is refuted at main, the branch selects nothing and is
    // staged for the dead-branch drain.
    for (bool refuted : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const auto branch = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,
            "ordis_(or9[1,7,3,2])_((in[d,N]))");
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
        analyzer.orRuleCompiler.preMintReducedOrs();
        const auto key = putFiringFact(analyzer, "(" + name + "[a,b,c,N])", "main", true);
        if (refuted) putFiringFact(analyzer, "!(in[d,N])");
        putFiringFact(analyzer, "!(in[a,N])", ((mb).nameMap).decode(branch));
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
        if (refuted) {
            ASSERT_TRUE(heads.empty());
            ASSERT_TRUE(((mb).pendingDeadOrBranches).lookup(branch) != 0);
        } else {
            ASSERT_EQ(heads.size(), size_t{1});
            ASSERT_EQ(heads[0].validityName, ((mb).nameMap).decode(branch));
            ASSERT_TRUE(((mb).pendingDeadOrBranches).lookup(branch) == 0);
        }
        ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    }
}

TEST(or_implication_firing, external_source_needs_local_fact_and_all_refuted_yields_opposite) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const auto key = putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
    putFiringFact(analyzer, "!(in[a,N])", "main", false, false);
    auto& mb = analyzer.body;
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    putFiringFact(analyzer, "!(in[N,a])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{1});
    ASSERT_EQ(heads[0].original, std::string("(in[a,N])"));
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
}

// In an incubator batch that disintegrates, the block's own OR source whose
// disjunct a mailed fact refutes deposits the remaining disjunct with the
// disintegration on; in the anchor block it stays off (D-29,
// D-917).
TEST(or_implication_firing, local_source_with_external_fact_disintegrates_its_remaining_disjunct) {
    for (const bool anchor : { false, true }) {
        gl::tests::ProverFixture analyzer(std::string("IncubatorGauss3"));
        ASSERT_TRUE(analyzer.parameters.incubator_mode);
        ASSERT_FALSE(analyzer.parameters.ban_disintegration);
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        mb.setExprKey(anchor ? "(" + analyzer.anchorInfo.name + "[1])" : std::string("__contradiction__(in[a,N])"));
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
        const auto key = putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, true);
        putFiringFact(analyzer, "!(in[a,N])", "main", false, false);
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, std::string("(in[N,a])"));
        ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
        bool dnd = false;
        bool aod = false;
        int32_t iteration = -1;
        const auto mailKey = gl::packInt32Pair(((mb).nameMap).lookup(heads[0].original), gl::NameMap::MAIN_ID);
        ((mb).sameIterationInternalMail).getDisintegrationSignal(mailKey, dnd, aod, iteration);
        ASSERT_EQ(dnd, anchor);
    }
}

TEST(or_implication_firing, primed_incubator_forces_positive_existence_disjunct_even_when_banned) {
    for (const int mode : { 0, 1, 2, 3 }) {
        // mode 0: primed non-anchor + positive compiled existence head -> unpackForced == true
        // mode 1: not primed -> unpackForced == false
        // mode 2: anchor block -> unpackForced == false
        // mode 3: positive non-existence head -> unpackForced == false
        gl::tests::ProverFixture analyzer(std::string("IncubatorFTA1"));
        ASSERT_TRUE(analyzer.parameters.incubator_mode);
        ASSERT_TRUE(analyzer.parameters.ban_disintegration);
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const bool isAnchor = (mode == 2);
        mb.setExprKey(isAnchor ? "(" + analyzer.anchorInfo.name + "[1])" : std::string("__contradiction__!(=[a,b])"));
        mb.primedForContradiction = (mode != 1);

        gl::CompiledDefinitionFixture::addCompoundOperator(analyzer.definitions, "testEx");
        const std::string expectedHead = (mode == 3)
            ? std::string("(in[a,N])")
            : std::string("(testEx[a,b,c,d])");
        std::string exactSource;
        if (mode == 3) {
            const std::string exactOrName = analyzer.orRuleCompiler.findOrMintOrOperator(
                { "(=[u_3,u_4])", "(in[u_1,u_2])" }, 4);
            exactSource = "(" + exactOrName + "[a,N,p,q])";
        } else {
            const std::string exactOrName = analyzer.orRuleCompiler.findOrMintOrOperator(
                { "(=[u_5,u_6])", "(testEx[u_1,u_2,u_3,u_4])" }, 6);
            exactSource = "(" + exactOrName + "[a,b,c,d,p,q])";
        }
        putFiringFact(analyzer, exactSource, "main", true, false);
        putFiringFact(analyzer, "!(=[p,q])", "main", false, true);

        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.sameIterationInternalMail);
        const auto heads = firingHeads(analyzer, mb.sameIterationInternalMail);
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, expectedHead);
        const int64_t mailKey = gl::packInt32Pair(mb.nameMap.lookup(heads[0].original), gl::NameMap::MAIN_ID);
        bool dnd = false;
        bool aod = false;
        bool rh = false;
        bool continuation = false;
        bool forced = false;
        int32_t iteration = -1;
        int32_t integrationDepth = -1;
        mb.sameIterationInternalMail.getDisintegrationSignal(
            mailKey, dnd, aod, iteration, &rh, &continuation, &integrationDepth, &forced);
        ASSERT_EQ(forced, mode == 0);
    }
}

TEST(or_implication_firing, primed_incubator_skips_forcing_anchor_only_or_witnessed_existence) {
    for (const int mode : { 0, 1, 2 }) {
        // mode 0: anchor-only existence -> forced == false, impliedRefusable == true
        // mode 1: non-anchor already-witnessed existence -> forced == false, impliedRefusable == true
        // mode 2: non-anchor unwitnessed existence -> forced == true, impliedRefusable == true
        gl::tests::ProverFixture analyzer(std::string("IncubatorFTA1"));
        ASSERT_TRUE(analyzer.parameters.incubator_mode);
        ASSERT_TRUE(analyzer.parameters.ban_disintegration);
        analyzer.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::addCompoundOperator(analyzer.definitions, "testEx");

        gl::Memory anchorMb;
        anchorMb.setExprKey("(" + analyzer.anchorInfo.name + "[1,2,3,4])");

        gl::Memory& mb = analyzer.body;
        mb.parentMemory = &anchorMb;
        mb.setExprKey("__contradiction__!(=[a,b])");
        mb.primedForContradiction = true;

        const std::string exactOrName = analyzer.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_5,u_6])", "(testEx[u_1,u_2,u_3,u_4])" }, 6);
        const std::string expectedHead = (mode == 0)
            ? std::string("(testEx[1,2,3,4])")
            : std::string("(testEx[a,b,c,d])");
        const std::string exactSource = (mode == 0)
            ? ("(" + exactOrName + "[1,2,3,4,p,q])")
            : ("(" + exactOrName + "[a,b,c,d,p,q])");

        if (mode == 1) {
            putFiringFact(analyzer, "(in2[a,w_prev,b])", "main", false, false);
            putFiringFact(analyzer, "(in2[w_prev,d,c])", "main", false, false);
        }
        putFiringFact(analyzer, exactSource, "main", true, false);
        putFiringFact(analyzer, "!(=[p,q])", "main", false, true);

        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.sameIterationInternalMail);
        const auto heads = firingHeads(analyzer, mb.sameIterationInternalMail);
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, expectedHead);
        const int64_t mailKey = gl::packInt32Pair(mb.nameMap.lookup(heads[0].original), gl::NameMap::MAIN_ID);
        bool dnd = false, aod = false, rh = false, continuation = false;
        bool forced = false, impliedRefusable = false;
        int32_t iteration = -1, integrationDepth = -1;
        mb.sameIterationInternalMail.getDisintegrationSignal(
            mailKey, dnd, aod, iteration, &rh, &continuation, &integrationDepth,
            &forced, &impliedRefusable);
        ASSERT_TRUE(impliedRefusable);
        ASSERT_EQ(forced, mode == 2);
        mb.parentMemory = nullptr;
    }
}

TEST(or_implication_firing, primed_incubator_skips_forcing_existence_with_bounded_witness) {
    const char* args[] = { "it_0_lev_2_1", "int_0_lev_2_1", "force_lev_2_1", "x" };
    for (int mode = 0; mode < 4; ++mode) {
        gl::tests::ProverFixture analyzer(std::string("IncubatorGauss3"));
        ASSERT_TRUE(analyzer.parameters.incubator_mode);
        ASSERT_FALSE(analyzer.parameters.ban_disintegration);
        analyzer.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::addCompoundOperator(analyzer.definitions, "testEx");

        gl::Memory anchorMb;
        anchorMb.setExprKey("(" + analyzer.anchorInfo.name + "[1,2,3,4])");

        gl::Memory& mb = analyzer.body;
        mb.parentMemory = &anchorMb;
        const std::string arg = args[mode];
        const std::string expectedHead = "(testEx[a," + arg + ",c,d])";
        mb.setExprKey("__contradiction__" + expectedHead);
        mb.primedForContradiction = true;

        const std::string exactOrName = analyzer.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_5,u_6])", "(testEx[u_1,u_2,u_3,u_4])" }, 6);
        const std::string exactSource = "(" + exactOrName + "[a," + arg + ",c,d,p,q])";

        putFiringFact(analyzer, exactSource, "main", true, /*local=*/false);
        putFiringFact(analyzer, "!(=[p,q])", "main", false, /*local=*/true);

        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.sameIterationInternalMail);
        const auto heads = firingHeads(analyzer, mb.sameIterationInternalMail);
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, expectedHead);
        const int64_t mailKey = gl::packInt32Pair(mb.nameMap.lookup(heads[0].original), gl::NameMap::MAIN_ID);
        bool dnd = false, aod = false, rh = false, continuation = false;
        bool forced = false, impliedRefusable = false;
        int32_t iteration = -1, integrationDepth = -1;
        mb.sameIterationInternalMail.getDisintegrationSignal(
            mailKey, dnd, aod, iteration, &rh, &continuation, &integrationDepth,
            &forced, &impliedRefusable);
        ASSERT_FALSE(dnd);
        ASSERT_TRUE(aod);
        ASSERT_EQ(forced, mode >= 2);
        ASSERT_TRUE(impliedRefusable);
        mb.parentMemory = nullptr;
    }
}

TEST(or_implication_firing, equality_only_arrival_rewrites_whole_source_and_records_bridge) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    putFiringFact(analyzer, "(" + name + "[b,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])");
    auto& mb = analyzer.body;
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    putFiringFact(analyzer, "(=[a,b])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{1});
    ASSERT_EQ(heads[0].original, std::string("(in[N,a])"));
    const auto history = gl::decodeOriginMapSorted(((mb).exprOriginMap), ((mb).originInterner));
    bool bridge = false;
    for (const auto& entry : history)
        if (entry.first.first == "(" + name + "[a,N])")
            for (const auto& row : entry.second)
                if (row.first == "equality1") bridge = true;
    ASSERT_TRUE(bridge);
    ASSERT_EQ(((((mb).overallHashMemory)).originals).count(), 0);
}

TEST(or_implication_firing, canonical_twin_rechecks_previously_nonlocal_source) {
  for (bool descendant : {false, true}) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto first = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_3])", "(in[u_2,u_3])"}, 3);
    const auto second = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_3])", "(in[u_3,u_2])"}, 3);
    ASSERT_TRUE(first != second);
    const std::string earlier = "(" + std::min(first, second) + "[a,c,N])";
    const std::string later = "(" + std::max(first, second) + "[a,c,N])";
    const auto earlierKey = putFiringFact(analyzer, earlier, "main", true, false);
    const auto laterKey = putFiringFact(analyzer, later, "main", true, true);
    const auto scope = descendant
        ? ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "child") : gl::NameMap::MAIN_ID;
    const std::string validity = ((mb).nameMap).decode(scope);
    putFiringFact(analyzer, "!(in[b,N])", validity, false, false);
    putFiringFact(analyzer, "(=[a,b])", validity, false, false);
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    const auto* canonical = ((mb).intKnownStatements).find(
        gl::StatementKey{((mb).nameMap).lookup("!(in[a,N])"), scope});
    ASSERT_TRUE(canonical != nullptr && canonical->local);
    ASSERT_EQ(heads.size(), size_t{2});
    ASSERT_TRUE(std::find(heads.begin(), heads.end(),
        gl::ExpressionWithValidity{"(in[c,N])", validity}) != heads.end());
    ASSERT_TRUE(std::find(heads.begin(), heads.end(),
        gl::ExpressionWithValidity{"(in[N,c])", validity}) != heads.end());
    ASSERT_EQ(((mb).orImplications).find(earlierKey) != nullptr, descendant);
    ASSERT_EQ(((mb).orImplications).find(laterKey) != nullptr, descendant);
    ASSERT_EQ(((((mb).overallHashMemory)).originals).count(), 0);
    ((mb).sameIterationInternalMail).clear();
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
  }
}

TEST(or_implication_firing, equality_refuters_use_the_same_normal_form_as_or_leaves) {
    for (bool negativeLeaf : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        auto& mb = analyzer.body;
        const std::string leaf = negativeLeaf ? "!(=[u_1,u_2])" : "(=[u_1,u_2])";
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {leaf, "(in[u_3,u_4])"}, 4);
        putFiringFact(analyzer, "(" + name + "[a,c,d,N])", "main", true);
        putFiringFact(analyzer, negativeLeaf ? "(=[b,c])" : "!(=[b,c])");
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
        putFiringFact(analyzer, "(=[a,b])");
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
        ASSERT_EQ(heads.size(), size_t{1});
        ASSERT_EQ(heads[0].original, std::string("(in[d,N])"));
        ASSERT_EQ(heads[0].validityName, std::string("main"));
        ASSERT_EQ(((((mb).overallHashMemory)).originals).count(), 0);
        const auto history = gl::decodeOriginMapSorted(((mb).exprOriginMap), ((mb).originInterner));
        bool refuterBridge = false;
        for (const auto& entry : history) {
            if (entry.first.first != (negativeLeaf ? "(=[a,a])" : "!(=[a,c])")) continue;
            for (const auto& row : entry.second)
                if (row.first == "equality1") refuterBridge = true;
        }
        ASSERT_TRUE(refuterBridge);
    }
}

TEST(or_implication_matching, shared_chooser_initial_classes_and_signed_views) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    putOrClasses(mb, main, {{"a", "b"}});
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const auto fact = ((mb).nameMap).encode("!(p[a])");
    const auto positive = ((mb).nameMap).encode("(p[b])");
    const auto source = ((mb).nameMap).encode("(orFixture[b])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(source, main), main, 0);
    const gl::OrViewIdentity factView = gl::OrViewIdentity::knownFact(gl::packInt32Pair(fact, main), main);
    const gl::OrViewIdentity positiveView = gl::OrViewIdentity::knownFact(gl::packInt32Pair(positive, main), main);
    const int32_t before = ((mb).intKnownStatements).count();
    const int32_t watcher = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    const int32_t known = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, factView, fact);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, positiveView, positive);
    const gl::OrViewIdentity duplicate = gl::OrViewIdentity::sourceLeaf(watch.owner, main, 1);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, duplicate, raw);
    // !(p[b]) and !(p[a]) share the entry of !(p[a]); (p[b]) has its own.
    ASSERT_EQ(index.caches().count(), 2);
    ASSERT_EQ(index.liveViews, 4);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    ASSERT_EQ(orViewText(mb, index, factView), std::string("!(p[a])"));
    ASSERT_EQ(orViewText(mb, index, positiveView), std::string("(p[a])"));
    const auto* cache = index.caches().find(index.views[watcher].cacheKey);
    const auto* knownCache = index.caches().find(index.views[known].cacheKey);
    ASSERT_EQ(cache->templateId, knownCache->templateId);
    ASSERT_EQ(((mb).intKnownStatements).count(), before);
    ASSERT_TRUE(index.classScopesBuilt);
}

TEST(or_implication_matching, equality_rekeys_shared_cache_once_and_respects_tokens) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const auto other = ((mb).nameMap).encode("!(p[bb])");
    const auto predicateOnly = ((mb).nameMap).encode("!(b[z])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {watch.owner, main, 1}, raw);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {gl::packInt32Pair(other, main), main, -1}, other);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {gl::packInt32Pair(predicateOnly, main), main, -1}, predicateOnly);
    putOrClasses(mb, main, {{"a", "b"}, {"x", "y"}});
    for (const char* token : {"a", "b", "b", "x", "y"})
        gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode(token), main);
    ASSERT_EQ(index.dirtyCaches.count(), 1);
    // A newly attached owner finds the entry of its current form; the drain
    // then moves the dirty entry's users into that same entry.
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {watch.owner, main, 2}, raw);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 1);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    ASSERT_EQ(orViewText(mb, index, {gl::packInt32Pair(other, main), main, -1}),
        std::string("!(p[bb])"));
    ASSERT_EQ(orViewText(mb, index, {gl::packInt32Pair(predicateOnly, main), main, -1}),
        std::string("!(b[z])"));
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
}

TEST(or_implication_matching, descendant_class_projects_both_sides_without_parent_rewrite) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "or_match_child");
    const auto sibling = ((mb).nameMap).encodePush(main, "or_match_sibling");
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const auto fact = ((mb).nameMap).encode("!(p[a])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    const gl::OrViewIdentity known = gl::OrViewIdentity::knownFact(gl::packInt32Pair(fact, main), main);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, known, fact);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {watch.owner, sibling, 0}, raw);
    putOrClasses(mb, child, {{"a", "b"}});
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode("a"), child);
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode("b"), child);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[b])"));
    ASSERT_EQ(orViewText(mb, index, {watch.owner, child, 0}), std::string("!(p[a])"));
    ASSERT_EQ(orViewText(mb, index, {known.owner, child, -1}), std::string("!(p[a])"));
    ASSERT_EQ(orViewText(mb, index, {watch.owner, sibling, 0}), std::string("!(p[b])"));
    ASSERT_EQ(index.liveViews, 5);
}

TEST(or_implication_matching, old_descendant_classes_and_intermediate_dependency_wakeup) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    auto& index = ((mb).orImplicationMatches);
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "or_match_child");
    const auto grandchild = ((mb).nameMap).encodePush(child, "or_match_grandchild");
    putOrClasses(mb, main, {{"c", "d"}});
    putOrClasses(mb, child, {{"b", "c"}});
    putOrClasses(mb, grandchild, {{"a", "b"}});
    const auto raw = ((mb).nameMap).encode("!(p[d])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[c])"));
    ASSERT_EQ(orViewText(mb, index, {watch.owner, child, 0}), std::string("!(p[b])"));
    ASSERT_EQ(orViewText(mb, index, {watch.owner, grandchild, 0}), std::string("!(p[a])"));
    // A consolidated bridge has no intermediate token; the maintained-view
    // refresh must invalidate descendants without creating application scopes.
    index.built = true;
    gl::EquivalenceClass extended;
    extended.setMembersFromNames({"0", "b", "c"}, ((mb).nameMap));
    mb.assignClassesById(child, {extended});
    ana.equivalenceProcessor.refreshCanonicalClasses(mb, child);
    std::vector<int64_t> applicationScopes;
    index.postings().forEach(gl::orPostingKey(gl::OrPostingKind::ClassScopes,
        ((mb).nameMap).lookup("d")), [&](int64_t scope) { applicationScopes.push_back(scope); });
    ASSERT_TRUE(applicationScopes == std::vector<int64_t>{main});
    for (const char* token : {"0", "b", "c"})
        gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode(token), child);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 2);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[c])"));
    ASSERT_EQ(orViewText(mb, index, {watch.owner, grandchild, 0}), std::string("!(p[0])"));
}

TEST(or_implication_matching, class_change_without_moved_representative_keeps_cache_clean) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    auto& index = ((mb).orImplicationMatches);
    const auto main = gl::NameMap::MAIN_ID;
    putOrClasses(mb, main, {{"a", "b"}});
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    index.built = true;
    // A larger member joins: the class changes, the representative a stays.
    gl::EquivalenceClass joined;
    joined.setMembersFromNames({"a", "b", "z"}, ((mb).nameMap));
    mb.assignClassesById(main, {joined});
    ana.equivalenceProcessor.refreshCanonicalClasses(mb, main);
    ASSERT_EQ(index.dirtyCaches.count(), 0);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    // A smaller member joins: the representative of a and b moves to 0.
    gl::EquivalenceClass moved;
    moved.setMembersFromNames({"0", "a", "b", "z"}, ((mb).nameMap));
    mb.assignClassesById(main, {moved});
    ana.equivalenceProcessor.refreshCanonicalClasses(mb, main);
    ASSERT_EQ(index.dirtyCaches.count(), 1);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 1);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[0])"));
}

TEST(or_implication_matching, lookup_canonicalization_preserves_dependencies_and_locality) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = true;
    auto& mb = ana.body;
    const auto main = mb.nameMap.encode("main");
    depositAtMain(ana, "(=[b,a])", 0);
    depositAtMain(ana, "(=[e,b])", 3);
    const auto child = mb.nameMap.encodePush(main, "lookup_child");
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    gl::ScratchArena arena{&gl::staticMemory()};
    for (const auto scope : {main, child}) {
        for (const char* text : {"!(p[e,b])", "(=[e,z])", "!(=[e,z])",
                                 "(p[a])", "(AnchorProbe[e])"}) {
            gl::ScratchScope window(arena);
            const auto original = mb.nameMap.encode(text);
            gl::WatchBridge full, lookup;
            int levels[256] = {7};
            int32_t count = 1;
            ana.watchProcessor.canonicalWatchFormAt(mb, original, scope,
                arena, full, levels, count, 256, true);
            int32_t emptyCount = 0;
            ana.watchProcessor.canonicalWatchFormAt(mb, original, scope,
                arena, lookup, nullptr, emptyCount, 0, true, false);
            ASSERT_EQ(lookup.changed, full.changed);
            ASSERT_EQ(lookup.text.toStdString(), full.text.toStdString());
            ASSERT_EQ(lookup.eqN, full.eqN);
            ASSERT_EQ(lookup.localEquality, full.localEquality);
            ASSERT_EQ(emptyCount, 0);
            for (int32_t i = 0; i < full.eqN; ++i) {
                ASSERT_EQ(lookup.eqText[i].toStdString(), full.eqText[i].toStdString());
                ASSERT_TRUE(full.eqScope[i].len > 0);
                ASSERT_EQ(lookup.eqScope[i].len, 0);
            }
            if (full.changed) {
                ASSERT_TRUE(full.eqN > 0);
                ASSERT_TRUE(full.localEquality);
                ASSERT_TRUE(count > 1);
            } else {
                ASSERT_EQ(full.eqN, 0);
                ASSERT_EQ(count, 1);
                ASSERT_EQ(levels[0], 7);
            }
        }
    }
}

// The representative stays, but a mailed direct equality makes the member's
// rewrite non-local: the rebuild records the new locality and the OR entry is
// dirtied through the spelling's rewritten token e (change bit 16), so the
// spelling is matched again and a firing reads its new locality.
TEST(or_implication_matching, changed_rewrite_locality_marks_cache_stale) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = true;
    auto& mb = ana.body;
    auto& index = ((mb).orImplicationMatches);
    const auto main = ((mb).nameMap).encode("main");
    depositAtMain(ana, "(=[b,a])", 0);   // local equality -> class {a,b}
    depositAtMain(ana, "(=[e,b])", 3);   // mailed: e joins through b; e -> a is local through (=[b,a])
    const auto raw = ((mb).nameMap).encode("!(p[e])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    const auto canonical = ((mb).nameMap).lookup("!(p[a])");
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::rewriteLocalAt(ana.orImplicationProcessor, mb, raw, main, canonical));
    const int64_t eKey = gl::packStatementKey(((mb).nameMap).lookup("e"), main);
    ASSERT_TRUE(gl::canonicalRecordLocal(*mb.lbMemory.canonicalMemberRepresentatives.find(eKey)));
    index.built = true;
    index.changedViews.resetToFresh();
    depositAtMain(ana, "(=[e,a])", 3);   // mailed direct row: e -> a turns non-local
    ana.equivalenceProcessor.refreshCanonicalClasses(mb, main);
    ASSERT_FALSE(gl::canonicalRecordLocal(*mb.lbMemory.canonicalMemberRepresentatives.find(eKey)));
    ASSERT_EQ(index.dirtyCaches.count(), 1);
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 1);
    ASSERT_TRUE(index.changedViews.contains(watch));
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::rewriteLocalAt(ana.orImplicationProcessor, mb, raw, main, canonical));
}

TEST(or_implication_matching, erased_cache_has_no_token_wakeup_or_stale_projection) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "or_match_child");
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    const int32_t first = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    const int32_t second = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, {watch.owner, main, 1}, raw);
    putOrClasses(mb, child, {{"a", "b"}});
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode("b"), child);
    index.eraseView(first, gl::genScratchArenas().forSlot(0));
    ASSERT_TRUE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::TokenCaches, ((mb).nameMap).lookup("b"))));
    index.eraseView(second, gl::genScratchArenas().forSlot(0));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::TokenCaches, ((mb).nameMap).lookup("b"))));
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(index.liveViews, 0);
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index);
    ASSERT_EQ(index.deadCaches, 0);
    ASSERT_EQ(index.liveViews, 2);
    index.clear();
    ASSERT_EQ(index.liveBytes(), int64_t{0});
}

TEST(or_implication_matching, retired_cache_recreated_before_dirty_drain) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    const auto raw = ((mb).nameMap).encode("!(p[b])");
    const gl::OrViewIdentity watch = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(raw, main), main, 0);
    const int32_t id = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    putOrClasses(mb, main, {{"a", "b"}});
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).encode("b"), main);
    ASSERT_EQ(index.dirtyCaches.count(), 1);
    index.eraseView(id, gl::genScratchArenas().forSlot(0));
    gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, watch, raw);
    ASSERT_EQ(orViewText(mb, index, watch), std::string("!(p[a])"));
    // The retired entry of !(p[b]) stays dead; its queued update finds nothing.
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index), 0);
    ASSERT_EQ(index.liveViews, 1);
    ASSERT_EQ(index.deadCaches, 1);
    ASSERT_FALSE(index.cacheLive(gl::packInt32Pair(raw, main)));
}

// Premise-born OR marks (D-528): only a marked,
// collected OR answers true; an unmarked OR source and a missing key are
// defined misses.
TEST(or_implications_admission, unconditional_ordis_mark_is_per_collected_key) {
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::CollectedArena collected(&arena);
    const std::string marked = "(or97[a,N])";
    const std::string plain = "(or98[a,N])";
    collected.markOrSource(gl::StrSpan(marked));
    collected.markOrSource(gl::StrSpan(plain));
    ASSERT_FALSE(collected.isUnconditionalOrdis(gl::StrSpan(marked)));
    collected.markUnconditionalOrdis(gl::StrSpan(marked));
    ASSERT_TRUE(collected.isUnconditionalOrdis(gl::StrSpan(marked)));
    ASSERT_TRUE(collected.isOrSource(gl::StrSpan(marked)));
    ASSERT_FALSE(collected.isUnconditionalOrdis(gl::StrSpan(plain)));
    const std::string missing = "(in[a,N])";
    ASSERT_FALSE(collected.isUnconditionalOrdis(gl::StrSpan(missing)));
}

TEST(or_implications_admission, intent_survives_collection_without_registering_a_source) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::CollectedArena collected(&arena);
    const std::string ordinary = "(in[a,N])";
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "!(in[u_2,u_1])"}, 2);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const std::string source = "(" + name + "[a,N])";
    collected.ensureKey(gl::StrSpan(ordinary));
    ASSERT_FALSE(collected.isOrSource(gl::StrSpan(ordinary)));
    ASSERT_FALSE(collected.isOrSource(gl::StrSpan(source)));
    collected.markOrSource(gl::StrSpan(source));
    ASSERT_TRUE(collected.isOrSource(gl::StrSpan(source)));
    gl::DisintProducts products(&arena);
    analyzer.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), analyzer.body, -1,
        true, gl::StrSpan("main", 4), products, false, false, nullptr, 0, false);
    ASSERT_TRUE(products.orSources.contains(gl::StrSpan(source), gl::StrSpan("main", 4)));
    ASSERT_FALSE(products.orSources.contains(gl::StrSpan(ordinary), gl::StrSpan("main", 4)));
    ASSERT_EQ(((analyzer.body).orImplications).sources.count(), 0);
}

TEST(or_implications_admission, finalized_nonlocal_or_keeps_polarity_order_and_levels) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "!(in[u_2,u_1])"}, 2);
    const std::string source = "(" + name + "[a,N])";
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {3, 5};
    analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, false, levels, 2,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
    ASSERT_EQ(out.size(), 0);
    ASSERT_EQ(((mb).orImplications).sources.count(), 1);
    const int64_t key = gl::packInt32Pair(((mb).nameMap).lookup(source), gl::NameMap::MAIN_ID);
    const auto* row = ((mb).orImplications).find(key);
    ASSERT_TRUE(row != nullptr);
    ASSERT_EQ(row->leafCount, 2);
    ASSERT_EQ(row->flags & gl::OrImplications::Local, uint32_t{0});
    ASSERT_EQ(((mb).nameMap).decode(((mb).orImplications).leaves[row->leafStart].literalId),
        std::string("(in[a,N])"));
    ASSERT_EQ(((mb).nameMap).decode(((mb).orImplications).leaves[row->leafStart + 1].complementId),
        std::string("(in[N,a])"));
    ASSERT_EQ(((mb).orImplications).levels[row->levelStart], 3);
    ASSERT_EQ(((mb).orImplications).levels[row->levelStart + 1], 5);
    const auto encoded = gl::encodeExpression(gl::StrSpan(source), gl::StrSpan("main", 4), ((mb).nameMap));
    analyzer.orImplicationProcessor.registerOrImplicationSource(mb, encoded);
    ASSERT_EQ(((mb).orImplications).sources.count(), 1);
    ASSERT_EQ(((mb).orImplications).pendingSources.size(), 1);
}

TEST(or_implications_admission, refused_or_has_no_source_and_fact_changes_use_signed_cores) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "!(in[u_2,u_1])"}, 2);
    const std::string source = "(" + name + "[a,N])";
    ((mb).intAxedVariables).mint(((mb).nameMap).encode("a"));
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, false, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
    ASSERT_EQ(((mb).orImplications).sources.count(), 0);
    const auto core = ((mb).nameMap).encode("in");
    const auto fact = gl::encodeExpression(gl::StrSpan("!(in[b,N])", 10),
        gl::StrSpan("main", 4), ((mb).nameMap));
    const auto positive = gl::encodeExpression(gl::StrSpan("(in[b,N])", 9),
        gl::StrSpan("main", 4), ((mb).nameMap));
    const int64_t key = gl::packInt32Pair(fact.originalId, fact.validityId);
    gl::StatementArrivals::stageOrFactChange(mb, key);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 0);
    ((mb).orImplicationMatches).watchSourceCore(1, gl::packInt32Pair(core, 1));
    ((mb).orImplicationMatches).built = true;
    gl::StatementArrivals::stageOrFactChange(mb, key);
    gl::StatementArrivals::stageOrFactChange(mb, gl::packInt32Pair(positive.originalId, positive.validityId));
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 1);
    ASSERT_EQ(((mb).orImplications).pendingFacts[0], key);
}

TEST(or_implication_matching, bootstrap_arrival_and_complete_source_retirement) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const std::string main = "main";
    analyzer.statementMemory.addStatement(gl::StrSpan("!(in[a,N])", 10), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(main), out);
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const std::string source = "(" + name + "[a,N])";
    analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(main), out, true);
    const int64_t key = gl::packInt32Pair(((mb).nameMap).lookup(source), gl::NameMap::MAIN_ID);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(((mb).orImplicationMatches).built);
    ASSERT_EQ(((mb).orImplicationMatches).initializedCores.count(), 1);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, gl::NameMap::MAIN_ID}));
    ASSERT_EQ(((mb).orImplicationMatches).liveViews, 3);
    ASSERT_EQ(((mb).orImplicationMatches).caches().count(), 2);
    ((mb).orImplicationMatches).evaluations.resetToFresh();
    analyzer.statementMemory.addStatement(gl::StrSpan("(in[b,N])", 9), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(main), out);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 0);
    analyzer.statementMemory.addStatement(gl::StrSpan("!(in[N,a])", 10), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(main), out);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 1);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplicationMatches).liveViews, 4);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, gl::NameMap::MAIN_ID}));
    const int32_t knownCount = ((mb).intKnownStatements).count();
    gl::tests::OrImplicationProcessorFixture::retireOrImplicationSource(analyzer.orImplicationProcessor, mb, key);
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
    ASSERT_EQ(((mb).orImplicationMatches).liveViews, 0);
    ASSERT_EQ(((mb).orImplicationMatches).initializedCores.count(), 0);
    ASSERT_EQ(((mb).intKnownStatements).count(), knownCount);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplications).sources.count(), 0);
    ASSERT_EQ(((mb).orImplicationMatches).liveBytes(), int64_t{0});
}

TEST(or_implication_matching, sibling_fact_scopes_queue_separate_evaluations) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto left = ((mb).nameMap).encodePush(main, "or_match_left");
    const auto right = ((mb).nameMap).encodePush(main, "or_match_right");
    const std::string leftName = ((mb).nameMap).decode(left);
    const std::string rightName = ((mb).nameMap).decode(right);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const std::string source = "(" + name + "[a,N])";
    analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.empty());
    analyzer.statementMemory.addStatement(gl::StrSpan("!(in[a,N])", 10), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(leftName), out);
    analyzer.statementMemory.addStatement(gl::StrSpan("!(in[N,a])", 10), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(rightName), out);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const int64_t key = gl::packInt32Pair(((mb).nameMap).lookup(source), main);
    ASSERT_EQ(((mb).orImplicationMatches).evaluations.count(), 2);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, left}));
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, right}));
    ASSERT_FALSE(((mb).orImplicationMatches).evaluations.contains({key, main}));
    mb.wipeSubtree(left);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplicationMatches).evaluations.count(), 1);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, right}));
}

TEST(or_implication_matching, queued_equality_wakes_unused_fact_and_source) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto main = gl::NameMap::MAIN_ID;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const std::string source = "(" + name + "[b,N])";
    analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
    analyzer.statementMemory.addStatement(gl::StrSpan("!(in[a,N])", 10), mb, false, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.empty());
    putOrClasses(mb, main, {{"a", "b"}}, false);
    analyzer.equivalenceProcessor.refreshCanonicalClasses(mb,main);
    for (const char* token : {"a", "b"})
        ((mb).orImplications).pendingClasses.push_back(gl::packInt32Pair(((mb).nameMap).encode(token), main));
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const int64_t key = gl::packInt32Pair(((mb).nameMap).lookup(source), main);
    ASSERT_TRUE(((mb).orImplicationMatches).evaluations.contains({key, main}));
    ASSERT_TRUE(((mb).orImplications).pendingClasses.empty());
}

TEST(or_implication_matching, whole_or_canonicalization_covers_both_equality_leaf_polarities) {
    for (bool negative : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const auto main = gl::NameMap::MAIN_ID;
        const auto child = ((mb).nameMap).encodePush(main, "or_equality_child");
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        const std::string equality = negative ? "!(=[u_1,u_2])" : "(=[u_1,u_2])";
        const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator({"(in[u_1,u_2])", equality}, 2);
        const std::string source = "(" + name + "[b,a])";
        analyzer.statementMemory.addStatement(gl::StrSpan(source), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
        putOrClasses(mb, child, {{"a", "b"}});
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        const int64_t key = gl::packInt32Pair(((mb).nameMap).lookup(source), main);
        const auto atMain = gl::OrViewIdentity::sourceLeaf(key, main, 1);
        const auto atChild = atMain.atScope(child);
        ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), atMain),
            negative ? std::string("(=[b,a])") : std::string("!(=[b,a])"));
        ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), atChild),
            negative ? std::string("(=[a,a])") : std::string("!(=[a,a])"));
        ASSERT_EQ(((mb).orImplicationMatches).caches().count(), 2);
        const int64_t cache = gl::tests::OrImplicationProcessorFixture::ensureOrCanonicalCache(analyzer.orImplicationProcessor, mb, ((mb).orImplicationMatches),
            ((mb).nameMap).lookup(source), child);
        const int32_t first = *((mb).orImplicationMatches).viewIds.find({key, child, 0});
        const int32_t second = *((mb).orImplicationMatches).viewIds.find(atChild);
        ASSERT_EQ(((mb).orImplicationMatches).views[first].cacheKey, cache);
        ASSERT_EQ(((mb).orImplicationMatches).views[second].cacheKey, cache);
        putOrClasses(mb, child, {{"0", "a", "b"}}, false);
        analyzer.equivalenceProcessor.refreshCanonicalClasses(mb,child);
        for (const char* token : {"0", "a", "b"})
            ((mb).orImplications).pendingClasses.push_back(gl::packInt32Pair(((mb).nameMap).encode(token), child));
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), atChild),
            negative ? std::string("(=[0,0])") : std::string("!(=[0,0])"));
        ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), atMain),
            negative ? std::string("(=[b,a])") : std::string("!(=[b,a])"));
    }
}

TEST(or_implication_matching, one_or_cache_serves_leaf_views_and_an_independent_fact_view) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto main = gl::NameMap::MAIN_ID;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const std::string firstName = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(=[u_1,u_2])"}, 2);
    const std::string secondName = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"!(" + firstName + "[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const std::string firstSource = "(" + firstName + "[b,a])";
    const std::string secondSource = "(" + secondName + "[b,a])";
    for (const std::string* source : {&firstSource, &secondSource})
        analyzer.statementMemory.addStatement(gl::StrSpan(*source), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan("main", 4), out, true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const int64_t firstKey = gl::packInt32Pair(((mb).nameMap).lookup(firstSource), main);
    const gl::OrViewIdentity fact = gl::OrViewIdentity::knownFact(firstKey, main);
    const int32_t factId = *((mb).orImplicationMatches).viewIds.find(fact);
    const int32_t leafId = *((mb).orImplicationMatches).viewIds.find({firstKey, main, 1});
    ASSERT_EQ(((mb).orImplicationMatches).views[factId].cacheKey,
        ((mb).orImplicationMatches).views[leafId].cacheKey);
    ASSERT_TRUE(((mb).orImplicationMatches).views[factId].templateId
        != ((mb).orImplicationMatches).views[leafId].templateId);
    putOrClasses(mb, main, {{"a", "b"}}, false);
    analyzer.equivalenceProcessor.refreshCanonicalClasses(mb,main);
    for (const char* token : {"a", "b"})
        ((mb).orImplications).pendingClasses.push_back(gl::packInt32Pair(((mb).nameMap).encode(token), main));
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), fact), "(" + firstName + "[a,a])");
    ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), {firstKey, main, 1}),
        std::string("!(=[a,a])"));
    gl::tests::OrImplicationProcessorFixture::retireOrImplicationSource(analyzer.orImplicationProcessor, mb, firstKey);
    ASSERT_TRUE(((mb).orImplicationMatches).views[factId].live != 0);
    ASSERT_EQ(*((mb).orImplicationMatches).viewIds.find(fact), factId);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(orViewText(mb, ((mb).orImplicationMatches), fact), "(" + firstName + "[a,a])");
}

TEST(or_implication_matching, domains_and_shared_buckets_remain_independent) {
    SourceRig rig;
    auto& index = rig.matching;
    const int64_t cache = gl::packInt32Pair(22, 1);
    publishTestCache(rig, cache, gl::OrCanonicalCache{22, 41, 0});
    const gl::OrViewIdentity fact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(21, 1), 1);
    const gl::OrViewIdentity first = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(31, 1), 1, 0);
    const gl::OrViewIdentity second = gl::OrViewIdentity::sourceLeaf(first.owner, 1, 1);
    const int32_t f = index.bindView(fact, cache, 21);
    const int32_t a = index.bindView(first, cache, 23);
    const int32_t b = index.bindView(second, cache, 23);
    ASSERT_EQ(index.bindView(first, cache, 23), a);
    ASSERT_EQ(index.liveViews, 3);
    // Watch views queue themselves; the fact carrier queues its entry's fact role.
    ASSERT_EQ(index.changedViews.count(), 2);
    ASSERT_EQ(index.changedFacts.count(), 1);
    ASSERT_TRUE(index.changedFacts.contains(cache));
    const auto watch = gl::orPostingKey(gl::OrPostingKind::WatchKey,
        gl::packInt32Pair(41, 1));
    const auto factKey = gl::orPostingKey(gl::OrPostingKind::FactKey,
        gl::packInt32Pair(41, 1));
    std::set<int64_t> hit;
    index.postings().forEach(watch, [&](int64_t id) { hit.insert(id); });
    ASSERT_TRUE(hit == (std::set<int64_t>{a, b}));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::FactKey, gl::packInt32Pair(41, 1))
        == (std::set<int64_t>{cache}));
    ASSERT_EQ(index.caches().find(cache)->factCarriers, 1);
    index.eraseView(a, rig.scratch);
    ASSERT_TRUE(index.postings().containsKey(watch));
    ASSERT_TRUE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::WatchScopes, 41)));
    index.eraseView(b, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(watch));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::WatchScopes, 41)));
    ASSERT_TRUE(index.postings().containsKey(factKey));
    ASSERT_EQ(index.bindView(first, cache, 23), b);
    ASSERT_EQ(index.liveViews, 2);
    index.eraseView(b, rig.scratch);
    index.eraseView(f, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(factKey));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::FactScopes, 41)));
    ASSERT_FALSE(index.cacheLive(cache));
    index.maintain();
    ASSERT_EQ(index.views.size(), 0);
    ASSERT_EQ(index.viewIds.count(), 0);
    index.clear();
    ASSERT_EQ(index.liveBytes(), int64_t{0});
    ASSERT_FALSE(index.built);
}

TEST(or_implication_matching, rekey_collision_and_identity_churn) {
    SourceRig rig;
    auto& index = rig.matching;
    const int64_t oldCache = gl::packInt32Pair(21, 1);
    const int64_t otherCache = gl::packInt32Pair(22, 1);
    publishTestCache(rig, oldCache, gl::OrCanonicalCache{21, 41, 0}, {7});
    publishTestCache(rig, otherCache, gl::OrCanonicalCache{22, 42, 0}, {8});
    const gl::OrViewIdentity keep = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(31, 1), 1, 0);
    const int32_t keepId = index.bindView(keep, otherCache, 22);
    const gl::OrViewIdentity move = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(32, 1), 1, 0);
    const int32_t moveId = index.bindView(move, oldCache, 21);
    const gl::OrViewIdentity fact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(21, 1), 1);
    const int32_t factId = index.bindView(fact, oldCache, 21);
    index.changedViews.resetToFresh();
    index.changedFacts.resetToFresh();
    // The form of the old entry moved to the other entry's: its users merge.
    index.moveView(moveId, otherCache);
    index.moveView(factId, otherCache);
    index.retireCache(oldCache, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::WatchKey, gl::packInt32Pair(41, 1))));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::WatchKey, gl::packInt32Pair(42, 1))
        == (std::set<int64_t>{keepId, moveId}));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::CacheUsers, otherCache)
        == (std::set<int64_t>{keepId, moveId, factId}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(
        gl::OrPostingKind::FactKey, gl::packInt32Pair(41, 1))));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::FactKey, gl::packInt32Pair(42, 1))
        == (std::set<int64_t>{otherCache}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, 7)));
    ASSERT_FALSE(index.cacheLive(oldCache));
    ASSERT_EQ(index.views[factId].canonicalId, 22);
    ASSERT_EQ(index.views[factId].templateId, 42);
    ASSERT_EQ(index.views[moveId].cacheKey, otherCache);
    ASSERT_TRUE(index.changedViews.contains(move));
    ASSERT_TRUE(index.changedFacts.contains(otherCache));
    ASSERT_EQ(index.caches().find(otherCache)->factCarriers, 1);
    index.eraseView(moveId, rig.scratch);
    for (int32_t i = 0; i < 200; ++i) {
        const gl::OrViewIdentity transient = gl::OrViewIdentity::sourceLeaf(gl::packInt32Pair(1000 + i, 1), 1, 0);
        const int32_t id = index.bindView(transient, otherCache, 22);
        ASSERT_EQ(id, moveId);
        index.eraseView(id, rig.scratch);
    }
    index.maintain();
    ASSERT_EQ(index.viewIds.count(), 2);
    ASSERT_EQ(*index.viewIds.find(keep), keepId);
    ASSERT_EQ(*index.viewIds.find(fact), factId);
    ASSERT_EQ(index.liveViews, 2);
}

TEST(or_implication_postings, duplicate_and_missing_edges) {
    PostingRig rig;
    ASSERT_EQ(rig.index.size(), 0);
    ASSERT_TRUE(values(rig.index, 11).empty());
    ASSERT_TRUE(!rig.index.containsKey(11));
    ASSERT_TRUE(!rig.index.erase(11, 37));
    ASSERT_TRUE(rig.index.insert(11, 37));
    ASSERT_TRUE(rig.index.containsKey(11));
    ASSERT_TRUE(!rig.index.insert(11, 37));
    ASSERT_TRUE(rig.index.insert(12, 37));
    ASSERT_EQ(rig.index.size(), 2);
    ASSERT_TRUE(values(rig.index, 11) == std::vector<int64_t>{37});
    ASSERT_TRUE(rig.index.erase(11, 37));
    ASSERT_TRUE(!rig.index.containsKey(11));
    ASSERT_TRUE(!rig.index.erase(11, 37));
    ASSERT_TRUE(values(rig.index, 11).empty());
    ASSERT_TRUE(values(rig.index, 12) == std::vector<int64_t>{37});
    ASSERT_TRUE(rig.index.insert(11, 37));
    ASSERT_EQ(rig.index.size(), 2);
}

TEST(or_implication_postings, immediate_head_middle_tail_unlink) {
    PostingRig rig;
    for (int value = 0; value < 5; ++value)
        ASSERT_TRUE(rig.index.insert(7, value));
    ASSERT_TRUE(rig.index.erase(7, 4));
    ASSERT_TRUE(rig.index.erase(7, 2));
    ASSERT_TRUE(rig.index.erase(7, 0));
    ASSERT_TRUE(values(rig.index, 7) == (std::vector<int64_t>{1, 3}));
    rig.index.maintain();
    ASSERT_TRUE(values(rig.index, 7) == (std::vector<int64_t>{1, 3}));
    ASSERT_TRUE(rig.index.erase(7, 3));
    ASSERT_TRUE(rig.index.erase(7, 1));
    ASSERT_TRUE(values(rig.index, 7).empty());
    rig.index.maintain();
    ASSERT_EQ(rig.index.size(), 0);
    ASSERT_EQ(rig.index.liveBytes(), int64_t{0});
}

TEST(or_implication_postings, churn_matches_sets_and_bounds_retained_storage) {
    PostingRig rig;
    std::map<int64_t, std::set<int64_t>> expected;
    for (int64_t value = 0; value < 256; ++value) {
        rig.index.insert(value % 17, value);
        expected[value % 17].insert(value);
    }
    const int64_t initialBytes = rig.index.liveBytes();
    for (int64_t round = 0; round < 40; ++round) {
        for (int64_t value = round * 192; value < (round + 1) * 192; ++value) {
            const int64_t key = value % 17;
            ASSERT_TRUE(rig.index.erase(key, value));
            expected[key].erase(value);
        }
        rig.index.maintain();
        for (int64_t value = 256 + round * 192;
             value < 256 + (round + 1) * 192; ++value) {
            const int64_t key = value % 17;
            ASSERT_TRUE(rig.index.insert(key, value));
            expected[key].insert(value);
        }
        ASSERT_EQ(rig.index.size(), 256);
        for (const auto& entry : expected) {
            const std::vector<int64_t> ordered(entry.second.begin(), entry.second.end());
            ASSERT_TRUE(values(rig.index, entry.first) == ordered);
        }
        ASSERT_TRUE(rig.index.liveBytes() <= initialBytes * 3);
    }
    rig.index.clear();
    ASSERT_EQ(rig.index.liveBytes(), int64_t{0});
    ASSERT_TRUE(rig.index.insert(-17, int64_t{1} << 40));
    ASSERT_TRUE(values(rig.index, -17) == std::vector<int64_t>{int64_t{1} << 40});
}

TEST(or_implications_storage, source_identity_leaf_order_and_retirement) {
    SourceRig rig;
    const gl::OrImplicationLeaf leaves[] = {{19, 20}, {3, 4}, {11, 12}};
    const int levels[] = {2, 5};
    const int64_t key = gl::packInt32Pair(101, 1);
    ASSERT_TRUE(rig.store.find(key) == nullptr);
    ASSERT_TRUE(!rig.store.retire(key));
    ASSERT_TRUE(rig.store.insert(key, 101, leaves, 3, levels, 2, true));
    ASSERT_TRUE(!rig.store.insert(key, 101, leaves, 3, levels, 2, false));
    const gl::OrImplicationSource source = *rig.store.find(key);
    ASSERT_EQ(source.leafCount, 3);
    ASSERT_EQ(source.levelCount, 2);
    ASSERT_TRUE((source.flags & gl::OrImplications::Local) != 0);
    ASSERT_EQ(rig.store.leaves[source.leafStart].literalId, 19);
    ASSERT_EQ(rig.store.leaves[source.leafStart + 1].literalId, 3);
    ASSERT_EQ(rig.store.levels[source.levelStart + 1], 5);
    ASSERT_EQ(rig.store.pendingSources.size(), 1);
    ASSERT_TRUE(rig.store.retire(key));
    ASSERT_TRUE(rig.store.find(key) == nullptr);
    ASSERT_TRUE(!rig.store.retire(key));
    ASSERT_TRUE(!rig.store.insert(key, 101, leaves, 3, levels, 2, false));
    rig.store.compactRetired(rig.scratch);
    ASSERT_EQ(rig.store.sources.count(), 0);
    ASSERT_EQ(rig.store.leaves.size(), 0);
    ASSERT_EQ(rig.store.levels.size(), 0);
    rig.store.clear();
    ASSERT_EQ(rig.store.liveBytes(), int64_t{0});
}

TEST(or_implications_storage, payload_compaction_preserves_survivors) {
    SourceRig rig;
    const int levels[] = {7};
    for (int32_t i = 1; i <= 4; ++i) {
        const gl::OrImplicationLeaf leaves[] = {{i * 10, i * 10 + 1},
                                               {i * 10 + 2, i * 10 + 3}};
        ASSERT_TRUE(rig.store.insert(gl::packInt32Pair(100 + i, 1),
                                    100 + i, leaves, 2, levels, 1, false));
    }
    rig.store.compactRetired(rig.scratch);
    ASSERT_EQ(rig.store.leaves.size(), 8);
    for (int32_t i = 1; i <= 3; ++i)
        ASSERT_TRUE(rig.store.retire(gl::packInt32Pair(100 + i, 1)));
    rig.store.compactRetired(rig.scratch);
    ASSERT_EQ(rig.store.sources.count(), 1);
    ASSERT_EQ(rig.store.leaves.size(), 2);
    ASSERT_EQ(rig.store.levels.size(), 1);
    const gl::OrImplicationSource kept = *rig.store.find(gl::packInt32Pair(104, 1));
    ASSERT_EQ(kept.leafStart, 0);
    ASSERT_EQ(kept.levelStart, 0);
    ASSERT_EQ(rig.store.leaves[kept.leafStart].literalId, 40);
    ASSERT_EQ(rig.store.leaves[kept.leafStart + 1].complementId, 43);
    ASSERT_EQ(rig.store.levels[kept.levelStart], 7);
}

TEST(or_implications_symmetry, sources_keep_first_arrival_and_exact_scope) {
    for (bool reverse : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        const std::string name = symmetricSourceOperator(analyzer);
        auto& mb = analyzer.body;
        const std::string a = "(" + name + "[a,b,f])";
        const std::string b = "(" + name + "[b,a,f])";
        const auto child = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "symmetric_child");
        const int64_t separate = putFiringFact(analyzer, a, ((mb).nameMap).decode(child), true);
        const int64_t first = putFiringFact(analyzer, reverse ? b : a, "main", true);
        const int64_t second = putFiringFact(analyzer, reverse ? a : b, "main", true);
        const int32_t history = ((mb).exprOriginMap).count();
        gl::tests::OrImplicationProcessorFixture::retireDuplicateOrSources(analyzer.orImplicationProcessor, mb);
        ASSERT_TRUE(((mb).orImplications).find(first) != nullptr);
        ASSERT_TRUE(((mb).orImplications).find(second) == nullptr);
        ASSERT_TRUE(((mb).orImplications).find(separate) != nullptr);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{
            ((mb).nameMap).lookup(a), gl::NameMap::MAIN_ID}) != nullptr);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{
            ((mb).nameMap).lookup(b), gl::NameMap::MAIN_ID}) != nullptr);
        ASSERT_EQ(((mb).exprOriginMap).count(), history);
        gl::tests::OrImplicationProcessorFixture::retireDuplicateOrSources(analyzer.orImplicationProcessor, mb);
        ASSERT_TRUE(((mb).orImplications).find(first) != nullptr);
    }
}

TEST(or_implications_symmetry, residual_continuation_cannot_restore_duplicate_work) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string name = symmetricSourceOperator(analyzer);
    auto& mb = analyzer.body;
    const std::string a = "(" + name + "[a,b,f])";
    const std::string b = "(" + name + "[b,a,f])";
    const int64_t first = putFiringFact(analyzer, a, "main", true);
    const int64_t second = putFiringFact(analyzer, b);
    ASSERT_TRUE(analyzer.orImplicationProcessor.activateOrImplicationContinuation(mb, gl::StrSpan(b),
        gl::NameMap::MAIN_ID, ((mb).nameMap).lookup(b)));
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(((mb).orImplications).find(first) != nullptr);
    ASSERT_TRUE(((mb).orImplications).find(second) == nullptr);
}

TEST(or_implications_symmetry, equality_collision_keeps_larger_cohort_and_history) {
    for (bool tied : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        const std::string name = symmetricSourceOperator(analyzer);
        auto& mb = analyzer.body;
        const std::string originals[] = {"(" + name + "[c,a,f])", "(" + name + "[a,b,f])"};
        int64_t keys[2];
        int32_t cohorts[2];
        gl::NameId branches[2];
        for (int i = 0; i < 2; ++i) {
            keys[i] = putFiringFact(analyzer, originals[i], "main", true);
            const auto original = ((mb).nameMap).lookup(originals[i]);
            analyzer.caseLedger.recordProcessedOr(mb, original, gl::NameMap::MAIN_ID);
            cohorts[i] = gl::mintOrCohortId(((mb).lbStateInterner),
                ((mb).lbStateInterner).encode(gl::StrSpan("main", 4)),
                ((mb).lbStateInterner).encode(gl::StrSpan(originals[i])));
            ((mb).orDisjunctCount).insert(cohorts[i], 3);
            const std::string branch = "main_boundary_ordis_" + originals[i] + "_((in2[a,b,f]))";
            branches[i] = ((mb).nameMap).encode(branch);
            ((mb).orLiveBranches).mint(branches[i]);
            const int count = i == 0 && !tied ? 2 : 1;
            for (int j = 0; j < count; ++j)
                ((mb).intEncodedStatements).push_back(gl::encodeExpression(gl::StrSpan("(in[a,N])", 9),
                    gl::StrSpan(branch), ((mb).nameMap)));
            ASSERT_EQ(analyzer.caseProcessor.orCohortStatementCount(mb, gl::StrSpan("main", 4),
                gl::StrSpan(originals[i]), gl::OrScopeKind::Disintegration), count);
        }
        putOrClasses(mb, gl::NameMap::MAIN_ID, {{"b", "c"}});
        analyzer.caseLedger.recanonicalizeProcessedOrLedger(mb, gl::NameMap::MAIN_ID);
        const int32_t history = ((mb).exprOriginMap).count();
        gl::tests::OrImplicationProcessorFixture::retireDuplicateOrSources(analyzer.orImplicationProcessor, mb);
        analyzer.caseProcessor.retireDuplicateOrCohorts(mb);
        const int winner = tied ? 1 : 0;
        ASSERT_TRUE(((mb).orImplications).find(keys[winner]) != nullptr);
        ASSERT_TRUE(((mb).orImplications).find(keys[1 - winner]) == nullptr);
        ASSERT_NE(((mb).orDisjunctCount).lookup(cohorts[winner]), 0);
        ASSERT_EQ(((mb).orDisjunctCount).lookup(cohorts[1 - winner]), 0);
        ASSERT_NE(((mb).pendingWipeScopes).lookup(branches[1 - winner]), 0);
        ASSERT_EQ(((mb).exprOriginMap).count(), history);
    }
}

TEST(or_implications_storage, ordered_deload_facets) {
    SourceRig original;
    const gl::OrImplicationLeaf leaves[] = {{2, 3}, {5, 6}};
    const int64_t key = gl::packInt32Pair(101, 7);
    ASSERT_TRUE(original.store.insert(key, 99, leaves, 2, nullptr, 0, false));
    original.store.pendingFacts.push_back(gl::packInt32Pair(3, 1));
    original.store.pendingClasses.push_back(gl::packInt32Pair(55, 7));
    ASSERT_TRUE(original.store.find(key) != nullptr);
    ASSERT_EQ(original.store.find(key)->canonicalId, 99);
    ASSERT_EQ(original.store.pendingSources[0], key);

    std::vector<uint32_t> writableTags;
    original.store.visitContainers(900, [&](uint32_t tag, auto&) {
        writableTags.push_back(tag);
    });
    std::vector<uint32_t> constTags;
    const gl::OrImplications& frozen = original.store;
    frozen.visitContainers(900, [&](uint32_t tag, const auto&) {
        constTags.push_back(tag);
    });
    ASSERT_TRUE(writableTags == constTags);
    ASSERT_EQ(writableTags.size(), static_cast<size_t>(gl::OrImplications::kFacetCount));
    for (uint32_t i = 0; i < gl::OrImplications::kFacetCount; ++i)
        ASSERT_EQ(writableTags[i], 900 + i);
}

TEST(or_implications_storage, block_scope_wipe_keeps_ancestor_source) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    gl::Memory memory;
    const gl::NameId main = ((memory).nameMap).encode("main");
    const gl::NameId child = ((memory).nameMap).encodePush(main, "or_source_child");
    const gl::NameId grandchild = ((memory).nameMap).encodePush(child, "nested");
    const gl::NameId sibling = ((memory).nameMap).encodePush(main, "or_source_sibling");
    const gl::NameId original = ((memory).nameMap).encode("(in[a,N])");
    const gl::NameId opposite = ((memory).nameMap).encode("!(in[a,N])");
    const gl::OrImplicationLeaf leaves[] = {{original, opposite}, {opposite, original}};
    const gl::NameId scopes[] = {main, child, grandchild, sibling};
    for (const gl::NameId scope : scopes) {
        const int64_t key = gl::packInt32Pair(original, scope);
        ASSERT_TRUE(((memory).orImplications).insert(key, original, leaves, 2, nullptr, 0, false));
        ((memory).orImplications).pendingFacts.push_back(gl::packInt32Pair(opposite, scope));
        ((memory).orImplications).pendingClasses.push_back(gl::packInt32Pair(original, scope));
        gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(analyzer.orImplicationProcessor, memory, ((memory).orImplicationMatches),
            {key, scope, 0}, opposite);
    }
    ((memory).orImplicationMatches).built = true;
    memory.wipeSubtree(child);
    ASSERT_EQ(((memory).orImplicationMatches).liveBytes(), int64_t{0});
    ASSERT_FALSE(((memory).orImplicationMatches).built);
    ASSERT_TRUE(((memory).orImplications).find(gl::packInt32Pair(original, main)) != nullptr);
    ASSERT_TRUE(((memory).orImplications).find(gl::packInt32Pair(original, sibling)) != nullptr);
    ASSERT_TRUE(((memory).orImplications).find(gl::packInt32Pair(original, child)) == nullptr);
    ASSERT_TRUE(((memory).orImplications).find(gl::packInt32Pair(original, grandchild)) == nullptr);
    ASSERT_EQ(((memory).orImplications).pendingSources.size(), 2);
    ASSERT_EQ(((memory).orImplications).pendingFacts.size(), 2);
    ASSERT_EQ(((memory).orImplications).pendingClasses.size(), 2);
}

TEST(or_implication_matching, explicit_roles_keep_fact_leaf_and_evaluation_separate) {
    const auto fact = gl::OrViewIdentity::knownFact(11, 1);
    const auto leaf = gl::OrViewIdentity::sourceLeaf(11, 1, 0);
    ASSERT_TRUE(fact.isFact());
    ASSERT_FALSE(leaf.isFact());
    ASSERT_TRUE(fact.atScope(2).isFact());
    ASSERT_FALSE(leaf.atScope(2).isFact());
    ASSERT_EQ(leaf.atScope(2).owner, leaf.owner);
    ASSERT_EQ(leaf.atScope(2).leaf, 0);
    ASSERT_EQ(leaf.atScope(2).scope, 2);
    SourceRig rig;
    rig.matching.evaluations.mint({11, 1});
    rig.matching.evaluations.mint({11, 1});
    ASSERT_EQ(rig.matching.evaluations.count(), 1);
    ASSERT_EQ(rig.matching.evaluations.keyAt(1).reserved, 0);
    ASSERT_TRUE(rig.matching.viewIds.empty());
}

TEST(or_implication_matching, cache_publication_rekeys_tokens_and_last_user_cleans_all_links) {
    SourceRig rig;
    auto& index = rig.matching;
    const int64_t key = gl::packInt32Pair(21, 1);
    publishTestCache(rig, key, {21, 41, 0}, {7, 8, 7});
    const int32_t first = index.bindView(gl::OrViewIdentity::knownFact(key, 1), key, 21);
    const int32_t second = index.bindView(gl::OrViewIdentity::sourceLeaf(key, 1, 0), key, 21);
    index.markCacheDirty(key);
    index.markCacheDirty(key);
    ASSERT_EQ(index.dirtyCaches.count(), 1);
    ASSERT_EQ(index.caches().find(key)->dirty, 1);
    // An unchanged form settles in place and queues both roles again.
    index.changedViews.resetToFresh();
    index.changedFacts.resetToFresh();
    index.settleCache(key);
    ASSERT_EQ(index.caches().find(key)->dirty, 0);
    ASSERT_TRUE(index.changedViews.contains(gl::OrViewIdentity::sourceLeaf(key, 1, 0)));
    ASSERT_TRUE(index.changedFacts.contains(key));
    // A moved form moves both users to the entry of the new form.
    const int64_t moved = gl::packInt32Pair(22, 1);
    publishTestCache(rig, moved, {22, 42, 0}, {8, 9});
    index.moveView(first, moved);
    index.moveView(second, moved);
    index.retireCache(key, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, 7)));
    ASSERT_TRUE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, 9)));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::TokenCaches, 8) == (std::set<int64_t>{moved}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::WatchKey, gl::packInt32Pair(41, 1))));
    ASSERT_EQ(index.views[first].canonicalId, 22);
    ASSERT_EQ(index.views[second].canonicalId, 22);
    ASSERT_EQ(index.caches().find(key)->templateId, 0);
    ASSERT_EQ(index.deadCaches, 1);
    index.eraseView(first, rig.scratch);
    ASSERT_EQ(index.caches().find(moved)->templateId, 42);
    index.eraseView(second, rig.scratch);
    ASSERT_EQ(index.caches().find(moved)->templateId, 0);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::CacheScope, 1)));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, 9)));
    publishTestCache(rig, key, {21, 43, 0}, {10});
    ASSERT_EQ(index.deadCaches, 1);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, 8)));
}

// A view's rewritten tokens dirty its entry at the entry's scope and project
// that view alone below it; canonical tokens reach every user of the entry.
TEST(or_implication_matching, view_tokens_dirty_their_entry_and_project_only_their_view) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    SourceRig rig;
    auto& index = rig.matching;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "or_view_token_child");
    putOrClasses(mb, main, {{"a", "b"}});
    const auto canonical = ((mb).nameMap).encode("!(p[a,N])");
    const auto spelled = ((mb).nameMap).encode("!(p[b,N])");
    const gl::OrViewIdentity canonicalFact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(canonical, main), main);
    const gl::OrViewIdentity spelledFact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(spelled, main), main);
    const int32_t c = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, canonicalFact, canonical);
    const int32_t s = gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(ana.orImplicationProcessor, mb, index, spelledFact, spelled);
    const int64_t entry = gl::packInt32Pair(canonical, main);
    ASSERT_EQ(index.views[c].cacheKey, entry);
    ASSERT_EQ(index.views[s].cacheKey, entry);
    // b is rewritten only in the spelled carrier; N and a belong to the form.
    const auto b = ((mb).nameMap).lookup("b");
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::ViewTokens, s) == (std::set<int64_t>{b}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::ViewTokens, c)));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::TokenViews, b) == (std::set<int64_t>{s}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenCaches, b)));
    index.markTokenUsersDirty(b, child);
    ASSERT_TRUE(index.dirtyCaches.empty());
    index.markTokenUsersDirty(b, main);
    ASSERT_TRUE(index.dirtyCaches.contains(entry));
    index.dirtyCaches.resetToFresh();
    index.markTokenUsersDirty(((mb).nameMap).lookup("N"), main);
    ASSERT_TRUE(index.dirtyCaches.contains(entry));
    // A class below on b projects only the spelled carrier; on a, both.
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, b, child, false);
    ASSERT_EQ(index.projections.count(), 1);
    ASSERT_TRUE(index.projections.contains(spelledFact.atScope(child)));
    gl::tests::OrImplicationProcessorFixture::stageOrClassMember(ana.orImplicationProcessor, mb, index, ((mb).nameMap).lookup("a"), child, false);
    ASSERT_EQ(index.projections.count(), 2);
    ASSERT_TRUE(index.projections.contains(canonicalFact.atScope(child)));
    index.eraseViewTokens(s, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenViews, b)));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::ViewTokens, s)));
}

// Two stored spellings become one canonical form when an equality arrives:
// their entries merge, one fact posting remains, and selection takes the
// carriers in the order local first, then the smaller spelling, with the
// rewrite locality computed at selection.
TEST(or_implication_matching, merged_spellings_share_an_entry_and_select_local_then_smaller) {
    for (bool localEquality : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        auto& index = ((mb).orImplicationMatches);
        const auto main = gl::NameMap::MAIN_ID;
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
        const int64_t plain = putFiringFact(analyzer, "!(in[a,N])", "main", false, false);
        const int64_t spelled = putFiringFact(analyzer, "!(in[b,N])", "main", false, false);
        const int64_t key = putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, true);
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        const int64_t entry = gl::packInt32Pair(((mb).nameMap).lookup("!(in[a,N])"), main);
        const int64_t other = gl::packInt32Pair(((mb).nameMap).lookup("!(in[b,N])"), main);
        ASSERT_TRUE(index.cacheLive(entry));
        ASSERT_TRUE(index.cacheLive(other));
        putFiringFact(analyzer, "(=[a,b])", "main", false, localEquality);
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        ASSERT_FALSE(index.cacheLive(other));
        ASSERT_EQ(index.caches().find(entry)->factCarriers, 2);
        const int32_t shape = ((mb).nameMap).lookup(gl::StrSpan("!(in[a,N])", 10));
        ASSERT_TRUE(postingValues(index, gl::OrPostingKind::FactKey, gl::packInt32Pair(shape, main))
            == (std::set<int64_t>{entry}));
        // The expected refuter by the rule: the first local carrier in spelling
        // order, else the smallest spelling.
        int64_t expected = 0;
        bool expectedLocal = false;
        for (const int64_t owner : {plain, spelled}) {
            const auto original = static_cast<gl::NameId>(uint64_t(owner) >> 32);
            const bool local = ((mb).intKnownStatements).find({original, main})->local
                || (original != static_cast<gl::NameId>(uint64_t(entry) >> 32)
                    && gl::tests::OrImplicationProcessorFixture::rewriteLocalAt(analyzer.orImplicationProcessor,
                        mb, original, main, static_cast<gl::NameId>(uint64_t(entry) >> 32)));
            if (expected == 0) expected = owner;
            if (local) { expected = owner; expectedLocal = true; break; }
        }
        if (!localEquality) {
            ASSERT_EQ(expected, plain);
            ASSERT_FALSE(expectedLocal);
        } else {
            ASSERT_TRUE(expectedLocal);
        }
        gl::OrImplicationSelection selection;
        ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, key, main, selection));
        ASSERT_EQ(selection.choices[0].owner, expected);
        ASSERT_EQ(selection.choices[0].local, expectedLocal);
        ASSERT_EQ(selection.choices[0].canonical, static_cast<gl::NameId>(uint64_t(entry) >> 32));
    }
}

// A fact carrier leaving keeps its entry and fact posting for the others;
// the last carrier takes the fact role and the entry with it.
TEST(or_implication_matching, entry_survives_until_its_last_fact_carrier_leaves) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    auto& index = ((mb).orImplicationMatches);
    const auto main = gl::NameMap::MAIN_ID;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    putFiringFact(analyzer, "!(in[a,N])", "main", false, false);
    putFiringFact(analyzer, "!(in[b,N])", "main", false, false);
    putFiringFact(analyzer, "(" + name + "[c,N])", "main", true, true);
    putFiringFact(analyzer, "(=[a,b])", "main", false, false);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const int64_t entry = gl::packInt32Pair(((mb).nameMap).lookup("!(in[a,N])"), main);
    ASSERT_EQ(index.caches().find(entry)->factCarriers, 2);
    const int32_t shape = ((mb).nameMap).lookup(gl::StrSpan("!(in[a,N])", 10));
    const auto factKey = gl::orPostingKey(gl::OrPostingKind::FactKey, gl::packInt32Pair(shape, main));
    gl::StatementRegistryOperations::eraseKnownStatementKey(mb, ((mb).nameMap).lookup("!(in[b,N])"), main);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(index.caches().find(entry)->factCarriers, 1);
    ASSERT_TRUE(index.postings().containsKey(factKey));
    gl::StatementRegistryOperations::eraseKnownStatementKey(mb, ((mb).nameMap).lookup("!(in[a,N])"), main);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_FALSE(index.cacheLive(entry));
    ASSERT_FALSE(index.postings().containsKey(factKey));
}

// The text-only lookup form is the text the evidence canonicalization yields.
TEST(or_implication_matching, text_only_form_matches_the_evidence_form) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = true;
    auto& mb = ana.body;
    const auto main = mb.nameMap.encode("main");
    depositAtMain(ana, "(=[b,a])", 0);
    depositAtMain(ana, "(=[e,b])", 3);
    const auto child = mb.nameMap.encodePush(main, "text_only_child");
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    gl::ScratchArena arena{&gl::staticMemory()};
    for (const auto scope : {main, child}) {
        for (const char* text : {"!(p[e,b])", "(=[e,z])", "!(=[e,z])", "(p[a])", "(AnchorProbe[e])"}) {
            gl::ScratchScope window(arena);
            const auto original = mb.nameMap.encode(text);
            gl::WatchBridge full;
            int32_t emptyCount = 0;
            ana.watchProcessor.canonicalWatchFormAt(mb, original, scope,
                arena, full, nullptr, emptyCount, 0, true, false);
            const std::string expected = full.text.toStdString();
            const auto form = gl::tests::OrImplicationProcessorFixture::canonicalOrFormId(ana.orImplicationProcessor,
                mb, original, scope);
            ASSERT_EQ(mb.nameMap.decode(form), expected);
            ASSERT_EQ(form == original, !full.changed);
        }
    }
}

TEST(or_implication_matching, fact_removal_preserves_source_role_and_source_retirement_unlinks_pairs) {
    SourceRig rig;
    auto& index = rig.matching;
    const int64_t owner = gl::packInt32Pair(21, 1);
    const int64_t other = gl::packInt32Pair(22, 1);
    const int64_t core = gl::packInt32Pair(30, 1);
    publishTestCache(rig, owner, {21, 41, 0}, {7});
    const int32_t leaf = index.bindView(gl::OrViewIdentity::sourceLeaf(owner, 1, 0), owner, 21);
    index.bindView(gl::OrViewIdentity::knownFact(owner, 1), owner, 21);
    index.watchSourceCore(owner, core);
    index.watchSourceCore(owner, core);
    index.watchSourceCore(other, core);
    index.recordFactCore(owner, core);
    index.initializedCores.mint(core);
    index.recordClassScope(7, 1);
    index.recordClassScope(7, 1);
    ASSERT_TRUE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::ClassScopes, 7)));
    index.eraseFact(owner, core, rig.scratch);
    index.eraseFact(owner, core, rig.scratch);
    ASSERT_TRUE(index.views[leaf].live != 0);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::FactCore, core)));
    index.retireSource(owner, rig.scratch);
    ASSERT_TRUE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::SourceCore, core)));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::OwnerCores, owner)));
    index.retireSource(other, rig.scratch);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::SourceCore, core)));
    ASSERT_FALSE(index.initializedCores.contains(core));
}

TEST(or_implication_matching, canonical_publication_streams_entry_and_rewritten_view_tokens) {
    gl::tests::ProverFixture analyzer("Peano");
    auto& mb = analyzer.body;
    auto& index = ((mb).orImplicationMatches);
    const auto original = ((mb).nameMap).encode("!(in[a,N])");
    const auto canonical = ((mb).nameMap).encode("!(in[b,N])");
    const int32_t shape = canonical;
    const auto key = gl::packInt32Pair(canonical, gl::NameMap::MAIN_ID);
    gl::tests::OrImplicationProcessorFixture::publishOrCanonicalCache(analyzer.orImplicationProcessor, mb, index, key,
        {canonical, shape, 0});
    const auto b = ((mb).nameMap).lookup("b");
    const auto n = ((mb).nameMap).lookup("N");
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::CacheTokens, key) == (std::set<int64_t>{b, n}));
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::CacheScope, gl::NameMap::MAIN_ID) == (std::set<int64_t>{key}));
    const gl::OrViewIdentity fact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(original, gl::NameMap::MAIN_ID),
        gl::NameMap::MAIN_ID);
    const int32_t view = index.bindView(fact, key, original);
    gl::tests::OrImplicationProcessorFixture::postOrViewTokens(analyzer.orImplicationProcessor, mb, index, view, original, canonical);
    const auto a = ((mb).nameMap).lookup("a");
    ASSERT_TRUE(postingValues(index, gl::OrPostingKind::ViewTokens, view) == (std::set<int64_t>{a}));
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::TokenViews, n)));
    // A canonical spelling adds no token.
    const gl::OrViewIdentity canonicalFact = gl::OrViewIdentity::knownFact(gl::packInt32Pair(canonical, gl::NameMap::MAIN_ID),
        gl::NameMap::MAIN_ID);
    const int32_t same = index.bindView(canonicalFact, key, canonical);
    gl::tests::OrImplicationProcessorFixture::postOrViewTokens(analyzer.orImplicationProcessor, mb, index, same, canonical, canonical);
    ASSERT_FALSE(index.postings().containsKey(gl::orPostingKey(gl::OrPostingKind::ViewTokens, same)));
    ASSERT_FALSE(index.postings().containsKey(
        gl::orPostingKey(gl::OrPostingKind::TokenCaches, ((mb).nameMap).encode("unrelated"))));
}

TEST(or_implication_firing, selection_has_no_firing_effects_and_materialization_consumes_its_choices) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& mb = analyzer.body;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const auto key = putFiringFact(analyzer, "(" + name + "[a,N])", "main", true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    gl::OrImplicationSelection selection;
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, 0, gl::NameMap::MAIN_ID, selection));
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, key, gl::NameMap::MAIN_ID, selection));
    putFiringFact(analyzer, "!(in[a,N])");
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const int32_t knownBefore = ((mb).intKnownStatements).count();
    const int32_t originsBefore = ((mb).exprOriginMap).count();
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, key, gl::NameMap::MAIN_ID, selection));
    ASSERT_EQ(selection.sourceKey, key);
    ASSERT_EQ(selection.refuted, 1);
    ASSERT_EQ(selection.survivors, 1);
    ASSERT_EQ(((mb).intKnownStatements).count(), knownBefore);
    ASSERT_EQ(((mb).exprOriginMap).count(), originsBefore);
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::materializeOrImplication(analyzer.orImplicationProcessor, mb, selection, ((mb).sameIterationInternalMail)));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{1});
    ASSERT_EQ(heads[0].original, std::string("(in[N,a])"));
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
    ASSERT_TRUE(!((mb).sameIterationInternalMail).exprOriginMapEmpty());
}

TEST(or_implication_firing, materialization_of_a_known_head_retires_without_duplicate_mail) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
    const auto key = putFiringFact(analyzer, "(" + name + "[a,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])");
    putFiringFact(analyzer, "(in[N,a])");
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    gl::OrImplicationSelection selection;
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, key, gl::NameMap::MAIN_ID, selection));
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::materializeOrImplication(analyzer.orImplicationProcessor, mb, selection, ((mb).sameIterationInternalMail)));
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
}

TEST(or_implication_firing, materialization_keeps_the_existing_hypothetical_premise_gate) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto scope = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "_hypo_scope_");
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const auto key = putFiringFact(analyzer, "(" + name + "[a,b,c,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])");
    putFiringFact(analyzer, "!(in[b,N])", ((mb).nameMap).decode(scope));
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    gl::OrImplicationSelection selection;
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, key, scope, selection));
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::materializeOrImplication(analyzer.orImplicationProcessor, mb, selection, ((mb).sameIterationInternalMail)));
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
}

TEST(or_implication_matching, known_row_mutations_keep_their_signed_core_notifications) {
    gl::tests::ProverFixture analyzer("Peano");
    auto& mb = analyzer.body;
    const auto core = ((mb).nameMap).encode("in");
    const auto original = ((mb).nameMap).encode("!(in[a,N])");
    const auto positive = ((mb).nameMap).encode("(in[a,N])");
    const auto key = gl::packInt32Pair(original, gl::NameMap::MAIN_ID);
    const auto positiveKey = gl::packInt32Pair(positive, gl::NameMap::MAIN_ID);
    const int level[] = {0};
    ((mb).intStatementLevelsMap).assignSetRange(key, level, level + 1);
    ((mb).intStatementLevelsMap).assignSetRange(positiveKey, level, level + 1);
    gl::StatementRegistryOperations::publishKnownStatementKey(mb, key, true);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 0);
    ((mb).orImplicationMatches).watchSourceCore(key, gl::packInt32Pair(core, 1));
    ((mb).orImplicationMatches).built = true;
    gl::StatementRegistryOperations::publishKnownStatementKey(mb, key, false);
    gl::StatementRegistryOperations::publishKnownStatementKey(mb, key, true);
    ASSERT_TRUE(((mb).intKnownStatements).find({original, gl::NameMap::MAIN_ID})->local);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 2);
    gl::StatementRegistryOperations::eraseKnownStatementKey(mb, original, gl::NameMap::MAIN_ID);
    gl::StatementRegistryOperations::eraseKnownStatementKey(mb, original, gl::NameMap::MAIN_ID);
    ASSERT_TRUE(((mb).intKnownStatements).find({original, gl::NameMap::MAIN_ID}) == nullptr);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 4);
    gl::StatementRegistryOperations::publishKnownStatementKey(mb, positiveKey, false);
    gl::StatementRegistryOperations::publishKnownStatementKey(mb, positiveKey, true);
    ASSERT_FALSE(((mb).intKnownStatements).find({positive, gl::NameMap::MAIN_ID})->local);
    ASSERT_EQ(((mb).orImplications).pendingFacts.size(), 4);
    for (int32_t i = 0; i < 4; ++i) ASSERT_EQ(((mb).orImplications).pendingFacts[i], key);
}

TEST(or_source_release, d2_original_cohort_keeps_the_opposite_case_and_late_residual) {
    gl::tests::ProverFixture analyzer("FTA");
    analyzer.parameters.trackHistory = true;
    // This fixture isolates case release and exclusion from structural disintegration.
    analyzer.parameters.ban_disintegration = true;
    const std::vector<std::string> leaves = {
        "(strictOrder[1,4,q1,q2])", "(=[q1,q2])", "(strictOrder[1,4,q2,q1])"};
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator({
        "(strictOrder[u_1,u_2,u_3,u_4])", "(=[u_3,u_4])",
        "(strictOrder[u_1,u_2,u_4,u_3])"}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const std::string source = "(" + name + "[1,4,q1,q2])";
    auto& mb = analyzer.body;
    const auto key = putFiringFact(analyzer, source, "main", true);
    const auto original = ((mb).nameMap).lookup(source);
    const int32_t cohort = stageReleasedSourceCohort(analyzer, source, leaves);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    const auto first = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(first.size(), size_t{1});
    ASSERT_EQ(first[0].original, leaves[0]);
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    ASSERT_TRUE(((mb).intKnownStatements).find({original, gl::NameMap::MAIN_ID}) != nullptr);
    ASSERT_EQ(*((mb).orDisjunctCount).find(cohort), 3);
    ASSERT_EQ(((mb).orPendingBranches).runLen(((mb).orPendingBranches).lookup(cohort)), 2);
    ASSERT_FALSE(gl::decodeInternalMailOrigins(((mb).sameIterationInternalMail),
        ((mb).originInterner)).empty());
    ((mb).sameIterationInternalMail).clear();
    putFiringFact(analyzer, "!" + leaves[0]);
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto residual = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(residual.size(), size_t{1});
    ASSERT_EQ(residual[0].validityName, std::string("main"));
    ASSERT_TRUE(((mb).orImplications).find(key) == nullptr);
    const int levels[] = {0};
    analyzer.caseProcessor.ordisMerge(gl::StrSpan(leaves[0]), gl::StrSpan(first[0].validityName),
        levels, 1, mb);
    analyzer.caseProcessor.drainDeadOrBranches(mb);
    ASSERT_EQ(*((mb).orDisjunctCount).find(cohort), 2);
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    const auto next = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(next.size(), size_t{2});
    bool released = false, retained = false;
    for (const auto& row : next) {
        if (row.original == leaves[2] && row.validityName.find(source) != std::string::npos) released = true;
        if (row.original == residual[0].original && row.validityName == "main") retained = true;
    }
    ASSERT_TRUE(released && retained);
}

TEST(or_source_release, aliases_reconcile_and_continuation_remains_available) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    const auto name = symmetricSourceOperator(analyzer);
    analyzer.orRuleCompiler.preMintReducedOrs();
    auto& mb = analyzer.body;
    const std::string source = "(" + name + "[a,b,s])";
    const std::string reverse = "(" + name + "[b,a,s])";
    const auto one = putFiringFact(analyzer, source, "main", true);
    const auto two = putFiringFact(analyzer, reverse, "main", true);
    ASSERT_TRUE(((mb).orImplications).find(one) != nullptr && ((mb).orImplications).find(two) != nullptr);
    const auto cohort = stageReleasedSourceCohort(analyzer, reverse,
        {"(in2[b,a,s])", "(=[b,a])", "(in2[a,b,s])"});
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    ASSERT_TRUE(((mb).orImplications).find(one) != nullptr && ((mb).orImplications).find(two) != nullptr);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplications).sources.count(), 1);
    ASSERT_TRUE(analyzer.orImplicationProcessor.activateOrImplicationContinuation(mb,
        gl::StrSpan(source), gl::NameMap::MAIN_ID, ((mb).nameMap).lookup(source)));
    const auto statement = gl::encodeExpression(gl::StrSpan(reverse), gl::StrSpan("main", 4), ((mb).nameMap));
    analyzer.orImplicationProcessor.registerOrImplicationSource(mb, statement);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplications).sources.count(), 1);
    ASSERT_EQ(*((mb).orDisjunctCount).find(cohort), 3);
    ASSERT_EQ(((mb).orPendingBranches).runLen(((mb).orPendingBranches).lookup(cohort)), 2);
}

TEST(or_source_release, equality_reconciles_aliases_without_retiring_the_remaining_source) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    const auto name = symmetricSourceOperator(analyzer);
    auto& mb = analyzer.body;
    const std::string original = "(" + name + "[z,b,s])";
    const std::string canonical = "(" + name + "[a,b,s])";
    const auto originalKey = putFiringFact(analyzer, original, "main", true);
    stageReleasedSourceCohort(analyzer, original,
        {"(in2[z,b,s])", "(=[z,b])", "(in2[b,z,s])"});
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    const auto key = putFiringFact(analyzer, canonical, "main", true);
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    putFiringFact(analyzer, "(=[a,z])");
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(((mb).orImplications).sources.count(), 1);
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr || ((mb).orImplications).find(originalKey) != nullptr);
    ASSERT_TRUE(((mb).intKnownStatements).find({((mb).nameMap).lookup(canonical), gl::NameMap::MAIN_ID}) != nullptr);
}

TEST(or_source_release, parent_wipe_preserves_exact_scope_ownership) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& mb = analyzer.body;
    const auto name = symmetricSourceOperator(analyzer);
    const std::string source = "(" + name + "[a,b,s])";
    const auto child = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "child");
    const auto grandchild = ((mb).nameMap).encodePush(child, "grandchild");
    const auto sibling = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "sibling");
    const auto childKey = putFiringFact(analyzer, source, ((mb).nameMap).decode(child), true);
    const auto siblingKey = putFiringFact(analyzer, source, ((mb).nameMap).decode(sibling), true);
    const auto parentKey = putFiringFact(analyzer, source, "main", true);
    stageReleasedSourceCohort(analyzer, source,
        {"(in2[a,b,s])", "(=[a,b])", "(in2[b,a,s])"}, ((mb).nameMap).decode(child));
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    ASSERT_TRUE(((mb).orImplications).find(childKey) != nullptr);
    ASSERT_TRUE(((mb).orImplications).find(siblingKey) != nullptr);
    ASSERT_TRUE(((mb).orImplications).find(parentKey) != nullptr);
    mb.wipeSubtree(grandchild);
    ASSERT_TRUE(((mb).orImplications).find(childKey) != nullptr);
    mb.wipeSubtree(child);
    ASSERT_TRUE(((mb).orImplications).find(childKey) == nullptr);
    ASSERT_TRUE(((mb).orImplications).find(siblingKey) != nullptr);
    ASSERT_TRUE(((mb).orImplications).find(parentKey) != nullptr);
}

TEST(or_source_release, original_cohort_still_derives_last_literal) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_3])", "(in[u_2,u_3])"}, 3);
    const std::vector<std::string> leaves = {"(in[a,N])", "(in[b,N])"};
    const std::string source = "(" + name + "[a,b,N])";
    putFiringFact(analyzer, source, "main", true);
    auto& mb = analyzer.body;
    stageReleasedSourceCohort(analyzer, source, leaves);
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    putFiringFact(analyzer, "!" + leaves[0]);
    for (int i = 0; i < 3 && !releasedSourceMainFact(analyzer, leaves[1]); ++i) {
        analyzer.logicBlockOperations.standardProcessing(mb, nullptr, ((mb).sameIterationInternalMail),
            ((mb).nextIterationInternalMail), -1);
        analyzer.logicBlockOperations.standardProcessing(mb, nullptr, ((mb).nextIterationInternalMail),
            ((mb).sameIterationInternalMail), -1);
        analyzer.caseProcessor.drainDeadOrBranches(mb);
        analyzer.caseProcessor.drainPendingOrReleases(mb);
    }
    ASSERT_TRUE(releasedSourceMainFact(analyzer, leaves[1]));
}

TEST(or_source_release, late_exclusion_survives_both_case_orders_and_retires_only_at_source_scope) {
    for (int firstCase : {0, 1}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_3])", "(in[u_2,u_3])"}, 3);
        analyzer.orRuleCompiler.preMintReducedOrs();
        const std::vector<std::string> leaves = {"(in[a,N])", "(in[b,N])"};
        const std::string source = "(" + name + "[a,b,N])";
        auto& mb = analyzer.body;
        const auto sourceKey = putFiringFact(analyzer, source, "main", true);
        const auto cohort = stageReleasedSourceCohort(analyzer, source, leaves);
        const std::string selected = "(" + leaves[firstCase] + ")";
        ((mb).orStarterPick).upsert(cohort, ((mb).lbStateInterner).encode(gl::StrSpan(selected)));
        analyzer.caseProcessor.drainPendingOrReleases(mb);
        const auto released = firingHeads(analyzer, ((mb).sameIterationInternalMail));
        ASSERT_EQ(released.size(), size_t{1});
        ASSERT_EQ(released[0].original, leaves[firstCase]);
        const std::string childScope = released[0].validityName;
        const auto sibling = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "other_case");
        ((mb).sameIterationInternalMail).clear();
        putFiringFact(analyzer, "!" + leaves[firstCase], childScope);
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        gl::OrImplicationSelection selection;
        ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, sourceKey, gl::NameMap::MAIN_ID, selection));
        ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(analyzer.orImplicationProcessor, mb, sourceKey, sibling, selection));
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        // The exclusion refutes the branch's own case: the branch selects no
        // reduction and is staged for the dead-branch drain
        // (D-678); the source survives.
        ASSERT_TRUE(firingHeads(analyzer, ((mb).sameIterationInternalMail)).empty());
        ASSERT_TRUE(((mb).pendingDeadOrBranches).lookup(((mb).nameMap).lookup(childScope)) != 0);
        ASSERT_TRUE(((mb).orImplications).find(sourceKey) != nullptr);
        ASSERT_EQ(*((mb).orDisjunctCount).find(cohort), 2);
        ASSERT_EQ(((mb).orPendingBranches).runLen(((mb).orPendingBranches).lookup(cohort)), 1);
        ((mb).sameIterationInternalMail).clear();
        putFiringFact(analyzer, "!" + leaves[firstCase]);
        analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
        bool parentResult = false;
        for (const auto& row : firingHeads(analyzer, ((mb).sameIterationInternalMail)))
            if (row.original == leaves[1 - firstCase] && row.validityName == "main") parentResult = true;
        ASSERT_TRUE(parentResult);
        ASSERT_TRUE(((mb).orImplications).find(sourceKey) == nullptr);
    }
}

TEST(or_source_release, residual_emitted_before_release_remains_available) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const std::string source = "(" + name + "[a,b,c,N])";
    const std::vector<std::string> leaves = {"(in[a,N])", "(in[b,N])", "(in[c,N])"};
    putFiringFact(analyzer, source, "main", true);
    putFiringFact(analyzer, "!" + leaves[0]);
    auto& mb = analyzer.body;
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto before = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(before.size(), size_t{1});
    const std::string residual = before[0].original;
    stageReleasedSourceCohort(analyzer, source, leaves);
    analyzer.caseProcessor.drainPendingOrReleases(mb);
    bool retained = false;
    for (const auto& row : firingHeads(analyzer, ((mb).sameIterationInternalMail)))
        if (row.original == residual && row.validityName == "main") retained = true;
    ASSERT_TRUE(retained);
    ASSERT_TRUE(((mb).orImplications).find(gl::packStatementKey(
        ((mb).nameMap).lookup(source), gl::NameMap::MAIN_ID)) == nullptr);
}

TEST(or_source_release, all_refuted_cohort_must_discharge_parent_contradiction) {
    for (bool branched : {false, true}) {
        gl::Memory parent;
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_3])", "(in[u_2,u_3])"}, 3);
        const std::vector<std::string> leaves = {"(in[a,N])", "(in[b,N])"};
        const std::string source = "(" + name + "[a,b,N])";
        putFiringFact(analyzer, source, "main", true);
        auto& mb = analyzer.body;
        mb.setExprKey("__contradiction__" + source);
        ((mb).parentMemory) = &parent;
        ((mb).isActive) = true;
        ((mb).primedForContradiction) = true;
        ((mb).level) = 0;
        int32_t cohort = 0;
        if (branched) {
            cohort = stageReleasedSourceCohort(analyzer, source, leaves);
            analyzer.caseProcessor.drainPendingOrReleases(mb);
            ASSERT_TRUE(((mb).orImplications).find(gl::packInt32Pair(
                ((mb).nameMap).lookup(source), gl::NameMap::MAIN_ID)) != nullptr);
        }
        ((mb).level) = 1;
        for (const auto& leaf : leaves) putFiringFact(analyzer, "!" + leaf);
        for (int step = 0; step < 4 && ((mb).isActive); ++step) {
            analyzer.logicBlockOperations.standardProcessing(mb, nullptr, ((mb).sameIterationInternalMail),
                ((mb).nextIterationInternalMail), -1);
            analyzer.logicBlockOperations.standardProcessing(mb, nullptr, ((mb).nextIterationInternalMail),
                ((mb).sameIterationInternalMail), -1);
            analyzer.caseProcessor.drainDeadOrBranches(mb);
            analyzer.caseProcessor.drainPendingOrReleases(mb);
        }
        bool mainCollision = false;
        for (const auto& leaf : leaves) {
            const gl::NameId positive = ((mb).nameMap).lookup(leaf);
            const gl::NameId negative = ((mb).nameMap).lookup("!" + leaf);
            mainCollision |= positive != 0 && negative != 0
                && ((mb).intKnownStatements).find({positive, gl::NameMap::MAIN_ID}) != nullptr
                && ((mb).intKnownStatements).find({negative, gl::NameMap::MAIN_ID}) != nullptr;
        }
        std::cout << "[OR-SOURCE-RELEASE] branched=" << branched
            << " parent_active=" << ((mb).isActive)
            << " main_collision=" << mainCollision
            << " remaining_cohorts=" << ((mb).orDisjunctCount).count() << '\n';
        ASSERT_TRUE(mainCollision);
        ASSERT_FALSE(((mb).isActive));
        gl::LbArena dischargeScratch(&gl::staticMemory());
        mb.dischargeStatementContent(dischargeScratch);
        if (branched) ASSERT_TRUE(((mb).orDisjunctCount).lookup(cohort) == 0);
        ASSERT_TRUE(((mb).orImplications).sources.empty());
        ASSERT_TRUE(((mb).orPendingBranches).empty());
        ASSERT_TRUE(((mb).orLiveBranches).empty());
    }
}

namespace {
    // An OR (or[i,p,f,n,a]) over the typing leaf (in2[i,p,f]) and the
    // conjunction i = n and p = a, the conjunction's refutation compacts
    // prepared.
    struct ConjunctionOr { std::string name, conjunction; };
    ConjunctionOr conjunctionOrFixture(gl::tests::ProverFixture& analyzer) {
        const auto conjunction = analyzer.structuralCompiler.compileExpression("(&(=[i,n])(=[p,a]))");
        const auto mapped = ce::replaceKeysInString(conjunction,
            {{"i", "u_1"}, {"p", "u_2"}, {"n", "u_4"}, {"a", "u_5"}});
        const auto name = analyzer.orRuleCompiler.findOrMintOrOperator({"(in2[u_1,u_2,u_3])", mapped}, 5);
        analyzer.orRuleCompiler.preMintReducedOrs();
        analyzer.supportingRuleCompiler.compileConjunctionRefutations();
        return {name, conjunction};
    }

    // The statements of one internal-mail channel at one scope.
    std::vector<std::string> mailStatementsAt(gl::Memory& mb, const gl::ColdMail& mail,
        const std::string& scope) {
        std::set<std::string> texts;
        for (const auto& row : gl::decodeInternalMailStatements(mail, ((mb).nameMap)))
            if (row.first.validityName == scope) texts.insert(row.first.original);
        return std::vector<std::string>(texts.begin(), texts.end());
    }

    // The origin rows of one internal-mail channel with one tag for one key.
    std::vector<std::vector<gl::ExpressionWithValidity>> mailHistoryRows(gl::Memory& mb,
        const gl::ColdMail& mail, const std::string& expression, const std::string& scope,
        const std::string& tag) {
        std::vector<std::vector<gl::ExpressionWithValidity>> rows;
        const gl::Mail decoded = gl::makeHeapMail(mail, mb.nameMap, mb.originInterner);
        for (const auto& entry : decoded.exprOriginMap) {
            if (entry.first.original != expression || entry.first.validityName != scope) continue;
            for (const auto& row : entry.second)
                if (row.first == tag) rows.push_back(row.second);
        }
        return rows;
    }

    // The history rows with one tag of one key, each its dependency list.
    std::vector<std::vector<gl::ExpressionWithValidity>> historyRows(gl::Memory& mb,
        const std::string& expression, const std::string& scope, const std::string& tag) {
        std::vector<std::vector<gl::ExpressionWithValidity>> rows;
        for (const auto& entry : gl::decodeOriginMapSorted(((mb).exprOriginMap), ((mb).originInterner))) {
            if (entry.first.first != expression || entry.first.second != scope) continue;
            for (const auto& row : entry.second)
                if (row.first == tag) rows.push_back(row.second);
        }
        return rows;
    }
}

TEST(or_case_scope_refutations, reflexive_equality_span_matrix) {
    using gl::tests::OrImplicationProcessorFixture;
    ASSERT_TRUE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[a,a])")));
    ASSERT_TRUE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[1,1])")));
    ASSERT_TRUE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(
        gl::StrSpan("(=[int_0_lev_1_47,int_0_lev_1_47])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[a,b])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("!(=[a,a])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(in[a,a])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[,])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[a,a,a])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[(f[a]),(f[a])])")));
    ASSERT_FALSE(OrImplicationProcessorFixture::isReflexiveEqualitySpan(gl::StrSpan("(=[a,ab])")));
}

TEST(or_case_scope_refutations, no_eager_compacts_published_and_direct_fact_refutes_on_demand) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& mb = analyzer.body;
    const auto fixture = conjunctionOrFixture(analyzer);
    const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
    const auto rulesBefore = mb.overallHashMemory.originals.count();
    const auto key = putFiringFact(analyzer, source, "main", true, true);
    const auto* stored = mb.orImplications.find(key);
    ASSERT_TRUE(stored != nullptr);
    ASSERT_TRUE((stored->flags & gl::OrImplications::HasAndLeaf) != 0);
    // Zero eager conjunction-refutation compacts are emitted at registration.
    ASSERT_TRUE(mailStatementsAt(mb, mb.sameIterationInternalMail, "main").empty());
    ASSERT_EQ(mb.overallHashMemory.originals.count(), rulesBefore);

    gl::ColdMail& out = mb.nextIterationInternalMail;
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    ASSERT_TRUE(out.statementsEmpty());
    ASSERT_TRUE(mb.orImplicationMatches.conjunctionEvaluations.empty());

    putFiringFact(analyzer, "!(=[i,n])", "main", false, false);
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    const std::string negLeaf = "!" + fixture.conjunction;
    ASSERT_TRUE(mailStatementsAt(mb, out, "main") == std::vector<std::string>{negLeaf});
    ASSERT_TRUE(mb.orImplicationMatches.conjunctionEvaluations.empty());
    // Conjunction refutation does not retire the OR source.
    ASSERT_TRUE(mb.orImplications.find(key) != nullptr);

    const std::string rule = "(>[]!(=[i,n])" + negLeaf + ")";
    const auto expansions = historyRows(mb, rule, "main", "expansion");
    ASSERT_EQ(expansions.size(), std::size_t(1));
    const std::vector<gl::ExpressionWithValidity> expectedExpansion{{source, "main"}};
    ASSERT_TRUE(expansions[0] == expectedExpansion);
    const auto implications = mailHistoryRows(mb, out, negLeaf, "main", "implication");
    ASSERT_EQ(implications.size(), std::size_t(1));
    ASSERT_EQ(implications[0].size(), std::size_t(2));
    ASSERT_TRUE(implications[0][0] == (gl::ExpressionWithValidity{rule, "main"}));
    ASSERT_TRUE(implications[0][1] == (gl::ExpressionWithValidity{"!(=[i,n])", "main"}));
    // Absorbing !(leaf) suppresses conjunction-refutation re-emission and lets
    // ordinary OR reduction derive the surviving leaf (in2[i,p,f]).
    putFiringFact(analyzer, negLeaf, "main", false, true);
    out.clear();
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::evaluateConjunctionRefutations(
        analyzer.orImplicationProcessor, mb, key, gl::NameMap::MAIN_ID, out));
    ASSERT_TRUE(out.statementsEmpty());
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    ASSERT_TRUE(mailStatementsAt(mb, out, "main") == std::vector<std::string>{"(in2[i,p,f])"});
}

TEST(or_case_scope_refutations, respelling_descendant_scope_refutes_on_demand_with_equality_bridge) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& mb = analyzer.body;
    const auto fixture = conjunctionOrFixture(analyzer);
    const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
    const auto key = putFiringFact(analyzer, source, "main", true, true);
    ASSERT_TRUE(mailStatementsAt(mb, mb.sameIterationInternalMail, "main").empty());

    const auto child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "refutation_child");
    const auto sibling = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "refutation_sibling");
    const std::string childName = mb.nameMap.decode(child);
    const std::string siblingName = mb.nameMap.decode(sibling);
    putFiringFact(analyzer, "(=[h,i])", childName);
    putFiringFact(analyzer, "(=[x,y])", siblingName);
    putFiringFact(analyzer, "!(=[h,n])", childName);

    gl::ColdMail& out = mb.nextIterationInternalMail;
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    const std::string respelled = "(" + fixture.name + "[h,p,f,n,a])";
    const std::string respelledLeaf = ce::replaceKeysInString(fixture.conjunction, {{"i", "h"}});
    const std::string negRespelledLeaf = "!" + respelledLeaf;
    ASSERT_TRUE(mailStatementsAt(mb, out, childName) == std::vector<std::string>{negRespelledLeaf});
    ASSERT_TRUE(mailStatementsAt(mb, out, siblingName).empty());
    ASSERT_TRUE(mailStatementsAt(mb, out, "main").empty());
    ASSERT_TRUE(mb.orImplicationMatches.conjunctionEvaluations.empty());
    ASSERT_TRUE(mb.orImplications.find(key) != nullptr);

    const auto bridges = historyRows(mb, respelled, childName, "equality1");
    ASSERT_EQ(bridges.size(), std::size_t(1));
    ASSERT_EQ(bridges[0].size(), std::size_t(2));
    ASSERT_TRUE(std::find(bridges[0].begin(), bridges[0].end(),
        gl::ExpressionWithValidity{source, "main"}) != bridges[0].end());
    const std::string rule = "(>[]!(=[h,n])" + negRespelledLeaf + ")";
    const auto expansions = historyRows(mb, rule, childName, "expansion");
    ASSERT_EQ(expansions.size(), std::size_t(1));
    const std::vector<gl::ExpressionWithValidity> expectedExpansion{{respelled, childName}};
    ASSERT_TRUE(expansions[0] == expectedExpansion);
    const auto implications = mailHistoryRows(mb, out, negRespelledLeaf, childName, "implication");
    ASSERT_EQ(implications.size(), std::size_t(1));
    ASSERT_TRUE(implications[0][0] == (gl::ExpressionWithValidity{rule, childName}));
    ASSERT_TRUE(implications[0][1] == (gl::ExpressionWithValidity{"!(=[h,n])", childName}));

    // Absorbing the derived negated conjunction reduces the OR to (in2[h,p,f]) at child.
    putFiringFact(analyzer, negRespelledLeaf, childName, false, true);
    out.clear();
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    ASSERT_TRUE(mailStatementsAt(mb, out, childName) == std::vector<std::string>{"(in2[h,p,f])"});
}

TEST(or_case_scope_refutations, reflexive_equality_premise_refutes_without_stored_equality_row) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& mb = analyzer.body;
    const auto conj = analyzer.structuralCompiler.compileExpression("(&(=[a,b])!(=[c,d]))");
    const auto mapped = ce::replaceKeysInString(conj, {{"a", "u_1"}, {"b", "u_2"}, {"c", "u_3"}, {"d", "u_4"}});
    const auto orName = analyzer.orRuleCompiler.findOrMintOrOperator({"(in[u_1,u_2])", mapped}, 4);
    analyzer.orRuleCompiler.preMintReducedOrs();
    analyzer.supportingRuleCompiler.compileConjunctionRefutations();

    // Case 1: literally reflexive at main.
    const std::string literalSource = "(" + orName + "[a,b,x,x])";
    const std::string literalConj = ce::replaceKeysInString(conj, {{"a", "a"}, {"b", "b"}, {"c", "x"}, {"d", "x"}});
    putFiringFact(analyzer, literalSource, "main", true, true);
    gl::ColdMail& out = mb.nextIterationInternalMail;
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    const std::string negLiteral = "!" + literalConj;
    ASSERT_TRUE(mailStatementsAt(mb, out, "main") == std::vector<std::string>{negLiteral});
    ASSERT_TRUE(mb.intKnownStatements.find(
        gl::StatementKey{mb.nameMap.encode("(=[x,x])"), gl::NameMap::MAIN_ID}) == nullptr);
    const std::string literalRule = "(>[](=[x,x])" + negLiteral + ")";
    ASSERT_EQ(historyRows(mb, literalRule, "main", "expansion").size(), std::size_t(1));
    const auto literalImp = mailHistoryRows(mb, out, negLiteral, "main", "implication");
    ASSERT_EQ(literalImp.size(), std::size_t(1));
    ASSERT_TRUE(literalImp[0][0] == (gl::ExpressionWithValidity{literalRule, "main"}));
    ASSERT_TRUE(literalImp[0][1] == (gl::ExpressionWithValidity{"(=[x,x])", "main"}));

    // Case 2: descendant equality collapses !(=[c,d]) to !(=[c,c]).
    out.clear();
    const std::string eqSource = "(" + orName + "[a,b,c,d])";
    putFiringFact(analyzer, eqSource, "main", true, true);
    const auto child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "refl_child");
    const std::string childName = mb.nameMap.decode(child);
    putFiringFact(analyzer, "(=[c,d])", childName);
    analyzer.orImplicationProcessor.drainOrImplications(mb, out);
    const std::string respelledConj = ce::replaceKeysInString(conj, {{"a", "a"}, {"b", "b"}, {"c", "c"}, {"d", "c"}});
    const std::string negRespelled = "!" + respelledConj;
    ASSERT_TRUE(mailStatementsAt(mb, out, childName) == std::vector<std::string>{negRespelled});
    const std::string childRule = "(>[](=[c,c])" + negRespelled + ")";
    const auto childImp = mailHistoryRows(mb, out, negRespelled, childName, "implication");
    ASSERT_EQ(childImp.size(), std::size_t(1));
    ASSERT_TRUE(childImp[0][0] == (gl::ExpressionWithValidity{childRule, childName}));
    ASSERT_TRUE(childImp[0][1] == (gl::ExpressionWithValidity{"(=[c,c])", childName}));
}

TEST(or_case_scope_refutations, locality_upgrade_ban_disintegration_hypo_isolation_and_nested_and) {
    // 1. External source + external fact do not fire; upgrading source to local fires.
    {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const auto fixture = conjunctionOrFixture(analyzer);
        const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
        putFiringFact(analyzer, source, "main", true, false);
        putFiringFact(analyzer, "!(=[i,n])", "main", false, false);
        gl::ColdMail& out = mb.nextIterationInternalMail;
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        ASSERT_TRUE(out.statementsEmpty());
        // Upgrade source to local and re-register through registerOrImplicationSource.
        const gl::NameId srcId = mb.nameMap.lookup(gl::StrSpan(source));
        auto upgradedFlags = *mb.intKnownStatements.find(gl::StatementKey{srcId, gl::NameMap::MAIN_ID});
        upgradedFlags.local = true;
        mb.intKnownStatements.upsert(gl::StatementKey{srcId, gl::NameMap::MAIN_ID}, upgradedFlags);
        analyzer.orImplicationProcessor.registerOrImplicationSource(mb,
            gl::encodeExpression(gl::StrSpan(source), gl::StrSpan("main", 4), mb.nameMap));
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        ASSERT_TRUE(mailStatementsAt(mb, out, "main") == std::vector<std::string>{"!" + fixture.conjunction});
    }
    // 2. ban_disintegration suppresses on-demand conjunction refutations.
    {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        analyzer.parameters.ban_disintegration = true;
        auto& mb = analyzer.body;
        const auto fixture = conjunctionOrFixture(analyzer);
        const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
        putFiringFact(analyzer, source, "main", true, true);
        putFiringFact(analyzer, "!(=[i,n])", "main", false, true);
        gl::ColdMail& out = mb.nextIterationInternalMail;
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        ASSERT_TRUE(out.statementsEmpty());
    }
    // 3. _hypo_ isolation blocks non-main ancestor OR source and non-anchor ancestor facts.
    {
        // 3a. Non-main ancestor OR source with _hypo_ fact is blocked.
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const auto fixture = conjunctionOrFixture(analyzer);
        const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
        const auto anc = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "anc_scope");
        const auto hypo = mb.nameMap.encodePush(anc, "_var0_x_hypo_g");
        const std::string ancName = mb.nameMap.decode(anc);
        const std::string hypoName = mb.nameMap.decode(hypo);
        putFiringFact(analyzer, source, ancName, true, true);
        putFiringFact(analyzer, "!(=[i,n])", hypoName, false, true);
        gl::ColdMail& out = mb.nextIterationInternalMail;
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        ASSERT_TRUE(mailStatementsAt(mb, out, hypoName).empty());

        // 3b. _hypo_ OR source with non-anchor main fact is blocked.
        gl::tests::ProverFixture analyzer2("Peano");
        analyzer2.parameters.trackHistory = false;
        auto& mb2 = analyzer2.body;
        const auto fixture2 = conjunctionOrFixture(analyzer2);
        const std::string source2 = "(" + fixture2.name + "[i,p,f,n,a])";
        const auto hypo2 = mb2.nameMap.encodePush(gl::NameMap::MAIN_ID, "_var0_x_hypo_g");
        const std::string hypoName2 = mb2.nameMap.decode(hypo2);
        putFiringFact(analyzer2, source2, hypoName2, true, true);
        putFiringFact(analyzer2, "!(=[i,n])", "main", false, true);
        gl::ColdMail& out2 = mb2.nextIterationInternalMail;
        analyzer2.orImplicationProcessor.drainOrImplications(mb2, out2);
        ASSERT_TRUE(mailStatementsAt(mb2, out2, hypoName2).empty());

        // 3c. Main OR source with same-scope _hypo_ fact is permitted.
        gl::tests::ProverFixture analyzer3("Peano");
        analyzer3.parameters.trackHistory = false;
        auto& mb3 = analyzer3.body;
        const auto fixture3 = conjunctionOrFixture(analyzer3);
        const std::string source3 = "(" + fixture3.name + "[i,p,f,n,a])";
        const auto hypo3 = mb3.nameMap.encodePush(gl::NameMap::MAIN_ID, "_var0_x_hypo_g");
        const std::string hypoName3 = mb3.nameMap.decode(hypo3);
        putFiringFact(analyzer3, source3, "main", true, true);
        putFiringFact(analyzer3, "!(=[i,n])", hypoName3, false, true);
        gl::ColdMail& out3 = mb3.nextIterationInternalMail;
        analyzer3.orImplicationProcessor.drainOrImplications(mb3, out3);
        ASSERT_TRUE(mailStatementsAt(mb3, out3, hypoName3)
            == std::vector<std::string>{"!" + fixture3.conjunction});
    }
    // 4. Nested conjunction leaf refutes on an inner conjunct complement.
    {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        auto& mb = analyzer.body;
        const auto inner = analyzer.structuralCompiler.compileExpression("(&(=[a,b])(in[a,N]))");
        const auto outer = analyzer.structuralCompiler.compileExpression("(&" + inner + "(=[c,d]))");
        const auto mapped = ce::replaceKeysInString(outer,
            {{"a", "u_1"}, {"b", "u_2"}, {"c", "u_3"}, {"d", "u_4"}, {"N", "u_5"}});
        const auto orName = analyzer.orRuleCompiler.findOrMintOrOperator({"(in[u_3,u_5])", mapped}, 5);
        analyzer.orRuleCompiler.preMintReducedOrs();
        analyzer.supportingRuleCompiler.compileConjunctionRefutations();
        putFiringFact(analyzer, "(" + orName + "[a,b,c,d,N])", "main", true, true);
        putFiringFact(analyzer, "!(in[a,N])", "main", false, true);
        gl::ColdMail& out = mb.nextIterationInternalMail;
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        ASSERT_TRUE(mailStatementsAt(mb, out, "main") == std::vector<std::string>{"!" + outer});
    }
}

TEST(or_case_scope_refutations, lean_selection_verify_parity_on_multi_carrier_conjunction_refutation) {
    const auto runScenario = [](bool lean) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        auto& mb = analyzer.body;
        const auto fixture = conjunctionOrFixture(analyzer);
        const std::string source = "(" + fixture.name + "[i,p,f,n,a])";
        putFiringFact(analyzer, source, "main", true, true);
        putFiringFact(analyzer, "(=[i,j])", "main", false, false);
        putFiringFact(analyzer, "!(=[j,n])", "main", false, false);
        putFiringFact(analyzer, "!(=[i,n])", "main", false, true);
        gl::ColdMail& out = mb.nextIterationInternalMail;
        analyzer.orImplicationProcessor.drainOrImplications(mb, out);
        return mailStatementsAt(mb, out, "main");
    };
    const auto full = runScenario(false);
    const auto lean = runScenario(true);
    ASSERT_TRUE(!full.empty());
    ASSERT_TRUE(full == lean);
}

// ---------------------------------------------------------------------------
// Table join (D-807): finite tables that share a variable are
// joined into one table whose cases fix every variable.
// ---------------------------------------------------------------------------
namespace {
    // A two-input gate over the constants z and o with the inputs a and b:
    // the compiled table whose output wire is @p output and takes the values
    // @p outputs for the inputs (z,z), (z,o), (o,z), (o,o).
    std::string tableJoinGate(gl::tests::ProverFixture& analyzer, const char* output, const int outputs[4]) {
        const auto bit = [](int value) { return value != 0 ? "o" : "z"; };
        std::string rows[4];
        for (int i = 0; i < 4; ++i) {
            rows[i] = std::string("(&(=[a,") + bit(i / 2) + "])(&(=[b," + bit(i % 2) + "])(=[" + output + ","
                + bit(outputs[i]) + "])))";
        }
        return analyzer.structuralCompiler.compileNegatedConjunction(
            "!(&!" + rows[0] + "(&!" + rows[1] + "(&!" + rows[2] + "!" + rows[3] + ")))", "");
    }

    // The gate fact with actual names: z and o are the anchor's zero and one
    // (2 and 6), a, b the inputs 9 and 10, c and t the outputs 11 and 12.
    std::string tableJoinInstance(const std::string& compact) {
        return ce::replaceKeysInString(compact,
            {{"z", "2"}, {"o", "6"}, {"a", "9"}, {"b", "10"}, {"c", "11"}, {"t", "12"}});
    }

    // The group key of table facts: the tables in text order, their arguments
    // numbered by first appearance, then the numbers of the anchor arguments.
    std::string tableJoinKey(std::vector<std::string> tables, const std::set<std::string>& anchors) {
        std::sort(tables.begin(), tables.end());
        std::vector<std::string> names;
        std::string key;
        for (const std::string& table : tables) {
            key += "(" + gl::extractExpressionUniversalSpan(gl::StrSpan(table)).toStdString() + "[";
            bool first = true;
            for (const std::string& argument : ce::getArgs(table)) {
                auto found = std::find(names.begin(), names.end(), argument);
                if (found == names.end()) {
                    names.push_back(argument);
                    found = names.end() - 1;
                }
                key += (first ? "" : ",") + std::to_string(found - names.begin() + 1);
                first = false;
            }
            key += "])";
        }
        key += "|";
        bool first = true;
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (anchors.count(names[i]) == 0) continue;
            key += (first ? "" : ",") + std::to_string(i + 1);
            first = false;
        }
        return key;
    }

    const int kTableJoinAnd[4] = {0, 0, 0, 1};
    const int kTableJoinXor[4] = {0, 1, 1, 0};

    // Two table facts whose join needs the inequality of the constants: the
    // first fixes a to z, the second lets a be z with c = q or o with c = r.
    // The combination "a = z and a = o, c = r" proves no row of the join, so
    // it must be impossible. Actual names: z, o the anchor's 2 and 6, a, d,
    // c, q, r the names 9 to 13.
    std::pair<std::string, std::string> tableJoinGuardedTables(gl::tests::ProverFixture& analyzer) {
        const std::string first = analyzer.structuralCompiler.compileNegatedConjunction(
            "!(&!(&(=[a,z])(=[d,z]))!(&(=[a,z])(=[d,o])))", "");
        const std::string second = analyzer.structuralCompiler.compileNegatedConjunction(
            "!(&!(&(=[a,z])(=[c,q]))!(&(=[a,o])(=[c,r])))", "");
        const std::map<std::string, std::string> names{
            {"z", "2"}, {"o", "6"}, {"a", "9"}, {"d", "10"}, {"c", "11"}, {"q", "12"}, {"r", "13"}};
        return { ce::replaceKeysInString(first, names), ce::replaceKeysInString(second, names) };
    }

    // Make a statement known at main with one level.
    void tableJoinKnow(gl::Memory& memory, const std::string& text, int level) {
        const auto key = gl::packStatementKey(((memory).nameMap).encode(text), gl::NameMap::MAIN_ID);
        gl::upsertStatementKey(((memory).intKnownStatements), key, /*local=*/true);
        int levels[1] = { level };
        ((memory).intStatementLevelsMap).assignSet(key, levels, 1);
    }

    // Make a table fact known at main and give it a cohort at main whose four
    // cases are all pending.
    int32_t tableJoinCohort(gl::Memory& memory, const std::string& table, int level) {
        tableJoinKnow(memory, table, level);
        const int32_t cid = gl::mintOrCohortId(((memory).lbStateInterner),
            ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
            ((memory).lbStateInterner).encode(gl::StrSpan(table)));
        ((memory).orDisjunctCount).insert(cid, 4);
        const gl::DecodedIdLess less{ &((memory).lbStateInterner) };
        for (int i = 0; i < 4; ++i) {
            const std::string leaf = "((leaf" + std::to_string(i) + "[9]))";
            ((memory).orPendingBranches).insertSorted(cid, ((memory).lbStateInterner).encode(gl::StrSpan(leaf)), less);
        }
        ((memory).orPendingLevels).insertSorted(cid, level, [](int32_t a, int32_t b) { return a < b; });
        return cid;
    }
}

// A gate is a finite table; a negated gate, an equality and an OR with an
// alternative that is no equality are not.
TEST(table_join, a_gate_is_a_finite_table_and_other_statements_are_not) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string gate = tableJoinInstance(tableJoinGate(analyzer, "c", kTableJoinAnd));
    const std::string negated = "!" + gate;
    const std::string equality = "(=[9,10])";
    const std::string mixedName = analyzer.orRuleCompiler.findOrMintOrOperator({"(in[u_1,u_2])", "(=[u_1,u_2])"}, 2);
    const std::string mixed = "(" + mixedName + "[9,1])";
    ASSERT_TRUE(analyzer.definitions.isFiniteTable(gl::StrSpan(gate)));
    ASSERT_FALSE(analyzer.definitions.isFiniteTable(gl::StrSpan(negated)));
    ASSERT_FALSE(analyzer.definitions.isFiniteTable(gl::StrSpan(equality)));
    ASSERT_FALSE(analyzer.definitions.isFiniteTable(gl::StrSpan(mixed)));
}

// A requested key waits once, the barrier takes it, and the pool is empty
// afterwards; a key that was never compiled has no entry.
TEST(table_join, a_requested_key_waits_once_until_the_barrier_takes_it) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string key = "(or1[1,2,3])(or2[1,2,4])|1,2";
    ASSERT_TRUE(analyzer.definitions.tableJoin(gl::StrSpan(key)) == nullptr);
    analyzer.definitions.requestTableJoin(gl::StrSpan(key));
    analyzer.definitions.requestTableJoin(gl::StrSpan(key));
    const std::vector<std::string> taken = analyzer.definitions.takeTableJoinRequests();
    ASSERT_EQ(taken.size(), std::size_t(1));
    ASSERT_TRUE(taken[0] == key);
    ASSERT_TRUE(analyzer.definitions.takeTableJoinRequests().empty());
}

// More than 64 distinct keys requested in one burst are deduplicated, returned
// in ascending sorted order, and cleared when taken.
TEST(table_join, many_distinct_requested_keys_dedup_and_sort) {
    gl::tests::ProverFixture analyzer("Peano");
    std::vector<std::string> expected;
    for (int i = 99; i >= 0; --i) {
        std::string key = "(or1[1,2])(or" + std::to_string(100 + i) + "[1,3])|1";
        analyzer.definitions.requestTableJoin(gl::StrSpan(key));
        analyzer.definitions.requestTableJoin(gl::StrSpan(key));
        expected.push_back(std::move(key));
    }
    std::sort(expected.begin(), expected.end());
    const std::vector<std::string> taken = analyzer.definitions.takeTableJoinRequests();
    ASSERT_EQ(taken.size(), std::size_t(100));
    ASSERT_EQ(taken, expected);
    ASSERT_TRUE(analyzer.definitions.takeTableJoinRequests().empty());
}

// The AND gate and the XOR gate over the same inputs join into one table of
// four rows. A dropped combination gives an input both constants, which
// makes every row of the join true, so the join needs no inequality. Without
// anchor arguments no row combination is dropped, so there is no join.
TEST(table_join, two_gates_over_the_same_inputs_join_into_four_rows) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string andGate = tableJoinInstance(tableJoinGate(analyzer, "c", kTableJoinAnd));
    const std::string xorGate = tableJoinInstance(tableJoinGate(analyzer, "t", kTableJoinXor));
    const auto entry = analyzer.structuralCompiler.buildTableJoin(tableJoinKey({andGate, xorGate}, {"2", "6"}));
    ASSERT_FALSE(entry.compact.empty());
    ASSERT_EQ(entry.arity, 6);
    ASSERT_TRUE(entry.needed.empty());
    const auto joined = analyzer.definitions.entries().find(
        gl::extractExpressionUniversalSpan(gl::StrSpan(entry.compact)).toStdString());
    ASSERT_TRUE(joined != analyzer.definitions.entries().end());
    ASSERT_TRUE(joined->second.category == "or");
    ASSERT_TRUE(joined->second.caseTable);
    const gl::StaticLogicalEntity* staticJoined = analyzer.definitions.staticImage().compiledEntity(
        gl::extractExpressionUniversalSpan(gl::StrSpan(entry.compact)));
    ASSERT_TRUE(staticJoined != nullptr);
    ASSERT_EQ(staticJoined->caseTable, joined->second.caseTable);
    ASSERT_EQ(joined->second.elements.size(), std::size_t(4));
    ASSERT_EQ(static_cast<int>(ce::getArgs(entry.compact).size()), 6);
    ASSERT_TRUE(analyzer.structuralCompiler.buildTableJoin(tableJoinKey({andGate, xorGate}, {})).compact.empty());
}

// The barrier compiles a requested key once and stores its entry.
TEST(table_join, the_barrier_compiles_each_requested_key_once) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string andGate = tableJoinInstance(tableJoinGate(analyzer, "c", kTableJoinAnd));
    const std::string xorGate = tableJoinInstance(tableJoinGate(analyzer, "t", kTableJoinXor));
    const std::string key = tableJoinKey({andGate, xorGate}, {"2", "6"});
    analyzer.definitions.requestTableJoin(gl::StrSpan(key));
    ASSERT_EQ(analyzer.structuralCompiler.compileRequestedTableJoins(), 1);
    ASSERT_TRUE(analyzer.definitions.tableJoin(gl::StrSpan(key)) != nullptr);
    analyzer.definitions.requestTableJoin(gl::StrSpan(key));
    ASSERT_EQ(analyzer.structuralCompiler.compileRequestedTableJoins(), 0);
}

// A dropped combination that proves no row of the join makes the join need
// the inequality of the constants it joins.
TEST(table_join, a_dropped_combination_that_proves_no_row_needs_the_inequality) {
    gl::tests::ProverFixture analyzer("Peano");
    const auto tables = tableJoinGuardedTables(analyzer);
    const auto entry = analyzer.structuralCompiler.buildTableJoin(
        tableJoinKey({tables.first, tables.second}, {"2", "6"}));
    ASSERT_FALSE(entry.compact.empty());
    ASSERT_EQ(entry.needed.size(), std::size_t(1));
    const auto joined = analyzer.definitions.entries().find(
        gl::extractExpressionUniversalSpan(gl::StrSpan(entry.compact)).toStdString());
    ASSERT_TRUE(joined != analyzer.definitions.entries().end());
    ASSERT_EQ(joined->second.elements.size(), std::size_t(2));
}

// Two table cohorts of one scope that share a variable and whose join needs
// the inequality of the constants: the first drain asks for the join and
// holds both; with the entry and without the inequality both are held
// again; with the inequality the joined table is mailed with the union of
// the levels and its `table join` row citing both tables and the
// inequality, and both cohorts lose their pending cases but keep their
// count rows.
TEST(table_join, two_table_cohorts_of_one_scope_are_asked_for_held_and_joined) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto guarded = tableJoinGuardedTables(analyzer);
    const std::string andGate = guarded.first;
    const std::string xorGate = guarded.second;
    gl::Memory memory;
    memory.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    const gl::NameId mainId = ((memory).nameMap).encode("main");
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const int32_t andCohort = tableJoinCohort(memory, andGate, 3);
    const int32_t xorCohort = tableJoinCohort(memory, xorGate, 5);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);

    // 1. No entry: the key is requested, both cohorts are staged again.
    int32_t staged[2] = { andCohort, xorCohort };
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 0);
    ASSERT_EQ(staged[0], 0);
    ASSERT_EQ(staged[1], 0);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 2);
    ASSERT_EQ(analyzer.structuralCompiler.compileRequestedTableJoins(), 1);

    // 2. The entry exists, the inequality of the constants is unknown: held.
    ((memory).pendingOrReleases).resetToFresh();
    staged[0] = andCohort; staged[1] = xorCohort;
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 0);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 2);
    ASSERT_TRUE(gl::decodeInternalMailStatements(((memory).sameIterationInternalMail), ((memory).nameMap)).empty());

    // 3. The inequality is known: the joined table is mailed.
    tableJoinKnow(memory, "!(=[2,6])", -1);
    ((memory).pendingOrReleases).resetToFresh();
    staged[0] = andCohort; staged[1] = xorCohort;
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 1);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 0);
    ASSERT_EQ(((memory).orPendingBranches).lookup(andCohort), 0);
    ASSERT_EQ(((memory).orPendingBranches).lookup(xorCohort), 0);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(andCohort) != 0);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(xorCohort) != 0);
    std::string joined;
    for (const auto& row : gl::decodeInternalMailStatements(((memory).sameIterationInternalMail), ((memory).nameMap))) {
        ASSERT_TRUE(row.first.validityName == "main");
        ASSERT_EQ(row.second, (std::set<int>{ 3, 5 }));
        joined = row.first.original;
    }
    ASSERT_TRUE(analyzer.definitions.isFiniteTable(gl::StrSpan(joined)));
    // Six arguments: the name r stands in no row of the joined table.
    ASSERT_EQ(static_cast<int>(ce::getArgs(joined).size()), 6);
    bool sawRow = false;
    for (const auto& row : gl::decodeInternalMailOrigins(((memory).sameIterationInternalMail), ((memory).originInterner))) {
        if (row.first.original != joined) continue;
        for (const auto& line : row.second) {
            if (line.first != "table join") continue;
            sawRow = true;
            ASSERT_EQ(line.second.size(), std::size_t(3));
        }
    }
    ASSERT_TRUE(sawRow);
}

// Two gate cohorts over the same inputs need no inequality: the first drain
// asks for the join and holds both, and once the barrier has compiled it the
// next drain mails the joined table with a `table join` row citing the two
// gates only.
TEST(table_join, two_gate_cohorts_join_without_an_inequality) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const std::string andGate = tableJoinInstance(tableJoinGate(analyzer, "c", kTableJoinAnd));
    const std::string xorGate = tableJoinInstance(tableJoinGate(analyzer, "t", kTableJoinXor));
    gl::Memory memory;
    memory.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    const int32_t andCohort = tableJoinCohort(memory, andGate, 3);
    const int32_t xorCohort = tableJoinCohort(memory, xorGate, 5);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    int32_t staged[2] = { andCohort, xorCohort };
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 0);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 2);
    ASSERT_EQ(analyzer.structuralCompiler.compileRequestedTableJoins(), 1);
    ((memory).pendingOrReleases).resetToFresh();
    staged[0] = andCohort; staged[1] = xorCohort;
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 1);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 0);
    ASSERT_EQ(((memory).orPendingBranches).lookup(andCohort), 0);
    std::string joined;
    for (const auto& row : gl::decodeInternalMailStatements(((memory).sameIterationInternalMail), ((memory).nameMap))) {
        ASSERT_EQ(row.second, (std::set<int>{ 3, 5 }));
        joined = row.first.original;
    }
    ASSERT_EQ(static_cast<int>(ce::getArgs(joined).size()), 6);
    bool sawRow = false;
    for (const auto& row : gl::decodeInternalMailOrigins(((memory).sameIterationInternalMail), ((memory).originInterner))) {
        if (row.first.original != joined) continue;
        for (const auto& line : row.second) {
            if (line.first != "table join") continue;
            sawRow = true;
            ASSERT_EQ(line.second.size(), std::size_t(2));
        }
    }
    ASSERT_TRUE(sawRow);
}

// Two table cohorts of one scope whose registered join, filled, is the first
// table itself: nothing is deposited and no history row is written; the
// first cohort keeps its four pending cases, its level row and its staged
// entry, so it releases its case in this drain; the second cohort loses its
// pending cases and its level row, keeps its count row, and its staged entry
// becomes 0.
TEST(table_join, a_join_that_is_one_of_its_own_tables_keeps_that_tables_cases) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto guarded = tableJoinGuardedTables(analyzer);
    const std::string first = std::min(guarded.first, guarded.second);
    const std::string second = std::max(guarded.first, guarded.second);
    gl::Memory memory;
    memory.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    const int32_t firstCohort = tableJoinCohort(memory, first, 3);
    const int32_t secondCohort = tableJoinCohort(memory, second, 5);

    // The registered join is the first table with its arguments as
    // placeholders: the key numbers the arguments by first appearance, and
    // the first table in text order comes first.
    std::vector<std::string> names;
    std::string compact = "(" + gl::extractExpressionUniversalSpan(gl::StrSpan(first)).toStdString() + "[";
    bool firstArgument = true;
    for (const std::string& argument : ce::getArgs(first)) {
        auto found = std::find(names.begin(), names.end(), argument);
        if (found == names.end()) {
            names.push_back(argument);
            found = names.end() - 1;
        }
        compact += (firstArgument ? "tj" : ",tj") + std::to_string(found - names.begin() + 1);
        firstArgument = false;
    }
    compact += "])";
    for (const std::string& argument : ce::getArgs(second))
        if (std::find(names.begin(), names.end(), argument) == names.end()) names.push_back(argument);
    gl::CompiledDefinitionRegistry::TableJoinEntry entry;
    entry.compact = compact;
    entry.arity = static_cast<int>(names.size());
    gl::CompiledDefinitionFixture::tableJoins(analyzer.definitions).emplace(
        tableJoinKey({first, second}, {"2", "6"}), entry);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    int32_t staged[2] = { firstCohort, secondCohort };
    ASSERT_EQ(analyzer.caseProcessor.joinTableCohorts(memory, staged, 2, strings), 0);
    ASSERT_TRUE(memory.mutatedThisBurst);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 0);
    ASSERT_EQ(staged[0], firstCohort);
    ASSERT_EQ(staged[1], 0);
    const int32_t firstPending = ((memory).orPendingBranches).lookup(firstCohort);
    ASSERT_TRUE(firstPending != 0);
    ASSERT_EQ(((memory).orPendingBranches).runLen(firstPending), 4);
    const int32_t firstLevels = ((memory).orPendingLevels).lookup(firstCohort);
    ASSERT_TRUE(firstLevels != 0);
    ASSERT_EQ(((memory).orPendingLevels).runLen(firstLevels), 1);
    ASSERT_EQ(((memory).orPendingLevels).valueAt(firstLevels, 0), 3);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(firstCohort) != 0);
    ASSERT_EQ(((memory).orPendingBranches).lookup(secondCohort), 0);
    ASSERT_EQ(((memory).orPendingLevels).lookup(secondCohort), 0);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(secondCohort) != 0);
    ASSERT_TRUE(gl::decodeInternalMailStatements(((memory).sameIterationInternalMail), ((memory).nameMap)).empty());
    ASSERT_TRUE(gl::decodeInternalMailOrigins(((memory).sameIterationInternalMail), ((memory).originInterner)).empty());
}

// A joined table is a case table: it keeps the K-rules of its mint, and the
// closure seam compiles no reduced or and no subset-exclusion rule for it.
TEST(table_join, a_joined_table_is_a_case_table_without_reduced_ors) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string andGate = tableJoinInstance(tableJoinGate(analyzer, "c", kTableJoinAnd));
    const std::string xorGate = tableJoinInstance(tableJoinGate(analyzer, "t", kTableJoinXor));
    analyzer.orRuleCompiler.preMintReducedOrs();
    const auto countOrs = [&]() {
        std::size_t count = 0;
        for (const auto& item : analyzer.definitions.entries()) if (item.second.category == "or") ++count;
        return count;
    };
    const std::size_t before = countOrs();
    const auto entry = analyzer.structuralCompiler.buildTableJoin(tableJoinKey({andGate, xorGate}, {"2", "6"}));
    ASSERT_FALSE(entry.compact.empty());
    ASSERT_EQ(countOrs(), before + 1);
    analyzer.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(countOrs(), before + 1);
    const auto joined = analyzer.definitions.entries().find(
        gl::extractExpressionUniversalSpan(gl::StrSpan(entry.compact)).toStdString());
    ASSERT_TRUE(joined != analyzer.definitions.entries().end());
    ASSERT_TRUE(joined->second.caseTable);
    ASSERT_EQ(joined->second.implications.size(), std::size_t(4));
    // The gates keep their complete rule lists.
    const auto gate = analyzer.definitions.entries().find(
        gl::extractExpressionUniversalSpan(gl::StrSpan(andGate)).toStdString());
    ASSERT_TRUE(gate != analyzer.definitions.entries().end());
    ASSERT_FALSE(gate->second.caseTable);
    ASSERT_EQ(static_cast<int>(gate->second.implications.size()), gl::OrRuleCompiler::expectedOrImplicationCount(4));
}

// A case table fires its K-rules alone: with one of three rows refuted
// nothing fires and the source stays; with two refuted the last row follows.
TEST(table_join, a_case_table_fires_only_when_one_row_is_left) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name).caseTable = true;
    analyzer.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(analyzer.definitions.entries().at(name).implications.size(), std::size_t(3));
    auto& mb = analyzer.body;
    const auto key = putFiringFact(analyzer, "(" + name + "[a,b,c,N])", "main", true);
    putFiringFact(analyzer, "!(in[a,N])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    ASSERT_TRUE(firingHeads(analyzer, ((mb).sameIterationInternalMail)).empty());
    ASSERT_TRUE(((mb).orImplications).find(key) != nullptr);
    putFiringFact(analyzer, "!(in[b,N])");
    analyzer.orImplicationProcessor.drainOrImplications(mb, ((mb).sameIterationInternalMail));
    const auto heads = firingHeads(analyzer, ((mb).sameIterationInternalMail));
    ASSERT_EQ(heads.size(), size_t{1});
    ASSERT_EQ(heads[0].original, std::string("(in[c,N])"));
}

TEST(or_implication_matching, non_main_class_scope_count_and_direct_source_leaf_fast_path) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto name = ana.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_3,u_2])"}, 3);
    const auto mainOr = putFiringFact(ana, "(" + name + "[a,b,c])", "main", true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(ana.orImplicationProcessor, mb);
    auto& index = mb.orImplicationMatches;
    ASSERT_EQ(index.nonMainClassScopeCount, 0);
    ASSERT_EQ(index.projections.count(), 0);
    const auto child = mb.nameMap.encodePush(main, "proj_child");
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    putOrClasses(mb, child, {{"b", "z"}});
    index.recordClassScope(mb.nameMap.encode("b"), child);
    ASSERT_TRUE(index.nonMainClassScopeCount > 0);
    const auto mainViewId = index.viewIds.find(gl::OrViewIdentity::sourceLeaf(mainOr, main, 0));
    ASSERT_TRUE(mainViewId != nullptr && *mainViewId >= 0);
    gl::tests::OrImplicationProcessorFixture::projectOrUser(ana.orImplicationProcessor, mb, index, *mainViewId);
    ASSERT_FALSE(index.projections.empty());
    index.clear();
    ASSERT_EQ(index.nonMainClassScopeCount, 0);
    ASSERT_FALSE(index.symmetricSourcesBuilt);
}

TEST(or_implications_symmetry, incremental_symmetric_sources_preserves_insertion_tie_break) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string sym = symmetricSourceOperator(analyzer);
    const std::string asym = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "!(in[u_3,u_2])"}, 3);
    auto& mb = analyzer.body;
    const auto s1 = putFiringFact(analyzer, "(" + sym + "[b,a,f])", "main", true);
    putFiringFact(analyzer, "(" + asym + "[a,b,f])", "main", true);
    gl::tests::OrImplicationProcessorFixture::retireDuplicateOrSources(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(mb.orImplicationMatches.symmetricSourcesBuilt);
    ASSERT_EQ(mb.orImplicationMatches.symmetricSources.count(), 1);
    const auto s2 = putFiringFact(analyzer, "(" + sym + "[a,b,f])", "main", true);
    gl::tests::OrImplicationProcessorFixture::retireDuplicateOrSources(analyzer.orImplicationProcessor, mb);
    ASSERT_EQ(mb.orImplicationMatches.symmetricSources.count(), 1);
    ASSERT_TRUE(mb.orImplications.find(s1) != nullptr);
    ASSERT_TRUE(mb.orImplications.find(s2) == nullptr);
}

TEST(or_implications_symmetry, retired_symmetric_source_reactivates_at_end_matching_rebuild) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string sym = symmetricSourceOperator(analyzer);
    auto& mb = analyzer.body;
    const auto s1 = putFiringFact(analyzer, "(" + sym + "[a,b,f])", "main", true);
    const auto s2 = putFiringFact(analyzer, "(" + sym + "[b,a,f])", "main", true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(mb.orImplications.find(s1) != nullptr);
    ASSERT_TRUE(mb.orImplications.find(s2) == nullptr);
    ASSERT_EQ(mb.orImplicationMatches.symmetricSources.count(), 1);
    ASSERT_TRUE(mb.orImplicationMatches.hasRawChanges());
    mb.orImplicationMatches.markRawClean();
    ASSERT_FALSE(mb.orImplicationMatches.hasRawChanges());

    // Retire s1 cleanly via the same-equivalence canonicalization path after adding s3, then re-activate s2.
    gl::tests::OrImplicationProcessorFixture::retireOrImplicationSource(analyzer.orImplicationProcessor, mb, s1);
    ASSERT_EQ(mb.orImplicationMatches.symmetricSources.count(), 0);
    ASSERT_TRUE(mb.orImplicationMatches.hasRawChanges());

    const auto s3 = putFiringFact(analyzer, "(" + sym + "[c,d,f])", "main", true);
    putOrClasses(mb, gl::NameMap::MAIN_ID, {{"a", "c"}, {"b", "d"}});
    // Re-insert s2 (was compacted out by compactRetired when s1 retired or below); must append AFTER s3.
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    const auto s2Reactivated = putFiringFact(analyzer, "(" + sym + "[b,a,f])", "main", true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
    ASSERT_TRUE(mb.orImplications.find(s3) != nullptr);
    ASSERT_TRUE(mb.orImplications.find(s2Reactivated) == nullptr);
}

TEST(or_implication_postings, fused_storage_single_probe_insert_and_retire) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{8 << 20, 1 << 18});
    gl::LbArena arena(&manager);
    gl::FusedPostingStorage<int64_t, 2> store(&arena);

    int32_t emptyBucket = -1;
    ASSERT_EQ(store.findWithBucket(11, 100, emptyBucket), -1);
    ASSERT_EQ(emptyBucket, -1);

    const int32_t s0 = store.insertIfAbsent(11, 100);
    ASSERT_TRUE(s0 >= 0);
    ASSERT_EQ(store.insertIfAbsent(11, 100), -1);

    const int32_t s1 = store.insertIfAbsent(11, 200);
    ASSERT_TRUE(s1 >= 0 && s1 != s0);
    ASSERT_EQ(store.size(), 2);

    int32_t bucket = -1;
    ASSERT_EQ(store.findWithBucket(11, 100, bucket), s0);
    ASSERT_TRUE(bucket >= 0);
    store.retireAt(s0, bucket);
    ASSERT_EQ(store.size(), 1);
    ASSERT_EQ(store.find(11, 100), -1);

    const int32_t sReused = store.insertIfAbsent(22, 300);
    ASSERT_EQ(sReused, s0);
    ASSERT_EQ(store.size(), 2);
    for (int i = 0; i < 40; ++i) {
        ASSERT_TRUE(store.insertIfAbsent(1000 + i, 2000 + i) >= 0);
    }
    ASSERT_EQ(store.size(), 42);
    ASSERT_TRUE(store.find(11, 200) == s1);
    ASSERT_TRUE(store.find(22, 300) == s0);
}

TEST(or_implications_projection, ignored_non_main_scope_skips_projection_and_live_child_binds_all_leaves) {
    gl::tests::ProverFixture ana("Peano");
    auto& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto orName = ana.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(in[u_3,u_2])", "(in[u_4,u_2])"}, 4);
    const std::string srcExpr = "(" + orName + "[a,b,c,d])";
    const auto mainOr = putFiringFact(ana, srcExpr, "main", true);
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(ana.orImplicationProcessor, mb);
    auto& index = mb.orImplicationMatches;
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::hasLiveNonMainClassScope(ana.orImplicationProcessor, mb, index));

    const auto ignoredChild = mb.nameMap.encodePush(main, "ignored_child");
    gl::DirtyState rootDirty = gl::DirtyState::Clean;
    gl::TypedColdSet<gl::NameId> ignoredRoots(&mb.lbMemory.manager, &rootDirty);
    ignoredRoots.mint(ignoredChild);
    mb.phase3IgnoredOrRoots = &ignoredRoots.inner();
    putOrClasses(mb, ignoredChild, {{"b", "z"}});
    index.recordClassScope(mb.nameMap.encode("b"), ignoredChild);
    ASSERT_TRUE(index.nonMainClassScopes.contains(ignoredChild));
    ASSERT_FALSE(gl::tests::OrImplicationProcessorFixture::hasLiveNonMainClassScope(ana.orImplicationProcessor, mb, index));

    const auto liveChild = mb.nameMap.encodePush(main, "live_child");
    putOrClasses(mb, liveChild, {{"b", "y"}});
    index.recordClassScope(mb.nameMap.encode("b"), liveChild);
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::hasLiveNonMainClassScope(ana.orImplicationProcessor, mb, index));

    index.projections.mint(gl::OrViewIdentity::sourceLeaf(mainOr, liveChild, 0));
    gl::tests::OrImplicationProcessorFixture::refreshOrCanonicalViews(ana.orImplicationProcessor, mb, index, true);
    mb.phase3IgnoredOrRoots = nullptr;
    for (int32_t leaf = 0; leaf < 3; ++leaf) {
        const int32_t* vid = index.viewIds.find(gl::OrViewIdentity::sourceLeaf(mainOr, liveChild, leaf));
        ASSERT_TRUE(vid != nullptr && *vid >= 0);
    }
}

TEST(or_implications_firing, materialize_no_history_handles_known_and_reduced_heads) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto orName = ana.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_4])", "(in[u_2,u_4])", "(in[u_3,u_4])"}, 4);
    ana.orRuleCompiler.preMintReducedOrs();
    const std::string srcExpr = "(" + orName + "[a,b,c,d])";
    const auto srcKey = putFiringFact(ana, srcExpr, "main", true);
    putFiringFact(ana, "!(in[a,d])");
    putFiringFact(ana, "!(in[b,d])");
    putFiringFact(ana, "(in[c,d])");

    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(ana.orImplicationProcessor, mb);
    gl::OrImplicationSelection sel;
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(
        ana.orImplicationProcessor, mb, srcKey, gl::NameMap::MAIN_ID, sel));
    ASSERT_EQ(sel.survivors, 1);
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::materializeOrImplication(
        ana.orImplicationProcessor, mb, sel, mb.sameIterationInternalMail));
    ASSERT_TRUE(mb.orImplications.find(srcKey) == nullptr);

    const std::string srcExpr2 = "(" + orName + "[p,q,r,d])";
    const auto srcKey2 = putFiringFact(ana, srcExpr2, "main", true);
    putFiringFact(ana, "!(in[p,d])");
    gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(ana.orImplicationProcessor, mb);
    gl::OrImplicationSelection sel2;
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(
        ana.orImplicationProcessor, mb, srcKey2, gl::NameMap::MAIN_ID, sel2));
    ASSERT_EQ(sel2.survivors, 2);
    ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::materializeOrImplication(
        ana.orImplicationProcessor, mb, sel2, mb.sameIterationInternalMail));
    ASSERT_TRUE(mb.orImplications.find(srcKey2) == nullptr);
}

TEST(or_implications_lookup, canonical_or_form_id_fast_collects_tokens_and_falls_back_on_weak_or_rewrite) {
    gl::tests::ProverFixture ana("Peano");
    auto& mb = ana.body;
    const auto idA = mb.nameMap.encode("a");
    const auto idB = mb.nameMap.encode("b");
    const auto idC = mb.nameMap.encode("c");
    putOrClasses(mb, gl::NameMap::MAIN_ID, {{"a", "b"}});

    gl::NameId toks[32];
    int32_t tokCount = 0;
    bool allFound = false;

    const auto anchorId = mb.nameMap.encode("(Anchor[b,1])");
    ASSERT_EQ(gl::tests::OrImplicationProcessorFixture::canonicalOrFormIdFast(
        ana.orImplicationProcessor, mb, anchorId, gl::NameMap::MAIN_ID, toks, tokCount, allFound),
        anchorId);
    ASSERT_FALSE(allFound);

    const auto canonExprId = mb.nameMap.encode("(in[a,c])");
    const auto gotCanon = gl::tests::OrImplicationProcessorFixture::canonicalOrFormIdFast(
        ana.orImplicationProcessor, mb, canonExprId, gl::NameMap::MAIN_ID, toks, tokCount, allFound);
    ASSERT_EQ(gotCanon, canonExprId);
    ASSERT_TRUE(allFound);
    ASSERT_EQ(tokCount, 2);
    ASSERT_EQ(toks[0], idA);
    ASSERT_EQ(toks[1], idC);

    const auto rewriteExprId = mb.nameMap.encode("(in[b,c])");
    const auto gotRewrite = gl::tests::OrImplicationProcessorFixture::canonicalOrFormIdFast(
        ana.orImplicationProcessor, mb, rewriteExprId, gl::NameMap::MAIN_ID, toks, tokCount, allFound);
    ASSERT_EQ(gotRewrite, canonExprId);
    ASSERT_FALSE(allFound);
    ASSERT_EQ(gotRewrite, gl::tests::OrImplicationProcessorFixture::canonicalOrFormId(
        ana.orImplicationProcessor, mb, rewriteExprId, gl::NameMap::MAIN_ID));
    ASSERT_NE(idB, idA);
}

namespace {
// What the lean refuter choice tests compare with the switch on and off: the
// block's deload image, its names, the history, the internal mail (statements
// with levels, and history rows), the OR sources still active, and the
// dead-branch and release inboxes in mint order.
struct OrLeanState {
    std::vector<std::string> dump;
    std::vector<std::string> names;
    std::string history;
    std::string mail;
    std::vector<int64_t> sources;
    std::vector<int64_t> inboxes;
};

std::string orLeanRows(const std::vector<std::pair<std::string, std::vector<gl::ExpressionWithValidity>>>& rows) {
    std::string text;
    for (const auto& row : rows) {
        text += row.first + "(";
        for (const auto& dependency : row.second)
            text += dependency.original + "@" + dependency.validityName + ",";
        text += ")";
    }
    return text;
}

OrLeanState orLeanState(gl::tests::ProverFixture& analyzer, const std::string& tag) {
    gl::Memory& mb = analyzer.body;
    OrLeanState state;
    const std::filesystem::path directory = std::filesystem::path(".debug") / ("test_or_lean_" + tag);
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory, error);
    for (const std::string& file : gl::lbdeload::dumpLbMemory(mb.lbMemory, "or_lean", 0,
             directory, 1 << 18)) {
        std::ifstream in(directory / file, std::ios::binary);
        state.dump.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    for (gl::NameId id = 1; id <= mb.nameMap.nameCount(); ++id) state.names.push_back(mb.nameMap.decode(id));
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner))
        state.history += entry.first.first + "@" + entry.first.second + ":" + orLeanRows(entry.second) + "\n";
    const gl::Mail mail = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
    for (const auto& statement : mail.statements) {
        state.mail += statement.first.original + "@" + statement.first.validityName + "[";
        for (int level : statement.second) state.mail += std::to_string(level) + ",";
        state.mail += "]\n";
    }
    for (const auto& origin : mail.exprOriginMap)
        state.mail += origin.first.original + "@" + origin.first.validityName + ":" + orLeanRows(origin.second) + "\n";
    for (int32_t id = 1; id <= mb.orImplications.sources.count(); ++id) {
        const int64_t key = mb.orImplications.sources.keyAt(id);
        if (mb.orImplications.find(key) != nullptr) state.sources.push_back(key);
    }
    for (int32_t i = 1; i <= mb.pendingDeadOrBranches.count(); ++i)
        state.inboxes.push_back(mb.pendingDeadOrBranches.keyAt(i));
    state.inboxes.push_back(-1);
    for (int32_t i = 1; i <= mb.pendingOrReleases.count(); ++i)
        state.inboxes.push_back(mb.pendingOrReleases.keyAt(i));
    return state;
}

// Run @p scenario in a fresh block with the lean switch at @p lean and record
// the block afterwards. The lean run carries the verify mode: every entry with
// several carriers also runs the full walk and asserts the same choice.
template <class Scenario>
OrLeanState orLeanScenario(bool lean, const std::string& tag, Scenario&& scenario) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = true;
    scenario(analyzer);
    return orLeanState(analyzer, tag + (lean ? "_lean" : "_full"));
}

template <class Scenario>
void expectSameOrLeanBlocks(const std::string& tag, Scenario&& scenario) {
    const OrLeanState lean = orLeanScenario(true, tag, scenario);
    const OrLeanState full = orLeanScenario(false, tag, scenario);
    ASSERT_TRUE(lean.names == full.names);
    ASSERT_TRUE(lean.history == full.history);
    ASSERT_TRUE(lean.mail == full.mail);
    ASSERT_TRUE(lean.sources == full.sources);
    ASSERT_TRUE(lean.inboxes == full.inboxes);
    ASSERT_EQ(lean.dump.size(), full.dump.size());
    for (std::size_t f = 0; f < lean.dump.size(); ++f) ASSERT_TRUE(lean.dump[f] == full.dump[f]);
}

std::string orLeanEnvironmentValue(const char* name) {
#ifdef _WIN32
    char value[64]{};
    std::size_t required = 0;
    const errno_t status = getenv_s(&required, value, sizeof(value), name);
    assert(status == 0);
    (void)status;
    return required == 0 ? std::string() : std::string(value);
#else
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
#endif
}

// The two-leaf OR `(in[x,N]) or (in[N,x])` over x.
std::string orLeanBinaryOperator(gl::tests::ProverFixture& analyzer) {
    return analyzer.orRuleCompiler.findOrMintOrOperator({"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
}

// Known facts `!(in[x,N])` for every x of @p names with the given locality,
// then the equalities that put a (the sources' argument) and all of @p names
// in one class at main.
void orLeanSpellings(gl::tests::ProverFixture& analyzer, const std::vector<std::string>& names,
                     const std::vector<bool>& local, bool localEqualities, const std::string& scope = "main") {
    for (std::size_t i = 0; i < names.size(); ++i)
        putFiringFact(analyzer, "!(in[" + names[i] + ",N])", scope, false, local[i]);
    std::vector<std::string> members = names;
    if (members.front() != "a") members.insert(members.begin(), "a");
    for (std::size_t i = 1; i < members.size(); ++i)
        putFiringFact(analyzer, "(=[" + members[i - 1] + "," + members[i] + "])", "main", false, localEqualities);
}

int64_t orLeanEntryOf(gl::tests::ProverFixture& analyzer, const std::string& spelling) {
    gl::Memory& mb = analyzer.body;
    const gl::NameId canonical = gl::tests::OrImplicationProcessorFixture::canonicalOrFormId(
        analyzer.orImplicationProcessor, mb, mb.nameMap.lookup(spelling), gl::NameMap::MAIN_ID);
    return gl::packInt32Pair(canonical, gl::NameMap::MAIN_ID);
}

gl::OrCarrierChoice orLeanRepresentative(gl::tests::ProverFixture& analyzer, int64_t entryKey,
                                         gl::NameId scope = gl::NameMap::MAIN_ID) {
    gl::Memory& mb = analyzer.body;
    const gl::OrCanonicalCache* entry = mb.orImplicationMatches.caches().find(entryKey);
    assert(entry != nullptr && entry->factCarriers > 0);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    return gl::tests::OrImplicationProcessorFixture::orEntryRepresentative(analyzer.orImplicationProcessor,
        mb, mb.orImplicationMatches, entryKey, scope, entry->canonicalId,
        entry->factCarriers, arena);
}
} // namespace

// An entry's representative is the first carrier of the tie order (spelling,
// then owner scope) that is local by its flag or by local rewriting
// equalities, else the first carrier; the walk also passes the four carriers
// it finds by scanning and continues in the sorted order, and returns the
// first carrier when the sorted rest holds no local one. The representative
// carries the entry's carrier count.
TEST(or_lean_selection, representative_is_the_first_local_carrier_of_the_tie_order) {
    struct Case {
        std::vector<std::string> names;
        std::vector<bool> local;
        bool localEqualities;
        std::string expected;
        bool expectedLocal;
    };
    const std::vector<Case> cases = {
        // The first carrier is local by its flag.
        {{"b", "c", "d"}, {true, false, false}, false, "!(in[b,N])", true},
        // The second one is.
        {{"b", "c", "d"}, {false, true, false}, false, "!(in[c,N])", true},
        // None is: the first carrier.
        {{"b", "c", "d"}, {false, false, false}, false, "!(in[b,N])", false},
        // Local rewriting equalities: every spelling but the canonical one
        // is local; the first local one is read below.
        {{"a", "b", "c"}, {false, false, false}, true, "", true},
        // Six carriers before the local one: past the scanned steps.
        {{"b", "c", "d", "e", "f", "g", "h"}, {false, false, false, false, false, false, true}, false,
         "!(in[h,N])", true},
        // Seven carriers, none local: the sorted rest ends without one.
        {{"b", "c", "d", "e", "f", "g", "h"}, {false, false, false, false, false, false, false}, false,
         "!(in[b,N])", false},
    };
    for (const Case& test : cases) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = false;
        gl::Memory& mb = analyzer.body;
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, test.names, test.local, test.localEqualities);
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(analyzer.orImplicationProcessor, mb);
        const int64_t entryKey = orLeanEntryOf(analyzer, "!(in[" + test.names[0] + ",N])");
        const gl::OrCanonicalCache* entry = mb.orImplicationMatches.caches().find(entryKey);
        ASSERT_TRUE(entry != nullptr);
        ASSERT_EQ(entry->factCarriers, static_cast<int32_t>(test.names.size()));
        const gl::OrCarrierChoice representative = orLeanRepresentative(analyzer, entryKey);
        // With local rewriting equalities the first carrier is local unless
        // it is the canonical spelling itself.
        const std::string expected = !test.expected.empty() ? test.expected
            : static_cast<gl::NameId>(static_cast<uint64_t>(entryKey) >> 32) == mb.nameMap.lookup("!(in[a,N])")
                ? std::string("!(in[b,N])") : std::string("!(in[a,N])");
        ASSERT_EQ(representative.owner, gl::packInt32Pair(mb.nameMap.lookup(expected), gl::NameMap::MAIN_ID));
        ASSERT_EQ(representative.local != 0, test.expectedLocal);
        ASSERT_EQ(representative.carriers, entry->factCarriers);
    }
}

// Two carriers with one spelling, owned at main and at a child scope: the
// owner scope's text decides their tie order, and the representative is the
// first of them that is local.
TEST(or_lean_selection, representative_breaks_a_spelling_tie_by_owner_scope) {
    for (const bool firstLocal : {true, false}) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = false;
        gl::Memory& mb = analyzer.body;
        auto& index = mb.orImplicationMatches;
        const gl::NameId main = gl::NameMap::MAIN_ID;
        const gl::NameId child = mb.nameMap.encodePush(main, "or_lean_tie_child");
        const gl::NameId fact = mb.nameMap.encode("!(in[a,N])");
        const int64_t atMain = gl::packInt32Pair(fact, main);
        const int64_t atChild = gl::packInt32Pair(fact, child);
        const bool mainFirst = mb.nameMap.decode(main) < mb.nameMap.decode(child);
        const int64_t first = mainFirst ? atMain : atChild;
        const int64_t second = mainFirst ? atChild : atMain;
        gl::upsertStatementKey(mb.intKnownStatements, first, firstLocal);
        gl::upsertStatementKey(mb.intKnownStatements, second, true);
        for (const int64_t owner : {atMain, atChild})
            gl::tests::OrImplicationProcessorFixture::bindOrCanonicalView(analyzer.orImplicationProcessor,
                mb, index, gl::OrViewIdentity::knownFact(owner, child), fact);
        const int32_t* view = index.viewIds.find(gl::OrViewIdentity::knownFact(atChild, child));
        ASSERT_TRUE(view != nullptr && *view >= 0);
        const int64_t entryKey = index.views[*view].cacheKey;
        const gl::OrCanonicalCache* entry = index.caches().find(entryKey);
        ASSERT_TRUE(entry != nullptr);
        ASSERT_EQ(entry->factCarriers, 2);
        ASSERT_EQ(entry->canonicalId, fact);
        const gl::OrCarrierChoice representative = orLeanRepresentative(analyzer, entryKey, child);
        ASSERT_EQ(representative.owner, firstLocal ? first : second);
        ASSERT_EQ(representative.local, 1);
        ASSERT_EQ(representative.carriers, 2);
    }
}

// The drain leaves the same block with the lean choice and the full walk:
// the representative found first, second, past the scanned steps, by a local
// rewriting equality, not at all (a local source fires on the first carrier),
// shared by two sources in one pass, and read again by the same source at a
// child scope in the same pass. The lean runs carry the verify mode, so each
// lean choice is also asserted equal to the full walk's.
TEST(or_lean_selection, drains_leave_the_same_block_with_and_without_the_lean_choice) {
    expectSameOrLeanBlocks("first_local", [](gl::tests::ProverFixture& analyzer) {
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, {"b", "c", "d"}, {true, false, false}, false);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("second_local", [](gl::tests::ProverFixture& analyzer) {
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, {"b", "c", "d"}, {false, true, false}, false);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("long_walk", [](gl::tests::ProverFixture& analyzer) {
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, {"b", "c", "d", "e", "f", "g", "h"},
            {false, false, false, false, false, false, true}, false);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("rewrite_local", [](gl::tests::ProverFixture& analyzer) {
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, {"a", "b", "c"}, {false, false, false}, true);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("none_local", [](gl::tests::ProverFixture& analyzer) {
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, true);
        orLeanSpellings(analyzer, {"b", "c", "d"}, {false, false, false}, false);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("shared_entry", [](gl::tests::ProverFixture& analyzer) {
        const std::string binary = orLeanBinaryOperator(analyzer);
        const std::string ternary = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_2])", "(in[u_2,u_3])"}, 3);
        putFiringFact(analyzer, "(" + binary + "[a,N])", "main", true, false);
        putFiringFact(analyzer, "(" + ternary + "[a,N,e])", "main", true, false);
        orLeanSpellings(analyzer, {"b", "c", "d"}, {false, true, false}, false);
        analyzer.orImplicationProcessor.drainOrImplications(analyzer.body, analyzer.body.sameIterationInternalMail);
        ASSERT_FALSE(analyzer.body.sameIterationInternalMail.statementsEmpty());
    });
    expectSameOrLeanBlocks("child_scope", [](gl::tests::ProverFixture& analyzer) {
        gl::Memory& mb = analyzer.body;
        const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "or_lean_child");
        const std::string childName = mb.nameMap.decode(child);
        const std::string name = orLeanBinaryOperator(analyzer);
        putFiringFact(analyzer, "(" + name + "[a,N])", "main", true, false);
        orLeanSpellings(analyzer, {"b", "c", "d"}, {false, false, false}, false);
        putFiringFact(analyzer, "!(in[N,a])", childName, false, true);
        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.sameIterationInternalMail);
        ASSERT_FALSE(mb.sameIterationInternalMail.statementsEmpty());
    });
}

// OR-implication hypothetical-scope isolation (D-1163):
// materializing into a `_hypo_` `resultScope` rejects non-anchor ancestor
// refuters and non-`main` ancestor OR sources while allowing same-scope
// `_hypo_` or `main` OR sources with `_hypo_` refuters.
TEST(or_implication_postings, hypo_result_isolation_blocks_ancestor_refuters_and_non_main_or_sources) {
    const auto runCase = [](bool sourceAtMain, bool sourceAtContra, bool refuterAtMain,
                            bool expectOk, const std::string& expectedHeadScope) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& mb = analyzer.body;
        const gl::NameId contraId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("contradiction_(g[a])"));
        analyzer.canonicalizer.initializeCanonicalScope(mb, contraId);
        const gl::NameId hypoId = mb.nameMap.encodePush(contraId, gl::StrSpan("_var0_a_hypo_(p[a])"));
        analyzer.canonicalizer.initializeCanonicalScope(mb, hypoId);
        const std::string contraScope = mb.nameMap.decode(contraId);
        const std::string hypoScope = mb.nameMap.decode(hypoId);

        const std::string orName = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in[u_1,u_2])", "(in[u_2,u_1])"}, 2);
        const std::string& sourceScope = sourceAtMain ? std::string("main")
            : (sourceAtContra ? contraScope : hypoScope);
        const std::string& refuterScope = refuterAtMain ? std::string("main") : hypoScope;

        const int64_t key = putFiringFact(analyzer, "(" + orName + "[a,N])", sourceScope, true, true);
        putFiringFact(analyzer, "!(in[a,N])", refuterScope, false, true);
        gl::tests::OrImplicationProcessorFixture::prepareOrImplicationMatches(
            analyzer.orImplicationProcessor, mb);

        gl::OrImplicationSelection selection;
        ASSERT_TRUE(gl::tests::OrImplicationProcessorFixture::selectOrImplication(
            analyzer.orImplicationProcessor, mb, key, hypoId, selection));
        const bool ok = gl::tests::OrImplicationProcessorFixture::materializeOrImplication(
            analyzer.orImplicationProcessor, mb, selection, mb.sameIterationInternalMail);
        ASSERT_EQ(ok, expectOk);
        const auto heads = firingHeads(analyzer, mb.sameIterationInternalMail);
        if (!expectOk) {
            ASSERT_TRUE(heads.empty());
            ASSERT_TRUE(mb.orImplications.find(key) != nullptr);
        } else {
            ASSERT_EQ(heads.size(), std::size_t{ 1 });
            ASSERT_EQ(heads[0].original, std::string("(in[N,a])"));
            const std::string targetScope = expectedHeadScope == "hypo" ? hypoScope : expectedHeadScope;
            ASSERT_EQ(heads[0].validityName, targetScope);
        }
    };

    // (a) OR source at _hypo_, non-anchor refuter at main -> blocked.
    runCase(/*sourceAtMain=*/false, /*sourceAtContra=*/false, /*refuterAtMain=*/true,
            /*expectOk=*/false, "");
    // (b) OR source at non-main ancestor (contra), refuter at _hypo_ -> blocked.
    runCase(/*sourceAtMain=*/false, /*sourceAtContra=*/true, /*refuterAtMain=*/false,
            /*expectOk=*/false, "");
    // (c) OR source at _hypo_, refuter at _hypo_ -> allowed.
    runCase(/*sourceAtMain=*/false, /*sourceAtContra=*/false, /*refuterAtMain=*/false,
            /*expectOk=*/true, "hypo");
    // (d) OR source at main, refuter at _hypo_ -> allowed.
    runCase(/*sourceAtMain=*/true, /*sourceAtContra=*/false, /*refuterAtMain=*/false,
            /*expectOk=*/true, "hypo");
}

TEST(or_implication_postings, or_view_identity_conjunction_refutation_helpers) {
    using gl::OrViewIdentity;
    const int64_t owner = 42;
    const gl::NameId scope = 7;
    const gl::NameId target = 11;

    const OrViewIdentity conj0 = OrViewIdentity::conjRefutation(owner, scope, 0);
    const OrViewIdentity conj5 = OrViewIdentity::conjRefutation(owner, scope, 5);
    ASSERT_TRUE(conj0.isConjRefutation());
    ASSERT_TRUE(conj5.isConjRefutation());
    ASSERT_FALSE(conj0.isFact());
    ASSERT_FALSE(conj5.isFact());
    ASSERT_EQ(conj0.leaf, OrViewIdentity::ConjRefuteLeafBase);
    ASSERT_EQ(conj5.leaf, OrViewIdentity::ConjRefuteLeafBase + 5);

    const OrViewIdentity moved = conj5.atScope(target);
    ASSERT_EQ(moved.owner, owner);
    ASSERT_EQ(moved.scope, target);
    ASSERT_EQ(moved.leaf, conj5.leaf);
    ASSERT_TRUE(moved.isConjRefutation());

    const OrViewIdentity fact = OrViewIdentity::knownFact(owner, scope);
    const OrViewIdentity leaf0 = OrViewIdentity::sourceLeaf(owner, scope, 0);
    const OrViewIdentity leafLast = OrViewIdentity::sourceLeaf(owner, scope, OrViewIdentity::ConjRefuteLeafBase - 1);
    ASSERT_FALSE(fact.isConjRefutation());
    ASSERT_FALSE(leaf0.isConjRefutation());
    ASSERT_FALSE(leafLast.isConjRefutation());
}

TEST(or_imp_cluster2b, keys_scratch_symmetry_and_and_leaf_refutation) {
    using gl::tests::OrImplicationProcessorFixture;
    gl::tests::ProverFixture analyzer("Peano");
    auto& mb = analyzer.body;
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId zId = mb.nameMap.encode("zebra_token_long_enough");
    const gl::NameId aId = mb.nameMap.encode("alpha_token_long_enough");
    const gl::NameId childId = mb.nameMap.encodePush(mainId, "child_scope_long_enough");

    // packedStatementOriginal / packedStatementScope
    const int64_t keyZMain = gl::packStatementKey(zId, mainId);
    const int64_t keyAMain = gl::packStatementKey(aId, mainId);
    const int64_t keyAChild = gl::packStatementKey(aId, childId);
    ASSERT_EQ(OrImplicationProcessorFixture::packedStatementOriginal(keyAChild), aId);
    ASSERT_EQ(OrImplicationProcessorFixture::packedStatementScope(keyAChild), childId);

    // comparePackedStatementKeys (text order overrides NameId order, then scope order)
    ASSERT_TRUE(OrImplicationProcessorFixture::comparePackedStatementKeys(mb, keyAMain, keyZMain));
    ASSERT_FALSE(OrImplicationProcessorFixture::comparePackedStatementKeys(mb, keyZMain, keyAMain));
    ASSERT_TRUE(OrImplicationProcessorFixture::comparePackedStatementKeys(mb, keyAMain, keyAChild));
    ASSERT_FALSE(OrImplicationProcessorFixture::comparePackedStatementKeys(mb, keyAChild, keyAMain));
    ASSERT_FALSE(OrImplicationProcessorFixture::comparePackedStatementKeys(mb, keyAMain, keyAMain));

    // copyNameIdToScratch survives subsequent NameMap mints
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope stringScope(strings);
    const gl::ScratchString copied = OrImplicationProcessorFixture::copyNameIdToScratch(mb, zId, strings);
    mb.nameMap.encode("another_long_token_forcing_growth");
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(copied), gl::StrSpan("zebra_token_long_enough", 23)));

    // maxOriginsCap
    analyzer.parameters.compressor_mode = false;
    analyzer.parameters.max_origin_per_expr = 11;
    analyzer.parameters.compressor_max_origins_per_expr = 4;
    ASSERT_EQ(OrImplicationProcessorFixture::maxOriginsCap(analyzer.orImplicationProcessor), 11);
    analyzer.parameters.compressor_mode = true;
    ASSERT_EQ(OrImplicationProcessorFixture::maxOriginsCap(analyzer.orImplicationProcessor), 4);
    analyzer.parameters.compressor_mode = false;

    // forEachAndLeafRefutation (prepared rows + empty rows) — run before adding
    // raw synthetic symmetry entities so preMintReducedOrs sees only compiled ORs.
    const auto fixture = conjunctionOrFixture(analyzer);
    const gl::StaticLogicalEntity* andEntity =
        analyzer.definitions.staticImage().compiledEntity(gl::extractExpressionUniversalSpan(gl::StrSpan(fixture.conjunction)));
    ASSERT_TRUE(andEntity != nullptr);
    std::vector<std::pair<int32_t, std::string>> emitted;
    OrImplicationProcessorFixture::forEachAndLeafRefutation(
        *andEntity, gl::StrSpan(fixture.conjunction), strings,
        [&](int32_t rowIdx, gl::StrSpan premiseClean) {
            emitted.emplace_back(rowIdx, std::string(premiseClean.ptr, static_cast<std::size_t>(premiseClean.len)));
        });
    ASSERT_EQ(emitted.size(), static_cast<std::size_t>(andEntity->conjunctionRefutations.size()));
    ASSERT_TRUE(!emitted.empty());
    gl::StaticLogicalEntity emptyAnd{};
    emptyAnd.conjunctionRefutationsPrepared = true;
    int32_t emptyHits = 0;
    OrImplicationProcessorFixture::forEachAndLeafRefutation(
        emptyAnd, gl::StrSpan(fixture.conjunction), strings,
        [&](int32_t, gl::StrSpan) { ++emptyHits; });
    ASSERT_EQ(emptyHits, 0);

    // isSymmetricOrExpression (non-OR, symmetric OR, asymmetric OR)
    const std::string nonOr = "(in[a,1])";
    ASSERT_FALSE(OrImplicationProcessorFixture::isSymmetricOrExpression(
        analyzer.orImplicationProcessor, gl::StrSpan(nonOr)));
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or990"] =
        gl::LogicalEntity("or", { "(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])" }, "(or990[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or991"] =
        gl::LogicalEntity("or", { "(in2[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(or991[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.orRuleCompiler.compileOrSymmetry("or990");
    analyzer.orRuleCompiler.compileOrSymmetry("or991");
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    const std::string symOr = "(or990[a,b,c])";
    const std::string asymOr = "(or991[a,b,c])";
    ASSERT_TRUE(OrImplicationProcessorFixture::isSymmetricOrExpression(
        analyzer.orImplicationProcessor, gl::StrSpan(symOr)));
    ASSERT_FALSE(OrImplicationProcessorFixture::isSymmetricOrExpression(
        analyzer.orImplicationProcessor, gl::StrSpan(asymOr)));
}

TEST(or_imp_cluster2b, source_gates_resolution_carriers_levels_and_origins) {
    using gl::tests::OrImplicationProcessorFixture;
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& mb = analyzer.body;
    const auto fixture = conjunctionOrFixture(analyzer);
    const std::string sourceText = "(" + fixture.name + "[i,p,f,n,a])";
    const int64_t sourceKey = putFiringFact(analyzer, sourceText, "main", true, true);
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId sourceOrigId = OrImplicationProcessorFixture::packedStatementOriginal(sourceKey);

    // canEvaluateOrSourceAt (missing, valid, non-And flag, ignored scope)
    gl::OrImplicationSource sourceCopy{};
    ASSERT_FALSE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, sourceKey + 999999LL, mainId, false, sourceCopy));
    ASSERT_TRUE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, sourceKey, mainId, true, sourceCopy));
    ASSERT_EQ(sourceCopy.leafCount, 2);

    const std::string plainOrName = analyzer.orRuleCompiler.findOrMintOrOperator(
        { "(in[u_1,u_2])", "(in[u_2,u_1])" }, 2);
    analyzer.orRuleCompiler.preMintReducedOrs();
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    const std::string plainSourceText = "(" + plainOrName + "[x,y])";
    const int64_t plainSourceKey = putFiringFact(analyzer, plainSourceText, "main", true, true);
    ASSERT_FALSE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, plainSourceKey, mainId, true, sourceCopy));
    ASSERT_TRUE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, plainSourceKey, mainId, false, sourceCopy));
    ASSERT_TRUE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, sourceKey, mainId, true, sourceCopy));

    // copySourceLeafSpansToScratch survives subsequent NameMap mints
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope stringScope(strings);
    gl::ScratchString leafCopies[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    gl::StrSpan leafSpans[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    OrImplicationProcessorFixture::copySourceLeafSpansToScratch(
        mb, sourceCopy, strings, leafCopies, leafSpans);
    mb.nameMap.encode("force_namemap_growth_after_copy");
    ASSERT_TRUE(gl::equalSpans(leafSpans[0],
        mb.nameMap.decodeView(mb.orImplications.leaves[sourceCopy.leafStart].literalId)));
    ASSERT_TRUE(gl::equalSpans(leafSpans[1],
        mb.nameMap.decodeView(mb.orImplications.leaves[sourceCopy.leafStart + 1].literalId)));

    // resolveOrSourceCanonicalId (cold bind + cached hit)
    const gl::NameId resolvedFirst = OrImplicationProcessorFixture::resolveOrSourceCanonicalId(
        analyzer.orImplicationProcessor, mb, mb.orImplicationMatches, sourceKey, mainId);
    const gl::NameId resolvedSecond = OrImplicationProcessorFixture::resolveOrSourceCanonicalId(
        analyzer.orImplicationProcessor, mb, mb.orImplicationMatches, sourceKey, mainId);
    ASSERT_EQ(resolvedFirst, sourceOrigId);
    ASSERT_EQ(resolvedSecond, sourceOrigId);

    // collectEntryFactCarriers
    const int64_t factKey = putFiringFact(analyzer, "(in[x,1])", "main", false, false);
    const gl::NameId factOrigId = OrImplicationProcessorFixture::packedStatementOriginal(factKey);
    const int32_t factViewId = OrImplicationProcessorFixture::bindOrCanonicalView(
        analyzer.orImplicationProcessor, mb, mb.orImplicationMatches,
        gl::OrViewIdentity::knownFact(factKey, mainId), factOrigId);
    const int32_t nonFactViewId = OrImplicationProcessorFixture::bindOrCanonicalView(
        analyzer.orImplicationProcessor, mb, mb.orImplicationMatches,
        gl::OrViewIdentity::sourceLeaf(factKey, mainId, 0), factOrigId);
    const int64_t entryKey = mb.orImplicationMatches.views[factViewId].cacheKey;
    ASSERT_EQ(mb.orImplicationMatches.views[nonFactViewId].cacheKey, entryKey);
    gl::ScratchArena& general = gl::workerGenScratch();
    gl::ScratchScope genScope(general);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> carriers(&general, &dirty);
    OrImplicationProcessorFixture::collectEntryFactCarriers(
        mb.orImplicationMatches, entryKey, 1, carriers);
    ASSERT_EQ(carriers.size(), 1);
    ASSERT_EQ(carriers[0], factKey);

    // collectOrSourceLevelsAndBridge (same-spelling and rewritten in child scope)
    gl::WatchBridge bridgeSame;
    int levels[256];
    int32_t levelCount = 0;
    OrImplicationProcessorFixture::collectOrSourceLevelsAndBridge(
        analyzer.orImplicationProcessor, mb, sourceCopy, sourceOrigId, sourceOrigId,
        mainId, strings, bridgeSame, levels, levelCount, false);
    ASSERT_FALSE(bridgeSame.changed);

    const gl::NameId childId = mb.nameMap.encodePush(mainId, "cluster2b_child");
    const std::string childName = mb.nameMap.decode(childId);
    // Insert (in[i,1]) before (=[h,i]) so it exists under its original spelling
    // before the equivalence class rewrites i -> h inside childName.
    const int64_t litFactKey = putFiringFact(analyzer, "(in[i,1])", childName, false, false, 3);
    putFiringFact(analyzer, "(=[h,i])", childName);
    const gl::NameId rewrittenSourceId = OrImplicationProcessorFixture::resolveOrSourceCanonicalId(
        analyzer.orImplicationProcessor, mb, mb.orImplicationMatches, sourceKey, childId);
    ASSERT_TRUE(rewrittenSourceId != sourceOrigId);
    gl::WatchBridge bridgeRewritten;
    OrImplicationProcessorFixture::collectOrSourceLevelsAndBridge(
        analyzer.orImplicationProcessor, mb, sourceCopy, sourceOrigId, rewrittenSourceId,
        childId, strings, bridgeRewritten, levels, levelCount, true);
    ASSERT_TRUE(bridgeRewritten.changed);
    ASSERT_EQ(mb.nameMap.lookup(bridgeRewritten.text), rewrittenSourceId);

    // mergeFactRefuterLevelsAndRewriteTwin (literal vs rewritten, contributeLevels false vs true)
    const gl::NameId litFactOrigId = OrImplicationProcessorFixture::packedStatementOriginal(litFactKey);
    const gl::NameId canonFactId = mb.nameMap.encode("(in[h,1])");
    gl::OrImplicationRefuter litRefuter{ litFactKey, childId, litFactOrigId, false };
    int refuterLevels[256];
    int32_t refuterLevelCount = 0;
    ASSERT_FALSE(OrImplicationProcessorFixture::mergeFactRefuterLevelsAndRewriteTwin(
        analyzer.orImplicationProcessor, mb, litRefuter, false, strings, refuterLevels, refuterLevelCount));
    ASSERT_EQ(refuterLevelCount, 0);
    ASSERT_FALSE(OrImplicationProcessorFixture::mergeFactRefuterLevelsAndRewriteTwin(
        analyzer.orImplicationProcessor, mb, litRefuter, true, strings, refuterLevels, refuterLevelCount));
    ASSERT_EQ(refuterLevelCount, 1);
    ASSERT_EQ(refuterLevels[0], 3);

    gl::OrImplicationRefuter rewRefuter{ litFactKey, childId, canonFactId, false };
    ASSERT_TRUE(OrImplicationProcessorFixture::mergeFactRefuterLevelsAndRewriteTwin(
        analyzer.orImplicationProcessor, mb, rewRefuter, true, strings, refuterLevels, refuterLevelCount));

    // copyKnownOriginVisibleAtScope (direct scope + ancestor zoom-in)
    const std::string mainScopeStr = "main";
    const std::string origFactStr = "(in[x,1])";
    const gl::OriginDep factSeedDep{ gl::StrSpan(origFactStr), gl::StrSpan(mainScopeStr) };
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(origFactStr),
        gl::StrSpan(mainScopeStr), gl::OriginTag::compilation, &factSeedDep, 1, 16);
    OrImplicationProcessorFixture::copyKnownOriginVisibleAtScope(
        analyzer.orImplicationProcessor, mb, factOrigId, mainId, strings, 16);
    OrImplicationProcessorFixture::copyKnownOriginVisibleAtScope(
        analyzer.orImplicationProcessor, mb, factOrigId, childId, strings, 16);
    ASSERT_TRUE(analyzer.proofHistory.originRowExists(mb, gl::StrSpan(origFactStr), gl::StrSpan(childName)));

    // emitOrSourceEqualityOrigin (rewritten source writes equality1 once, idempotent)
    const std::string rewText = mb.nameMap.decode(rewrittenSourceId);
    const gl::OriginDep sourceSeedDep{ gl::StrSpan(sourceText), gl::StrSpan(mainScopeStr) };
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(sourceText),
        gl::StrSpan(mainScopeStr), gl::OriginTag::compilation, &sourceSeedDep, 1, 16);
    OrImplicationProcessorFixture::emitOrSourceEqualityOrigin(
        analyzer.orImplicationProcessor, mb, gl::StrSpan(sourceText), gl::StrSpan(mainScopeStr),
        sourceOrigId, sourceOrigId, gl::StrSpan(sourceText), gl::StrSpan(mainScopeStr),
        bridgeSame, 16);
    OrImplicationProcessorFixture::emitOrSourceEqualityOrigin(
        analyzer.orImplicationProcessor, mb, gl::StrSpan(sourceText), gl::StrSpan(mainScopeStr),
        sourceOrigId, rewrittenSourceId, gl::StrSpan(rewText), gl::StrSpan(childName),
        bridgeRewritten, 16);
    OrImplicationProcessorFixture::emitOrSourceEqualityOrigin(
        analyzer.orImplicationProcessor, mb, gl::StrSpan(sourceText), gl::StrSpan(mainScopeStr),
        sourceOrigId, rewrittenSourceId, gl::StrSpan(rewText), gl::StrSpan(childName),
        bridgeRewritten, 16);
    ASSERT_EQ(historyRows(mb, rewText, childName, "equality1").size(), std::size_t(1));

    // Ignored scope check on canEvaluateOrSourceAt
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&general, &dirty);
    ignoredRoots.mint(childId);
    mb.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_FALSE(OrImplicationProcessorFixture::canEvaluateOrSourceAt(
        analyzer.orImplicationProcessor, mb, sourceKey, childId, true, sourceCopy));
    mb.phase3IgnoredOrRoots = nullptr;
}
