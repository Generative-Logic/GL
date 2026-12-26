/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for OR cohort parking, admission demand matching, and OR uniqueness ledger.
///
/// @details
/// Coverage for the `RejectedMapOrdisValue` codec family (byte twins, run
/// order, blob view, snapshot), the map-level scope-wipe erase, and the
/// `applyEquivalenceClassToRejectedMapOrdis2` equi-class hook (I-37 drop +
/// re-mail, never a direct re-insert). The mirror contract with
/// `rejectedMap` is the tested property throughout.

#include "../compiler/compact_expression_syntax.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <cstring>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "case_processor_fixture.hpp"
#include "disintegration_processor_fixture.hpp"
#include "equality_propagation_fixture.hpp"
#include "equivalence_admission_rewriter_fixture.hpp"

#include "compiled_definition_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "demand_built_rule_registry_fixture.hpp"

#include "../prover.hpp"

namespace {
    /// Standalone-map rig: one arena + one value interner, no Memory.
    struct OrdisRig {
        gl::GlobalMemoryManager g;
        struct Init {
            Init(gl::GlobalMemoryManager& m) {
                m.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
            }
        } init{ g };
        gl::DirtyState d = gl::DirtyState::Clean;
        gl::LbArena lb{ &g };
        gl::ColdStringTable valTable{ &lb, &d };
        gl::ValueInterner vi;
        OrdisRig() { vi.bind(&valTable); }
    };

    /// The rule data blob of a join record, copied out of its store for
    /// `gl::LmvBlobView`.
    std::vector<char> joinRuleData(const gl::JoinRuleStore& store, const gl::JoinRuleRecord& r) {
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        store.copyData(r, bytes.data());
        return bytes;
    }
} // namespace

// insertRejectedOrdisIdsBlob == insertRejectedOrdisValue per record byte,
// on twin maps fed the same shuffled sequence (empty levels, multi-level,
// duplicate re-park deduped by the RMW).
TEST(rejected_ordis, ids_blob_matches_value_form) {
    OrdisRig rig;
    gl::TypedColdBlobMap<int64_t, gl::RejectedMapOrdisValue> mapV(&rig.lb, &rig.d);
    gl::TypedColdBlobMap<int64_t, gl::RejectedMapOrdisValue> mapB(&rig.lb, &rig.d);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int32_t sZZ = rig.vi.encode("(or0[1,zz,3,2])");
    const int32_t sAA = rig.vi.encode("(or0[1,aa,3,2])");
    struct Rec { int32_t stmt; std::vector<int> levels; };
    const std::vector<Rec> recs = {
        { sZZ, { 1, 4 } },
        { sAA, {} },            // empty levels
        { sAA, { 0, 2, 7 } },
        { sZZ, { 1, 4 } },      // duplicate re-park (deduped)
    };
    const int64_t pk = 11;
    for (const Rec& rc : recs) {
        gl::RejectedMapOrdisValue v(rc.stmt,
            rc.levels.empty() ? nullptr : rc.levels.data(),
            static_cast<int32_t>(rc.levels.size()));
        gl::insertRejectedOrdisValue(mapV, pk, v, rig.vi, tArena);
        gl::insertRejectedOrdisIdsBlob(mapB, pk, rc.stmt,
            rc.levels.empty() ? nullptr : rc.levels.data(),
            static_cast<int32_t>(rc.levels.size()), rig.vi, tArena);
    }
    const int32_t idV = mapV.lookup(pk);
    const int32_t idB = mapB.lookup(pk);
    ASSERT_TRUE(idV != 0 && idB != 0);
    ASSERT_EQ(mapV.runLen(idV), 3);   // duplicate deduped
    ASSERT_EQ(mapV.runLen(idV), mapB.runLen(idB));
    for (int32_t j = 0; j < mapV.runLen(idV); ++j) {
        int32_t lV = 0, lB = 0;
        const char* pV = mapV.peekRecordBytes(idV, j, lV, tArena);
        const std::vector<char> bufV(pV, pV + lV);
        const char* pB = mapB.peekRecordBytes(idB, j, lB, tArena);
        ASSERT_EQ(lV, lB);
        ASSERT_TRUE(std::memcmp(bufV.data(), pB, static_cast<size_t>(lV)) == 0);
    }
}

// The stored run is canonical: anti-lex mint order + shuffled inserts, and
// the run order still equals the DecodedRejectedOrdisValueLess set order.
TEST(rejected_ordis, run_order_matches_decoded_set_oracle) {
    OrdisRig rig;
    gl::TypedColdBlobMap<int64_t, gl::RejectedMapOrdisValue> m(&rig.lb, &rig.d);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    // Anti-lex mints: ids ascend while decoded order descends.
    const int32_t sZZ = rig.vi.encode("(or0[1,zz,3,2])");
    const int32_t sMM = rig.vi.encode("(or0[1,mm,3,2])");
    const int32_t sAA = rig.vi.encode("(or0[1,aa,3,2])");

    const int64_t pk = 5;
    const int lvA[] = { 2 };
    const int lvB[] = { 1, 3 };
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sZZ, lvA, 1), rig.vi, tArena);
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sAA, lvB, 2), rig.vi, tArena);
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sMM, nullptr, 0), rig.vi, tArena);
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sAA, lvA, 1), rig.vi, tArena);

    const gl::RejectedOrdisValueSet oracle =
        gl::rejectedOrdisRecordsAt(m, pk, rig.vi);
    const int32_t id = m.lookup(pk);
    ASSERT_TRUE(id != 0);
    ASSERT_EQ(m.runLen(id), static_cast<int32_t>(oracle.size()));
    int32_t j = 0;
    for (const gl::RejectedMapOrdisValue& o : oracle) {
        const gl::RejectedMapOrdisValue r = m.recordAt(id, j++);
        ASSERT_EQ(r.orStatement, o.orStatement);
        ASSERT_TRUE(r.levels == o.levels);
    }
}

// RejectedOrdisValueBlobView: per-field peeks equal the codec's deserialize
// (empty and populated levels); the framing assert is exercised implicitly
// by every construction.
TEST(rejected_ordis, blob_view_matches_deserialize) {
    const auto check = [](const gl::RejectedMapOrdisValue& v) {
        const std::vector<char> blob =
            gl::Codec<gl::RejectedMapOrdisValue>::serialize(v);
        const gl::RejectedMapOrdisValue back =
            gl::Codec<gl::RejectedMapOrdisValue>::deserialize(
                blob.data(), static_cast<int32_t>(blob.size()));
        const gl::RejectedOrdisValueBlobView view(
            blob.data(), static_cast<int32_t>(blob.size()));
        ASSERT_EQ(view.orStatementId(), back.orStatement);
        ASSERT_EQ(view.levelCount(), static_cast<int32_t>(back.levels.size()));
        int32_t i = 0;
        for (const int lv : back.levels)
            ASSERT_EQ(view.levelAt(i++), lv);
    };
    check(gl::RejectedMapOrdisValue(42, std::set<int>{ 0, 3, 9 }));
    check(gl::RejectedMapOrdisValue(7, std::set<int>{}));
    check(gl::RejectedMapOrdisValue(-3, std::set<int>{ 1 }));
}

// snapshotRejectedOrdisRun reproduces rejectedOrdisRecordsAt field-for-field
// in canonical order; a never-minted key yields count == 0 (defined miss).
TEST(rejected_ordis, snapshot_matches_records_at) {
    OrdisRig rig;
    gl::TypedColdBlobMap<int64_t, gl::RejectedMapOrdisValue> m(&rig.lb, &rig.d);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    ASSERT_EQ(gl::snapshotRejectedOrdisRun(m, 99, tArena).count, 0);

    const int32_t sZZ = rig.vi.encode("(or0[1,zz,3,2])");
    const int32_t sAA = rig.vi.encode("(or0[1,aa,3,2])");
    const int64_t pk = 6;
    const int lv[] = { 1, 4 };
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sZZ, lv, 2), rig.vi, tArena);
    gl::insertRejectedOrdisValue(m, pk,
        gl::RejectedMapOrdisValue(sAA, nullptr, 0), rig.vi, tArena);

    const gl::ArenaOffset mark = tArena.cursor();
    const gl::RejectedOrdisRunSnapshot snap =
        gl::snapshotRejectedOrdisRun(m, pk, tArena);
    const gl::RejectedOrdisValueSet oracle =
        gl::rejectedOrdisRecordsAt(m, pk, rig.vi);
    ASSERT_EQ(snap.count, static_cast<int32_t>(oracle.size()));
    int32_t j = 0;
    for (const gl::RejectedMapOrdisValue& o : oracle) {
        const gl::RejectedOrdisValueBlobView& v = snap.views[j++];
        ASSERT_EQ(v.orStatementId(), o.orStatement);
        ASSERT_EQ(v.levelCount(), static_cast<int32_t>(o.levels.size()));
        int32_t i = 0;
        for (const int lvv : o.levels)
            ASSERT_EQ(v.levelAt(i++), lvv);
    }
    tArena.popTo(mark);
}

// applyEquivalenceClassToRejectedMapOrdis2 — drops the changed key and mails
// the rewritten OR STATEMENT onto sameIterationInternalMail (drop + mail,
// never a direct re-key into rejectedMapOrdis2) — I-37 for the parked map.
TEST(prover, apply_equi_rejected_ordis_drops_and_mails) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t oldPk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(in2[marker,it_5_lev_1_2,3])", "main");
    const int32_t stmtId =
        ((m).valueInterner).encode("(or0[1,it_5_lev_1_2,3,2])");
    const int lv[] = { 0, 4 };
    gl::insertRejectedOrdisValue(((((m).overallHashMemory)).rejectedMapOrdis2), oldPk,
        gl::RejectedMapOrdisValue(stmtId, lv, 2), ((m).valueInterner), tArena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, ((m).nameMap));

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::RejectedValidityBuckets buckets(&tArena, &dirty);
    seedFixtureClassEvidence(m,cls,gl::StrSpan("main"));
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, m, gl::StrSpan("main", 4), buckets);

    // Old key dropped; NO direct re-key under the canonical template.
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(oldPk) == 0);
    int64_t canonPk = 0;
    if (gl::lookupTemplateKey(((m).templateInterner), ((m).nameMap),
            "(in2[marker,it_0_lev_1_2,3])", "main", canonPk)) {
        ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(canonPk) == 0);
    }

    // Rewritten or statement mailed onto sameIterationInternalMail at "main".
    bool foundMail = false;
    const gl::Mail mailSnap = gl::makeHeapMail(((m).sameIterationInternalMail),
                                               ((m).nameMap), ((m).originInterner));
    for (const auto& pr : mailSnap.statements) {
        if (pr.first.original == "(or0[1,it_0_lev_1_2,3,2])"
            && pr.first.validityName == "main") {
            foundMail = true;
        }
    }
    ASSERT_TRUE(foundMail);
}

TEST(prover, canonical_or_value_rewrite_preserves_other_values_and_ancestor_citations) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory=true;
    gl::Memory memory;
    auto& arena=gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    const auto child=((memory).nameMap).encodePush(gl::NameMap::MAIN_ID,"park_child");
    const std::string validity=((memory).nameMap).decode(child);
    const auto key=gl::mintTemplateKey(((memory).templateInterner),((memory).nameMap),"(in2[c,marker,d])",validity);
    gl::EquivalenceClass cls; cls.setMembersFromNames({"a","b"},((memory).nameMap));
    seedFixtureClassEvidence(memory,cls,gl::StrSpan("main"));
    const int level=2;
    const int changed=((memory).valueInterner).encode("(or0[b,c])");
    const int untouched=((memory).valueInterner).encode("(or0[f,g])");
    auto& map = memory.overallHashMemory.rejectedMapOrdis2;
    gl::insertRejectedOrdisValue(map,key,gl::RejectedMapOrdisValue(changed,&level,1),((memory).valueInterner),arena);
    gl::insertRejectedOrdisValue(map,key,gl::RejectedMapOrdisValue(untouched,&level,1),((memory).valueInterner),arena);
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::RejectedValidityBuckets buckets(&arena,&dirty);
    gl::TypedColdSet<int64_t> selected(&arena,&dirty); selected.mint(key);
    analyzer.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, memory, gl::StrSpan(validity), buckets, &selected);
    const int run=map.lookup(key);
    ASSERT_TRUE(run!=0);
    ASSERT_EQ(map.runLen(run),1);
    ASSERT_EQ(map.recordAt(run,0).orStatement,untouched);
    const auto mail=gl::makeHeapMail(((memory).sameIterationInternalMail),((memory).nameMap),((memory).originInterner));
    ASSERT_EQ(mail.statements.size(),size_t(1));
    bool cited=false;
    for(const auto& item:((mail).exprOriginMap)) for(const auto& row:item.second)
        for(const auto& dependency:row.second)
            if(dependency.original=="(=[b,a])") {
                ASSERT_EQ(dependency.validityName,std::string("main")); cited=true;
            }
    ASSERT_TRUE(cited);
}

// The parked-or hook reads the per-apply posting index: only keys at the
// class validity whose template carries a non-canonical member are visited
// (a nested template's inner argument counts — the substitution-token rule),
// other-validity keys, member-free keys and keys whose token merely starts
// with a member stay parked, every hit's rewritten statement is mailed, and
// a key parked AFTER the index was built (the map's insert epoch moved) is
// visited by the next call — the index is refreshed, not a snapshot.
TEST(prover, apply_equi_rejected_ordis_uses_token_postings_and_refreshes) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    auto& rmo = ((((m).overallHashMemory)).rejectedMapOrdis2);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    auto park = [&](const char* tmpl, const char* vld, const char* stmt) {
        const int64_t pk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
                                               tmpl, vld);
        const int32_t stmtId = ((m).valueInterner).encode(stmt);
        const int lv[] = { 0 };
        gl::insertRejectedOrdisValue(rmo, pk,
            gl::RejectedMapOrdisValue(stmtId, lv, 1), ((m).valueInterner), tArena);
        return pk;
    };
    const int64_t hitFlat = park("(in2[marker,it_5_lev_1_2,3])", "main",
                                 "(or0[1,it_5_lev_1_2,3,2])");
    const int64_t hitNested = park("(and2[(f[it_5_lev_1_2,marker]),marker])", "main",
                                   "(or0[1,it_5_lev_1_2,4,2])");
    const int64_t otherScope = park("(in2[marker,it_5_lev_1_2,5])", "main_boundary_z",
                                    "(or0[1,it_5_lev_1_2,5,2])");
    const int64_t noMember = park("(in2[marker,q,3])", "main",
                                  "(or0[1,q,3,2])");
    const int64_t prefixOnly = park("(in2[marker,it_5_lev_1_22,3])", "main",
                                    "(or0[1,it_5_lev_1_22,3,2])");
    // Production statements mint their argument names; the fixture mints the
    // one whose posting must NOT match the member (its token is longer).
    ((m).nameMap).encode(gl::StrSpan("it_5_lev_1_22", 13));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, ((m).nameMap));

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::RejectedValidityBuckets buckets(&tArena, &dirty);
    seedFixtureClassEvidence(m,cls,gl::StrSpan("main"));
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, m, gl::StrSpan("main", 4), buckets);

    ASSERT_TRUE(buckets.built());
    ASSERT_EQ(buckets.countAtBuild(), 5);
    ASSERT_TRUE(rmo.lookup(hitFlat) == 0);
    ASSERT_TRUE(rmo.lookup(hitNested) == 0);
    ASSERT_TRUE(rmo.lookup(otherScope) != 0);   // another validity: never visited
    ASSERT_TRUE(rmo.lookup(noMember) != 0);     // same validity, no member: kept
    ASSERT_TRUE(rmo.lookup(prefixOnly) != 0);   // member is a proper prefix: kept
    ASSERT_EQ(rmo.count(), 3);
    {
        bool mailedFlat = false, mailedNested = false;
        const gl::Mail mailSnap = gl::makeHeapMail(((m).sameIterationInternalMail),
                                                   ((m).nameMap), ((m).originInterner));
        for (const auto& pr : mailSnap.statements) {
            if (pr.first.validityName != "main") continue;
            if (pr.first.original == "(or0[1,it_0_lev_1_2,3,2])") mailedFlat = true;
            if (pr.first.original == "(or0[1,it_0_lev_1_2,4,2])") mailedNested = true;
        }
        ASSERT_TRUE(mailedFlat);
        ASSERT_TRUE(mailedNested);
    }

    // A later park moves the map's insert epoch: the next call rebuilds the
    // index over the current key set and visits the new key.
    const int64_t late = park("(in2[marker,it_5_lev_1_2,6])", "main",
                              "(or0[1,it_5_lev_1_2,6,2])");
    seedFixtureClassEvidence(m,cls,gl::StrSpan("main"));
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, m, gl::StrSpan("main", 4), buckets);
    ASSERT_EQ(buckets.countAtBuild(), 4);
    ASSERT_TRUE(rmo.lookup(late) == 0);
    ASSERT_EQ(rmo.count(), 3);

    // No insert since: the index is the cached one, nothing to drop.
    seedFixtureClassEvidence(m,cls,gl::StrSpan("main"));
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, m, gl::StrSpan("main", 4), buckets);
    ASSERT_EQ(buckets.countAtBuild(), 4);
    ASSERT_EQ(rmo.count(), 3);
}

namespace {
    /// Hand-built or instruction: category "or" under the given signature
    /// with the given u_-form disjunct elements (the test_memory bootstrap
    /// rig).
    void buildOrInstruction(gl::WorkInstruction& wi, const char* signature,
                            const std::initializer_list<const char*>& elements) {
        const int32_t mark = wi.elemMark();
        for (const char* element : elements)
            wi.addElement(gl::StrSpan(
                element, static_cast<int32_t>(std::strlen(element))));
        wi.commitEntity(gl::StrSpan("or", 2),
            gl::StrSpan(signature, static_cast<int32_t>(std::strlen(signature))),
            gl::StrSpan(), static_cast<int32_t>(elements.size()), mark);
    }

    /// The or's rules as the disintegrator emits them: a registry or's K
    /// and subset-exclusion rules are products of its or-implication
    /// compacts, which are CHILD statements of the or's key — so the rules
    /// sit one level down, under each compact's key. Visit the key's own
    /// rules, then every child's.
    template <typename Fn>
    void forImplsDeep(const gl::CollectedArena& collected,
                      const std::string& key, Fn fn) {
        collected.forImpls(gl::StrSpan(key), fn);
        collected.forChildren(gl::StrSpan(key), [&](gl::StrSpan child) {
            collected.forImpls(child, fn);
        });
    }
} // namespace

// Algebra product-template admission alone leaves a cohort parked in rejectedMapOrdis2,
// with no starter or branch mail. The admission entry remains available to its owner.
TEST(prover, ordis_algebra_admission_alone_keeps_cohort_parked) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    // Ranking would pick the in3 disjunct (more tokens); the demand admits
    // the in2 disjunct.
    buildOrInstruction(wi, "(or98[u_4,u_5])",
                       { "(in3[u_7,u_8,u_9,4])", "(comp98[u_4,u_7,3,4])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["comp98"] =
        gl::LogicalEntity("and", { "(in2[u_1,u_2,u_3])", "(in[u_1,u_4])" }, "(comp98[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    // Register the algebra demand: the comp98 disjunct's text.
    const int64_t demandPk = gl::mintTemplateKey(((memory).templateInterner),
        ((memory).nameMap), "(comp98[4,7,3,4])", "main");
    gl::AdmissionMapValue demand;
    demand.standardMaxAdmissionDepth = 30;
    demand.standardMaxSecondaryNumber = 1;
    gl::insertAdmissionValue(((((memory).overallHashMemory)).admissionMap), demandPk,
                             demand, ((memory).valueInterner), tArena);

    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or98[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/true);

    // The algebra demand does not authorize cohort creation.
    const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
        ((memory).lbStateInterner).encode(gl::StrSpan("(or98[4,5])", 11)));
    ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).count() > 0);
    const int32_t cntRow = ((memory).orDisjunctCount).lookup(cohortId);
    ASSERT_TRUE(cntRow == 0);
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) == 0);
    ASSERT_TRUE(((memory).orStarterPick).find(cohortId) == nullptr);
    ASSERT_TRUE(((((memory).overallHashMemory)).admissionMap).lookup(demandPk) != 0);

    // No pending cohort means the release drain emits no branch seed.
    analyzer.caseProcessor.drainPendingOrReleases(memory);
    const auto mailRows = gl::decodeInternalMailStatements(
        ((memory).sameIterationInternalMail), ((memory).nameMap));
    ASSERT_EQ(mailRows.size(), static_cast<std::size_t>(0));
    ASSERT_TRUE(((memory).orStarterPick).find(cohortId) == nullptr);
    const int32_t pRow = ((memory).orPendingBranches).lookup(cohortId);
    ASSERT_TRUE(pRow == 0);
}

// Single-exclusion emission (D-269): a
// registry-backed k=3 cohort emits, in ADDITION to the 3 K rules, the 3
// single-exclusion rules !D_i -> or(D_rest) with pre-minted reduced 2-ary
// heads whose instance args map through the parent's signature positions;
// each emitted rule satisfies the install-time park-first detector. A
// k=2 cohort emits K rules only.
TEST(prover, ternary_or_stages_source_without_exclusion_rules) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or96[u_1,u_2,u_10,u_11])",
                       { "(in[u_1,u_2])", "(in2[u_1,u_10,u_2])",
                         "(in3[u_1,u_2,u_10,u_11])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or96"] =
        gl::LogicalEntity("or",
            { "(in[u_1,u_2])", "(in2[u_1,u_3,u_2])",
              "(in3[u_1,u_2,u_3,u_4])" },
            "(or96[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    // A hand-registered or takes the mint door's K-rule step explicitly
    // (every production mint site does it); the seam adds the rest.
    analyzer.definitions.indexCompiledOr("or96");
    analyzer.orRuleCompiler.compileOrKRules("or96");
    analyzer.orRuleCompiler.preMintReducedOrs();

    // The three pre-minted reduced operators, keyed by their canonical
    // (renumbered) element lists, in exclusion order.
    const std::string m0a = "(in2[u_1,u_2,u_3])";
    const std::string m0b = "(in3[u_1,u_3,u_2,u_4])";
    gl::StrSpan s0[2] = { gl::StrSpan(m0a), gl::StrSpan(m0b) };
    const std::string* red0 = analyzer.compilationReuse.compiledOrByElements(s0, 2);
    ASSERT_TRUE(red0 != nullptr);
    const std::string m1a = "(in[u_1,u_2])";
    const std::string m1b = "(in3[u_1,u_2,u_3,u_4])";
    gl::StrSpan s1[2] = { gl::StrSpan(m1a), gl::StrSpan(m1b) };
    const std::string* red1 = analyzer.compilationReuse.compiledOrByElements(s1, 2);
    ASSERT_TRUE(red1 != nullptr);
    const std::string m2a = "(in[u_1,u_2])";
    const std::string m2b = "(in2[u_1,u_3,u_2])";
    gl::StrSpan s2[2] = { gl::StrSpan(m2a), gl::StrSpan(m2b) };
    const std::string* red2 = analyzer.compilationReuse.compiledOrByElements(s2, 2);
    ASSERT_TRUE(red2 != nullptr);

    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };
    const std::string orInst = "(or96[u_1,u_2,u_10,u_11])";
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan(orInst), wi, memory, 0,
        collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/false);

    std::set<std::string> impls;
    const std::string key = "(or96[1,2,10,11])";
    forImplsDeep(collected, key,
        [&](gl::StrSpan orig, gl::StrSpan val) {
            ASSERT_TRUE(val.toStdString() == "main");
            impls.insert(orig.toStdString());
        });
    ASSERT_TRUE(impls.empty());
    ASSERT_TRUE(collected.isOrSource(gl::StrSpan(key)));

    // The emitted rules satisfy the install-time detector — the emission /
    // park-first contract (I-184).
    const std::string sePrem = "!(in[u_1,u_2])";
    const std::string seHead = "(" + *red0 + "[u_1,u_10,u_2,u_11])";
    const gl::StrSpan seRun[1] = { gl::StrSpan(sePrem) };
    ASSERT_TRUE(analyzer.hashRuleClassifier.isSubsetExclusionInstall(seRun, 1,
        gl::StrSpan(seHead)));
}

// k = 2: single-exclusion IS the K rule — nothing extra is emitted.
TEST(prover, single_exclusion_not_emitted_for_binary_or) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or97[u_1,u_2,u_10])",
                       { "(in[u_1,u_2])", "(in2[u_1,u_10,u_2])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or97"] =
        gl::LogicalEntity("or",
            { "(in[u_1,u_2])", "(in2[u_1,u_3,u_2])" },
            "(or97[u_1,u_2,u_3])", 3);
    analyzer.definitions.indexCompiledOr("or97");
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.orRuleCompiler.compileOrKRules("or97");
    analyzer.orRuleCompiler.preMintReducedOrs();

    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };
    const std::string orInst = "(or97[u_1,u_2,u_10])";
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan(orInst), wi, memory, 0,
        collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/false);

    int implCount = 0;
    const std::string key = "(or97[1,2,10])";
    forImplsDeep(collected, key,
        [&](gl::StrSpan orig, gl::StrSpan val) {
            (void)val;
            // No or-compact appears in either rule: both are the K pair
            // over the in/in2 leaves.
            ASSERT_TRUE(orig.toStdString().find("(or") == std::string::npos);
            ++implCount;
        });
    ASSERT_EQ(implCount, 0);
    ASSERT_TRUE(collected.isOrSource(gl::StrSpan(key)));
}

// Subset-exclusion emission at k = 4: in ADDITION to the 4 K rules, the
// 4 single-exclusion (j=1) and 6 double-exclusion (j=2) rules emit —
// 2^4 - 4 - 2 = 10 exclusion rules, excluded index subsets in
// lexicographic order, premises in parent order, reduced heads
// pre-minted. The j=2 rules satisfy the order-free install detector in
// either premise order.
TEST(prover, quaternary_or_stages_source_without_exclusion_rules) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or98[u_1,u_2,u_10])",
                       { "(ina[u_1])", "(inb[u_2])", "(inc[u_1,u_2])",
                         "(ind[u_2,u_10])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or98"] =
        gl::LogicalEntity("or",
            { "(ina[u_1])", "(inb[u_2])", "(inc[u_1,u_2])",
              "(ind[u_2,u_3])" },
            "(or98[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.definitions.indexCompiledOr("or98");
    analyzer.orRuleCompiler.compileOrKRules("or98");
    analyzer.orRuleCompiler.preMintReducedOrs();

    // Two of the pre-minted reduced operators, keyed by their canonical
    // (renumbered) element lists: survivors of excluding {0,1} and {1,3}.
    const std::string r01a = "(inc[u_1,u_2])";
    const std::string r01b = "(ind[u_2,u_3])";
    gl::StrSpan s01[2] = { gl::StrSpan(r01a), gl::StrSpan(r01b) };
    const std::string* red01 = analyzer.compilationReuse.compiledOrByElements(s01, 2);
    ASSERT_TRUE(red01 != nullptr);
    const std::string r13a = "(ina[u_1])";
    const std::string r13b = "(inc[u_1,u_2])";
    gl::StrSpan s13[2] = { gl::StrSpan(r13a), gl::StrSpan(r13b) };
    const std::string* red13 = analyzer.compilationReuse.compiledOrByElements(s13, 2);
    ASSERT_TRUE(red13 != nullptr);

    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };
    const std::string orInst = "(or98[u_1,u_2,u_10])";
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan(orInst), wi, memory, 0,
        collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/false);

    std::set<std::string> impls;
    const std::string key = "(or98[1,2,10])";
    forImplsDeep(collected, key,
        [&](gl::StrSpan orig, gl::StrSpan val) {
            ASSERT_TRUE(val.toStdString() == "main");
            impls.insert(orig.toStdString());
        });
    ASSERT_TRUE(impls.empty());
    ASSERT_TRUE(collected.isOrSource(gl::StrSpan(key)));

    // The install detector accepts the j=2 shape in EITHER premise order
    // (I-184: order-free detection).
    const std::string p0 = "!(ina[u_1])";
    const std::string p1 = "!(inb[u_2])";
    const std::string head01 = "(" + *red01 + "[u_1,u_2,u_10])";
    const gl::StrSpan fwd[2] = { gl::StrSpan(p0), gl::StrSpan(p1) };
    const gl::StrSpan rev[2] = { gl::StrSpan(p1), gl::StrSpan(p0) };
    ASSERT_TRUE(analyzer.hashRuleClassifier.isSubsetExclusionInstall(fwd, 2,
        gl::StrSpan(head01)));
    ASSERT_TRUE(analyzer.hashRuleClassifier.isSubsetExclusionInstall(rev, 2,
        gl::StrSpan(head01)));
}

// ---------------------------------------------------------------------------
// AdmissionMapOrdis2Value family (D-267) — the
// verbatim twin of the RejectedMapOrdisValue family above; same rig, same
// properties.
// ---------------------------------------------------------------------------

// insertAdmissionOrdis2IdsBlob: canonical RMW per record byte on twin maps
// (empty levels, multi-level, duplicate re-demand deduped by the RMW).
TEST(ordis2, ids_blob_rmw_dedups_and_orders) {
    OrdisRig rig;
    gl::TypedColdBlobMap<int64_t, gl::AdmissionMapOrdis2Value> m(&rig.lb, &rig.d);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    // Anti-lex mints: ids ascend while decoded order descends.
    const int32_t rZZ = rig.vi.encode("(>[]!(zz[u_1])(a[u_1]))");
    const int32_t rMM = rig.vi.encode("(>[]!(mm[u_1])(a[u_1]))");
    const int32_t rAA = rig.vi.encode("(>[]!(aa[u_1])(a[u_1]))");

    const int64_t pk = 9;
    const int lvA[] = { 2 };
    const int lvB[] = { 1, 3 };
    gl::insertAdmissionOrdis2IdsBlob(m, pk, rZZ, lvA, 1, rig.vi, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m, pk, rAA, lvB, 2, rig.vi, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m, pk, rMM, nullptr, 0, rig.vi, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m, pk, rZZ, lvA, 1, rig.vi, tArena);  // dup

    const gl::AdmissionOrdis2ValueSet oracle =
        gl::admissionOrdis2RecordsAt(m, pk, rig.vi);
    const int32_t id = m.lookup(pk);
    ASSERT_TRUE(id != 0);
    ASSERT_EQ(m.runLen(id), 3);  // duplicate deduped
    ASSERT_EQ(m.runLen(id), static_cast<int32_t>(oracle.size()));
    int32_t j = 0;
    for (const gl::AdmissionMapOrdis2Value& o : oracle) {
        const gl::AdmissionMapOrdis2Value r = m.recordAt(id, j++);
        ASSERT_EQ(r.sourceImplId, o.sourceImplId);
        ASSERT_TRUE(r.levels == o.levels);
    }
}

// AdmissionOrdis2ValueBlobView: per-field peeks equal the codec's
// deserialize (empty and populated levels).
TEST(ordis2, blob_view_matches_deserialize) {
    const auto check = [](const gl::AdmissionMapOrdis2Value& v) {
        const std::vector<char> blob =
            gl::Codec<gl::AdmissionMapOrdis2Value>::serialize(v);
        const gl::AdmissionMapOrdis2Value back =
            gl::Codec<gl::AdmissionMapOrdis2Value>::deserialize(
                blob.data(), static_cast<int32_t>(blob.size()));
        const gl::AdmissionOrdis2ValueBlobView view(
            blob.data(), static_cast<int32_t>(blob.size()));
        ASSERT_EQ(view.sourceImplId(), back.sourceImplId);
        ASSERT_EQ(view.levelCount(), static_cast<int32_t>(back.levels.size()));
        int32_t i = 0;
        for (const int lv : back.levels)
            ASSERT_EQ(view.levelAt(i++), lv);
    };
    check(gl::AdmissionMapOrdis2Value(42, std::set<int>{ 0, 3, 9 }));
    check(gl::AdmissionMapOrdis2Value(7, std::set<int>{}));
    check(gl::AdmissionMapOrdis2Value(-3, std::set<int>{ 1 }));
}

// Scope-wipe semantics: the wipeHashMem enrollment erases exactly the
// demand keys whose validity half is closed (dead-scope demands must not
// open cohorts later), survivors untouched.
TEST(ordis2, scope_erase_blob_if_drops_closed_validity) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t pkMain = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,10,12])", "main");
    const int64_t pkSub = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,10,12])", "main_boundary_sub_(h[1])");
    const gl::NameId subVid = gl::Codec<gl::StatementKey>::decode(pkSub).validity;

    const int32_t rMM = ((m).ruleInterner).encode("(>[]!(mm[u_1])(a[u_1]))");
    const int lv[] = { 1 };
    gl::insertAdmissionOrdis2IdsBlob(((((m).overallHashMemory)).admissionMapOrdis2),
        pkMain, rMM, lv, 1, ((m).ruleInterner), tArena);
    gl::insertAdmissionOrdis2IdsBlob(((((m).overallHashMemory)).admissionMapOrdis2),
        pkSub, rMM, lv, 1, ((m).ruleInterner), tArena);

    ((((m).overallHashMemory)).admissionMapOrdis2).eraseBlobIf(
        [subVid](int64_t k) {
            return gl::Codec<gl::StatementKey>::decode(k).validity == subVid;
        });

    ASSERT_TRUE(((((m).overallHashMemory)).admissionMapOrdis2).lookup(pkSub) == 0);
    ASSERT_TRUE(((((m).overallHashMemory)).admissionMapOrdis2).lookup(pkMain) != 0);
}

// applyEquivalenceClassToAdmissionMapOrdis2 — drop-and-rekey: the stale
// demand key leaves, its value blobs land verbatim under the
// canonicalized template at the same validity (the admission-path D-106
// discipline; no mail — a demand is not a statement).
TEST(prover, apply_equi_admission_ordis2_drops_and_rekeys) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    ASSERT_EQ(((m).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t oldPk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,it_5_lev_1_2,12])", "main");
    const int32_t srcImpl = ((m).ruleInterner).encode("(>[]b5dummy(=[10,12]))");
    const int lv[] = { 1 };
    gl::insertAdmissionOrdis2IdsBlob(
        ((((m).overallHashMemory)).admissionMapOrdis2), oldPk, srcImpl,
        lv, 1, ((m).ruleInterner), tArena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, ((m).nameMap));

    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMapOrdis2(cls, m, gl::StrSpan("main", 4));

    ASSERT_TRUE(((((m).overallHashMemory)).admissionMapOrdis2).lookup(oldPk) == 0);
    int64_t newPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,it_0_lev_1_2,12])", "main", newPk));
    const gl::AdmissionOrdis2ValueSet vals = gl::admissionOrdis2RecordsAt(
        ((((m).overallHashMemory)).admissionMapOrdis2), newPk, ((m).ruleInterner));
    ASSERT_EQ(vals.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(vals.begin()->sourceImplId, srcImpl);
    ASSERT_TRUE((vals.begin()->levels == std::set<int>{ 1 }));
}

// ---------------------------------------------------------------------------
// rejectedMapOrdis2 (D-267) — the second park
// index; value family REUSED from RejectedMapOrdisValue, keys = eligible
// disjunct clean GROUND texts.
// ---------------------------------------------------------------------------

// The reused codec family works unchanged against the second map instance,
// and the two instances are fully independent.
TEST(rejected_ordis2, reused_family_rmw_on_second_instance) {
    OrdisRig rig;
    gl::Memory m;
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t pk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,10,12])", "main");
    const int32_t stmtId = ((m).valueInterner).encode("(or7[1,4,10,12])");
    const int lv[] = { 0, 2 };
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pk, stmtId, lv, 2, ((m).valueInterner), tArena);
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pk, stmtId, lv, 2, ((m).valueInterner), tArena);  // dup — RMW dedups

    const gl::RejectedOrdisValueSet vals = gl::rejectedOrdisRecordsAt(
        ((((m).overallHashMemory)).rejectedMapOrdis2), pk, ((m).valueInterner));
    ASSERT_EQ(vals.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(vals.begin()->orStatement, stmtId);
    ASSERT_TRUE((vals.begin()->levels == std::set<int>{ 0, 2 }));
}

// Scope-wipe semantics: the wipeHashMem enrollment erases exactly the
// filed keys whose validity half is closed, survivors untouched.
TEST(rejected_ordis2, scope_erase_blob_if_drops_closed_validity) {
    gl::Memory m;
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t pkMain = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,10,12])", "main");
    const int64_t pkSub = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,10,12])", "main_boundary_sub_(h[1])");
    const gl::NameId subVid = gl::Codec<gl::StatementKey>::decode(pkSub).validity;

    const int32_t stmtId = ((m).valueInterner).encode("(or7[1,4,10,12])");
    const int lv[] = { 1 };
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pkMain, stmtId, lv, 1, ((m).valueInterner), tArena);
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pkSub, stmtId, lv, 1, ((m).valueInterner), tArena);

    ((((m).overallHashMemory)).rejectedMapOrdis2).eraseBlobIf(
        [subVid](int64_t k) {
            return gl::Codec<gl::StatementKey>::decode(k).validity == subVid;
        });

    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(pkSub) == 0);
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(pkMain) != 0);
}

// revisitRejectedOrdis2: the wake erases the probed key, resets the
// known-statement registries (the un-know), and re-deposits the statement
// on sameIterationInternalMail with the filed level run, leaving other keys untouched.
TEST(prover, revisit_rejected_ordis2_wakes_erases_and_unknows) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory m;
    ASSERT_EQ(((m).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int32_t stmtId = ((m).valueInterner).encode("(or7[1,4,10,12])");
    const int lv[] = { 0 };
    const int64_t pkA = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,10,12])", "main");
    const int64_t pkB = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,12,10])", "main");
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pkA, stmtId, lv, 1, ((m).valueInterner), tArena);
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        pkB, stmtId, lv, 1, ((m).valueInterner), tArena);

    // Seed the statement as a KNOWN local statement (the state a real park
    // leaves behind), then wake key A and pin the un-know.
    const gl::NameId sId = ((m).nameMap).encode("(or7[1,4,10,12])");
    gl::upsertStatementKey(((m).intKnownStatements),
        gl::packStatementKey(sId, gl::NameMap::MAIN_ID), /*local=*/true);

    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(gl::StrSpan("(preorder[1,4,10,12])", 21),
                                   m, gl::StrSpan("main", 4));

    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(pkA) == 0);
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(pkB) != 0);
    ASSERT_TRUE(((m).intKnownStatements).find(
        gl::StatementKey{ sId, gl::NameMap::MAIN_ID }) == nullptr);
    const auto mailRows = gl::decodeInternalMailStatements(
        ((m).sameIterationInternalMail), ((m).nameMap));
    ASSERT_EQ(mailRows.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(mailRows[0].first.original == "(or7[1,4,10,12])");
    ASSERT_TRUE(mailRows[0].first.validityName == "main");
    ASSERT_EQ(mailRows[0].second, (std::set<int>{ 0 }));
    // A wake on a never-filed text is a defined miss (no crash, no mail).
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(gl::StrSpan("(neverfiled[1])", 15),
                                   m, gl::StrSpan("main", 4));
    ASSERT_EQ(gl::decodeInternalMailStatements(
        ((m).sameIterationInternalMail), ((m).nameMap)).size(),
        static_cast<std::size_t>(1));
}

// applyEquivalenceClassToRejectedMapOrdis2 — I-37 drop-and-mail on the
// second park index: stale key dropped, NO direct re-key, the rewritten or
// statement mailed onto sameIterationInternalMail.
TEST(prover, apply_equi_rejected_ordis2_drops_and_mails) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t oldPk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(preorder[1,4,it_5_lev_1_2,12])", "main");
    const int32_t stmtId =
        ((m).valueInterner).encode("(or7[1,4,it_5_lev_1_2,12])");
    const int lv[] = { 0, 4 };
    gl::insertRejectedOrdisValue(((((m).overallHashMemory)).rejectedMapOrdis2), oldPk,
        gl::RejectedMapOrdisValue(stmtId, lv, 2), ((m).valueInterner), tArena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, ((m).nameMap));

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::RejectedValidityBuckets buckets(&tArena, &dirty);
    seedFixtureClassEvidence(m,cls,gl::StrSpan("main"));
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToRejectedMapOrdis2(cls, m, gl::StrSpan("main", 4), buckets);

    // Old key dropped; NO direct re-key under the canonical text.
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(oldPk) == 0);
    int64_t canonPk = 0;
    if (gl::lookupTemplateKey(((m).templateInterner), ((m).nameMap),
            "(preorder[1,4,it_0_lev_1_2,12])", "main", canonPk)) {
        ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(canonPk) == 0);
    }

    // Rewritten or statement mailed onto sameIterationInternalMail at "main".
    bool foundMail = false;
    const gl::Mail mailSnap = gl::makeHeapMail(((m).sameIterationInternalMail),
                                               ((m).nameMap), ((m).originInterner));
    for (const auto& pr : mailSnap.statements) {
        if (pr.first.original == "(or7[1,4,it_0_lev_1_2,12])"
            && pr.first.validityName == "main") {
            foundMail = true;
        }
    }
    ASSERT_TRUE(foundMail);
}

// ---------------------------------------------------------------------------
// K4 — park-side producer: ordis2KeyEligible + the dual filing
// (D-267).
// ---------------------------------------------------------------------------

// ordis2KeyEligible matrix: compiled non-atomic 4-arg compacts pass (both
// polarities), equalities / atomic facts / short arities / anchors fail.
TEST(ordis2, key_eligible_matrix) {
    gl::tests::ProverFixture analyzer("Peano");
    // Synthetic isolated registry entries (the test_memory seed pattern —
    // no on-disk binaries at unit-test time).
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder97"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_3,w1,u_4,u_2])" },
            "(preorder97[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["short97"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])" },
            "(short97[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["atomic97"] =
        gl::LogicalEntity("atomic", {}, "(atomic97[u_1,u_2,u_3,u_4])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();

    // Eligible: compiled non-atomic, 4 args, both polarities.
    ASSERT_TRUE(analyzer.admissionPolicy.ordis2KeyEligible(
        gl::StrSpan("(preorder97[1,2,10,12])", 23)));
    ASSERT_TRUE(analyzer.admissionPolicy.ordis2KeyEligible(
        gl::StrSpan("!(preorder97[1,2,10,12])", 24)));
    // Equality: no compiled entity.
    ASSERT_FALSE(analyzer.admissionPolicy.ordis2KeyEligible(gl::StrSpan("(=[10,12])", 10)));
    // Atomic category refuses even at arity 4.
    ASSERT_FALSE(analyzer.admissionPolicy.ordis2KeyEligible(
        gl::StrSpan("(atomic97[1,2,10,12])", 21)));
    // Arity below kOrdis2DemandMinArity refuses.
    ASSERT_FALSE(analyzer.admissionPolicy.ordis2KeyEligible(
        gl::StrSpan("(short97[1,2,10])", 17)));
    // Anchors never enter the key language.
    ASSERT_FALSE(analyzer.admissionPolicy.ordis2KeyEligible(
        gl::StrSpan("(AnchorFTA[1,2,3,4,5,6,7,8])", 28)));
}

// The park files the cohort in BOTH indexes: the old map under product
// templates, the new map under each ELIGIBLE disjunct's clean ground text;
// the equality disjunct is filed in neither.
TEST(prover, ordis2_park_files_disjunct_texts) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or96[u_4,u_5])",
                       { "(preorder96[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder96"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder96[u_1,u_2,u_4,u_5])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };

    // Real deposit, no route: PARK — ordis2 index gets exactly ONE key
    // (the eligible disjunct's clean ground text; equality disjunct contributes nothing).
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or96[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/true);

    ASSERT_EQ(((((memory).overallHashMemory)).rejectedMapOrdis2).count(), 1);
    int64_t filedPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(((memory).templateInterner),
        ((memory).nameMap), "(preorder96[1,2,4,5])", "main", filedPk));
    const gl::RejectedOrdisValueSet vals = gl::rejectedOrdisRecordsAt(
        ((((memory).overallHashMemory)).rejectedMapOrdis2), filedPk,
        ((memory).valueInterner));
    ASSERT_EQ(vals.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(((memory).valueInterner).decode(vals.begin()->orStatement),
              std::string("(or96[4,5])"));
    ASSERT_TRUE((vals.begin()->levels == std::set<int>{ 0 }));
}

// ---------------------------------------------------------------------------
// K5 — demand runtime (D-267): route (c), the
// drain, and the two arrival orders.
// ---------------------------------------------------------------------------

// Demand-first order: a standing demand entry opens the cohort at deposit
// time — no park, full leaf count registered, the demand-matched leaf is
// the release starter, and the demand remains available to other sources.
TEST(prover, ordis2_route_c_opens_on_demand_and_preserves_it) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or95[u_4,u_5])",
                       { "(preorder95[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder95"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder95[u_1,u_2,u_4,u_5])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);   // no goals, no or branches: keep the cohort opening live
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    int seedLv[1] = { 0 };

    // The GROUND demand arrives FIRST (the drain's map insert, done
    // directly here).
    const int64_t demandPk = gl::mintTemplateKey(((memory).templateInterner),
        ((memory).nameMap), "(preorder95[1,2,4,5])", "main");
    const int32_t srcImpl = ((memory).ruleInterner).encode("(>[]dummy(d[1]))");
    const int dlv[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(
        ((((memory).overallHashMemory)).admissionMapOrdis2), demandPk, srcImpl,
        dlv, 1, ((memory).ruleInterner), tArena);

    // Deposit: route (c) hits -> the cohort OPENS without ever parking.
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or95[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/true);

    const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
        ((memory).lbStateInterner).encode(gl::StrSpan("(or95[4,5])", 11)));
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(cohortId) != 0);
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) != 0);
    // An ordinary rule's demand: no I-328 exemption.
    ASSERT_TRUE(memory.lbMemory.hypothesisOrCohorts.lookup(cohortId) == 0);
    // No park in either index (demand-first: opened at deposit).
    ASSERT_EQ(((((memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
    // Starter = the demand-matched disjunct (wrapped payload form).
    {
        const int32_t* starter = ((memory).orStarterPick).find(cohortId);
        ASSERT_TRUE(starter != nullptr);
        ASSERT_TRUE(((memory).lbStateInterner).decode(*starter)
                    == std::string("((preorder95[1,2,4,5]))"));
    }
    // A case split does not establish the demanded fact.
    ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demandPk)
                != 0);
}

// Every source sharing a missing leaf can open, including sources already
// queued by the drain when a fresh source reaches the consumer first.
TEST(prover, ordis2_shared_demand_opens_all_sources_in_both_arrival_orders) {
    for (bool parkFirst : { false, true }) {
        for (bool reverseQueued : { false, true }) {
            gl::GlobalMemoryManager g;
            g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
            gl::LbArena lb(&g);
            gl::WorkInstruction first(&lb), second(&lb), fresh(&lb);
            buildOrInstruction(first, "(or95[u_4,u_5])",
                { "(preorder95[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });
            buildOrInstruction(second, "(or96[u_4,u_5])",
                { "(preorder95[u_1,u_2,u_4,u_5])", "!(=[u_4,u_5])" });
            buildOrInstruction(fresh, "(or97[u_4,u_5])",
                { "(preorder95[u_1,u_2,u_4,u_5])", "(in[u_4,u_5])" });
            gl::WorkInstruction* instructions[] = { &first, &second, &fresh };
            const char* signatures[] = {
                "(or95[u_4,u_5])", "(or96[u_4,u_5])", "(or97[u_4,u_5])" };
            const char* ground[] = { "(or95[4,5])", "(or96[4,5])", "(or97[4,5])" };

            gl::tests::ProverFixture analyzer("Peano");
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder95"] = gl::LogicalEntity(
                "existence", { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
                "(preorder95[u_1,u_2,u_4,u_5])", 4);
            gl::CompiledDefinitionFixture::sync(analyzer.definitions);
            gl::Memory memory;
            ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
            ((memory).intToBeProved).assignSet(gl::packStatementKey(
                ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
                nullptr, 0);
            gl::CollectedArena collected(&lb);
            gl::NewVarStore newVarMap(&lb);
            const int levels[] = { 0 };
            const auto deposit = [&](int index) {
                gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan(signatures[index],
                    static_cast<int32_t>(std::strlen(signatures[index]))),
                    *instructions[index], memory, 0, collected, newVarMap,
                    gl::StrSpan("main", 4), true, false, levels, 1, true);
            };
            if (parkFirst) {
                deposit(0);
                deposit(1);
                ASSERT_EQ(((memory).orDisjunctCount).count(), 0);
            }

            gl::SealedPageSet pages;
            pages.bind(&gl::staticMemory());
            const auto seal = [&pages](const char* text) {
                return gl::SealedString::copyFrom(pages, text,
                    static_cast<int32_t>(std::strlen(text)));
            };
            gl::Ordis2DemandRecord record;
            record.expression = seal("(preorder95[1,2,4,5])");
            record.validityName = seal("main");
            record.sourceImplId = ((memory).ruleInterner).encode("(>[]dummy(d[1]))");
            record.levels = gl::SealedSpan<int>::copyFrom(pages, levels, 1);
            ((memory).admissionKeysOrdis2).push_back(record);
            analyzer.admissionMemory.drainAdmissionKeysOrdis2(memory);
            ((memory).admissionKeysOrdis2).clear();
            pages.seal();
            pages.freePages();
            ASSERT_EQ(gl::decodeInternalMailStatements(
                ((memory).sameIterationInternalMail), ((memory).nameMap)).size(),
                static_cast<std::size_t>(parkFirst ? 2 : 0));

            int64_t demand = 0;
            ASSERT_TRUE(gl::lookupTemplateKey(((memory).templateInterner),
                ((memory).nameMap), "(preorder95[1,2,4,5])", "main", demand));
            deposit(2); // A fresh source arrives before the queued sources.
            deposit(reverseQueued ? 1 : 0);
            deposit(reverseQueued ? 0 : 1);
            ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demand) != 0);
            ASSERT_EQ(((((memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
            ASSERT_EQ(((memory).orDisjunctCount).count(), 3);

            // Repeated consumption cannot reset or duplicate any cohort.
            for (int index = 0; index < 3; ++index) {
                deposit(index);
                const int32_t cohort = gl::mintOrCohortId(((memory).lbStateInterner),
                    ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
                    ((memory).lbStateInterner).encode(gl::StrSpan(ground[index],
                        static_cast<int32_t>(std::strlen(ground[index])))));
                const int32_t* count = ((memory).orDisjunctCount).find(cohort);
                ASSERT_TRUE(count != nullptr);
                ASSERT_EQ(*count, 2);
                const int32_t pending = ((memory).orPendingBranches).lookup(cohort);
                ASSERT_TRUE(pending != 0);
                ASSERT_EQ(((memory).orPendingBranches).runLen(pending), 2);
                const int32_t* starter = ((memory).orStarterPick).find(cohort);
                ASSERT_TRUE(starter != nullptr);
                ASSERT_EQ(((memory).lbStateInterner).decode(*starter),
                    std::string("((preorder95[1,2,4,5]))"));
            }
            ASSERT_EQ(((memory).orDisjunctCount).count(), 3);
            ASSERT_EQ(((memory).pendingOrReleases).count(), 3);
            ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demand) != 0);
        }
    }
}

// drainAdmissionKeysOrdis2: mints the packed demand key, RMW-inserts the
// {sourceImplId, levels} record, and wakes rejectedMapOrdis2 under the SAME
// key — the filed statement is un-known and re-deposited on internal mail.
TEST(prover, drain_admission_keys_ordis2_mints_and_wakes) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    ASSERT_EQ(((m).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);

    const int64_t parkPk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,10,12])", "main");
    const int32_t stmtId = ((m).valueInterner).encode("(or90[1,4,10,12])");
    const int plv[] = { 2 };
    gl::insertRejectedOrdisIdsBlob(((((m).overallHashMemory)).rejectedMapOrdis2),
        parkPk, stmtId, plv, 1, ((m).valueInterner), tArena);

    // Seed the statement as KNOWN (the state a real park leaves behind).
    const gl::NameId sId = ((m).nameMap).encode("(or90[1,4,10,12])");
    gl::upsertStatementKey(((m).intKnownStatements),
        gl::packStatementKey(sId, gl::NameMap::MAIN_ID), /*local=*/true);

    // Stage one demand record the way applyFiringRecords does.
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto s = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(),
                                          static_cast<int32_t>(v.size()));
    };
    const int32_t srcImpl = ((m).ruleInterner).encode("(>[]b5dummy(=[10,12]))");
    const int lvArr[2] = { 0, 3 };
    gl::Ordis2DemandRecord rec;
    rec.expression = s("(strictOrder[1,4,10,12])");
    rec.validityName = s("main");
    rec.sourceImplId = srcImpl;
    rec.levels = gl::SealedSpan<int>::copyFrom(pages, lvArr, 2);
    ((m).admissionKeysOrdis2).push_back(rec);

    ea.admissionMemory.drainAdmissionKeysOrdis2(m);

    // The demand entry landed with the staged payload.
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(((m).templateInterner), ((m).nameMap),
        "(strictOrder[1,4,10,12])", "main", pk));
    const gl::AdmissionOrdis2ValueSet vals = gl::admissionOrdis2RecordsAt(
        ((((m).overallHashMemory)).admissionMapOrdis2), pk, ((m).ruleInterner));
    ASSERT_EQ(vals.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(vals.begin()->sourceImplId, srcImpl);
    ASSERT_TRUE((vals.begin()->levels == std::set<int>{ 0, 3 }));

    // The wake hit rejectedMapOrdis2: its key erased, the known row reset, the statement
    // re-deposited with the filed levels.
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapOrdis2).lookup(parkPk) == 0);
    ASSERT_TRUE(((m).intKnownStatements).find(
        gl::StatementKey{ sId, gl::NameMap::MAIN_ID }) == nullptr);
    const auto mailRows = gl::decodeInternalMailStatements(
        ((m).sameIterationInternalMail), ((m).nameMap));
    ASSERT_EQ(mailRows.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(mailRows[0].first.original == "(or90[1,4,10,12])");
    ASSERT_TRUE(mailRows[0].first.validityName == "main");
    ASSERT_EQ(mailRows[0].second, (std::set<int>{ 2 }));

    ((m).admissionKeysOrdis2).clear();
    pages.seal();
    pages.freePages();
}

// Or-first order end-to-end: real deposit parks (dual filing), the drain
// wakes the filed head onto internal mail, and the re-deposit (the absorb's
// re-run, done directly here) opens via route (c), retaining the demand.
TEST(prover, ordis2_pair_or_first_park_wake_open) {
    for (bool contradiction : { false, true }) {

        gl::GlobalMemoryManager g;
        g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
        gl::LbArena lb(&g);
        gl::WorkInstruction wi(&lb);
        buildOrInstruction(wi, "(or94[u_4,u_5])",
                           { "(preorder94[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

        gl::tests::ProverFixture analyzer("Peano");
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder94"] =
            gl::LogicalEntity("existence",
                { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
                "(preorder94[u_1,u_2,u_4,u_5])", 4);
        analyzer.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory memory;
        ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
        ((memory).isActive) = true;
        ((memory).primedForContradiction) = contradiction;
        if (!contradiction) {
            ((memory).intToBeProved).assignSet(gl::packStatementKey(
                ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
                nullptr, 0);
        }
        gl::CollectedArena collected(&lb);
        gl::NewVarStore newVarMap(&lb);
        int seedLv[1] = { 0 };

        // 1. Or-first: the deposit parks (no route), dual-filed.
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or94[u_4,u_5])", 15), wi,
            memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
            /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
            seedLv, 1, /*allowOrProbe=*/true);
        int64_t filedPk = 0;
        ASSERT_TRUE(gl::lookupTemplateKey(((memory).templateInterner),
            ((memory).nameMap), "(preorder94[1,2,4,5])", "main", filedPk));
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).lookup(filedPk)
                    != 0);

        // 2. The demand fires later; its drain record wakes the filed head.
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto s = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(),
                                              static_cast<int32_t>(v.size()));
        };
        gl::Ordis2DemandRecord rec;
        rec.expression = s("(preorder94[1,2,4,5])");
        rec.validityName = s("main");
        rec.sourceImplId = ((memory).ruleInterner).encode("(>[]b5dummy(=[4,5]))");
        const int dl[1] = { 0 };
        rec.levels = gl::SealedSpan<int>::copyFrom(pages, dl, 1);
        ((memory).admissionKeysOrdis2).push_back(rec);
        analyzer.admissionMemory.drainAdmissionKeysOrdis2(memory);
        ((memory).admissionKeysOrdis2).clear();
        pages.seal();
        pages.freePages();

        // Wake evidence: ordis2 key erased, statement re-deposited on mail,
        // demand entry standing.
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).lookup(filedPk)
                    == 0);
        ASSERT_EQ(gl::decodeInternalMailStatements(
            ((memory).sameIterationInternalMail), ((memory).nameMap)).size(),
            static_cast<std::size_t>(1));

        // 3. The absorb re-runs the opener (done directly): route (c) hits the
        // standing demand -> OPEN, starter = the demand-matched leaf, demand
        // retained for other eligible sources.
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or94[u_4,u_5])", 15), wi,
            memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
            /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
            seedLv, 1, /*allowOrProbe=*/true);
        const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
            ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
            ((memory).lbStateInterner).encode(gl::StrSpan("(or94[4,5])", 11)));
        ASSERT_TRUE(((memory).orDisjunctCount).lookup(cohortId) != 0);
        {
            const int32_t* starter = ((memory).orStarterPick).find(cohortId);
            ASSERT_TRUE(starter != nullptr);
            ASSERT_TRUE(((memory).lbStateInterner).decode(*starter)
                        == std::string("((preorder94[1,2,4,5]))"));
        }
        ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(filedPk)
                    != 0);
        analyzer.caseProcessor.drainPendingOrReleases(memory);
        const int32_t pending = ((memory).orPendingBranches).lookup(cohortId);
        ASSERT_TRUE(pending != 0);
        ASSERT_EQ(((memory).orPendingBranches).runLen(pending), 1);
    }
}

// ---------------------------------------------------------------------------
// K6 — the install route (D-267).
// ---------------------------------------------------------------------------

// ordis2DemandSlotQualifies — the sharpened matrix: subset over non-anchor
// others (an anchor-slot argument and a `u_` fixed name count as bound),
// key-language filters via ordis2KeyEligible; anchors never qualify,
// arguments bound by the anchor alone reject (the A14 shape mints no demand —
// the maintainer's 2026-08-10 filter decision).
TEST(ordis2, slot_qualification_matrix) {
    gl::tests::ProverFixture ea("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
            "(zzcomp[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzthree"] =
        gl::LogicalEntity("existence", { "(in[w1,u_1])" },
            "(zzthree[u_1,u_2,u_3])", 3);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    const std::string anchor = "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])";
    const std::string b1 = "(in3[u_1,u_4,u_10,u_5])";
    const std::string b2 = "(in3[u_12,u_9,u_11,u_5])";
    const std::string b3 = "(in2[u_10,u_12,u_5])";
    const std::string slotOk = "(zzcomp[u_1,u_4,u_10,u_12])";

    {   // Qualifies: all four args bound by the non-anchor binders, and
        // the rule reaches kOrdis2DemandMinPremises non-anchor premises
        // (slot included).
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(slotOk) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 4));
        // The anchor premise itself never qualifies.
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 0));
        // An atomic function-application premise (in3) never qualifies,
        // even at arity 4.
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 1));
    }
    {   // Below kOrdis2DemandMinPremises non-anchor premises (the former
        // 3-premise shape): rejected — only premise-rich rules mint
        // demand (maintainer-set minimum, 2026-08-10).
        const gl::StrSpan key[4] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(slotOk) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 4, 3));
    }
    {   // Polarity-transparent: the NEGATED compound qualifies on its core.
        const std::string slotNeg = "!(zzcomp[u_1,u_4,u_10,u_12])";
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(slotNeg) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 4));
    }
    {   // Arity below kOrdis2DemandMinArity: rejected.
        const std::string slot3 = "(zzthree[u_1,u_4,u_10])";
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(slot3) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 4));
    }
    {   // An anchor-slot argument is ground by construction and counts as
        // bound (D-287): u_6 appears nowhere non-anchor, but u_10 does, so
        // the slot qualifies. This is B9's `1 <= d` shape, whose numeral 1
        // is an anchor slot.
        const std::string slotAnch = "(zzcomp[u_1,u_4,u_10,u_6])";
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(slotAnch) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 4));
    }
    {   // Every argument an anchor slot, none substantive: still rejected
        // (the A14 shape) — a slot the anchor alone binds mints no demand.
        // u_2 / u_3 / u_6 are the fixture's anchor-only slots (u_1, u_4,
        // u_5 all appear in the non-anchor binders).
        const std::string slotAllAnch = "(zzcomp[u_2,u_3,u_6,u_2])";
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(slotAllAnch) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 5, 4));
    }
    {   // A rule from a definition's body: no anchor premise, the slot holds
        // fixed names of the block (u_4, u_10) that no other premise names
        // and one variable (1) that the other premises bind. The fixed names
        // are ground by construction, so the slot qualifies.
        const std::string v1 = "(in2[1,2,u_13])";
        const std::string v2 = "(in2[1,3,u_14])";
        const std::string v3 = "(in[1,u_1])";
        const std::string slotBody = "(zzcomp[u_1,u_4,u_10,1])";
        const gl::StrSpan key[4] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                     gl::StrSpan(v3), gl::StrSpan(slotBody) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 4, 3));
        // With a second variable that no other premise binds it does not.
        const std::string slotOpen = "(zzcomp[u_1,u_4,9,1])";
        const gl::StrSpan openKey[4] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                         gl::StrSpan(v3), gl::StrSpan(slotOpen) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(openKey, 4, 3));
        // Three premises: below the floor.
        const gl::StrSpan shortKey[3] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                          gl::StrSpan(slotBody) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(shortKey, 3, 2));
        // The route is polarity-transparent for such a slot too.
        const std::string slotBodyNeg = "!(zzcomp[u_1,u_4,u_10,1])";
        const gl::StrSpan negKey[4] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                        gl::StrSpan(v3), gl::StrSpan(slotBodyNeg) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(negKey, 4, 3));
        // A slot of fixed names only, one of them (u_1) named by another
        // premise: every argument is ground and one is bound substantively,
        // so the slot qualifies and asks for a ground fact.
        const std::string slotGround = "(zzcomp[u_1,u_4,u_10,u_9])";
        const gl::StrSpan groundKey[4] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                           gl::StrSpan(v3), gl::StrSpan(slotGround) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(groundKey, 4, 3));
        // Fixed names that no premise of the rule names, and nothing else:
        // no argument is bound substantively.
        const std::string slotLoose = "(zzcomp[u_4,u_9,u_10,u_4])";
        const gl::StrSpan looseKey[4] = { gl::StrSpan(v1), gl::StrSpan(v2),
                                          gl::StrSpan(v3), gl::StrSpan(slotLoose) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(looseKey, 4, 3));
    }
    {   // The anchor case with rule variables (D-287): an argument that only
        // the anchor premise names counts as bound beside substantive ones;
        // a slot the anchor alone binds does not qualify; a variable that no
        // premise names leaves the slot open.
        const std::string anchorBare = "(AnchorPeano[1,2,3,4,5,6])";
        const std::string c1 = "(in3[1,4,10,5])";
        const std::string c2 = "(in3[12,9,11,5])";
        const std::string c3 = "(in2[10,12,5])";
        const std::string slotAnchorArg = "(zzcomp[1,4,10,6])";
        const std::string slotAnchorOnly = "(zzcomp[2,3,6,2])";
        const std::string slotOpenArg = "(zzcomp[1,4,10,77])";
        const gl::StrSpan keyA[5] = { gl::StrSpan(anchorBare), gl::StrSpan(c1), gl::StrSpan(c2),
                                      gl::StrSpan(c3), gl::StrSpan(slotAnchorArg) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(keyA, 5, 4));
        const gl::StrSpan keyB[5] = { gl::StrSpan(anchorBare), gl::StrSpan(c1), gl::StrSpan(c2),
                                      gl::StrSpan(c3), gl::StrSpan(slotAnchorOnly) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(keyB, 5, 4));
        const gl::StrSpan keyC[5] = { gl::StrSpan(anchorBare), gl::StrSpan(c1), gl::StrSpan(c2),
                                      gl::StrSpan(c3), gl::StrSpan(slotOpenArg) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(keyC, 5, 4));
    }
}

// The justification-split minimum-premise floor: an integration-justified
// rule qualifies only at kOrdis2DemandMinPremisesIntegration (= 6)
// non-anchor premises — the D1 closure rule (three typings + two matched
// conjuncts + the one missing ground compound premise) — a floor ABOVE the
// general one (= 4), so a five-non-anchor key qualifies as a general rule
// but not as an integration rule; below both floors both are refused.
// Every other gate (key language, subset, substantive binder) is shared
// and pinned by slot_qualification_matrix above.
TEST(ordis2, integration_floor_qualifies_six_premise_rule) {
    gl::tests::ProverFixture ea("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
            "(zzcomp[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    const std::string anchor = "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])";
    const std::string b1 = "(in3[u_1,u_4,u_10,u_5])";
    const std::string b2 = "(in3[u_12,u_9,u_11,u_5])";
    const std::string b3 = "(in3[u_13,u_9,u_11,u_5])";
    const std::string b4 = "(in3[u_14,u_9,u_11,u_5])";
    const std::string b5 = "(in3[u_15,u_9,u_11,u_5])";
    const std::string slotOk = "(zzcomp[u_1,u_4,u_10,u_12])";

    {   // Six non-anchor premises (five binders + slot): both floors admit.
        const gl::StrSpan key[7] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(b4), gl::StrSpan(b5),
                                     gl::StrSpan(slotOk) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 7, 6,
            /*integrationJustified=*/true));
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 7, 6,
            /*integrationJustified=*/false));
    }
    {   // Five non-anchor premises: the general floor admits, the
        // integration floor refuses.
        const gl::StrSpan key[6] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(b3),
                                     gl::StrSpan(b4), gl::StrSpan(slotOk) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 6, 5,
            /*integrationJustified=*/true));
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 6, 5,
            /*integrationJustified=*/false));
    }
    {   // Three non-anchor premises (two binders + slot): below both floors.
        const gl::StrSpan key[4] = { gl::StrSpan(anchor), gl::StrSpan(b1),
                                     gl::StrSpan(b2), gl::StrSpan(slotOk) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 4, 3,
            /*integrationJustified=*/true));
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 4, 3,
            /*integrationJustified=*/false));
    }
}

// A 2-premise existence integration rule `(in[m, u_1]) (compound[u_..., m])`
// qualifies on its positive compound slot under `integrationJustified = true`,
// so a goal like `hasMinimum` demands its missing witness compound (e.g.
// `minimum`) once `in[a, N]` binds `m`.
TEST(ordis2, integration_two_premise_existence_witness_rule_qualifies) {
    gl::tests::ProverFixture ea("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
            "(zzcomp[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    const std::string inPrem = "(in[m,u_1])";
    const std::string slotOk = "(zzcomp[u_1,u_4,u_9,m])";
    {
        const gl::StrSpan key[2] = { gl::StrSpan(inPrem), gl::StrSpan(slotOk) };
        ASSERT_TRUE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 2, 1, /*integrationJustified=*/true));
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 2, 1, /*integrationJustified=*/false));
    }
    {   // Negated slot is refused.
        const std::string negSlot = "!(zzcomp[u_1,u_4,u_9,m])";
        const gl::StrSpan key[2] = { gl::StrSpan(inPrem), gl::StrSpan(negSlot) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 2, 1, /*integrationJustified=*/true));
    }
    {   // Extra unbound variable in compound is refused.
        const std::string unboundSlot = "(zzcomp[u_1,u_4,k,m])";
        const gl::StrSpan key[2] = { gl::StrSpan(inPrem), gl::StrSpan(unboundSlot) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 2, 1, /*integrationJustified=*/true));
    }
    {   // Other premise not `(in[w, u_...])` is refused.
        const std::string eqPrem = "(=[m,u_1])";
        const gl::StrSpan key[2] = { gl::StrSpan(eqPrem), gl::StrSpan(slotOk) };
        ASSERT_FALSE(ea.admissionPolicy.ordis2DemandSlotQualifies(key, 2, 1, /*integrationJustified=*/true));
    }
}

// The integration floor end-to-end through makeNormalizedKeysForAdmission:
// a five-non-anchor-premise key installs a tagged demand variant as a
// general rule but NOT as an integration-justified one (floor 6 > 4); a
// six-non-anchor key installs on both routes, and the integration-justified
// variant carries justification `integration` on its join record (the purity
// exemption's carrier, D-357). The
// regular/ordis routes stay off exactly as in
// install_route_installs_verbatim_tagged_variant.
TEST(ordis2, install_route_integration_floor_gates_demand_variant) {
    const std::string anchor = "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])";
    const std::vector<std::string> binders = {
        "(in3[u_1,u_4,u_10,u_5])", "(in3[u_12,u_9,u_11,u_5])",
        "(in3[u_13,u_9,u_11,u_5])", "(in3[u_14,u_9,u_11,u_5])",
        "(in3[u_15,u_9,u_11,u_5])" };
    const std::string slot = "(zzcomp[u_1,u_4,u_10,u_12])";

    const auto countDemand = [&](int binderN, bool integrationJustified,
                                 int& integrationTagged) -> int {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.minLenLongKey = 100;
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
            gl::LogicalEntity("existence",
                { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
                "(zzcomp[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory m;
        if (((m).nameMap).encode("main") != gl::NameMap::MAIN_ID) return -1;
        std::vector<std::string> key = { anchor };
        for (int i = 0; i < binderN; ++i) key.push_back(binders[i]);
        key.push_back(slot);
        std::vector<gl::StrSpan> keySpans;
        for (const auto& ks : key) keySpans.emplace_back(ks);
        ea.admissionMarkers.makeNormalizedKeysForAdmission(keySpans.data(), static_cast<int32_t>(keySpans.size()), m.joinRules, gl::JoinRuleStore::kPoolAll, ((m).nameMap),
            ((m).ruleInterner), gl::StrSpan("(=[u_10,u_12])"), /*minNumOperatorsKey=*/100,
            gl::StrSpan("(>[9]dummyImpl(=[9,9]))"), gl::StrSpan("main"), 0,
            gl::RuleIndexOp{}, nullptr, integrationJustified);
        int found = 0;
        integrationTagged = 0;
        const gl::JoinRuleStore& store = (m).joinRules;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            const std::vector<char> bytes = joinRuleData(store, r);
            const gl::LmvBlobView lmv(bytes.data(), r.dataLength);
            if (!lmv.ordis2Demand()) continue;
            ++found;
            if (lmv.justification() == gl::RuleJustification::integration)
                ++integrationTagged;
        }
        return found;
    };

    int tagged = 0;
    // Five non-anchor premises: general installs, integration refuses.
    ASSERT_TRUE(countDemand(4, /*integrationJustified=*/false, tagged) >= 1);
    ASSERT_EQ(tagged, 0);
    ASSERT_EQ(countDemand(4, /*integrationJustified=*/true, tagged), 0);
    // Six non-anchor premises: both install; only the integration-justified
    // install stamps `integration` on every demand record.
    const int generalSix = countDemand(5, /*integrationJustified=*/false, tagged);
    ASSERT_TRUE(generalSix >= 1);
    ASSERT_EQ(tagged, 0);
    const int integrationSix = countDemand(5, /*integrationJustified=*/true, tagged);
    ASSERT_TRUE(integrationSix >= 1);
    ASSERT_EQ(tagged, integrationSix);
}

// The ordis2-demand install route end-to-end: a B5-shaped rule installs a
// marker-style variant whose join record carries ordis2Demand and whose
// VALUE is the slot verbatim. The regular/ordis routes stay off (head is
// an equality; minNumOperatorsKey set out of reach).
TEST(ordis2, install_route_installs_verbatim_tagged_variant) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.minLenLongKey = 100;
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
            "(zzcomp[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    // Deliberately NO operators.insert: the demand pass never consults
    // `operators` (the eligibility contract, pinned by
    // ordis2.key_eligible_matrix), and with zzcomp outside `operators`
    // the post-demand fall-through fails both regular and ordis routes
    // and returns before their core-config loops can see the synthetic
    // operator.

    gl::Memory m;
    ASSERT_EQ(((m).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    // Four non-anchor premises reach kOrdis2DemandMinPremises. The anchor is
    // excluded from that eligibility count but retained in the installed
    // derivative key. The raised long-key threshold keeps this synthetic
    // operator outside the unrelated regular route.
    const std::vector<std::string> key = {
        "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])",
        "(in3[u_1,u_4,u_10,u_5])",
        "(in3[u_12,u_9,u_11,u_5])",
        "(in2[u_10,u_12,u_5])",
        "(zzcomp[u_1,u_4,u_10,u_12])" };
    std::vector<gl::StrSpan> keySpans;
    for (const auto& ks : key) keySpans.emplace_back(ks);
    ea.admissionMarkers.makeNormalizedKeysForAdmission(keySpans.data(), static_cast<int32_t>(keySpans.size()), m.joinRules, gl::JoinRuleStore::kPoolAll, ((m).nameMap),
        ((m).ruleInterner), gl::StrSpan("(=[u_10,u_12])"), /*minNumOperatorsKey=*/100,
        gl::StrSpan("(>[9]dummyImpl(=[9,9]))"), gl::StrSpan("main"), 0);

    int found = 0;
    const gl::JoinRuleStore& store = (m).joinRules;
    for (int32_t i = 0; i < store.rules.size(); ++i) {
        const gl::JoinRuleRecord r = store.rules[i];
        const std::vector<char> bytes = joinRuleData(store, r);
        const gl::LmvBlobView lmv(bytes.data(), r.dataLength);
        if (!lmv.ordis2Demand()) continue;
        ++found;
        ASSERT_EQ(static_cast<int32_t>(r.premiseCount), 4);
        bool hasAnchor = false;
        for (int32_t k = 0; k < lmv.keyIdCount(); ++k) {
            const std::string keyElem = ((m).ruleInterner).decode(lmv.keyIdAt(k));
            if (keyElem.rfind("(Anchor", 0) == 0) hasAnchor = true;
        }
        ASSERT_TRUE(hasAnchor);
        // OWN kind — neither head nor marker (no marker anywhere in
        // the ordis2 machinery, maintainer decision 2026-08-10).
        ASSERT_FALSE(lmv.isMarker());
        // VERBATIM value: all args here are unchangeable u_ tokens, so
        // the normalized-variable decimal rename has nothing to touch —
        // the stored value is the slot byte-for-byte (no marker token).
        // At fire the u_-strip grounds them to the literally-matched
        // bytes, exactly as marker values ground today.
        const std::string val = ((m).ruleInterner).decode(lmv.valueId());
        ASSERT_TRUE(val == "(zzcomp[u_1,u_4,u_10,u_12])");
    }
    ASSERT_TRUE(found >= 1);
}

// No goals, no or branches: an LB with an empty goal registry neither opens
// nor parks a cohort even under route (b); seeding a goal re-enables the open.
TEST(prover, ordis_no_goals_neither_opens_nor_parks) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or98[u_4,u_5])",
                       { "(existence3[u_1,u_4,u_3])", "(=[u_4,u_5])" });
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    int seedLv[1] = { 0 };
    const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
        ((memory).lbStateInterner).encode(gl::StrSpan("(or98[4,5])", 11)));

    // Empty goal registry, route (b) on, real deposit: neither open nor park.
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or98[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/true,
        seedLv, 1, /*allowOrProbe=*/true);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(cohortId) == 0);
    ASSERT_TRUE(((memory).orPendingBranches).lookup(cohortId) == 0);
    ASSERT_EQ(((memory).pendingOrReleases).count(), 0);
    ASSERT_EQ(((((memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
    ASSERT_EQ(gl::decodeInternalMailStatements(
        ((memory).sameIterationInternalMail), ((memory).nameMap)).size(),
        static_cast<std::size_t>(0));

    // Seed a goal: the same deposit opens the cohort.
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or98[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/true,
        seedLv, 1, /*allowOrProbe=*/true);
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(cohortId) != 0);
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) != 0);
}

TEST(prover, refused_ancestor_known_deposit_still_stages_or_release) {
    // I-174 companion of the ancestor-known dedup: a branch deposit whose
    // expression matches an open parent-chain goal is REFUSED (the text is
    // already known at main), but the sequenced-release resolution signal
    // must survive — the branch still derived the expression, and without
    // the refusal-side probe the cohort would never release its next
    // pending branch.
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    const gl::NameId branchVid = ((memory).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or98[4,5])_((in2[4,7,3]))");
    const std::string branch = ((memory).nameMap).decode(branchVid);

    // Cohort with a queued pending branch (sequenced release live).
    const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
        ((memory).lbStateInterner).encode(gl::StrSpan("(or98[4,5])", 11)));
    ((memory).orPendingBranches).insertSorted(cohortId,
        ((memory).lbStateInterner).encode(gl::StrSpan("((in3[7,8,9,4]))", 16)),
        gl::DecodedIdLess{ &((memory).lbStateInterner) });

    // An open goal at main; the same expression is already KNOWN at main,
    // so the branch deposit below is ancestor-known.
    const std::string goal = "(in[7,N])";
    const gl::NameId goalId = ((memory).nameMap).encode(goal);
    const int lv[1] = { 0 };
    ((memory).intToBeProved).assignSetRange(
        gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), lv, lv + 1);
    gl::upsertStatementKey(((memory).intKnownStatements),
        gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), /*local=*/true);
    ((memory).intStatementLevelsMap).assignSetRange(
        gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), lv, lv + 1);

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const gl::TransientOrigin noOrigin{};
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) == 0);

    analyzer.statementMemory.addStatement(gl::StrSpan(goal), memory, true, lv, 1, noOrigin,
                          gl::StrSpan(branch), out);

    // Refused: no branch row, no out-param row...
    ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),
        ((memory).nameMap), gl::StrSpan(goal), gl::StrSpan(branch)) == 0);
    ASSERT_EQ(out.size(), 0);
    // ...but the sequenced-release resolution signal survived.
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) != 0);
}

// WitnessMetaStore records witness -> (spawning compact, enclosing witness)
// in mint order; selectRelayWitnesses marks the HIGHEST uncovered existence
// groups (D-284): an uncovered group nested inside another
// uncovered group is NOT selected, the top compound has no parent, and a
// covered group is never selected.
TEST(prover, relay_selection_marks_highest_uncovered_group) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);

    gl::WitnessMetaStore meta(lb);
    meta.append(gl::TemporaryWitnessKind::Algebra, 0, 0, 0,
        gl::StrSpan("(existenceA[x])", 15));
    meta.append(gl::TemporaryWitnessKind::Integration, 0, 0, 1,
        gl::StrSpan("(existenceA[x])", 15));
    meta.append(gl::TemporaryWitnessKind::Algebra, 0, 1, 2,
        gl::StrSpan("(existenceC[y])", 15));
    meta.append(gl::TemporaryWitnessKind::Integration, 0, 1, 3,
        gl::StrSpan("(existenceC[y])", 15));
    meta.closeSubtree(4);
    ASSERT_EQ(meta.slot(4).subtreeEnd, 5);
    ASSERT_EQ(meta.count(), 4);
    ASSERT_EQ(meta.lookup(meta.witnessAt(1)), 2);
    ASSERT_TRUE(gl::equalSpans(meta.instanceAt(2), gl::StrSpan("(existenceC[y])", 15)));
    ASSERT_TRUE(meta.parentAt(0).empty());
    ASSERT_TRUE(gl::equalSpans(meta.parentAt(3), meta.token(1)));

    // Groups: w0/w1 share sig 1 (A), w2/w3 share sig 2 (C); w2/w3's parent is
    // witness 0 (A's it_ witness).
    const int32_t sig[4] = { 1, 1, 2, 2 };
    const int32_t par[4] = { -1, -1, 0, 0 };
    bool relay[4];

    // A covered, C uncovered: relay C alone.
    int32_t n = gl::tests::EqualityPropagationFixture::selectRelayWitnesses(sig, par, 4,
        [](int32_t s) { return s == 1; }, relay);
    ASSERT_EQ(n, 2);
    ASSERT_TRUE(!relay[0] && !relay[1] && relay[2] && relay[3]);

    // Both uncovered: relay A alone (C rides inside it).
    n = gl::tests::EqualityPropagationFixture::selectRelayWitnesses(sig, par, 4,
        [](int32_t) { return false; }, relay);
    ASSERT_EQ(n, 2);
    ASSERT_TRUE(relay[0] && relay[1] && !relay[2] && !relay[3]);

    // All covered: nothing to relay.
    n = gl::tests::EqualityPropagationFixture::selectRelayWitnesses(sig, par, 4,
        [](int32_t) { return true; }, relay);
    ASSERT_EQ(n, 0);
    ASSERT_TRUE(!relay[0] && !relay[1] && !relay[2] && !relay[3]);
}

// Memory::stagePendingRelay / erasePendingRelay: fresh stage records stamp +
// level run; restage min-merges the stamp (with -1 losing to any real
// generation) and keeps the first-seen level run; erase drops both sides.
TEST(prover, pending_relay_stage_merge_erase) {
    gl::Memory memory;
    const gl::NameId id =
        ((memory).nameMap).encode("(existence1[1,int_0_lev_1_1,int_0_lev_2_1,4])");
    const int lv[2] = { 1, 2 };
    memory.stagePendingRelay(id, 5, lv, 2);
    memory.stagePendingRelay(id, 3, nullptr, 0);   // min-merge; levels kept
    memory.stagePendingRelay(id, -1, nullptr, 0);  // none loses to real
    ASSERT_EQ(((memory).pendingRelayIter).count(), 1);
    const int32_t vid = ((memory).pendingRelayIter).lookup(static_cast<int32_t>(id));
    ASSERT_TRUE(vid != 0);
    ASSERT_EQ(((memory).pendingRelayIter).valueAt(vid), 3);
    const int32_t lvId =
        ((memory).pendingRelayLevels).lookup(static_cast<int32_t>(id));
    ASSERT_TRUE(lvId != 0);
    ASSERT_EQ(((memory).pendingRelayLevels).runLen(lvId), 2);
    ASSERT_EQ(((memory).pendingRelayLevels).valueAt(lvId, 0), 1);
    ASSERT_EQ(((memory).pendingRelayLevels).valueAt(lvId, 1), 2);
    memory.erasePendingRelay(id);
    ASSERT_EQ(((memory).pendingRelayIter).count(), 0);
    ASSERT_TRUE(((memory).pendingRelayLevels).lookup(static_cast<int32_t>(id)) == 0);
}

// Unconditional-ordis staging (D-528): a restage
// keeps one entry, erasing an OR that is not staged is a no-op, erasing the
// staged OR empties the set.
TEST(prover, pending_unconditional_ordis_stage_erase) {
    gl::Memory memory;
    const gl::NameId id = ((memory).nameMap).encode("(or8[1,4,5,6,9,x,10,y])");
    const gl::NameId other = ((memory).nameMap).encode("(in[x,1])");
    memory.stageUnconditionalOrdis(id);
    memory.stageUnconditionalOrdis(id);
    ASSERT_EQ(((memory).lbMemory.pendingUnconditionalOrdis).count(), 1);
    ASSERT_TRUE(((memory).lbMemory.pendingUnconditionalOrdis).lookup(id) != 0);
    memory.eraseUnconditionalOrdis(other);
    ASSERT_EQ(((memory).lbMemory.pendingUnconditionalOrdis).count(), 1);
    memory.eraseUnconditionalOrdis(id);
    ASSERT_TRUE(((memory).lbMemory.pendingUnconditionalOrdis).empty());
}

// copyOriginRowsToMailOut mirrors one expression's cold origin rows into the
// outgoing mailbox (the extracted per-key half of the fillMailOut origin
// mirror): rows land under the same key with tag + dependencies preserved; a
// key without rows is a defined no-op.
TEST(prover, copy_origin_rows_to_mail_out) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);

    const gl::StrSpan key("(in3[2,3,5,4])", 14);
    const gl::StrSpan dep("(in3[3,2,5,4])", 14);
    gl::OriginDep deps[1] = { { dep, gl::StrSpan("main", 4) } };
    gl::addOriginEncoded(((memory).exprOriginMap), ((memory).originInterner),
        key, gl::StrSpan("main", 4), gl::OriginTag::expansion, deps, 1, 8);

    analyzer.proofHistory.copyOriginRowsToMailOut(memory, key, gl::StrSpan("main", 4), 8);
    const gl::Mail m =
        gl::routingMailOutToHeap(((memory).mailOut), ((memory).mailOutInterner));
    const gl::ExpressionWithValidity k("(in3[2,3,5,4])", "main");
    ASSERT_EQ(((m).exprOriginMap).at(k).size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(((m).exprOriginMap).at(k)[0].first == "expansion");
    ASSERT_EQ(((m).exprOriginMap).at(k)[0].second.size(),
              static_cast<std::size_t>(1));
    ASSERT_TRUE(((m).exprOriginMap).at(k)[0].second[0].original
                == "(in3[3,2,5,4])");

    // Absent key: defined no-op (statements channel untouched either way).
    analyzer.proofHistory.copyOriginRowsToMailOut(memory, gl::StrSpan("(in[9,1])", 10),
        gl::StrSpan("main", 4), 8);
    ASSERT_TRUE(((memory).mailOut).statementsEmpty());
}

// Status-5 door (the flag-5 relay receiver half): a positive existence
// compact deposited at status 5 DOES disintegrate (the status-3 rule-carrier
// gate does not apply). An undemanded source allocates no permanent witness;
// later demand replays it through ordinary absorption while the CARRIER
// registers as a NON-local row (absent from the local delta, so it can never
// be re-forwarded); no relay is re-staged from a mailed carrier (no cascade).
TEST(prover, status5_relay_arrival_disintegrates_at_receiver) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence97"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
            "(existence97[u_1,u_2,u_3])", 3);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    // A receiving LB sits at a positive tree level (the root sentinel's -1
    // would put a '-' into the minted int_lev name, outside the recognized
    // witness pattern — production relay arrivals never land at the root).
    gl::Memory memory;
    ((memory).level) = 3;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);

    const std::string compact = "(existence97[1,2,3])";
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{
        true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const int startIntBefore = ((memory).startInt);
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(compact), memory, -1, 5, lv, 1,
        origin, -1, -1, gl::StrSpan("main", 4), false);

    // Carrier registered...
    ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),
        ((memory).nameMap), gl::StrSpan(compact), gl::StrSpan("main", 4)) != 0);
    // ...but NON-local: no local-delta row for it.
    const gl::NameId compactId = ((memory).nameMap).encode(compact);
    bool inDelta = false;
    for (int32_t i = 0; i < ((memory).intLocalEncodedStatementsDelta).size(); ++i)
        if (((memory).intLocalEncodedStatementsDelta)[i].originalId == compactId)
            inDelta = true;
    ASSERT_TRUE(!inDelta);

    // An undemanded source allocates no permanent witness.
    ASSERT_EQ(((memory).startInt), startIntBefore);
    ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapIntegration).count() >= 1);
    ASSERT_EQ(((memory).pendingRelayIter).count(), 0);

    const std::string marked = "(in2[2,marker,3])";
    const int64_t demand = gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap),
        marked, std::string("main"));
    ((((memory).overallHashMemory)).admissionSetIntegration).mint(demand);
    ea.rejectedSourceReplay.revisitRejectedIntegration2(gl::StrSpan(marked), memory, gl::StrSpan("main",4));
    ASSERT_EQ(((memory).startInt), startIntBefore);
    ea.logicBlockOperations.standardProcessing(memory, nullptr, ((memory).sameIterationInternalMail),
        ((memory).nextIterationInternalMail), -1);
    ASSERT_EQ(((memory).startInt), startIntBefore + 1);
    const auto* carrier = gl::lookupStatementFlags(((memory).intKnownStatements),
        ((memory).nameMap), gl::StrSpan(compact), gl::StrSpan("main",4));
    ASSERT_TRUE(carrier != nullptr && !carrier->local);
    ASSERT_EQ(((memory).pendingRelayIter).count(), 0);
}

// "Really missing" gate at branch creation
// (D-358): a standing demand whose leaf is
// ALREADY KNOWN at the deposit scope (or an ancestor) is a satisfied demand —
// route (c) opens nothing and the stale demand entry is consumed by the probe.
// The or itself holds through that leaf, so it is not parked either
// (D-438).
TEST(prover, ordis2_route_c_skips_known_leaf_and_consumes_stale_demand) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or95[u_4,u_5])",
                       { "(preorder95[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder95"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder95[u_1,u_2,u_4,u_5])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    int seedLv[1] = { 0 };

    // A pending goal keeps OR parking enabled under the goal-presence contract.
    ((memory).intToBeProved).assignSet(gl::packStatementKey(
        ((memory).nameMap).encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID),
        nullptr, 0);

    // A standing demand for the eligible disjunct ...
    const int64_t demandPk = gl::mintTemplateKey(((memory).templateInterner),
        ((memory).nameMap), "(preorder95[1,2,4,5])", "main");
    const int32_t srcImpl = ((memory).ruleInterner).encode("(>[]dummy(d[1]))");
    const int dlv[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(
        ((((memory).overallHashMemory)).admissionMapOrdis2), demandPk, srcImpl,
        dlv, 1, ((memory).ruleInterner), tArena);
    // ... whose text is ALREADY KNOWN at main.
    ((memory).intKnownStatements).insert(
        gl::StatementKey{ ((memory).nameMap).encode("(preorder95[1,2,4,5])"),
                          gl::NameMap::MAIN_ID },
        gl::StatementFlags{ true, false });

    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or95[u_4,u_5])", 15), wi,
        memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false,
        seedLv, 1, /*allowOrProbe=*/true);

    // No cohort opened on the satisfied demand ...
    const int32_t cohortId = gl::mintOrCohortId(((memory).lbStateInterner),
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4)),
        ((memory).lbStateInterner).encode(gl::StrSpan("(or95[4,5])", 11)));
    ASSERT_TRUE(((memory).orDisjunctCount).lookup(cohortId) == 0);
    ASSERT_TRUE(((memory).pendingOrReleases).lookup(cohortId) == 0);
    // ... the satisfied or is not parked ...
    ASSERT_EQ(((((memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
    // ... and the stale demand entry was consumed.
    ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demandPk)
                == 0);
}

// After one opening, only a fact at the demand scope or an ancestor can
// satisfy the shared demand. A sibling's assumed fact cannot consume it.
TEST(prover, ordis2_retained_demand_cleanup_respects_fact_scope) {
    for (int knownScope = 0; knownScope < 3; ++knownScope) {
        gl::GlobalMemoryManager g;
        g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
        gl::LbArena lb(&g);
        gl::WorkInstruction first(&lb), second(&lb);
        buildOrInstruction(first, "(or95[u_4,u_5])",
            { "(preorder95[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });
        buildOrInstruction(second, "(or96[u_4,u_5])",
            { "(preorder95[u_1,u_2,u_4,u_5])", "!(=[u_4,u_5])" });
        gl::tests::ProverFixture analyzer("Peano");
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder95"] = gl::LogicalEntity(
            "existence", { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder95[u_1,u_2,u_4,u_5])", 4);
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
        gl::Memory memory;
        ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
        const gl::NameId target = ((memory).nameMap).encodePush(
            gl::NameMap::MAIN_ID, "demand_target");
        const gl::NameId sibling = ((memory).nameMap).encodePush(
            gl::NameMap::MAIN_ID, "demand_sibling");
        const std::string validity = ((memory).nameMap).decode(target);
        ((memory).intToBeProved).assignSet(gl::packStatementKey(
            ((memory).nameMap).encode("(freeze_goal[1])"), target), nullptr, 0);
        auto& arena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        const int64_t demand = gl::mintTemplateKey(((memory).templateInterner),
            ((memory).nameMap), "(preorder95[1,2,4,5])", validity);
        const int32_t source = ((memory).ruleInterner).encode("(>[]dummy(d[1]))");
        const int levels[] = { 0 };
        gl::insertAdmissionOrdis2IdsBlob(((((memory).overallHashMemory)).admissionMapOrdis2),
            demand, source, levels, 1, ((memory).ruleInterner), arena);
        gl::CollectedArena collected(&lb);
        gl::NewVarStore newVarMap(&lb);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or95[u_4,u_5])", 15), first,
            memory, 0, collected, newVarMap, gl::StrSpan(validity),
            true, false, levels, 1, true);
        ASSERT_EQ(((memory).orDisjunctCount).count(), 1);
        ASSERT_TRUE(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demand) != 0);

        const gl::NameId factScope = knownScope == 0 ? target
            : knownScope == 1 ? gl::NameMap::MAIN_ID : sibling;
        const auto fact = gl::packStatementKey(
            ((memory).nameMap).encode("(preorder95[1,2,4,5])"), factScope);
        gl::upsertStatementKey(((memory).intKnownStatements), fact, true);
        ((memory).intStatementLevelsMap).assignSet(fact, levels, 1);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor, gl::StrSpan("(or96[u_4,u_5])", 15), second,
            memory, 0, collected, newVarMap, gl::StrSpan(validity),
            true, false, levels, 1, true);
        const bool stillMissing = knownScope == 2;
        ASSERT_EQ(((((memory).overallHashMemory)).admissionMapOrdis2).lookup(demand) != 0,
            stillMissing);
        ASSERT_EQ(((memory).orDisjunctCount).count(), stillMissing ? 2 : 1);
    }
}

namespace {
    gl::StrSpan orSpan(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }
} // namespace

// The or-uniqueness gate's three primitives (record -> probe -> clear):
// the probe matches the recorded text byte-equal and as a same-operator
// equi variant under the door's own canonicalization walk
// (canonicalFormAtScope — the gate is exactly door-consistent, neither
// wider nor narrower), refuses different args, different operators, and
// the digit-prefix near-miss "(or9[" vs "(or98["; the clear is
// idempotent (several park keys of one or each wake once).
TEST(prover, or_unique_ledger_record_probe_clear) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((memory).nameMap));
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);

    const gl::NameId recId = ((memory).nameMap).encode("(or98[b,7])");
    analyzer.caseLedger.recordProcessedOr(memory, recId, gl::NameMap::MAIN_ID);

    // Byte-equal recorded text.
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[b,7])"), orSpan("main")));
    // Equi variant: the recorded spelling canonicalizes (b -> a) to the
    // probe text.
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    // Different argument / different operator / digit-prefix near-miss.
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,8])"), orSpan("main")));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or99[a,7])"), orSpan("main")));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or9[a,7])"), orSpan("main")));
    // A scope with no ledger row is a defined miss.
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("elsewhere")));

    // Clear: the row leaves; a second clear is the defined no-op.
    analyzer.caseLedger.clearProcessedOr(memory, recId, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    analyzer.caseLedger.clearProcessedOr(memory, recId, gl::NameMap::MAIN_ID);
}

// I-219's ledger rows are (canonical id, original id) pairs: a probe is an
// exact id test on either half, and the class-change seam
// (recanonicalizeProcessedOrLedger) is what keeps the canonical half current
// — a class formed AFTER the record is invisible until the seam runs.
TEST(prover, or_unique_ledger_recanonicalizes_on_class_change) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);

    const gl::NameId recId = ((memory).nameMap).encode("(or98[b,7])");
    analyzer.caseLedger.recordProcessedOr(memory, recId, gl::NameMap::MAIN_ID);   // no classes yet
    {
        const int32_t row = ((memory).processedOrLedger).lookup(gl::NameMap::MAIN_ID);
        ASSERT_NE(row, 0);
        ASSERT_EQ(((memory).processedOrLedger).runLen(row), 1);
        const int64_t v = ((memory).processedOrLedger).valueAt(row, 0);
        ASSERT_EQ(gl::CaseLedger::ledgerOriginalId(v), recId);
        ASSERT_EQ(gl::CaseLedger::ledgerCanonicalId(v), recId);   // nothing substitutes
    }
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[b,7])"), orSpan("main")));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((memory).nameMap));
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    // The class store changed behind the ledger: stale until the seam runs.
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    // The canonical text is minted by this call; look it up afterwards.
    const gl::NameId canonNow =
        analyzer.caseLedger.canonicalOrIdAtScope(memory, recId, orSpan("main"));
    ASSERT_NE(canonNow, 0);
    ASSERT_EQ(canonNow, ((memory).nameMap).lookup(orSpan("(or98[a,7])")));

    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[b,7])"), orSpan("main")));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,8])"), orSpan("main")));
    {
        const int32_t row = ((memory).processedOrLedger).lookup(gl::NameMap::MAIN_ID);
        ASSERT_EQ(((memory).processedOrLedger).runLen(row), 1);
        const int64_t v = ((memory).processedOrLedger).valueAt(row, 0);
        ASSERT_EQ(gl::CaseLedger::ledgerOriginalId(v), recId);
        ASSERT_EQ(gl::CaseLedger::ledgerCanonicalId(v),
                  ((memory).nameMap).lookup(orSpan("(or98[a,7])")));
    }
    // Idempotent: a second seam run on unchanged classes rewrites nothing.
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    // A scope without rows is the defined no-op.
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory,
        ((memory).nameMap).encode("elsewhere"));
    // Clearing keys on the original id, canonical half notwithstanding.
    analyzer.caseLedger.clearProcessedOr(memory, recId, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[a,7])"), orSpan("main")));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory,
        orSpan("(or98[b,7])"), orSpan("main")));
}

// The or-uniqueness gate at the deposit seam: the FIRST representative of
// an or's equi class gets full processing (K compacts, ordis park, the
// processed-or ledger row); an equi variant deposited AFTER the class
// merge stays a PASSIVE statement — registered, but no new park keys, no
// fullyDisintegrated stamp, no ledger row. An unrelated or of the same
// operator still processes fully.
TEST(prover, or_unique_gate_suppresses_equi_variant_deposit) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.trackHistory = true;
    gl::Memory& lb = ea.body;
    ASSERT_EQ(((lb).nameMap).encode("main"), gl::NameMap::MAIN_ID);
    // An LB with goals keeps the or consumption live (a goal-less LB
    // neither opens nor parks — I-206 clause 6).
    ((lb).intToBeProved).assignSet(gl::packStatementKey(
        gl::encodeExpression(orSpan("(in3[1,2,3])"), orSpan("main"), ((lb).nameMap)).originalId, gl::NameMap::MAIN_ID),
        nullptr, 0);
    // Hand-registered binary or (the registry-or rig): one atomic leaf and
    // one compiled non-atomic compound leaf (ordis2KeyEligible).
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["preorder97"] =
        gl::LogicalEntity("and",
            { "(in2[u_1,u_2,u_3])", "(in[u_1,u_4])" },
            "(preorder97[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["or97"] =
        gl::LogicalEntity("or",
            { "(in[u_1,u_2])", "(preorder97[u_1,u_3,u_2,u_1])" },
            "(or97[u_1,u_2,u_3])", 3);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.definitions.indexCompiledOr("or97");
    ea.orRuleCompiler.compileOrKRules("or97");
    ea.orRuleCompiler.preMintReducedOrs();

    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{
        true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const auto orDeposit = [&](const char* expr) {
        ea.statementMemory.addExprToMemoryBlock(orSpan(expr), lb, 0, 1, lv, 1,
            origin, -1, -1, orSpan("main"), /*doNotDisintegrate=*/false,
            /*allowOrDisintegration=*/false, nullptr);
    };

    // First representative: full processing — parked (no route admits)
    // and recorded in the ledger.
    orDeposit("(or97[b,7,9])");
    const gl::StatementFlags* firstRow = gl::lookupStatementFlags(
        ((lb).intKnownStatements), ((lb).nameMap),
        std::string("(or97[b,7,9])"), std::string("main"));
    ASSERT_TRUE(firstRow != nullptr);
    ASSERT_TRUE(firstRow->fullyDisintegrated);
    const int32_t parkedAfterFirst =
        ((((lb).overallHashMemory)).rejectedMapOrdis2).count();
    ASSERT_TRUE(parkedAfterFirst >= 1);
    ASSERT_TRUE(ea.caseLedger.orEquiRepresentativeRecorded(lb,
        orSpan("(or97[b,7,9])"), orSpan("main")));

    // The class {a, b} (canonical `a`) lands AFTER the first or was
    // processed — the leak window the gate closes.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((lb).nameMap));
    lb.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(lb);

    // The equi variant: the door leaves it unchanged (`a` is canonical),
    // Site F passes (new text) — only the or-uniqueness gate suppresses.
    orDeposit("(or97[a,7,9])");
    const gl::StatementFlags* variantRow = gl::lookupStatementFlags(
        ((lb).intKnownStatements), ((lb).nameMap),
        std::string("(or97[a,7,9])"), std::string("main"));
    ASSERT_TRUE(variantRow != nullptr);            // registered (passive)
    ASSERT_FALSE(variantRow->fullyDisintegrated);  // never disintegrated
    ASSERT_EQ(((((lb).overallHashMemory)).rejectedMapOrdis2).count(),
              parkedAfterFirst);                   // no new park keys
    {
        const int32_t ledgerRow = ((lb).processedOrLedger).lookup(
            gl::NameMap::MAIN_ID);
        ASSERT_TRUE(ledgerRow != 0);
        ASSERT_EQ(((lb).processedOrLedger).runLen(ledgerRow), 1);
    }

    // An unrelated or of the same operator processes fully: new park
    // keys, second ledger row.
    orDeposit("(or97[c,7,9])");
    ASSERT_TRUE(((((lb).overallHashMemory)).rejectedMapOrdis2).count()
                > parkedAfterFirst);
    {
        const int32_t ledgerRow = ((lb).processedOrLedger).lookup(
            gl::NameMap::MAIN_ID);
        ASSERT_EQ(((lb).processedOrLedger).runLen(ledgerRow), 2);
    }
}

// lookupOrCohortId — the non-minting twin of mintOrCohortId: recovers a
// minted cohort id byte-exactly, and returns the defined miss 0 for a
// never-minted pair or a zero component.
TEST(prover, symmetric_or_deposits_keep_one_cohort_and_two_facts) {
    for (bool reversed : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        auto& memory = analyzer.body;
        analyzer.parameters.trackHistory = true;
        analyzer.parameters.max_or_depth = 3;
        const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
            {"(in2[u_1,u_2,u_3])", "(=[u_1,u_2])", "(in2[u_2,u_1,u_3])"}, 3);
        analyzer.orRuleCompiler.preMintReducedOrs();
        ((memory).intToBeProved).assignSet(gl::packStatementKey(
            ((memory).nameMap).encode("(in[x,N])"), gl::NameMap::MAIN_ID), nullptr, 0);
        const std::string forward = "(" + name + "[a,b,f])";
        const std::string backward = "(" + name + "[b,a,f])";
        const std::string first = reversed ? backward : forward;
        const std::string second = reversed ? forward : backward;
        const int levels[] = {0};
        const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
        for (const auto& text : {first, second})
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(text), memory, 0, 1,
                levels, 1, origin, -1, -1, orSpan("main"), false, true);
        const auto* firstFlags = gl::lookupStatementFlags(((memory).intKnownStatements),
            ((memory).nameMap), first, "main");
        const auto* secondFlags = gl::lookupStatementFlags(((memory).intKnownStatements),
            ((memory).nameMap), second, "main");
        ASSERT_TRUE(firstFlags != nullptr && firstFlags->fullyDisintegrated);
        ASSERT_TRUE(secondFlags != nullptr && !secondFlags->fullyDisintegrated);
        ASSERT_EQ(((memory).orDisjunctCount).count(), 1);
        ASSERT_EQ(((memory).orImplications).sources.count(), 1);
        const auto row = ((memory).processedOrLedger).lookup(gl::NameMap::MAIN_ID);
        ASSERT_NE(row, 0);
        ASSERT_EQ(((memory).processedOrLedger).runLen(row), 1);
        ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory, gl::StrSpan(second), orSpan("main")));
    }
}

TEST(prover, nested_symmetric_or_consumption_marks_only_one_source) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])"}, 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and999"] = gl::LogicalEntity("and",
        {"(" + name + "[u_1,u_2,u_3])", "(" + name + "[u_2,u_1,u_3])"},
        "(and999[u_1,u_2,u_3])", 3);
    analyzer.orRuleCompiler.preMintReducedOrs();
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DisintProducts products(&arena);
    analyzer.disintegrationProcessor.disintegrateExpr2(orSpan("(and999[a,b,f])"), analyzer.body, 0,
        true, orSpan("main"), products, false, false, nullptr, 0, true);
    ASSERT_TRUE(products.orSources.contains(gl::StrSpan("(" + name + "[a,b,f])"), orSpan("main")));
    ASSERT_FALSE(products.orSources.contains(gl::StrSpan("(" + name + "[b,a,f])"), orSpan("main")));
}

TEST(memory, lookup_or_cohort_id_matches_mint) {
    gl::Memory memory;
    const int32_t p = ((memory).lbStateInterner).encode(gl::StrSpan("main", 4));
    const int32_t s = ((memory).lbStateInterner).encode(orSpan("(or97[b,7,9])"));
    const int32_t minted = gl::mintOrCohortId(((memory).lbStateInterner), p, s);
    ASSERT_EQ(gl::lookupOrCohortId(((memory).lbStateInterner), p, s), minted);
    ASSERT_EQ(gl::lookupOrCohortId(((memory).lbStateInterner), s, p), 0);
    ASSERT_EQ(gl::lookupOrCohortId(((memory).lbStateInterner), 0, s), 0);
    ASSERT_EQ(gl::lookupOrCohortId(((memory).lbStateInterner), p, 0), 0);
}

// Duplicate-or-cohort retirement: two OPEN cohorts at one parent whose
// signatures become equi variants (class {a,b} lands after both opened)
// collapse to the most-advanced one — the keeper has more statements
// registered under its _ordis_ branch scopes. The loser's live branch is
// queued for wipe and leaves the live registry, its scheduling rows and
// ledger row leave; the keeper's rows and the loser's history stay. A
// second drain is the defined no-op.
TEST(prover, retire_duplicate_or_cohorts_keeps_most_advanced) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);

    const char* textB = "(or97[b,7,9])";
    const char* textA = "(or97[a,7,9])";
    const gl::NameId idB = ((memory).nameMap).encode(textB);
    const gl::NameId idA = ((memory).nameMap).encode(textA);

    // Both ors were fully processed pre-merge: ledger rows + open cohorts.
    analyzer.caseLedger.recordProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    analyzer.caseLedger.recordProcessedOr(memory, idA, gl::NameMap::MAIN_ID);
    const int32_t parentId =
        ((memory).lbStateInterner).encode(gl::StrSpan("main", 4));
    const int32_t sigB = ((memory).lbStateInterner).encode(orSpan(textB));
    const int32_t sigA = ((memory).lbStateInterner).encode(orSpan(textA));
    const int32_t cidB =
        gl::mintOrCohortId(((memory).lbStateInterner), parentId, sigB);
    const int32_t cidA =
        gl::mintOrCohortId(((memory).lbStateInterner), parentId, sigA);
    ((memory).orDisjunctCount).insert(cidB, 2);
    ((memory).orDisjunctCount).insert(cidA, 2);
    const int32_t wB =
        ((memory).lbStateInterner).encode(orSpan("((in2[b,9,7]))"));
    const int32_t wA =
        ((memory).lbStateInterner).encode(orSpan("((in2[a,9,7]))"));
    ((memory).orPendingBranches).insertSorted(cidB, wB,
        gl::DecodedIdLess{ &((memory).lbStateInterner) });
    ((memory).orPendingBranches).insertSorted(cidA, wA,
        gl::DecodedIdLess{ &((memory).lbStateInterner) });
    ((memory).orPendingLevels).insertSorted(cidB, 0,
        [](int32_t x, int32_t y) { return x < y; });
    ((memory).orPendingLevels).insertSorted(cidA, 0,
        [](int32_t x, int32_t y) { return x < y; });
    ((memory).orStarterPick).upsert(cidB, wB);

    // One live branch each; the keeper (A) carries two registered branch
    // statements, the loser (B) none.
    const std::string branchB =
        std::string("main_boundary_ordis_") + textB + "_(in[b,7])";
    const std::string branchA =
        std::string("main_boundary_ordis_") + textA + "_(in[a,7])";
    const gl::NameId bvB = ((memory).nameMap).encode(branchB);
    const gl::NameId bvA = ((memory).nameMap).encode(branchA);
    ASSERT_EQ(((memory).nameMap).parentOf(bvB), gl::NameMap::MAIN_ID);
    ((memory).orLiveBranches).mint(bvB);
    ((memory).orLiveBranches).mint(bvA);
    for (const char* st : { "(in3[1,2,3])", "(in3[4,5,6])" }) {
        ((memory).intEncodedStatements).push_back(gl::encodeExpression(
            orSpan(st), gl::StrSpan(branchA), ((memory).nameMap)));
    }

    // Pre-merge: two distinct canonical spellings — the drain must not
    // touch anything.
    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_NE(((memory).orDisjunctCount).lookup(cidB), 0);
    ASSERT_NE(((memory).orDisjunctCount).lookup(cidA), 0);

    // The merge lands: {a, b}, canonical `a`. `assignClassesById` is the
    // test-only class door; production stores a merged class through
    // `updateEquivalenceClasses`, whose tail runs the I-219 seam that
    // re-keys the ledger rows — run it here for the same effect, since
    // the drain groups by the ledger's canonical half.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((memory).nameMap));
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID);

    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);

    // Loser B retired: scheduling rows gone, live branch queued for wipe
    // and out of the live registry, ledger row cleared.
    ASSERT_EQ(((memory).orDisjunctCount).lookup(cidB), 0);
    ASSERT_EQ(((memory).orPendingBranches).lookup(cidB), 0);
    ASSERT_EQ(((memory).orPendingLevels).lookup(cidB), 0);
    ASSERT_TRUE(((memory).orStarterPick).find(cidB) == nullptr);
    ASSERT_NE(((memory).pendingWipeScopes).lookup(bvB), 0);
    ASSERT_EQ(((memory).orLiveBranches).lookup(bvB), 0);
    ASSERT_TRUE(((memory).mutatedThisBurst));

    // Keeper A intact.
    ASSERT_NE(((memory).orDisjunctCount).lookup(cidA), 0);
    ASSERT_NE(((memory).orPendingBranches).lookup(cidA), 0);
    ASSERT_NE(((memory).orLiveBranches).lookup(bvA), 0);
    {
        const int32_t row =
            ((memory).processedOrLedger).lookup(gl::NameMap::MAIN_ID);
        ASSERT_NE(row, 0);
        ASSERT_EQ(((memory).processedOrLedger).runLen(row), 1);
        ASSERT_EQ(gl::CaseLedger::ledgerOriginalId(
                      ((memory).processedOrLedger).valueAt(row, 0)), idA);
    }

    // Idempotent: a second drain finds one open cohort per group.
    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_NE(((memory).orDisjunctCount).lookup(cidA), 0);
}

TEST(prover, processed_or_lookup_shared_canon_refcount_clear_recanonicalize_wipe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    const char* textB = "(or97[b,7,9])";
    const char* textA = "(or97[a,7,9])";
    const gl::NameId idB = memory.nameMap.encode(textB);
    const gl::NameId idA = memory.nameMap.encode(textA);

    analyzer.caseLedger.recordProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    analyzer.caseLedger.recordProcessedOr(memory, idA, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(memory.lbMemory.processedOrLookup.isBuilt());

    // Cold build on first probe.
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(
        memory, orSpan(textB), orSpan("main")));
    ASSERT_TRUE(memory.lbMemory.processedOrLookup.isBuilt());

    // Merge {a, b} -> both entries now share canonical id (or97[a,7,9]), refcount == 2.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID);

    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idB), idA);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idA), idA);
    ASSERT_TRUE(memory.lbMemory.processedOrLookup.containsCanonical(gl::NameMap::MAIN_ID, idA));

    // Clearing idB drops refcount from 2 to 1; idA still keeps canonical presence alive.
    analyzer.caseLedger.clearProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(memory.lbMemory.processedOrLookup.containsOriginal(gl::NameMap::MAIN_ID, idB));
    ASSERT_TRUE(memory.lbMemory.processedOrLookup.containsCanonical(gl::NameMap::MAIN_ID, idA));
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(
        memory, orSpan(textA), orSpan("main")));

    // Idempotent second clear of idB leaves refcount at 1.
    analyzer.caseLedger.clearProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    ASSERT_TRUE(memory.lbMemory.processedOrLookup.containsCanonical(gl::NameMap::MAIN_ID, idA));

    // Clearing idA drops refcount to 0; canonical lookup now misses cleanly.
    analyzer.caseLedger.clearProcessedOr(memory, idA, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(memory.lbMemory.processedOrLookup.containsCanonical(gl::NameMap::MAIN_ID, idA));
    ASSERT_FALSE(analyzer.caseLedger.orEquiRepresentativeRecorded(
        memory, orSpan(textA), orSpan("main")));

    // Re-record idB (under {a, b} -> canon idA), clear derived index (subtree-wipe path),
    // and verify clean rebuild serves equality-canonical probe textA.
    analyzer.caseLedger.recordProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    memory.lbMemory.processedOrLookup.clear();
    ASSERT_FALSE(memory.lbMemory.processedOrLookup.isBuilt());
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(
        memory, orSpan(textA), orSpan("main")));
    ASSERT_TRUE(memory.lbMemory.processedOrLookup.isBuilt());
}

TEST(prover, retire_duplicate_or_cohorts_skips_singletons_and_passive_rows) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    // Populate 20 passive ledger entries with no open cohorts.
    for (int i = 0; i < 20; ++i) {
        const std::string passive = "(or97[p" + std::to_string(i) + ",7,9])";
        const gl::NameId pid = memory.nameMap.encode(passive);
        analyzer.caseLedger.recordProcessedOr(memory, pid, gl::NameMap::MAIN_ID);
    }

    const int32_t parentId = memory.lbStateInterner.encode(gl::StrSpan("main", 4));
    const char* singleText = "(or97[s0,7,9])";
    const gl::NameId idSingle = memory.nameMap.encode(singleText);
    analyzer.caseLedger.recordProcessedOr(memory, idSingle, gl::NameMap::MAIN_ID);
    const int32_t sigSingle = memory.lbStateInterner.encode(orSpan(singleText));
    const int32_t cidSingle = gl::mintOrCohortId(memory.lbStateInterner, parentId, sigSingle);
    memory.orDisjunctCount.insert(cidSingle, 2);

    // Less than 2 open cohorts across block: early return leaves everything intact.
    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidSingle), 0);
    ASSERT_EQ(*memory.orDisjunctCount.find(cidSingle), 2);

    // Open two cohorts that will merge on {a, b}, while keeping singleton open cohort.
    const char* textB = "(or97[b,7,9])";
    const char* textA = "(or97[a,7,9])";
    const gl::NameId idB = memory.nameMap.encode(textB);
    const gl::NameId idA = memory.nameMap.encode(textA);
    analyzer.caseLedger.recordProcessedOr(memory, idB, gl::NameMap::MAIN_ID);
    analyzer.caseLedger.recordProcessedOr(memory, idA, gl::NameMap::MAIN_ID);
    const int32_t cidB = gl::mintOrCohortId(
        memory.lbStateInterner, parentId, memory.lbStateInterner.encode(orSpan(textB)));
    const int32_t cidA = gl::mintOrCohortId(
        memory.lbStateInterner, parentId, memory.lbStateInterner.encode(orSpan(textA)));
    memory.orDisjunctCount.insert(cidB, 2);
    memory.orDisjunctCount.insert(cidA, 2);

    // Pre-merge: distinct canonical runs -> no retirement.
    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidB), 0);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidA), 0);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidSingle), 0);

    // Post-merge: B and A share canonical idA, ties break to byte-lex smaller textA;
    // B retires while A, cidSingle, and all 20 passive rows remain.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID);

    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_EQ(memory.orDisjunctCount.lookup(cidB), 0);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidA), 0);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidSingle), 0);
    ASSERT_EQ(memory.processedOrLedger.runLen(
        memory.processedOrLedger.lookup(gl::NameMap::MAIN_ID)), 22);
}

TEST(prover, processed_or_lookup_partial_recanonicalize_and_three_way_retire) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    const char* textC = "(or97[c,7,9])";
    const char* textB = "(or97[b,7,9])";
    const char* textA = "(or97[a,7,9])";
    const char* textZ = "(or97[z,7,9])";
    const gl::NameId idC = memory.nameMap.encode(textC);
    const gl::NameId idB = memory.nameMap.encode(textB);
    const gl::NameId idA = memory.nameMap.encode(textA);
    const gl::NameId idZ = memory.nameMap.encode(textZ);

    for (gl::NameId id : { idC, idB, idA, idZ }) {
        analyzer.caseLedger.recordProcessedOr(memory, id, gl::NameMap::MAIN_ID);
    }
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(
        memory, orSpan(textA), orSpan("main")));

    // Partial-member update with unrelated member: selected.empty() early-return path.
    gl::DirtyState mDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::NameId> unrelated(&memory.lbMemory.manager, &mDirty);
    unrelated.push_back(memory.nameMap.encode("q_unused"));
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID, &unrelated);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idB), idB);

    // Partial-member update with {b}: only {a, b, c} class-merged, z stays untouched.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b", "c" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    gl::PagedVector<gl::NameId> members(&memory.lbMemory.manager, &mDirty);
    members.push_back(memory.nameMap.encode("b"));
    members.push_back(memory.nameMap.encode("c"));
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID, &members);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idB), idA);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idC), idA);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idZ), idZ);

    // 3-way cohort + 1 already-closed cohort in the same canonical run:
    // openN == 3 (A, B, C open), keep best-scored/byte-smallest (A), retire B and C.
    const int32_t parentId = memory.lbStateInterner.encode(gl::StrSpan("main", 4));
    const int32_t cidC = gl::mintOrCohortId(
        memory.lbStateInterner, parentId, memory.lbStateInterner.encode(orSpan(textC)));
    const int32_t cidB = gl::mintOrCohortId(
        memory.lbStateInterner, parentId, memory.lbStateInterner.encode(orSpan(textB)));
    const int32_t cidA = gl::mintOrCohortId(
        memory.lbStateInterner, parentId, memory.lbStateInterner.encode(orSpan(textA)));
    memory.orDisjunctCount.insert(cidC, 2);
    memory.orDisjunctCount.insert(cidB, 2);
    memory.orDisjunctCount.insert(cidA, 2);

    analyzer.caseProcessor.retireDuplicateOrCohorts(memory);
    ASSERT_EQ(memory.orDisjunctCount.lookup(cidC), 0);
    ASSERT_EQ(memory.orDisjunctCount.lookup(cidB), 0);
    ASSERT_NE(memory.orDisjunctCount.lookup(cidA), 0);
}


namespace {
    struct InheritedOrFixture {
        gl::tests::ProverFixture analyzer{"Peano"};
        gl::Memory memory;
        std::string name, expression;
        const std::string leaf = "(preorder95[1,2,4,5])";

        explicit InheritedOrFixture(int leafCount = 2) {
            analyzer.parameters.trackHistory = true;
            analyzer.parameters.max_origin_per_expr = 16;
            analyzer.parameters.max_or_depth = 2;
            ((memory).isActive) = true;
            ((memory).level) = 1;
            ((memory).parentMemory) = &analyzer.body;
            ASSERT_EQ(((memory).nameMap).encode("main"), gl::NameMap::MAIN_ID);
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder95"] =
                gl::LogicalEntity("existence",
                    {"(in[w1,u_1])", "(in3[u_3,w1,u_4,u_2])"},
                    "(preorder95[u_1,u_2,u_3,u_4])", 4);
            analyzer.supportingRuleCompiler.compileDisintegrationPackages();
            analyzer.existenceRuleCompiler.compileExistenceImplications("preorder95");
            std::vector<std::string> leaves{
                "(preorder95[u_1,u_2,u_3,u_4])", "(in[u_3,u_4])"};
            if (leafCount == 3) leaves.push_back("(in[u_4,u_3])");
            name = analyzer.orRuleCompiler.findOrMintOrOperator(leaves, 4);
            analyzer.orRuleCompiler.preMintReducedOrs();
            expression = "(" + name + "[1,2,4,5])";
        }

        void goal() {
            const auto encoded = gl::encodeExpression(orSpan("(in[91,92])"),
                orSpan("main"), ((memory).nameMap));
            ((memory).intToBeProved).assignSet(gl::StatementKey{
                encoded.originalId, encoded.validityId}, nullptr, 0);
        }

        int64_t demand() {
            const int64_t key = gl::mintTemplateKey(((memory).templateInterner),
                ((memory).nameMap), leaf, "main");
            const int32_t rule = ((memory).ruleInterner).encode("(>[]dummy(d[1]))");
            const int levels[] = {0};
            auto& arena = gl::genScratchArenas().forSlot(
                gl::genScratchArenas().slotCount() - 1);
            gl::insertAdmissionOrdis2IdsBlob(
                ((((memory).overallHashMemory)).admissionMapOrdis2),
                key, rule, levels, 1, ((memory).ruleInterner), arena);
            return key;
        }

        void deposit(bool suppress = false, bool forceOpen = false) {
            const int levels[] = {0};
            const gl::TransientOrigin origin{
                true, gl::OriginTag::taskFormulation, nullptr, 0};
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(expression), memory,
                0, 3, levels, 1, origin, -1, -1, orSpan("main"),
                suppress, forceOpen);
        }

        void receive(int32_t flagCode = gl::kMailStatementFlagNone) {
            const int32_t original = gl::mailInterner().mint(gl::StrSpan(expression));
            const int32_t validity = gl::mailInterner().mint(orSpan("main"));
            const int levels[] = {0};
            ((memory).mailIn).insertStatement(original, validity, levels, 1);
            if (flagCode != gl::kMailStatementFlagNone)
                ((memory).mailIn).mergeStatementFlag(gl::packOriginKey(original, validity),
                    gl::packMailStatementFlag(flagCode, -1));
            gl::addMailOriginRecord(((memory).mailIn).origins_,
                gl::packOriginKey(original, validity),
                static_cast<uint8_t>(gl::OriginTag::taskFormulation),
                nullptr, 0, 16);
            analyzer.logicBlockOperations.standardProcessing(memory, &((memory).mailIn),
                ((memory).sameIterationInternalMail),
                ((memory).nextIterationInternalMail), -1);
            // The phase caller clears the external inbox after absorption.
            ((memory).mailIn).clear();
            ASSERT_TRUE(((memory).mailIn).empty());
        }

        int32_t cohort() {
            return gl::lookupOrCohortId(((memory).lbStateInterner),
                ((memory).lbStateInterner).lookup("main"),
                ((memory).lbStateInterner).lookup(expression));
        }

        bool known(const std::string& text, gl::NameId validity) const {
            const gl::NameId original = ((memory).nameMap).lookup(gl::StrSpan(text));
            return original != 0 && ((memory).intKnownStatements).lookup(
                gl::StatementKey{original, validity}) != 0;
        }

        void internal(const std::string& text, gl::NameId validity) {
            const std::string scope = ((memory).nameMap).decode(validity);
            const int levels[] = {0};
            gl::insertInternalStatement(((memory).sameIterationInternalMail),
                ((memory).nameMap), gl::StrSpan(text), gl::StrSpan(scope), levels, 1);
            gl::addInternalMailOrigin(((memory).sameIterationInternalMail),
                ((memory).originInterner), gl::StrSpan(text), gl::StrSpan(scope),
                gl::OriginTag::taskFormulation, nullptr, 0, 16);
        }

        void absorbInternal() {
            analyzer.logicBlockOperations.standardProcessing(memory, nullptr,
                ((memory).sameIterationInternalMail),
                ((memory).nextIterationInternalMail), -1);
            analyzer.logicBlockOperations.standardProcessing(memory, nullptr,
                ((memory).nextIterationInternalMail),
                ((memory).sameIterationInternalMail), -1);
        }
    };
}

TEST(or_mail, recipient_eligibility_and_suppression) {
    for (int mode = 0; mode < 5; ++mode) {
        InheritedOrFixture f;
        if (mode == 1 || mode == 4) f.goal();
        if (mode == 2 || mode == 3) ((f.memory).primedForContradiction) = true;
        if (mode == 3) ((f.memory).isActive) = false;
        f.deposit(mode == 4, true);
        const bool eligible = mode == 1 || mode == 2;
        ASSERT_EQ(((((f.memory).overallHashMemory)).originals).count(), 0);
        ASSERT_EQ(((f.memory).orImplications).sources.count() > 0, eligible);
        ASSERT_EQ(((f.memory).orDisjunctCount).count() > 0, eligible);
        if (!eligible) {
            ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
        }
        ASSERT_TRUE(f.known(f.expression, gl::NameMap::MAIN_ID));
    }
}

TEST(or_mail, external_absorption_opens_demanded_cases_and_keeps_carrier_nonlocal) {
    for (bool contradiction : {false, true}) {
        InheritedOrFixture f;
        if (contradiction) ((f.memory).primedForContradiction) = true;
        else f.goal();
        const int64_t demand = f.demand();
        f.receive();
        ASSERT_TRUE(f.cohort() != 0);
        ASSERT_EQ(*((f.memory).orDisjunctCount).find(f.cohort()), 2);
        ASSERT_TRUE(((((f.memory).overallHashMemory)).admissionMapOrdis2).lookup(demand) != 0);
        const auto* flags = gl::lookupStatementFlags(
            ((f.memory).intKnownStatements), ((f.memory).nameMap), f.expression, "main");
        ASSERT_TRUE(flags != nullptr);
        ASSERT_FALSE(flags->local);
        ASSERT_TRUE(flags->fullyDisintegrated);
        const auto poolRecords = [&f](int32_t pool) {
            int32_t records = 0;
            for (int32_t i = 0; i < ((f.memory).joinRules).rules.size(); ++i)
                if (((f.memory).joinRules).inPool(((f.memory).joinRules).rules[i], pool)) ++records;
            return records;
        };
        ASSERT_EQ(poolRecords(gl::JoinRuleStore::kPoolMailed), 0);
        ASSERT_EQ(((f.memory).orImplications).sources.count(), 1);
        ASSERT_EQ(poolRecords(gl::JoinRuleStore::kPoolLocal), 0);
        f.analyzer.caseProcessor.drainPendingOrReleases(f.memory);
        const auto seeds = gl::decodeInternalMailStatements(
            ((f.memory).sameIterationInternalMail), ((f.memory).nameMap));
        ASSERT_EQ(seeds.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(seeds[0].first.original, f.leaf);
        ASSERT_EQ(seeds[0].second, (std::set<int>{-1}));
        const int32_t sourceLevels = f.memory.orPendingLevels.lookup(f.cohort());
        ASSERT_TRUE(sourceLevels != 0);
        ASSERT_EQ(f.memory.orPendingLevels.valueAt(sourceLevels, 0), 0);
        ASSERT_TRUE(seeds[0].first.validityName.find("_ordis_") != std::string::npos);
        const auto history = gl::decodeInternalMailOrigins(
            ((f.memory).sameIterationInternalMail), ((f.memory).originInterner));
        ASSERT_FALSE(history.empty());
        f.receive();
        ASSERT_EQ(((f.memory).orDisjunctCount).count(), 1);
    }
}

// Flag 6 (D-528): an OR arriving with the
// unconditional-ordis flag opens its case split without any demand where the
// receiver has proof work (a goal, or an active primed contradiction block);
// without proof work it stays a passive statement. The carrier is never staged
// for the flag again and never parks.
TEST(or_mail, unconditional_ordis_flag_opens_without_demand_only_with_proof_work) {
    for (int mode = 0; mode < 3; ++mode) {
        InheritedOrFixture f;
        if (mode == 1) f.goal();
        if (mode == 2) ((f.memory).primedForContradiction) = true;
        f.receive(gl::kMailStatementFlagUnconditionalOrdis);
        const bool proofWork = mode != 0;
        ASSERT_EQ(((f.memory).orDisjunctCount).count(), proofWork ? 1 : 0);
        if (proofWork) ASSERT_EQ(*((f.memory).orDisjunctCount).find(f.cohort()), 2);
        ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
        ASSERT_TRUE(((f.memory).lbMemory.pendingUnconditionalOrdis).empty());
        ASSERT_EQ(((f.memory).lbMemory.forcedOrCohorts).count(), proofWork ? 1 : 0);
        ASSERT_TRUE(f.known(f.expression, gl::NameMap::MAIN_ID));
        const auto* flags = gl::lookupStatementFlags(
            ((f.memory).intKnownStatements), ((f.memory).nameMap), f.expression, "main");
        ASSERT_TRUE(flags != nullptr);
        ASSERT_FALSE(flags->local);
    }
}

// Forced case assumptions (D-527): the case a
// forced cohort releases carries the forced signal; a case of a cohort opened
// by demand does not.
TEST(or_mail, release_forces_only_the_cases_of_premise_or_cohorts) {
    for (bool premiseOr : {true, false}) {
        InheritedOrFixture f;
        f.goal();
        if (!premiseOr) f.demand();
        f.receive(premiseOr ? gl::kMailStatementFlagUnconditionalOrdis
                            : gl::kMailStatementFlagNone);
        ASSERT_EQ(((f.memory).orDisjunctCount).count(), 1);
        ASSERT_EQ(((f.memory).lbMemory.forcedOrCohorts).count(), premiseOr ? 1 : 0);
        f.analyzer.caseProcessor.drainPendingOrReleases(f.memory);
        const auto seeds = gl::decodeInternalMailStatements(
            ((f.memory).sameIterationInternalMail), ((f.memory).nameMap));
        ASSERT_EQ(seeds.size(), static_cast<std::size_t>(1));
        const auto signals = gl::decodeInternalMailDisintegrationSignals(
            ((f.memory).sameIterationInternalMail), ((f.memory).nameMap));
        bool forcedSeed = false;
        for (const auto& row : signals)
            if (row.first == seeds[0].first) forcedSeed = row.second.forced;
        ASSERT_EQ(forcedSeed, premiseOr);
    }
}

TEST(or_mail, external_supply_parks_then_demand_wakes_known_statement) {
    InheritedOrFixture f;
    ((f.memory).primedForContradiction) = true;
    f.receive();
    ASSERT_EQ(((f.memory).orDisjunctCount).count(), 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count() > 0);
    ASSERT_TRUE(f.known(f.expression, gl::NameMap::MAIN_ID));
    f.demand();
    f.analyzer.rejectedSourceReplay.revisitRejectedOrdis2(gl::StrSpan(f.leaf),
        f.memory, orSpan("main"));
    ASSERT_FALSE(f.known(f.expression, gl::NameMap::MAIN_ID));
    ASSERT_FALSE(((f.memory).sameIterationInternalMail).empty());
    f.absorbInternal();
    ASSERT_TRUE(f.cohort() != 0);
    ASSERT_EQ(*((f.memory).orDisjunctCount).find(f.cohort()), 2);
}

TEST(or_mail, selected_exclusions_cite_history_only_compacts_including_reduced_ors) {
    for (int variant = 0; variant < 4; ++variant) {
        InheritedOrFixture f(2 + variant % 2);
        f.goal();
        if (variant >= 2) {
            f.internal("(=[5,6])", gl::NameMap::MAIN_ID);
            f.absorbInternal();
            f.expression = "(" + f.name + "[1,2,4,6])";
        }
        f.receive();
        ASSERT_EQ(((f.memory).orImplications).sources.count(), 1);
        ASSERT_EQ(((f.memory).compactExpansions).count(), 0);
        ASSERT_EQ(((((f.memory).overallHashMemory)).originals).count(), 0);
        f.internal("!(in[4,5])", gl::NameMap::MAIN_ID);
        f.absorbInternal();
        const auto origins = gl::decodeOriginMapSorted(
            ((f.memory).exprOriginMap), ((f.memory).originInterner));
        int selected = 0;
        for (const auto& entry : origins) {
            const std::string& compact = entry.first.first;
            if (compact.find("(implication") != 0) continue;
            ASSERT_FALSE(f.known(compact, gl::NameMap::MAIN_ID));
            if (variant >= 2) {
                const auto args = ce::getArgs(compact);
                ASSERT_TRUE(std::find(args.begin(), args.end(), "6") == args.end());
            }
            bool disintegration = false, expansion = false;
            for (const auto& line : entry.second)
                if (line.first == "disintegration") disintegration = true;
            for (const auto& rule : origins) for (const auto& line : rule.second)
                if (line.first == "expansion" && line.second.size() == 1
                    && line.second[0].original == compact
                    && line.second[0].validityName == entry.first.second)
                    expansion = true;
            ASSERT_TRUE(disintegration && expansion);
            ++selected;
        }
        ASSERT_TRUE(selected > 0);
    }
}

TEST(or_mail, depth_limit_keeps_exclusion_source_without_cases_or_parks) {
    InheritedOrFixture f;
    f.goal();
    f.analyzer.parameters.max_or_depth = 0;
    f.demand();
    f.receive();
    ASSERT_EQ(((((f.memory).overallHashMemory)).originals).count(), 0);
    ASSERT_EQ(((f.memory).orImplications).sources.count(), 1);
    ASSERT_EQ(((f.memory).orDisjunctCount).count(), 0);
    ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count(), 0);
}

namespace {
    /// @brief Deposit the fixture's OR at a fresh child scope of `main`.
    ///
    /// @details A status-0 local deposit, optionally flagged as an
    /// integration premise (D-460).
    ///
    /// @param f                  The fixture.
    /// @param payload            The child scope's payload.
    /// @param integrationPremise The door's integration-premise flag.
    /// @return The child scope's validity name.
    std::string depositOrAtChildScope(InheritedOrFixture& f, const char* payload,
                                      bool integrationPremise) {
        const gl::NameId scope = ((f.memory).nameMap).encodePush(gl::NameMap::MAIN_ID,
            gl::StrSpan(payload, static_cast<int32_t>(std::strlen(payload))));
        const std::string scopeName = ((f.memory).nameMap).decode(scope);
        const int levels[] = {0};
        const gl::TransientOrigin origin{
            true, gl::OriginTag::premiseElement, nullptr, 0};
        f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(f.expression), f.memory,
            -1, 0, levels, 1, origin, -1, -1, gl::StrSpan(scopeName),
            /*doNotDisintegrate=*/false, /*allowOrDisintegration=*/false,
            /*registeredOut=*/nullptr, /*recursionHead=*/false,
            /*convergenceMailOut=*/nullptr, /*replayKinds=*/0,
            /*replayIntegrationDepth=*/-1, integrationPremise);
        return scopeName;
    }

    /// @brief The cohort id of the fixture's OR under `parent`, 0 if none.
    ///
    /// @param f      The fixture.
    /// @param parent The cohort's parent validity name.
    /// @return The interned cohort id, or 0.
    int32_t cohortAt(InheritedOrFixture& f, const std::string& parent) {
        return gl::lookupOrCohortId(((f.memory).lbStateInterner),
            ((f.memory).lbStateInterner).lookup(gl::StrSpan(parent)),
            ((f.memory).lbStateInterner).lookup(gl::StrSpan(f.expression)));
    }
}

TEST(or_mail, integration_premise_or_opens_without_demand) {
    // The same OR parks as an ordinary local deposit and opens its case
    // split, without any demand, as an integration premise.
    InheritedOrFixture f;
    f.goal();
    const std::string plain = depositOrAtChildScope(f, "(implication901[1,2,4,5])", false);
    ASSERT_EQ(cohortAt(f, plain), 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count() > 0);
    const int32_t parked = ((((f.memory).overallHashMemory)).rejectedMapOrdis2).count();

    const std::string premise = depositOrAtChildScope(f, "(implication902[1,2,4,5])", true);
    const int32_t cohort = cohortAt(f, premise);
    ASSERT_TRUE(cohort != 0);
    ASSERT_TRUE(((f.memory).orDisjunctCount).lookup(cohort) != 0);
    ASSERT_TRUE(((f.memory).pendingOrReleases).lookup(cohort) != 0);
    ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count(), parked);
}

TEST(or_mail, depth_counts_only_ordis_scopes) {
    // At max_or_depth 1 a case split opens inside an `_orint_` branch and
    // stays closed inside an `_ordis_` case (D-458).
    InheritedOrFixture f;
    f.goal();
    f.analyzer.parameters.max_or_depth = 1;
    const std::string orint = depositOrAtChildScope(f, "orint_(or77[1,2])_((in[1,2]))", true);
    ASSERT_TRUE(cohortAt(f, orint) != 0);
    const std::string ordis = depositOrAtChildScope(f, "ordis_(or77[1,2])_((in[1,2]))", true);
    ASSERT_EQ(cohortAt(f, ordis), 0);
    ASSERT_EQ(((f.memory).orDisjunctCount).count(), 1);
}

TEST(or_mail, depth_resets_at_positive_contradiction_scope) {
    // At max_or_depth 1 an enclosing `_ordis_` blocks another OR directly under
    // it, but a positive-product `contradiction_(...)` child gets a fresh
    // OR-depth budget while enforcing max_or_depth inside itself; a negated
    // `contradiction_!(...)` keeps counting the outer `_ordis_`.
    InheritedOrFixture f;
    f.goal();
    f.analyzer.parameters.max_or_depth = 1;
    const gl::NameId ordisScope = ((f.memory).nameMap).encodePush(
        gl::NameMap::MAIN_ID, gl::StrSpan("ordis_(or77[1,2])_((in[1,2]))", 29));
    const gl::NameId posContra = ((f.memory).nameMap).encodePush(
        ordisScope, gl::StrSpan("contradiction_(zzp[1,2])", 24));
    const gl::NameId negContra = ((f.memory).nameMap).encodePush(
        ordisScope, gl::StrSpan("contradiction_!(zzp[1,2])", 25));
    const std::string posName = ((f.memory).nameMap).decode(posContra);
    const std::string negName = ((f.memory).nameMap).decode(negContra);
    const int levels[] = {0};
    const gl::TransientOrigin origin{true, gl::OriginTag::premiseElement, nullptr, 0};

    // Negated contradiction scope under ordis still has currentOrDepth == 1 -> blocked.
    f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(f.expression), f.memory,
        -1, 0, levels, 1, origin, -1, -1, gl::StrSpan(negName),
        /*doNotDisintegrate=*/false, /*allowOrDisintegration=*/false,
        /*registeredOut=*/nullptr, /*recursionHead=*/false,
        /*convergenceMailOut=*/nullptr, /*replayKinds=*/0,
        /*replayIntegrationDepth=*/-1, /*integrationPremise=*/true);
    ASSERT_EQ(cohortAt(f, negName), 0);

    // Positive-product contradiction scope under ordis resets OR depth -> opens.
    f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(f.expression), f.memory,
        -1, 0, levels, 1, origin, -1, -1, gl::StrSpan(posName),
        /*doNotDisintegrate=*/false, /*allowOrDisintegration=*/false,
        /*registeredOut=*/nullptr, /*recursionHead=*/false,
        /*convergenceMailOut=*/nullptr, /*replayKinds=*/0,
        /*replayIntegrationDepth=*/-1, /*integrationPremise=*/true);
    ASSERT_NE(cohortAt(f, posName), 0);
    ASSERT_EQ(((f.memory).orDisjunctCount).count(), 1);
}

TEST(or_mail, equivalent_inherited_or_is_not_processed_twice) {
    InheritedOrFixture f;
    f.goal();
    f.deposit();
    const int32_t parks = ((((f.memory).overallHashMemory)).rejectedMapOrdis2).count();
    const int32_t rules = ((((f.memory).overallHashMemory)).originals).count();
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({"5", "6"}, ((f.memory).nameMap));
    f.memory.assignClassesById(gl::NameMap::MAIN_ID, {cls});
    seedFixtureCanonicalClasses(f.memory);
    f.expression = "(" + f.name + "[1,2,4,6])";
    f.deposit();
    ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapOrdis2).count(), parks);
    ASSERT_EQ(((((f.memory).overallHashMemory)).originals).count(), rules);
}

TEST(or_mail, inherited_cases_refute_then_converge_and_discharge_at_main) {
    InheritedOrFixture f;
    ((f.memory).primedForContradiction) = true;
    f.memory.setExprKey("__contradiction__!(in[91,92])");
    ((f.memory).contradictionTheoremId) = ((f.memory).nameMap).encode(
        "(>[1,2,4,5,91,92]" + f.expression + "(in[91,92]))");
    f.analyzer.updateGlobalSingleChapterPages.emplace();
    f.analyzer.updateGlobalSingleChapterPages->bind(&gl::staticMemory());
    f.internal("!(in[91,92])", gl::NameMap::MAIN_ID);
    f.absorbInternal();
    f.demand();
    f.receive();
    f.analyzer.caseProcessor.drainPendingOrReleases(f.memory);
    auto seeds = gl::decodeInternalMailStatements(
        ((f.memory).sameIterationInternalMail), ((f.memory).nameMap));
    ASSERT_EQ(seeds.size(), static_cast<std::size_t>(1));
    const gl::NameId first = ((f.memory).nameMap).encode(seeds[0].first.validityName);
    f.internal("(in[91,92])", first);
    f.absorbInternal();
    ASSERT_TRUE(((f.memory).isActive));
    ASSERT_TRUE(f.known("!" + f.leaf, gl::NameMap::MAIN_ID));
    const int levels[] = {0};
    const std::string firstScope = ((f.memory).nameMap).decode(first);
    f.analyzer.caseProcessor.ordisMerge(orSpan("(in[91,92])"),
        gl::StrSpan(firstScope), levels, 1, f.memory);
    ASSERT_TRUE(((f.memory).pendingDeadOrBranches).contains(first));
    f.analyzer.caseProcessor.drainDeadOrBranches(f.memory);
    ASSERT_EQ(*((f.memory).orDisjunctCount).find(f.cohort()), 1);
    f.analyzer.caseProcessor.drainPendingOrReleases(f.memory);
    seeds = gl::decodeInternalMailStatements(
        ((f.memory).sameIterationInternalMail), ((f.memory).nameMap));
    bool secondFound = false;
    gl::NameId second = 0;
    for (const auto& seed : seeds) {
        if (seed.first.original == "(in[4,5])") {
            second = ((f.memory).nameMap).encode(seed.first.validityName);
            secondFound = true;
        }
    }
    ASSERT_TRUE(secondFound);
    ASSERT_TRUE(first != second);
    f.internal("(in[91,92])", second);
    f.absorbInternal();
    ASSERT_FALSE(((f.memory).isActive));
    ASSERT_EQ(((f.memory).contradictionTheoremId), 0);
    f.analyzer.updateGlobalSingleChapterPages->seal();
    f.analyzer.updateGlobalSingleChapterPages->freePages();
    f.analyzer.updateGlobalSingleChapterPages.reset();
}


TEST(prover, unresolved_existence_cannot_open_or_park_or) {
    for (bool routeB : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder97"] = gl::LogicalEntity("and",
            {"(in2[u_1,u_2,u_3])", "(in[u_1,u_4])"},
            "(preorder97[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or97"] = gl::LogicalEntity("or",
            {"(preorder97[u_1,u_2,u_3,1])", "(=[u_1,u_2])"},
            "(or97[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence97"] = gl::LogicalEntity("existence",
            {"(in[w,u_1])", "(or97[w,u_2,u_3])"},
            "(existence97[u_1,u_2,u_3])", 3);
        analyzer.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory memory;
        ((memory).level) = 2;
        const auto mainId = ((memory).nameMap).encode("main");
        const int levels[] = {0};
        ((memory).intToBeProved).assignSetRange(gl::packStatementKey(
            ((memory).nameMap).encode("(=[2,3])"), mainId), levels, levels + 1);
        gl::DisintProducts output(&gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1));
        analyzer.disintegrationProcessor.disintegrateExpr2(gl::StrSpan("(existence97[1,2,3])"), memory,
            analyzer.parameters.maxIterationNumberVariable + 1, false,
            gl::StrSpan("main", 4), output, true, routeB, levels, 1, true);
        ASSERT_EQ(output.orSources.count(), 0);
        ASSERT_TRUE(((memory).pendingOrReleases).empty());
        ASSERT_TRUE(((memory).orPendingBranches).empty());
        ASSERT_TRUE(((memory).processedOrLedger).empty());
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).empty());
        output.statements.forEachSorted([&](gl::StrSpan statement, gl::StrSpan) {
            ASSERT_FALSE(gl::CompactExpressionSyntax::isOrCompactSpan(statement));
        });
    }
}

TEST(prover, admitted_existence_releases_only_its_admitted_or_path) {
    for (bool routeB : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder97"] = gl::LogicalEntity("and",
            {"(in2[u_1,u_2,u_3])", "(in[u_1,u_4])"},
            "(preorder97[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or97"] = gl::LogicalEntity("or",
            {"(preorder97[u_1,u_2,u_3,1])", "(=[u_1,u_2])"},
            "(or97[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence97"] = gl::LogicalEntity("existence",
            {"(in[w,u_1])", "(or97[w,u_2,u_3])"},
            "(existence97[u_1,u_2,u_3])", 3);
        analyzer.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory memory;
        ((memory).level) = 2;
        const auto mainId = ((memory).nameMap).encode("main");
        const int levels[] = {0};
        ((memory).intToBeProved).assignSetRange(gl::packStatementKey(
            ((memory).nameMap).encode("(=[2,3])"), mainId), levels, levels + 1);
        gl::DisintProducts output(&gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1));
        analyzer.disintegrationProcessor.disintegrateExpr2(gl::StrSpan("(existence97[1,2,3])"), memory,
            0, true, gl::StrSpan("main", 4), output, true, routeB, levels, 1, true);
        ASSERT_EQ(output.orSources.count(), 1);
        output.orSources.forEachSorted([&](gl::StrSpan statement, gl::StrSpan) {
            ASSERT_FALSE(gl::containsSpan(statement, gl::StrSpan("it_", 3)));
            ASSERT_TRUE(gl::containsSpan(statement, gl::StrSpan("force_lev_", 10)));
        });
        if (routeB) {
            ASSERT_EQ(((memory).pendingOrReleases).count(), 1);
            ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).empty());
        } else {
            ASSERT_TRUE(((memory).pendingOrReleases).empty());
            ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).count() > 0);
        }
    }
}


// The inner witness's admission-set route admits nothing beyond it
// (D-482): with the outer witness admitted through its own
// demand, the inner one follows and its OR source is processed; without that
// demand neither is minted and no OR source appears.
TEST(prover, inner_witness_follows_its_admitted_outer_witness_before_or_processing) {
    for (const bool outerDemand : { true, false }) {
        gl::tests::ProverFixture analyzer("Peano");
        gl::CompiledDefinitionFixture::operators(analyzer.definitions).clear();
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or97"] = gl::LogicalEntity("or",
            {"(in2[u_1,u_2,u_3])", "(=[u_1,u_2])"},
            "(or97[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence98"] = gl::LogicalEntity("existence",
            {"(in[v,u_1])", "(or97[v,u_2,u_3])"},
            "(existence98[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence97"] = gl::LogicalEntity("existence",
            {"(in[w,u_1])", "(existence98[u_1,u_2,u_3])"},
            "(existence97[u_1,u_2,u_3])", 3);
        analyzer.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory memory;
        ((memory).level) = 2;
        const auto mainId = ((memory).nameMap).encode("main");
        const int levels[] = {0};
        ((memory).intToBeProved).assignSetRange(gl::packStatementKey(
            ((memory).nameMap).encode("(=[2,3])"), mainId), levels, levels + 1);
        const auto demand = gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap),
            "(or97[marker,2,3])", "main");
        ((((memory).overallHashMemory)).admissionSetIntegration).mint(demand);
        if (outerDemand)
            ((((memory).overallHashMemory)).admissionSetIntegration).mint(gl::mintTemplateKey(
                ((memory).templateInterner), ((memory).nameMap), "(in[marker,1])", "main"));
        gl::DisintProducts output(&gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1));
        analyzer.disintegrationProcessor.disintegrateExpr2(gl::StrSpan("(existence97[1,2,3])"), memory,
            0, false, gl::StrSpan("main", 4), output, true, true, levels, 1, true);
        bool admittedInnerTyping = false;
        bool admittedOuterTyping = false;
        output.statements.forEachSorted([&](gl::StrSpan statement, gl::StrSpan) {
            if (gl::equalSpans(statement, gl::StrSpan("(in[int_0_lev_2_1,1])")))
                admittedInnerTyping = true;
            if (gl::equalSpans(statement, gl::StrSpan("(in[int_0_lev_2_0,1])")))
                admittedOuterTyping = true;
        });
        ASSERT_EQ(admittedInnerTyping, outerDemand);
        ASSERT_EQ(admittedOuterTyping, outerDemand);
        ASSERT_EQ(output.orSources.count(), outerDemand ? 1 : 0);
        ASSERT_EQ(((memory).pendingOrReleases).count(), outerDemand ? 1 : 0);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapOrdis2).empty());
    }
}

// ---------------------------------------------------------------------------
// The induction hypothesis's missing expression as an OR demand
// (D-575).
// ---------------------------------------------------------------------------

namespace {

    /// @brief Span over a NUL-terminated literal (no terminator). `StrSpan`
    ///        has no `const char*` constructor: a literal converts through a
    ///        temporary `std::string`, which dies with its full expression.
    ///
    /// @param text The literal.
    /// @return The span.
    gl::StrSpan literalSpan(const char* text) {
        return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
    }

    /// @brief Clears the process-wide demand-built rule registry on entry
    ///        and exit.
    struct FreeOrRegistryGuard {
        FreeOrRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
        ~FreeOrRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    };

    /// @brief Register an OR-headed demand-built rule whose head
    ///        `(or93[9,10])` has two typed variables, so every `or93`
    ///        instance is a free disjunction.
    ///
    /// @return True when the registry took the rule.
    bool registerFreeOr93() {
        static const char text[] = "(>[9](in[9,1])(>[10](in[10,1])(or93[9,10])))";
        const auto at = [](const char* piece) { return static_cast<int32_t>(std::strstr(text, piece) - text); };
        gl::DemandBuiltRule rule;
        rule.kind = gl::DemandBuiltKind::OrHead;
        rule.textLength = static_cast<int32_t>(std::strlen(text));
        std::memcpy(rule.text, text, static_cast<std::size_t>(rule.textLength));
        rule.head = gl::DemandBuiltSlice{ at("(or93["), 12 };
        rule.boundCount = 2;
        rule.bound[0] = gl::DemandBuiltSlice{ at("[9]") + 1, 1 };
        rule.bound[1] = gl::DemandBuiltSlice{ at("[10]") + 1, 2 };
        return gl::DemandBuiltRuleRegistry::instance().add(rule);
    }

    /// @brief Register the synthetic 4-argument compound `preorder94` and the
    ///        3-argument `short94` in a Peano fixture (the test_memory seed
    ///        pattern) and compile their packages.
    ///
    /// @param analyzer The fixture.
    void seedHypothesisDemandDefinitions(gl::tests::ProverFixture& analyzer) {
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder94"] =
            gl::LogicalEntity("existence", { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
                "(preorder94[u_1,u_2,u_4,u_5])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["short94"] =
            gl::LogicalEntity("existence", { "(in[w1,u_1])" }, "(short94[u_1,u_2,u_3])", 3);
        analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    }

    /// @brief The ordis2 demand records of a ground text at a scope; empty
    ///        when the key was never minted.
    ///
    /// @param m     The block.
    /// @param text  The ground text.
    /// @param scope The scope name.
    /// @return The decoded record set.
    gl::AdmissionOrdis2ValueSet hypothesisDemandsAt(const gl::Memory& m, const std::string& text,
            const std::string& scope) {
        int64_t pk = 0;
        if (!gl::lookupTemplateKey(m.templateInterner, m.nameMap, text, scope, pk))
            return gl::AdmissionOrdis2ValueSet(gl::DecodedAdmissionOrdis2ValueLess{ &m.ruleInterner });
        return gl::admissionOrdis2RecordsAt(m.overallHashMemory.admissionMapOrdis2, pk, m.ruleInterner);
    }

} // namespace

// A premise is fully bound when each of its arguments lies in the chain's
// sorted fixed-argument run; one variable makes it unbound.
TEST(ordis2, fully_bound_element_matrix) {
    const gl::StrSpan fixed[5] = { literalSpan("1"), literalSpan("4"), literalSpan("7"), literalSpan("9"),
        literalSpan("int_0_lev_2_6") };
    ASSERT_TRUE(gl::AdmissionMemory::fullyBoundElement(literalSpan("(preorder[1,4,7,int_0_lev_2_6])"), fixed, 5));
    ASSERT_TRUE(gl::AdmissionMemory::fullyBoundElement(literalSpan("!(=[int_0_lev_2_6,9])"), fixed, 5));
    ASSERT_TRUE(gl::AdmissionMemory::fullyBoundElement(literalSpan("(preorder[1,4,7,9])"), fixed, 5));
    ASSERT_FALSE(gl::AdmissionMemory::fullyBoundElement(literalSpan("(in3[12,int_0_lev_2_6,9,4])"), fixed, 5));
    ASSERT_FALSE(gl::AdmissionMemory::fullyBoundElement(literalSpan("(preorder[1,4,7,int_0_lev_2_60])"), fixed, 5));
    ASSERT_FALSE(gl::AdmissionMemory::fullyBoundElement(literalSpan("(preorder[1,4,7,9])"), fixed, 3));
}

// The hypothesis's missing expression is written as a ground demand at its
// scope, with the hypothesis rule as source and no levels; the same premise
// known at the scope or at an ancestor, or outside the park-key language,
// files nothing. Knowledge at a sibling scope does not count.
TEST(prover, hypothesis_or_demand_files_only_a_missing_eligible_premise) {
    gl::tests::ProverFixture analyzer("Peano");
    seedHypothesisDemandDefinitions(analyzer);
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    const gl::NameId scopeId = m.nameMap.encodePush(gl::NameMap::MAIN_ID, std::string("is_(in3[marker,5,1,4])_9"));
    const gl::NameId siblingId = m.nameMap.encodePush(gl::NameMap::MAIN_ID, std::string("is_(in3[marker,5,1,4])_8"));
    const std::string scope = m.nameMap.decode(scopeId);
    m.recursionAuxyImplId = m.ruleInterner.encode("(>[11](in3[11,u_5,u_1,u_4])(preorder94[u_1,u_2,11,u_5]))");
    m.recursionProductImplId = m.ruleInterner.encode("(>[12](in3[12,u_5,u_1,u_5])(preorder94[u_1,u_2,12,u_5]))");
    const auto known = [&](const char* text, gl::NameId at) {
        gl::upsertStatementKey(m.intKnownStatements, gl::packStatementKey(m.nameMap.encode(text), at), true);
    };

    analyzer.admissionMemory.fileHypothesisOrDemand(m, literalSpan("(preorder94[1,2,9,5])"),
        gl::StrSpan(scope), m.recursionAuxyImplId);
    const gl::AdmissionOrdis2ValueSet filed = hypothesisDemandsAt(m, "(preorder94[1,2,9,5])", scope);
    ASSERT_EQ(filed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(filed.begin()->sourceImplId, m.recursionAuxyImplId);
    ASSERT_TRUE(filed.begin()->levels.empty());
    ASSERT_TRUE(hypothesisDemandsAt(m, "(preorder94[1,2,9,5])", "main").empty());
    // A second hypothesis rule adds its own record under the same key.
    analyzer.admissionMemory.fileHypothesisOrDemand(m, literalSpan("(preorder94[1,2,9,5])"),
        gl::StrSpan(scope), m.recursionProductImplId);
    ASSERT_EQ(hypothesisDemandsAt(m, "(preorder94[1,2,9,5])", scope).size(), static_cast<std::size_t>(2));
    ASSERT_EQ(m.overallHashMemory.admissionMapOrdis2.count(), 1);

    known("(preorder94[1,2,9,6])", scopeId);
    known("(preorder94[1,2,9,7])", gl::NameMap::MAIN_ID);
    known("(preorder94[1,2,9,8])", siblingId);
    for (const char* premise : { "(preorder94[1,2,9,6])", "(preorder94[1,2,9,7])", "(short94[1,2,9])",
            "(=[9,5])", "!(=[9,5])" })
        analyzer.admissionMemory.fileHypothesisOrDemand(m, literalSpan(premise), gl::StrSpan(scope),
            m.recursionAuxyImplId);
    ASSERT_EQ(m.overallHashMemory.admissionMapOrdis2.count(), 1);
    analyzer.admissionMemory.fileHypothesisOrDemand(m, literalSpan("(preorder94[1,2,9,8])"),
        gl::StrSpan(scope), m.recursionAuxyImplId);
    ASSERT_EQ(hypothesisDemandsAt(m, "(preorder94[1,2,9,8])", scope).size(), static_cast<std::size_t>(1));
    ASSERT_EQ(m.overallHashMemory.admissionMapOrdis2.count(), 2);
}

// An OR already parked under the missing expression at the demand's scope is
// woken: its park key is erased, the statement un-known and re-deposited on
// the absorb's output channel while an absorb runs. The same OR parked at a
// sibling scope stays parked.
TEST(prover, hypothesis_or_demand_wakes_the_or_parked_at_its_scope_only) {
    gl::tests::ProverFixture analyzer("Peano");
    seedHypothesisDemandDefinitions(analyzer);
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    const gl::NameId scopeId = m.nameMap.encodePush(gl::NameMap::MAIN_ID, std::string("is_(in3[marker,5,1,4])_9"));
    const gl::NameId siblingId = m.nameMap.encodePush(gl::NameMap::MAIN_ID, std::string("is_(in3[marker,5,1,4])_8"));
    const std::string scope = m.nameMap.decode(scopeId);
    const std::string sibling = m.nameMap.decode(siblingId);
    analyzer.canonicalizer.initializeCanonicalScope(m, scopeId);
    analyzer.canonicalizer.initializeCanonicalScope(m, siblingId);
    m.recursionAuxyImplId = m.ruleInterner.encode("(>[11](in3[11,u_5,u_1,u_4])(preorder94[u_1,u_2,11,u_5]))");
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    const int32_t orId = m.valueInterner.encode("(or94[9,5])");
    const int lv[] = { 0 };
    const int64_t pkScope = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,5])", scope);
    const int64_t pkSibling = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,5])", sibling);
    gl::insertRejectedOrdisIdsBlob(m.overallHashMemory.rejectedMapOrdis2, pkScope, orId, lv, 1, m.valueInterner, tArena);
    gl::insertRejectedOrdisIdsBlob(m.overallHashMemory.rejectedMapOrdis2, pkSibling, orId, lv, 1, m.valueInterner, tArena);
    const gl::NameId orName = m.nameMap.encode("(or94[9,5])");
    gl::upsertStatementKey(m.intKnownStatements, gl::packStatementKey(orName, scopeId), true);
    gl::upsertStatementKey(m.intKnownStatements, gl::packStatementKey(orName, siblingId), true);

    m.replayMailDuringAbsorb = &m.nextIterationInternalMail;
    analyzer.admissionMemory.fileHypothesisOrDemand(m, literalSpan("(preorder94[1,2,9,5])"),
        gl::StrSpan(scope), m.recursionAuxyImplId);
    m.replayMailDuringAbsorb = nullptr;

    ASSERT_EQ(hypothesisDemandsAt(m, "(preorder94[1,2,9,5])", scope).size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(m.overallHashMemory.rejectedMapOrdis2.lookup(pkScope) == 0);
    ASSERT_TRUE(m.overallHashMemory.rejectedMapOrdis2.lookup(pkSibling) != 0);
    ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ orName, scopeId }) == nullptr);
    ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ orName, siblingId }) != nullptr);
    ASSERT_TRUE(m.sameIterationInternalMail.statementsEmpty());
    const auto rows = gl::decodeInternalMailStatements(m.nextIterationInternalMail, m.nameMap);
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(rows[0].first.original == "(or94[9,5])");
    ASSERT_TRUE(rows[0].first.validityName == scope);
    ASSERT_EQ(rows[0].second, (std::set<int>{ 0 }));
}

// At main the hypothesis's missing expressions are its premises with only
// fixed arguments: each is filed as a ground demand at main when it can key
// an OR park; a premise with a bound variable, or an equality, files nothing.
TEST(prover, hypothesis_demands_at_main_file_the_fixed_premises) {
    gl::tests::ProverFixture analyzer("Peano");
    seedHypothesisDemandDefinitions(analyzer);
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    m.recursionAuxyImplId = m.ruleInterner.encode(
        "(>[11](in3[11,u_5,u_9,u_4])(>[](preorder94[u_1,u_2,11,u_5])(>[]!(=[u_9,u_5])(>[](preorder94[u_1,u_2,u_9,u_5])(d[11])))))");
    const gl::StrSpan premises[4] = { literalSpan("(in3[11,u_5,u_9,u_4])"), literalSpan("(preorder94[u_1,u_2,11,u_5])"),
        literalSpan("!(=[u_9,u_5])"), literalSpan("(preorder94[u_1,u_2,u_9,u_5])") };
    analyzer.admissionMemory.fileHypothesisDemandsAtMain(m, premises, 4, m.recursionAuxyImplId);
    ASSERT_EQ(m.overallHashMemory.admissionMapOrdis2.count(), 1);
    const gl::AdmissionOrdis2ValueSet filed = hypothesisDemandsAt(m, "(preorder94[1,2,9,5])", "main");
    ASSERT_EQ(filed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(filed.begin()->sourceImplId, m.recursionAuxyImplId);
    ASSERT_TRUE(filed.begin()->levels.empty());
}

// A matched demand belongs to the induction hypothesis when one of its
// records has a hypothesis rule of the block as source; another rule's record
// does not count (D-575).
TEST(prover, induction_hypothesis_demanded_reads_the_record_sources) {
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t ordinaryRule = m.ruleInterner.encode("(>[]dummy(d[1]))");
    const int32_t hypothesisRule = m.ruleInterner.encode("(>[]hypothesis(h[1]))");
    m.recursionProductImplId = hypothesisRule;
    const int lv[] = { 0 };
    const int64_t ordinaryKey = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,5])", "main");
    const int64_t sharedKey = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,6])", "main");
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, ordinaryKey, ordinaryRule, lv, 1,
        m.ruleInterner, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, sharedKey, ordinaryRule, lv, 1,
        m.ruleInterner, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, sharedKey, hypothesisRule, nullptr, 0,
        m.ruleInterner, tArena);
    gl::ScratchScope frame(tArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> keys(&tArena, &dirty);
    keys.push_back(ordinaryKey);
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemanded(m, keys, tArena));
    keys.push_back(sharedKey);
    ASSERT_TRUE(gl::CaseProcessor::inductionHypothesisDemanded(m, keys, tArena));
    m.recursionProductImplId = 0;
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemanded(m, keys, tArena));
}

// The hypothesis demands a ground disjunct at a scope when that exact demand
// key holds a hypothesis record. A text never interned, a key without demand
// records and another rule's record are no such demand
// (D-727).
TEST(prover, induction_hypothesis_demanded_at_reads_the_exact_key) {
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::StrSpan text = literalSpan("(preorder94[1,2,9,5])");
    const gl::StrSpan main = literalSpan("main");
    m.recursionAuxyImplId = m.ruleInterner.encode("(>[]hypothesis(h[1]))");
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemandedAt(m, text, main, tArena));
    const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,5])", "main");
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemandedAt(m, text, main, tArena));
    const int lv[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, key,
        m.ruleInterner.encode("(>[]dummy(d[1]))"), lv, 1, m.ruleInterner, tArena);
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemandedAt(m, text, main, tArena));
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, key, m.recursionAuxyImplId,
        nullptr, 0, m.ruleInterner, tArena);
    ASSERT_TRUE(gl::CaseProcessor::inductionHypothesisDemandedAt(m, text, main, tArena));
    ASSERT_FALSE(gl::CaseProcessor::inductionHypothesisDemandedAt(m, literalSpan("(preorder94[1,2,9,6])"),
        main, tArena));
}

// A rule demands a disjunct for a goal of the block when a record of the
// exact demand key has a source rule whose head, without its u_ prefixes,
// is a goal at the demand scope or an ancestor. A text never interned, a key
// without records and a rule whose head is no goal on the chain are no such
// demand (D-751).
TEST(prover, goal_rule_demanded_at_reads_the_source_head) {
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::StrSpan text = literalSpan("(preorder94[1,2,9,5])");
    const gl::StrSpan main = literalSpan("main");
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(m, text, main, tArena));
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, "goal94_case");
    const std::string childText = m.nameMap.decode(child);
    const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder94[1,2,9,5])", childText);
    const gl::StrSpan childName(childText.data(), static_cast<int32_t>(childText.size()));
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(m, text, childName, tArena));
    const int lv[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, key,
        m.ruleInterner.encode("(>[](preorder94[u_1,u_2,u_9,u_5])(goal94[u_9,u_5]))"), lv, 1,
        m.ruleInterner, tArena);
    // The head (goal94[9,5]) is no goal yet.
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(m, text, childName, tArena));
    const gl::NameId goal = m.nameMap.encode("(goal94[9,5])");
    // A goal at a scope off the chain does not count.
    const gl::NameId sibling = m.nameMap.encodePush(gl::NameMap::MAIN_ID, "goal94_other");
    m.intToBeProved.assignSet(gl::packStatementKey(goal, sibling), nullptr, 0);
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(m, text, childName, tArena));
    // A goal at main, an ancestor of the demand scope, does.
    m.intToBeProved.assignSet(gl::packStatementKey(goal, gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_TRUE(gl::CaseProcessor::goalRuleDemandedAt(m, text, childName, tArena));
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(m, literalSpan("(preorder94[1,2,9,6])"),
        childName, tArena));
}

// A source rule spelled with rule variables, a theorem of the store, demands
// a disjunct for a goal when the rule has one instance in which a premise of
// the demand's sign and operator is the demand, the head is a goal at the
// demand scope or an ancestor, and every other premise, the anchor premise
// included, is a statement known at the demand scope or an ancestor; a
// positive equality of one value holds without a statement
// (D-1056).
TEST(prover, goal_rule_demanded_at_binds_a_head_with_rule_variables) {
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    // Where a goal or a statement sits: main (an ancestor of the demand
    // scope), the demand's own scope (a child of main), or a sibling scope
    // off the chain.
    enum class At { Main, Child, Sibling };
    struct Placed { const char* text; At at; };
    // A fresh block with the demand (strictOrder94[1,4,7,20]) at the child
    // scope, one demand record per rule, the goals, the known statements
    // (encoded and known) and the statements that are encoded but not known;
    // the answer.
    const auto demanded = [&tArena](const std::vector<std::string>& rules, const std::vector<Placed>& goals,
        const std::vector<Placed>& known, const std::vector<Placed>& unknown) -> bool {
        gl::Memory m;
        ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
        const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, "goal94_case");
        const gl::NameId sibling = m.nameMap.encodePush(gl::NameMap::MAIN_ID, "goal94_other");
        const auto scopeOf = [&](At at) {
            return at == At::Main ? gl::NameMap::MAIN_ID : at == At::Child ? child : sibling;
        };
        const std::string childText = m.nameMap.decode(child);
        const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(strictOrder94[1,4,7,20])",
            childText);
        const int lv[] = { 0 };
        for (const std::string& rule : rules)
            gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, key,
                m.ruleInterner.encode(rule), lv, 1, m.ruleInterner, tArena);
        for (const Placed& goal : goals)
            m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode(goal.text), scopeOf(goal.at)),
                nullptr, 0);
        const auto encode = [&](const Placed& statement) {
            const gl::NameId scopeId = scopeOf(statement.at);
            const std::string scopeText = m.nameMap.decode(scopeId);
            m.intEncodedStatements.push_back(gl::encodeExpression(literalSpan(statement.text),
                gl::StrSpan(scopeText.data(), static_cast<int32_t>(scopeText.size())), m.nameMap, 0, scopeId));
            return gl::StatementKey{ m.nameMap.encode(statement.text), scopeId };
        };
        for (const Placed& statement : known) {
            const gl::StatementKey statementKey = encode(statement);
            m.intKnownStatements.insert(statementKey, gl::StatementFlags{ true, false });
            m.intStatementLevelsMap.assignSet(statementKey, lv, 1);
        }
        for (const Placed& statement : unknown) encode(statement);
        return gl::CaseProcessor::goalRuleDemandedAt(m, literalSpan("(strictOrder94[1,4,7,20])"),
            gl::StrSpan(childText.data(), static_cast<int32_t>(childText.size())), tArena);
    };
    // A theorem over the anchor with the given demanded premise and head: the
    // premise (strictOrder94[1,4,13,10]) binds 13 to 7 and 10 to 20.
    const std::string chain = "(>[1,2,3,4](Anchor94[1,2,3,4])(>[9,10](in2[9,10,3])"
        "(>[11,12](agree94[1,4,9,11,12])(>[13]";
    const auto theorem = [&chain](const char* premise, const char* head) {
        return chain + premise + "(>[14](in2[13,14,11])" + head + ")))))";
    };
    const std::string rule = theorem("(strictOrder94[1,4,13,10])", "(in2[13,14,12])");
    // The instance 2 = 2, 3 = 3, 9 = 19, 11 = 30, 14 = 8 and 12 = 21 of the
    // other premises, known at main, and the goal its head reads.
    const Placed anchor{ "(Anchor94[1,2,3,4])", At::Main };
    const Placed member{ "(in2[19,20,3])", At::Main };
    const Placed agreement{ "(agree94[1,4,19,30,21])", At::Main };
    const Placed value{ "(in2[7,8,30])", At::Main };
    const std::vector<Placed> full = { anchor, member, agreement, value };
    const std::vector<Placed> goalAtMain = { { "(in2[7,8,21])", At::Main } };

    // The full instance with the goal at main: true.
    ASSERT_TRUE(demanded({ rule }, goalAtMain, full, {}));
    // One premise's statement known at the demand's own scope, on the chain: true.
    ASSERT_TRUE(demanded({ rule }, goalAtMain, { anchor, member, agreement, { "(in2[7,8,30])", At::Child } }, {}));
    // The goal at the demand's own scope: true.
    ASSERT_TRUE(demanded({ rule }, { { "(in2[7,8,21])", At::Child } }, full, {}));
    // The anchor premise without its statement: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { member, agreement, value }, {}));
    // The premise (in2[9,10,3]) without its statement: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, agreement, value }, {}));
    // The premise (agree94[1,4,9,11,12]) without its statement: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, member, value }, {}));
    // The premise (in2[13,14,11]) without its statement: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, member, agreement }, {}));
    // A premise's statement known only at the sibling scope, off the chain: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, member, agreement, { "(in2[7,8,30])", At::Sibling } }, {}));
    // A premise's statement encoded but not known: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, member, agreement }, { value }));
    // The pieces present but not as one instance: 11 is 30 in agree94 and 31 in in2: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { anchor, member, agreement, { "(in2[7,8,31])", At::Main } }, {}));
    // An anchor statement with 5 where the demand bound the variable 1 to 1: false.
    ASSERT_FALSE(demanded({ rule }, goalAtMain, { { "(Anchor94[5,2,3,4])", At::Main }, member, agreement, value },
        {}));

    // No goal: false.
    ASSERT_FALSE(demanded({ rule }, {}, full, {}));
    // The goal only at the sibling scope, off the demand scope's chain: false.
    ASSERT_FALSE(demanded({ rule }, { { "(in2[7,8,21])", At::Sibling } }, full, {}));
    // A goal with 5 where the demand bound the variable 13 to 7: false.
    ASSERT_FALSE(demanded({ rule }, { { "(in2[5,8,21])", At::Main } }, full, {}));
    // Only the negated goal: false.
    ASSERT_FALSE(demanded({ rule }, { { "!(in2[7,8,21])", At::Main } }, full, {}));
    // Only a goal of another operator: false.
    ASSERT_FALSE(demanded({ rule }, { { "(in3[7,8,21])", At::Main } }, full, {}));
    // A head with rule variables is not read as spelled: a goal whose text
    // equals the head's text, variable numbers taken as names, is no fit.
    ASSERT_FALSE(demanded({ rule }, { { "(in2[13,14,12])", At::Main } }, full, {}));
    // A negated head and the negated goal with the full instance: true.
    const std::string negatedHead = theorem("(strictOrder94[1,4,13,10])", "!(in2[13,14,12])");
    ASSERT_TRUE(demanded({ negatedHead }, { { "!(in2[7,8,21])", At::Main } }, full, {}));

    // A repeated head variable the demand bound to 7 needs 7 in both places.
    const std::string boundTwice = theorem("(strictOrder94[1,4,13,10])", "(pair94[13,13])");
    ASSERT_FALSE(demanded({ boundTwice }, { { "(pair94[7,8])", At::Main } }, full, {}));
    ASSERT_TRUE(demanded({ boundTwice }, { { "(pair94[7,7])", At::Main } }, full, {}));
    // A repeated head variable the demand left open takes one value of the
    // goal, which the premise (in2[13,14,11]) must then hold.
    const std::string openTwice = theorem("(strictOrder94[1,4,13,10])", "(pair94[14,14])");
    const std::vector<Placed> atFive = { anchor, member, agreement, { "(in2[7,5,30])", At::Main } };
    ASSERT_FALSE(demanded({ openTwice }, { { "(pair94[5,6])", At::Main } }, atFive, {}));
    ASSERT_TRUE(demanded({ openTwice }, { { "(pair94[5,5])", At::Main } }, atFive, {}));
    // The goal's value 5 for 14 against the statement (in2[7,8,30]): false.
    ASSERT_FALSE(demanded({ openTwice }, { { "(pair94[5,5])", At::Main } }, full, {}));
    // A head of a fixed name and variables: the goal must hold the name.
    const std::string fixedName = theorem("(strictOrder94[1,4,13,10])", "(in2[13,14,u_21])");
    ASSERT_TRUE(demanded({ fixedName }, goalAtMain, full, {}));
    ASSERT_FALSE(demanded({ fixedName }, { { "(in2[7,8,22])", At::Main } }, full, {}));

    // No premise of the demand's operator: false.
    ASSERT_FALSE(demanded({ theorem("(lessEq94[1,4,13,10])", "(in2[13,14,12])") }, goalAtMain, full, {}));
    // Only a premise of the demand's operator with the other sign: false.
    ASSERT_FALSE(demanded({ theorem("!(strictOrder94[1,4,13,10])", "(in2[13,14,12])") }, goalAtMain, full, {}));
    // A premise whose fixed argument u_2 differs from the demand's 1 does not bind: false.
    ASSERT_FALSE(demanded({ theorem("(strictOrder94[u_2,4,13,10])", "(in2[13,14,12])") }, goalAtMain, full, {}));

    // Two premises of the demand's shape, 13 below 10 and 15 below 13, the
    // head over 15. As the demanded premise the first needs the statement
    // (strictOrder94[1,4,7,7]); the second binds 15 to 7 and 13 to 20 and
    // needs (strictOrder94[1,4,20,10]) with the same 10 as (in2[9,10,3]).
    const std::string twoPremises = chain + "(strictOrder94[1,4,13,10])(>[15](strictOrder94[1,4,15,13])"
        "(>[14](in2[15,14,11])(in2[15,14,12])))))))";
    const Placed member25{ "(in2[19,25,3])", At::Main };
    ASSERT_TRUE(demanded({ twoPremises }, goalAtMain,
        { anchor, member25, agreement, value, { "(strictOrder94[1,4,20,25])", At::Main } }, {}));
    // Neither premise gives an instance: false.
    ASSERT_FALSE(demanded({ twoPremises }, goalAtMain, { anchor, member25, agreement, value }, {}));

    // A positive equality premise (=[13,15]) with 15 read from (in2[15,14,11]).
    const std::string equality = chain + "(strictOrder94[1,4,13,10])(>[14,15](in2[15,14,11])"
        "(>[](=[13,15])(in2[13,14,12])))))))";
    // Both arguments 7: it holds without a statement: true.
    ASSERT_TRUE(demanded({ equality }, goalAtMain, full, {}));
    // The arguments 7 and 6 need the statement (=[7,6]): false without it, true with it.
    const std::vector<Placed> atSix = { anchor, member, agreement, { "(in2[6,8,30])", At::Main } };
    ASSERT_FALSE(demanded({ equality }, goalAtMain, atSix, {}));
    ASSERT_TRUE(demanded({ equality }, goalAtMain,
        { anchor, member, agreement, { "(in2[6,8,30])", At::Main }, { "(=[7,6])", At::Main } }, {}));
    // A positive equality between two variables no other premise names holds
    // at one common value: true.
    const std::string looseEquality = chain + "(strictOrder94[1,4,13,10])(>[14](in2[13,14,11])"
        "(>[15,16](=[15,16])(in2[13,14,12])))))))";
    ASSERT_TRUE(demanded({ looseEquality }, goalAtMain, full, {}));

    // A premise that shares no open variable with the others, (other94[16])
    // with two fitting statements: the first decides, true with the rest of
    // the instance, false without it.
    const std::string independent = "(>[1,2,3,4](Anchor94[1,2,3,4])(>[16](other94[16])(>[9,10](in2[9,10,3])"
        "(>[11,12](agree94[1,4,9,11,12])(>[13](strictOrder94[1,4,13,10])(>[14](in2[13,14,11])"
        "(in2[13,14,12])))))))";
    const Placed other40{ "(other94[40])", At::Main };
    const Placed other41{ "(other94[41])", At::Main };
    ASSERT_TRUE(demanded({ independent }, goalAtMain, { anchor, other40, other41, member, agreement, value }, {}));
    ASSERT_FALSE(demanded({ independent }, goalAtMain, { anchor, other40, other41, member, agreement }, {}));

    // A key with two records, a rule in the block's names whose head is no
    // goal and the theorem with its instance: true.
    const std::string blockRule = "(>[](strictOrder94[u_1,u_4,u_7,u_20])(goal94[u_7,u_20]))";
    ASSERT_FALSE(demanded({ blockRule }, goalAtMain, full, {}));
    ASSERT_TRUE(demanded({ blockRule, rule }, goalAtMain, full, {}));
}

// A source rule whose other premises hold more open variables than eight
// premises of the widest arity can (8 x 21 = 168) is read whole
// (D-1107): eighteen premises of ten fresh
// variables each, 180 variables, all fitting one statement known at main,
// demand the disjunct for the goal its head reads; without that statement, no
// demand. Two-letter names keep the rule's text inside one 2,048-byte page of
// the interners.
TEST(prover, goal_rule_demanded_at_reads_a_rule_of_one_hundred_eighty_variables) {
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    std::string rule = "(>[1,2,3,4](Anchor94[1,2,3,4])(>[10,13](strictOrder94[1,4,13,10])";
    int32_t variableN = 0;
    for (int32_t k = 0; k < 18; ++k) {
        std::string variables;
        for (int32_t j = 0; j < 10; ++j) {
            if (j > 0) variables += ",";
            variables += std::string(1, static_cast<char>('a' + k)) + std::to_string(j);
            ++variableN;
        }
        rule += "(>[" + variables + "](wide94[" + variables + "])";
    }
    rule += "(goal94[13,10])" + std::string(20, ')');
    ASSERT_TRUE(variableN > gl::ExecutionParameters::MAX_EXPRESSIONS * gl::ExecutionParameters::MAX_ARITY);
    ASSERT_TRUE(rule.size() < 2048u);
    const auto demanded = [&tArena, &rule](bool wideKnown) -> bool {
        gl::Memory m;
        ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
        const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, "goal94_case");
        const std::string childText = m.nameMap.decode(child);
        const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(strictOrder94[1,4,7,20])",
            childText);
        const int lv[] = { 0 };
        gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, key,
            m.ruleInterner.encode(rule), lv, 1, m.ruleInterner, tArena);
        m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode("(goal94[7,20])"),
            gl::NameMap::MAIN_ID), nullptr, 0);
        std::vector<std::string> known = { "(Anchor94[1,2,3,4])" };
        if (wideKnown) known.push_back("(wide94[a,b,c,d,e,f,g,h,i,j])");
        for (const std::string& text : known) {
            m.intEncodedStatements.push_back(gl::encodeExpression(gl::StrSpan(text), literalSpan("main"),
                m.nameMap, 0, gl::NameMap::MAIN_ID));
            const gl::StatementKey statementKey{ m.nameMap.encode(text), gl::NameMap::MAIN_ID };
            m.intKnownStatements.insert(statementKey, gl::StatementFlags{ true, false });
            m.intStatementLevelsMap.assignSet(statementKey, lv, 1);
        }
        return gl::CaseProcessor::goalRuleDemandedAt(m, literalSpan("(strictOrder94[1,4,7,20])"),
            gl::StrSpan(childText.data(), static_cast<int32_t>(childText.size())), tArena);
    };
    ASSERT_TRUE(demanded(true));
    ASSERT_FALSE(demanded(false));
}

// A demand of the induction hypothesis opens its OR at deposit like any
// demand, its disjunct first, a free disjunction included; the fresh cohort
// is recorded for the release below an unsettled induction scope (D-575,
// D-727).
TEST(prover, ordis2_route_c_marks_a_hypothesis_demanded_cohort) {
    const FreeOrRegistryGuard guard;
    ASSERT_TRUE(registerFreeOr93());
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or93[u_4,u_5])",
                       { "(preorder93[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder93"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder93[u_1,u_2,u_4,u_5])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    memory.intToBeProved.assignSet(gl::packStatementKey(
        memory.nameMap.encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID), nullptr, 0);
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    int seedLv[1] = { 0 };

    memory.recursionProductImplId = memory.ruleInterner.encode(
        "(>[11,12](in3[12,11,u_9,u_5])(>[](preorder93[u_1,u_2,u_4,u_5])(h[11])))");
    const int64_t demandPk = gl::mintTemplateKey(memory.templateInterner, memory.nameMap,
        "(preorder93[1,2,4,5])", "main");
    gl::insertAdmissionOrdis2IdsBlob(memory.overallHashMemory.admissionMapOrdis2, demandPk,
        memory.recursionProductImplId, nullptr, 0, memory.ruleInterner, tArena);

    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor,
        literalSpan("(or93[u_4,u_5])"), wi, memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false, seedLv, 1, /*allowOrProbe=*/true);

    const int32_t cohortId = gl::mintOrCohortId(memory.lbStateInterner,
        memory.lbStateInterner.encode(gl::StrSpan("main", 4)),
        memory.lbStateInterner.encode(literalSpan("(or93[4,5])")));
    ASSERT_TRUE(memory.orDisjunctCount.lookup(cohortId) != 0);
    ASSERT_TRUE(memory.pendingOrReleases.lookup(cohortId) != 0);
    ASSERT_TRUE(memory.lbMemory.hypothesisOrCohorts.lookup(cohortId) != 0);
    const int32_t* starter = memory.orStarterPick.find(cohortId);
    ASSERT_TRUE(starter != nullptr);
    ASSERT_TRUE(memory.lbStateInterner.decode(*starter) == std::string("((preorder93[1,2,4,5]))"));
}

// Another rule's demand for a disjunct of a free disjunction opens no case
// split: the OR parks under its disjuncts' ground texts
// (D-727).
TEST(prover, ordis2_route_c_parks_a_free_disjunction_without_a_hypothesis_demand) {
    const FreeOrRegistryGuard guard;
    ASSERT_TRUE(registerFreeOr93());
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::WorkInstruction wi(&lb);
    buildOrInstruction(wi, "(or93[u_4,u_5])",
                       { "(preorder93[u_1,u_2,u_4,u_5])", "(=[u_4,u_5])" });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder93"] =
        gl::LogicalEntity("existence",
            { "(in[w1,u_1])", "(in3[u_4,w1,u_5,u_2])" },
            "(preorder93[u_1,u_2,u_4,u_5])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    memory.intToBeProved.assignSet(gl::packStatementKey(
        memory.nameMap.encode("(freeze_goal[1])"), gl::NameMap::MAIN_ID), nullptr, 0);
    gl::CollectedArena collected(&lb);
    gl::NewVarStore newVarMap(&lb);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    int seedLv[1] = { 0 };

    const int64_t demandPk = gl::mintTemplateKey(memory.templateInterner, memory.nameMap,
        "(preorder93[1,2,4,5])", "main");
    gl::insertAdmissionOrdis2IdsBlob(memory.overallHashMemory.admissionMapOrdis2, demandPk,
        memory.ruleInterner.encode("(>[]dummy(d[1]))"), seedLv, 1, memory.ruleInterner, tArena);

    gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(analyzer.disintegrationProcessor,
        literalSpan("(or93[u_4,u_5])"), wi, memory, 0, collected, newVarMap, gl::StrSpan("main", 4),
        /*trackHistoryLocal=*/true, /*allowOrDisintegration=*/false, seedLv, 1, /*allowOrProbe=*/true);

    const int32_t cohortId = gl::mintOrCohortId(memory.lbStateInterner,
        memory.lbStateInterner.encode(gl::StrSpan("main", 4)),
        memory.lbStateInterner.encode(literalSpan("(or93[4,5])")));
    ASSERT_TRUE(memory.orDisjunctCount.lookup(cohortId) == 0);
    ASSERT_TRUE(memory.pendingOrReleases.lookup(cohortId) == 0);
    // Parked under the demanded disjunct's ground text, the demand's own key.
    const int32_t parked = memory.overallHashMemory.rejectedMapOrdis2.lookup(demandPk);
    ASSERT_TRUE(parked != 0);
    ASSERT_EQ(memory.overallHashMemory.rejectedMapOrdis2.runLen(parked), 1);
    // The demand stays for other sources.
    ASSERT_TRUE(memory.overallHashMemory.admissionMapOrdis2.lookup(demandPk) != 0);
}

// The wake of a parked free disjunction needs the induction hypothesis's
// demand. For another rule's demand the free OR stays filed and is not
// re-deposited, while a derived OR filed under the same key wakes; the
// hypothesis's demand wakes the free OR (D-727).
TEST(prover, revisit_rejected_ordis2_keeps_a_free_disjunction_parked) {
    gl::tests::ProverFixture analyzer("Peano");
    const FreeOrRegistryGuard guard;
    ASSERT_TRUE(registerFreeOr93());
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::StrSpan leaf = literalSpan("(preorder93[1,2,4,5])");
    const gl::StrSpan main = literalSpan("main");
    auto& parks = m.overallHashMemory.rejectedMapOrdis2;
    const int lv[] = { 0 };
    const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder93[1,2,4,5])", "main");
    gl::insertRejectedOrdisIdsBlob(parks, pk, m.valueInterner.encode("(or93[4,5])"), lv, 1,
        m.valueInterner, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, pk,
        m.ruleInterner.encode("(>[]dummy(d[1]))"), lv, 1, m.ruleInterner, tArena);
    const auto mailCount = [&]() {
        return gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap).size();
    };
    // Parked ORs are known local statements, the state a real park leaves.
    for (const char* parked : { "(or93[4,5])", "(or94[4,5])" })
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(parked), gl::NameMap::MAIN_ID), /*local=*/true);

    // Only the free OR under the key: the key is left as filed.
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(leaf, m, main);
    ASSERT_TRUE(parks.lookup(pk) != 0);
    ASSERT_EQ(parks.runLen(parks.lookup(pk)), 1);
    ASSERT_EQ(mailCount(), static_cast<std::size_t>(0));

    // A derived OR under the same key wakes; the free OR stays filed.
    gl::insertRejectedOrdisIdsBlob(parks, pk, m.valueInterner.encode("(or94[4,5])"), lv, 1,
        m.valueInterner, tArena);
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(leaf, m, main);
    ASSERT_TRUE(parks.lookup(pk) != 0);
    ASSERT_EQ(parks.runLen(parks.lookup(pk)), 1);
    {
        const auto rows = gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap);
        ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
        ASSERT_TRUE(rows[0].first.original == "(or94[4,5])");
    }

    // The hypothesis's demand wakes the free OR.
    m.recursionAuxyImplId = m.ruleInterner.encode("(>[]hypothesis(h[1]))");
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, pk, m.recursionAuxyImplId,
        nullptr, 0, m.ruleInterner, tArena);
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(leaf, m, main);
    ASSERT_TRUE(parks.lookup(pk) == 0);
    ASSERT_EQ(mailCount(), static_cast<std::size_t>(2));
}

// `CaseProcessor::goalRuleDemanded` iterates every matched demand key, accepts
// exact and non-first canonical-equivalent goal-rule demand keys, and rejects
// ordinary non-goal demands and prepared-subgoal-only demands
// (D-1224).
TEST(prover, goal_rule_demanded_matches_exact_and_canonical_keys_and_rejects_non_goal_demands) {
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    const int lv[] = { 0 };
    const int64_t nonGoalPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(preorder94[1,2,9,5])", "main");
    const int64_t goalPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(preorder94[1,2,9,6])", "main");
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, nonGoalPk,
        m.ruleInterner.encode("(>[]dummy(d[1]))"), lv, 1, m.ruleInterner, tArena);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, goalPk,
        m.ruleInterner.encode("(>[](preorder94[u_1,u_2,u_9,u_6])(goal94[u_9,u_6]))"), lv, 1,
        m.ruleInterner, tArena);

    gl::PagedVector<int64_t> nonGoalOnly(&tArena, &dirty);
    nonGoalOnly.push_back(nonGoalPk);
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemanded(m, nonGoalOnly, tArena));

    // A prepared subgoal alone does not satisfy goalRuleDemanded.
    const int64_t preparedGoal = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(goal94[9,6])", "main");
    m.integrationPrepared.mint(preparedGoal);
    gl::PagedVector<int64_t> bothKeys(&tArena, &dirty);
    bothKeys.push_back(nonGoalPk);
    bothKeys.push_back(goalPk);
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemanded(m, bothKeys, tArena));

    // Promoting (goal94[9,6]) to an open goal makes goalPk match even when it
    // is the second key in the matched list.
    const gl::NameId goalId = m.nameMap.encode("(goal94[9,6])");
    m.intToBeProved.assignSet(gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_TRUE(gl::CaseProcessor::goalRuleDemanded(m, bothKeys, tArena));
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemanded(m, nonGoalOnly, tArena));
}

// Route (c) opens both a direct `OrHead` free disjunction and a D-1191
// disguised leaf-set free disjunction when an open-goal rule demands a
// disjunct, without marking `LbMemory::hypothesisOrCohorts`, while an ordinary
// non-goal demand still parks the disguised free disjunction
// (D-1224).
TEST(prover, ordis2_route_c_opens_free_and_disguised_free_disjunction_for_goal_rule_demand) {
    const FreeOrRegistryGuard guard;
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory& memory = analyzer.body;
    const std::string anchor = "(" + analyzer.anchorInfo.name + "[1,2,3,4,5,6])";
    memory.setExprKey(anchor);
    const std::string orCompact =
        analyzer.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    const std::string orAlt =
        analyzer.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,11,12]))");
    analyzer.definitions.syncStaticImage();
    const std::string orCore = orCompact.substr(0, orCompact.find('['));
    const std::string altCore = orAlt.substr(0, orAlt.find('['));
    const std::string rule = "(>[1,2,3,4,5,6]" + anchor
        + "(>[9](in[9,1])(>[10](in[10,1])" + orCompact + ")))";
    const int lv[] = { 0 };
    for (const std::string& text : { anchor, std::string("(implication9[])"),
             std::string("(in[a,1])"), std::string("(in[b,1])"),
             std::string("(in[c,1])"), std::string("(in[d,1])") }) {
        const gl::NameId id = memory.nameMap.encode(text);
        memory.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID },
            gl::StatementFlags{ true, false });
        memory.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, lv, 1);
    }
    ASSERT_TRUE(analyzer.rejectedSourceReplay.deferDemandBuiltRule(
        memory, gl::StrSpan(rule), literalSpan("(implication9[])")));
    memory.expandedImplications.mint(gl::LbStatePairKey{
        memory.lbStateInterner.encode(rule), memory.lbStateInterner.encode("main") });

    const std::string directUSig = orCore + "[u_1,u_4,u_a,u_b])";
    const std::string directSig = orCore + "[1,4,a,b])";
    const std::string disguisedUSig = altCore + "[u_1,u_4,u_a,u_b,u_b,u_a])";
    const std::string disguisedSig = altCore + "[1,4,a,b,b,a])";
    const std::string disguisedGoalUSig = altCore + "[u_1,u_4,u_c,u_d,u_d,u_c])";
    const std::string disguisedGoalSig = altCore + "[1,4,c,d,d,c])";
    const auto& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(directSig), memory, &analyzer.definitions));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(disguisedSig), memory));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(disguisedSig), memory, &analyzer.definitions));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(disguisedGoalSig), memory, &analyzer.definitions));

    memory.intToBeProved.assignSet(gl::packStatementKey(
        memory.nameMap.encode("(goal94[a,b])"), gl::NameMap::MAIN_ID), nullptr, 0);
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    // Non-goal demand must still park the disguised free disjunction.
    const int64_t nonGoalPk = gl::mintTemplateKey(memory.templateInterner, memory.nameMap,
        "(preorder[1,4,a,b])", "main");
    gl::insertAdmissionOrdis2IdsBlob(memory.overallHashMemory.admissionMapOrdis2, nonGoalPk,
        memory.ruleInterner.encode("(>[]dummy(d[1]))"), lv, 1, memory.ruleInterner, tArena);
    {
        gl::WorkInstruction wi(&lb);
        buildOrInstruction(wi, disguisedUSig.c_str(),
            { "(preorder[u_1,u_4,u_a,u_b])", "(preorder[u_1,u_4,u_b,u_a])" });
        gl::CollectedArena collected(&lb);
        gl::NewVarStore newVarMap(&lb);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            analyzer.disintegrationProcessor, gl::StrSpan(disguisedUSig), wi, memory, 0,
            collected, newVarMap, gl::StrSpan("main", 4), true, false, lv, 1, true);
    }
    const int32_t nonGoalCohort = gl::mintOrCohortId(memory.lbStateInterner,
        memory.lbStateInterner.encode(gl::StrSpan("main", 4)),
        memory.lbStateInterner.encode(gl::StrSpan(disguisedSig)));
    ASSERT_EQ(memory.orDisjunctCount.lookup(nonGoalCohort), 0);
    ASSERT_NE(memory.overallHashMemory.rejectedMapOrdis2.lookup(nonGoalPk), 0);

    // Goal-rule demand opens the direct free disjunction without setting hypothesisOrCohorts.
    gl::insertAdmissionOrdis2IdsBlob(memory.overallHashMemory.admissionMapOrdis2, nonGoalPk,
        memory.ruleInterner.encode("(>[](preorder[u_1,u_4,u_a,u_b])(goal94[u_a,u_b]))"),
        lv, 1, memory.ruleInterner, tArena);
    {
        gl::WorkInstruction wi(&lb);
        buildOrInstruction(wi, directUSig.c_str(),
            { "(preorder[u_1,u_4,u_a,u_b])", "(preorder[u_1,u_4,u_b,u_a])" });
        gl::CollectedArena collected(&lb);
        gl::NewVarStore newVarMap(&lb);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            analyzer.disintegrationProcessor, gl::StrSpan(directUSig), wi, memory, 0,
            collected, newVarMap, gl::StrSpan("main", 4), true, false, lv, 1, true);
    }
    const int32_t directCohort = gl::mintOrCohortId(memory.lbStateInterner,
        memory.lbStateInterner.encode(gl::StrSpan("main", 4)),
        memory.lbStateInterner.encode(gl::StrSpan(directSig)));
    ASSERT_NE(memory.orDisjunctCount.lookup(directCohort), 0);
    ASSERT_EQ(memory.lbMemory.hypothesisOrCohorts.lookup(directCohort), 0);

    // Goal-rule demand also opens the disguised D-1191 free disjunction without
    // setting hypothesisOrCohorts.
    memory.intToBeProved.assignSet(gl::packStatementKey(
        memory.nameMap.encode("(goal94[c,d])"), gl::NameMap::MAIN_ID), nullptr, 0);
    const int64_t goalPk = gl::mintTemplateKey(memory.templateInterner, memory.nameMap,
        "(preorder[1,4,c,d])", "main");
    gl::insertAdmissionOrdis2IdsBlob(memory.overallHashMemory.admissionMapOrdis2, goalPk,
        memory.ruleInterner.encode("(>[](preorder[u_1,u_4,u_c,u_d])(goal94[u_c,u_d]))"),
        lv, 1, memory.ruleInterner, tArena);
    {
        gl::WorkInstruction wi(&lb);
        buildOrInstruction(wi, disguisedGoalUSig.c_str(),
            { "(preorder[u_1,u_4,u_c,u_d])", "(preorder[u_1,u_4,u_d,u_c])" });
        gl::CollectedArena collected(&lb);
        gl::NewVarStore newVarMap(&lb);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            analyzer.disintegrationProcessor, gl::StrSpan(disguisedGoalUSig), wi, memory, 0,
            collected, newVarMap, gl::StrSpan("main", 4), true, false, lv, 1, true);
    }
    const int32_t disguisedGoalCohort = gl::mintOrCohortId(memory.lbStateInterner,
        memory.lbStateInterner.encode(gl::StrSpan("main", 4)),
        memory.lbStateInterner.encode(gl::StrSpan(disguisedGoalSig)));
    ASSERT_NE(memory.orDisjunctCount.lookup(disguisedGoalCohort), 0);
    ASSERT_EQ(memory.lbMemory.hypothesisOrCohorts.lookup(disguisedGoalCohort), 0);
    ASSERT_EQ(memory.overallHashMemory.rejectedMapOrdis2.lookup(goalPk), 0);
}

// `revisitRejectedOrdis2` wakes both direct and D-1191 disguised parked free
// disjunctions (and also builds the matching deferred `OrHead` instances via
// `buildDemandedOrCaseInstances`) when `goalRuleDemandedAt` holds, while keeping
// them parked and unbuilt when only a non-goal demand is stored
// (D-1224).
TEST(prover, revisit_rejected_ordis2_wakes_free_disjunction_for_goal_rule_demand) {
    const FreeOrRegistryGuard guard;
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory& m = analyzer.body;
    const std::string anchor = "(" + analyzer.anchorInfo.name + "[1,2,3,4,5,6])";
    m.setExprKey(anchor);
    const std::string orCompact =
        analyzer.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    const std::string orAlt =
        analyzer.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,11,12]))");
    analyzer.definitions.syncStaticImage();
    const std::string orCore = orCompact.substr(0, orCompact.find('['));
    const std::string altCore = orAlt.substr(0, orAlt.find('['));
    const std::string rule = "(>[1,2,3,4,5,6]" + anchor
        + "(>[9](in[9,1])(>[10](in[10,1])" + orCompact + ")))";
    const int lv[] = { 0 };
    for (const std::string& text : { anchor, std::string("(implication9[])"),
             std::string("(in[a,1])"), std::string("(in[b,1])") }) {
        const gl::NameId id = m.nameMap.encode(text);
        m.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID },
            gl::StatementFlags{ true, false });
        m.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, lv, 1);
    }
    ASSERT_TRUE(analyzer.rejectedSourceReplay.deferDemandBuiltRule(
        m, gl::StrSpan(rule), literalSpan("(implication9[])")));
    m.expandedImplications.mint(gl::LbStatePairKey{
        m.lbStateInterner.encode(rule), m.lbStateInterner.encode("main") });

    const std::string directSig = orCore + "[1,4,a,b])";
    const std::string disguisedSig = altCore + "[1,4,a,b,b,a])";
    const auto& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(directSig), m, &analyzer.definitions));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(disguisedSig), m));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(disguisedSig), m, &analyzer.definitions));

    gl::ScratchArena& tArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::StrSpan leaf = literalSpan("(preorder[1,4,a,b])");
    const gl::StrSpan main = literalSpan("main");
    auto& parks = m.overallHashMemory.rejectedMapOrdis2;
    const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder[1,4,a,b])", "main");
    gl::insertRejectedOrdisIdsBlob(parks, pk, m.valueInterner.encode(directSig), lv, 1,
        m.valueInterner, tArena);
    gl::insertRejectedOrdisIdsBlob(parks, pk, m.valueInterner.encode(disguisedSig), lv, 1,
        m.valueInterner, tArena);
    for (const std::string& parked : { directSig, disguisedSig })
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(parked), gl::NameMap::MAIN_ID), /*local=*/true);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, pk,
        m.ruleInterner.encode("(>[]dummy(d[1]))"), lv, 1, m.ruleInterner, tArena);

    const auto mailCount = [&]() {
        return gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap).size();
    };
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(leaf, m, main);
    ASSERT_NE(parks.lookup(pk), 0);
    ASSERT_EQ(parks.runLen(parks.lookup(pk)), 2);
    ASSERT_EQ(mailCount(), static_cast<std::size_t>(0));

    // Adding an open-goal rule demand wakes both parked free disjunctions and
    // builds the matching deferred `OrHead` instances (`directSig` deduplicates
    // with the re-deposited row at level 0, leaving 3 distinct mail rows).
    m.intToBeProved.assignSet(gl::packStatementKey(
        m.nameMap.encode("(goal94[a,b])"), gl::NameMap::MAIN_ID), nullptr, 0);
    gl::insertAdmissionOrdis2IdsBlob(m.overallHashMemory.admissionMapOrdis2, pk,
        m.ruleInterner.encode("(>[](preorder[u_1,u_4,u_a,u_b])(goal94[u_a,u_b]))"),
        lv, 1, m.ruleInterner, tArena);
    analyzer.rejectedSourceReplay.revisitRejectedOrdis2(leaf, m, main);
    ASSERT_EQ(parks.lookup(pk), 0);
    const auto wokenRows = gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap);
    ASSERT_EQ(wokenRows.size(), static_cast<std::size_t>(3));
    const std::string reversedSig = orCore + "[1,4,b,a])";
    bool sawDirect = false, sawDisguised = false, sawReversed = false;
    for (const auto& row : wokenRows) {
        sawDirect = sawDirect || row.first.original == directSig;
        sawDisguised = sawDisguised || row.first.original == disguisedSig;
        sawReversed = sawReversed || row.first.original == reversedSig;
    }
    ASSERT_TRUE(sawDirect && sawDisguised && sawReversed);
}

TEST(or_mail, markers_lost_skips_ordis2_parking_and_fastpath_c_matches_disintegration) {
    InheritedOrFixture f;
    f.goal();
    f.analyzer.parameters.trackHistory = false;
    f.analyzer.parameters.incubator_mode = true;
    f.analyzer.parameters.ban_disintegration = true;
    f.receive();
    ASSERT_EQ(f.memory.orDisjunctCount.count(), 0);
    ASSERT_EQ(f.memory.overallHashMemory.rejectedMapOrdis2.count(), 0);
    ASSERT_EQ(f.memory.orImplications.sources.count(), 1);
    ASSERT_TRUE(f.known(f.expression, gl::NameMap::MAIN_ID));

    // Differential check: Fast Path C matches full disintegrateExpr2 on a fresh flat OR.
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    const std::string flatOr = "flat_c_or";
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)[flatOr] =
        gl::LogicalEntity("or", {"(in[u_1,u_2])", "(in[u_3,u_4])"}, "(" + flatOr + "[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);
    const std::string flatExpr = "(" + flatOr + "[1,2,4,5])";
    gl::DisintProducts fastOut(&arena);
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
    gl::DisintProducts fullOut(&arena);
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.disintegrateExpr2(
        gl::StrSpan(flatExpr), f.memory, 0, false, gl::StrSpan("main", 4), fullOut,
        true, false, nullptr, 0, true, 0, false, -1, false, false, false));
    ASSERT_EQ(fastOut.statements.count(), fullOut.statements.count());
    ASSERT_EQ(fastOut.orSources.count(), fullOut.orSources.count());
    ASSERT_EQ(fastOut.statements.count(), 1);
    ASSERT_EQ(fastOut.orSources.count(), 1);

    // Existential-disjunct non-opening OR also takes Fast Path C without burning startIntPi.
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["ex_child"] =
        gl::LogicalEntity("existence", {"(in[w,u_1])"}, "(ex_child[u_1])", 1);
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["or_with_ex"] =
        gl::LogicalEntity("or", {"(in[u_1,u_2])", "(ex_child[u_1])"}, "(or_with_ex[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);
    gl::DisintProducts exOut(&arena);
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan("(or_with_ex[1,2])"), f.memory, false, gl::StrSpan("main", 4), exOut,
        false, true, 0, -1, false, false));
    ASSERT_EQ(exOut.statements.count(), 1);
    ASSERT_EQ(exOut.orSources.count(), 1);
    gl::DisintProducts exFullOut(&arena);
    const int beforePi = f.memory.startIntPi;
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.disintegrateExpr2(
        gl::StrSpan("(or_with_ex[1,2])"), f.memory, 0, false, gl::StrSpan("main", 4), exFullOut,
        true, false, nullptr, 0, true, 0, false, -1, false, false, false));
    ASSERT_EQ(f.memory.startIntPi, beforePi);
    ASSERT_EQ(exFullOut.statements.count(), 1);
    ASSERT_EQ(exFullOut.orSources.count(), 1);

    // Fallback checks: flags, modes, syntax, non-empty admissionMapOrdis2
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        true, true, 0, -1, false, false));
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, true, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, true, false));
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, true));
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 2, 0, false, false));
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan("(" + flatOr + "[u_1,2,4,5])"), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
    f.analyzer.parameters.trackHistory = true;
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
    f.analyzer.parameters.trackHistory = false;
    f.analyzer.parameters.ban_disintegration = false;
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
    f.analyzer.parameters.ban_disintegration = true;
    // Symmetric OR representative suppression in Fast Path C matches full path
    // while admissionMapOrdis2 is still empty (before demand() populates it).
    const std::string symExpr = "(or78[4,5])";
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["or78"] =
        gl::LogicalEntity("or", {"(in[u_1,u_2])", "(in[u_2,u_1])"}, "(or78[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["or78"].symmetricDigitSlots = {1, 2};
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);
    gl::DisintProducts symFirst(&arena);
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(symExpr), f.memory, false, gl::StrSpan("main", 4), symFirst,
        false, true, 0, -1, false, false));
    ASSERT_EQ(symFirst.orSources.count(), 1);
    gl::DisintProducts symDup(&arena);
    ASSERT_TRUE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan("(or78[5,4])"), f.memory, false, gl::StrSpan("main", 4), symDup,
        false, true, 0, -1, false, false));
    ASSERT_EQ(symDup.statements.count(), 1);
    ASSERT_EQ(symDup.orSources.count(), 0);

    f.demand();
    ASSERT_FALSE(f.analyzer.disintegrationProcessor.tryFastPathNonOpeningOr(
        gl::StrSpan(flatExpr), f.memory, false, gl::StrSpan("main", 4), fastOut,
        false, true, 0, -1, false, false));
}

TEST(or_mail, recanonicalize_processed_or_members_fast_exit_and_linear_merge) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    const gl::NameId idA = memory.nameMap.encode("(or98[b,7])");
    const gl::NameId idB = memory.nameMap.encode("(or98[c,8])");
    const gl::NameId idC = memory.nameMap.encode("(or98[a,9])");
    analyzer.caseLedger.recordProcessedOr(memory, idA, gl::NameMap::MAIN_ID, true);
    analyzer.caseLedger.recordProcessedOr(memory, idB, gl::NameMap::MAIN_ID, true);
    analyzer.caseLedger.recordProcessedOr(memory, idC, gl::NameMap::MAIN_ID, true);

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(0);
    gl::PagedVector<gl::NameId> unrelated(&gArena, &dirty);
    unrelated.push_back(memory.nameMap.encode("unused_tok"));
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID, &unrelated);
    ASSERT_EQ(memory.processedOrLedger.runLen(memory.processedOrLedger.lookup(gl::NameMap::MAIN_ID)), 3);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);

    gl::PagedVector<gl::NameId> changed(&gArena, &dirty);
    changed.push_back(memory.nameMap.encode("b"));
    analyzer.caseLedger.recanonicalizeProcessedOrLedger(memory, gl::NameMap::MAIN_ID, &changed);

    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory, orSpan("(or98[a,7])"), orSpan("main")));
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory, orSpan("(or98[b,7])"), orSpan("main")));
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory, orSpan("(or98[c,8])"), orSpan("main")));
    ASSERT_TRUE(analyzer.caseLedger.orEquiRepresentativeRecorded(memory, orSpan("(or98[a,9])"), orSpan("main")));

    const int32_t row = memory.processedOrLedger.lookup(gl::NameMap::MAIN_ID);
    ASSERT_EQ(memory.processedOrLedger.runLen(row), 3);
    const int64_t r0 = memory.processedOrLedger.valueAt(row, 0);
    const int64_t r1 = memory.processedOrLedger.valueAt(row, 1);
    const int64_t r2 = memory.processedOrLedger.valueAt(row, 2);
    ASSERT_TRUE(r0 < r1 && r1 < r2);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idA),
              memory.nameMap.lookup(orSpan("(or98[a,7])")));
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idB), idB);
    ASSERT_EQ(memory.lbMemory.processedOrLookup.canonOfOriginal(gl::NameMap::MAIN_ID, idC), idC);
}

TEST(or_mail, add_statement_special_token_filter_via_canonical_representatives) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    const std::string sp0 = "int_0_lev_1_0";
    const std::string sp1 = "int_0_lev_1_1";
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ sp0, sp1 }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);

    const gl::NameId id0 = memory.nameMap.lookup(sp0);
    const gl::NameId id1 = memory.nameMap.lookup(sp1);
    const int64_t* rec0 = memory.lbMemory.canonicalMemberRepresentatives.find(
        gl::packInt32Pair(id0, gl::NameMap::MAIN_ID));
    ASSERT_TRUE(rec0 != nullptr);
    const gl::NameId specialCanon = gl::canonicalRecordSpecial(*rec0);
    ASSERT_TRUE(specialCanon == id0 || specialCanon == id1);
    const std::string keepTok = (specialCanon == id0) ? sp0 : sp1;
    const std::string dropTok = (specialCanon == id0) ? sp1 : sp0;

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const gl::TransientOrigin noOrigin{};
    const int lv[1] = { -1 };

    const std::string droppedStmt = "(in[" + dropTok + ",1])";
    const std::string keptStmt = "(in[" + keepTok + ",1])";
    const std::string plainStmt = "(in[1,2])";
    analyzer.statementMemory.addStatement(gl::StrSpan(droppedStmt), memory, true, lv, 1, noOrigin,
        gl::StrSpan("main", 4), out, false, nullptr, nullptr, nullptr, true, true, false);
    ASSERT_EQ(out.size(), 0);
    ASSERT_TRUE(gl::lookupStatementLevels(memory.intStatementLevelsMap, memory.nameMap,
        gl::StrSpan(droppedStmt), gl::StrSpan("main", 4)) == 0);

    analyzer.statementMemory.addStatement(gl::StrSpan(keptStmt), memory, true, lv, 1, noOrigin,
        gl::StrSpan("main", 4), out, false, nullptr, nullptr, nullptr, true, true, false);
    ASSERT_EQ(out.size(), 1);
    ASSERT_TRUE(gl::lookupStatementLevels(memory.intStatementLevelsMap, memory.nameMap,
        gl::StrSpan(keptStmt), gl::StrSpan("main", 4)) != 0);

    analyzer.statementMemory.addStatement(gl::StrSpan(plainStmt), memory, true, lv, 1, noOrigin,
        gl::StrSpan("main", 4), out, false, nullptr, nullptr, nullptr, true, true, false);
    ASSERT_EQ(out.size(), 2);

    const std::string it0 = "it_0_lev_1_0";
    const std::string it1 = "it_0_lev_1_1";
    gl::EquivalenceClass itCls;
    itCls.setMembersFromNames({ it0, it1 }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls, itCls });
    seedFixtureCanonicalClasses(memory);
    const gl::NameId itId0 = memory.nameMap.lookup(it0);
    const gl::NameId itId1 = memory.nameMap.lookup(it1);
    const int64_t* itRec = memory.lbMemory.canonicalMemberRepresentatives.find(
        gl::packInt32Pair(itId0, gl::NameMap::MAIN_ID));
    ASSERT_TRUE(itRec != nullptr);
    const gl::NameId itCanon = gl::canonicalRecordSpecial(*itRec);
    ASSERT_TRUE(itCanon == itId0 || itCanon == itId1);
    const std::string keepIt = (itCanon == itId0) ? it0 : it1;
    const std::string dropIt = (itCanon == itId0) ? it1 : it0;
    const std::string droppedItStmt = "(in[" + dropIt + ",2])";
    const std::string keptItStmt = "(in[" + keepIt + ",2])";
    analyzer.statementMemory.addStatement(gl::StrSpan(droppedItStmt), memory, true, lv, 1, noOrigin,
        gl::StrSpan("main", 4), out, false, nullptr, nullptr, nullptr, true, true, false);
    ASSERT_EQ(out.size(), 2);
    analyzer.statementMemory.addStatement(gl::StrSpan(keptItStmt), memory, true, lv, 1, noOrigin,
        gl::StrSpan("main", 4), out, false, nullptr, nullptr, nullptr, true, true, false);
    ASSERT_EQ(out.size(), 3);
}

TEST(or_mail, canonical_admission_text_and_relevance_handles_shapes) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);

    gl::ScratchArena& arena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    bool rel = false;
    bool chg = false;

    const std::string anchorSrc = "(Anchor[b,1])";
    const gl::StrSpan anchorText = analyzer.canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memory, gl::StrSpan(anchorSrc), gl::NameMap::MAIN_ID, arena, false, gl::StrSpan(), rel, chg);
    ASSERT_FALSE(rel);
    ASSERT_FALSE(chg);
    ASSERT_TRUE(gl::equalSpans(anchorText, gl::StrSpan(anchorSrc)));

    const std::string prefixedSrc = "(in[u_b,1])";
    const gl::StrSpan prefixedText = analyzer.canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memory, gl::StrSpan(prefixedSrc), gl::NameMap::MAIN_ID, arena, true, gl::StrSpan(), rel, chg);
    ASSERT_TRUE(rel);
    ASSERT_TRUE(chg);
    ASSERT_TRUE(gl::equalSpans(prefixedText, gl::StrSpan("(in[u_a,1])", 11)));

    const std::string canonSrc = "(in[a,1])";
    const gl::StrSpan canonText = analyzer.canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memory, gl::StrSpan(canonSrc), gl::NameMap::MAIN_ID, arena, false, gl::StrSpan(), rel, chg);
    ASSERT_TRUE(rel);
    ASSERT_FALSE(chg);
    ASSERT_TRUE(gl::equalSpans(canonText, gl::StrSpan(canonSrc)));

    const std::string bareSrc = "b";
    const gl::StrSpan bareText = analyzer.canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memory, gl::StrSpan(bareSrc), gl::NameMap::MAIN_ID, arena, false, gl::StrSpan(), rel, chg);
    ASSERT_TRUE(rel);
    ASSERT_TRUE(chg);
    ASSERT_TRUE(gl::equalSpans(bareText, gl::StrSpan("a", 1)));

    const std::string nestedSrc = "(goal1)_subproof_(goal2)_subproof_(in[u_b,1])";
    const gl::StrSpan nestedRel = analyzer.canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memory, gl::StrSpan(nestedSrc), gl::NameMap::MAIN_ID, arena, true, gl::StrSpan(), rel, chg);
    ASSERT_TRUE(rel);
    ASSERT_TRUE(chg);
    ASSERT_TRUE(gl::equalSpans(nestedRel, gl::StrSpan("(goal1)_subproof_(goal2)_subproof_(in[u_a,1])", 45)));

    const gl::StrSpan nestedPrep = analyzer.canonicalTemplates.canonicalAdmissionTextPrepared(
        memory, gl::StrSpan(nestedSrc), gl::NameMap::MAIN_ID, arena, true, gl::StrSpan(), chg);
    ASSERT_TRUE(chg);
    ASSERT_TRUE(gl::equalSpans(nestedPrep, gl::StrSpan("(goal1)_subproof_(goal2)_subproof_(in[u_a,1])", 45)));

    const std::string nestedUnchanged = "(goal1)_subproof_(goal2)_subproof_(in[u_a,1])";
    const gl::StrSpan nestedSame = analyzer.canonicalTemplates.canonicalAdmissionTextPrepared(
        memory, gl::StrSpan(nestedUnchanged), gl::NameMap::MAIN_ID, arena, true, gl::StrSpan(), chg);
    ASSERT_FALSE(chg);
    ASSERT_TRUE(gl::equalSpans(nestedSame, gl::StrSpan(nestedUnchanged)));
}

TEST(or_mail, statement_known_at_or_above_prepared_matches_and_misses) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.assignClassesById(childId, { cls });
    seedFixtureCanonicalClasses(memory);

    const gl::NameId rowMainId = memory.nameMap.encode("(in[b,1])");
    gl::upsertStatementKey(memory.intKnownStatements,
        gl::packStatementKey(rowMainId, gl::NameMap::MAIN_ID), true, false);
    const gl::NameId rowLitChildId = memory.nameMap.encode("(in[c,2])");
    gl::upsertStatementKey(memory.intKnownStatements,
        gl::packStatementKey(rowLitChildId, childId), true, false);

    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbovePrepared(
        gl::StrSpan("(in[c,2])"), childId, memory, true));
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbovePrepared(
        gl::StrSpan("(in[a,1])"), childId, memory, true));
    ASSERT_FALSE(analyzer.equivalenceQueries.statementKnownAtOrAbovePrepared(
        gl::StrSpan("(in[a,9])"), childId, memory, true));
    ASSERT_FALSE(analyzer.equivalenceQueries.statementKnownAtOrAbovePrepared(
        gl::StrSpan("(in[a,1])"), gl::NameMap::MAIN_ID, memory, false));
}

TEST(case_cluster2b, scope_formatting_cohort_and_level_helpers) {
    using gl::tests::CaseProcessorFixture;
    gl::tests::ProverFixture analyzer("Peano");
    auto& body = analyzer.body;
    const gl::NameId mainId = body.nameMap.encode("main");
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    // unwrapOrDisjunctSpan
    const std::string wrappedSimple = "(in[a,1])";
    const std::string wrappedDouble = "((=[alpha_long_token,beta_long_token]))";
    ASSERT_TRUE(gl::equalSpans(
        CaseProcessorFixture::unwrapOrDisjunctSpan(gl::StrSpan(wrappedSimple)),
        gl::StrSpan("in[a,1]", 7)));
    ASSERT_TRUE(gl::equalSpans(
        CaseProcessorFixture::unwrapOrDisjunctSpan(gl::StrSpan(wrappedDouble)),
        gl::StrSpan("(=[alpha_long_token,beta_long_token])", 37)));

    // isScopeFilteredOrPendingWipeAncestor vs gl::scopeClosedOrQueued
    const gl::NameId parentId = body.nameMap.encodePush(mainId, "case_parent");
    const gl::NameId childId = body.nameMap.encodePush(parentId, "case_child");
    ASSERT_FALSE(CaseProcessorFixture::isScopeFilteredOrPendingWipeAncestor(body, childId));
    body.intValidityNamesToFilter.mint(parentId);
    ASSERT_TRUE(gl::scopeClosedOrQueued(body, childId));
    ASSERT_FALSE(CaseProcessorFixture::isScopeFilteredOrPendingWipeAncestor(body, childId));
    ASSERT_TRUE(CaseProcessorFixture::isScopeFilteredOrPendingWipeAncestor(body, parentId));
    body.intValidityNamesToFilter.resetToFresh();
    body.pendingWipeScopes.mint(parentId);
    ASSERT_TRUE(CaseProcessorFixture::isScopeFilteredOrPendingWipeAncestor(body, childId));
    ASSERT_TRUE(CaseProcessorFixture::isScopeFilteredOrPendingWipeAncestor(body, parentId));
    body.pendingWipeScopes.resetToFresh();

    // isExperimentOrTwinCohort
    ASSERT_FALSE(CaseProcessorFixture::isExperimentOrTwinCohort(body, 0));
    ASSERT_FALSE(CaseProcessorFixture::isExperimentOrTwinCohort(body, 7));
    body.lbMemory.experimentOrCohorts.mint(7);
    ASSERT_TRUE(CaseProcessorFixture::isExperimentOrTwinCohort(body, 7));
    body.twinCohortId = 13;
    ASSERT_TRUE(CaseProcessorFixture::isExperimentOrTwinCohort(body, 13));
    ASSERT_FALSE(CaseProcessorFixture::isExperimentOrTwinCohort(body, 19));

    // isBareOrIntegrationScope
    const gl::NameId bareOrInt = body.nameMap.encodePush(mainId, "orint_(or1[a,b])_((in[a,1]))");
    const gl::NameId goalOrInt = body.nameMap.encodePush(mainId, "(goal1)_subproof_orint_(or1[a,b])_((in[a,1]))");
    const gl::NameId orDis = body.nameMap.encodePush(mainId, "ordis_(or1[a,b])_((in[a,1]))");
    gl::StrSpan sigOut;
    gl::StrSpan wrappedOut;
    ASSERT_FALSE(CaseProcessorFixture::isBareOrIntegrationScope(body.nameMap, mainId, sigOut, wrappedOut));
    ASSERT_FALSE(CaseProcessorFixture::isBareOrIntegrationScope(body.nameMap, orDis, sigOut, wrappedOut));
    ASSERT_FALSE(CaseProcessorFixture::isBareOrIntegrationScope(body.nameMap, goalOrInt, sigOut, wrappedOut));
    ASSERT_TRUE(CaseProcessorFixture::isBareOrIntegrationScope(body.nameMap, bareOrInt, sigOut, wrappedOut));
    ASSERT_TRUE(gl::equalSpans(sigOut, gl::StrSpan("(or1[a,b])", 10)));
    ASSERT_TRUE(gl::equalSpans(wrappedOut, gl::StrSpan("((in[a,1]))", 11)));

    // Formatting helpers with operands exceeding MSVC 15-byte SSO.
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope stringScope(strings);
    const std::string parentText = "main_boundary_long_parent";
    const std::string sigText = "(or1[alpha_value,beta_value])";
    const std::string disjText = "((=[alpha_value,beta_value]))";
    const gl::StrSpan prefix = CaseProcessorFixture::formatOrdisBranchPrefixScratch(
        strings, gl::StrSpan(parentText), gl::StrSpan(sigText));
    const std::string expectedPrefix = parentText + "_boundary_ordis_" + sigText + "_";
    ASSERT_TRUE(gl::equalSpans(prefix, gl::StrSpan(expectedPrefix)));
    const gl::StrSpan joined = CaseProcessorFixture::formatOrdisBranchValidityScratch(
        strings, prefix, gl::StrSpan(disjText));
    const gl::StrSpan full = CaseProcessorFixture::formatFullOrdisBranchValidityScratch(
        strings, gl::StrSpan(parentText), gl::StrSpan(sigText), gl::StrSpan(disjText));
    const std::string expectedFull = expectedPrefix + disjText;
    ASSERT_TRUE(gl::equalSpans(joined, gl::StrSpan(expectedFull)));
    ASSERT_TRUE(gl::equalSpans(full, gl::StrSpan(expectedFull)));

    const std::string leftOp = "operand_alpha_long";
    const std::string rightOp = "operand_beta_long";
    const gl::StrSpan posEq = CaseProcessorFixture::formatBinaryEqualityScratch(
        strings, gl::StrSpan(leftOp), gl::StrSpan(rightOp), false);
    const gl::StrSpan negEq = CaseProcessorFixture::formatBinaryEqualityScratch(
        strings, gl::StrSpan(leftOp), gl::StrSpan(rightOp), true);
    const std::string expectedPosEq = "(=[" + leftOp + "," + rightOp + "])";
    const std::string expectedNegEq = "!(=[" + leftOp + "," + rightOp + "])";
    ASSERT_TRUE(gl::equalSpans(posEq, gl::StrSpan(expectedPosEq)));
    ASSERT_TRUE(gl::equalSpans(negEq, gl::StrSpan(expectedNegEq)));

    // stripNegativeLevelsInPlace
    int levelsEmpty[4] = {};
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsEmpty, 0, false), 0);
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsEmpty, 0, true), 1);
    ASSERT_EQ(levelsEmpty[0], -1);
    int levelsAllNeg[4] = { -3, -1 };
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsAllNeg, 2, false), 0);
    int levelsAllNegFallback[4] = { -3, -1 };
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsAllNegFallback, 2, true), 1);
    ASSERT_EQ(levelsAllNegFallback[0], -1);
    int levelsMixed[4] = { -1, 2, 5 };
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsMixed, 3, false), 2);
    ASSERT_EQ(levelsMixed[0], 2);
    ASSERT_EQ(levelsMixed[1], 5);
    int levelsPos[4] = { 0, 3 };
    ASSERT_EQ(CaseProcessorFixture::stripNegativeLevelsInPlace(levelsPos, 2, true), 2);
    ASSERT_EQ(levelsPos[0], 0);
    ASSERT_EQ(levelsPos[1], 3);

    // mergePairClassLevels
    const gl::NameId tokA = body.nameMap.encode("eq_tok_a");
    const gl::NameId tokB = body.nameMap.encode("eq_tok_b");
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "eq_tok_a", "eq_tok_b" }, body.nameMap);
    cls.intEqualityLevelsMap[gl::packEqPairKey(tokA, tokB)] = { -1, 4, 7 };
    body.assignClassesById(mainId, { cls });
    seedFixtureCanonicalClasses(body);
    const int32_t bucketId = body.canonicalEquivalenceClassesMap.lookup(mainId);
    ASSERT_TRUE(bucketId != 0);
    int mergedLevels[16] = { 2, 4 };
    int32_t mergedCount = 2;
    gl::ScratchArena& general = gl::workerGenScratch();
    CaseProcessorFixture::mergePairClassLevels(
        body, bucketId, tokA, tokB, general, mergedLevels, mergedCount);
    ASSERT_EQ(mergedCount, 3);
    ASSERT_EQ(mergedLevels[0], 2);
    ASSERT_EQ(mergedLevels[1], 4);
    ASSERT_EQ(mergedLevels[2], 7);

    // ranksBeforeOrCohort
    const std::string sigA = "(or1[a,b])";
    const std::string sigB = "(or1[a,c])";
    ASSERT_TRUE(CaseProcessorFixture::ranksBeforeOrCohort(5, gl::StrSpan(sigB), 3, gl::StrSpan(sigA)));
    ASSERT_FALSE(CaseProcessorFixture::ranksBeforeOrCohort(3, gl::StrSpan(sigA), 5, gl::StrSpan(sigB)));
    ASSERT_TRUE(CaseProcessorFixture::ranksBeforeOrCohort(4, gl::StrSpan(sigA), 4, gl::StrSpan(sigB)));
    ASSERT_FALSE(CaseProcessorFixture::ranksBeforeOrCohort(4, gl::StrSpan(sigB), 4, gl::StrSpan(sigA)));
    ASSERT_FALSE(CaseProcessorFixture::ranksBeforeOrCohort(4, gl::StrSpan(sigA), 4, gl::StrSpan(sigA)));

    // maxOriginsCap
    analyzer.parameters.compressor_mode = false;
    analyzer.parameters.max_origin_per_expr = 9;
    analyzer.parameters.compressor_max_origins_per_expr = 3;
    ASSERT_EQ(CaseProcessorFixture::maxOriginsCap(analyzer.caseProcessor), 9);
    analyzer.parameters.compressor_mode = true;
    ASSERT_EQ(CaseProcessorFixture::maxOriginsCap(analyzer.caseProcessor), 3);
    analyzer.parameters.compressor_mode = false;

    // probeCohortGoalRelease
    const gl::NameId goalExpr = body.nameMap.encode("(in[goal_var,1])");
    const gl::NameId otherExpr = body.nameMap.encode("(in[other_var,1])");
    const int32_t cohortId = 42;
    body.intToBeProved.assignSet(gl::packStatementKey(goalExpr, mainId), nullptr, 0);
    CaseProcessorFixture::probeCohortGoalRelease(body, cohortId, goalExpr, mainId);
    ASSERT_EQ(body.pendingOrReleases.lookup(cohortId), 0);
    body.orPendingBranches.insertSorted(cohortId, 1, [](int32_t l, int32_t r) { return l < r; });
    CaseProcessorFixture::probeCohortGoalRelease(body, cohortId, 0, mainId);
    ASSERT_EQ(body.pendingOrReleases.lookup(cohortId), 0);
    CaseProcessorFixture::probeCohortGoalRelease(body, cohortId, otherExpr, mainId);
    ASSERT_EQ(body.pendingOrReleases.lookup(cohortId), 0);
    CaseProcessorFixture::probeCohortGoalRelease(body, cohortId, goalExpr, mainId);
    ASSERT_TRUE(body.pendingOrReleases.lookup(cohortId) != 0);
    CaseProcessorFixture::probeCohortGoalRelease(body, cohortId, goalExpr, mainId);
    ASSERT_EQ(body.pendingOrReleases.count(), 1);
}

TEST(case_cluster2b, conjunction_tree_walker_and_or_disjunct_helpers) {
    using gl::tests::CaseProcessorFixture;
    gl::tests::ProverFixture analyzer("Peano");
    auto& body = analyzer.body;
    const gl::NameId mainId = body.nameMap.encode("main");
    const std::string innerAnd = analyzer.structuralCompiler.compileExpression("(&(=[a,b])(=[c,d]))");
    const std::string outerAnd = analyzer.structuralCompiler.compileExpression(
        "(&" + innerAnd + "(=[e,f]))");
    const std::string nonEqAnd = analyzer.structuralCompiler.compileExpression(
        "(&(in[a,1])(=[c,d]))");
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    // Direct walkAndConjunctionTree tests (Done, Abort, Descend).
    ASSERT_TRUE(CaseProcessorFixture::walkAndConjunctionTree(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), 0,
        [](gl::StrSpan, const gl::StaticLogicalEntity*&) {
            return CaseProcessorFixture::ConjunctionNodeAction::Done;
        }));
    ASSERT_FALSE(CaseProcessorFixture::walkAndConjunctionTree(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), 0,
        [](gl::StrSpan, const gl::StaticLogicalEntity*&) {
            return CaseProcessorFixture::ConjunctionNodeAction::Abort;
        }));
    int32_t visitedLeaves = 0;
    ASSERT_TRUE(CaseProcessorFixture::walkAndConjunctionTree(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), 0,
        [&](gl::StrSpan nodeExpression, const gl::StaticLogicalEntity*& conjunctionOut) {
            const gl::StaticLogicalEntity* entity = analyzer.definitions.staticImage().compiledEntity(
                gl::extractExpressionUniversalSpan(nodeExpression));
            if (entity != nullptr && entity->category == gl::EntityCategory::And) {
                conjunctionOut = entity;
                return CaseProcessorFixture::ConjunctionNodeAction::Descend;
            }
            ++visitedLeaves;
            return CaseProcessorFixture::ConjunctionNodeAction::Done;
        }));
    ASSERT_EQ(visitedLeaves, 3);

    // orDisjunctTrueAt across nested And: false until every equality leaf holds.
    ASSERT_FALSE(CaseProcessorFixture::orDisjunctTrueAt(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), mainId, body, 0));
    gl::upsertStatementKey(body.intKnownStatements, gl::packStatementKey(body.nameMap.encode("(=[a,b])"), mainId), true, false);
    gl::upsertStatementKey(body.intKnownStatements, gl::packStatementKey(body.nameMap.encode("(=[c,d])"), mainId), true, false);
    ASSERT_FALSE(CaseProcessorFixture::orDisjunctTrueAt(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), mainId, body, 0));
    gl::upsertStatementKey(body.intKnownStatements, gl::packStatementKey(body.nameMap.encode("(=[e,f])"), mainId), true, false);
    ASSERT_TRUE(CaseProcessorFixture::orDisjunctTrueAt(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), mainId, body, 0));

    // orDisjunctTier across non-equality, tier-1 equality And, and tier-2 anchor equality And.
    const std::string anchorToken = "c";
    const gl::StrSpan anchorArgs[1] = { gl::StrSpan(anchorToken) };
    ASSERT_EQ(CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, gl::StrSpan(nonEqAnd), anchorArgs, 1, 0), 0);
    ASSERT_EQ(CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), nullptr, 0, 0), 1);
    ASSERT_EQ(CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, gl::StrSpan(outerAnd), anchorArgs, 1, 0), 2);
}
