/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the LB-split reference-baseline refactor (commit 1):
///        the `FiringRecord` capture + `applyFiringRecords` canonical sort/apply.
///
/// @details
/// The hashburst's deposit side is captured as `FiringRecord`s and applied in a
/// canonical sorted order so the resulting container state is a function of the
/// firing SET, not the request-generation ORDER — the determinism the LB split
/// (later commits) relies on. The central test pins that order-independence
/// directly: apply two permutations of the same record set to two memory blocks
/// and assert identical deposits (cap-bounded origin selection AND the staged
/// vectors' drain order). The remaining tests pin per-record deposit routing and
/// the changed/new member signatures. See `D-117`.

#include "../memory.hpp"
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../prover.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/scope_syntax.hpp"

#include <algorithm>
#include <string>
#include <vector>
#include <set>
#include <tuple>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {
    /// Standalone-NameMap rig (strings campaign): a NameMap is a facade
    /// over two cold string tables; this binds one to private tables on
    /// the harness pool (declaration order: manager first, so the tables
    /// destruct before it).
    struct NameMapRig {
        gl::LbArena lb{ &gl::staticMemory() };
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdStringTable names{ &lb, &dirty };
        gl::ColdStringTable subs{ &lb, &dirty };
        gl::PagedVector<gl::ValidityNode> nodes{ &lb, &dirty };
        gl::NameMap nm;
        NameMapRig() { nm.bind(&names, &subs, &nodes); }
    };
} // namespace


namespace {

    /// Per-test sealed-page rig backing the records this suite builds:
    /// binds to the harness pool, seals and frees in its destructor.
    /// Declare it before the records it backs so the views die first.
    struct RecordRig {
        gl::SealedPageSet pages;
        RecordRig() { pages.bind(&gl::staticMemory()); }
        ~RecordRig() {
            if (pages.filling()) pages.seal();
            pages.freePages();
        }
        gl::SealedString s(const std::string& v) {
            return gl::SealedString::copyFrom(
                pages, v.data(), static_cast<int32_t>(v.size()));
        }
    };

    gl::FiringRecord makeHeadRecord(RecordRig& rig,
                                    const std::string& expr,
                                    const std::string& validity,
                                    const std::string& tag,
                                    const std::string& dep,
                                    bool alreadyKnown) {
        gl::FiringRecord r;
        r.isMarker = false;
        r.rplExpr2 = rig.s(expr);
        r.validityName = rig.s(validity);
        const int levelsArr[1] = { 0 };
        r.levels = gl::SealedSpan<int>::copyFrom(rig.pages, levelsArr, 1);
        r.originTag = rig.s(tag);
        const gl::SealedExpressionWithValidity depsArr[1] = {
            gl::SealedExpressionWithValidity{ rig.s(dep), rig.s("main") } };
        r.originDeps =
            gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
                rig.pages, depsArr, 1);
        r.doNotDisintegrate = false;
        r.allowOrDisintegration = false;
        r.alreadyKnown = alreadyKnown;
        return r;
    }

    gl::FiringRecord makeMarkerRecord(RecordRig& rig,
                                      const std::string& expr,
                                      const std::string& validity,
                                      const std::string& keyElem,
                                      int32_t copyId = 1) {
        gl::FiringRecord r;
        r.isMarker = true;
        r.rplExpr2 = rig.s(expr);
        r.validityName = rig.s(validity);
        // The fired copy's rule id (D-777):
        // one id for every record unless a test mints two, so the
        // comparator decodes nothing.
        r.demandSourceImplId = copyId;
        const gl::SealedString markerArgsArr[1] = { rig.s("a") };
        r.markerArgsSorted = gl::SealedSpan<gl::SealedString>::copyFrom(
            rig.pages, markerArgsArr, 1);
        gl::StagedAdmissionValue admv;
        const gl::SealedString keyArr[1] = { rig.s(keyElem) };
        admv.key = gl::SealedSpan<gl::SealedString>::copyFrom(
            rig.pages, keyArr, 1);
        r.admv = admv;
        return r;
    }

    /// @brief A head record of an induction hypothesis firing: the rule and
    ///        the matched premises (sorted, as both producers write them),
    ///        all at `main`, as its dependencies.
    gl::FiringRecord makeHypothesisRecord(RecordRig& rig,
                                          const std::string& expr,
                                          const std::string& validity,
                                          const std::vector<std::string>& premises,
                                          bool alreadyKnown) {
        gl::FiringRecord r =
            makeHeadRecord(rig, expr, validity, "implication", "(impH)", alreadyKnown);
        std::vector<gl::SealedExpressionWithValidity> deps;
        deps.push_back(gl::SealedExpressionWithValidity{ rig.s("(impH)"), rig.s("main") });
        for (const std::string& premise : premises)
            deps.push_back(gl::SealedExpressionWithValidity{ rig.s(premise), rig.s("main") });
        r.originDeps =
            gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
                rig.pages, deps.data(), static_cast<int32_t>(deps.size()));
        r.recursionHead = true;
        return r;
    }

} // namespace

TEST(lb_split, apply_firing_records_symbol_signature) {
    // Pins the parts-view consumer signature: the LB's sealed part sets in
    // part order, records read off each set's chain, and the last chunk of
    // the join's numbered work whose records are applied.
    using ApplyFn = void (gl::HashRuleEvaluator::*)(gl::Memory&,
                                                     gl::SealedPageSet* const*,
                                                     std::int32_t,
                                                     std::int32_t);
    ApplyFn fn = &gl::HashRuleEvaluator::applyFiringRecords;
    ASSERT_TRUE(fn != nullptr);
}

TEST(lb_split, apply_firing_records_head_deposit) {
    // A new head deposits its statement, origin and disintegration signals.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::ExpressionWithValidity key("(in[2,1])", "main");
    bool found = false;
    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    for (const auto& st : mailSnap.statements) {
        if (st.first.original == "(in[2,1])" && st.first.validityName == "main") found = true;
    }
    ASSERT_TRUE(found);
    ASSERT_TRUE(((mailSnap).exprOriginMap).find(key) != ((mailSnap).exprOriginMap).end());
    ASSERT_TRUE(mailSnap.disintegrationSignals.find(key)
                != mailSnap.disintegrationSignals.end());
}

TEST(lb_split, apply_firing_records_carries_iteration_min_merged) {
    // The witness-generation stamp rides the FiringRecord into the
    // disintegration-signal column (D-233); two
    // firings depositing the same statement min-merge their iterations
    // (order-free, so the merged value is partition-independent).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 2;
    RecordRig rig;
    gl::Memory mb;
    gl::FiringRecord r3 =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    r3.iteration = 3;
    gl::FiringRecord r1 =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impB)", false);
    r1.iteration = 1;
    rig.pages.appendRecord(r3);
    rig.pages.appendRecord(r1);
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    const gl::ExpressionWithValidity key("(in[2,1])", "main");
    const auto it = mailSnap.disintegrationSignals.find(key);
    ASSERT_TRUE(it != mailSnap.disintegrationSignals.end());
    ASSERT_EQ(it->second.iteration, 1);
}

TEST(lb_split, deposit_iteration_reaches_witness_mint) {
    // The iteration parameter of addExprToMemoryBlock — what the absorb now
    // passes from the carried signal instead of -1 — names the disintegration
    // witnesses it_<iteration>_lev_...: an admitted preorder fact (definition:
    // an existence) deposited at iteration 2 mints an it_2_lev witness.
    gl::tests::ProverFixture ana(std::string("IncubatorGauss3"));
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{
        true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const std::string fact = "(preorder[1,4,6,7])";
    ((ana.body).level) = 1;
    const int64_t demand = gl::mintTemplateKey(((ana.body).templateInterner), ((ana.body).nameMap),
        "(in3[6,marker,7,4])", "main");
    gl::AdmissionMapValue admission;
    admission.standardMaxAdmissionDepth = 3;
    admission.standardMaxSecondaryNumber = 2;
    admission.key = {((ana.body).valueInterner).encode("(in3[8,9,10,11])")};
    gl::insertAdmissionValue(((((ana.body).overallHashMemory)).admissionMap), demand,
        admission, ((ana.body).valueInterner), gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount()-1));
    ((((ana.body).overallHashMemory)).admissionStatusMap).upsert(demand, uint8_t(0));
    ana.statementMemory.addExprToMemoryBlock(gl::StrSpan(fact), ana.body, 2, 1, lv, 1,
        origin, -1, -1, gl::StrSpan("main", 4), false);

    bool minted = false;
    for (int32_t id = 1; id <= ((ana.body).nameMap).nameCount() && !minted; ++id) {
        const std::string n(((ana.body).nameMap).decode(id));
        minted = n.rfind("it_2_lev", 0) == 0;
    }
    ASSERT_TRUE(minted);
}

TEST(lb_split, apply_firing_records_already_known_records_history_only) {
    // An already-known head makes no statement, no disintegration signal and
    // no name deposit, but its firing records its history line (I-56).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 30;
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(
        makeHeadRecord(rig, "(in[int_0_lev_1_2,1])", "main", "implication", "(impA)", /*alreadyKnown=*/true));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).sameIterationInternalMail).disintegrationSignalsEmpty());
    const gl::NameId headId = ((mb).nameMap).lookup(std::string("(in[int_0_lev_1_2,1])"));
    ASSERT_EQ(headId, 0);

    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    const auto line = mailSnap.exprOriginMap.find(
        gl::ExpressionWithValidity("(in[int_0_lev_1_2,1])", "main"));
    ASSERT_TRUE(line != mailSnap.exprOriginMap.end());
    ASSERT_EQ(line->second.size(), 1u);
    ASSERT_EQ(line->second.front().first, std::string("implication"));
    ASSERT_EQ(line->second.front().second.size(), 1u);
    ASSERT_EQ(line->second.front().second.front().original, std::string("(impA)"));
}

TEST(lb_split, apply_firing_records_already_known_without_history_writes_nothing) {
    // With history tracking off, an already-known head writes nothing at all.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(
        makeHeadRecord(rig, "(in[int_0_lev_1_2,1])", "main", "implication", "(impA)", /*alreadyKnown=*/true));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
    ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
    ASSERT_TRUE(((mb).sameIterationInternalMail).exprOriginMapEmpty());
    ASSERT_TRUE(((mb).sameIterationInternalMail).disintegrationSignalsEmpty());
}

TEST(lb_split, apply_firing_records_marker_deposit) {
    // A marker stages deferred integration preparation and algebraic demand.
    gl::tests::ProverFixture ana(std::string("Peano"));
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(
        makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)"));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
    ASSERT_EQ((int)((mb).deferredIntegrationPreps).size(), 1);
    ASSERT_EQ((int)((mb).admissionKeysAlgebra).size(), 1);
    const gl::NameId markerId = ((mb).nameMap).lookup(std::string("(in3[1,marker,2,3])"));
    ASSERT_EQ(markerId, 0);
}

// Two markers equal in content but fired by two copies are applied in the
// decoded order of the copies' rule texts, whichever order they arrive in,
// and each staged preparation carries its copy
// (D-777).
TEST(lb_split, apply_firing_records_orders_equal_markers_by_copy_text) {
    for (const bool reversed : { false, true }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        RecordRig rig;
        gl::Memory mb;
        // Minted in the opposite of their text order.
        const int32_t copyB = mb.ruleInterner.encode(std::string("(copyB)"));
        const int32_t copyA = mb.ruleInterner.encode(std::string("(copyA)"));
        ASSERT_TRUE(copyB < copyA);
        const gl::FiringRecord first = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)", copyB);
        const gl::FiringRecord second = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)", copyA);
        rig.pages.appendRecord(reversed ? second : first);
        rig.pages.appendRecord(reversed ? first : second);
        gl::SealedPageSet* parts[1] = { &rig.pages };
        ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        ASSERT_EQ(static_cast<int>(mb.deferredIntegrationPreps.size()), 2);
        ASSERT_EQ(mb.deferredIntegrationPreps[0].ruleCopyId, copyA);
        ASSERT_EQ(mb.deferredIntegrationPreps[1].ruleCopyId, copyB);
    }
}

namespace {
    /// Shared assertion block for the order-independence tests: the two memory
    /// blocks must carry identical deposits (cap-1 origin selection AND the
    /// staged vectors' drain order).
    void assertSameDeposits(gl::Memory& mbA, gl::Memory& mbB) {
        const gl::ExpressionWithValidity key("(in[2,1])", "main");
        const gl::Mail snapA = gl::makeHeapMail(((mbA).sameIterationInternalMail),
                                                ((mbA).nameMap), ((mbA).originInterner));
        const gl::Mail snapB = gl::makeHeapMail(((mbB).sameIterationInternalMail),
                                                ((mbB).nameMap), ((mbB).originInterner));
        auto itA = ((snapA).exprOriginMap).find(key);
        auto itB = ((snapB).exprOriginMap).find(key);
        ASSERT_TRUE(itA != ((snapA).exprOriginMap).end());
        ASSERT_TRUE(itB != ((snapB).exprOriginMap).end());
        ASSERT_EQ((int)itA->second.size(), 1);
        ASSERT_EQ((int)itB->second.size(), 1);
        ASSERT_EQ(itA->second.front().first, itB->second.front().first);
        ASSERT_EQ((int)itA->second.front().second.size(), 1);
        ASSERT_EQ((int)itB->second.front().second.size(), 1);
        ASSERT_EQ(itA->second.front().second.front().original,
                  itB->second.front().second.front().original);

        ASSERT_EQ((int)((mbA).deferredIntegrationPreps).size(),
                  (int)((mbB).deferredIntegrationPreps).size());
        for (std::size_t i = 0; i < ((mbA).deferredIntegrationPreps).size(); ++i) {
            ASSERT_EQ(((mbA).deferredIntegrationPreps)[i].expression.toStdString(),
                      ((mbB).deferredIntegrationPreps)[i].expression.toStdString());
        }
        ASSERT_EQ((int)((mbA).admissionKeysAlgebra).size(),
                  (int)((mbB).admissionKeysAlgebra).size());
        for (std::size_t i = 0; i < ((mbA).admissionKeysAlgebra).size(); ++i) {
            ASSERT_EQ(((mbA).admissionKeysAlgebra)[i].key.original.toStdString(),
                      ((mbB).admissionKeysAlgebra)[i].key.original.toStdString());
        }
    }
} // namespace

TEST(lb_split, apply_firing_records_order_independent) {
    // The load-bearing property for the LB split: applying the SAME records in
    // two different orders yields identical container state. Two head records
    // share a key (cap-1 origin selection is order-sensitive) and two markers
    // share a key (staged-vector drain order is order-sensitive). Both memory
    // blocks must end identical.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;

    gl::FiringRecord h1 = makeHeadRecord(rig,"(in[2,1])", "main", "implication", "(impA)", false);
    gl::FiringRecord h2 = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impB)", false);
    gl::FiringRecord m1 = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)");
    gl::FiringRecord m2 = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k2)");

    // The SAME records (their views all alias `rig`) appended to two chains
    // in opposite orders — the chain twin of the former vector permutations.
    RecordRig rigA;
    rigA.pages.appendRecord(h1);
    rigA.pages.appendRecord(h2);
    rigA.pages.appendRecord(m1);
    rigA.pages.appendRecord(m2);
    RecordRig rigB;
    rigB.pages.appendRecord(m2);
    rigB.pages.appendRecord(m1);
    rigB.pages.appendRecord(h2);
    rigB.pages.appendRecord(h1);

    gl::Memory mbA;
    gl::Memory mbB;
    gl::SealedPageSet* partsA[1] = { &rigA.pages };
    gl::SealedPageSet* partsB[1] = { &rigB.pages };
    ana.ruleEvaluator.applyFiringRecords(mbA, partsA, 1);
    ana.ruleEvaluator.applyFiringRecords(mbB, partsB, 1);
    assertSameDeposits(mbA, mbB);

    // Two-part variant: the records split across TWO page sets handed in both
    // part orders — deposits identical (part-order independence, the property
    // the former merged-vector concatenation gave structurally).
    RecordRig rigP;
    rigP.pages.appendRecord(h1);
    rigP.pages.appendRecord(m1);
    RecordRig rigQ;
    rigQ.pages.appendRecord(h2);
    rigQ.pages.appendRecord(m2);

    gl::Memory mbC;
    gl::Memory mbD;
    gl::SealedPageSet* partsPQ[2] = { &rigP.pages, &rigQ.pages };
    gl::SealedPageSet* partsQP[2] = { &rigQ.pages, &rigP.pages };
    ana.ruleEvaluator.applyFiringRecords(mbC, partsPQ, 2);
    ana.ruleEvaluator.applyFiringRecords(mbD, partsQP, 2);
    assertSameDeposits(mbC, mbD);
    // And the two-part merge equals the one-part merge of the same set.
    assertSameDeposits(mbA, mbC);
}

TEST(lb_split, pointer_index_sort_matches_vector_sort) {
    // The frozen-byte oracle for the C2 index-sort flip: sorting a pointer
    // INDEX under the production comparator's strict total order yields the
    // exact record sequence of an in-place std::sort over a record vector.
    // Adversarial near-ties: same expr different validity; same head
    // different originDeps lengths; equal-content duplicates; marker vs head
    // on one key; duplicate marker records.
    RecordRig rig;
    gl::Memory block;
    const int32_t copyB = block.ruleInterner.encode(std::string("(copyB)"));
    const int32_t copyA = block.ruleInterner.encode(std::string("(copyA)"));
    std::vector<gl::FiringRecord> recs;
    // Same expr, different validity.
    recs.push_back(makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false));
    recs.push_back(makeHeadRecord(rig, "(in[2,1])", "main_boundary_(h1)", "implication", "(impA)", false));
    // Same head, different originDeps lengths (2 deps vs 1 dep).
    {
        gl::FiringRecord r = makeHeadRecord(rig, "(in[3,1])", "main", "implication", "(impA)", false);
        const gl::SealedExpressionWithValidity deps2[2] = {
            gl::SealedExpressionWithValidity{ rig.s("(impA)"), rig.s("main") },
            gl::SealedExpressionWithValidity{ rig.s("(impB)"), rig.s("main") } };
        r.originDeps = gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
            rig.pages, deps2, 2);
        recs.push_back(r);
    }
    recs.push_back(makeHeadRecord(rig, "(in[3,1])", "main", "implication", "(impA)", false));
    // Equal-content duplicates.
    recs.push_back(makeHeadRecord(rig, "(in[4,1])", "main", "implication", "(impC)", false));
    recs.push_back(makeHeadRecord(rig, "(in[4,1])", "main", "implication", "(impC)", false));
    // Marker vs head on one key.
    recs.push_back(makeHeadRecord(rig, "(in3[1,marker,2,3])", "main", "implication", "(impA)", false));
    recs.push_back(makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)"));
    // Duplicate marker records.
    {
        gl::FiringRecord r = makeMarkerRecord(rig, "(in3[9,marker,2,3])", "main", "(k9)");
        recs.push_back(r);
        recs.push_back(r);
    }
    // Equal-content markers of two copies.
    recs.push_back(makeMarkerRecord(rig, "(in3[8,marker,2,3])", "main", "(k8)", copyB));
    recs.push_back(makeMarkerRecord(rig, "(in3[8,marker,2,3])", "main", "(k8)", copyA));
    // Two more for bulk (differing bools on one head key).
    {
        gl::FiringRecord r = makeHeadRecord(rig, "(in[5,1])", "main", "implication", "(impD)", false);
        recs.push_back(r);
        recs.push_back(r);
    }
    ASSERT_EQ((int)recs.size(), 14);

    // VERBATIM replica of the production comparator (memory.cpp
    // applyFiringRecords `recordLess`) — the retained test oracle per the
    // house doctrine; a production comparator edit shows up as a divergence
    // against the full-pipeline gate, a replica edit as a review diff here.
    const auto recordLess = [&block](const gl::FiringRecord& a, const gl::FiringRecord& b) -> bool {
        using gl::StrSpan;
        using gl::compareSpans;
        int c = compareSpans(StrSpan(a.rplExpr2), StrSpan(b.rplExpr2));
        if (c != 0) return c < 0;
        c = compareSpans(StrSpan(a.validityName), StrSpan(b.validityName));
        if (c != 0) return c < 0;
        if (a.isMarker != b.isMarker) return a.isMarker < b.isMarker; // head before marker
        if (!a.isMarker) {
            c = compareSpans(StrSpan(a.originTag), StrSpan(b.originTag));
            if (c != 0) return c < 0;
            if (a.originDeps.size() != b.originDeps.size())
                return a.originDeps.size() < b.originDeps.size();
            for (std::int32_t i = 0; i < a.originDeps.size(); ++i) {
                c = compareSpans(StrSpan(a.originDeps[i].original),
                                 StrSpan(b.originDeps[i].original));
                if (c != 0) return c < 0;
                c = compareSpans(StrSpan(a.originDeps[i].validityName),
                                 StrSpan(b.originDeps[i].validityName));
                if (c != 0) return c < 0;
            }
            {
                const std::int32_t na = a.levels.size();
                const std::int32_t nb = b.levels.size();
                const std::int32_t mn = na < nb ? na : nb;
                for (std::int32_t i = 0; i < mn; ++i) {
                    if (a.levels[i] != b.levels[i])
                        return a.levels[i] < b.levels[i];
                }
                if (na != nb) return na < nb;
            }
            if (a.doNotDisintegrate != b.doNotDisintegrate)
                return a.doNotDisintegrate < b.doNotDisintegrate;
            if (a.allowOrDisintegration != b.allowOrDisintegration)
                return a.allowOrDisintegration < b.allowOrDisintegration;
            if (a.alreadyKnown != b.alreadyKnown) return a.alreadyKnown < b.alreadyKnown;
            return false;
        }
        const auto lexLess3 = [](const gl::SealedSpan<gl::SealedString>& x,
                                 const gl::SealedSpan<gl::SealedString>& y) -> int {
            const std::int32_t n = x.size() < y.size() ? x.size() : y.size();
            for (std::int32_t i = 0; i < n; ++i) {
                const int e = gl::compareSpans(gl::StrSpan(x[i]), gl::StrSpan(y[i]));
                if (e != 0) return e;
            }
            if (x.size() != y.size())
                return x.size() < y.size() ? -1 : 1;
            return 0;
        };
        c = lexLess3(a.admv.key, b.admv.key);
        if (c != 0) return c < 0;
        c = lexLess3(a.markerArgsSorted, b.markerArgsSorted);
        if (c != 0) return c < 0;
        c = lexLess3(a.admv.remainingArgsSorted,
                     b.admv.remainingArgsSorted);
        if (c != 0) return c < 0;
        if (a.demandSourceImplId != b.demandSourceImplId)
            return compareSpans(block.ruleInterner.decodeView(a.demandSourceImplId),
                                block.ruleInterner.decodeView(b.demandSourceImplId)) < 0;
        return false;
    };

    // Oracle: the former shape — an in-place std::sort over a record vector.
    std::vector<gl::FiringRecord> oracle = recs;
    std::sort(oracle.begin(), oracle.end(), recordLess);

    // Candidate: the index-sort shape — stable record addresses, a pointer
    // index sorted by the deref'd comparator.
    std::vector<const gl::FiringRecord*> refs;
    for (const gl::FiringRecord& r : recs) refs.push_back(&r);
    std::vector<std::int32_t> idx(refs.size());
    for (std::int32_t k = 0; k < (std::int32_t)refs.size(); ++k) idx[k] = k;
    std::sort(idx.begin(), idx.end(), [&](std::int32_t x, std::int32_t y) {
        return recordLess(*refs[x], *refs[y]);
    });

    // The deref'd sequence field-equals the oracle sequence element-by-element.
    const auto fieldEquals = [](const gl::FiringRecord& a, const gl::FiringRecord& b) {
        if (a.isMarker != b.isMarker) return false;
        if (a.rplExpr2.toStdString() != b.rplExpr2.toStdString()) return false;
        if (a.validityName.toStdString() != b.validityName.toStdString()) return false;
        if (a.levels.size() != b.levels.size()) return false;
        for (std::int32_t i = 0; i < a.levels.size(); ++i)
            if (a.levels[i] != b.levels[i]) return false;
        if (a.originTag.toStdString() != b.originTag.toStdString()) return false;
        if (a.originDeps.size() != b.originDeps.size()) return false;
        for (std::int32_t i = 0; i < a.originDeps.size(); ++i) {
            if (a.originDeps[i].original.toStdString()
                != b.originDeps[i].original.toStdString()) return false;
            if (a.originDeps[i].validityName.toStdString()
                != b.originDeps[i].validityName.toStdString()) return false;
        }
        if (a.doNotDisintegrate != b.doNotDisintegrate) return false;
        if (a.allowOrDisintegration != b.allowOrDisintegration) return false;
        if (a.alreadyKnown != b.alreadyKnown) return false;
        if (a.markerArgsSorted.size() != b.markerArgsSorted.size()) return false;
        for (std::int32_t i = 0; i < a.markerArgsSorted.size(); ++i)
            if (a.markerArgsSorted[i].toStdString()
                != b.markerArgsSorted[i].toStdString()) return false;
        if (a.admv.key.size() != b.admv.key.size()) return false;
        for (std::int32_t i = 0; i < a.admv.key.size(); ++i)
            if (a.admv.key[i].toStdString()
                != b.admv.key[i].toStdString()) return false;
        if (a.admv.remainingArgsSorted.size()
            != b.admv.remainingArgsSorted.size()) return false;
        for (std::int32_t i = 0; i < a.admv.remainingArgsSorted.size(); ++i)
            if (a.admv.remainingArgsSorted[i].toStdString()
                != b.admv.remainingArgsSorted[i].toStdString()) return false;
        if (a.demandSourceImplId != b.demandSourceImplId) return false;
        return true;
    };
    ASSERT_EQ((int)oracle.size(), (int)idx.size());
    for (std::size_t i = 0; i < oracle.size(); ++i) {
        ASSERT_TRUE(fieldEquals(oracle[i], *refs[idx[i]]));
    }
}

TEST(lb_split, phase_helpers_exist) {
    // The performElem phase-split helpers exist with their declared member
    // signatures (this compiles only if each is present). Their behaviour is
    // pure extraction, covered by the byte-identical full-pipeline gate.
    auto p1 = &gl::tests::ProverFixture::performElemPhase1;
    auto p2 = &gl::Phase2Executor::performElemPhase2;
    auto p3 = &gl::tests::ProverFixture::performElemPhase3;
    auto e2 = &gl::Phase2Executor::performElem2;
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_TRUE(p2 != nullptr);
    ASSERT_TRUE(p3 != nullptr);
    ASSERT_TRUE(e2 != nullptr);
}

TEST(lb_split, rt_note_iterations_here_no_tracker_is_noop) {
    // The _HERE iteration helper no-ops when no tracker is active on this thread
    // (g_currentThreadTracker == nullptr) — the phase-2 self-gating path. Must
    // not crash with no tracker.
    gl::rt_tracker::rtNoteIterationsHere(1);
    gl::rt_tracker::rtNoteIterationsHere(0);
    ASSERT_TRUE(true);
}

TEST(lb_split, is_straggler_fair_share) {
    // The split TRIGGER: an LB is a straggler iff its total work exceeds the idle-
    // core fair-share (totalWork / cores) AND clears the setup break-even floor. The
    // work is the split-invariant SUM of the LB's parts (D-117). Fair-share is
    // masking-resistant and self-limiting to at most cores-1 LBs; integer arithmetic
    // keeps the verdict deterministic (two runs byte-identical).
    using EA = gl::tests::ProverFixture;
    const int cores = 8;
    const int64_t floor = 1000;

    // Below fair-share -> not a straggler. Total 800, fairShare 100; 100 is not > 100.
    ASSERT_FALSE(gl::Phase2Executor::isStraggler(100, 800, cores, floor));
    // Above fair-share AND above the floor -> straggler. fairShare 1000; 5000 > 1000.
    ASSERT_TRUE(gl::Phase2Executor::isStraggler(5000, 8000, cores, floor));
    // Above fair-share but BELOW the floor -> not a straggler (setup break-even).
    // fairShare 100; 500 > 100 but 500 < floor 1000.
    ASSERT_FALSE(gl::Phase2Executor::isStraggler(500, 800, cores, floor));
    // Exactly AT fair-share -> not a straggler (strict >).
    ASSERT_FALSE(gl::Phase2Executor::isStraggler(1000, 8000, cores, floor));
    // Just above fair-share and above the floor -> straggler.
    ASSERT_TRUE(gl::Phase2Executor::isStraggler(1001, 8000, cores, /*floor=*/1000));
    // Self-limiting: 5 equal LBs (each 1000, total 5000, C=4, fairShare 1250) ->
    // none exceeds fair-share, a balanced load splits nothing.
    ASSERT_FALSE(gl::Phase2Executor::isStraggler(1000, 5000, 4, 0));
    // One dominant LB among small ones IS flagged: total 1300, C=4, fairShare 325;
    // the 1000-work LB is > 325.
    ASSERT_TRUE(gl::Phase2Executor::isStraggler(1000, 1300, 4, 0));
    // Integer division: totalWork 7, cores 2 -> fairShare 3.
    ASSERT_TRUE(gl::Phase2Executor::isStraggler(4, 7, 2, 0));   // 4 > 3
    ASSERT_FALSE(gl::Phase2Executor::isStraggler(3, 7, 2, 0));  // 3 not > 3
}

TEST(lb_split, disable_lb_split_defaults_false) {
    // Production safety: the diagnostic split-disable flag must default off so a
    // normal build runs the barriered parallel path unchanged. It is set true
    // only for an RT / profiling run (one part per LB, RT tracker homed in
    // performElem2). See D-110.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ASSERT_FALSE(ana.parameters.disable_lb_split);
    ana.parameters.disable_lb_split = true;
    ASSERT_TRUE(ana.parameters.disable_lb_split);
}

TEST(lb_split, min_split_work_defaults_positive) {
    // The straggler trigger's only tunable knob: the setup break-even floor below
    // which an LB is never split (per-bucket work would be under the fixed setup
    // cost). Must default positive so a trivially cheap iteration splits nothing.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ASSERT_TRUE(ana.parameters.min_split_work > 0);
}

TEST(lb_split, lb_split_defaults_true) {
    // The split master switch defaults ON: a config without the key (Peano /
    // Gauss) keeps the statistics-driven split active, so a future main-batch
    // config cannot silently regress to unsplit. Opting out is explicit
    // ("lb_split": false). See D-231.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ASSERT_TRUE(ana.parameters.lb_split);
}

TEST(lb_split, lb_split_config_wiring) {
    // The per-batch wiring that replaced the hard incubator exclusion (the
    // proveKernel gate no longer consults incubator_mode): every production
    // incubator batch opts in, while the statistics trigger keeps balanced
    // small LBs unsplit.
    // See D-231.
    gl::tests::ProverFixture ip1(std::string("IncubatorPeano1"));
    ASSERT_TRUE(ip1.parameters.lb_split);
    gl::tests::ProverFixture ip2(std::string("IncubatorPeano2"));
    ASSERT_TRUE(ip2.parameters.lb_split);
    gl::tests::ProverFixture ig1(std::string("IncubatorGauss1"));
    ASSERT_TRUE(ig1.parameters.lb_split);
    gl::tests::ProverFixture ig2(std::string("IncubatorGauss2"));
    ASSERT_TRUE(ig2.parameters.lb_split);
    gl::tests::ProverFixture ig3(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ig3.parameters.lb_split);
}

TEST(lb_split, max_split_parts_bounds_the_expression_split) {
    // The one split dimension is the expression/bucket split, fanned to logicalCores
    // buckets, so the machine core count must fit under kMaxSplitParts (the
    // proveKernel entry assert).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ASSERT_TRUE(static_cast<int>(ana.logicalCores)
                <= gl::HashRequestGenerator::kMaxSplitParts);
}

TEST(lb_split, name_map_lookup_is_non_minting) {
    // lookup is the read-only counterpart of encode the parallel LB-split
    // executors use on the shared LB (D-116).
    NameMapRig nmRig;
    gl::NameMap& nm = nmRig.nm;

    // "main" is interned at construction -> lookup returns MAIN_ID == encode.
    ASSERT_EQ(nm.lookup("main"), gl::NameMap::MAIN_ID);
    ASSERT_EQ(nm.lookup("main"), nm.encode("main"));

    // A fresh name is absent -> lookup returns the slot-0 sentinel and does NOT
    // mint it: a second lookup still returns 0 (only encode mints).
    const std::string fresh = "(=[42,43])";
    ASSERT_EQ(nm.lookup(fresh), 0);
    ASSERT_EQ(nm.lookup(fresh), 0);

    // encode mints it (non-zero id); lookup now returns that same id.
    const gl::NameId id = nm.encode(fresh);
    ASSERT_NE(id, 0);
    ASSERT_EQ(nm.lookup(fresh), id);
}

TEST(lb_split, burst_deactivates_symbol_signature) {
    // Pins the predicate signature the phase-2 sink calls per head record.
    using DeactFn = bool (gl::HashRuleEvaluator::*)(const gl::Memory&,
                                                     const gl::FiringRecord&);
    DeactFn fn = &gl::HashRuleEvaluator::burstDeactivates;
    ASSERT_TRUE(fn != nullptr);
}

TEST(lb_split, burst_deactivates_contradiction) {
    // primedForContradiction + head and neg(head) both at main -> doomed.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).primedForContradiction) = true;
    const gl::NameId negId = ((mb).nameMap).encode("!(in[2,1])");
    ((mb).intKnownStatements).insert(gl::StatementKey{ negId, gl::NameMap::MAIN_ID },
                                 gl::StatementFlags{ true, false });

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_TRUE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_rejects_branch_local_contradiction) {
    // A branch-local head opposed by a main-scope negation is not a full LB
    // contradiction, so the phase-2 early-exit mirror must keep the burst alive.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).primedForContradiction) = true;
    const gl::NameId negId = ((mb).nameMap).encode("!(in[2,1])");
    ((mb).intKnownStatements).insert(gl::StatementKey{ negId, gl::NameMap::MAIN_ID },
                                 gl::StatementFlags{ true, false });

    gl::FiringRecord fr = makeHeadRecord(
        rig, "(in[2,1])",
        "main_boundary_ordis_(or0[2,1])_((in[2,1]))",
        "implication", "(impA)", false);
    ASSERT_FALSE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_requires_known_negation) {
    // primed but neg(head) absent from intKnownStatements -> no contradiction yet.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).primedForContradiction) = true;

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_FALSE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_plain_lb_never_fires) {
    // Not primed, not recursion: even with neg(head) known no LB role applies.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    const gl::NameId negId = ((mb).nameMap).encode("!(in[2,1])");
    ((mb).intKnownStatements).insert(gl::StatementKey{ negId, gl::NameMap::MAIN_ID },
                                 gl::StatementFlags{ true, false });

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_FALSE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_vacuous_truth) {
    // isPartOfRecursion at "main" + neg(head) known -> vacuous-truth contradiction.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).isPartOfRecursion) = true;
    const gl::NameId negId = ((mb).nameMap).encode("!(in[2,1])");
    ((mb).intKnownStatements).insert(gl::StatementKey{ negId, gl::NameMap::MAIN_ID },
                                 gl::StatementFlags{ true, false });

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_TRUE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_tobeproved_reached) {
    // isPartOfRecursion + head matches a main-scope toBeProved goal -> doomed.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).isPartOfRecursion) = true;
    ((mb).intToBeProved).assignSet(gl::packStatementKey(
        ((mb).nameMap).encode("(in[2,1])"), gl::NameMap::MAIN_ID), nullptr, 0);

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_TRUE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_multigoal_keeps_burst_alive) {
    // Multi-goal induction LB: firing ONE of several toBeProved goals must NOT
    // deactivate. Under LB-split the other goals are owned by sibling parts that
    // have not fired yet; early-exiting here would cut them. Only the sole
    // remaining goal (toBeProved.size()==1) dooms the LB.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).isPartOfRecursion) = true;
    ((mb).intToBeProved).assignSet(gl::packStatementKey(
        ((mb).nameMap).encode("(in[2,1])"), gl::NameMap::MAIN_ID), nullptr, 0);
    ((mb).intToBeProved).assignSet(gl::packStatementKey(
        ((mb).nameMap).encode("(in[3,1])"), gl::NameMap::MAIN_ID), nullptr, 0);

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_FALSE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, burst_deactivates_direct_lb_sole_goal) {
    // Direct (non-recursion) LB reaching its SOLE toBeProved goal must now
    // deactivate: the "toBeProved reached" early-exit is no longer gated on
    // isPartOfRecursion, so single-chapter proofs are eligible too.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    RecordRig rig;
    gl::Memory mb;
    ((mb).isPartOfRecursion) = false;   // Single-chapter proof, not an induction triad
    ((mb).intToBeProved).assignSet(gl::packStatementKey(
        ((mb).nameMap).encode("(in[2,1])"), gl::NameMap::MAIN_ID), nullptr, 0);

    gl::FiringRecord fr =
        makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    ASSERT_TRUE(ana.ruleEvaluator.burstDeactivates(mb, fr));
}

TEST(lb_split, doom_line_packing_and_cas_min) {
    // packDoomLine orders (position, ordinal) pairs lexicographically as plain
    // integers; lowerDoomLine is an atomic CAS-min, so the final line is the
    // minimum over every published trigger regardless of publish order — the
    // deterministic winner selection the split early-exit rests on.
    const int64_t a = gl::packDoomLine(5, 3);
    const int64_t b = gl::packDoomLine(5, 1);   // same position, earlier part
    const int64_t c = gl::packDoomLine(4, 7);   // earlier position wins outright
    ASSERT_TRUE(b < a);
    ASSERT_TRUE(c < b);
    ASSERT_EQ(gl::doomLinePosition(a), (int64_t)5);
    ASSERT_EQ(gl::doomLineOrdinal(a), 3);
    ASSERT_EQ(gl::doomLinePosition(c), (int64_t)4);
    ASSERT_EQ(gl::doomLineOrdinal(c), 7);
    // The sentinel's position sits above any reachable submatch count, so a
    // part comparing its counter against "no line" never stops.
    ASSERT_TRUE(gl::doomLinePosition(gl::kNoDoomLine) > (int64_t(1) << 40));
    // The largest part ordinal round-trips beside a large position.
    const int64_t last = gl::packDoomLine(int64_t(1) << 40,
                                          gl::HashRequestGenerator::kMaxSplitParts - 1);
    ASSERT_EQ(gl::doomLineOrdinal(last), gl::HashRequestGenerator::kMaxSplitParts - 1);
    ASSERT_EQ(gl::doomLinePosition(last), int64_t(1) << 40);

    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::lowerDoomLine(line, a);            // first trigger replaces the sentinel
    ASSERT_EQ(line.load(), a);
    gl::lowerDoomLine(line, c);            // smaller -> replaces
    ASSERT_EQ(line.load(), c);
    gl::lowerDoomLine(line, b);            // larger -> no-op
    ASSERT_EQ(line.load(), c);
    gl::lowerDoomLine(line, gl::packDoomLine(4, 2));  // position tie, earlier part
    ASSERT_EQ(line.load(), gl::packDoomLine(4, 2));
}

TEST(lb_split, apply_firing_records_hypothesis_head_lands_in_its_if_scope) {
    // A new head of an induction hypothesis firing deposits its statement,
    // history line and disintegration signal in the `_if_` scope of its
    // matched premises below the firing scope, never in the firing scope
    // (D-723).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", "main",
        { "(in3[2,5,9,+])", "(in[2,1])" }, false));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const std::string fired = "main_boundary_if_(in3[2,5,9,+])(in[2,1])_shot_(in[5,1])";
    const gl::NameId firedId = mb.nameMap.lookup(gl::StrSpan(fired));
    ASSERT_TRUE(firedId != 0);
    ASSERT_TRUE(gl::ScopeSyntax::isIfScope(mb.nameMap, firedId));
    ASSERT_EQ(mb.nameMap.parentOf(firedId), gl::NameMap::MAIN_ID);
    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    std::set<std::string> scopes;
    for (const auto& st : mailSnap.statements)
        if (st.first.original == "(in[5,1])") scopes.insert(st.first.validityName);
    ASSERT_TRUE(scopes == std::set<std::string>{ fired });
    const gl::ExpressionWithValidity key("(in[5,1])", fired);
    ASSERT_TRUE(mailSnap.exprOriginMap.find(key) != mailSnap.exprOriginMap.end());
    ASSERT_TRUE(mailSnap.disintegrationSignals.find(key) != mailSnap.disintegrationSignals.end());
    const gl::ExpressionWithValidity atMain("(in[5,1])", "main");
    ASSERT_TRUE(mailSnap.exprOriginMap.find(atMain) == mailSnap.exprOriginMap.end());
    ASSERT_TRUE(mailSnap.disintegrationSignals.find(atMain) == mailSnap.disintegrationSignals.end());
}

TEST(lb_split, apply_firing_records_drops_a_hypothesis_head_at_or_below_an_if_scope) {
    // At or below an `_if_` scope the induction hypothesis does not fire: its
    // head records leave no statement, history line, signal or further
    // `_if_` scope, while an ordinary head there deposits as usual
    // (D-723).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    const gl::NameId root = mb.nameMap.encode(std::string("main"));
    const gl::NameId fired = mb.nameMap.encodePush(root, std::string("if_(in[2,1])_shot_(in[4,1])"));
    const std::string firedName = mb.nameMap.decode(fired);
    const std::string below = mb.nameMap.decode(
        mb.nameMap.encodePush(fired, std::string("ordis_(or9[a,6,9])_((=[a,9]))")));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", firedName, { "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[6,1])", below, { "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHeadRecord(rig, "(in[7,1])", firedName, "implication", "(impA)", false));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    std::set<std::string> deposited;
    for (const auto& st : mailSnap.statements) deposited.insert(st.first.original);
    ASSERT_TRUE(deposited == std::set<std::string>{ "(in[7,1])" });
    for (const char* dropped : { "(in[5,1])", "(in[6,1])" }) {
        for (const std::string& scope : { firedName, below }) {
            const gl::ExpressionWithValidity key(dropped, scope);
            ASSERT_TRUE(mailSnap.exprOriginMap.find(key) == mailSnap.exprOriginMap.end());
            ASSERT_TRUE(mailSnap.disintegrationSignals.find(key) == mailSnap.disintegrationSignals.end());
        }
    }
    ASSERT_TRUE(mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in[7,1])", firedName))
                != mailSnap.exprOriginMap.end());
    ASSERT_TRUE(mb.nameMap.lookup(gl::StrSpan(firedName + "_boundary_if_(in[2,1])_shot_(in[5,1])")) == 0);
    ASSERT_TRUE(mb.nameMap.lookup(gl::StrSpan(below + "_boundary_if_(in[2,1])_shot_(in[6,1])")) == 0);
}

TEST(lb_split, apply_firing_records_drops_a_hypothesis_head_on_a_seen_if_fact) {
    // A contradiction scope sees the `_if_` scopes of its ancestors, but the
    // induction hypothesis never fires on what they hold: a head whose
    // premise lies in an `_if_` scope leaves no statement, history line or
    // `_if_` scope, while a head on the contradiction scope's own facts lands
    // in an `_if_` scope below it (D-732).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    const gl::NameId root = mb.nameMap.encode(std::string("main"));
    const std::string firedName = mb.nameMap.decode(
        mb.nameMap.encodePush(root, std::string("if_(in[2,1])_shot_(in[4,1])")));
    const std::string contraName = mb.nameMap.decode(
        mb.nameMap.encodePush(root, std::string("contradiction_!(in[3,1])")));
    const auto withPremiseScope = [&rig](gl::FiringRecord r, const std::string& scope) {
        const gl::SealedExpressionWithValidity deps[2] = {
            gl::SealedExpressionWithValidity{ rig.s("(impH)"), rig.s("main") },
            gl::SealedExpressionWithValidity{ rig.s("(in[2,1])"), rig.s(scope) } };
        r.originDeps = gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
            rig.pages, deps, 2);
        return r;
    };
    rig.pages.appendRecord(withPremiseScope(
        makeHypothesisRecord(rig, "(in[5,1])", contraName, { "(in[2,1])" }, false), firedName));
    rig.pages.appendRecord(withPremiseScope(
        makeHypothesisRecord(rig, "(in[6,1])", contraName, { "(in[2,1])" }, false), contraName));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    const std::string landed = contraName + "_boundary_if_(in[2,1])_shot_(in[6,1])";
    std::set<std::pair<std::string, std::string>> deposited;
    for (const auto& st : mailSnap.statements)
        deposited.insert({ st.first.original, st.first.validityName });
    ASSERT_TRUE((deposited == std::set<std::pair<std::string, std::string>>{ { "(in[6,1])", landed } }));
    for (const std::string& scope : { contraName, landed }) {
        const gl::ExpressionWithValidity key("(in[5,1])", scope);
        ASSERT_TRUE(mailSnap.exprOriginMap.find(key) == mailSnap.exprOriginMap.end());
    }
    ASSERT_TRUE(mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in[6,1])", landed))
                != mailSnap.exprOriginMap.end());
}

TEST(lb_split, apply_firing_records_one_if_scope_per_hypothesis_instance) {
    // Firings of one hypothesis instance under other spellings open one
    // `_if_` scope: the first in canonical order deposits its head there, a
    // repeat identical up to the firing scope's classes publishes nothing,
    // and another head opens its own scope (D-724).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    gl::Memory mb;
    mb.level = 2;
    mb.nameMap.encode("main");
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "6", "7" }, mb.nameMap);
    mb.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    ana.equivalenceProcessor.refreshCanonicalClasses(mb, gl::NameMap::MAIN_ID);
    RecordRig rig;
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", "main",
        { "(in3[2,7,9,+])", "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", "main",
        { "(in3[2,6,9,+])", "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[8,1])", "main",
        { "(in3[2,7,9,+])", "(in[2,1])" }, false));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    std::multiset<std::pair<std::string, std::string>> deposited;
    for (const auto& st : mailSnap.statements)
        deposited.insert({ st.first.original, st.first.validityName });
    ASSERT_TRUE((deposited == std::multiset<std::pair<std::string, std::string>>{
        { "(in[5,1])", "main_boundary_if_(in3[2,6,9,+])(in[2,1])_shot_(in[5,1])" },
        { "(in[8,1])", "main_boundary_if_(in3[2,7,9,+])(in[2,1])_shot_(in[8,1])" } }));
    ASSERT_EQ(mailSnap.disintegrationSignals.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(mb.nameMap.lookup(gl::StrSpan(std::string(
        "main_boundary_if_(in3[2,7,9,+])(in[2,1])_shot_(in[5,1])"))) == 0);
}

TEST(lb_split, apply_firing_records_known_hypothesis_head_keeps_its_scope) {
    // A hypothesis head already known at the firing scope or above adds no
    // statement and opens no `_if_` scope; its history line stays at the
    // firing scope (D-723).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", "main", { "(in[2,1])" }, true));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    ASSERT_TRUE(mb.nameMap.lookup(gl::StrSpan(std::string("main_boundary_if_(in[2,1])_shot_(in[5,1])"))) == 0);
    const gl::Mail mailSnap = gl::makeHeapMail(((mb).sameIterationInternalMail),
                                               ((mb).nameMap), ((mb).originInterner));
    ASSERT_TRUE(mailSnap.statements.empty());
    ASSERT_TRUE(mailSnap.disintegrationSignals.empty());
    ASSERT_TRUE(mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in[5,1])", "main"))
                != mailSnap.exprOriginMap.end());
}
