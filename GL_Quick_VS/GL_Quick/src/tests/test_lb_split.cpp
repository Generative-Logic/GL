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
#include "../logical_block/bracket_opening_processor.hpp"
#include "bracket_lemma_registry_fixture.hpp"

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

// Two markers equal in content but fired by two copies stream in ascending
// `joinChunk` order (1-part and 2-part) into deferredIntegrationPreps while
// deduplicating their identical algebra key in admissionKeysAlgebra.
TEST(lb_split, apply_firing_records_orders_markers_by_join_chunk) {
    for (int partsMode = 1; partsMode <= 2; ++partsMode) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        RecordRig rigA;
        RecordRig rigB;
        gl::Memory mb;
        const int32_t copyB = mb.ruleInterner.encode(std::string("(copyB)"));
        const int32_t copyA = mb.ruleInterner.encode(std::string("(copyA)"));
        ASSERT_TRUE(copyB < copyA);
        gl::FiringRecord first = makeMarkerRecord(rigA, "(in3[1,marker,2,3])", "main", "(k1)", copyB);
        first.joinChunk = 0;
        if (partsMode == 1) {
            gl::FiringRecord second = makeMarkerRecord(rigA, "(in3[1,marker,2,3])", "main", "(k1)", copyA);
            second.joinChunk = 1;
            rigA.pages.appendRecord(first);
            rigA.pages.appendRecord(second);
            gl::SealedPageSet* parts[1] = { &rigA.pages };
            ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        } else {
            gl::FiringRecord second = makeMarkerRecord(rigB, "(in3[1,marker,2,3])", "main", "(k1)", copyA);
            second.joinChunk = 1;
            // Deliberately pass part with chunk 1 first and chunk 0 second.
            rigB.pages.appendRecord(second);
            rigA.pages.appendRecord(first);
            gl::SealedPageSet* parts[2] = { &rigB.pages, &rigA.pages };
            ana.ruleEvaluator.applyFiringRecords(mb, parts, 2);
        }
        ASSERT_EQ(static_cast<int>(mb.deferredIntegrationPreps.size()), 2);
        ASSERT_EQ(mb.deferredIntegrationPreps[0].ruleCopyId, copyB);
        ASSERT_EQ(mb.deferredIntegrationPreps[1].ruleCopyId, copyA);
        ASSERT_EQ(static_cast<int>(mb.admissionKeysAlgebra.size()), 1);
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
    // The load-bearing property for the LB split: merging records from
    // disjoint chunks yields identical container state whether run as one part
    // or across split parts handed in either part order.
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;

    gl::FiringRecord h1 = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false);
    h1.joinChunk = 0;
    gl::FiringRecord h2 = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impB)", false);
    h2.joinChunk = 1;
    gl::FiringRecord m1 = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)");
    m1.joinChunk = 2;
    gl::FiringRecord m2 = makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k2)");
    m2.joinChunk = 3;

    // One-part unsplit order (chunks 0..3).
    RecordRig rigA;
    rigA.pages.appendRecord(h1);
    rigA.pages.appendRecord(h2);
    rigA.pages.appendRecord(m1);
    rigA.pages.appendRecord(m2);

    gl::Memory mbA;
    gl::SealedPageSet* partsA[1] = { &rigA.pages };
    ana.ruleEvaluator.applyFiringRecords(mbA, partsA, 1);

    // Two-part variant: disjoint chunks split across TWO page sets handed in both
    // part orders — chunk-order merge reproduces the unsplit deposits identically.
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
            if (a.forceExistence != b.forceExistence) return a.forceExistence < b.forceExistence;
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
        if (a.forceExistence != b.forceExistence) return false;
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
    // `_if_` scope: the first in chunk order deposits its head there, a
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
        { "(in[5,1])", "main_boundary_if_(in3[2,7,9,+])(in[2,1])_shot_(in[5,1])" },
        { "(in[8,1])", "main_boundary_if_(in3[2,7,9,+])(in[2,1])_shot_(in[8,1])" } }));
    ASSERT_EQ(mailSnap.disintegrationSignals.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(mb.nameMap.lookup(gl::StrSpan(std::string(
        "main_boundary_if_(in3[2,6,9,+])(in[2,1])_shot_(in[5,1])"))) == 0);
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

TEST(lb_split, update_straggler_splits_sets_and_resets_parts_and_excludes_doomed) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.logicalCores = 4;
    ana.parameters.lb_split = true;
    ana.parameters.disable_lb_split = false;
    ana.parameters.join_block_split = true;
    ana.parameters.min_split_work = 0;
    gl::Memory straggler;
    gl::Memory small;
    gl::Memory doomed;
    straggler.numberOfParts = 1;
    small.numberOfParts = 4;
    doomed.numberOfParts = 4;
    std::vector<gl::Memory*> active{ &straggler, &small, &doomed };
    const int64_t high = gl::JoinFiring::kSplitMinimumWork * 4;
    // Doomed holds massive work that would dwarf fairShare if included in T.
    const std::vector<int64_t> lbTotalSub{ high, 10, high * 100 };
    const std::vector<int64_t> lbMaxSub{ high, 10, high * 100 };
    const std::vector<char> lbDoomed{ 0, 0, 1 };

    ana.phase2Executor.updateStragglerSplits(active, lbTotalSub, lbMaxSub, lbDoomed);
    ASSERT_TRUE(straggler.numberOfParts > 1);
    ASSERT_EQ(small.numberOfParts, static_cast<gl::NameId>(1));
    ASSERT_EQ(doomed.numberOfParts, static_cast<gl::NameId>(1));

    // When all blocks hold tiny work, the promoted straggler demotes back to 1.
    const std::vector<int64_t> tinyWork{ 10, 10, 0 };
    const std::vector<char> noDoom{ 0, 0, 0 };
    ana.phase2Executor.updateStragglerSplits(active, tinyWork, tinyWork, noDoom);
    ASSERT_EQ(straggler.numberOfParts, static_cast<gl::NameId>(1));
}

TEST(lb_split, apply_firing_records_dedup_picks_min_levels_with_matching_origin_and_merges_signals) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;

    gl::FiringRecord higherLv = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impHigher)", false);
    const int lv2[2] = { 0, 2 };
    higherLv.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lv2, 2);
    higherLv.doNotDisintegrate = true;
    higherLv.allowOrDisintegration = false;
    higherLv.forceExistence = false;
    higherLv.iteration = 4;
    higherLv.joinChunk = 0;

    gl::FiringRecord lowerLv = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impLower)", false);
    const int lv0[1] = { 0 };
    lowerLv.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lv0, 1);
    lowerLv.doNotDisintegrate = false;
    lowerLv.allowOrDisintegration = true;
    lowerLv.forceExistence = true;
    lowerLv.iteration = 1;
    lowerLv.joinChunk = 1;

    gl::FiringRecord tieLv = makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impLaterTie)", false);
    tieLv.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lv0, 1);
    tieLv.doNotDisintegrate = true;
    tieLv.iteration = 9;
    tieLv.joinChunk = 2;

    rig.pages.appendRecord(higherLv);
    rig.pages.appendRecord(lowerLv);
    rig.pages.appendRecord(tieLv);
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
    ASSERT_EQ(mailSnap.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE((mailSnap.statements.begin()->second == std::set<int>{ 0 }));
    const gl::ExpressionWithValidity key("(in[2,1])", "main");
    const auto oit = mailSnap.exprOriginMap.find(key);
    ASSERT_TRUE(oit != mailSnap.exprOriginMap.end());
    ASSERT_EQ(oit->second.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(oit->second[0].second[0].original, std::string("(impLower)"));
    const auto sit = mailSnap.disintegrationSignals.find(key);
    ASSERT_TRUE(sit != mailSnap.disintegrationSignals.end());
    ASSERT_FALSE(sit->second.doNotDisintegrate);
    ASSERT_TRUE(sit->second.allowOrDisintegration);
    ASSERT_EQ(sit->second.iteration, 1);
}

TEST(lb_split, apply_firing_records_dedups_markers_demands_and_preserves_exemptions) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;

    // 1. Marker prep, algebra key, catch permission, and demand deduplication.
    {
        RecordRig rig;
        gl::Memory mb;
        const int32_t copy1 = mb.ruleInterner.encode(std::string("(copy1)"));
        const int32_t copy2 = mb.ruleInterner.encode(std::string("(copy2)"));
        const int32_t gateRule = mb.ruleInterner.encode(std::string("(gateRule)"));
        mb.lbMemory.catchGateKeys.insertSorted(gateRule, 7);

        // Two identical markers for copy1 -> 1 prep, 1 algebra.
        rig.pages.appendRecord(makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)", copy1));
        rig.pages.appendRecord(makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)", copy1));
        // Second copy with identical algebra key -> adds 1 prep for copy2, 0 more algebra.
        rig.pages.appendRecord(makeMarkerRecord(rig, "(in3[1,marker,2,3])", "main", "(k1)", copy2));
        // Duplicate catch permissions -> 1 catchPermissionRecord.
        rig.pages.appendRecord(makeMarkerRecord(rig, "(in3[4,marker,5,6])", "main", "(kg)", gateRule));
        rig.pages.appendRecord(makeMarkerRecord(rig, "(in3[4,marker,5,6])", "main", "(kg)", gateRule));

        // Duplicate OR demand & goal near-miss vs distinct source/levels.
        const auto addDemand = [&](const std::string& expr, int32_t src, bool nearMiss, const int* lvs, int lvN) {
            gl::FiringRecord d;
            d.isOrdis2Demand = true;
            d.isGoalNearMiss = nearMiss;
            d.rplExpr2 = rig.s(expr);
            d.validityName = rig.s("main");
            d.demandSourceImplId = src;
            d.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lvs, lvN);
            rig.pages.appendRecord(d);
        };
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        addDemand("(in[2,1])", copy1, false, lv0, 1);
        addDemand("(in[2,1])", copy1, false, lv0, 1); // duplicate
        addDemand("(in[2,1])", copy1, false, lv1, 1); // different levels -> kept
        addDemand("(in[2,1])", copy1, true, lv0, 1);  // goalNearMiss
        addDemand("(in[2,1])", copy2, true, lv1, 1);  // same nearMiss (expr, scope) -> collapsed

        gl::SealedPageSet* parts[1] = { &rig.pages };
        ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        ASSERT_EQ(mb.deferredIntegrationPreps.size(), static_cast<std::size_t>(2));
        ASSERT_EQ(mb.admissionKeysAlgebra.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(mb.catchPermissionRecords.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(mb.admissionKeysOrdis2.size(), static_cast<std::size_t>(3));
    }

    // 2. Plain heads deduplicate across non-compressor bursts even when max_origin_per_expr > 1.
    {
        ana.parameters.max_origin_per_expr = 30;
        RecordRig rig;
        gl::Memory mb;
        rig.pages.appendRecord(makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false));
        rig.pages.appendRecord(makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impB)", false));
        gl::SealedPageSet* parts[1] = { &rig.pages };
        ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
        ASSERT_EQ(mailSnap.statements.size(), static_cast<std::size_t>(1));
        const auto it = mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in[2,1])", "main"));
        ASSERT_TRUE(it != mailSnap.exprOriginMap.end());
        ASSERT_EQ(it->second.size(), static_cast<std::size_t>(1));
    }

    // 3. compressor_mode keeps multiple origins even with max_origin_per_expr == 1.
    {
        ana.parameters.max_origin_per_expr = 1;
        ana.parameters.compressor_mode = true;
        ana.parameters.compressor_max_origins_per_expr = 2;
        RecordRig rig;
        gl::Memory mb;
        rig.pages.appendRecord(makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impA)", false));
        rig.pages.appendRecord(makeHeadRecord(rig, "(in[2,1])", "main", "implication", "(impB)", false));
        gl::SealedPageSet* parts[1] = { &rig.pages };
        ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
        const auto it = mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in[2,1])", "main"));
        ASSERT_TRUE(it != mailSnap.exprOriginMap.end());
        ASSERT_EQ(it->second.size(), static_cast<std::size_t>(2));
        ana.parameters.compressor_mode = false;
    }

    // 4. Bracket lemma heads bypass plain-head dedup and apply in canonical sorted
    //    order across chunks so forceBracketHead picks the canonical winner first.
    {
        const gl::tests::BracketLemmaRegistryGuard bracketGuard;
        gl::tests::ProverFixture fta(std::string("FTA"));
        fta.parameters.trackHistory = true;
        fta.parameters.compressor_mode = false;
        fta.parameters.max_origin_per_expr = 30;
        const std::string xHead = fta.structuralCompiler.compileExpression(
            "!(>[16](in3[9,12,16,5])(>[17](in3[9,13,17,5])(>[18](in3[10,12,18,5])(>[19](in3[10,13,19,5])"
            "(>[20](in3[16,17,20,4])(>[21](in3[18,19,21,4])!(in3[15,21,20,4])))))))");
        fta.definitions.syncStaticImage();
        const std::string xHeadLarger = "(zzzz[1,2,3,4])";
        ASSERT_LT(xHead, xHeadLarger);
        const std::string bracketRule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](residual[9,10,11,4])(>[12,13,14](in3[12,13,14,4])"
            "(>[15](in3[11,14,15,5])" + xHead + "))))";
        ASSERT_GE(fta.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(bracketRule)), 0);

        RecordRig rig;
        gl::Memory root;
        root.nameMap.encode("main");
        gl::Memory mb;
        mb.directProofBlock = true;
        mb.parentMemory = &root;
        mb.nameMap.encode("main");
        const int lv1[1] = { 1 };
        const int lv2[1] = { 2 };
        const gl::SealedExpressionWithValidity deps[5] = {
            { rig.s(bracketRule), rig.s("main") },
            { rig.s("(AnchorFTA[N,i0,s,+,*,i1,i2,id])"), rig.s("main") },
            { rig.s("(residual[9,10,11,+])"), rig.s("main") },
            { rig.s("(in3[9,10,12,+])"), rig.s("main") },
            { rig.s("(in3[11,12,13,*])"), rig.s("main") }
        };
        gl::FiringRecord bLarger;
        bLarger.isMarker = false;
        bLarger.rplExpr2 = rig.s(xHeadLarger);
        bLarger.validityName = rig.s("main");
        bLarger.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lv1, 1);
        bLarger.originTag = rig.s("implication");
        bLarger.originDeps = gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(rig.pages, deps, 5);
        bLarger.joinChunk = 0;

        gl::FiringRecord bSmaller = bLarger;
        bSmaller.rplExpr2 = rig.s(xHead);
        bSmaller.levels = gl::SealedSpan<int>::copyFrom(rig.pages, lv2, 1);
        bSmaller.joinChunk = 1;

        rig.pages.appendRecord(bLarger);
        rig.pages.appendRecord(bSmaller);
        gl::SealedPageSet* parts[1] = { &rig.pages };
        fta.ruleEvaluator.applyFiringRecords(mb, parts, 1);
        const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
        ASSERT_EQ(mailSnap.statements.size(), static_cast<std::size_t>(2));
        const gl::NameId smallId = mb.nameMap.lookup(gl::StrSpan(xHead));
        const gl::NameId largeId = mb.nameMap.lookup(gl::StrSpan(xHeadLarger));
        ASSERT_NE(smallId, 0);
        ASSERT_NE(largeId, 0);
        ASSERT_TRUE(mb.lbMemory.bracketForcedHeads.contains(
            gl::packInt32Pair(static_cast<int32_t>(smallId), static_cast<int32_t>(gl::NameMap::MAIN_ID))));
        ASSERT_FALSE(mb.lbMemory.bracketForcedHeads.contains(
            gl::packInt32Pair(static_cast<int32_t>(largeId), static_cast<int32_t>(gl::NameMap::MAIN_ID))));
    }

    // 5. drainDeferredIntegrationPreps deduplicates equal (goalId, validity, expression).
    {
        RecordRig rig;
        gl::Memory mb;
        mb.nameMap.encode("main");
        const int32_t copy1 = mb.ruleInterner.encode(std::string("(copy1)"));
        const int32_t copy2 = mb.ruleInterner.encode(std::string("(copy2)"));
        const gl::SealedString args[3] = { rig.s("+"), rig.s("1"), rig.s("2") };
        const auto argsSpan = gl::SealedSpan<gl::SealedString>::copyFrom(rig.pages, args, 3);
        const int beforePi = mb.startIntPi;
        // Same (expr, main) across two copies both with goalId == 0 -> prepared once.
        mb.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{
            rig.s("(in3[1,2,marker,+])"), argsSpan, rig.s("main"), copy1 });
        mb.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{
            rig.s("(in3[1,2,marker,+])"), argsSpan, rig.s("main"), copy2 });
        ana.admissionMemory.drainDeferredIntegrationPreps(mb);
        ASSERT_EQ(mb.integrationPreparedMarker.count(), 1);
        ASSERT_EQ(mb.startIntPi, beforePi + 1);
        mb.deferredIntegrationPreps.clear();
    }
}

TEST(lb_split, apply_firing_records_integer_hints_and_already_known_cap1_skip) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory hinted;
    gl::Memory fallback;

    const std::string exprNew = "(in[1,1])";
    const std::string exprKnown = "(in[2,1])";
    const std::string val = "main";
    const gl::NameId hVal = hinted.nameMap.encode(val);
    const gl::NameId hNew = hinted.nameMap.encode(exprNew);
    const gl::NameId hKnown = hinted.nameMap.encode(exprKnown);

    const std::string dep0Str = "(in[0,1])";
    const gl::OriginDep d0[1] = { { gl::StrSpan(dep0Str), gl::StrSpan(val) } };
    gl::addOriginEncoded(hinted.exprOriginMap, hinted.originInterner,
        gl::StrSpan(exprKnown), gl::StrSpan(val), gl::OriginTag::compilation, d0, 1, 1);

    gl::FiringRecord rNew = makeHeadRecord(rig, exprNew, val, "implication", "(imp1)", false);
    gl::FiringRecord rNewHinted = rNew;
    rNewHinted.validityId = hVal;
    rNewHinted.knownHeadId = hNew;

    gl::FiringRecord rKnownHinted = makeHeadRecord(rig, exprKnown, val, "implication", "(never_minted_known)", true);
    rKnownHinted.validityId = hVal;
    rKnownHinted.knownHeadId = hKnown;

    RecordRig rigF;
    gl::FiringRecord rNewF = makeHeadRecord(rigF, exprNew, val, "implication", "(imp1)", false);

    rig.pages.appendRecord(rNewHinted);
    rig.pages.appendRecord(rKnownHinted);
    rigF.pages.appendRecord(rNewF);

    gl::SealedPageSet* partsH[1] = { &rig.pages };
    gl::SealedPageSet* partsF[1] = { &rigF.pages };
    ana.ruleEvaluator.applyFiringRecords(hinted, partsH, 1);
    ana.ruleEvaluator.applyFiringRecords(fallback, partsF, 1);

    // Cap-1 alreadyKnown head did not mint or add a duplicate origin row.
    ASSERT_EQ(hinted.originInterner.lookup(gl::StrSpan("(never_minted_known)")), 0);
    const gl::Mail mH = gl::makeHeapMail(hinted.sameIterationInternalMail, hinted.nameMap, hinted.originInterner);
    const gl::Mail mF = gl::makeHeapMail(fallback.sameIterationInternalMail, fallback.nameMap, fallback.originInterner);
    ASSERT_EQ(mH.statements.size(), mF.statements.size());
    ASSERT_EQ(mH.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(mH.exprOriginMap == mF.exprOriginMap);

    // copyOriginRowsToMailOut zero-copy path + cap-before-mint check.
    const std::string exprCopy = "(in[3,1])";
    const std::string depCopyStr = "(in[4,1])";
    const gl::OriginDep dCopy[1] = { { gl::StrSpan(depCopyStr), gl::StrSpan(val) } };
    gl::addOriginEncoded(hinted.exprOriginMap, hinted.originInterner,
        gl::StrSpan(exprCopy), gl::StrSpan(val), gl::OriginTag::implication, dCopy, 1, 1);
    ana.proofHistory.copyOriginRowsToMailOut(hinted, gl::StrSpan(exprCopy), gl::StrSpan(val), 1);
    ASSERT_NE(hinted.mailOutInterner.lookup(gl::StrSpan(depCopyStr)), 0);
}

TEST(lb_split, absorb_already_stored_door_fast_path_preserves_history_and_canon_bridge) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    ana.parameters.skip_eq_classes = false;
    gl::Memory mb;
    const std::string mainStr = "main";
    const std::string eqStr = "(=[a,b])";
    const std::string in1Str = "(in[1,1])";
    const std::string inbStr = "(in[b,1])";
    const std::string inaStr = "(in[a,1])";
    const std::string depAStr = "(in[0,1])";
    const std::string depEqStr = "(in[1,1])";
    const gl::OriginDep dA[1] = { { gl::StrSpan(depAStr), gl::StrSpan(mainStr) } };
    const gl::OriginDep dEq[1] = { { gl::StrSpan(depEqStr), gl::StrSpan(mainStr) } };

    // Deposit equality (= [a,b]) + (in[1,1]) through internal mail + standardProcessing.
    const int lv0[1] = { 0 };
    gl::insertInternalStatement(mb.nextIterationInternalMail, mb.nameMap,
        gl::StrSpan(eqStr), gl::StrSpan(mainStr), lv0, 1);
    gl::addInternalMailOrigin(mb.nextIterationInternalMail, mb.originInterner,
        gl::StrSpan(eqStr), gl::StrSpan(mainStr), gl::OriginTag::compilation, dEq, 1, 1);
    gl::insertInternalStatement(mb.nextIterationInternalMail, mb.nameMap,
        gl::StrSpan(in1Str), gl::StrSpan(mainStr), lv0, 1);
    gl::addInternalMailOrigin(mb.nextIterationInternalMail, mb.originInterner,
        gl::StrSpan(in1Str), gl::StrSpan(mainStr), gl::OriginTag::implication, dA, 1, 1);

    ana.logicBlockOperations.standardProcessing(mb, nullptr, mb.nextIterationInternalMail, mb.sameIterationInternalMail, 0);

    // Second round: (in[b,1]) should canonicalize onto (in[a,1]) via (= [a,b]) with an equality1 bridge.
    gl::insertInternalStatement(mb.nextIterationInternalMail, mb.nameMap,
        gl::StrSpan(inbStr), gl::StrSpan(mainStr), lv0, 1);
    gl::addInternalMailOrigin(mb.nextIterationInternalMail, mb.originInterner,
        gl::StrSpan(inbStr), gl::StrSpan(mainStr), gl::OriginTag::implication, dA, 1, 1);
    ana.logicBlockOperations.standardProcessing(mb, nullptr, mb.nextIterationInternalMail, mb.sameIterationInternalMail, 0);

    const gl::NameId p1Id = mb.nameMap.lookup(gl::StrSpan(in1Str));
    const gl::NameId paId = mb.nameMap.lookup(gl::StrSpan(inaStr));
    ASSERT_NE(p1Id, 0);
    ASSERT_NE(paId, 0);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ p1Id, gl::NameMap::MAIN_ID }) != nullptr);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ paId, gl::NameMap::MAIN_ID }) != nullptr);

    int64_t pkPa = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, gl::StrSpan(inaStr), gl::StrSpan(mainStr), pkPa));
    const int32_t oidPa = mb.exprOriginMap.lookup(pkPa);
    ASSERT_NE(oidPa, 0);
    ASSERT_EQ(mb.exprOriginMap.recordsAt(oidPa)[0].first, gl::OriginTag::equality1);
}

TEST(lb_split, prefix_packed_origin_interner_absorb_and_mail_out_copy_work) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.skip_eq_classes = false;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 2;
    gl::Memory mb;
    gl::LbArena scratch(&gl::staticMemory());

    const std::string mainStr = "main";
    const std::string prefA(280, 'a');
    const std::string prefB(280, 'b');
    const std::string nodeA = "nodeA_" + prefA;
    const std::string nodeB = "nodeB_" + prefB;
    const std::string eqStr = "(=[" + nodeA + "," + nodeB + "])";
    const std::string in1Str = "(in[1," + nodeA + "])";
    const std::string depLongA = "(q[" + prefA + "0])";
    const std::string depLongB = "(q[" + prefA + "1])";

    // Populate originInterner with >= 1200 shared-prefix strings and pack prefixes
    // before absorbing internal mail origins and copying origin rows to mailOut.
    for (int i = 0; i < 1200; ++i) {
        mb.originInterner.encode("(=[" + std::string(280, 'p') + std::to_string(i) + ",0])");
    }
    mb.originInterner.encode(eqStr);
    mb.originInterner.encode(in1Str);
    mb.originInterner.encode(depLongA);
    mb.originInterner.encode(depLongB);
    mb.lbMemory.originStrings.keyStore().packPrefixes(scratch);
    ASSERT_TRUE(mb.originInterner.prefixPacked());

    const gl::OriginDep depsEq[1] = { { gl::StrSpan(depLongA), gl::StrSpan(mainStr) } };
    const gl::OriginDep depsIn[1] = { { gl::StrSpan(depLongB), gl::StrSpan(mainStr) } };
    const int lv0[1] = { 0 };
    gl::insertInternalStatement(mb.nextIterationInternalMail, mb.nameMap,
        gl::StrSpan(eqStr), gl::StrSpan(mainStr), lv0, 1);
    gl::addInternalMailOrigin(mb.nextIterationInternalMail, mb.originInterner,
        gl::StrSpan(eqStr), gl::StrSpan(mainStr), gl::OriginTag::compilation, depsEq, 1, 2);
    gl::insertInternalStatement(mb.nextIterationInternalMail, mb.nameMap,
        gl::StrSpan(in1Str), gl::StrSpan(mainStr), lv0, 1);
    gl::addInternalMailOrigin(mb.nextIterationInternalMail, mb.originInterner,
        gl::StrSpan(in1Str), gl::StrSpan(mainStr), gl::OriginTag::implication, depsIn, 1, 2);

    ASSERT_TRUE(mb.originInterner.prefixPacked());
    ana.logicBlockOperations.standardProcessing(
        mb, nullptr, mb.nextIterationInternalMail, mb.sameIterationInternalMail, 0);

    int64_t pkEq = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, gl::StrSpan(eqStr), gl::StrSpan(mainStr), pkEq));
    ASSERT_NE(mb.exprOriginMap.lookup(pkEq), 0);

    int64_t pkIn = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, gl::StrSpan(in1Str), gl::StrSpan(mainStr), pkIn));
    ASSERT_NE(mb.exprOriginMap.lookup(pkIn), 0);

    ana.proofHistory.copyOriginRowsToMailOut(mb, gl::StrSpan(in1Str), gl::StrSpan(mainStr), 2);
    ana.proofHistory.copyOriginRowsToMailOut(mb, gl::StrSpan(eqStr), gl::StrSpan(mainStr), 2);

    int64_t pkMailIn = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.mailOutInterner, gl::StrSpan(in1Str), gl::StrSpan(mainStr), pkMailIn));
    ASSERT_NE(mb.mailOut.origins_.lookup(pkMailIn), 0);
    ASSERT_NE(mb.mailOutInterner.lookup(gl::StrSpan(depLongB)), 0);
    ASSERT_NE(mb.mailOutInterner.lookup(gl::StrSpan(depLongA)), 0);
}

TEST(lb_split, apply_firing_records_drops_hypothesis_head_in_positive_contradiction_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.compressor_mode = false;
    ana.parameters.max_origin_per_expr = 1;
    RecordRig rig;
    gl::Memory mb;
    const gl::NameId root = mb.nameMap.encode(std::string("main"));
    const gl::NameId posContra = mb.nameMap.encodePush(root, std::string("contradiction_(p[1])"));
    const std::string posContraName = mb.nameMap.decode(posContra);
    const std::string belowPos = mb.nameMap.decode(
        mb.nameMap.encodePush(posContra, std::string("ordis_(or9[a,6,9])_((=[a,9]))")));
    const std::string negContraName = mb.nameMap.decode(
        mb.nameMap.encodePush(root, std::string("contradiction_!(p[1])")));

    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[5,1])", posContraName, { "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[6,1])", belowPos, { "(in[2,1])" }, false));
    rig.pages.appendRecord(makeHeadRecord(rig, "(in[7,1])", posContraName, "implication", "(impA)", false));
    rig.pages.appendRecord(makeHypothesisRecord(rig, "(in[8,1])", negContraName, { "(in[2,1])" }, false));
    gl::SealedPageSet* parts[1] = { &rig.pages };
    ana.ruleEvaluator.applyFiringRecords(mb, parts, 1);

    const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap, mb.originInterner);
    const std::string negIfScope = negContraName + "_boundary_if_(in[2,1])_shot_(in[8,1])";
    std::set<std::pair<std::string, std::string>> deposited;
    for (const auto& st : mailSnap.statements) {
        deposited.insert({ st.first.original, st.first.validityName });
    }
    ASSERT_TRUE((deposited == std::set<std::pair<std::string, std::string>>{
        { "(in[7,1])", posContraName },
        { "(in[8,1])", negIfScope } }));
    for (const auto& dropped : std::vector<std::pair<std::string, std::string>>{
             { "(in[5,1])", posContraName },
             { "(in[6,1])", belowPos } }) {
        const gl::ExpressionWithValidity key(dropped.first, dropped.second);
        ASSERT_TRUE(mailSnap.exprOriginMap.find(key) == mailSnap.exprOriginMap.end());
        ASSERT_TRUE(mailSnap.disintegrationSignals.find(key) == mailSnap.disintegrationSignals.end());
    }
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan(posContraName + "_boundary_if_(in[2,1])_shot_(in[5,1])")), 0);
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan(belowPos + "_boundary_if_(in[2,1])_shot_(in[6,1])")), 0);
    ASSERT_NE(mb.nameMap.lookup(gl::StrSpan(negIfScope)), 0);
}
