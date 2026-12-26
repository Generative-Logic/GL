/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the admission-tail reshuffle — deferring the algebra
///        `admissionMap` writes out of the hashburst into a post-loop drain.
///
/// @details
/// Coverage for `gl::AdmissionMemory::drainAdmissionKeysAlgebra`:
///   - symbol existence + signature (`void(gl::Memory&)`);
///   - behavioral: a freshly-staged `AdmissionKeyAlgebraRecord` replays all
///     the algebra drain writes (admissionMap insert with flag/status bit, revisitRejected2);
///   - the commutative twin of a demand (`gl::commutedDemandAtomScratch`)
///     and its filing by the drain (D-681).
/// `revisitRejected2` is a no-op for keys absent from `rejectedMap`, so the
/// behavioral test needs no disk fixtures beyond the `gl::tests::ProverFixture("Peano")`
/// construction shared with the other member tests.

#include "../memory.hpp"
#include <cstddef>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "admission_memory_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "integration_instruction_fixture.hpp"
#include "rejected_source_replay_fixture.hpp"
#include "integration_processor_fixture.hpp"

#include "../prover.hpp"

TEST(admission_reshuffle, drain_admission_keys_algebra_symbol_signature) {
    // Symbol-existence + signature check: take the drain's address with its
    // expected signature `void(gl::Memory&)`. Compiles only if
    // drainAdmissionKeysAlgebra is declared on gl::tests::ProverFixture with
    // that exact signature, satisfying Rule 18's symbol-coverage requirement.
    using DrainFn = void (gl::AdmissionMemory::*)(gl::Memory&);
    DrainFn fn = &gl::AdmissionMemory::drainAdmissionKeysAlgebra;
    ASSERT_TRUE(fn != nullptr);
}

TEST(admission_reshuffle, drain_replays_writes_and_honors_consumed_gate) {
    // Heavy gl::tests::ProverFixture construction is unavoidable for member access
    // (mirrors the test_memory.cpp ea("Peano") behavioral tests).
    gl::tests::ProverFixture ea("Peano");

    // --- positive: a freshly-staged record (key not consumed, not in
    // rejectedMap) replays all four writes. revisitRejected2 is a no-op for a
    // key absent from rejectedMap, so no further analyzer/disk state is needed.
    gl::Memory m;
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto s = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(),
                                          static_cast<int32_t>(v.size()));
    };
    gl::ExpressionWithValidity key("(in2[10,marker,3])", "main");
    gl::StagedAdmissionValue value;
    const gl::SealedString valueKeyArr[2] = { s("10"), s("3") };
    value.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, valueKeyArr, 2);

    ((m).admissionKeysAlgebra).push_back(gl::AdmissionKeyAlgebraRecord{
        gl::SealedExpressionWithValidity{ s(key.original),
                                          s(key.validityName) },
        value });
    ea.admissionMemory.drainAdmissionKeysAlgebra(m);

    // admissionMap got key -> { value } — the drain minted the packed key.
    int64_t keyPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(((m).templateInterner), ((m).nameMap),
                                      key.original, key.validityName, keyPk));
    const int32_t admId = ((((m).overallHashMemory)).admissionMap).lookup(keyPk);
    ASSERT_TRUE(admId != 0);
    const gl::AdmissionValueSet admVals = gl::admissionRecordsAt(
        ((((m).overallHashMemory)).admissionMap), keyPk, ((m).valueInterner));
    ASSERT_TRUE(admVals.count(
        gl::stagedToIdValue(value, ((m).valueInterner))) == static_cast<std::size_t>(1));

    gl::ScratchArena& checkArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    ASSERT_FALSE(gl::admissionKeyHasRecursionStatus(
        m.overallHashMemory.admissionMap, keyPk, checkArena));



    // Release the views before the pages die (the production clear point).
    ((m).admissionKeysAlgebra).clear();
    pages.seal();
    pages.freePages();
}

// --- resetResentExpressionRegistries (delete -> send -> reabsorb helper) ---
// Wipes a resent, not-yet-local compound from the per-LB dedup registries so the
// plain absorb re-disintegrates it, while preserving exprOriginMap (history).
// See D-106 (Regression / completion).

TEST(resent_reset, reset_resent_expression_registries_symbol_signature) {
    using ResetFn = void (gl::EquivalenceAdmissionRewriter::*)(gl::Memory&,
                                                     gl::StrSpan, gl::StrSpan);
    ResetFn fn = &gl::EquivalenceAdmissionRewriter::resetResentExpressionRegistries;
    ASSERT_TRUE(fn != nullptr);
}

TEST(resent_reset, erases_dedup_registries_keeps_history_and_other_exprs) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;

    const std::string E = "(existence1[1,9,7,5])";
    gl::EncodedExpression enc(E, "main");
    gl::ExpressionWithValidity ewv(E, "main");

    // A second, unrelated expression that must survive the reset.
    const std::string OTHER = "(in2[2,6,3])";

    // Register E in the dedup registries the helper wipes; add a history entry
    // and the unrelated expression.
    gl::upsertStatementKey(((m).intKnownStatements),
        gl::packStatementKey(((m).nameMap).encode(E), gl::NameMap::MAIN_ID),
        /*local=*/true);
    gl::upsertStatementKey(((m).intKnownStatements),
        gl::packStatementKey(((m).nameMap).encode(OTHER), gl::NameMap::MAIN_ID),
        /*local=*/true);
    ((m).intStatementLevelsMap).insertSorted(gl::packStatementKey(
        ((m).nameMap).encode(E), gl::NameMap::MAIN_ID), 4);
    ((m).intEncodedStatements).push_back(gl::encodeExpression(enc, ((m).nameMap)));
    const int64_t pkHist = gl::mintOriginKey(((m).originInterner),
        ewv.original, ewv.validityName);
    // history line the helper must preserve (cold blob map — a real line, not an
    // empty operator[] entry, which the cold map does not create)
    ((m).exprOriginMap).assignRun(pkHist, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });

    ea.equivalenceAdmissionRewriter.resetResentExpressionRegistries(m, gl::StrSpan(ewv.original),
                                       gl::StrSpan(ewv.validityName));

    // Positive: E erased from every dedup registry touched — the whole
    // packed-key row goes, both membership bits with it.
    ASSERT_TRUE(gl::lookupStatementFlags(((m).intKnownStatements), ((m).nameMap),
                                         E, "main") == nullptr);
    ASSERT_EQ(((m).intStatementLevelsMap).lookup(gl::packStatementKey(
        ((m).nameMap).encode(E), gl::NameMap::MAIN_ID)), 0);
    ASSERT_TRUE(((m).intEncodedStatements).empty());

    // History preserved (Rule 16 / I-44): exprOriginMap untouched.
    ASSERT_TRUE(((m).exprOriginMap).lookup(pkHist) != 0);

    // Negative: the unrelated expression is left intact.
    {
        const gl::StatementFlags* otherRow = gl::lookupStatementFlags(
            ((m).intKnownStatements), ((m).nameMap), OTHER, "main");
        ASSERT_TRUE(otherRow != nullptr);
        ASSERT_TRUE(otherRow != nullptr);
    }
}

// The registry part of the reset returns the packed key and leaves every row;
// the sweep then removes the levels, known, statement-list and staging rows of
// every given key in one pass per container, survivors in order, and an empty
// key run changes nothing (D-843).
TEST(resent_reset, registry_keys_leave_the_lists_and_the_sweep_removes_their_rows) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    const std::string E = "(existence1[1,9,7,5])";
    const std::string F = "(in2[2,7,3])";
    const std::string OTHER = "(in2[2,6,3])";
    const gl::IntEncodedExpr rowE = gl::encodeExpression(gl::EncodedExpression(E, "main"), m.nameMap);
    const gl::IntEncodedExpr rowF = gl::encodeExpression(gl::EncodedExpression(F, "main"), m.nameMap);
    const gl::IntEncodedExpr rowOther = gl::encodeExpression(gl::EncodedExpression(OTHER, "main"), m.nameMap);
    const int64_t keyE = gl::packStatementKey(m.nameMap.encode(E), gl::NameMap::MAIN_ID);
    const int64_t keyF = gl::packStatementKey(m.nameMap.encode(F), gl::NameMap::MAIN_ID);
    gl::upsertStatementKey(m.intKnownStatements, keyE, /*local=*/false);
    gl::upsertStatementKey(m.intKnownStatements, keyF, /*local=*/false);
    m.intStatementLevelsMap.insertSorted(keyE, 4);
    m.intStatementLevelsMap.insertSorted(gl::packStatementKey(m.nameMap.encode(OTHER), gl::NameMap::MAIN_ID), 2);
    m.intEncodedStatements.push_back(rowE);
    m.intEncodedStatements.push_back(rowOther);
    m.intEncodedStatements.push_back(rowF);
    m.intEncodedStatements.push_back(rowE);
    m.intExternalStatements.push_back(rowF);
    m.intExternalStatements.push_back(rowOther);
    m.intExternalStatements.push_back(rowE);

    auto& rewriter = ea.equivalenceAdmissionRewriter;
    int64_t run[2];
    run[0] = rewriter.resetResentRegistryKeys(m, gl::StrSpan(E), gl::StrSpan("main", 4), run, 0);
    ASSERT_EQ(run[0], keyE);
    run[1] = rewriter.resetResentRegistryKeys(m, gl::StrSpan(F), gl::StrSpan("main", 4), run, 1);
    ASSERT_EQ(run[1], keyF);
    // Every row stays until the sweep.
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap, E, "main") != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap, F, "main") != nullptr);
    ASSERT_TRUE(m.intStatementLevelsMap.lookup(keyE) != 0);
    ASSERT_EQ(m.intEncodedStatements.size(), 4);
    ASSERT_EQ(m.intExternalStatements.size(), 3);

    rewriter.eraseResentRows(m, nullptr, 0);
    ASSERT_EQ(m.intEncodedStatements.size(), 4);
    ASSERT_TRUE(m.intStatementLevelsMap.lookup(keyE) != 0);
    const int64_t keys[3] = { keyF, keyE, keyF };
    rewriter.eraseResentRows(m, keys, 3);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap, E, "main") == nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap, F, "main") == nullptr);
    ASSERT_EQ(m.intStatementLevelsMap.lookup(keyE), 0);
    ASSERT_EQ(m.intEncodedStatements.size(), 1);
    ASSERT_EQ(m.intEncodedStatements[0].originalId, rowOther.originalId);
    ASSERT_EQ(m.intExternalStatements.size(), 1);
    ASSERT_EQ(m.intExternalStatements[0].originalId, rowOther.originalId);
    ASSERT_TRUE(m.intStatementLevelsMap.lookup(
        gl::packStatementKey(m.nameMap.encode(OTHER), gl::NameMap::MAIN_ID)) != 0);
}

// --- drainDeferredAncestorAdmissions (I-28 detect-and-defer trial) ---
// updateAdmissionMap3, in a parallel phase-1/phase-3 worker, climbs parentMemory
// to a strict ancestor and would seed that ancestor's admission map inline (a
// cross-LB write). The trial instead seals the resolved updateAdmissionMap onto
// the shared `deferredAncestorPages` SealedPageSet record chain and replays it
// single-threaded here, post-join (index-sorted, then freePages + reset).

TEST(admission_reshuffle, deferred_ancestor_admission_drain_symbol_signature) {
    // Symbol-existence + signature check: take the drain's address with its
    // expected signature `void()`. Compiles only if
    // drainDeferredAncestorAdmissions is declared on gl::tests::ProverFixture with
    // that exact signature, satisfying Rule 18's symbol-coverage requirement.
    using DrainFn = void (gl::AdmissionMemory::*)();
    DrainFn fn = &gl::AdmissionMemory::drainDeferredAncestorAdmissions;
    ASSERT_TRUE(fn != nullptr);
}

TEST(admission_reshuffle, deferred_ancestor_admission_drain_replays_and_skips_discharged) {
    // Heavy gl::tests::ProverFixture construction is unavoidable for member access and
    // for the prepareIntegration callee tree (mirrors the test_memory.cpp and
    // admission_integration_reshuffle ea("Peano") behavioral tests).
    gl::tests::ProverFixture ea("Peano");

    gl::Memory live;
    gl::Memory discharged;
    ((discharged).dischargedForever) = true;

    // Stage the two seeds on the shared per-iteration SealedPageSet exactly as a
    // parallel worker's enqueue does (proveKernel emplaces it before phase-1).
    ea.deferredAncestorPages.emplace();
    ea.deferredAncestorPages->bind(&gl::staticMemory());
    {
        gl::SealedPageSet& ps = *ea.deferredAncestorPages;
        const auto seal = [&ps](const std::string& v) {
            return gl::SealedString::copyFrom(ps, v.data(),
                                              static_cast<int32_t>(v.size()));
        };
        // Positive: a LIVE ancestor record replays updateAdmissionMap. The key
        // has exactly one non-remaining arg ('b'), so updateAdmissionMap reaches
        // its `withoutRemaining.size() == 1` branch and mints (the changeable
        // arg is renamed but the count is preserved, so the branch fires).
        const gl::SealedString liveKey[1] = { seal("(in3[a,b,c,4])") };
        const gl::SealedString liveRem[3] = { seal("4"), seal("a"), seal("c") };  // sorted-unique
        ps.appendRecord(gl::DeferredAncestorAdmission{
            &live,
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, liveKey, 1),
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, liveRem, 3),
            /*maxAdmissionDepth=*/3, /*maxSecondaryNumber=*/3,
            /*partOfRecursion=*/true });
        // Negative: a dischargedForever ancestor must be skipped — a permanently
        // deactivated LB has no next step and must not be resurrected (I-102/I-112).
        const gl::SealedString dKey[1] = { seal("(in3[e,f,g,4])") };
        const gl::SealedString dRem[3] = { seal("4"), seal("e"), seal("g") };
        ps.appendRecord(gl::DeferredAncestorAdmission{
            &discharged,
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, dKey, 1),
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, dRem, 3),
            3, 3, true });
    }

    // The drain's seam door routes each ancestor reload through the steward
    // handshake (claim-correct seam loads); production always has a live
    // steward at the drain (proveKernel's prove scope), so the direct-call
    // test provides one too. Not started: the handshake works standalone.
    ea.steward = std::make_unique<gl::MemorySteward>();
    ea.admissionMemory.drainDeferredAncestorAdmissions();
    ea.steward.reset();

    // The drain replayed both records, then sealed + freed + reset the page set.
    ASSERT_FALSE(ea.deferredAncestorPages.has_value());
    // Live ancestor received the admission seed, proving updateAdmissionMap ran against `live`.
    ASSERT_FALSE(((((live).overallHashMemory)).admissionMap).empty());
    // Discharged ancestor was skipped before any write — untouched.
    ASSERT_TRUE(((((discharged).overallHashMemory)).admissionMap).empty());
}

// --- updateAdmissionMap sees premises only, never the head ---
// A premise-completion demand asks for a missing premise instance; the head is
// the rule's product and is never demanded. The ¬∃t level of a negated
// remainder existence has a head-only variable (the `×` anchor slot occurs in
// no premise), which used to file the meaningless demand
// `!(in3[9,10,9,marker])` ("some operator in the × slot").

TEST(admission_reshuffle, install_demands_premises_only_never_the_head) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::HashMemory& hm = ((ea.body).overallHashMemory);
    const int lv[1] = { 0 };
    // premises: t + 9 = 9 (bound t), 9 < 10; head: !(9 × 10 = 9).
    const std::string p0 = "(in3[1,u_9,u_9,u_4])";
    const std::string p1 = "(strictOrder[u_1,u_4,u_9,u_10])";
    const std::string head = "!(in3[u_9,u_10,u_9,u_5])";
    const std::string impl =
        "(>[1](in3[1,u_9,u_9,u_4])(>[](strictOrder[u_1,u_4,u_9,u_10])"
        "!(in3[u_9,u_10,u_9,u_5])))";
    const gl::StrSpan chain[2] = { gl::StrSpan(p0), gl::StrSpan(p1) };
    // Remaining args = the premises' u_-stripped variables, sorted-unique in
    // compareSpans order (the install caller's remRun contract).
    const gl::StrSpan rem[4] = { gl::StrSpan("1", 1), gl::StrSpan("10", 2),
                                 gl::StrSpan("4", 1), gl::StrSpan("9", 1) };
    ea.hashRuleInstaller.addToHashMemory(chain, 2, gl::StrSpan(head), rem, 4,
        ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(impl),
        ea.parameters.maxIterationNumberVariable,
        ea.parameters.standardMaxSecondaryNumber, false,
        ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
        /*performAdmissionMapUpdate=*/true, gl::StrSpan(impl));

    const auto& am = ((hm).admissionMap);
    // The bound premise filed its demand (the premise with exactly one
    // non-remaining argument), so the map is not empty ...
    ASSERT_TRUE(am.count() > 0);
    // ... and no key is the head or any negated template.
    int64_t headPk = 0;
    const bool headInterned = gl::lookupTemplateKey(
        ((ea.body).templateInterner), ((ea.body).nameMap),
        gl::StrSpan("!(in3[9,10,9,marker])"), gl::StrSpan("main", 4), headPk);
    ASSERT_TRUE(!headInterned || am.lookup(headPk) == 0);
    for (int32_t id = 1; id <= am.count(); ++id) {
        const std::pair<std::string, std::string> kv = gl::decodeTemplateKey(
            am.keyAt(id), ((ea.body).templateInterner), ((ea.body).nameMap));
        ASSERT_TRUE(!kv.first.empty() && kv.first[0] == '(');
    }
}

// --- Induction demand for one free argument (D-413) ---
// On a recursion-owned chain every positive compound premise with exactly one
// unbound argument files a marker demand and prepares its integration, as
// operator premises always did; two-input relations (preorder, strictOrder),
// ordinary chains and negated premises keep the D-257 skip. Induction variables
// stay `(1)`-typed, and the post-burst drain keeps a template's recursion
// status.

namespace {
    // Packed key of `templ` at `main` in `mb`, or 0 when never interned.
    int64_t propertyDemandKey(gl::Memory& mb, const std::string& templ) {
        int64_t pk = 0;
        if (!gl::lookupTemplateKey(((mb).templateInterner), ((mb).nameMap),
                gl::StrSpan(templ), gl::StrSpan("main", 4), pk))
            return 0;
        return pk;
    }

    // True iff `templ` at `main` carries an algebra admission entry in `mb`.
    bool propertyDemandFiled(gl::Memory& mb, const std::string& templ) {
        const int64_t pk = propertyDemandKey(mb, templ);
        return pk != 0 && ((((mb).overallHashMemory)).admissionMap).lookup(pk) != 0;
    }

    // One updateAdmissionMap call on the FTA analyzer's root LB.
    void runPropertyChain(gl::tests::ProverFixture& ana, const std::string& element,
                          const std::vector<std::string>& remaining, bool partOfRecursion) {
        const gl::StrSpan key[] = { gl::StrSpan(element) };
        std::vector<gl::StrSpan> rem;
        for (const std::string& r : remaining) rem.push_back(gl::StrSpan(r));
        ana.admissionMemory.updateAdmissionMap(ana.body, key, 1, rem.data(),
            static_cast<int32_t>(rem.size()), 4, 4, partOfRecursion,
            gl::StrSpan("main", 4));
    }
}

TEST(property_input_demand, induction_chain_demands_the_unbound_sequence_input) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    runPropertyChain(ana, "(sequence[1,4,2,9,11])", { "1", "2", "4", "9" }, true);

    const std::string demand = "(sequence[1,4,2,9,marker])";
    ASSERT_TRUE(propertyDemandFiled(ana.body, demand));
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(
        ana.body.overallHashMemory.admissionMap, propertyDemandKey(ana.body, demand), arena));
    // The integration of the marker form was prepared.
    const int64_t demandPk = propertyDemandKey(ana.body, demand);
    ASSERT_TRUE(demandPk != 0);
    ASSERT_TRUE(((ana.body).integrationPreparedMarker).contains(demandPk));
}

TEST(property_input_demand, ordinary_chain_keeps_the_d257_skip) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    runPropertyChain(ana, "(sequence[1,4,2,9,11])", { "1", "2", "4", "9" }, false);
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(sequence[1,4,2,9,marker])"));
}

TEST(property_input_demand, any_single_free_argument_is_demanded) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    // The endpoint 9 is the one free argument: it is demanded and prepared.
    runPropertyChain(ana, "(sequence[1,4,2,9,11])", { "1", "11", "2", "4" }, true);
    const std::string demand = "(sequence[1,4,2,marker,11])";
    ASSERT_TRUE(propertyDemandFiled(ana.body, demand));
    const int64_t demandPk = propertyDemandKey(ana.body, demand);
    ASSERT_TRUE(demandPk != 0);
    ASSERT_TRUE(((ana.body).integrationPreparedMarker).contains(demandPk));
    // Two free arguments: no demand.
    runPropertyChain(ana, "(interval[1,4,2,12,13])", { "1", "2", "4" }, true);
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(interval[1,4,2,marker,13])"));
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(interval[1,4,2,12,marker])"));
}

TEST(property_input_demand, relation_keeps_the_d257_skip) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    // preorder has two inputs and no output: a relation, never demanded.
    runPropertyChain(ana, "(preorder[1,4,9,11])", { "1", "4", "9" }, true);
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(preorder[1,4,9,marker])"));
}

TEST(property_input_demand, negated_property_keeps_the_d257_skip) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    runPropertyChain(ana, "!(sequence[1,4,2,9,11])", { "1", "2", "4", "9" }, true);
    ASSERT_FALSE(propertyDemandFiled(ana.body, "!(sequence[1,4,2,9,marker])"));
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(sequence[1,4,2,9,marker])"));
}

TEST(property_input_demand, f3_induction_variable_is_the_lower_endpoint) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    // Reverse and forward F3: the sequence endpoint 10 is an input but also
    // the successor output, so the only induction variable is 9.
    const std::string reverseF3 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])(>[13](fold[1,3,4,5,11,2,9,13])(>[14](fold[1,3,4,5,11,2,10,14])(in3[13,12,14,5])))))))";
    const std::string forwardF3 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])(>[13](fold[1,3,4,5,11,2,9,13])(>[14](in3[13,12,14,5])(fold[1,3,4,5,11,2,10,14])))))))";
    for (const std::string* theorem : { &reverseF3, &forwardF3 }) {
        const int32_t n = ea.scopeTypes.findDigitArgs(*theorem, ea.anchorInfo, out,
            gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        ASSERT_EQ(n, 1);
        ASSERT_EQ(out[0].toStdString(), std::string("9"));
    }
}

namespace {
    // Drain one staged `(in2[10,marker,3])` record with the given recursion
    // flag into `m`, optionally after seeding the template's status.
    void drainStatusRecord(gl::tests::ProverFixture& ea, gl::Memory& m,
                           bool recordFlag, int seededStatus) {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto s = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(),
                                              static_cast<int32_t>(v.size()));
        };
        const std::string keyText = "(in2[10,marker,3])";
        if (seededStatus >= 0) {
            const int64_t pk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
                keyText, std::string("main"));
            gl::AdmissionMapValue seedVal(
                { m.valueInterner.encode("99"), m.valueInterner.encode("3") },
                {}, 1, 1, seededStatus == 1, false, seededStatus == 2);
            gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(
                gl::genScratchArenas().slotCount() - 1);
            gl::insertAdmissionValue(m.overallHashMemory.admissionMap, pk, seedVal,
                m.valueInterner, gArena);
        }
        gl::StagedAdmissionValue value;
        const gl::SealedString keyArr[2] = { s("10"), s("3") };
        value.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, keyArr, 2);
        value.flag = recordFlag;
        ((m).admissionKeysAlgebra).push_back(gl::AdmissionKeyAlgebraRecord{
            gl::SealedExpressionWithValidity{ s(keyText), s("main") }, value });
        ea.admissionMemory.drainAdmissionKeysAlgebra(m);
        ((m).admissionKeysAlgebra).clear();
        pages.seal();
        pages.freePages();
    }

    // The drained template's status, -1 when absent.
    int drainedStatus(gl::Memory& m) {
        const int64_t pk = propertyDemandKey(m, "(in2[10,marker,3])");
        if (pk == 0 || m.overallHashMemory.admissionMap.lookup(pk) == 0) return -1;
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        return gl::admissionKeyHasRecursionStatus(
            m.overallHashMemory.admissionMap, pk, gArena) ? 1 : 0;
    }
}

TEST(admission_reshuffle, drain_keeps_an_existing_recursion_status) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    drainStatusRecord(ea, m, /*recordFlag=*/false, /*seededStatus=*/1);
    ASSERT_EQ(drainedStatus(m), 1);

    gl::Memory mBit2;
    drainStatusRecord(ea, mBit2, /*recordFlag=*/false, /*seededStatus=*/2);
    ASSERT_EQ(drainedStatus(mBit2), 1);
}

TEST(admission_reshuffle, drain_sets_recursion_status_for_a_recursion_record) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    drainStatusRecord(ea, m, /*recordFlag=*/true, /*seededStatus=*/-1);
    ASSERT_EQ(drainedStatus(m), 1);
}

TEST(admission_reshuffle, drain_leaves_an_ordinary_template_ordinary) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    drainStatusRecord(ea, m, /*recordFlag=*/false, /*seededStatus=*/0);
    ASSERT_EQ(drainedStatus(m), 0);
}

// --- Recursion propagation: one free argument, integration demands ---
// (D-413) updateAdmissionMapRecursion binds
// an operator's output and any argument of a compound that is not a two-input
// relation. A matching statement re-keys a recursion-owned chain; in the
// re-keyed chain an operator with only its output free and a compound with
// exactly one free argument gain a derived demand, and a positive one also has
// its integration prepared.

namespace {
    // Seed a recursion-owned demand: template `templ` at main carrying one
    // flag-1 value (premise chain `chain`, sorted remaining args `remaining`)
    // and status 1. A block holding an induction chain has a level (a fresh
    // Memory carries the unset -1), which the integration a re-key prepares
    // names its witnesses with.
    void seedRecursionChain(gl::Memory& mb, const std::string& templ,
                            const std::vector<std::string>& chain,
                            const std::vector<std::string>& remaining) {
        mb.level = 1;
        const int64_t key = gl::mintTemplateKey(((mb).templateInterner), ((mb).nameMap),
            templ, std::string("main"));
        gl::AdmissionMapValue value;
        for (const std::string& element : chain)
            value.key.push_back(((mb).valueInterner).encode(element));
        for (const std::string& arg : remaining)
            value.remainingArgs.push_back(((mb).valueInterner).encode(arg));
        value.standardMaxAdmissionDepth = 1;
        value.standardMaxSecondaryNumber = 2;
        value.flag = true;
        auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::insertAdmissionValue(((((mb).overallHashMemory)).admissionMap), key, value,
                                 ((mb).valueInterner), arena);
    }

    // The status of `templ` at main, -1 when the template has none.
    int recursionDemandStatus(gl::Memory& mb, const std::string& templ) {
        const int64_t pk = propertyDemandKey(mb, templ);
        if (pk == 0 || mb.overallHashMemory.admissionMap.lookup(pk) == 0) return -1;
        auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        return gl::admissionKeyHasRecursionStatus(
            mb.overallHashMemory.admissionMap, pk, arena) ? 1 : 0;
    }

    // True iff the integration of `templ` was prepared (`integrationPreparedMarker` at `main`).
    bool recursionIntegrationPrepared(gl::Memory& mb, const std::string& templ) {
        const int64_t pk = propertyDemandKey(mb, templ);
        return pk != 0 && ((mb).integrationPreparedMarker).contains(pk);
    }

    // One deposit-door call for `statement` at main; `inductionAllowed` is
    // the door's verdict on the disintegrated original.
    void arriveAtRecursion(gl::tests::ProverFixture& ana, const std::string& statement,
                           bool inductionAllowed = true) {
        ana.admissionMemory.updateAdmissionMapRecursion(gl::StrSpan(statement), ana.body,
                                        gl::StrSpan("main", 4), inductionAllowed);
    }

    // The reverse-F3 hypothesis chain re-keyed with the step endpoint 9,
    // filed under its sequence premise (the run-01 terminal state).
    void seedReverseF3Hypothesis(gl::Memory& mb) {
        seedRecursionChain(mb, "(sequence[1,4,2,9,marker])",
            { "(in2[rec,9,3])", "(sequence[1,4,2,9,11])", "(in2[9,12,11])",
              "(fold[1,3,4,5,11,2,rec,13])", "(fold[1,3,4,5,11,2,9,14])" },
            { "1", "2", "3", "4", "5", "9", "rec" });
    }
}

TEST(recursion_propagation, sequence_statement_rekeys_the_hypothesis_chain) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedReverseF3Hypothesis(ana.body);
    arriveAtRecursion(ana, "(sequence[1,4,2,9,20])");

    // The value at 9, the fold over [0,rec] and the fold over [0,9] of the
    // bound sequence 20: each an operator with only its output free.
    for (const std::string demand : { std::string("(in2[9,marker,20])"),
                                      std::string("(fold[1,3,4,5,20,2,rec,marker])"),
                                      std::string("(fold[1,3,4,5,20,2,9,marker])") }) {
        ASSERT_TRUE(propertyDemandFiled(ana.body, demand));
        ASSERT_EQ(recursionDemandStatus(ana.body, demand), 1);
        ASSERT_TRUE(recursionIntegrationPrepared(ana.body, demand));
    }
    // The bound premises demand nothing.
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(in2[rec,marker,3])"));
}

// A product of a disintegration whose original carries a non-number argument
// does not move an induction chain (I-285):
// the same arrival that re-keys the chain above derives nothing, prepares no
// integration and leaves the hypothesis template as it was.
TEST(recursion_propagation, product_of_an_original_with_hidden_arguments_moves_no_chain) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedReverseF3Hypothesis(ana.body);
    const auto before = ((((ana.body).overallHashMemory)).admissionMap).count();
    arriveAtRecursion(ana, "(sequence[1,4,2,9,20])", false);

    for (const std::string demand : { std::string("(in2[9,marker,20])"),
                                      std::string("(fold[1,3,4,5,20,2,rec,marker])"),
                                      std::string("(fold[1,3,4,5,20,2,9,marker])") }) {
        ASSERT_FALSE(propertyDemandFiled(ana.body, demand));
        ASSERT_FALSE(recursionIntegrationPrepared(ana.body, demand));
    }
    ASSERT_EQ(((((ana.body).overallHashMemory)).admissionMap).count(), before);
    ASSERT_EQ(recursionDemandStatus(ana.body, "(sequence[1,4,2,9,marker])"), 1);
}

// A compound element never binds a construction over constructed objects
// (I-292): the sequence arrival that re-keys the
// chain in `sequence_statement_rekeys_the_hypothesis_chain` derives nothing,
// prepares no integration, enrolls no product of recursion and leaves the
// hypothesis template as it was once its bound sequence is registered.
TEST(recursion_propagation, compound_binding_of_a_hidden_argument_witness_moves_no_chain) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedReverseF3Hypothesis(ana.body);
    ((ana.body).hiddenArgumentWitnesses).mint(gl::StrSpan("20", 2));
    const auto before = ((((ana.body).overallHashMemory)).admissionMap).count();
    const auto productsBefore = ((((ana.body).overallHashMemory)).productsOfRecursionIds).count();
    arriveAtRecursion(ana, "(sequence[1,4,2,9,20])");

    for (const std::string demand : { std::string("(in2[9,marker,20])"),
                                      std::string("(fold[1,3,4,5,20,2,rec,marker])"),
                                      std::string("(fold[1,3,4,5,20,2,9,marker])") }) {
        ASSERT_FALSE(propertyDemandFiled(ana.body, demand));
        ASSERT_FALSE(recursionIntegrationPrepared(ana.body, demand));
    }
    ASSERT_EQ(((((ana.body).overallHashMemory)).admissionMap).count(), before);
    ASSERT_EQ(((((ana.body).overallHashMemory)).productsOfRecursionIds).count(), productsBefore);
    ASSERT_EQ(recursionDemandStatus(ana.body, "(sequence[1,4,2,9,marker])"), 1);
}

// An operator binds only its output, and the hidden-argument registry never
// refuses that binding (I-292): the value arrival
// moves the chain exactly as it does without the registration.
TEST(recursion_propagation, operator_output_binding_of_a_hidden_argument_witness_moves_the_chain) {
    int32_t entries[2] = { 0, 0 };
    for (const bool registered : { false, true }) {
        gl::tests::ProverFixture ana(std::string("FTA"));
        // History off: the re-key prepares the fully bound sequence premise,
        // whose existence/and rule text is built without history too.
        ana.parameters.trackHistory = false;
        seedRecursionChain(ana.body, "(in2[9,marker,20])",
            { "(in2[rec,9,3])", "(sequence[1,4,2,9,20])", "(in2[9,12,20])",
              "(fold[1,3,4,5,20,2,rec,13])", "(fold[1,3,4,5,20,2,9,14])" },
            { "1", "2", "20", "3", "4", "5", "9", "rec" });
        if (registered) ((ana.body).hiddenArgumentWitnesses).mint(gl::StrSpan("21", 2));
        const auto before = ((((ana.body).overallHashMemory)).admissionMap).count();
        arriveAtRecursion(ana, "(in2[9,21,20])");
        entries[registered ? 1 : 0] = ((((ana.body).overallHashMemory)).admissionMap).count();
        ASSERT_TRUE(entries[registered ? 1 : 0] > before);
        ASSERT_TRUE(propertyDemandFiled(ana.body, "(fold[1,3,4,5,20,2,rec,marker])"));
    }
    ASSERT_EQ(entries[0], entries[1]);
}

TEST(recursion_propagation, only_the_operator_output_probe_leaves_an_entry) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    const int32_t before = ((((ana.body).overallHashMemory)).admissionMap).count();
    arriveAtRecursion(ana, "(sequence[1,4,2,9,20])");
    ASSERT_EQ(((((ana.body).overallHashMemory)).admissionMap).count(), before);
    ASSERT_EQ(propertyDemandKey(ana.body, "(sequence[1,4,2,9,marker])"), 0);
    // Unmatched operator probes write no spurious admissionMap entries (Exp 2
    // retired the dummy-0 admissionStatusMap miss writes).
    arriveAtRecursion(ana, "(in2[9,20,3])");
    ASSERT_EQ(propertyDemandKey(ana.body, "(in2[9,marker,3])"), 0);
    ASSERT_EQ(((((ana.body).overallHashMemory)).admissionMap).count(), before);
    ASSERT_EQ(propertyDemandKey(ana.body, "(in2[marker,20,3])"), 0);
}

TEST(recursion_propagation, negated_compound_or_atomic_statement_is_no_participant) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedRecursionChain(ana.body, "!(sequence[1,4,2,9,marker])",
        { "!(sequence[1,4,2,9,11])", "(in2[9,12,11])" }, { "1", "2", "4", "9" });
    seedRecursionChain(ana.body, "(in[marker,1])",
        { "(in[11,1])", "(in2[9,12,11])" }, { "1", "9" });
    arriveAtRecursion(ana, "!(sequence[1,4,2,9,20])");
    arriveAtRecursion(ana, "(in[20,1])");
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(in2[9,marker,20])"));
}

TEST(recursion_propagation, compound_premise_with_one_free_argument_is_demanded_and_prepared) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedRecursionChain(ana.body, "(in2[rec,marker,3])",
        { "(in2[rec,10,3])", "(sequence[1,4,2,10,11])", "(in2[10,12,11])" },
        { "1", "2", "3", "4", "rec" });
    arriveAtRecursion(ana, "(in2[rec,9,3])");

    const std::string demand = "(sequence[1,4,2,9,marker])";
    ASSERT_TRUE(propertyDemandFiled(ana.body, demand));
    ASSERT_EQ(recursionDemandStatus(ana.body, demand), 1);
    ASSERT_TRUE(recursionIntegrationPrepared(ana.body, demand));
    // An element with two free arguments gets nothing.
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(in2[9,marker,11])"));
}

TEST(recursion_propagation, compounds_bind_any_slot_operators_only_their_output) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    // A compound statement binds the argument its template marks, whatever
    // the slot: the arriving limitSequence binds the free bound 13 to 9,
    // leaving the value premise with only its output free.
    seedRecursionChain(ana.body, "(limitSequence[1,4,marker,11,12])",
        { "(limitSequence[1,4,13,11,12])", "(in2[13,14,12])" }, { "1", "11", "12", "4" });
    arriveAtRecursion(ana, "(limitSequence[1,4,9,11,12])");
    ASSERT_TRUE(propertyDemandFiled(ana.body, "(in2[9,marker,12])"));
    ASSERT_TRUE(recursionIntegrationPrepared(ana.body, "(in2[9,marker,12])"));

    // An operator premise whose one free argument is an input is not demanded.
    seedRecursionChain(ana.body, "(in2[rec,marker,3])",
        { "(in2[rec,10,3])", "(in2[11,10,3])" }, { "3", "rec" });
    arriveAtRecursion(ana, "(in2[rec,9,3])");
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(in2[marker,9,3])"));
}

TEST(recursion_propagation, relation_premise_and_statement_are_no_participants) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    // A relation premise left with one free argument is not demanded ...
    seedRecursionChain(ana.body, "(in2[rec,marker,3])",
        { "(in2[rec,10,3])", "(preorder[1,4,10,11])" }, { "1", "3", "4", "rec" });
    arriveAtRecursion(ana, "(in2[rec,9,3])");
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(preorder[1,4,9,marker])"));
    // ... and an arriving relation statement binds nothing.
    seedRecursionChain(ana.body, "(preorder[1,4,9,marker])",
        { "(preorder[1,4,9,12])", "(in2[12,13,3])" }, { "1", "3", "4", "9" });
    arriveAtRecursion(ana, "(preorder[1,4,9,20])");
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(in2[20,marker,3])"));
}

TEST(recursion_propagation, negated_operator_premise_is_demanded_without_integration) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedRecursionChain(ana.body, "(in2[rec,marker,3])",
        { "(in2[rec,10,3])", "!(in2[10,12,4])" }, { "3", "4", "rec" });
    arriveAtRecursion(ana, "(in2[rec,9,3])");

    const std::string demand = "!(in2[9,marker,4])";
    ASSERT_TRUE(propertyDemandFiled(ana.body, demand));
    ASSERT_EQ(recursionDemandStatus(ana.body, demand), 1);
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, demand));
}

// A re-keyed induction chain prepares the integration of every config-backed
// compound premise it leaves fully bound
// (I-294): the member premise of the
// row-106 hypothesis once its sequence is bound, next to the existing derived
// demand for the fold's free output. The arriving element itself is not
// prepared.
TEST(recursion_propagation, fully_bound_compound_premise_of_a_rekeyed_chain_is_prepared) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;  // the prepared rule text does not depend on history
    seedRecursionChain(ana.body, "(sequence[1,4,2,rec,marker])",
        { "(sequence[1,4,2,rec,10])", "(fold[1,3,4,5,10,2,rec,11])", "(inSequence[1,12,10])" },
        { "1", "12", "2", "3", "4", "5", "rec" });
    arriveAtRecursion(ana, "(sequence[1,4,2,rec,20])");

    // The member premise waits for a joint instance of the hypothesis's
    // other premises: the fold of 20 over [0, rec] is not known yet
    // (D-730).
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(inSequence[1,12,20])"));
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(inSequence[1,12,marker])"));
    ASSERT_TRUE(propertyDemandFiled(ana.body, "(fold[1,3,4,5,20,2,rec,marker])"));
    ASSERT_TRUE(recursionIntegrationPrepared(ana.body, "(fold[1,3,4,5,20,2,rec,marker])"));
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(sequence[1,4,2,rec,20])"));
    // The fold becomes known: the burst's sweep prepares the member premise.
    gl::upsertStatementKey(ana.body.intKnownStatements,
        gl::packStatementKey(ana.body.nameMap.encode(std::string("(fold[1,3,4,5,20,2,rec,30])")),
                             gl::NameMap::MAIN_ID),
        /*local=*/true);
    ana.integrationProcessor.reviveJointParkedPremises(ana.body);
    ASSERT_TRUE(recursionIntegrationPrepared(ana.body, "(inSequence[1,12,20])"));
}

// The same holds for a relation premise: fully bound it is one statement, so
// its integration is prepared (only a marked relation stays excluded).
TEST(recursion_propagation, fully_bound_relation_premise_of_a_rekeyed_chain_is_prepared) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;  // the prepared rule text does not depend on history
    seedRecursionChain(ana.body, "(in2[rec,marker,3])",
        { "(in2[rec,10,3])", "(preorder[1,4,10,11])" }, { "1", "11", "3", "4", "rec" });
    arriveAtRecursion(ana, "(in2[rec,9,3])");

    // The door re-keys the chain before it registers the arriving row, so
    // the premise first waits for it (D-730); the
    // burst's sweep prepares it once the row is known.
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(preorder[1,4,9,11])"));
    gl::upsertStatementKey(ana.body.intKnownStatements,
        gl::packStatementKey(ana.body.nameMap.encode(std::string("(in2[rec,9,3])")), gl::NameMap::MAIN_ID),
        /*local=*/true);
    ana.integrationProcessor.reviveJointParkedPremises(ana.body);
    ASSERT_TRUE(recursionIntegrationPrepared(ana.body, "(preorder[1,4,9,11])"));
    ASSERT_FALSE(propertyDemandFiled(ana.body, "(preorder[1,4,9,marker])"));
}

// Not prepared: a fully bound premise already known at the scope, an atomic
// premise and an operator premise (an operator keeps its output demand).
TEST(recursion_propagation, known_atomic_or_operator_bound_premise_is_not_prepared) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    seedRecursionChain(ana.body, "(sequence[1,4,2,rec,marker])",
        { "(sequence[1,4,2,rec,10])", "(inSequence[1,12,10])", "(in2[12,13,10])",
          "(fold[1,3,4,5,10,2,rec,14])" },
        { "1", "12", "13", "14", "2", "3", "4", "5", "rec" });
    gl::upsertStatementKey(ana.body.intKnownStatements,
        gl::packStatementKey(ana.body.nameMap.encode(std::string("(inSequence[1,12,20])")),
                             gl::NameMap::MAIN_ID),
        /*local=*/true);
    arriveAtRecursion(ana, "(sequence[1,4,2,rec,20])");

    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(inSequence[1,12,20])"));
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(in2[12,13,20])"));
    ASSERT_FALSE(recursionIntegrationPrepared(ana.body, "(fold[1,3,4,5,20,2,rec,14])"));
}

namespace {
    using Demand = gl::AdmissionMemory::ChainElementDemand;

    // Classify `element` against the sorted-unique remaining run `rem`.
    Demand classify(gl::tests::ProverFixture& ea, const std::string& element,
                    const std::vector<std::string>& rem, bool partOfRecursion,
                    std::vector<std::string>& unbound) {
        std::vector<gl::StrSpan> remSpans;
        for (const std::string& r : rem) remSpans.push_back(gl::StrSpan(r));
        gl::StrSpan out[gl::ExecutionParameters::MAX_ARITY];
        int32_t outN = 0;
        const Demand d = ea.admissionMemory.classifyChainElement(gl::StrSpan(element),
            remSpans.data(), static_cast<int32_t>(remSpans.size()), partOfRecursion, out, outN);
        unbound.clear();
        for (int32_t i = 0; i < outN; ++i) unbound.push_back(out[i].toStdString());
        return d;
    }

    // Every integration demand key of `m` as `template@scope`.
    std::set<std::string> integrationDemandKeys(gl::Memory& m) {
        std::set<std::string> out;
        const auto& keys = m.overallHashMemory.admissionMapIntegration;
        for (int32_t id = 1; id <= keys.count(); ++id) {
            if (keys.lookup(keys.keyAt(id)) == 0) continue;
            const gl::StatementKey key = gl::Codec<gl::StatementKey>::decode(keys.keyAt(id));
            out.insert(m.templateInterner.decode(key.orig) + "@" + m.nameMap.decode(key.validity));
        }
        return out;
    }

    // The marked goals (path labels) of the instructions under integration
    // key `key` at `main`.
    std::set<std::string> instructionLabels(gl::Memory& m, const std::string& key) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, key, std::string("main"));
        gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
        entries.buildFromCold(m.overallHashMemory.admissionMapIntegration, pk);
        std::set<std::string> out;
        for (int32_t i = 0; i < entries.entries.size(); ++i) {
            gl::WorkInstruction wi(&arena);
            entries.loadInstructionInto(i, wi, m.valueInterner);
            out.insert(wi.markedGoal().toStdString());
        }
        return out;
    }

    // Whether an installed rule of `m` (the `originals` chains) mentions
    // `token`.
    bool rulesMention(gl::Memory& m, const std::string& token) {
        const auto& chains = m.overallHashMemory.originals;
        for (int32_t id = 1; id <= chains.count(); ++id) {
            const gl::IdVecKeyView kv = gl::viewIdVecKey(chains.inner().keyAt(id));
            for (int32_t t = 0; t < kv.count(); ++t)
                if (m.ruleInterner.decodeView(kv.idAt(t)).toStdString().find(token) != std::string::npos)
                    return true;
        }
        return false;
    }
}

// The install-time demand kinds of a chain element
// (D-586): one unbound argument takes the
// marker route, two make a positive participant two-unbound, a recursion-owned
// compound relation with none is a fully bound premise; two-input relations,
// negated elements with two unbound arguments, negated compounds and elements
// without configuration have no demand.
TEST(two_marker_hypothesis, classify_chain_element_kinds) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::vector<std::string> unbound;

    // primeFactorSeq (input P, free param k, output n) is an operator: the marker route
    // with one unbound argument, two-unbound with two, inside or outside a
    // recursion-owned chain; an operator has no fully bound premise route.
    const std::vector<std::string> anchorRec = { "1", "2", "3", "4", "5", "6", "7", "u_rec" };
    const std::string pfs = "(primeFactorSeq[1,3,4,5,2,6,7,u_rec,10,11])";
    ASSERT_TRUE(classify(ea, pfs, anchorRec, true, unbound) == Demand::twoUnbound);
    ASSERT_TRUE(unbound == (std::vector<std::string>{ "10", "11" }));
    ASSERT_TRUE(classify(ea, pfs, anchorRec, false, unbound) == Demand::twoUnbound);
    ASSERT_TRUE(classify(ea, pfs, { "1", "10", "2", "3", "4", "5", "6", "7", "u_rec" }, true, unbound)
        == Demand::singleMarker);
    ASSERT_TRUE(unbound == (std::vector<std::string>{ "11" }));
    ASSERT_TRUE(classify(ea, "!" + pfs, anchorRec, true, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, "(primeFactorSeq[1,3,4,5,2,6,7,u_rec,u_P,u_n])",
        { "1", "2", "3", "4", "5", "6", "7", "u_P", "u_n", "u_rec" }, true, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, "(in2[u_rec,10,3])", { "3", "u_rec" }, false, unbound) == Demand::singleMarker);
    ASSERT_TRUE(classify(ea, "(in3[10,11,12,5])", { "12", "5" }, true, unbound) == Demand::twoUnbound);
    ASSERT_TRUE(classify(ea, "(in3[10,11,12,5])", { "5" }, true, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, "!(in3[10,11,12,5])", { "12", "5" }, true, unbound) == Demand::none);

    // sequence (input m, no output) is a config-backed compound relation:
    // only a recursion-owned chain demands it, positive, and a fully bound
    // one is a fully bound premise.
    const std::string seq = "(sequence[1,4,2,10,11])";
    ASSERT_TRUE(classify(ea, seq, { "1", "2", "4" }, true, unbound) == Demand::twoUnbound);
    ASSERT_TRUE(unbound == (std::vector<std::string>{ "10", "11" }));
    ASSERT_TRUE(classify(ea, seq, { "1", "2", "4" }, false, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, seq, { "1", "10", "2", "4" }, true, unbound) == Demand::singleMarker);
    ASSERT_TRUE(classify(ea, "!" + seq, { "1", "2", "4" }, true, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, seq, { "1", "10", "11", "2", "4" }, true, unbound) == Demand::fullyBoundPremise);
    ASSERT_TRUE(classify(ea, seq, { "1", "10", "11", "2", "4" }, false, unbound) == Demand::none);

    // A two-input relation without output keeps no marker route.
    ASSERT_TRUE(classify(ea, "(preorder[1,4,10,11])", { "1", "4" }, true, unbound) == Demand::none);
    ASSERT_TRUE(classify(ea, "(notConfiguredCore[10])", { }, true, unbound) == Demand::none);
}

// FTA2 row 20 (same endpoint): the weak step block's hypothesis chain has no
// ordinary demand (both primeFactorSeq premises have two unbound arguments),
// so its install files the two-marker start, whose preparation keys the
// sequence part of the bundle with a marker (the key the prefix existences
// park under). Row 20 builds no strong step block: its length sits in an
// operator with a numeric output (D-594).
TEST(two_marker_hypothesis, weak_step_block_files_the_two_marker_start) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string row20 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](primeFactorSeq[1,3,4,5,2,6,7,9,10,11])"
        "(>[12](primeFactorSeq[1,3,4,5,2,6,7,9,12,11])(=[10,12]))))";
    ea.proofGridBuilder.addTheoremToMemory(row20, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* firstLB = ea.simpleMapStore.findChild(anchorLB, "(primeFactorSeq[1,3,4,5,2,6,7,9,10,11])");
    ASSERT_TRUE(firstLB != nullptr);
    gl::Memory* goalLB = ea.simpleMapStore.findChild(firstLB, "(primeFactorSeq[1,3,4,5,2,6,7,9,12,11])");
    ASSERT_TRUE(goalLB != nullptr);
    gl::Memory* weak = ea.simpleMapStore.findChild(goalLB, "(in2[rec0,9,3])");
    gl::Memory* strong = ea.simpleMapStore.findChild(goalLB, "(in2[rec1,9,3])");
    ASSERT_TRUE(weak != nullptr && strong == nullptr);

    const auto sequenceDemand = [](const std::set<std::string>& keys) {
        for (const std::string& k : keys)
            if (k.rfind("(sequence[", 0) == 0 && k.find(",marker])@main") != std::string::npos)
                return true;
        return false;
    };
    ASSERT_TRUE(sequenceDemand(integrationDemandKeys(*weak)));

    // The fold part holds both open arguments, so it keys both paths: path A
    // with `marker` on the sequence P and the wildcard `pi_` on the product n,
    // path B the other way round. Each path's copies carry its label, the
    // goal with `marker1` on the path's argument; the sequence key is path A.
    std::string foldA, foldB, sequenceKey;
    for (const std::string& entry : integrationDemandKeys(*weak)) {
        const std::string key = entry.substr(0, entry.rfind('@'));
        if (key.rfind("(sequence[", 0) == 0 && key.find(",marker])") != std::string::npos) sequenceKey = key;
        if (key.rfind("(fold[", 0) != 0) continue;
        const std::size_t marker = key.find("marker");
        const std::size_t wildcard = key.find("pi_");
        if (marker == std::string::npos || wildcard == std::string::npos) continue;
        ASSERT_TRUE(key.find("pi_lev") == std::string::npos);
        (marker < wildcard ? foldA : foldB) = key;
    }
    ASSERT_FALSE(foldA.empty());
    ASSERT_FALSE(foldB.empty());
    ASSERT_FALSE(sequenceKey.empty());
    const auto labelled = [&](const std::string& key, const std::string& tail) {
        const std::set<std::string> labels = instructionLabels(*weak, key);
        if (labels.empty()) return false;
        for (const std::string& label : labels)
            if (label.size() < tail.size() || label.compare(label.size() - tail.size(), tail.size(), tail) != 0)
                return false;
        return true;
    };
    ASSERT_TRUE(labelled(foldA, ",marker1,marker2])"));
    ASSERT_TRUE(labelled(foldB, ",marker2,marker1])"));
    ASSERT_TRUE(labelled(sequenceKey, ",marker1,marker2])"));
    ASSERT_TRUE(gl::AdmissionMemory::integrationWildcardFiled(*weak));

    // The two-marker goal is a demand, never a hypothesis: no installed rule
    // carries `marker1` or `marker2`.
    ASSERT_FALSE(rulesMention(*weak, "marker1"));
    ASSERT_FALSE(rulesMention(*weak, "marker2"));
}

// The wildcard variant of a marked query replaces exactly the argument at one
// position by `pi_`, a repeated name only there, and keeps the sign
// (D-586).
TEST(two_marker_hypothesis, wildcard_query_variant_replaces_one_argument) {
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const auto variant = [&](const std::string& query, int32_t position) {
        return gl::StrSpan(gl::AdmissionMemory::makeWildcardQueryScratch(gl::StrSpan(query), position, arena))
            .toStdString();
    };
    const std::string query = "(fold[u_1,u_3,u_4,u_5,u_P,u_2,u_rec,marker])";
    ASSERT_TRUE(variant(query, 0) == "(fold[pi_,u_3,u_4,u_5,u_P,u_2,u_rec,marker])");
    ASSERT_TRUE(variant(query, 4) == "(fold[u_1,u_3,u_4,u_5,pi_,u_2,u_rec,marker])");
    ASSERT_TRUE(variant(query, 6) == "(fold[u_1,u_3,u_4,u_5,u_P,u_2,pi_,marker])");
    ASSERT_TRUE(variant("!(in2[u_x,u_x,marker])", 1) == "!(in2[u_x,pi_,marker])");
    ASSERT_TRUE(variant("(in2[marker,u_y,u_z])", 2) == "(in2[marker,u_y,pi_])");
}

TEST(admission_reshuffle, goal_admission_block_is_the_first_block_sharing_a_digit) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    // findDigitArgs of this theorem is {9} (property_input_demand above).
    const std::string theorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])(>[13](fold[1,3,4,5,11,2,9,13])(>[14](fold[1,3,4,5,11,2,10,14])(in3[13,12,14,5])))))))";
    gl::Memory root, owner, middle, leaf, lone;
    owner.parentMemory = &root;
    owner.setExprKey("(in2[9,10,3])");
    middle.parentMemory = &owner;
    middle.setExprKey("(sequence[1,4,2,10,11])");
    leaf.parentMemory = &middle;
    leaf.setExprKey("(in2[10,12,11])");
    lone.parentMemory = &root;
    lone.setExprKey("(in2[10,12,11])");
    gl::StrSpan digits[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t digitN = 0;
    // The climb leaves the goal's block for the ancestor that names 9.
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(gl::StrSpan(theorem), leaf, digits, digitN) == &owner);
    ASSERT_EQ(digitN, 1);
    ASSERT_EQ(digits[0].toStdString(), std::string("9"));
    // A block that names the digit itself is its own admission block.
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(gl::StrSpan(theorem), owner, digits, digitN) == &owner);
    // No block on the chain names it: the goal seeds no admission.
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(gl::StrSpan(theorem), lone, digits, digitN) == nullptr);
}

TEST(admission_reshuffle, goal_admission_block_ignores_anchor_constants_in_climb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::Memory root, anchor, owner, fermat, child, unanchored;
    anchor.parentMemory = &root;
    anchor.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    owner.parentMemory = &anchor;
    owner.setExprKey("(strictOrder[1,4,9,10])");
    fermat.parentMemory = &owner;
    fermat.setExprKey("(fermat[1,2,3,4,5,6,7,10,12])");
    child.parentMemory = &fermat;
    child.setExprKey("(in2[rec0,10,3])");
    unanchored.parentMemory = &root;
    unanchored.anchorContext = &anchor;
    unanchored.setExprKey("(fermat[1,2,3,4,5,6,7,10,12])");

    gl::StrSpan digits[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t digitN = 0;

    // A pure-anchor-digit goal whose last argument is also an anchor argument
    // skips non-anchor blocks repeating anchor constant `2` (`fermat`, `child`)
    // and climbs to `&anchor`.
    const std::string anchorGoal1 = "(in2[2,repl_lev_3_0,3])";
    const std::string anchorGoal2 = "(in2[2,repl_lev_4_0,3])";
    // A pure-anchor-digit goal whose last argument is a local/non-anchor name
    // skips `fermat` AND `&anchor`, returning nullptr.
    const std::string anchorGoalLocal = "(in2[2,repl_lev_5_0,int_0_lev_5_24])";
    // A mixed-digit (`climbN == 1`, `digitN == 2`: `2` and `repl_lev_3_0`)
    // goal with an unowned witness returns nullptr after climbing the chain.
    const std::string anchorGoalOrder = "(preorder[1,4,2,repl_lev_3_0])";
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoal1), fermat, digits, digitN) == &anchor);
    ASSERT_EQ(digitN, 1);
    ASSERT_EQ(digits[0].toStdString(), std::string("2"));
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoal1), anchor, digits, digitN) == &anchor);
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoal2), child, digits, digitN) == &anchor);
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoalLocal), child, digits, digitN) == nullptr);
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoalOrder), fermat, digits, digitN) == nullptr);
    ASSERT_EQ(digitN, 2);
    // An expression without any `(1)` input digits returns nullptr immediately (`digitN == 0`).
    const std::string noDigitGoal = "(EnumerationSet1[9,10])";
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(noDigitGoal), fermat, digits, digitN) == nullptr);
    ASSERT_EQ(digitN, 0);
    // Without an `(Anchor*[...])` block on the `parentMemory` chain, even an
    // anchor-last-argument goal returns nullptr.
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(anchorGoal1), unanchored, digits, digitN) == nullptr);

    // A mixed goal skips `fermat` (which repeats anchor constant `2` only) and
    // climbs to `owner` (which introduced `9`), while preserving `2` in `digits`
    // so `goalSeedFixedArguments` keeps both inputs fixed and leaves `10` open.
    const std::string mixedGoal = "(in3[2,9,10,4])";
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(
        gl::StrSpan(mixedGoal), fermat, digits, digitN) == &owner);
    ASSERT_EQ(digitN, 2);
    ASSERT_EQ(digits[0].toStdString(), std::string("2"));
    ASSERT_EQ(digits[1].toStdString(), std::string("9"));

    gl::StrSpan fixed[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const int32_t fixedN = ea.admissionMemory.goalSeedFixedArguments(
        gl::StrSpan(mixedGoal), digits, digitN, false, fixed);
    ASSERT_EQ(fixedN, 3);
    ASSERT_EQ(fixed[0].toStdString(), std::string("2"));
    ASSERT_EQ(fixed[1].toStdString(), std::string("4"));
    ASSERT_EQ(fixed[2].toStdString(), std::string("9"));
}

TEST(admission_reshuffle, grid_build_ancestor_admission_drain_replays_without_a_steward) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory live;
    gl::Memory discharged;
    discharged.dischargedForever = true;
    // The grid build runs outside prove(): no steward, no open page set.
    ASSERT_TRUE(ea.steward == nullptr);
    ASSERT_FALSE(ea.deferredAncestorPages.has_value());
    ea.admissionMemory.openGridBuildAncestorAdmissions();
    ASSERT_TRUE(ea.deferredAncestorPages.has_value());
    {
        gl::SealedPageSet& ps = *ea.deferredAncestorPages;
        const auto seal = [&ps](const std::string& v) {
            return gl::SealedString::copyFrom(ps, v.data(), static_cast<int32_t>(v.size()));
        };
        const gl::SealedString liveKey[1] = { seal("(in3[a,b,c,4])") };
        const gl::SealedString liveRem[3] = { seal("4"), seal("a"), seal("c") };
        ps.appendRecord(gl::DeferredAncestorAdmission{
            &live,
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, liveKey, 1),
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, liveRem, 3),
            3, 3, true });
        const gl::SealedString dKey[1] = { seal("(in3[e,f,g,4])") };
        const gl::SealedString dRem[3] = { seal("4"), seal("e"), seal("g") };
        ps.appendRecord(gl::DeferredAncestorAdmission{
            &discharged,
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, dKey, 1),
            gl::SealedSpan<gl::SealedString>::copyFrom(ps, dRem, 3),
            3, 3, true });
    }
    ea.admissionMemory.drainGridBuildAncestorAdmissions();
    // Replayed without a steward, then closed.
    ASSERT_FALSE(ea.deferredAncestorPages.has_value());
    ASSERT_FALSE(live.overallHashMemory.admissionMap.empty());
    ASSERT_TRUE(live.hasWork);
    // A discharged ancestor is skipped before any write.
    ASSERT_TRUE(discharged.overallHashMemory.admissionMap.empty());
}

TEST(admission_reshuffle, seed_task_defers_a_goal_admission_outside_its_blocks) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    // 9 is the goal's digit (its in2 input); the owner's key names it.
    const std::string goal = "(in2[9,13,3])";
    gl::StrSpan digits[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t digitN = 0;
    gl::Memory root, owner, leaf;
    owner.parentMemory = &root;
    owner.setExprKey("(in2[9,10,3])");
    leaf.parentMemory = &owner;
    leaf.setExprKey("(in2[10,12,11])");
    ASSERT_TRUE(ea.admissionMemory.goalAdmissionBlock(gl::StrSpan(goal), leaf, digits, digitN) == &owner);
    // The task holds only the goal's block: the owner's write is deferred.
    ea.admissionMemory.openGridBuildAncestorAdmissions();
    gl::WorkerContext::setSeedTaskBlocks(&leaf, nullptr);
    ea.admissionMemory.updateAdmissionMap3(gl::StrSpan(goal), leaf, 3, 3, true);
    gl::WorkerContext::setSeedTaskBlocks(nullptr, nullptr);
    ASSERT_EQ(ea.deferredAncestorPages->recordCount(), 1);
    ASSERT_TRUE(owner.overallHashMemory.admissionMap.empty());
    ea.admissionMemory.drainGridBuildAncestorAdmissions();
    ASSERT_FALSE(owner.overallHashMemory.admissionMap.empty());
    // The task holds the owner too: the write stays inline.
    gl::Memory heldRoot, heldOwner, heldLeaf;
    heldOwner.parentMemory = &heldRoot;
    heldOwner.setExprKey("(in2[9,10,3])");
    heldLeaf.parentMemory = &heldOwner;
    heldLeaf.setExprKey("(in2[10,12,11])");
    ea.admissionMemory.openGridBuildAncestorAdmissions();
    gl::WorkerContext::setSeedTaskBlocks(&heldLeaf, &heldOwner);
    ea.admissionMemory.updateAdmissionMap3(gl::StrSpan(goal), heldLeaf, 3, 3, true);
    gl::WorkerContext::setSeedTaskBlocks(nullptr, nullptr);
    ASSERT_EQ(ea.deferredAncestorPages->recordCount(), 0);
    ASSERT_FALSE(heldOwner.overallHashMemory.admissionMap.empty());
    ea.admissionMemory.drainGridBuildAncestorAdmissions();
    ASSERT_FALSE(ea.deferredAncestorPages.has_value());
}

// --- Demands over commutative operators (D-681) ---
// A demand for a missing input of an operator the batch declares commutative
// is filed in both input orders: `? + v = y` also files `v + ? = y`. A demand
// for the output (`x + y = ?`) files once.

TEST(commutative_demand, twin_exchanges_the_inputs_of_a_declared_operator) {
    gl::GlobalMemoryManager m;
    m.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::ScratchArena a; a.bind(&m);
    const int32_t in3Inputs[2] = { 0, 1 };
    const int32_t in3Outputs[1] = { 2 };
    gl::StaticCoreConfig in3;
    in3.arity = 4;
    in3.inputIndices = gl::StaticSpan<int32_t>{ in3Inputs, 2 };
    in3.outputIndices = gl::StaticSpan<int32_t>{ in3Outputs, 1 };
    const int32_t in2Inputs[1] = { 0 };
    const int32_t in2Outputs[1] = { 1 };
    gl::StaticCoreConfig in2;
    in2.arity = 3;
    in2.inputIndices = gl::StaticSpan<int32_t>{ in2Inputs, 1 };
    in2.outputIndices = gl::StaticSpan<int32_t>{ in2Outputs, 1 };
    // AnchorFTA[N,i0,s,+,*,i1,i2,id]: + is anchor position 4, * position 5.
    const std::string anchorText = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    gl::StrSpan anchor[16];
    const int32_t anchorN = gl::getArgsSpans(gl::StrSpan(anchorText), anchor, 16);
    ASSERT_EQ(anchorN, 8);
    const int16_t plus[1] = { 4 };
    const int16_t both[2] = { 4, 5 };
    std::string out;
    const auto twinOf = [&](const std::string& atom, const gl::StaticCoreConfig* cfg,
                            const int16_t* positions, int32_t positionN, int32_t anchorCount) {
        gl::ScratchScope scope(a);
        gl::ScratchString twin;
        const bool has = gl::commutedDemandAtomScratch(gl::StrSpan(atom), cfg, anchor, anchorCount,
                                                       positions, positionN, a, twin);
        out = has ? twin.toStdString() : std::string("<none>");
        return has;
    };

    // ? + v = y also demands v + ? = y, and v + ? = y also ? + v = y.
    ASSERT_TRUE(twinOf("(in3[marker,14,10,4])", &in3, plus, 1, anchorN));
    ASSERT_EQ(out, std::string("(in3[14,marker,10,4])"));
    ASSERT_TRUE(twinOf("(in3[14,marker,10,4])", &in3, plus, 1, anchorN));
    ASSERT_EQ(out, std::string("(in3[marker,14,10,4])"));
    // A declared product, a negated atom and arguments of unequal length.
    ASSERT_TRUE(twinOf("!(in3[it_0_lev_4_9,marker,10_copy,5])", &in3, both, 2, anchorN));
    ASSERT_EQ(out, std::string("!(in3[marker,it_0_lev_4_9,10_copy,5])"));

    // No twin: a demand for the output (x + y = ?); both inputs open; the
    // product is not declared; the operation is no anchor argument; in2 has
    // one input; nothing declared; no anchor; no configuration.
    ASSERT_FALSE(twinOf("(in3[14,10,marker,4])", &in3, plus, 1, anchorN));
    ASSERT_FALSE(twinOf("(in3[marker,marker,10,4])", &in3, plus, 1, anchorN));
    ASSERT_FALSE(twinOf("(in3[marker,14,10,5])", &in3, plus, 1, anchorN));
    ASSERT_FALSE(twinOf("(in3[marker,14,10,9])", &in3, both, 2, anchorN));
    ASSERT_FALSE(twinOf("(in2[marker,15,11])", &in2, both, 2, anchorN));
    ASSERT_FALSE(twinOf("(in3[marker,14,10,4])", &in3, both, 0, anchorN));
    ASSERT_FALSE(twinOf("(in3[marker,14,10,4])", &in3, both, 2, 0));
    ASSERT_FALSE(twinOf("(in3[marker,14,10,4])", nullptr, both, 2, anchorN));
    ASSERT_EQ(out, std::string("<none>"));
}

TEST(commutative_demand, drain_files_the_twin_under_the_same_value) {
    gl::tests::ProverFixture ea("Peano");
    // AnchorPeano[N,i0,s,+,*,i1]: declare + (anchor position 4) commutative.
    ea.parameters.commutativeAnchorPositions[0] = 4;
    ea.parameters.commutativeAnchorPositionCount = 1;

    gl::Memory m;
    m.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto s = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
    };
    const auto stage = [&](const std::string& key, gl::StagedAdmissionValue& value) {
        const gl::SealedString chain[1] = { s("(in2[7,8,3])") };
        value.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, chain, 1);
        m.admissionKeysAlgebra.push_back(gl::AdmissionKeyAlgebraRecord{
            gl::SealedExpressionWithValidity{ s(key), s("main") }, value });
    };
    const auto filed = [&](const std::string& key, const gl::StagedAdmissionValue& value) {
        int64_t pk = 0;
        if (!gl::lookupTemplateKey(m.templateInterner, m.nameMap, key, "main", pk)) return false;
        if (m.overallHashMemory.admissionMap.lookup(pk) == 0) return false;
        const gl::AdmissionValueSet values =
            gl::admissionRecordsAt(m.overallHashMemory.admissionMap, pk, m.valueInterner);
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        return values.count(gl::stagedToIdValue(value, m.valueInterner)) == 1
            && !gl::admissionKeyHasRecursionStatus(m.overallHashMemory.admissionMap, pk, arena);
    };

    // ? + 7 = 8 over the declared + files 7 + ? = 8 too, same value.
    gl::StagedAdmissionValue sum;
    stage("(in3[marker,7,8,4])", sum);
    // ? * 7 = 8 over the undeclared * files once.
    gl::StagedAdmissionValue product;
    stage("(in3[marker,7,8,5])", product);
    // 7 + 9 = ? demands the output: it files once.
    gl::StagedAdmissionValue total;
    stage("(in3[7,9,marker,4])", total);
    ea.admissionMemory.drainAdmissionKeysAlgebra(m);

    ASSERT_TRUE(filed("(in3[marker,7,8,4])", sum));
    ASSERT_TRUE(filed("(in3[7,marker,8,4])", sum));
    ASSERT_TRUE(filed("(in3[marker,7,8,5])", product));
    ASSERT_FALSE(filed("(in3[7,marker,8,5])", product));
    ASSERT_TRUE(filed("(in3[7,9,marker,4])", total));
    ASSERT_FALSE(filed("(in3[9,7,marker,4])", total));

    m.admissionKeysAlgebra.clear();
    pages.seal();
    pages.freePages();
}

TEST(admission_reshuffle, bit2_status_commit_strips_on_advance_and_propagates_from_mixed_key) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    mb.level = 1;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    // (a) updateAdmissionMap with recursionStatus = true stores bit 2; isAdmitted
    // commit mints productsOfRecursionIds and clears bit 2 on the advanced chain.
    const std::string chainStr0 = "(in2[21,1,3])";
    const std::string chainStr1 = "(in2[1,2,3])";
    const std::string demandStr = "(in2[21,marker,3])";
    const gl::StrSpan chainA[2] = { gl::StrSpan(chainStr0), gl::StrSpan(chainStr1) };
    const gl::StrSpan fixedA[2] = { gl::StrSpan("21", 2), gl::StrSpan("3", 1) };
    ana.admissionMemory.updateAdmissionMap(mb, chainA, 2, fixedA, 2, 1, 2, 0, gl::StrSpan("main", 4), true);

    const int64_t demandPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, demandStr, "main");
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(mb.overallHashMemory.admissionMap, demandPk, arena));
    const int32_t demandRunId = mb.overallHashMemory.admissionMap.lookup(demandPk);
    int32_t bl = 0;
    const char* bp = mb.overallHashMemory.admissionMap.peekRecordBytes(demandRunId, 0, bl, arena);
    ASSERT_EQ(gl::AdmissionValueBlobView(bp, bl).flagByte(), gl::kAdmissionRecursionStatusFlag);

    const std::string expr = "(in2[21,12,3])";
    ASSERT_TRUE(gl::tests::AdmissionMemoryFixture::isAdmitted(
        ana.admissionMemory, mb, gl::StrSpan(expr), gl::StrSpan("12", 2),
        gl::StrSpan(demandStr), gl::StrSpan("main", 4), nullptr, false));
    ASSERT_FALSE(mb.overallHashMemory.productsOfRecursionIds.contains(mb.nameMap.encode("12")));

    ASSERT_TRUE(gl::tests::AdmissionMemoryFixture::isAdmitted(
        ana.admissionMemory, mb, gl::StrSpan(expr), gl::StrSpan("12", 2),
        gl::StrSpan(demandStr), gl::StrSpan("main", 4), nullptr, true));
    ASSERT_TRUE(mb.overallHashMemory.productsOfRecursionIds.contains(mb.nameMap.encode("12")));
    int64_t advPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(mb.templateInterner, mb.nameMap, "(in2[12,marker,3])", "main", advPk));
    const int32_t advRunId = mb.overallHashMemory.admissionMap.lookup(advPk);
    ASSERT_TRUE(advRunId != 0);
    ASSERT_FALSE(gl::admissionKeyHasRecursionStatus(mb.overallHashMemory.admissionMap, advPk, arena));
    bp = mb.overallHashMemory.admissionMap.peekRecordBytes(advRunId, 0, bl, arena);
    ASSERT_EQ(gl::AdmissionValueBlobView(bp, bl).flagByte(), uint8_t(0));

    // (b) updateAdmissionMapRecursion refuses an ordinary-only {0} key and
    // propagates bit 2 when deriving from an ordinary value inside a mixed {0, 4} key.
    const int64_t ordPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(in2[20,marker,3])", "main");
    gl::AdmissionMapValue ordVal(
        { mb.valueInterner.encode("(in2[20,10,3])"), mb.valueInterner.encode("(in2[10,12,3])") },
        { mb.valueInterner.encode("20"), mb.valueInterner.encode("3") },
        2, 2, false, false, false);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, ordPk, ordVal, mb.valueInterner, arena);

    ana.admissionMemory.updateAdmissionMapRecursion(gl::StrSpan("(in2[20,11,3])", 14), mb, gl::StrSpan("main", 4), true);
    int64_t derivedPk = 0;
    ASSERT_FALSE(gl::lookupTemplateKey(mb.templateInterner, mb.nameMap, "(in2[11,marker,3])", "main", derivedPk)
        && mb.overallHashMemory.admissionMap.lookup(derivedPk) != 0);

    gl::AdmissionMapValue statusVal({ mb.valueInterner.encode("(in2[20,99,3])") },
        { mb.valueInterner.encode("20"), mb.valueInterner.encode("3") },
        2, 2, false, false, true);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, ordPk, statusVal, mb.valueInterner, arena);

    ana.admissionMemory.updateAdmissionMapRecursion(gl::StrSpan("(in2[20,11,3])", 14), mb, gl::StrSpan("main", 4), true);
    ASSERT_TRUE(gl::lookupTemplateKey(mb.templateInterner, mb.nameMap, "(in2[11,marker,3])", "main", derivedPk));
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(mb.overallHashMemory.admissionMap, derivedPk, arena));
    const int32_t derivedRunId = mb.overallHashMemory.admissionMap.lookup(derivedPk);
    bp = mb.overallHashMemory.admissionMap.peekRecordBytes(derivedRunId, 0, bl, arena);
    ASSERT_EQ(gl::AdmissionValueBlobView(bp, bl).flagByte(), gl::kAdmissionRecursionStatusFlag);
}

TEST(admission_reshuffle, apply_eq_class_to_admission_map_preserves_bit2_status_including_mixed_anchor_refusal) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    // (1) Key-changed mixed {0, 4} where the bit-2 row hits Anchor refusal:
    // surviving ordinary row is promoted to bit 2 so K' retains recursion status.
    const int64_t oldPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(in2[it_5_lev_1_2,marker,3])", "main");
    gl::AdmissionMapValue plainVal(
        { m.valueInterner.encode("(in2[it_5_lev_1_2,7,3])") }, {}, 1, 1, false, false, false);
    gl::AdmissionMapValue anchorStatusVal(
        { m.valueInterner.encode("(AnchorPeano[it_5_lev_1_2,1,2,3,4,5])") }, {}, 1, 1, false, false, true);
    gl::insertAdmissionValue(m.overallHashMemory.admissionMap, oldPk, plainVal, m.valueInterner, arena);
    gl::insertAdmissionValue(m.overallHashMemory.admissionMap, oldPk, anchorStatusVal, m.valueInterner, arena);

    // (2) Unchanged key with mixed {0, 4} where the bit-2 row is Anchor-guarded
    // (!keyChanged preserves the Anchor row verbatim with bit 2 intact).
    const int64_t keepPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(in2[9,marker,3])", "main");
    gl::AdmissionMapValue keepRewriteVal(
        { m.valueInterner.encode("(in2[it_5_lev_1_2,8,3])") }, {}, 1, 1, false, false, false);
    gl::insertAdmissionValue(m.overallHashMemory.admissionMap, keepPk, keepRewriteVal, m.valueInterner, arena);
    gl::insertAdmissionValue(m.overallHashMemory.admissionMap, keepPk, anchorStatusVal, m.valueInterner, arena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, m.nameMap);
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMap(cls, m, gl::StrSpan("main", 4));

    ASSERT_EQ(m.overallHashMemory.admissionMap.lookup(oldPk), 0);
    int64_t newPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap,
        "(in2[it_0_lev_1_2,marker,3])", "main", newPk));
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(m.overallHashMemory.admissionMap, newPk, arena));
    const int32_t newRunId = m.overallHashMemory.admissionMap.lookup(newPk);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(newRunId), 1);
    int32_t bl = 0;
    const char* bp = m.overallHashMemory.admissionMap.peekRecordBytes(newRunId, 0, bl, arena);
    ASSERT_EQ(gl::AdmissionValueBlobView(bp, bl).flagByte(), gl::kAdmissionRecursionStatusFlag);

    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(m.overallHashMemory.admissionMap, keepPk, arena));
    const int32_t keepRunId = m.overallHashMemory.admissionMap.lookup(keepPk);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(keepRunId), 2);
}

// The goal back tracking bit rides the equivalence-class re-key like the other
// bits: a key with only a flagged value keeps it under the representative's
// key, and a flagged value promoted to carry the key's recursion status (its
// status row refused at the anchor) keeps the flag beside the status bit.
TEST(admission_reshuffle, apply_eq_class_to_admission_map_carries_the_goal_backtrack_bit) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& map = m.overallHashMemory.admissionMap;

    const int64_t flaggedPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(in3[it_5_lev_1_2,2,marker,4])", "main");
    gl::insertAdmissionIdsBlob(map, flaggedPk, 1, 1, gl::kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0,
        m.valueInterner, arena);

    const int64_t promotedPk = gl::mintTemplateKey(m.templateInterner, m.nameMap,
        "(in2[it_5_lev_1_2,marker,3])", "main");
    gl::insertAdmissionIdsBlob(map, promotedPk, 1, 1, gl::kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0,
        m.valueInterner, arena);
    gl::AdmissionMapValue anchorStatusVal(
        { m.valueInterner.encode("(AnchorPeano[it_5_lev_1_2,1,2,3,4,5])") }, {}, 1, 1, false, false, true);
    gl::insertAdmissionValue(map, promotedPk, anchorStatusVal, m.valueInterner, arena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "it_0_lev_1_2", "it_5_lev_1_2" }, m.nameMap);
    ea.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMap(cls, m, gl::StrSpan("main", 4));

    // The flag byte of the key's one value; 255 when the key is not interned
    // or does not hold exactly one value.
    const auto onlyValueFlags = [&](const char* text) -> uint8_t {
        int64_t pk = 0;
        if (!gl::lookupTemplateKey(m.templateInterner, m.nameMap, text, "main", pk)) return 255;
        const int32_t run = map.lookup(pk);
        if (run == 0 || map.runLen(run) != 1) return 255;
        int32_t bl = 0;
        const char* bp = map.peekRecordBytes(run, 0, bl, arena);
        return gl::AdmissionValueBlobView(bp, bl).flagByte();
    };
    ASSERT_EQ(map.lookup(flaggedPk), 0);
    ASSERT_EQ(onlyValueFlags("(in3[it_0_lev_1_2,2,marker,4])"), gl::kAdmissionGoalBacktrackFlag);
    ASSERT_EQ(map.lookup(promotedPk), 0);
    ASSERT_EQ(onlyValueFlags("(in2[it_0_lev_1_2,marker,3])"),
        static_cast<uint8_t>(gl::kAdmissionGoalBacktrackFlag | gl::kAdmissionRecursionStatusFlag));
    int64_t newPk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, "(in3[it_0_lev_1_2,2,marker,4])", "main", newPk));
    ASSERT_TRUE(gl::admissionKeyOnlyGoalBacktrack(map, newPk, arena));
}

TEST(admission_reshuffle, exp21_route3_and_admission_helpers_contract) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope strScope(strings);
    gl::ScratchScope genScope(arena);
    const auto sp = [](const char* lit) {
        return gl::StrSpan(lit, static_cast<int32_t>(std::char_traits<char>::length(lit)));
    };

    // 1. gl::buildAtomWithArgsScratch: nullptr argPrefixes, mixed argPrefixes, and 1-argument edge case.
    const gl::StrSpan args3[3] = { sp("14"), sp("marker"), sp("10") };
    const gl::ScratchString plain3 = gl::buildAtomWithArgsScratch(
        strings, sp("(in3["), args3, 3, sp(",4])"));
    ASSERT_EQ(plain3.toStdString(), std::string("(in3[14,marker,10,4])"));

    const gl::StrSpan mixedArgs[3] = { sp("14"), sp("marker1"), sp("marker2") };
    const gl::StrSpan mixedPrefixes[3] = { sp("u_"), gl::StrSpan(), gl::StrSpan() };
    const gl::ScratchString mixed3 = gl::buildAtomWithArgsScratch(
        strings, sp("!(in3["), mixedArgs, 3, sp("])"), mixedPrefixes);
    ASSERT_EQ(mixed3.toStdString(), std::string("!(in3[u_14,marker1,marker2])"));

    const gl::StrSpan singleArg[1] = { sp("7") };
    const gl::ScratchString oneArg = gl::buildAtomWithArgsScratch(
        strings, sp("(P["), singleArg, 1, sp("])"));
    ASSERT_EQ(oneArg.toStdString(), std::string("(P[7])"));

    // 2. AdmissionMemory::twoDistinctOpenArguments: 0, 1, 2 distinct, 2 identical, 3 open arguments.
    gl::StrSpan open[2];
    ASSERT_FALSE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[u_1,u_2])"), open));
    ASSERT_FALSE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[u_1,x])"), open));
    ASSERT_TRUE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[u_1,x,y,u_2])"), open));
    ASSERT_EQ(open[0].toStdString(), std::string("x"));
    ASSERT_EQ(open[1].toStdString(), std::string("y"));
    ASSERT_FALSE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[x,u_1,x])"), open));
    ASSERT_FALSE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[x,x,y])"), open));
    ASSERT_FALSE(gl::AdmissionMemory::twoDistinctOpenArguments(sp("(P[x,y,z])"), open));

    // 3. AdmissionMemory::sortedSpansContain: empty, first/middle/last match, miss.
    ASSERT_FALSE(gl::AdmissionMemory::sortedSpansContain(nullptr, 0, sp("a")));
    const gl::StrSpan sorted[3] = { sp("alpha"), sp("beta"), sp("gamma") };
    ASSERT_TRUE(gl::AdmissionMemory::sortedSpansContain(sorted, 3, sp("alpha")));
    ASSERT_TRUE(gl::AdmissionMemory::sortedSpansContain(sorted, 3, sp("beta")));
    ASSERT_TRUE(gl::AdmissionMemory::sortedSpansContain(sorted, 3, sp("gamma")));
    ASSERT_FALSE(gl::AdmissionMemory::sortedSpansContain(sorted, 3, sp("bet")));

    // 4. AdmissionMemory::copyTemplateKeyScratch and openInductionScopeScratch survive later mints.
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::StrSpan chain[1] = { sp("(in2[12,marker,13])") };
    const gl::StrSpan witnesses[1] = { sp("w1") };
    gl::ScratchString openedCopy;
    const gl::NameId indScope = gl::AdmissionMemory::openInductionScopeScratch(
        mb, mainId, chain, 1, witnesses, 1, strings, openedCopy);
    ASSERT_TRUE(indScope != 0);
    const std::string expectedScope = mb.nameMap.decodeView(indScope).toStdString();
    for (int i = 0; i < 64; ++i) {
        mb.nameMap.encode("mint_stress_" + std::to_string(i));
    }
    ASSERT_EQ(openedCopy.toStdString(), expectedScope);

    const int64_t pk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(in[marker,u_12])", "main");
    const gl::ScratchString copiedKey = gl::AdmissionMemory::copyTemplateKeyScratch(mb, pk, strings);
    for (int i = 0; i < 64; ++i) {
        gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
            "(in[marker,u_" + std::to_string(100 + i) + "])", "main");
    }
    ASSERT_EQ(copiedKey.toStdString(), std::string("(in[marker,u_12])"));

    // 5. AdmissionMemory::resolveVisibleIntegrationDemands: knownScope=0, unregistered, ineligible, and valid match.
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> out(&arena, &dirty);
    ASSERT_EQ(ea.admissionMemory.resolveVisibleIntegrationDemands(
        mb, sp("(in[marker,12])"), sp("main"), true, false, out, arena, 0), 0);
    ASSERT_EQ(out.size(), 0);
    ASSERT_EQ(ea.admissionMemory.resolveVisibleIntegrationDemands(
        mb, sp("(in[marker,12])"), sp("missing_scope_xyz"), true, false, out, arena), 0);
    ASSERT_EQ(out.size(), 0);
    ASSERT_EQ(ea.admissionMemory.resolveVisibleIntegrationDemands(
        mb, sp("(in[12,marker])"), sp("main"), true, true, out, arena), 0);
    ASSERT_EQ(out.size(), 0);

    gl::WorkInstruction wi(&arena);
    const int32_t mark = wi.elemMark();
    wi.addElement(sp("(in[marker,u_12])"));
    wi.commitEntity(sp("existence"), sp("(ex_exp21[12])"), sp(""), 1, mark);
    wi.setMarkedGoal(sp("(goal_exp21[u_12])"));
    wi.setGoal(sp("(goal_exp21[u_12])"));
    gl::ArenaIntegrationMap aim(&arena, &mb.valueInterner);
    aim.buildFromCold(mb.overallHashMemory.admissionMapIntegration, pk);
    const int32_t entryIdx = aim.findOrEmplaceWork(wi, mb.valueInterner);
    const int32_t skipMarkId = mb.valueInterner.encode("refused:src_exp21");
    aim.insertValue(entryIdx, skipMarkId);
    aim.writeToCold(mb.overallHashMemory.admissionMapIntegration, pk);
    mb.lbMemory.canonicalUses.integrationDemands.changed(pk);
    const gl::NameId resolved = ea.admissionMemory.resolveVisibleIntegrationDemands(
        mb, sp("(in[marker,12])"), sp("main"), true, true, out, arena);
    ASSERT_EQ(resolved, mainId);
    ASSERT_EQ(out.size(), 1);
    ASSERT_EQ(out[0], pk);
    gl::PagedVector<int64_t> uncheckedOut(&arena, &dirty);
    ASSERT_EQ(ea.admissionMemory.resolveVisibleIntegrationDemands(
        mb, sp("(in[marker,12])"), sp("main"), false, false, uncheckedOut, arena, mainId), mainId);
    ASSERT_EQ(uncheckedOut.size(), 1);

    // 6. Direct route3BaseGatesRefuse, route3ColdRunAdmits, double-marker scan, existence walks, and hypothesis walk.
    const int32_t savedAuxyId = mb.recursionAuxyImplId;
    mb.recursionAuxyImplId = mb.ruleInterner.encode(sp("(>[](in[u_x,u_12])(in[u_x,u_13]))"));
    const gl::IntegrationForbiddenSets emptyForbidden;
    const gl::StrSpan linkedHit[1] = { sp("12") };
    const gl::StrSpan linkedMiss[1] = { sp("15") };
    ASSERT_TRUE(ea.admissionMemory.route3BaseGatesRefuse(
        mb, mainId, emptyForbidden, gl::StrSpan(), sp("[12]"), false, false, linkedHit, 1, nullptr));
    ASSERT_FALSE(ea.admissionMemory.route3BaseGatesRefuse(
        mb, mainId, emptyForbidden, gl::StrSpan(), sp("[12]"), false, false, linkedMiss, 1, nullptr));
    ASSERT_FALSE(ea.admissionMemory.route3ColdRunAdmits(
        mb, pk, mainId, skipMarkId, false, false, false, nullptr, 0, nullptr));
    ASSERT_TRUE(ea.admissionMemory.route3ColdRunAdmits(
        mb, pk, mainId, 0, false, false, false, nullptr, 0, nullptr));

    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["preorder_exp21"] =
        gl::LogicalEntity("existence", { "(in[w1,u_1])", "(in3[u_3,w1,u_4,u_2])" },
            "(preorder_exp21[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const gl::StrSpan boundElems[3] = {
        sp("(preorder_exp21[1,2,12,13])"),
        sp("(preorder_exp21[1,2,12,open])"),
        sp("(in[12,13])")
    };
    const gl::StrSpan fixedSorted[4] = { sp("1"), sp("12"), sp("13"), sp("2") };
    std::vector<std::string> collectedDemands;
    ea.admissionMemory.forEachBoundHypothesisDemand(mb, boundElems, 3, fixedSorted, 4, [&](gl::StrSpan elem) {
        collectedDemands.push_back(elem.toStdString());
    });
    ASSERT_EQ(collectedDemands.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(collectedDemands[0], std::string("(preorder_exp21[1,2,12,13])"));
    mb.recursionAuxyImplId = savedAuxyId;

    const int64_t dmPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        "(in3[marker1,u_7,marker2,4])", "main");
    mb.overallHashMemory.admissionMapIntegrationDouble.mint(dmPk);
    int32_t dmHits = 0;
    ASSERT_TRUE(gl::AdmissionMemory::forEachVisibleDoubleMarkerKey(
        mb, sp("(in3[1,7,2,4])"), mainId, [&](int64_t foundPk, gl::StrSpan) {
            if (foundPk == dmPk) { ++dmHits; return true; }
            return false;
        }));
    ASSERT_EQ(dmHits, 1);

    gl::WorkInstruction walkWi(&arena);
    const int32_t e0 = walkWi.elemMark();
    walkWi.addElement(sp("(in[marker,u_12])"));
    walkWi.addElement(sp("(sub_ex[u_12])"));
    walkWi.commitEntity(sp("existence"), sp("(top_ex[u_12])"), sp(""), 1, e0);
    const int32_t e1 = walkWi.elemMark();
    walkWi.addElement(sp("(filler[u_12])"));
    walkWi.commitEntity(sp("existence"), sp("(sub_ex[u_12])"), sp(""), 1, e1);
    std::vector<std::string> fillers;
    gl::AdmissionMemory::forEachBesideExistenceFiller(
        walkWi, 0, sp("(in[marker,u_12])"), [&](int32_t, gl::StrSpan filler) {
            fillers.push_back(filler.toStdString());
            return false;
        });
    ASSERT_EQ(fillers.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(fillers[0], std::string("(filler[u_12])"));
    std::vector<std::string> enclosing;
    gl::AdmissionMemory::forEachEnclosingInstructionText(
        walkWi, 0, sp("(in[marker,u_12])"), true, [&](int32_t, gl::StrSpan text) {
            enclosing.push_back(text.toStdString());
            return false;
        });
    ASSERT_EQ(enclosing.size(), static_cast<std::size_t>(2));
}

TEST(admission_reshuffle, exp22_integration_and_disintegration_helpers_contract) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId subId = mb.nameMap.encodePush(mainId, "sub_exp22");
    const std::string subScope = mb.nameMap.decode(subId);
    const gl::NameId singletonScope = mb.nameMap.encodePush(mainId, "solo_exp22");
    const std::string soloScope = mb.nameMap.decode(singletonScope);
    const auto sp = [](const char* lit) {
        return gl::StrSpan(lit, static_cast<int32_t>(std::char_traits<char>::length(lit)));
    };

    // 1. DisintegrationProcessor::variableHasMultiMemberClass: unregistered scope/var,
    // empty registered scope (initializes canonical scope), singleton class, multi-member class.
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("12"), sp("missing_scope_exp22"), false));
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("unregistered_var_exp22"), sp("main"), false));
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("12"), sp("main"), false));
    ASSERT_EQ(mb.canonicalEquivalenceClassesMap.lookup(subId), 0);
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("12"), gl::StrSpan(subScope), false));
    ASSERT_NE(mb.canonicalEquivalenceClassesMap.lookup(subId), 0);

    gl::EquivalenceClass singleton;
    singleton.setMembersFromNames({ "solo_var_exp22" }, mb.nameMap);
    mb.canonicalEquivalenceClassesMap.assignRun(singletonScope, { singleton });
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("solo_var_exp22"), gl::StrSpan(soloScope), false));

    const gl::NameId pairScope = mb.nameMap.encodePush(mainId, "pair_exp22");
    const std::string pairScopeStr = mb.nameMap.decode(pairScope);
    gl::EquivalenceClass pairCls;
    pairCls.setMembersFromNames({ "alpha_exp22", "beta_exp22" }, mb.nameMap);
    mb.assignClassesById(pairScope, { pairCls });
    ASSERT_TRUE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("alpha_exp22"), gl::StrSpan(pairScopeStr), false));
    ASSERT_TRUE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("beta_exp22"), gl::StrSpan(pairScopeStr), true));
    ASSERT_FALSE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("solo_var_exp22"), gl::StrSpan(pairScopeStr), true));

    // 2. DisintegrationProcessor::depositVariableCopyEquality: prefixed u_12 and bare 15.
    const int lvl1[1] = { 1 };
    ea.disintegrationProcessor.depositVariableCopyEquality(mb, sp("u_12"), sp("main"), lvl1, 1);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap, "(=[12,12_copy])", "main") != nullptr);
    ASSERT_TRUE(ea.disintegrationProcessor.variableHasMultiMemberClass(
        mb, sp("12"), sp("main"), true));

    const int lvl12[2] = { 1, 2 };
    ea.disintegrationProcessor.depositVariableCopyEquality(mb, sp("15"), sp("main"), lvl12, 2);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap, "(=[15,15_copy])", "main") != nullptr);
    const int32_t lvId15 = gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, sp("(=[15,15_copy])"), sp("main"));
    ASSERT_NE(lvId15, 0);
    int lvOut[8] = {};
    ASSERT_EQ(gl::coldIntRunNonNegAt(mb.intStatementLevelsMap, lvId15, lvOut, 8), 2);

    // 3. IntegrationProcessor::forEachRepeatedSpan: empty, unique, triple once, two distinct repeats, early stop.
    ASSERT_TRUE(gl::IntegrationProcessor::forEachRepeatedSpan(nullptr, 0, [](gl::StrSpan) { return false; }));
    const gl::StrSpan unique3[3] = { sp("a"), sp("b"), sp("c") };
    int32_t repeatVisits = 0;
    ASSERT_TRUE(gl::IntegrationProcessor::forEachRepeatedSpan(unique3, 3, [&](gl::StrSpan) {
        ++repeatVisits;
        return true;
    }));
    ASSERT_EQ(repeatVisits, 0);

    const gl::StrSpan tripleAndPair[6] = { sp("x"), sp("y"), sp("x"), sp("z"), sp("x"), sp("y") };
    std::vector<std::string> repeatedTokens;
    ASSERT_TRUE(gl::IntegrationProcessor::forEachRepeatedSpan(tripleAndPair, 6, [&](gl::StrSpan s) {
        repeatedTokens.push_back(s.toStdString());
        return true;
    }));
    ASSERT_EQ(repeatedTokens.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(repeatedTokens[0], std::string("x"));
    ASSERT_EQ(repeatedTokens[1], std::string("y"));

    int32_t stopAfterFirst = 0;
    ASSERT_FALSE(gl::IntegrationProcessor::forEachRepeatedSpan(tripleAndPair, 6, [&](gl::StrSpan) {
        ++stopAfterFirst;
        return false;
    }));
    ASSERT_EQ(stopAfterFirst, 1);

    // 4. CanonicalTemplateMatcher::templatePresentAtScopeOrMain: miss, main visible at child & unregistered, child only at child.
    ASSERT_FALSE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(P_exp22[1,2])"), gl::StrSpan(subScope)));
    mb.integrationPrepared.mint(gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(P_exp22[1,2])", "main"));
    ASSERT_TRUE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(P_exp22[1,2])"), gl::StrSpan(subScope)));
    ASSERT_TRUE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(P_exp22[1,2])"), sp("unregistered_scope_exp22")));
    mb.integrationPrepared.mint(gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Q_exp22[3,4])", subScope));
    ASSERT_TRUE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(Q_exp22[3,4])"), gl::StrSpan(subScope)));
    ASSERT_FALSE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(Q_exp22[3,4])"), sp("main")));
    // Canonical equivalence at child pairScope matches a "main"-minted template via target forwarding.
    mb.integrationPrepared.mint(gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(R_exp22[alpha_exp22])", "main"));
    ASSERT_TRUE(ea.canonicalTemplates.templatePresentAtScopeOrMain(
        mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
        sp("(R_exp22[beta_exp22])"), gl::StrSpan(pairScopeStr)));

    // 5. CanonicalTemplateMatcher::shapePrefixSpan, knownStatementShapeLabel, anyKnownStatementOfShapeAtOrAbove.
    ASSERT_TRUE(gl::equalSpans(gl::CanonicalTemplateMatcher::shapePrefixSpan(sp("(in2[12,13,3])")), sp("(in2")));
    ASSERT_TRUE(gl::equalSpans(gl::CanonicalTemplateMatcher::shapePrefixSpan(sp("bare_atom")), sp("bare_atom")));
    ASSERT_EQ(ea.canonicalTemplates.knownStatementShapeLabel(mb, sp("(in9_exp22[1,2])")), 0);
    const gl::NameId kMainStmt = mb.nameMap.encode("(in9_exp22[1,2])");
    const gl::NameId kSubStmt = mb.nameMap.encode("(in9_exp22[3,4])");
    const gl::NameId kSiblingStmt = mb.nameMap.encode("(in9_exp22[7,8])");
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(kMainStmt, mainId), false);
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(kSubStmt, subId), false);
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(kSiblingStmt, pairScope), false);
    ASSERT_EQ(ea.canonicalTemplates.knownStatementShapeLabel(mb, sp("(in9_exp22[9,9])"), false), 0);
    const int32_t shapeLabel = ea.canonicalTemplates.knownStatementShapeLabel(mb, sp("(in9_exp22[9,9])"));
    ASSERT_TRUE(shapeLabel > 0);
    ASSERT_EQ(ea.canonicalTemplates.knownStatementShapeLabel(mb, sp("(in9_exp22[5,6])"), false), shapeLabel);

    std::vector<std::string> visitedStmts;
    ASSERT_FALSE(gl::CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(
        mb, shapeLabel, subId, [&](gl::StrSpan stmt) {
            visitedStmts.push_back(stmt.toStdString());
            return false;
        }));
    ASSERT_EQ(visitedStmts.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(visitedStmts[0], std::string("(in9_exp22[1,2])"));
    ASSERT_EQ(visitedStmts[1], std::string("(in9_exp22[3,4])"));

    int32_t earlyVisits = 0;
    ASSERT_TRUE(gl::CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(
        mb, shapeLabel, subId, [&](gl::StrSpan stmt) {
            ++earlyVisits;
            return gl::equalSpans(stmt, sp("(in9_exp22[1,2])"));
        }));
    ASSERT_EQ(earlyVisits, 1);

    // 6. gl::forEachSubproofParkKey: empty store no-op, no-drop keep, mixed-category pop & scope copy.
    int32_t emptyParkVisits = 0;
    gl::forEachSubproofParkKey(mb, gl::ImplicationSubproofs::kJointParkCategory,
        [&](gl::StatementKey, gl::ScratchArena&, gl::ScratchArena&, auto&&) { ++emptyParkVisits; });
    ASSERT_EQ(emptyParkVisits, 0);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope parkArenaScope(genArena);
    const int64_t parkPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(in[12,13])", subScope);
    gl::ArenaIntegrationMap parkInit(&genArena, &mb.valueInterner);
    gl::WorkInstruction wiJoint(&genArena);
    const int32_t mJoint = wiJoint.elemMark();
    wiJoint.addElement(sp("(in[u_1,u_2])"));
    wiJoint.commitEntity(sp(gl::ImplicationSubproofs::kJointParkCategory), sp("(in[u_1,u_2])"), sp(""), 2, mJoint);
    wiJoint.setMarkedGoal(sp("(goal_exp22[12])"));
    wiJoint.setGoal(sp("(goal_exp22[12])"));
    gl::WorkInstruction wiKeep(&genArena);
    const int32_t mKeep = wiKeep.elemMark();
    wiKeep.addElement(sp("(in[u_3,u_4])"));
    wiKeep.commitEntity(sp("keep_exp22"), sp("(in[u_3,u_4])"), sp(""), 2, mKeep);
    wiKeep.setMarkedGoal(sp("(goal_exp22[12])"));
    wiKeep.setGoal(sp("(goal_exp22[12])"));
    parkInit.findOrEmplaceWork(wiJoint, mb.valueInterner);
    parkInit.findOrEmplaceWork(wiKeep, mb.valueInterner);
    parkInit.writeToCold(mb.overallHashMemory.rejectedMapSubproof, parkPk);

    int32_t noDropVisits = 0;
    gl::forEachSubproofParkKey(mb, gl::ImplicationSubproofs::kJointParkCategory,
        [&](gl::StatementKey, gl::ScratchArena&, gl::ScratchArena&, auto&& rewriteCategory) {
            ++noDropVisits;
            gl::ScratchString unusedScope;
            ASSERT_FALSE(rewriteCategory([](const gl::WorkInstruction&) { return true; }, unusedScope));
        });
    ASSERT_EQ(noDropVisits, 1);

    std::string copiedScope;
    gl::forEachSubproofParkKey(mb, gl::ImplicationSubproofs::kJointParkCategory,
        [&](gl::StatementKey key, gl::ScratchArena&, gl::ScratchArena&, auto&& rewriteCategory) {
            ASSERT_EQ(key.validity, subId);
            gl::ScratchString outScope;
            ASSERT_TRUE(rewriteCategory([](const gl::WorkInstruction&) { return false; }, outScope));
            copiedScope = outScope.toStdString();
        });
    ASSERT_EQ(copiedScope, subScope);
    const gl::IntegrationEntryMap remainingParks = gl::admissionIntegrationRecordsAt(
        mb.overallHashMemory.rejectedMapSubproof, parkPk, mb.valueInterner);
    ASSERT_EQ(remainingParks.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(gl::equalSpans(
        mb.valueInterner.decodeView(remainingParks.begin()->first.data.front().category),
        sp("keep_exp22")));
}

TEST(admission_reshuffle, exp24_leaf_helpers_builder_and_demand_built_contract) {
    auto sp = [](const char* s) { return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s))); };

    // 1. Leaf span helpers in witness_names.hpp.
    ASSERT_TRUE(gl::equalSpans(gl::stripUPrefixSpan(sp("u_alpha")), sp("alpha")));
    ASSERT_TRUE(gl::equalSpans(gl::stripUPrefixSpan(sp("beta")), sp("beta")));
    ASSERT_TRUE(gl::equalSpans(gl::stripUPrefixSpan(sp("u_")), sp("")));
    ASSERT_TRUE(gl::isDecimalSpan(sp("0")));
    ASSERT_TRUE(gl::isDecimalSpan(sp("42")));
    ASSERT_FALSE(gl::isDecimalSpan(sp("")));
    ASSERT_FALSE(gl::isDecimalSpan(sp("4a")));

    const gl::StrSpan hay[3] = { sp("x"), sp("y"), sp("z") };
    ASSERT_FALSE(gl::spanListContains(nullptr, 0, sp("x")));
    ASSERT_TRUE(gl::spanListContains(hay, 3, sp("y")));
    ASSERT_FALSE(gl::spanListContains(hay, 3, sp("w")));

    const gl::StrReplacement pairs[2] = { { sp("k1"), sp("v1") }, { sp("k2"), sp("v2") } };
    ASSERT_FALSE(gl::replacementPairsContainKey(nullptr, 0, sp("k1")));
    ASSERT_TRUE(gl::replacementPairsContainKey(pairs, 2, sp("k2")));
    ASSERT_FALSE(gl::replacementPairsContainKey(pairs, 2, sp("k3")));

    gl::StrSpan dupArr[5] = { sp("b"), sp("a"), sp("b"), sp("c"), sp("a") };
    ASSERT_EQ(gl::sortUniqueSpans(dupArr, 5), 3);
    ASSERT_EQ(dupArr[0].toStdString(), std::string("a"));
    ASSERT_EQ(dupArr[1].toStdString(), std::string("b"));
    ASSERT_EQ(dupArr[2].toStdString(), std::string("c"));
    ASSERT_EQ(gl::sortUniqueSpans(nullptr, 0), 0);

    gl::StrSpan sortedSp[4];
    int32_t sortedSpN = 0;
    gl::insertSortedUniqueSpan(sortedSp, sortedSpN, 4, sp("c"), "cap");
    gl::insertSortedUniqueSpan(sortedSp, sortedSpN, 4, sp("a"), "cap");
    gl::insertSortedUniqueSpan(sortedSp, sortedSpN, 4, sp("c"), "cap");
    gl::insertSortedUniqueSpan(sortedSp, sortedSpN, 4, sp("b"), "cap");
    ASSERT_EQ(sortedSpN, 3);
    ASSERT_TRUE(gl::sortedSpansContain(sortedSp, sortedSpN, sp("b")));
    ASSERT_FALSE(gl::sortedSpansContain(sortedSp, sortedSpN, sp("d")));

    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope scope(strings);
    ASSERT_EQ(gl::workerScratchSlot(4), 3u);
    ASSERT_TRUE(gl::equalSpans(gl::CanonicalTemplateMatcher::shapePrefixSpan(sp("op[1,2]")), sp("op")));
    ASSERT_TRUE(gl::equalSpans(gl::CanonicalTemplateMatcher::shapePrefixSpan(sp("bare")), sp("bare")));
    ASSERT_TRUE(gl::StrSpan(gl::concatScratch(strings, { sp("") })).empty());
    const gl::StrSpan catParts[3] = { sp("ab"), sp(""), sp("cde") };
    ASSERT_EQ(gl::StrSpan(gl::concatScratch(strings, catParts, 3)).toStdString(), std::string("abcde"));
    ASSERT_EQ(gl::StrSpan(gl::uPrefixScratch(strings, sp("foo"))).toStdString(), std::string("u_foo"));
    ASSERT_TRUE(gl::StrSpan(gl::buildAtomWithArgsScratch(strings, sp(""), nullptr, 0, sp(""))).empty());
    const gl::StrSpan singleArg[1] = { sp("x") };
    const gl::StrSpan singlePref[1] = { sp("u_") };
    ASSERT_EQ(gl::StrSpan(gl::buildAtomWithArgsScratch(strings, sp("(f["), singleArg, 1, sp("])"), singlePref)).toStdString(),
              std::string("(f[u_x])"));
    const gl::StrSpan atomArgs[2] = { sp("pi_lev_0_1"), sp("pi_lev_0_2") };
    ASSERT_EQ(gl::StrSpan(gl::buildAtomWithArgsScratch(strings, sp("!(>["), atomArgs, 2, sp("]"))).toStdString(),
              std::string("!(>[pi_lev_0_1,pi_lev_0_2]"));

    // 2. DemandBuiltRule::clearTemplates, appendTrigger, appendWitness, populate(..., resetTemplates=false), bindDemandBuiltEntityArgs, groundOrParameters, demandBuiltStrongCopy.
    gl::DemandBuiltRule dbr;
    ASSERT_TRUE(dbr.appendTrigger(sp("(p[1])"), gl::DemandBuiltTrigger::CaseDemand, true, true));
    ASSERT_TRUE(dbr.appendTrigger(sp("(p[1])"), gl::DemandBuiltTrigger::CaseDemand, true, true));
    ASSERT_EQ(dbr.triggerCount, 1);
    ASSERT_TRUE(dbr.appendTrigger(sp("(p[1])"), gl::DemandBuiltTrigger::CaseDemand, false, true));
    ASSERT_EQ(dbr.triggerCount, 2);
    ASSERT_TRUE(dbr.appendTrigger(sp("(p[1])"), gl::DemandBuiltTrigger::Goal, true, true));
    ASSERT_EQ(dbr.triggerCount, 3);
    dbr.appendWitness(sp("(w[1,marker])"));
    ASSERT_EQ(dbr.witnessCount, 1);
    ASSERT_EQ(dbr.witnessSpan(0).toStdString(), std::string("(w[1,marker])"));

    const std::string huge(gl::kDemandBuiltTriggerTextCap, 'z');
    ASSERT_FALSE(dbr.appendTrigger(gl::StrSpan(huge), gl::DemandBuiltTrigger::CaseDemand, false, false));
    gl::DemandBuiltRule capRule;
    for (int32_t k = 0; k < gl::kDemandBuiltTriggerCap; ++k)
        ASSERT_TRUE(capRule.appendTrigger(sp("a"), gl::DemandBuiltTrigger::CaseDemand, false, false));
    ASSERT_FALSE(capRule.appendTrigger(sp("a"), gl::DemandBuiltTrigger::CaseDemand, false, false));

    gl::ParsedImplicationChain<gl::kDemandBuiltPremiseCap, gl::kDemandBuiltBoundCap> chain;
    ASSERT_TRUE(chain.parse(sp("(>[x](p[x])(q[x]))")));
    gl::populateDemandBuiltRuleCommon(chain, sp("(q[x])"), gl::DemandBuiltKind::OrHead, nullptr, nullptr, dbr, false);
    ASSERT_EQ(dbr.triggerCount, 3);
    ASSERT_EQ(dbr.witnessCount, 1);
    dbr.clearTemplates();
    ASSERT_EQ(dbr.triggerCount, 0);
    ASSERT_EQ(dbr.triggersLength, 0);
    ASSERT_EQ(dbr.witnessCount, 0);
    ASSERT_EQ(dbr.witnessLength, 0);

    static constexpr char kLeSig[] = "(f[u_1,u_2])";
    gl::StaticLogicalEntity le;
    le.signature = gl::StrSpan(kLeSig, static_cast<int32_t>(sizeof(kLeSig) - 1));
    gl::StrSpan entParams[gl::ExecutionParameters::MAX_ARITY];
    gl::StrSpan entArgs[gl::ExecutionParameters::MAX_ARITY];
    int32_t entParamN = 0;
    ASSERT_TRUE(gl::bindDemandBuiltEntityArgs(le, sp("(f[a,b])"), entParams, entArgs, entParamN));
    ASSERT_EQ(entParamN, 2);
    ASSERT_EQ(entArgs[1].toStdString(), std::string("b"));
    ASSERT_FALSE(gl::bindDemandBuiltEntityArgs(le, sp("(f[a])"), entParams, entArgs, entParamN));

    char groundBuf[64];
    const int32_t groundLen = gl::groundOrParameters(sp("(rel[u_2,u_1,u_foo,u_])"), sp("(or2[A,B])"), groundBuf, static_cast<int32_t>(sizeof(groundBuf)));
    ASSERT_EQ(std::string(groundBuf, groundLen), std::string("(rel[B,A,u_foo,u_])"));

    gl::ParsedImplicationChain<gl::kDemandBuiltPremiseCap, gl::kDemandBuiltBoundCap> strongChain;
    ASSERT_TRUE(strongChain.parse(sp("(>[1,3](in[1,S])(p[1,3]))")));
    gl::DemandBuiltRule strongRule;
    gl::populateDemandBuiltRuleCommon(strongChain, sp("(p[1,3])"), gl::DemandBuiltKind::OrHead, nullptr, nullptr, strongRule);
    char strongBuf[128];
    const int32_t strongLen = gl::demandBuiltStrongCopy(strongRule, 0, sp("3"), strongBuf, static_cast<int32_t>(sizeof(strongBuf)));
    ASSERT_EQ(std::string(strongBuf, strongLen), std::string("(>[4](in[u_3,S])(p[u_3,4]))"));

    // 3. IntegrationInstructionBuilder helpers & analyzeDemandBuiltRule on FTA definitions.
    gl::tests::ProverFixture fx("FTA");
    const gl::StrSpan prem[1] = { sp("(in[u_x,u_S])") };
    const gl::ScratchString collapsed = gl::tests::IntegrationInstructionFixture::reconstructImplicationForIntegrationScratch(
        fx.integrationBuilder, strings, prem, 1, sp("(p[u_x])"));
    ASSERT_EQ(gl::StrSpan(collapsed).toStdString(), std::string("(>[](in[u_x,u_S])(p[u_x]))"));

    const gl::StrSpan piPrem[1] = { sp("(in[pi_lev_1_0,u_S])") };
    const gl::ScratchString keptPi = gl::tests::IntegrationInstructionFixture::reconstructImplicationForIntegrationScratch(
        fx.integrationBuilder, strings, piPrem, 1, sp("(p[pi_lev_1_0])"));
    ASSERT_EQ(gl::StrSpan(keptPi).toStdString(), std::string("(>[pi_lev_1_0](in[pi_lev_1_0,u_S])(p[pi_lev_1_0]))"));

    const gl::StrSpan noPrem[1] = { sp("(in[1,2])") };
    const gl::ScratchString emptyBinder = gl::tests::IntegrationInstructionFixture::reconstructImplicationForIntegrationScratch(
        fx.integrationBuilder, strings, noPrem, 1, sp("(p[1,2])"));
    ASSERT_EQ(gl::StrSpan(emptyBinder).toStdString(), std::string("(>[](in[1,2])(p[1,2]))"));

    gl::StrSpan unchOut[gl::ExecutionParameters::MAX_KEY_SLOTS];
    const gl::StrSpan unchPrem[1] = { sp("(q[u_z,u_a])") };
    ASSERT_EQ(fx.integrationBuilder.collectUnchangeables(sp("(h[u_b,u_a])"), unchPrem, 1, unchOut, gl::ExecutionParameters::MAX_KEY_SLOTS), 3);
    ASSERT_EQ(unchOut[0].toStdString(), std::string("a"));
    ASSERT_EQ(unchOut[1].toStdString(), std::string("b"));
    ASSERT_EQ(unchOut[2].toStdString(), std::string("z"));

    const gl::LogicalEntity* bez1 = fx.definitions.compiledEntity(sp("bez1"));
    ASSERT_TRUE(bez1 != nullptr && bez1->integrationImplications.size() > 5u);
    {
        gl::Memory mbLev;
        mbLev.level = 3;
        gl::StrSpan expPrems[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        gl::StrSpan expHead;
        const int32_t premN3 = fx.integrationBuilder.expandIntegrationCompactScratch(strings,
            gl::StrSpan(bez1->integrationImplications[5].compact), mbLev, expPrems,
            gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, expHead);
        ASSERT_TRUE(premN3 > 0);
        bool sawLev3 = false;
        for (int32_t p = 0; p < premN3 && !sawLev3; ++p)
            sawLev3 = gl::containsSpan(expPrems[p], sp("pi_lev_3_"));
        ASSERT_TRUE(sawLev3);

        mbLev.level = -1;
        const int32_t premNeg = fx.integrationBuilder.expandIntegrationCompactScratch(strings,
            gl::StrSpan(bez1->integrationImplications[5].compact), mbLev, expPrems,
            gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, expHead);
        ASSERT_EQ(premNeg, premN3);
        bool sawNeg = false;
        for (int32_t p = 0; p < premNeg && !sawNeg; ++p)
            sawNeg = gl::containsSpan(expPrems[p], sp("pi_lev__"));
        ASSERT_TRUE(sawNeg);
    }
    const gl::StrSpan anchorArgs[1] = { sp("A") };
    gl::DemandBuiltRule rejectedDbr;
    ASSERT_FALSE(gl::analyzeDemandBuiltRule(sp("(>[1](Anchor[1])(not_an_entity[1]))"),
        sp("(c[A])"), fx.definitions, sp("Anchor"), anchorArgs, 1, rejectedDbr));

    const gl::StrSpan exChain[2] = { sp("(op[1,pi_lev_0_3])"), sp("(eq[pi_lev_0_3,2])") };
    bool hasPi = false;
    const gl::ScratchString expandedEx = fx.integrationBuilder.expandSignatureForIntegrationScratch(
        strings, sp("existence"), exChain, 2, sp("(h[1,2])"), &hasPi);
    ASSERT_TRUE(hasPi);
    ASSERT_TRUE(gl::startsWithSpan(gl::StrSpan(expandedEx), "!(>[pi_lev_0_3]", 15));
}

TEST(admission_reshuffle, exp25_replay_and_contradiction_helpers_contract) {
    const auto sp = [](const char* s) { return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s))); };

    // 1. gl::allocScratchArray<T>: zero-count base pointer, alignment, and optional zero-fill.
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope genFrame(gen);
    int64_t* emptyArr = gl::allocScratchArray<int64_t>(gen, 0, true);
    ASSERT_TRUE(emptyArr != nullptr);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(emptyArr) % alignof(int64_t), static_cast<std::uintptr_t>(0));
    int32_t* uninitArr = gl::allocScratchArray<int32_t>(gen, 3);
    ASSERT_TRUE(uninitArr != nullptr);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(uninitArr) % alignof(int32_t), static_cast<std::uintptr_t>(0));
    int64_t* zeroArr = gl::allocScratchArray<int64_t>(gen, 4, true);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(zeroArr) % alignof(int64_t), static_cast<std::uintptr_t>(0));
    for (int32_t i = 0; i < 4; ++i) ASSERT_EQ(zeroArr[i], int64_t{0});

    // 2. gl::sortTemplateKeysDecoded: empty, single-element, template+scope tie-break, and statements=true.
    gl::tests::ProverFixture fx("FTA");
    gl::Memory& m = fx.body;
    const gl::NameId scopeA = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("branch_a"));
    const gl::NameId scopeB = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("branch_b"));
    const gl::NameId tBeta = m.templateInterner.encode(sp("(p[2,marker])"));
    const gl::NameId tAlpha = m.templateInterner.encode(sp("(p[1,marker])"));
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> unsorted(&gen, &dirty);
    gl::PagedVector<int64_t> ordered(&gen, &dirty);
    gl::sortTemplateKeysDecoded(m, gen, unsorted, ordered);
    ASSERT_EQ(ordered.size(), 0);

    const int64_t kBeta = gl::packStatementKey(tBeta, scopeA);
    unsorted.push_back(kBeta);
    gl::sortTemplateKeysDecoded(m, gen, unsorted, ordered);
    ASSERT_EQ(ordered.size(), 1);
    ASSERT_EQ(ordered[0], kBeta);

    ordered.clear();
    const int64_t kAlphaB = gl::packStatementKey(tAlpha, scopeB);
    const int64_t kAlphaA = gl::packStatementKey(tAlpha, scopeA);
    unsorted.push_back(kAlphaB);
    unsorted.push_back(kAlphaA);
    gl::sortTemplateKeysDecoded(m, gen, unsorted, ordered);
    ASSERT_EQ(ordered.size(), 3);
    ASSERT_EQ(ordered[0], kAlphaA);
    ASSERT_EQ(ordered[1], kAlphaB);
    ASSERT_EQ(ordered[2], kBeta);

    gl::PagedVector<int64_t> stmtOrdered(&gen, &dirty);
    const gl::NameId sZ = m.nameMap.encode(sp("(q[z])"));
    const gl::NameId sA = m.nameMap.encode(sp("(q[a])"));
    const int64_t stmtKeys[2] = { gl::packStatementKey(sZ, scopeA), gl::packStatementKey(sA, scopeB) };
    gl::sortTemplateKeysDecoded(m, gen, 2, [&](int32_t i) { return stmtKeys[i]; }, stmtOrdered, true);
    ASSERT_EQ(stmtOrdered.size(), 2);
    ASSERT_EQ(stmtOrdered[0], stmtKeys[1]);
    ASSERT_EQ(stmtOrdered[1], stmtKeys[0]);

    // 3. RejectedSourceReplay helpers: activeReplayMail, maxOriginsCap, selectRejectedMap, forEachSortedWake,
    //    deferred wakes, and non-empty descendant/wildcard integration-park wakes (3-arg and 4-arg overloads).
    gl::ScratchArena& strings = gl::workerStringScratch();
    ASSERT_EQ(&gl::tests::RejectedSourceReplayFixture::activeReplayMail(m), &m.sameIterationInternalMail);
    m.replayMailDuringAbsorb = &m.nextIterationInternalMail;
    ASSERT_EQ(&gl::tests::RejectedSourceReplayFixture::activeReplayMail(m), &m.nextIterationInternalMail);
    m.replayMailDuringAbsorb = nullptr;

    ASSERT_EQ(gl::tests::RejectedSourceReplayFixture::maxOriginsCap(fx.rejectedSourceReplay),
              fx.parameters.max_origin_per_expr);
    fx.parameters.compressor_mode = true;
    ASSERT_EQ(gl::tests::RejectedSourceReplayFixture::maxOriginsCap(fx.rejectedSourceReplay),
              fx.parameters.compressor_max_origins_per_expr);
    fx.parameters.compressor_mode = false;

    ASSERT_EQ(&gl::tests::RejectedSourceReplayFixture::selectRejectedMap<false>(m), &m.overallHashMemory.rejectedMap);
    ASSERT_EQ(&gl::tests::RejectedSourceReplayFixture::selectRejectedMap<true>(m),
              &m.overallHashMemory.rejectedMapIntegration);

    int32_t zeroVisits = 0;
    gl::tests::RejectedSourceReplayFixture::forEachSortedWake(m, gen, strings, 0,
        [&](int32_t) { return sp(""); }, [&](int32_t) { return gl::NameId{0}; },
        [&](int32_t, gl::StrSpan, gl::StrSpan) { ++zeroVisits; });
    ASSERT_EQ(zeroVisits, 0);

    const gl::StrSpan wakeTexts[3] = { sp("(p[u_2,marker])"), sp("(p[u_1,marker])"), sp("(p[u_1,marker])") };
    const gl::NameId wakeScopes[3] = { scopeA, scopeB, scopeA };
    std::vector<std::pair<std::string, std::string>> visitedWakes;
    gl::tests::RejectedSourceReplayFixture::forEachSortedWake(m, gen, strings, 3,
        [&](int32_t i) { return wakeTexts[i]; }, [&](int32_t i) { return wakeScopes[i]; },
        [&](int32_t, gl::StrSpan text, gl::StrSpan scope) {
            visitedWakes.emplace_back(text.toStdString(), scope.toStdString());
        }, true);
    const std::string expectedScopeA = m.nameMap.decode(scopeA);
    const std::string expectedScopeB = m.nameMap.decode(scopeB);
    ASSERT_TRUE(expectedScopeA < expectedScopeB);
    ASSERT_EQ(visitedWakes.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(visitedWakes[0].first, std::string("(p[1,marker])"));
    ASSERT_EQ(visitedWakes[0].second, expectedScopeA);
    ASSERT_EQ(visitedWakes[1].first, std::string("(p[1,marker])"));
    ASSERT_EQ(visitedWakes[1].second, expectedScopeB);
    ASSERT_EQ(visitedWakes[2].first, std::string("(p[2,marker])"));
    ASSERT_EQ(visitedWakes[2].second, expectedScopeA);

    m.lbMemory.canonicalUses.deferWakes = true;
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::queueCanonicalWake(
        fx.rejectedSourceReplay, m, sp("(p[1,marker])"), sp("main"), 1));
    ASSERT_EQ(m.lbMemory.canonicalUses.wakeKinds.count(), 1);
    fx.rejectedSourceReplay.drainCanonicalWakes(m);
    ASSERT_FALSE(m.lbMemory.canonicalUses.deferWakes);
    ASSERT_EQ(m.lbMemory.canonicalUses.wakeKinds.count(), 0);

    gl::PagedVector<int64_t> emptyParks(&gen, &dirty);
    fx.rejectedSourceReplay.wakeDescendantIntegrationParks(m, sp("(p[1,marker])"), sp("main"));
    fx.rejectedSourceReplay.wakeDescendantIntegrationParks(m, sp("(p[1,marker])"), sp("main"), emptyParks);
    fx.rejectedSourceReplay.wakeWildcardIntegrationParks(m, sp("(p[1,marker])"), sp("main"));
    fx.rejectedSourceReplay.wakeWildcardIntegrationParks(m, sp("(p[1,marker])"), sp("main"), emptyParks);

    const gl::NameId catcherScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("is_(in3[marker1,marker2,u_9,u_5])_int_1_int_2"));
    const gl::NameId servedScope = m.nameMap.encodePush(catcherScope, sp("ordis_(or1[5,6])_((in[5,6]))"));
    const std::string servedSpelling = m.nameMap.decode(servedScope);
    const std::string branchASpelling = m.nameMap.decode(scopeA);
    const int lvZero[1] = { 0 };
    fx.rejectedSources.updateRejectedMapIntegration(
        sp("(p[1,marker])"), sp("(e[1])"), 0, 1, lvZero, 1, m.overallHashMemory, m, gl::StrSpan(servedSpelling));
    fx.rejectedSources.updateRejectedMapIntegration(
        sp("(q[9,marker])"), sp("(e[9])"), 0, 1, lvZero, 1, m.overallHashMemory, m, gl::StrSpan(servedSpelling));
    fx.rejectedSources.updateRejectedMapIntegration(
        sp("(p[2,marker])"), sp("(e[2])"), 0, 1, lvZero, 1, m.overallHashMemory, m, sp("main"));

    m.lbMemory.canonicalUses.deferWakes = true;
    const int64_t expectedServedWake = gl::packStatementKey(m.templateInterner.encode(sp("(p[1,marker])")), servedScope);
    const int64_t wrongPredWake = gl::packStatementKey(m.templateInterner.encode(sp("(q[9,marker])")), servedScope);
    fx.rejectedSourceReplay.wakeDescendantIntegrationParks(m, sp("(p[99,marker])"), sp("main"));
    ASSERT_TRUE(m.lbMemory.canonicalUses.wakeKinds.find(expectedServedWake) != nullptr);
    ASSERT_TRUE(m.lbMemory.canonicalUses.wakeKinds.find(wrongPredWake) == nullptr);
    m.lbMemory.canonicalUses.wakeKinds.resetToFresh();

    gl::PagedVector<int64_t> preServed(&gen, &dirty);
    preServed.push_back(expectedServedWake);
    fx.rejectedSourceReplay.wakeDescendantIntegrationParks(m, sp("(p[99,marker])"), sp("main"), preServed);
    ASSERT_TRUE(m.lbMemory.canonicalUses.wakeKinds.find(expectedServedWake) != nullptr);
    m.lbMemory.canonicalUses.wakeKinds.resetToFresh();

    const gl::NameId mainP2 = m.templateInterner.encode(sp("(p[2,marker])"));
    const int64_t mainP2Key = gl::packStatementKey(mainP2, gl::NameMap::MAIN_ID);
    const int64_t expectedWildcardWake = gl::packStatementKey(mainP2, scopeA);
    fx.rejectedSourceReplay.wakeWildcardIntegrationParks(m, sp("(p[pi_,marker])"), gl::StrSpan(branchASpelling));
    ASSERT_TRUE(m.lbMemory.canonicalUses.wakeKinds.find(expectedWildcardWake) != nullptr);
    m.lbMemory.canonicalUses.wakeKinds.resetToFresh();

    gl::PagedVector<int64_t> preVisible(&gen, &dirty);
    preVisible.push_back(mainP2Key);
    fx.rejectedSourceReplay.wakeWildcardIntegrationParks(m, sp("(p[pi_,marker])"), gl::StrSpan(branchASpelling), preVisible);
    ASSERT_TRUE(m.lbMemory.canonicalUses.wakeKinds.find(expectedWildcardWake) != nullptr);
    m.lbMemory.canonicalUses.wakeKinds.resetToFresh();
    m.lbMemory.canonicalUses.deferWakes = false;

    // 4. ContradictionDemand: drain with duplicate-argument compound prepares the sorted-unique unchangeables key.
    m.level = 1;
    m.startInt = 0;
    m.startIntPi = 0;
    gl::ImplicationSubproofs::stageContradictionDemand(m, sp("(minimum[1,4,1,9])"), scopeA);
    m.lbMemory.contradictionScopes.insert(static_cast<int64_t>(scopeA), 0);
    fx.contradictionDemand.drainContradictionDemands(m);
    ASSERT_EQ(m.pendingContradictionDemands.size(), 0);
    ASSERT_TRUE(m.integrationPreparedMarker.count() > 0);
    gl::StrSpan contraArgs[4] = { sp("9"), sp("1"), sp("4"), sp("1") };
    ASSERT_EQ(gl::sortUniqueSpans(contraArgs, 4), 3);
    ASSERT_EQ(contraArgs[0].toStdString(), std::string("1"));
    ASSERT_EQ(contraArgs[1].toStdString(), std::string("4"));
    ASSERT_EQ(contraArgs[2].toStdString(), std::string("9"));
    const gl::NameId preparedTemplate = m.templateInterner.lookup(sp("(minimum[1,4,1,9])"));
    ASSERT_NE(preparedTemplate, 0);
    ASSERT_TRUE(m.integrationPreparedMarker.contains(gl::packStatementKey(preparedTemplate, scopeA)));
}

TEST(admission_reshuffle, exp27_mark_arg_exact_arg_and_helpers_contract) {
    auto sp = [](const char* s) { return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s))); };
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();

    // 1. gl::markArgScratch: single/repeated replacement, absent token, boundary safety, and cursor rewind.
    const gl::ArenaOffset sMark = strings.cursor();
    {
        gl::ScratchScope scope(strings);
        ASSERT_EQ(gl::StrSpan(gl::markArgScratch(strings, sp("(P[a,b,a])"), sp("a"))).toStdString(),
            std::string("(P[marker,b,marker])"));
        ASSERT_EQ(gl::StrSpan(gl::markArgScratch(strings, sp("(P[a,ab])"), sp("a"))).toStdString(),
            std::string("(P[marker,ab])"));
        ASSERT_EQ(gl::StrSpan(gl::markArgScratch(strings, sp("(P[x,y])"), sp("z"))).toStdString(),
            std::string("(P[x,y])"));
    }
    ASSERT_EQ(strings.cursor(), sMark);

    // 2. gl::exprHasExactArg: exact match on positive and negated atoms without u_-stripping (unlike namesArgument).
    ASSERT_TRUE(gl::exprHasExactArg(sp("(P[a,b])"), sp("a")));
    ASSERT_TRUE(gl::exprHasExactArg(sp("!(P[u_1,2])"), sp("u_1")));
    ASSERT_FALSE(gl::exprHasExactArg(sp("(P[u_1,2])"), sp("1")));
    ASSERT_FALSE(gl::exprHasExactArg(sp("(P[1,2])"), sp("u_1")));
    ASSERT_FALSE(gl::exprHasExactArg(sp("(P[1,2])"), sp("P")));
    ASSERT_FALSE(gl::exprHasExactArg(sp("(c)"), sp("c")));

    // gl::exprHoldsMarker: a demand text has a marker among its arguments, positive or negated; a name that
    // only contains the word, the predicate's own name and a marker-free expression do not count.
    ASSERT_TRUE(gl::exprHoldsMarker(sp("(P[a,marker])")));
    ASSERT_TRUE(gl::exprHoldsMarker(sp("!(P[marker,b])")));
    ASSERT_TRUE(gl::exprHoldsMarker(sp("(P[marker1,marker2])")));
    ASSERT_TRUE(gl::exprHoldsMarker(sp("(P[a,marker2])")));
    ASSERT_FALSE(gl::exprHoldsMarker(sp("(P[a,b])")));
    ASSERT_FALSE(gl::exprHoldsMarker(sp("(P[a,marker_copy])")));
    ASSERT_FALSE(gl::exprHoldsMarker(sp("(P[u_marker,b])")));
    ASSERT_FALSE(gl::exprHoldsMarker(sp("(marker[a,b])")));
    ASSERT_FALSE(gl::exprHoldsMarker(sp("(c)")));

    // 3. ScopedExistenceIdCache backed by gl::allocScratchArray: inactive versus active lifetime and cleanup.
    gl::Memory mb;
    const gl::ArenaOffset gMark = gen.cursor();
    {
        gl::ScopedExistenceIdCache disabledCache(mb, gen, /*requireUnbound=*/true, /*enable=*/false);
        ASSERT_TRUE(mb.existenceIdCache == nullptr);
        ASSERT_EQ(gen.cursor(), gMark);
    }
    ASSERT_EQ(gen.cursor(), gMark);
    {
        gl::ScopedExistenceIdCache activeCache(mb, gen, /*requireUnbound=*/true, /*enable=*/true);
        ASSERT_TRUE(mb.existenceIdCache != nullptr);
        ASSERT_TRUE(activeCache.cache.keys != nullptr);
        ASSERT_TRUE(activeCache.cache.ids != nullptr);
        ASSERT_EQ(activeCache.cache.keys[0], 0);
        ASSERT_EQ(activeCache.cache.keys[gl::Memory::CanonicalExistenceIdCache::kSlots - 1], 0);
        ASSERT_TRUE(gen.cursor() > gMark);
    }
    ASSERT_TRUE(mb.existenceIdCache == nullptr);
    ASSERT_EQ(gen.cursor(), gMark);

    // 4. IntegrationProcessor::spanSetContains delegates to gl::sortedSpansContain.
    const gl::StrSpan sorted[3] = { sp("1"), sp("4"), sp("9") };
    ASSERT_FALSE(gl::tests::IntegrationProcessorFixture::spanSetContains(sorted, 0, sp("1")));
    ASSERT_TRUE(gl::tests::IntegrationProcessorFixture::spanSetContains(sorted, 1, sp("1")));
    ASSERT_TRUE(gl::tests::IntegrationProcessorFixture::spanSetContains(sorted, 3, sp("4")));
    ASSERT_FALSE(gl::tests::IntegrationProcessorFixture::spanSetContains(sorted, 3, sp("5")));
}

TEST(admission_reshuffle, has_recursion_admission_status_latch_tracks_zero_one_and_clear) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory m;
    ASSERT_FALSE(m.lbMemory.hasRecursionAdmissionStatus);
    drainStatusRecord(ea, m, /*recordFlag=*/false, /*seededStatus=*/0);
    ASSERT_FALSE(m.lbMemory.hasRecursionAdmissionStatus);
    // Statement deposit skips DOOR_ADMISSION_RECURSION when latch is false and
    // admissionMap has no recursion-owned or bit-2 status entries.
    const int levels[] = {0};
    const int32_t beforeCount = m.overallHashMemory.admissionMap.count();
    const int32_t beforeEntries = m.overallHashMemory.admissionMap.inner().blobCount();
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(in2[10,20,3])"), m,
        0, 1, levels, 1, gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
        -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), beforeCount);
    ASSERT_EQ(m.overallHashMemory.admissionMap.inner().blobCount(), beforeEntries);
    ASSERT_FALSE(m.lbMemory.hasRecursionAdmissionStatus);
    ASSERT_EQ(m.lbMemory.admissionStatusCheckedCount, beforeCount);
    ASSERT_EQ(m.lbMemory.admissionStatusCheckedEntries, beforeEntries);

    // Direct new-key status-1 insert is caught by the watermark on next deposit.
    const int64_t newRecPk = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(in2[marker,10,3])", "main");
    auto& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertAdmissionValue(m.overallHashMemory.admissionMap, newRecPk,
        gl::AdmissionMapValue({ m.valueInterner.encode("10"), m.valueInterner.encode("3") },
            {}, 1, 1, /*flag_=*/true, /*inductionHypothesis_=*/false, /*recursionStatus_=*/false),
        m.valueInterner, gArena);
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(in2[10,21,3])"), m,
        0, 1, levels, 1, gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
        -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_TRUE(m.lbMemory.hasRecursionAdmissionStatus);

    m.lbMemory.clearDischargeableContainers();
    ASSERT_FALSE(m.lbMemory.hasRecursionAdmissionStatus);
    ASSERT_EQ(m.lbMemory.admissionStatusCheckedCount, -1);
    ASSERT_EQ(m.lbMemory.admissionStatusCheckedEntries, -1);
    drainStatusRecord(ea, m, /*recordFlag=*/true, /*seededStatus=*/-1);
    ASSERT_TRUE(m.lbMemory.hasRecursionAdmissionStatus);
    m.dischargeStatementContent(gArena);
    ASSERT_FALSE(m.lbMemory.hasRecursionAdmissionStatus);
}

TEST(admission_memory_cluster3a, scratch_atom_walk_and_queue_helpers) {
    using Fixture = gl::tests::AdmissionMemoryFixture;
    gl::tests::ProverFixture ea("Peano");
    gl::Memory mb;
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope strScope(strings);
    gl::ScratchScope genScope(gen);

    // copySpanScratch & copyNameIdScratch
    const std::string sampleText = "(in2[10,20,3])";
    const gl::ScratchString emptyCopy = Fixture::copySpanScratch(strings, gl::StrSpan());
    ASSERT_EQ(gl::StrSpan(emptyCopy).len, 0);
    const gl::ScratchString copied = Fixture::copySpanScratch(strings, gl::StrSpan(sampleText));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(copied), gl::StrSpan(sampleText)));
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::ScratchString mainCopy = Fixture::copyNameIdScratch(mb.nameMap, mainId, strings);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(mainCopy), gl::StrSpan("main", 4)));

    // isPositiveFlatParenAtom
    const std::string flatAtom = "(in[x,1])";
    const std::string nestedParen = "(p[(q[x])])";
    const std::string noCloseBracket = "(in[x,1)";
    const std::string shortAtom = "()";
    ASSERT_TRUE(Fixture::isPositiveFlatParenAtom(gl::StrSpan(flatAtom)));
    ASSERT_FALSE(Fixture::isPositiveFlatParenAtom(gl::StrSpan(nestedParen)));
    ASSERT_FALSE(Fixture::isPositiveFlatParenAtom(gl::StrSpan(noCloseBracket)));
    ASSERT_FALSE(Fixture::isPositiveFlatParenAtom(gl::StrSpan(shortAtom)));

    // findUniqueArgumentPosition (0, 1, 2 occurrences)
    const std::string twoOcc = "(p[x,y,x])";
    const std::string tokX = "x";
    const std::string tokY = "y";
    const std::string tokZ = "z";
    gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    ASSERT_EQ(Fixture::findUniqueArgumentPosition(gl::StrSpan(twoOcc), gl::StrSpan(tokY), args, argN), 1);
    ASSERT_EQ(argN, 3);
    ASSERT_EQ(Fixture::findUniqueArgumentPosition(gl::StrSpan(twoOcc), gl::StrSpan(tokX), args, argN), -1);
    ASSERT_EQ(Fixture::findUniqueArgumentPosition(gl::StrSpan(twoOcc), gl::StrSpan(tokZ), args, argN), -1);

    // allArgumentsInSpanList (empty allowed, all-in, mixed)
    const gl::StrSpan allowed[2] = { gl::StrSpan(tokX), gl::StrSpan(tokY) };
    const gl::StrSpan allIn[2] = { gl::StrSpan(tokY), gl::StrSpan(tokX) };
    const gl::StrSpan mixed[2] = { gl::StrSpan(tokX), gl::StrSpan(tokZ) };
    ASSERT_FALSE(Fixture::allArgumentsInSpanList(allIn, 2, allowed, 0));
    ASSERT_TRUE(Fixture::allArgumentsInSpanList(allIn, 2, allowed, 2));
    ASSERT_FALSE(Fixture::allArgumentsInSpanList(mixed, 2, allowed, 2));

    // isAdmissionLabelOrPlaceholder
    const std::string m0 = "marker";
    const std::string m1 = "marker1";
    const std::string m2 = "marker2";
    const std::string pi = "pi_7";
    ASSERT_TRUE(Fixture::isAdmissionLabelOrPlaceholder(gl::StrSpan(m0)));
    ASSERT_TRUE(Fixture::isAdmissionLabelOrPlaceholder(gl::StrSpan(m1)));
    ASSERT_TRUE(Fixture::isAdmissionLabelOrPlaceholder(gl::StrSpan(m2)));
    ASSERT_TRUE(Fixture::isAdmissionLabelOrPlaceholder(gl::StrSpan(pi)));
    ASSERT_FALSE(Fixture::isAdmissionLabelOrPlaceholder(gl::StrSpan(tokX)));

    // chooseFreeSmallDigit (empty, partial, full)
    const std::string d1 = "1", d2 = "2", d3 = "3", d4 = "4";
    const gl::StrSpan firstTwo[2] = { gl::StrSpan(d1), gl::StrSpan(d2) };
    const gl::StrSpan allFour[4] = { gl::StrSpan(d1), gl::StrSpan(d2), gl::StrSpan(d3), gl::StrSpan(d4) };
    ASSERT_TRUE(gl::equalSpans(Fixture::chooseFreeSmallDigit(nullptr, 0), gl::StrSpan(d1)));
    ASSERT_TRUE(gl::equalSpans(Fixture::chooseFreeSmallDigit(firstTwo, 2), gl::StrSpan(d3)));
    ASSERT_TRUE(Fixture::chooseFreeSmallDigit(allFour, 4).empty());

    // walkInstructionAndSubtree (nested and, walked, skipA before descent, early stop, nullptr walked)
    const std::string rootSig = "(root[u_1])";
    const std::string subSig = "(andSub[u_1])";
    const std::string leafA = "(leafA[u_1])";
    const std::string leafB = "(leafB[u_1])";
    const std::string leafC = "(leafC[u_1])";
    gl::WorkInstruction wi(&gen);
    const int32_t e0 = wi.elemMark();
    wi.addElement(gl::StrSpan(subSig));
    wi.addElement(gl::StrSpan(leafA));
    wi.commitEntity(gl::StrSpan("existence", 9), gl::StrSpan(rootSig), gl::StrSpan(), 1, e0);
    const int32_t e1 = wi.elemMark();
    wi.addElement(gl::StrSpan(leafB));
    wi.addElement(gl::StrSpan(leafC));
    wi.commitEntity(gl::StrSpan("and", 3), gl::StrSpan(subSig), gl::StrSpan(), 1, e1);
    bool walked[gl::ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    int32_t seenCount = 0;
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, true, false>(wi, 0, walked, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan) { ++seenCount; return false; })));
    ASSERT_EQ(seenCount, 3);
    // Skipping subSig via skipA or skipB prevents descent into leafB and leafC.
    bool walkedSkip[gl::ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    int32_t skipCount = 0;
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, true, true>(wi, 0, walkedSkip, 0, gl::StrSpan(subSig), gl::StrSpan(),
        [&](gl::StrSpan) { ++skipCount; return false; })));
    ASSERT_EQ(skipCount, 1);
    bool walkedSkipB[gl::ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    int32_t skipBCount = 0;
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, true, true>(wi, 0, walkedSkipB, 0, gl::StrSpan(), gl::StrSpan(subSig),
        [&](gl::StrSpan) { ++skipBCount; return false; })));
    ASSERT_EQ(skipBCount, 1);
    // Shared DAG child deduplication when HasWalked=true versus duplicate visit when HasWalked=false.
    gl::WorkInstruction wiDag(&gen);
    const int32_t dagMark0 = wiDag.elemMark();
    wiDag.addElement(gl::StrSpan(subSig));
    wiDag.addElement(gl::StrSpan(subSig));
    wiDag.addElement(gl::StrSpan(leafA));
    wiDag.commitEntity(gl::StrSpan("existence", 9), gl::StrSpan(rootSig), gl::StrSpan(), 1, dagMark0);
    const int32_t dagMark1 = wiDag.elemMark();
    wiDag.addElement(gl::StrSpan(leafB));
    wiDag.commitEntity(gl::StrSpan("and", 3), gl::StrSpan(subSig), gl::StrSpan(), 1, dagMark1);
    bool walkedDag[gl::ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    int32_t dagWalkedCount = 0;
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, true, false>(wiDag, 0, walkedDag, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan) { ++dagWalkedCount; return false; })));
    ASSERT_EQ(dagWalkedCount, 2);
    int32_t dagUnwalkedCount = 0;
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, false, false>(wiDag, 0, nullptr, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan) { ++dagUnwalkedCount; return false; })));
    ASSERT_EQ(dagUnwalkedCount, 3);
    // HasWalked=false + early stop on leafB returns true.
    ASSERT_TRUE((Fixture::walkInstructionAndSubtree<false, false, false>(wi, 0, nullptr, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan element) { return gl::equalSpans(element, gl::StrSpan(leafB)); })));
    // VisitAndNodes=true matches nested "and" signatures ahead of descent (instructionEntityNames contract).
    ASSERT_TRUE((Fixture::walkInstructionAndSubtree<true, false, false>(wi, 0, nullptr, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan element) { return gl::equalSpans(element, gl::StrSpan(subSig)); })));
    ASSERT_FALSE((Fixture::walkInstructionAndSubtree<false, false, false>(wi, 0, nullptr, 0, gl::StrSpan(), gl::StrSpan(),
        [&](gl::StrSpan element) { return gl::equalSpans(element, gl::StrSpan(subSig)); })));
    ASSERT_TRUE(gl::AdmissionMemory::instructionEntityNames(wi, 0, gl::StrSpan(subSig)));
    ASSERT_TRUE(gl::AdmissionMemory::instructionEntityNames(wi, 0, gl::StrSpan(leafC)));
    ASSERT_FALSE(gl::AdmissionMemory::instructionEntityNames(wi, 0, gl::StrSpan("(missing[u_1])", 14)));
}

TEST(admission_memory_cluster3a, demand_gates_blob_ops_shots_and_anchor_helpers) {
    using Fixture = gl::tests::AdmissionMemoryFixture;
    gl::tests::ProverFixture ea("Peano");
    gl::Memory mb;
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope strScope(strings);
    gl::ScratchScope genScope(gen);

    const gl::NameId mainId = mb.nameMap.encode("main");
    const std::string mainName = "main";
    const std::string missingScope = "missing_scope_cluster3a";
    const gl::NameId childId = mb.nameMap.encodePush(mainId, "cluster3a_child");

    // resolveAlgebraAdmissionScopes
    gl::NameId ownerScope = 0;
    gl::NameId comparisonScope = 0;
    ASSERT_FALSE(Fixture::resolveAlgebraAdmissionScopes(mb, gl::StrSpan(missingScope), ownerScope, comparisonScope));
    ASSERT_TRUE(Fixture::resolveAlgebraAdmissionScopes(mb, gl::StrSpan(mainName), ownerScope, comparisonScope));
    ASSERT_EQ(ownerScope, mainId);
    ASSERT_EQ(comparisonScope, mainId);
    comparisonScope = childId;
    ASSERT_TRUE(Fixture::resolveAlgebraAdmissionScopes(mb, gl::StrSpan(mainName), ownerScope, comparisonScope));
    ASSERT_EQ(ownerScope, mainId);
    ASSERT_EQ(comparisonScope, childId);

    // prepareIntegrationDemandContext & selectedIntegrationKeyAdmitsGates
    const std::string markedAtom = "(in2[1,marker,3])";
    gl::ScratchString renamedMarked;
    Fixture::IntegrationDemandContext ctx;
    ASSERT_FALSE(Fixture::prepareIntegrationDemandContext(ea.admissionMemory, mb,
        gl::StrSpan(markedAtom), gl::StrSpan(missingScope), 0, nullptr, strings, renamedMarked, ctx));
    ASSERT_TRUE(Fixture::prepareIntegrationDemandContext(ea.admissionMemory, mb,
        gl::StrSpan(markedAtom), gl::StrSpan(mainName), 0, nullptr, strings, renamedMarked, ctx));
    ASSERT_EQ(ctx.scopeId, mainId);
    ASSERT_FALSE(ctx.gate);
    const int64_t absentPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        gl::StrSpan(renamedMarked), gl::StrSpan(mainName));
    ASSERT_FALSE(Fixture::selectedIntegrationKeyAdmitsGates(
        ea.admissionMemory, mb, absentPk, ctx, nullptr, 0, nullptr));

    // Populate absentPk so selectedIntegrationKeyAdmitsGates flips from false to true.
    gl::ArenaIntegrationMap mapBuilder(&gen, &mb.valueInterner);
    gl::WorkInstruction seedWi(&gen);
    const int32_t seedMark = seedWi.elemMark();
    seedWi.addElement(gl::StrSpan("(in[marker,1])", 13));
    seedWi.commitEntity(gl::StrSpan("existence", 9), gl::StrSpan(markedAtom), gl::StrSpan(), 1, seedMark);
    seedWi.setMarkedGoal(gl::StrSpan(markedAtom));
    seedWi.setGoal(gl::StrSpan(markedAtom));
    mapBuilder.buildFromCold(mb.overallHashMemory.admissionMapIntegration, absentPk);
    mapBuilder.findOrEmplaceWork(seedWi, mb.valueInterner);
    mapBuilder.writeToCold(mb.overallHashMemory.admissionMapIntegration, absentPk);
    ASSERT_TRUE(Fixture::selectedIntegrationKeyAdmitsGates(
        ea.admissionMemory, mb, absentPk, ctx, nullptr, 0, nullptr));

    // insertAdmissionBlobAndTrack (flags=0 leaves recursion latch false; recursion flag latches it; duplicate returns false)
    const int64_t admPk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        gl::StrSpan(markedAtom), gl::StrSpan(mainName));
    const int32_t keyIds[1] = { mb.valueInterner.encode("(in2[1,2,3])") };
    const int32_t remIds[1] = { mb.valueInterner.encode("1") };
    ASSERT_FALSE(mb.lbMemory.hasRecursionAdmissionStatus);
    ASSERT_TRUE(Fixture::insertAdmissionBlobAndTrack(mb, admPk, 2, 1,
        uint8_t(0), keyIds, 1, remIds, 1, gen));
    ASSERT_FALSE(mb.lbMemory.hasRecursionAdmissionStatus);
    ASSERT_TRUE(Fixture::insertAdmissionBlobAndTrack(mb, admPk, 2, 1,
        gl::kAdmissionRecursionFlag, keyIds, 1, remIds, 1, gen));
    ASSERT_TRUE(mb.lbMemory.hasRecursionAdmissionStatus);
    ASSERT_FALSE(Fixture::insertAdmissionBlobAndTrack(mb, admPk, 2, 1,
        gl::kAdmissionRecursionFlag, keyIds, 1, remIds, 1, gen));

    // resolveConfiguredTwoInputOp
    const std::string in3Core = "in3";
    const auto slots = Fixture::resolveConfiguredTwoInputOp(ea.admissionMemory, gl::StrSpan(in3Core));
    ASSERT_EQ(slots.in0, 0);
    ASSERT_EQ(slots.in1, 1);
    ASSERT_EQ(slots.outIdx, 2);
    ASSERT_EQ(slots.opSlot, 3);

    // serveGoalShotsRange (empty range [2,1], marked in2 shot [1,1], and synthetic implication shot [2,2])
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzimpl_c3a"] =
        gl::LogicalEntity("implication",
            { "(in2[u_1,u_2,u_3])", "(in2[u_2,u_4,u_3])" },
            "(zzimpl_c3a[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    mb.lbMemory.goalShots.mint(gl::packInt32Pair(
        mb.valueInterner.encode(markedAtom), static_cast<int32_t>(mainId)));
    const std::string implShot = "(zzimpl_c3a[1,2,3,4])";
    const int32_t implShotId = mb.valueInterner.encode(implShot);
    const int64_t implShotKey = gl::packInt32Pair(implShotId, static_cast<int32_t>(childId));
    mb.lbMemory.goalShots.mint(implShotKey);
    ASSERT_EQ(mb.lbMemory.goalShots.count(), 2);
    const gl::ArenaOffset beforeShotCursor = strings.cursor();
    const int64_t beforeShotBytes = strings.usedBytes();
    Fixture::serveGoalShotsRange(ea.admissionMemory, mb, 2, 1, strings);
    ASSERT_EQ(mb.lbMemory.goalNearMisses.count(), 0);
    ASSERT_EQ(strings.cursor(), beforeShotCursor);
    ASSERT_EQ(strings.usedBytes(), beforeShotBytes);
    Fixture::serveGoalShotsRange(ea.admissionMemory, mb, 1, 1, strings);
    ASSERT_EQ(mb.lbMemory.goalNearMisses.count(), 0);
    ASSERT_EQ(mb.lbMemory.goalNearMisses.lookup(implShotKey), 0);
    ASSERT_EQ(strings.cursor(), beforeShotCursor);
    ASSERT_EQ(strings.usedBytes(), beforeShotBytes);
    Fixture::serveGoalShotsRange(ea.admissionMemory, mb, 2, 2, strings);
    ASSERT_EQ(mb.lbMemory.goalNearMisses.count(), 1);
    ASSERT_TRUE(mb.lbMemory.goalNearMisses.lookup(implShotKey) != 0);
    ASSERT_EQ(strings.cursor(), beforeShotCursor);
    ASSERT_EQ(strings.usedBytes(), beforeShotBytes);

    // isAnchorArgumentAtScope (literal anchor, non-anchor, canonical equality to anchor)
    const gl::StrSpan anchorName = ea.anchorInfo.nameSpan();
    const std::string anchorKey = "(" + std::string(anchorName.ptr, static_cast<std::size_t>(anchorName.len)) + "[1,2,3])";
    mb.setExprKey(anchorKey);
    gl::StrSpan anchorArgs[gl::ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(
        mb, anchorName, anchorArgs, gl::ExecutionParameters::MAX_ARITY);
    ASSERT_EQ(anchorN, 3);
    const std::string firstAnchor(anchorArgs[0].ptr, static_cast<std::size_t>(anchorArgs[0].len));
    const std::string nonAnchor = "zzzCluster3aToken";
    ASSERT_TRUE(Fixture::isAnchorArgumentAtScope(ea.admissionMemory, mb, gl::StrSpan(firstAnchor), mainId));
    ASSERT_FALSE(Fixture::isAnchorArgumentAtScope(ea.admissionMemory, mb, gl::StrSpan(nonAnchor), mainId));
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ firstAnchor, nonAnchor }, mb.nameMap);
    const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
    const int32_t blobLen = static_cast<int32_t>(blob.size());
    mb.equivalenceClassesMap.inner().assignRun(childId, blob.data(), &blobLen, 1);
    ea.canonicalizer.initializeCanonicalScope(mb, childId);
    ea.canonicalizer.rebuildCanonicalScope(mb, childId);
    ASSERT_TRUE(Fixture::isAnchorArgumentAtScope(ea.admissionMemory, mb, gl::StrSpan(nonAnchor), childId));
    // Precomputed-anchor path skips literal check and resolves canonical equivalence to anchor.
    ASSERT_FALSE(Fixture::isAnchorArgumentAtScope(ea.admissionMemory, mb, gl::StrSpan(nonAnchor), mainId, anchorArgs, anchorN));
    ASSERT_TRUE(Fixture::isAnchorArgumentAtScope(ea.admissionMemory, mb, gl::StrSpan(nonAnchor), childId, anchorArgs, anchorN));
}



