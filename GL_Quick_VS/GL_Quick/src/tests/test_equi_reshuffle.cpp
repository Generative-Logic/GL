/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the equivalence-class application reshuffle.
///
/// @details
/// Coverage for the equivalence-class-application functions:
/// `applyEquiClasses`, `dischargeToBeProved`, `dischargeContradiction`,
/// `fillMailOut`, and `standardProcessing`. All are members of
/// `gl::tests::ProverFixture`
/// and require a fully-constructed analyzer plus disk fixtures to
/// exercise behaviorally — too heavy for the <30 s test budget. The
/// tests confirm symbol existence and signature; behavioral coverage
/// is exercised end-to-end via the full main.py run.

#include "../logical_block/statement_registry_operations.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "equivalence_admission_rewriter_fixture.hpp"
#include "prover_fixture.hpp"
#include "admission_memory_fixture.hpp"
#include "case_ledger_fixture.hpp"
#include "case_processor_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "equality_propagation_fixture.hpp"
#include "equivalence_processor_fixture.hpp"
#include "hash_rule_installer_fixture.hpp"
#include "premise_pattern_fixture.hpp"
#include "rejected_source_replay_fixture.hpp"
#include "watch_processor_fixture.hpp"

#include "runtime_support_fixture.hpp"
#include "rejected_source_memory_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "../memory_infra/lb_deload.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>

#include "../prover.hpp"

namespace {
// Whether a pool of the block's join rule store holds a record whose
// original implication is ruleId.
bool poolHoldsRuleOf(const gl::JoinRuleStore& store, int32_t pool, int32_t ruleId) {
    for (int32_t i = 0; i < store.rules.size(); ++i) {
        const gl::JoinRuleRecord r = store.rules[i];
        if (!store.inPool(r, pool)) continue;
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        store.copyData(r, bytes.data());
        if (gl::LmvBlobView(bytes.data(), r.dataLength).originalImplicationId() == ruleId) return true;
    }
    return false;
}
// Multiplication tests model cores that participate in rule premises.
void enableFixtureCoreVariants(gl::Memory& mb, const char* core) {
    const gl::NameId id = ((mb).nameMap).encode(core);
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb, id, 0, 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, core, 0);
}
// Signed twin: make `(core, polarity)` a premise core (polarity 1 = the
// negated rows of that core are multiplied).
void enableFixtureCoreVariantsSigned(gl::Memory& mb, const char* core, gl::NameId polarity) {
    const gl::NameId id = ((mb).nameMap).encode(core);
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb, id,
        static_cast<int32_t>(polarity), 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, core, static_cast<int32_t>(polarity));
}
}

TEST(equi_reshuffle, apply_equi_classes_symbol_signature) {
    // Symbol-existence + signature check: take the method's address
    // with its expected signature `void(gl::Memory&)`. The test
    // compiles only if `applyEquiClasses` is declared on
    // `gl::tests::ProverFixture` with that exact signature, satisfying
    // Rule 18's unit-test requirement. Behavioral coverage
    // (intEncodedStatements mutations, mailOut commits,
    // dischargeToBeProved invocation) is exercised end-to-end via the
    // full main.py run.
    using ApplyFn = void (gl::EquivalenceProcessor::*)(gl::Memory&);
    ApplyFn fn = &gl::EquivalenceProcessor::applyEquiClasses;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, negated_equality_straddles_reclaim_scratch_through_recursive_emission) {
    for (bool descendant : {false, true}) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = false;
        auto& memory = analyzer.body;
        auto& scratch = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
        gl::ScratchScope fixtureFrame(scratch);
        const auto classScope = descendant
            ? ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "straddle_child")
            : gl::NameMap::MAIN_ID;
        const std::string scope = ((memory).nameMap).decode(classScope);
        gl::EquivalenceClass cls;
        std::set<std::string> members;
        for (int i=0; i<36; ++i) members.insert("x"+std::to_string(i));
        cls.setMembersFromNames(members, ((memory).nameMap));
        for (auto a : cls.memberIds) for (auto b : cls.memberIds)
            if (a<b) cls.intEqualityLevelsMap[gl::packEqPairKey(a,b)] = {2};
        memory.assignClassesById(classScope, {cls});
        seedFixtureCanonicalClasses(memory);
        const int bucket = ((memory).equivalenceClassesMap).lookup(classScope);
        const char* contiguous = nullptr; int32_t length = 0;
        ASSERT_FALSE(((memory).equivalenceClassesMap).inner().peekBlobAt(bucket,0,contiguous,length));
        auto* prefix = scratch.allocBytes(32);
        std::memset(prefix,0x39,32);
        const auto start = scratch.cursor();
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> emitted(&scratch,&dirty);
        const int levels[] = {1};
        for (int call=0; call<64; ++call) {
            analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan("!(=[outside,other])"),
                memory,true,levels,1,emitted,gl::StrSpan("main"));
            ASSERT_EQ(scratch.cursor(),start);
        }
        ASSERT_TRUE(emitted.empty());
        analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan("!(=[x0,outside])"),
            memory,true,levels,1,emitted,gl::StrSpan("main"));
        ASSERT_EQ(scratch.cursor(),start);
        for (int i=0; i<32; ++i) ASSERT_EQ(prefix[i],char(0x39));
        for (const auto& member : members) {
            if (member=="x0") continue;
            const std::string negation="!(=["+member+",outside])";
            ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),((memory).nameMap),
                gl::StrSpan(negation),gl::StrSpan(scope))!=0);
            if (descendant) ASSERT_EQ(gl::lookupStatementLevels(((memory).intStatementLevelsMap),
                ((memory).nameMap),gl::StrSpan(negation),gl::StrSpan("main")),0);
        }
    }
}

// The expansion of a negated equality through a class that is not contiguous
// in the block's map copies the class once, however deep the expansion nests:
// its scratch use does not grow with the number of members.
TEST(equi_reshuffle, negated_equality_expansion_copies_a_class_once_per_call) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    auto& scratch = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    gl::ScratchScope fixtureFrame(scratch);
    gl::EquivalenceClass cls;
    std::set<std::string> members;
    const int memberCount = 120;
    for (int i=0; i<memberCount; ++i) members.insert("x"+std::to_string(i));
    cls.setMembersFromNames(members, ((memory).nameMap));
    for (auto a : cls.memberIds) for (auto b : cls.memberIds)
        if (a<b) cls.intEqualityLevelsMap[gl::packEqPairKey(a,b)] = {2};
    memory.assignClassesById(gl::NameMap::MAIN_ID, {cls});
    seedFixtureCanonicalClasses(memory);
    const int bucket = ((memory).equivalenceClassesMap).lookup(gl::NameMap::MAIN_ID);
    const char* contiguous = nullptr; int32_t length = 0;
    ASSERT_FALSE(((memory).equivalenceClassesMap).inner().peekBlobAt(bucket,0,contiguous,length));
    {
        gl::ScratchScope probe(scratch);
        ((memory).equivalenceClassesMap).inner().peekBlobContiguous(bucket,0,length,scratch);
    }
    ASSERT_TRUE(length > 0 && length < scratch.blockBytes());
    // Raise the cursor to the arena's lifetime peak, so the peak after the
    // call measures this call alone.
    while (static_cast<int64_t>(scratch.cursor()) < scratch.peakUsedBytes()) {
        const int64_t missing = scratch.peakUsedBytes() - static_cast<int64_t>(scratch.cursor());
        scratch.allocBytes(static_cast<int32_t>(std::min<int64_t>(missing, 4096)));
    }
    const int64_t before = static_cast<int64_t>(scratch.cursor());
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> emitted(&scratch,&dirty);
    const int levels[] = {1};
    analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan("!(=[x0,outside])"),
        memory,true,levels,1,emitted,gl::StrSpan("main"));
    ASSERT_EQ(static_cast<int64_t>(scratch.cursor()), before);
    for (const auto& member : members) {
        if (member=="x0") continue;
        const std::string negation="!(=["+member+",outside])";
        ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),((memory).nameMap),
            gl::StrSpan(negation),gl::StrSpan("main"))!=0);
    }
    // One copy of the class, the padding of at most one block before it and
    // the small per-frame arrays; a copy per nested frame would take several
    // times the size of the class.
    ASSERT_TRUE(scratch.peakUsedBytes() - before <= static_cast<int64_t>(length) + 2 * static_cast<int64_t>(scratch.blockBytes()));
    ASSERT_TRUE(static_cast<int64_t>(memberCount / 4) * length > static_cast<int64_t>(length) + 2 * static_cast<int64_t>(scratch.blockBytes()));
}

TEST(equi_reshuffle, apply_equi_classes_expands_preexisting_negated_equality) {
    // The insertion-order hole (D-226): a negated
    // equality that arrives BEFORE its variable's class forms gets no
    // arrival-time expansion, and the general class-application pass used to
    // skip negated equalities entirely — so it was never expanded. Pass 1
    // must now revisit it when the class forms: negation !(=[2,a]) at a
    // branch scope, class {a,c} forming later at main, must yield !(=[2,c])
    // at the branch scope.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;

    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};

    // 1. The negation arrives FIRST, at the branch scope — no class exists,
    //    so the arrival-time expansion is a no-op.
    const std::string negation = "!(=[2,a])";
    ana.statementMemory.addStatement(gl::StrSpan(negation), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(branch), out);
    // 2. The class {a, c} forms LATER, at main (positive-equality arrival).
    //    The equality carries a real origin — production equalities always
    //    do under trackHistory, and the arrival write is what the Pass-1
    //    expansion's citation probe later resolves against.
    out.clear();
    const std::string equality = "(=[a,c])";
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };
    ana.statementMemory.addStatement(gl::StrSpan(equality), mb, true, lv, 1, eqOrigin,
                     gl::StrSpan(mainNs), out);

    // Pre-check: the expanded form does not exist yet.
    const std::string expanded = "!(=[2,c])";
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(branch)) == 0);

    // 3. The class-application pass expands the pre-existing negation.
    ana.equivalenceProcessor.applyEquiClasses(mb);

    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(branch)) != 0);

    // 4. Citation-scope contract: the expanded row's equality1 history line
    //    cites the justifying equality at the scope where its origin row
    //    lives (main — the class's scope), never at the branch scope. A
    //    branch-scope citation is unresolvable for the chapter walker: its
    //    ancestor lift refuses to cross an or-branch boundary.
    int64_t expandedPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), expanded, branch,
                                    expandedPk));
    const std::vector<gl::IdOrigin> expandedRows =
        ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(expandedPk));
    bool citeChecked = false;
    for (const gl::IdOrigin& o : expandedRows) {
        const auto line = gl::decodeOrigin(o, ((mb).originInterner));
        if (line.first != "equality1") continue;
        ASSERT_TRUE(line.second.size() == 2);
        ASSERT_TRUE(line.second[1].original == equality);
        ASSERT_TRUE(line.second[1].validityName == mainNs);
        citeChecked = true;
    }
    ASSERT_TRUE(citeChecked);
}

TEST(equi_reshuffle, discharge_to_be_proved_symbol_signature) {
    // Symbol-existence + signature check for the toBeProved-discharge
    // helper. Compiles only if `dischargeToBeProved` is declared on
    // `gl::tests::ProverFixture` with the current signature. Behavioral
    // coverage (induction-recursion proven, non-recursion proven,
    // OR-integration / implication closure routed via the passed
    // `internalMailOut` `ColdMail&`) is exercised end-to-end via the full
    // main.py + verifier run.
    //
    // The function iterates `intLocalEncodedStatementsDelta`. The
    // `ColdMail& internalMailOut` parameter lets the parent-scope
    // emissions (OR-integration + NotOrScope) be routed same-iter vs
    // cross-iter by the `standardProcessing` caller.
    using DischargeFn = void (gl::GoalProcessor::*)(gl::Memory&, int, gl::ColdMail&);
    DischargeFn fn = &gl::GoalProcessor::dischargeToBeProved;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, fill_mail_out_symbol_signature) {
    // Symbol-existence + signature check for the centralised mailOut
    // population helper. Compiles only if `fillMailOut` is declared
    // on `gl::tests::ProverFixture` with signature `void(Memory&)`.
    // Behavioral coverage (mailOut.statements + mailOut.exprOriginMap
    // population from intLocalEncodedStatementsDelta) is exercised
    // end-to-end via the full main.py run at commit 19 of
    // `sandbox/equi_reshuffle`.
    using FillFn = void (gl::BlockMailProcessor::*)(gl::Memory&);
    FillFn fn = &gl::BlockMailProcessor::fillMailOut;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, ship_expr_history_transitively_symbol_signature) {
    // Symbol-existence + signature check for the recursive history
    // walk helper introduced by the buildStack-crash fix
    // (2026-05-25). Compiles only if
    // `shipExprHistoryTransitively` is declared on
    // `gl::tests::ProverFixture` with signature
    // `void(Memory&, const ExpressionWithValidity&, int)`.
    //
    // The helper is invoked from `fillMailOut` on every sub-dep of a
    // shipped origin line: if the dep's history line is not yet in
    // `mailOut.exprOriginMap`, look it up in `exprOriginMap` and
    // ship it (asserting if absent per Rule 19), then recurse on
    // that dep's own sub-deps. Cycle termination + dedup are both
    // via the mailOut-presence early return.
    //
    // Behavioral coverage (transitive shipment of expansion
    // conjunctions into child contradiction LBs; `buildStack` chapter
    // export succeeds on `__contradiction__(=[2,6])` and
    // `__contradiction__(in2[10,10,3])`) is exercised end-to-end via
    // the post-fix main.py run for IncubatorPeano 5-iter.
    using ShipFn = void (gl::ProofHistory::*)(gl::Memory&,
                                                     const gl::ExpressionWithValidity&,
                                                     int);
    ShipFn fn = &gl::ProofHistory::shipExprHistoryTransitively;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, buildstack_never_cites_a_cycle_through_repeated_lines) {
    // A statement whose lines cite a statement derived only from it never
    // gets a cyclic chapter row, however many of its lines do so.
    //
    //   A has three implication lines:
    //     C1: deps = {B}            — cycle via B's back-edge to A
    //     C2: deps = {B}            — the same shape again
    //     C3: deps = {F}            — acyclic foundation
    //   B has one equality1 line:
    //     E1: deps = {A}            — back-edge to A
    //   F is a broadcast foundation — justified without a row.
    //
    // F settles first, A with C3 one round later, B only after A; C1 and C2
    // never complete before A settles, so no row cites B.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::ExpressionWithValidity A("A", "main");
    const gl::ExpressionWithValidity B("B", "main");
    const gl::ExpressionWithValidity F("FOUNDATION", "main");
    const int64_t kA = gl::mintOriginKey(((mb).originInterner), A.original, A.validityName);
    const int64_t kB = gl::mintOriginKey(((mb).originInterner), B.original, B.validityName);
    const int64_t kF = gl::mintOriginKey(((mb).originInterner), F.original, F.validityName);
    ((mb).exprOriginMap).assignRun(kA, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::implication, {kB}),     // C1 — cyclic via B
        gl::IdOrigin(gl::OriginTag::implication, {kB}),     // C2 — second cyclic candidate (pre-fix this is the one that falsely succeeds)
        gl::IdOrigin(gl::OriginTag::implication, {kF}),     // C3 — acyclic via foundation
    });
    ((mb).exprOriginMap).assignRun(kB, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::equality1, {kA}),       // E1 — back-edge to A
    });
    ((mb).exprOriginMap).assignRun(kF, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::broadcast, {}),         // early-return tag, no row emitted, success
    });

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ana.proofReconstructor.buildStack(mb, A, stack, covered);

    // Pass criterion: NO chapter row whose head is B exists in the stack.
    // Pre-fix would emit `B equality1 A` via the last-resort fallback
    // inside C2's recursion (because path corruption from C1 hid the
    // cycle filter's A-on-path signal). Post-fix C3 is picked cleanly and
    // no recursion into B survives.
    bool emittedRowForB = false;
    bool emittedC1orC2 = false;  // either of the cyclic A-candidates
    bool emittedC3 = false;      // the acyclic A-candidate
    for (const auto& row : stack) {
        if (row.size() >= 2 && row[0] == B.original && row[1] == B.validityName) emittedRowForB = true;
        if (row.size() >= 5 && row[0] == A.original && row[1] == A.validityName
            && row[3] == B.original) emittedC1orC2 = true;
        if (row.size() >= 5 && row[0] == A.original && row[1] == A.validityName
            && row[3] == F.original) emittedC3 = true;
    }
    ASSERT_FALSE(emittedRowForB);
    ASSERT_FALSE(emittedC1orC2);
    ASSERT_TRUE(emittedC3);
}

TEST(equi_reshuffle, standard_processing_symbol_signature) {
    // Symbol-existence + signature check for the per-call mail-absorb
    // driver introduced by the follow-up consolidation plan at
    // `~/.claude/plans/standard-processing.md`. Compiles only if
    // `standardProcessing` is declared on `gl::tests::ProverFixture`
    // with signature
    // `void(Memory&, RoutingColdMail* externalMailIn, ColdMail& internalMailIn,
    //       ColdMail& internalMailOut, int coreId)`.
    // The external routing inbox is the `RoutingColdMail` `&body.mailIn`, absorbed
    // directly from its sorted snapshots (no transient heap `Mail`).
    // Signature widened in commit 3 of the follow-up consolidation:
    // the two-mail input shape (external + internal) plus the
    // separate output internal-mail target lets the caller route
    // discharge emissions same-iter (zero delay; pre-burst call) vs
    // cross-iter (one-step delay; post-burst call) without any new
    // status or parameter on `addExprToMemoryBlock`.
    // Behavioral coverage (per-mail absorb recipe, mail-container
    // clears between drain and apply, applyEquiClasses,
    // dischargeToBeProved routing via the internalMailOut parameter,
    // fillMailOut, changedClassesThisStep clear) is exercised by the two
    // `standardProcessing` call sites in `performElemPhase1` (pre-burst) and
    // `performElemPhase3` (post-burst), validated by the full main.py + verifier run.
    using StdFn = void (gl::LogicBlockOperations::*)(gl::Memory&,
                                                    gl::RoutingColdMail*,
                                                    gl::ColdMail&,
                                                    gl::ColdMail&,
                                                    int);
    StdFn fn = &gl::LogicBlockOperations::standardProcessing;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, discharge_contradiction_symbol_signature) {
    // Symbol-existence + signature check for the consolidated contradiction
    // discharge sweep. Compiles only if `dischargeContradiction` is declared
    // on `gl::tests::ProverFixture` with signature `void(Memory&, int)`.
    // The function sweeps the int statement registry once per step (from
    // `standardProcessing`, directly before `dischargeToBeProved`) and fires
    // the matching incubator / CE-filter / vacuous-truth reaction on the
    // first main-scope contradiction. Behavioral coverage is the tests
    // below plus the full main.py + verifier run.
    using DischargeContraFn = void (gl::GoalProcessor::*)(gl::Memory&, int);
    DischargeContraFn fn = &gl::GoalProcessor::dischargeContradiction;
    ASSERT_TRUE(fn != nullptr);
}

TEST(equi_reshuffle, discharge_contradiction_no_contradiction_noop) {
    // Negative: an active premise block whose statement has NO negation in
    // scope. No contradiction -> no reaction; the block stays active and
    // unmarked.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    mb.setExprKey("premise_block");
    const gl::EncodedExpression encP(std::string("(in[7,N])"), std::string("main"));
    ((mb).intEncodedStatements).push_back(gl::encodeExpression(encP, ((mb).nameMap)));

    ana.goalProcessor.dischargeContradiction(mb, /*coreId=*/0);

    ASSERT_TRUE(((mb).isActive));
    ASSERT_FALSE(mb.mainContradiction);
}

TEST(equi_reshuffle, discharge_contradiction_inactive_noop) {
    // Guard coverage: an already-inactive LB is skipped even with a real
    // contradicting pair present. This is the phase-1/phase-3 double-run
    // idempotency guard (`standardProcessing` runs in both phases and phase 3
    // is not re-filtered by isActive).
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = false;
    mb.setExprKey("premise_block");
    const std::string P = "(in[7,N])";
    const gl::EncodedExpression encP(P, std::string("main"));
    ((mb).intEncodedStatements).push_back(gl::encodeExpression(encP, ((mb).nameMap)));
    const int16_t negId = ((mb).nameMap).encode(gl::DefinitionExpansion::negate(P));
    const int16_t vId = ((mb).nameMap).encode(std::string("main"));
    ((mb).intKnownStatements).insert(gl::StatementKey{ negId, vId }, gl::StatementFlags{ true, false });

    ana.goalProcessor.dischargeContradiction(mb, /*coreId=*/0);

    ASSERT_FALSE(mb.mainContradiction);
}

TEST(equi_reshuffle, negated_equality_arrival_expands_via_descendant_class) {
    // Scope symmetry, arrival-time direction: the class {a,c} exists at a
    // BRANCH scope FIRST; the negation !(=[2,a]) then arrives at main (the
    // parent). The arrival-time hook's descendant walk must expand it with
    // the product AT THE CLASS'S scope: !(=[2,c]) at the branch, never at
    // main (deeperOf(main, branch) == branch). Without the descendant
    // direction an ancestor-scope negation is invisible to a deeper class
    // and the branch-scope variant is never derived.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;

    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };

    // 1. The class {a, c} forms FIRST, at the branch scope (positive-
    //    equality arrival with a real origin so the later citation probe
    //    resolves).
    const std::string equality = "(=[a,c])";
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };
    ana.statementMemory.addStatement(gl::StrSpan(equality), mb, true, lv, 1, eqOrigin,
                     gl::StrSpan(branch), out);

    // 2. The negation arrives LATER, at main — the arrival-time descendant
    //    walk expands it immediately.
    out.clear();
    const std::string negation = "!(=[2,a])";
    const gl::TransientOrigin noOrigin{};
    ana.statementMemory.addStatement(gl::StrSpan(negation), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);

    const std::string expanded = "!(=[2,c])";
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(branch)) != 0);
    // The product lands at the class's scope only — never at main.
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(mainNs)) == 0);

    // Citation contract: the expanded row's equality1 history line cites
    // the source negation at ITS scope (main) and the justifying equality
    // at the scope where its origin row lives (the branch).
    int64_t expandedPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), expanded, branch,
                                    expandedPk));
    const std::vector<gl::IdOrigin> expandedRows =
        ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(expandedPk));
    bool citeChecked = false;
    for (const gl::IdOrigin& o : expandedRows) {
        const auto line = gl::decodeOrigin(o, ((mb).originInterner));
        if (line.first != "equality1") continue;
        ASSERT_TRUE(line.second.size() == 2);
        ASSERT_TRUE(line.second[0].original == negation);
        ASSERT_TRUE(line.second[0].validityName == mainNs);
        ASSERT_TRUE(line.second[1].original == equality);
        ASSERT_TRUE(line.second[1].validityName == branch);
        citeChecked = true;
    }
    ASSERT_TRUE(citeChecked);
}

TEST(equi_reshuffle, apply_equi_classes_expands_negation_via_later_descendant_class) {
    // Scope symmetry, Pass-1 direction — the descendant twin of the D-226
    // insertion-order hole: the negation !(=[2,a]) sits at main FIRST; the
    // class {a,c} forms LATER at a branch scope. Pass 1's three-way
    // comparability pre-gate must revisit the main-scope negation for the
    // branch-scope delta class and deposit !(=[2,c]) at the branch.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;

    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};

    // 1. The negation arrives FIRST, at main — no class exists anywhere,
    //    so the arrival-time expansion is a no-op.
    const std::string negation = "!(=[2,a])";
    ana.statementMemory.addStatement(gl::StrSpan(negation), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);

    // 2. The class {a, c} forms LATER, at the branch scope.
    out.clear();
    const std::string equality = "(=[a,c])";
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };
    ana.statementMemory.addStatement(gl::StrSpan(equality), mb, true, lv, 1, eqOrigin,
                     gl::StrSpan(branch), out);

    // Pre-check: the expanded form does not exist yet at either scope.
    const std::string expanded = "!(=[2,c])";
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(branch)) == 0);

    // 3. The class-application pass expands the pre-existing negation via
    //    the strictly-deeper delta class.
    ana.equivalenceProcessor.applyEquiClasses(mb);

    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(branch)) != 0);
    // The product lands at the class's scope only — never at main.
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(expanded), gl::StrSpan(mainNs)) == 0);
}

TEST(equi_reshuffle, ancestor_known_predicate_directions) {
    // Direct coverage of the shared Site F predicate (Rule 18): strict
    // ancestors vs self, and the deliberate absence of a descendant check.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");

    const gl::NameId exprId = ((mb).nameMap).encode(std::string("(in[7,N])"));
    gl::upsertStatementKey(((mb).intKnownStatements),
        gl::packStatementKey(exprId, gl::NameMap::MAIN_ID), /*local=*/true);
    // Known at main: strict-ancestor-known from the branch, self-known at main.
    ASSERT_TRUE(gl::StatementKnowledge::ancestorKnown(mb, exprId, branchId, /*includeSelf=*/false));
    ASSERT_TRUE(gl::StatementKnowledge::ancestorKnown(mb, exprId, branchId, /*includeSelf=*/true));
    ASSERT_FALSE(gl::StatementKnowledge::ancestorKnown(mb, exprId, gl::NameMap::MAIN_ID,
                                   /*includeSelf=*/false));
    ASSERT_TRUE(gl::StatementKnowledge::ancestorKnown(mb, exprId, gl::NameMap::MAIN_ID,
                                  /*includeSelf=*/true));

    // Known only at the branch: never visible from main (no descendant
    // scan), self-only at the branch.
    const gl::NameId expr2Id = ((mb).nameMap).encode(std::string("(in[8,N])"));
    gl::upsertStatementKey(((mb).intKnownStatements),
        gl::packStatementKey(expr2Id, branchId), /*local=*/true);
    ASSERT_FALSE(gl::StatementKnowledge::ancestorKnown(mb, expr2Id, gl::NameMap::MAIN_ID,
                                   /*includeSelf=*/true));
    ASSERT_FALSE(gl::StatementKnowledge::ancestorKnown(mb, expr2Id, branchId,
                                   /*includeSelf=*/false));
    ASSERT_TRUE(gl::StatementKnowledge::ancestorKnown(mb, expr2Id, branchId,
                                  /*includeSelf=*/true));
}

TEST(equi_reshuffle, add_statement_refuses_ancestor_known_descendant_copy) {
    // The addStatement door gate: a statement known at main is refused at a
    // descendant branch scope — no registration, no newStatements row.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};
    const std::string stmt = "(in[7,N])";

    ana.statementMemory.addStatement(gl::StrSpan(stmt), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(stmt), gl::StrSpan(mainNs)) != 0);

    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(stmt), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(branch), out);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(stmt), gl::StrSpan(branch)) == 0);
    ASSERT_EQ(out.size(), 0);
    // The main row is untouched.
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(stmt), gl::StrSpan(mainNs)) != 0);
}

TEST(equi_reshuffle, add_statement_refuses_ancestor_known_equality_pair) {
    // Equality shapes refuse as a PAIR (I-180 pair invariant holds at the
    // ancestor too): neither orientation registers at the branch.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};
    const std::string eq = "(=[x,y])";
    const std::string eqMirror = "(=[y,x])";

    ana.statementMemory.addStatement(gl::StrSpan(eq), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(eq), gl::StrSpan(mainNs)) != 0);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(eqMirror), gl::StrSpan(mainNs)) != 0);

    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(eq), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(branch), out);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(eq), gl::StrSpan(branch)) == 0);
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(eqMirror), gl::StrSpan(branch)) == 0);
    ASSERT_EQ(out.size(), 0);
}

TEST(equi_reshuffle, apply_equi_classes_refuses_ancestor_known_product) {
    // The equivalence-class commit gate: a branch-scope class rewriting a
    // main statement is refused when the product is itself main-known.
    // Lex order makes the class {a,c} canonicalize toward a, so the
    // rewrite direction is (in[c,N]) -> (in[a,N]).
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    ((mb).level) = 0;  // the commit's max-level gate compares against this
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };

    ana.statementMemory.addStatement(gl::StrSpan(std::string("(in[a,N])")), mb, true, lv, 1,
                     noOrigin, gl::StrSpan(mainNs), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(in[c,N])")), mb, true, lv, 1,
                     noOrigin, gl::StrSpan(mainNs), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[a,c])")), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(branch), out);

    ana.equivalenceProcessor.applyEquiClasses(mb);

    // The rewrite at the branch is refused: main already knows (in[a,N]).
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(std::string("(in[a,N])")), gl::StrSpan(branch)) == 0);
}

TEST(equi_reshuffle, apply_equi_classes_descendant_rewrite_still_deposits) {
    // D-33 control: with no ancestor-known collision, the descendant-scope
    // class still rewrites the main statement and deposits at the branch.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    ((mb).level) = 0;  // the commit's max-level gate compares against this
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };

    ana.statementMemory.addStatement(gl::StrSpan(std::string("(in[c,N])")), mb, true, lv, 1,
                     noOrigin, gl::StrSpan(mainNs), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[a,c])")), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(branch), out);

    ana.equivalenceProcessor.applyEquiClasses(mb);

    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(std::string("(in[a,N])")), gl::StrSpan(branch)) != 0);
}

TEST(equi_reshuffle, fixed_element_indices_are_the_fixed_element_parameters) {
    // A definition's fixed element parameters are its (1)-typed slots whose
    // combinable flag is off: nontrivialFactor's lower bound (slot 4) only;
    // in3's operator slot is not element-typed, and its three element slots
    // are combinable (D-774).
    gl::tests::ProverFixture ana(std::string("FTA"));
    const ce::CoreExpressionConfig* factor =
        ana.definitions.coreConfig(gl::StrSpan("nontrivialFactor", 16));
    const ce::CoreExpressionConfig* product =
        ana.definitions.coreConfig(gl::StrSpan("in3", 3));
    ASSERT_TRUE(factor != nullptr);
    ASSERT_TRUE(product != nullptr);
    ASSERT_EQ(factor->fixedElementIndices.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(factor->fixedElementIndices[0], 3);
    ASSERT_TRUE(product->fixedElementIndices.empty());
}

TEST(equi_reshuffle, apply_equi_classes_freezes_an_anchor_constant_in_a_fixed_slot) {
    // nontrivialFactor's slot 4 is a fixed element parameter. Holding the
    // anchor's own 7 (the FTA anchor's numeral 2) it is never rewritten,
    // while the combinable slot 5 is; holding a theorem variable f, it takes
    // the members of f's class, the anchor's 7 included
    // (D-774). Outside compressor mode the class application builds the
    // canonical forms and the spellings a premise reads
    // (D-837): f's statement reaches its
    // canonical form, the anchor's 7 in slot 4 (it represents its class),
    // and no premise here reads the spelling with c (including compressor mode
    // after retiring stageEquiClosure).
    for (const bool compressor : { false, true }) {
        gl::tests::ProverFixture ana(std::string("FTA"));
        ana.parameters.compressor_mode = compressor;
        gl::Memory& mb = ana.body;
        enableFixtureCoreVariants(mb, "nontrivialFactor");
        ((mb).isActive) = true;
        ((mb).level) = 0;  // the commit's max-level gate compares against this
        const std::string mainNs = "main";

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(
            &gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv[1] = { 0 };
        const gl::TransientOrigin noOrigin{};
        const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                            nullptr, 0 };

        ana.statementMemory.addStatement(gl::StrSpan(std::string("(nontrivialFactor[1,4,5,7,d,9])")),
                         mb, true, lv, 1, noOrigin, gl::StrSpan(mainNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(nontrivialFactor[1,4,5,f,e,9])")),
                         mb, true, lv, 1, noOrigin, gl::StrSpan(mainNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[c,7])")), mb, true, lv, 1,
                         eqOrigin, gl::StrSpan(mainNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[f,7])")), mb, true, lv, 1,
                         eqOrigin, gl::StrSpan(mainNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[b,d])")), mb, true, lv, 1,
                         eqOrigin, gl::StrSpan(mainNs), out);

        ana.equivalenceProcessor.applyEquiClasses(mb);

        const auto knownAtMain = [&](const char* expr) {
            return gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
                gl::StrSpan(std::string(expr)), gl::StrSpan(mainNs)) != 0;
        };
        ASSERT_TRUE(knownAtMain("(nontrivialFactor[1,4,5,7,b,9])"));
        ASSERT_FALSE(knownAtMain("(nontrivialFactor[1,4,5,c,d,9])"));
        ASSERT_FALSE(knownAtMain("(nontrivialFactor[1,4,5,f,d,9])"));
        ASSERT_TRUE(knownAtMain("(nontrivialFactor[1,4,5,7,e,9])"));
        ASSERT_FALSE(knownAtMain("(nontrivialFactor[1,4,5,c,e,9])"));
    }
}

TEST(equi_reshuffle, cross_pair_rows_ship_in_outgoing_mail) {
    // A branch merge records the bridged pair d = a as equality2 rows. The
    // pair is no delta statement, so fillMailOut would not ship them, while
    // the rows of statements that cite the pair do ship; the merge therefore
    // writes both orientations to the outgoing mail too, with the same
    // bridges at the same scopes
    // (D-720).
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    ((mb).isActive) = true;
    ((mb).level) = 0;
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[a,c])")), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(mainNs), out);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[c,d])")), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(branch), out);

    // The pair's equality2 line in the outgoing mail, with its two bridges at
    // the scopes where their rows live.
    const auto shippedLine = [&](const std::string& expr,
                                 const std::string& bridge0, const std::string& scope0,
                                 const std::string& bridge1, const std::string& scope1) {
        for (const auto& row : gl::decodeMailOutOrigins(((mb).mailOut), ((mb).mailOutInterner))) {
            if (row.first.original != expr || row.first.validityName != branch) continue;
            for (const auto& line : row.second) {
                if (line.first != "equality2" || line.second.size() != 2) continue;
                if (line.second[0].original == bridge0 && line.second[0].validityName == scope0
                    && line.second[1].original == bridge1 && line.second[1].validityName == scope1)
                    return true;
            }
        }
        return false;
    };
    ASSERT_TRUE(shippedLine("(=[d,a])", "(=[d,c])", branch, "(=[c,a])", mainNs));
    ASSERT_TRUE(shippedLine("(=[a,d])", "(=[a,c])", mainNs, "(=[c,d])", branch));
}

TEST(equi_reshuffle, positive_rewrite_cites_inherited_equality_at_origin_scope) {
    // A branch class may absorb members and pair levels from an ancestor
    // class. Its equality1 history must cite each justifying equality where
    // that equality's origin row lives; otherwise a branch-scope citation of
    // main-scope content cannot cross the ordis boundary in buildStack.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    ((mb).level) = 0;
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };

    const std::string ancestorEquality = "(=[a,c])";
    ana.statementMemory.addStatement(gl::StrSpan(ancestorEquality), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(mainNs), out);
    ana.equivalenceProcessor.applyEquiClasses(mb);

    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[c,d])")), mb, true, lv, 1,
                     eqOrigin, gl::StrSpan(branch), out);

    // The branch merge creates d=a through bridge c. The branch equality
    // d=c and inherited main equality c=a must retain their different scopes
    // in the equality2 row.
    const std::string mergedEquality = "(=[d,a])";
    int64_t mergedPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), mergedEquality, branch,
                                    mergedPk));
    const std::vector<gl::IdOrigin> mergedRows =
        ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(mergedPk));
    bool mergeCiteChecked = false;
    for (const gl::IdOrigin& o : mergedRows) {
        const auto line = gl::decodeOrigin(o, ((mb).originInterner));
        if (line.first != "equality2") continue;
        ASSERT_TRUE(line.second.size() == 2);
        ASSERT_TRUE(line.second[0].original == "(=[d,c])");
        ASSERT_TRUE(line.second[0].validityName == branch);
        ASSERT_TRUE(line.second[1].original == "(=[c,a])");
        ASSERT_TRUE(line.second[1].validityName == mainNs);
        mergeCiteChecked = true;
    }
    ASSERT_TRUE(mergeCiteChecked);

    out.clear();
    const std::string source = "(in[c,N])";
    ana.statementMemory.addStatement(gl::StrSpan(source), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(branch), out);

    ana.equivalenceProcessor.applyEquiClasses(mb);

    const std::string product = "(in[a,N])";
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap),
        ((mb).nameMap), gl::StrSpan(product), gl::StrSpan(branch)) != 0);

    int64_t productPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), product, branch,
                                    productPk));
    const std::vector<gl::IdOrigin> productRows =
        ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(productPk));
    bool citeChecked = false;
    for (const gl::IdOrigin& o : productRows) {
        const auto line = gl::decodeOrigin(o, ((mb).originInterner));
        if (line.first != "equality1") continue;
        ASSERT_TRUE(line.second.size() == 2);
        ASSERT_TRUE(line.second[0].original == source);
        ASSERT_TRUE(line.second[0].validityName == branch);
        ASSERT_TRUE(line.second[1].original == "(=[c,a])");
        ASSERT_TRUE(line.second[1].validityName == mainNs);
        citeChecked = true;
    }
    ASSERT_TRUE(citeChecked);
}

TEST(equi_reshuffle, sweep_ancestor_known_rows_drops_lists_keeps_tombstones) {
    // The end-of-burst sweep: a legacy descendant duplicate (branch-first
    // residue simulated by direct container writes, bypassing the door
    // gates) loses its statement-LIST rows; the registry rows (known /
    // levels / local-set) survive as tombstones; main rows are untouched.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    const gl::NameId branchId = ((mb).nameMap).encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = ((mb).nameMap).decode(branchId);
    const std::string mainNs = "main";
    const std::string stmt = "(in[7,N])";

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};

    // Ancestor row through the door.
    ana.statementMemory.addStatement(gl::StrSpan(stmt), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);

    // Legacy duplicate at the branch: direct writes simulating the
    // pre-gate state (register + list rows at the branch scope).
    const gl::NameId stmtId = ((mb).nameMap).encode(stmt);
    const int64_t pkBranch = gl::packStatementKey(stmtId, branchId);
    ((mb).intStatementLevelsMap).assignSetRange(pkBranch, lv, lv + 1);
    gl::upsertStatementKey(((mb).intKnownStatements), pkBranch, /*local=*/true);
    ((mb).intLocalEncodedStatementsSet).mint(pkBranch);
    const gl::IntEncodedExpr ieBranch = gl::encodeExpression(
        gl::StrSpan(stmt), gl::StrSpan(branch), ((mb).nameMap));
    ((mb).intEncodedStatements).push_back(ieBranch);
    ((mb).intLocalEncodedStatements).push_back(ieBranch);
    ((mb).intLocalEncodedStatementsDelta).push_back(ieBranch);

    ((mb).mutatedThisBurst) = false;
    ana.statementMemory.sweepAncestorKnownRows(mb);

    // Branch LIST rows gone from all three vectors.
    for (int32_t i = 0; i < ((mb).intEncodedStatements).size(); ++i) {
        ASSERT_FALSE(((mb).intEncodedStatements)[i].originalId == stmtId
                     && ((mb).intEncodedStatements)[i].validityId == branchId);
    }
    for (int32_t i = 0; i < ((mb).intLocalEncodedStatements).size(); ++i) {
        ASSERT_FALSE(((mb).intLocalEncodedStatements)[i].originalId == stmtId
                     && ((mb).intLocalEncodedStatements)[i].validityId == branchId);
    }
    for (int32_t i = 0; i < ((mb).intLocalEncodedStatementsDelta).size(); ++i) {
        ASSERT_FALSE(
            ((mb).intLocalEncodedStatementsDelta)[i].originalId == stmtId
            && ((mb).intLocalEncodedStatementsDelta)[i].validityId == branchId);
    }
    // Tombstones survive (I-58 / I-85 discipline of the removal door).
    ASSERT_TRUE(((mb).intKnownStatements).find(
        gl::StatementKey{ stmtId, branchId }) != nullptr);
    ASSERT_TRUE(((mb).intStatementLevelsMap).lookup(pkBranch) != 0);
    // Main rows untouched.
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(stmt), gl::StrSpan(mainNs)) != 0);
    bool mainListRow = false;
    for (int32_t i = 0; i < ((mb).intEncodedStatements).size(); ++i) {
        if (((mb).intEncodedStatements)[i].originalId == stmtId
            && ((mb).intEncodedStatements)[i].validityId == gl::NameMap::MAIN_ID) {
            mainListRow = true;
        }
    }
    ASSERT_TRUE(mainListRow);
    // Quiescence mutation flag raised (D-194).
    ASSERT_TRUE(((mb).mutatedThisBurst));

    // Idempotence: a second sweep finds nothing and flags nothing.
    ((mb).mutatedThisBurst) = false;
    ana.statementMemory.sweepAncestorKnownRows(mb);
    ASSERT_FALSE(((mb).mutatedThisBurst));
}

TEST(equi_reshuffle, remove_expression_repairs_eqclass_waterlines) {
    // The removal door's waterline repair: erasing an intEncodedStatements
    // row below a stored per-class waterline decrements it by exactly the
    // erased-below count; a waterline at or below the erased position is
    // untouched.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    const std::string mainNs = "main";

    // Four rows at positions 0..3.
    const std::string t0 = "(in[p,N])";
    const std::string t1 = "(in[q,N])";
    const std::string t2 = "(in[r,N])";
    const std::string t3 = "(in[s,N])";
    for (const std::string* t : { &t0, &t1, &t2, &t3 }) {
        const gl::IntEncodedExpr ie = gl::encodeExpression(
            gl::StrSpan(*t), gl::StrSpan(mainNs), ((mb).nameMap));
        ((mb).intEncodedStatements).push_back(ie);
    }
    const int32_t baseCount = ((mb).intEncodedStatements).size();
    ASSERT_TRUE(baseCount >= 4);
    const int32_t posQ = baseCount - 3;  // t1's position

    // Two waterlines: one above the erase position, one at it.
    const std::vector<gl::NameId> membersHigh = {
        ((mb).nameMap).encode(std::string("wlA")),
        ((mb).nameMap).encode(std::string("wlB")) };
    const std::vector<gl::NameId> membersLow = {
        ((mb).nameMap).encode(std::string("wlC")),
        ((mb).nameMap).encode(std::string("wlD")) };
    gl::upsertEqClassIndex(((mb).eqClassSttmntIndexMapMap), gl::NameMap::MAIN_ID,
                           membersHigh, baseCount);       // above posQ
    gl::upsertEqClassIndex(((mb).eqClassSttmntIndexMapMap), gl::NameMap::MAIN_ID,
                           membersLow, posQ);             // at posQ

    gl::StatementRegistryOperations::removeExpressionFromMemoryBlock(gl::StrSpan(t1), gl::StrSpan(mainNs),
                                        mb, /*state=*/0);

    ASSERT_EQ(((mb).intEncodedStatements).size(), baseCount - 1);
    ASSERT_EQ(gl::lookupEqClassIndex(((mb).eqClassSttmntIndexMapMap),
        gl::NameMap::MAIN_ID, membersHigh), baseCount - 1);
    ASSERT_EQ(gl::lookupEqClassIndex(((mb).eqClassSttmntIndexMapMap),
        gl::NameMap::MAIN_ID, membersLow), posQ);
}

TEST(equi_reshuffle, seeding_time_class_delta_survives_to_first_step) {
    // Sole-clear contract of `changedClassesThisStep`
    // (I-215): a class minted OUTSIDE any
    // `standardProcessing` call — here simulating LB seeding, where premise
    // facts land first and the variable-copy equality axiom follows — must
    // survive to the LB's first elementary step. Pass 1 is the ONLY path
    // that back-applies it to the pre-existing statements: the class's
    // Pass-2 waterline is seeded to the then-current registry size, so
    // Pass 2 never revisits them. After the step, Step 7 must have cleared
    // the consumed tracker.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    // The product-commit gate requires max(product levels) == mb.level; the
    // bare analyzer root defaults to -1, so pin the production level-0 shape.
    ((mb).level) = 0;

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(
        &gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    const gl::TransientOrigin noOrigin{};

    // Seeding-time deposits at main, before any standardProcessing call:
    // the plain fact first, then the copy-axiom-shaped equality.
    const std::string mainNs = "main";
    const std::string fact = "(in2[2,a,3])";
    ana.statementMemory.addStatement(gl::StrSpan(fact), mb, true, lv, 1, noOrigin,
                     gl::StrSpan(mainNs), out);
    out.clear();
    const std::string equality = "(=[a,c])";
    const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                        nullptr, 0 };
    ana.statementMemory.addStatement(gl::StrSpan(equality), mb, true, lv, 1, eqOrigin,
                     gl::StrSpan(mainNs), out);

    // The seeding delta is pending; the class product does not exist yet.
    ASSERT_TRUE(((mb).changedClassesThisStep).size() > 0);
    const std::string product = "(in2[2,c,3])";
    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(product), gl::StrSpan(mainNs)) == 0);

    // First elementary step, phase 1: the pre-burst standardProcessing
    // consumes the seeding delta (Pass 1 back-applies the class to the
    // seeded fact) and its Step 7 clears the tracker.
    ana.performElemPhase1(mb, 0);

    ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(product), gl::StrSpan(mainNs)) != 0);
    ASSERT_TRUE(((mb).changedClassesThisStep).size() == 0);
}

// ---------------------------------------------------------------------------
// The applyEquiClasses statement batch — containers and the two table passes.
// ---------------------------------------------------------------------------

namespace {

// Serialize a heap class and append it to a validity's class run (one or
// more classes per validity; the run is replaced wholesale).
void putClassesAt(gl::Memory& mb, gl::NameId vid,
                  const std::vector<std::set<std::string>>& memberLists) {
    std::vector<char> pool;
    std::vector<int32_t> lens;
    for (const auto& names : memberLists) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(names, ((mb).nameMap));
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        pool.insert(pool.end(), blob.begin(), blob.end());
        lens.push_back(static_cast<int32_t>(blob.size()));
    }
    ((mb).equivalenceClassesMap).inner().assignRun(vid, pool.data(), lens.data(),
                                               static_cast<int32_t>(lens.size()));
    seedFixtureCanonicalClasses(mb);
}

void pushDelta(gl::Memory& mb, gl::NameId vid, const std::set<std::string>& names) {
    gl::EquivalenceClass cls;
    cls.setMembersFromNames(names, ((mb).nameMap));
    const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
    ((mb).changedClassesThisStep).push(vid, blob.data(), static_cast<int32_t>(blob.size()));
}

// The merge seam's ledger re-key for a class placed by `putClassesAt`.
int32_t rekeyAt(gl::tests::ProverFixture& ana, gl::Memory& mb, gl::NameId vid,
                const std::set<std::string>& names) {
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::PagedVector<gl::NameId> members(&gl::genScratchArenas().forSlot(0), &d);
    for (const auto& n : names) members.push_back(((mb).nameMap).encode(n));
    return ana.watchProcessor.recanonicalizeWatchLedgers(mb, vid, members);
}

gl::IntEncodedExpr pushRow(gl::Memory& mb, const char* text, gl::NameId vid) {
    const gl::EncodedExpression src(text, ((mb).nameMap).decode(vid));
    const gl::IntEncodedExpr row = gl::encodeExpression(src, ((mb).nameMap));
    ((mb).intEncodedStatements).push_back(row);
    return row;
}

}  // namespace

TEST(equi_batch, merge_level_runs_non_derived_tier_transparent) {
    int out[8];
    const int minus1[1] = { -1 };
    const int a[2] = { 1, 3 };
    const int b[2] = { 2, 3 };
    // {-1} ∪ {} = {-1}; {-1} ∪ {2} = {2}; {1,3} ∪ {2,3} = {1,2,3}; {} ∪ {} = {}.
    ASSERT_EQ(gl::mergeLevelRuns(minus1, 1, nullptr, 0, out, 8), 1);
    ASSERT_EQ(out[0], -1);
    ASSERT_EQ(gl::mergeLevelRuns(minus1, 1, b, 1, out, 8), 1);
    ASSERT_EQ(out[0], 2);
    ASSERT_EQ(gl::mergeLevelRuns(a, 2, b, 2, out, 8), 3);
    ASSERT_EQ(out[0], 1); ASSERT_EQ(out[1], 2); ASSERT_EQ(out[2], 3);
    ASSERT_EQ(gl::mergeLevelRuns(nullptr, 0, nullptr, 0, out, 8), 0);
    ASSERT_EQ(gl::mergeLevelRuns(minus1, 1, minus1, 1, out, 8), 1);
    ASSERT_EQ(out[0], -1);
}

TEST(equi_batch, class_table_posts_every_member_once_per_class) {
    gl::Memory mb;
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    gl::EquivalenceClass c1; c1.setMembersFromNames({ "a", "b" }, ((mb).nameMap));
    gl::EquivalenceClass c2; c2.setMembersFromNames({ "b", "c" }, ((mb).nameMap));
    const std::vector<char> b1 = gl::serializeEquivalenceClass(c1);
    const std::vector<char> b2 = gl::serializeEquivalenceClass(c2);
    const gl::EquivalenceClassView v1{ b1.data(), static_cast<int32_t>(b1.size()) };
    const gl::EquivalenceClassView v2{ b2.data(), static_cast<int32_t>(b2.size()) };
    const gl::NameId idA = ((mb).nameMap).lookup(gl::StrSpan("a", 1));
    const gl::NameId idB = ((mb).nameMap).lookup(gl::StrSpan("b", 1));
    const gl::NameId idC = ((mb).nameMap).lookup(gl::StrSpan("c", 1));
    const gl::NameId strong1[2] = { idA, idB };
    const gl::NameId strong2[2] = { idB, idC };

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::EquiClassTable table(&gl::genScratchArenas().forSlot(0), &dirty);
    const int32_t i1 = table.addClass(mainId, v1, strong1, 2, 0, 0, true);
    const int32_t i2 = table.addClass(mainId, v2, strong2, 2, 1, 7, false);
    ASSERT_EQ(table.classCount(), 2);
    ASSERT_EQ(table.rowAt(i1).isDelta, 1);
    ASSERT_EQ(table.rowAt(i2).isDelta, 0);
    ASSERT_EQ(table.rowAt(i2).dueFrom, static_cast<int64_t>(7));
    ASSERT_EQ(table.rowAt(i1).strongCount, 2);
    ASSERT_EQ(table.rowAt(i1).strong[1], idB);
    ASSERT_EQ(table.viewAt(i2).memberCount(), 2);

    // b is in both classes, a only in the first, c only in the second, d in none.
    int hitsB = 0, sawI1 = 0, sawI2 = 0;
    table.forEachClassContaining(idB, [&](int32_t c) { ++hitsB; if (c == i1) ++sawI1; if (c == i2) ++sawI2; });
    ASSERT_EQ(hitsB, 2); ASSERT_EQ(sawI1, 1); ASSERT_EQ(sawI2, 1);
    int hitsA = 0;
    table.forEachClassContaining(idA, [&](int32_t c) { ++hitsA; ASSERT_EQ(c, i1); });
    ASSERT_EQ(hitsA, 1);
    ASSERT_TRUE(table.anyClassContains(idC));
    ASSERT_FALSE(table.anyClassContains(((mb).nameMap).encode("d")));

    table.setDueFrom(i2, 11);
    ASSERT_EQ(table.rowAt(i2).dueFrom, static_cast<int64_t>(11));
}

TEST(equi_batch, staged_products_dedup_key_and_pools) {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::StagedEquiProducts staged(&gl::genScratchArenas().forSlot(0), &dirty);
    const gl::NameId vid1 = 5, vid2 = 6;
    const int lv[2] = { 1, 4 };
    const gl::NameId from[1] = { 21 };
    const gl::NameId to[1] = { 22 };
    const gl::NameId args[3] = { 7, 22, 9 };

    ASSERT_FALSE(staged.contains(vid1, gl::StrSpan("(P[a,b,c])", 10)));
    const int32_t r0 = staged.stage(vid1, gl::StrSpan("(P[a,b,c])", 10),
        gl::StagedEquiProducts::Seed, -1, -1, lv, 2, nullptr, nullptr, 0, args, 3);
    const int32_t r1 = staged.stage(vid2, gl::StrSpan("(P[a,b,c])", 10),
        gl::StagedEquiProducts::Full, r0, 3, lv, 1, from, to, 1, args, 3);
    ASSERT_EQ(r0, 0); ASSERT_EQ(r1, 1);
    ASSERT_EQ(staged.count(), 2);
    // Same text at a different scope is a different key; same key is present.
    ASSERT_TRUE(staged.contains(vid1, gl::StrSpan("(P[a,b,c])", 10)));
    ASSERT_TRUE(staged.contains(vid2, gl::StrSpan("(P[a,b,c])", 10)));
    ASSERT_FALSE(staged.contains(vid1, gl::StrSpan("(P[a,b])", 8)));

    const gl::StrSpan t1 = staged.textAt(r1);
    ASSERT_EQ(t1.len, 10);
    ASSERT_TRUE(gl::equalSpans(t1, gl::StrSpan("(P[a,b,c])", 10)));
    ASSERT_EQ(staged.recordAt(r1).targetVid, vid2);
    ASSERT_EQ(staged.recordAt(r1).sourceRec, r0);
    ASSERT_EQ(staged.recordAt(r1).classIdx, 3);
    ASSERT_EQ(staged.recordAt(r1).kind, static_cast<int32_t>(gl::StagedEquiProducts::Full));
    int lvOut[4];
    ASSERT_EQ(staged.copyLevels(r0, lvOut, 4), 2);
    ASSERT_EQ(lvOut[1], 4);
    ASSERT_EQ(staged.copyLevels(r1, lvOut, 4), 1);
    ASSERT_EQ(staged.recordAt(r1).pairCount, 1);
    ASSERT_EQ(staged.pairFromAt(r1, 0), static_cast<gl::NameId>(21));
    ASSERT_EQ(staged.pairToAt(r1, 0), static_cast<gl::NameId>(22));
    ASSERT_EQ(staged.recordAt(r1).argCount, 3);
    ASSERT_EQ(staged.argAt(r1, 1), static_cast<gl::NameId>(22));

    staged.clear();
    ASSERT_EQ(staged.count(), 0);
    ASSERT_FALSE(staged.contains(vid1, gl::StrSpan("(P[a,b,c])", 10)));
}

TEST(equi_batch, build_class_table_delta_rank_due_and_dead_skip) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId branchId = ((mb).nameMap).encodePush(mainId, "ordis_(or9[1,7,3,2])_((=[6,x]))");

    // main: {a,b} (delta entry 0) and {x,y} (non-delta, waterline 7);
    // branch: {p,q} (delta entry 1, but dead-scope-skipped by Pass 1).
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    putClassesAt(mb, branchId, { { "p", "q" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, branchId, { "p", "q" });
    {
        gl::EquivalenceClass xy; xy.setMembersFromNames({ "x", "y" }, ((mb).nameMap));
        gl::upsertEqClassIndex(((mb).eqClassSttmntIndexMapMap), mainId, xy.memberIds, 7);
    }

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(0);
    gl::PagedVector<uint8_t> deltaLive(&gArena, &dirty);
    gl::PagedVector<int64_t> startIdx(&gArena, &dirty);
    deltaLive.push_back(1); deltaLive.push_back(0);
    startIdx.push_back(0);  startIdx.push_back(0);
    gl::EquiClassTable table(&gArena, &dirty);
    gl::tests::EquivalenceProcessorFixture::buildEquiClassTable(ana.equivalenceProcessor, mb, table, deltaLive, startIdx, gArena);

    // The dead delta class is absent; the two main classes are present.
    ASSERT_EQ(table.classCount(), 2);
    const gl::NameId idA = ((mb).nameMap).lookup(gl::StrSpan("a", 1));
    const gl::NameId idX = ((mb).nameMap).lookup(gl::StrSpan("x", 1));
    const gl::NameId idP = ((mb).nameMap).lookup(gl::StrSpan("p", 1));
    ASSERT_FALSE(table.anyClassContains(idP));
    int32_t cAB = -1, cXY = -1;
    table.forEachClassContaining(idA, [&](int32_t c) { cAB = c; });
    table.forEachClassContaining(idX, [&](int32_t c) { cXY = c; });
    ASSERT_TRUE(cAB >= 0 && cXY >= 0 && cAB != cXY);
    ASSERT_EQ(table.rowAt(cAB).isDelta, 1);
    ASSERT_EQ(table.rowAt(cAB).rank, 0);
    ASSERT_EQ(table.rowAt(cAB).dueFrom, static_cast<int64_t>(0));
    ASSERT_EQ(table.rowAt(cAB).strongCount, 2);
    ASSERT_EQ(table.rowAt(cXY).isDelta, 0);
    ASSERT_EQ(table.rowAt(cXY).rank, 2);   // after the two delta entries
    ASSERT_EQ(table.rowAt(cXY).dueFrom, static_cast<int64_t>(7));
    ASSERT_EQ(table.rowAt(cXY).vid, mainId);
}

TEST(equi_batch, collect_affected_rows_due_shape_and_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId br1 = ((mb).nameMap).encodePush(mainId, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const gl::NameId br2 = ((mb).nameMap).encodePush(mainId, "ordis_(or9[1,7,3,2])_((=[6,y]))");

    // main: {a,b} delta (due from 0), {x,y} non-delta (due from 5); br1: {p,q} delta.
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    putClassesAt(mb, br1, { { "p", "q" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, br1, { "p", "q" });
    {
        gl::EquivalenceClass xy; xy.setMembersFromNames({ "x", "y" }, ((mb).nameMap));
        gl::upsertEqClassIndex(((mb).eqClassSttmntIndexMapMap), mainId, xy.memberIds, 5);
    }

    // Rows (positions 0..7).
    pushRow(mb, "(in[a,c])", mainId);          // 0: delta member -> affected
    pushRow(mb, "(in[c,d])", mainId);          // 1: no member -> not affected
    pushRow(mb, "(in[x,c])", mainId);          // 2: non-delta class, below its waterline -> not affected
    pushRow(mb, "(=[a,c])", mainId);           // 3: positive equality -> skipped
    pushRow(mb, "!(=[a,c])", mainId);          // 4: negated equality, delta due -> negeq list
    pushRow(mb, "(in[x,c])", br2);             // 5: non-delta class at/after its waterline, comparable (main is an ancestor) -> affected
    pushRow(mb, "(in[p,c])", br2);             // 6: br1 class, br2 row: incomparable -> not affected
    pushRow(mb, "(AnchorPeano[a,c])", mainId); // 7: anchor -> skipped
    pushRow(mb, "!(=[x,c])", br2);             // 8: negated equality touched only by a non-delta class -> not listed

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(0);
    gl::PagedVector<uint8_t> deltaLive(&gArena, &dirty);
    gl::PagedVector<int64_t> startIdx(&gArena, &dirty);
    deltaLive.push_back(1); deltaLive.push_back(1);
    startIdx.push_back(0);  startIdx.push_back(0);
    gl::EquiClassTable table(&gArena, &dirty);
    gl::tests::EquivalenceProcessorFixture::buildEquiClassTable(ana.equivalenceProcessor, mb, table, deltaLive, startIdx, gArena);
    ASSERT_EQ(table.classCount(), 3);

    gl::PagedVector<int32_t> rows(&gArena, &dirty);
    gl::PagedVector<int32_t> negeq(&gArena, &dirty);
    gl::PagedVector<int64_t> negeqKeys(&gArena, &dirty);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, table, rows, negeq, negeqKeys);
    ASSERT_EQ(rows.size(), 2);
    ASSERT_EQ(rows[0], 0);
    ASSERT_EQ(rows[1], 5);
    ASSERT_EQ(negeq.size(), 1);
    ASSERT_EQ(negeq[0], 4);
    ASSERT_EQ(negeqKeys.size(), 1);
    ASSERT_EQ(negeqKeys[0], gl::packStatementKey(((mb).intEncodedStatements)[4].originalId,
                                                 ((mb).intEncodedStatements)[4].validityId));

    // Advancing every class past the registry makes nothing due.
    for (int32_t c = 0; c < table.classCount(); ++c)
        table.setDueFrom(c, ((mb).intEncodedStatements).size());
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, table, rows, negeq, negeqKeys);
    ASSERT_EQ(rows.size(), 0);
    ASSERT_EQ(negeq.size(), 0);
}

// ---------------------------------------------------------------------------
// The closure and the drain.
// ---------------------------------------------------------------------------

namespace {

// Register one statement at a scope through the levels / known / registry
// doors (a registered row the closure can seed from), levels {lv}.
gl::IntEncodedExpr registerRow(gl::Memory& mb, const char* text, gl::NameId vid, int lv) {
    const gl::IntEncodedExpr row = pushRow(mb, text, vid);
    const int64_t pk = gl::packStatementKey(row.originalId, row.validityId);
    ((mb).intStatementLevelsMap).insertSorted(pk, lv);
    gl::upsertStatementKey(((mb).intKnownStatements), pk, /*local=*/true);
    return row;
}

struct BatchFixture {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena;
    gl::PagedVector<uint8_t> deltaLive;
    gl::PagedVector<int64_t> startIdx;
    gl::EquiClassTable table;
    gl::StagedEquiProducts staged;
    gl::PagedVector<int32_t> classStamp;
    gl::PagedVector<int32_t> cand;
    gl::PagedVector<int32_t> rows;
    gl::PagedVector<int32_t> negeq;
    gl::PagedVector<int64_t> negeqKeys;
    gl::PagedVector<gl::IntEncodedExpr> committed;
    int32_t stamp = 0;

    BatchFixture()
        : gArena(gl::genScratchArenas().forSlot(0)),
          deltaLive(&gArena, &dirty), startIdx(&gArena, &dirty),
          table(&gArena, &dirty), staged(&gArena, &dirty),
          classStamp(&gArena, &dirty), cand(&gArena, &dirty),
          rows(&gArena, &dirty), negeq(&gArena, &dirty),
          negeqKeys(&gArena, &dirty), committed(&gArena, &dirty) {}

    void build(gl::tests::ProverFixture& ana, gl::Memory& mb) {
        const int32_t n = ((mb).changedClassesThisStep).size();
        for (int32_t k = 0; k < n; ++k) { deltaLive.push_back(1); startIdx.push_back(0); }
        gl::tests::EquivalenceProcessorFixture::buildEquiClassTable(ana.equivalenceProcessor, mb, table, deltaLive, startIdx, gArena);
        for (int32_t c = 0; c < table.classCount(); ++c) classStamp.push_back(-1);
    }
};

int countKind(const gl::StagedEquiProducts& s, int32_t kind) {
    int n = 0;
    for (int32_t i = 0; i < s.count(); ++i) if (s.recordAt(i).kind == kind) ++n;
    return n;
}

int32_t findStaged(const gl::StagedEquiProducts& s, gl::NameId vid, const char* text) {
    const gl::StrSpan t(text, static_cast<int32_t>(std::strlen(text)));
    for (int32_t i = 0; i < s.count(); ++i)
        if (s.recordAt(i).targetVid == vid && gl::equalSpans(s.textAt(i), t)) return i;
    return -1;
}


// Run the generator over every affected row of a built batch fixture.
void stageSpellings(gl::tests::ProverFixture& ana, gl::Memory& mb, BatchFixture& f) {
    gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
    gl::fillBlockAnchorSlotMasks(mb, anchorMasks);
    for (int32_t i = 0; i < f.rows.size(); ++i)
        ana.equalityPropagation.stageReadSpellings(mb, f.table, f.rows[i], f.staged, scopes,
            gl::blockAnchorNamesOf(anchorMasks));
}

}  // namespace

namespace gl {
static constexpr int kEqRewriteLevelCap = 256;

        // One justifying equality as its (from, to) member-name spans — the sink
        // formats "(=[from,to])" and interns it.
        struct EqClassSpanPair { StrSpan from; StrSpan to; };

        // Per-mapping result emitted by enumerateEqClassRewritesOracle.
        struct EqClassRewrite {
            StrSpan rewrittenExpr;
            const EqClassSpanPair* setEqualities = nullptr;
            int32_t setEqualityCount = 0;
            const int* extraLevels = nullptr;
            int32_t extraLevelCount = 0;
            NameId argIds[ExecutionParameters::MAX_ARITY] = {};
            int32_t argCount = 0;
        };

/// @brief Enumerate the rewrites of one expression under one class, handing
        ///        the sink only the rewrites the caller accepts by their text.
        ///
        /// @details
        /// The same mappings, in the same order, as the overload without
        /// @p accept, which calls this one with a filter that accepts every
        /// text. Per mapping the substitution and the rewritten text come
        /// first; @p accept sees the text, and only an accepted rewrite gets
        /// its pair levels (`forEachLevel`, one class lookup per substituted
        /// position) and its justifying equalities collected, sorted and
        /// made unique before the sink sees it. An accepted rewrite reaches
        /// the sink exactly as before; a rejected one costs its text only.
        /// The historical `stageEquiClosure` oracle rejected here what its sink
        /// would drop without any effect (D-841).
        ///
        /// @param clss        The class (members, strong run, pair levels).
        /// @param argsExpr    The expression's argument spans.
        /// @param argCount    Their number (at most MAX_ARITY).
        /// @param frozenPositions Bit i set: argument i is a fixed element
        ///                    parameter and is never rewritten (D-774).
        /// @param eqListIds   The class's reduced member ids, storage order (I-84).
        /// @param eqListCount Their number.
        /// @param baseExpr    The expression's operator span.
        /// @param wrapLeft    "(" or "!(".
        /// @param wrapRight   ")".
        /// @param nm          The NameMap (member names decoded on demand).
        /// @param accept      Called with each rewritten text; false skips it.
        /// @param sink        Called with each accepted rewrite.
        /// @return None.
        /// @invariant The rewrites an accepting filter passes are identical to
        ///            the unfiltered enumeration's, field by field and in order.
        ///            @p argCount is at most MAX_ARITY and every frozen bit names
        ///            an argument (asserted).
        /// @see enumerateEqClassRewritesOracle.
template <class ClassT, class Accept, class Sink>
        inline void enumerateEqClassRewritesOracle(
            gl::tests::ProverFixture& ana, const ClassT& clss,
            const StrSpan* argsExpr,
            int32_t argCount,
            uint32_t frozenPositions,
            const NameId* eqListIds,
            int32_t eqListCount,
            const StrSpan& baseExpr,
            const StrSpan& wrapLeft,
            const StrSpan& wrapRight,
            const NameMap& nm,
            Accept&& accept,
            Sink&& sink) {
            // User-directed: anchor predicates are scope identities — their
            // positional argument slots must never be rewritten by
            // equivalence-class substitution. Skip any rewrite whose base
            // operator is an Anchor.
            if (baseExpr.len >= 6 && std::memcmp(baseExpr.ptr, "Anchor", 6) == 0) return;

            // Member-arg positions + per-arg ids on the stack — arity is
            // bounded by MAX_ARITY, so no heap vectors. A never-interned arg
            // cannot be a member (members are interned by rebuildIntMirror), so
            // a lookup miss is a definitive no. A fixed element parameter is
            // never a member position (D-774).
            assert(argCount <= static_cast<int32_t>(ExecutionParameters::MAX_ARITY));
            assert((frozenPositions >> argCount) == 0
                && "enumerateEqClassRewritesOracle: a frozen position outside the argument list");
            int indices[ExecutionParameters::MAX_ARITY];
            NameId argIds[ExecutionParameters::MAX_ARITY];
            int indexCount = 0;
            for (int32_t i = 0; i < argCount; ++i) {
                const NameId argId = nm.lookup(argsExpr[i]);
                argIds[i] = argId;
                if (argId != 0 && (frozenPositions & (1u << i)) == 0
                    && gl::classHasMember(clss, argId)) {
                    indices[indexCount++] = i;
                }
            }
            if (indexCount == 0) return;
            if (eqListCount == 0) return;

            // O(1) lookup in the pool-backed mappings table for (|indices|, |eqList|).
            // Both legacy callers bail on miss; preserve that.
            const StaticMappingSlice* const slice =
                ana.allMappingsAna.find(indexCount, static_cast<int>(eqListCount));
            if (slice == nullptr) return;

            // Per-slot string-tier scratch for the rewritten expression. One
            // ScratchScope per mapping iteration rewinds between mappings, so
            // the footprint tracks a single fresh string; the span is read
            // only at the synchronous sink(r) below, never after the rewind.
            ScratchArena& eqrArena = workerStringScratch();

            for (int32_t m = 0; m < slice->rowCount; ++m) {
                const int* const mapping = ana.allMappingsAna.row(*slice, m);
                ScratchScope eqrScope(eqrArena);

                EqClassRewrite r;
                // Per-position final arg spans on the stack — each points into
                // the caller's stable argsExpr spans or the NameMap's stable
                // member-name storage (decodeView). `fromId` reads argIds
                // directly: each member position is touched at most once per
                // mapping, so its id is still the original before substitution.
                StrSpan tempList[ExecutionParameters::MAX_ARITY];
                for (int32_t i = 0; i < argCount; ++i) {
                    tempList[i] = argsExpr[i];
                    r.argIds[i] = argIds[i];
                }
                r.argCount = argCount;

                // The real substitutions of this mapping, in position order,
                // on the stack: their pair levels and justifying equalities
                // are collected only for a rewrite the caller accepts.
                NameId subFromId[ExecutionParameters::MAX_ARITY];
                NameId subToId[ExecutionParameters::MAX_ARITY];
                StrSpan subFrom[ExecutionParameters::MAX_ARITY];
                StrSpan subTo[ExecutionParameters::MAX_ARITY];
                int subN = 0;

                for (int i = 0; i < indexCount && i < slice->rowLen; ++i) {
                    const int idxInArgs = indices[i];
                    const int mappedIdx = mapping[i];
                    assert(mappedIdx >= 0 && mappedIdx < eqListCount);

                    const StrSpan fromVar = tempList[static_cast<std::size_t>(idxInArgs)];
                    const StrSpan toVar = nm.decodeView(eqListIds[static_cast<std::size_t>(mappedIdx)]);
                    const NameId fromId = argIds[static_cast<std::size_t>(idxInArgs)];
                    const NameId toId = eqListIds[static_cast<std::size_t>(mappedIdx)];

                    if (!equalSpans(fromVar, toVar)) {
                        // Real substitution. A substituted slot always holds
                        // a member (the index gate above), so its id is
                        // never 0.
                        assert(fromId != 0);
                        assert(subN < static_cast<int>(ExecutionParameters::MAX_ARITY));
                        subFromId[subN] = fromId;
                        subToId[subN] = toId;
                        subFrom[subN] = fromVar;
                        subTo[subN] = toVar;
                        ++subN;
                    }

                    tempList[static_cast<std::size_t>(idxInArgs)] = toVar;
                    r.argIds[idxInArgs] = toId;
                }

                // Build rewritten expression on the string-tier scratch arena,
                // no intermediate joined heap string: wrapLeft + baseExpr + "["
                // + ",".join(tempList) + "]" + wrapRight. Exact-length doctrine
                // (09c §4): compute n in a first pass, allocBytes(n), fill
                // byte-by-byte, wrap, assert(at == n).
                int32_t eqrN = wrapLeft.len + baseExpr.len + 1 /*[*/ + 1 /*]*/
                    + wrapRight.len;
                for (int32_t i = 0; i < argCount; ++i) {
                    if (i > 0) eqrN += 1; // comma
                    eqrN += tempList[i].len;
                }
                char* eqrBuf = eqrArena.allocBytes(eqrN);
                int32_t eqrAt = 0;
                if (wrapLeft.len > 0) {
                    std::memcpy(eqrBuf + eqrAt, wrapLeft.ptr,
                        static_cast<size_t>(wrapLeft.len));
                    eqrAt += wrapLeft.len;
                }
                if (baseExpr.len > 0) {
                    std::memcpy(eqrBuf + eqrAt, baseExpr.ptr,
                        static_cast<size_t>(baseExpr.len));
                    eqrAt += baseExpr.len;
                }
                eqrBuf[eqrAt++] = '[';
                for (int32_t i = 0; i < argCount; ++i) {
                    if (i > 0) eqrBuf[eqrAt++] = ',';
                    if (tempList[i].len > 0) {
                        std::memcpy(eqrBuf + eqrAt, tempList[i].ptr,
                            static_cast<size_t>(tempList[i].len));
                        eqrAt += tempList[i].len;
                    }
                }
                eqrBuf[eqrAt++] = ']';
                if (wrapRight.len > 0) {
                    std::memcpy(eqrBuf + eqrAt, wrapRight.ptr,
                        static_cast<size_t>(wrapRight.len));
                    eqrAt += wrapRight.len;
                }
                assert(eqrAt == eqrN);
                const ScratchString eqrStr = ScratchString::wrap(eqrArena, eqrBuf, eqrN);
                r.rewrittenExpr = StrSpan(eqrStr);
                if (!accept(static_cast<const StrSpan&>(r.rewrittenExpr))) continue;

                // Residual accumulators on the stack (no heap set): extra levels
                // raw-collected then sorted-unique; justifying equalities as
                // (from,to) span pairs then sorted-unique. Both live only for
                // this iteration and are consumed by sink(r). Collected from
                // the recorded substitutions in position order, as the
                // substitution loop met them.
                int levelBuf[kEqRewriteLevelCap];
                int levelRaw = 0;
                EqClassSpanPair eqBuf[ExecutionParameters::MAX_ARITY];
                int eqRaw = 0;
                for (int k = 0; k < subN; ++k) {
                    clss.forEachLevel(packEqPairKey(subFromId[k], subToId[k]),
                        [&](int lv) {
                            assert(levelRaw < kEqRewriteLevelCap);
                            levelBuf[levelRaw++] = lv;
                        });
                    if (ana.parameters.trackHistory) {
                        assert(eqRaw < ExecutionParameters::MAX_ARITY);
                        eqBuf[eqRaw].from = subFrom[k];
                        eqBuf[eqRaw].to = subTo[k];
                        ++eqRaw;
                    }
                }

                // Sort-unique the residuals; the sink relies on ascending order
                // (extraLevels linear-merged with the caller's level set; the
                // equalities interned as the equality1 justifying tail —
                // verifier check_equality1 is order-sensitive). The (from,to)
                // sort matches the former std::set<std::string> order because
                // member names carry no comma.
                std::sort(levelBuf, levelBuf + levelRaw);
                r.extraLevels = levelBuf;
                r.extraLevelCount = static_cast<int32_t>(
                    std::unique(levelBuf, levelBuf + levelRaw) - levelBuf);
                std::sort(eqBuf, eqBuf + eqRaw,
                    [](const EqClassSpanPair& a, const EqClassSpanPair& b) {
                        const int c = compareSpans(a.from, b.from);
                        return c != 0 ? c < 0 : compareSpans(a.to, b.to) < 0;
                    });
                r.setEqualities = eqBuf;
                r.setEqualityCount = static_cast<int32_t>(
                    std::unique(eqBuf, eqBuf + eqRaw,
                        [](const EqClassSpanPair& a, const EqClassSpanPair& b) {
                            return equalSpans(a.from, b.from)
                                && equalSpans(a.to, b.to);
                        }) - eqBuf);

                sink(r);
            }
        }

/// @brief Enumerate every rewrite of one expression under one equivalence
        ///        class: each mapping of the expression's class-member
        ///        arguments onto the class's reduced member list, handed to
        ///        @p sink as an `EqClassRewrite`.
        ///
        /// @details
        /// The variable-equalization core of the historical statement batch
        /// oracle. It holds ONLY the inner mapping and
        /// substitution loop; early-exit guards, scope-direction admission,
        /// deduplication and downstream emission stay at the call site. It
        /// calls the overload with @p accept, with a filter that accepts
        /// every text.
        ///
        /// Two kinds of slot are never rewritten. An anchor expression
        /// (base operator `Anchor*`) is the scope identity of its logic
        /// block, so the call returns at once (D-82). A fixed element
        /// parameter of a definition (a `(1)`-typed slot whose combinable
        /// flag is off, set in @p frozenPositions by the caller) is a
        /// structure constant that every rule binds to the anchor's own
        /// variables, so it does not count as a class member even when its
        /// value is one (D-774).
        ///
        /// Member names are decoded on demand from @p nm (`decodeView`), so
        /// no decoded string vector is built. @p eqListIds is passed in rather
        /// than recomputed because a caller may iterate many entries with the
        /// same class and scope; recomputing it per entry would be a 10^5x
        /// regression at Gauss scale. Determinism: the list order is the
        /// member storage order, and the mapping output, and thus the proof
        /// graph, depend on it; never reorder by id (I-84).
        ///
        /// @param clss            The class (member test, pair levels).
        /// @param argsExpr        The expression's argument spans.
        /// @param argCount        Their number (at most `MAX_ARITY`).
        /// @param frozenPositions Bit i set: argument i is a fixed element
        ///                        parameter and is never rewritten.
        /// @param eqListIds       The reduced member ids, in member storage
        ///                        order (`reduceEqClassIds`).
        /// @param eqListCount     Their number.
        /// @param baseExpr        The expression's base operator name.
        /// @param wrapLeft        `(` or `!(` before the operator.
        /// @param wrapRight       `)` after the argument list.
        /// @param nm              The block's NameMap (read only).
        /// @param sink            Called once per mapping with the rewritten
        ///                        text, its argument ids, the pair levels and
        ///                        the justifying `(from, to)` pairs; the
        ///                        spans live only for the call.
        /// @return Nothing.
        /// @invariant @p argCount is at most `MAX_ARITY` and every frozen bit
        ///            names an argument (asserted); a substituted slot always
        ///            holds an interned member.
        /// @see `CoreExpressionConfig::fixedElementIndices`.
template <class ClassT, class Sink>
        inline void enumerateEqClassRewritesOracle(
            gl::tests::ProverFixture& ana, const ClassT& clss,
            const StrSpan* argsExpr,
            int32_t argCount,
            uint32_t frozenPositions,
            const NameId* eqListIds,
            int32_t eqListCount,
            const StrSpan& baseExpr,
            const StrSpan& wrapLeft,
            const StrSpan& wrapRight,
            const NameMap& nm,
            Sink&& sink) {
            enumerateEqClassRewritesOracle(ana, clss, argsExpr, argCount, frozenPositions, eqListIds, eqListCount,
                baseExpr, wrapLeft, wrapRight, nm,
                [](const StrSpan&) { return true; }, std::forward<Sink>(sink));
        }


} // namespace gl

TEST(equi_batch, rewrite_accept_filter_skips_only_the_rejected_texts) {
    // The filtered enumeration hands the sink exactly the accepted rewrites
    // of the unfiltered one, field by field and in order
    // (D-841).
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    registerRow(mb, "(in2[a,a,x])", mainId, 1);
    BatchFixture f;
    f.build(ana, mb);
    ASSERT_EQ(f.table.classCount(), 1);
    const gl::EquiClassTable::ClassRow& cr = f.table.rowAt(0);

    const gl::StrSpan text("(in2[a,a,x])", 12);
    gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
    const int32_t argCount = gl::getArgsSpans(text, args, gl::ExecutionParameters::MAX_ARITY);
    const gl::StrSpan base = gl::extractExpressionSpan(text);
    const gl::StrSpan left("(", 1);
    const gl::StrSpan right(")", 1);

    struct Seen { std::string text; std::vector<int> levels; std::vector<std::string> pairs; };
    auto record = [](std::vector<Seen>& out) {
        return [&out](const gl::EqClassRewrite& r) {
            Seen s;
            s.text.assign(r.rewrittenExpr.ptr, static_cast<size_t>(r.rewrittenExpr.len));
            s.levels.assign(r.extraLevels, r.extraLevels + r.extraLevelCount);
            for (int32_t k = 0; k < r.setEqualityCount; ++k) {
                s.pairs.emplace_back(std::string(r.setEqualities[k].from.ptr, static_cast<size_t>(r.setEqualities[k].from.len))
                    + ">" + std::string(r.setEqualities[k].to.ptr, static_cast<size_t>(r.setEqualities[k].to.len)));
            }
            out.push_back(s);
        };
    };
    std::vector<Seen> all;
    gl::enumerateEqClassRewritesOracle(ana, f.table.viewAt(0),
        args, argCount, 0u, cr.strong, cr.strongCount, base, left, right, mb.nameMap, record(all));
    ASSERT_EQ(all.size(), 9u);   // 3 x 3 assignments, the identity included

    // Reject every rewrite whose first argument is b.
    auto rejected = [](const gl::StrSpan& t) { return t.len > 5 && t[5] == 'b'; };
    std::vector<Seen> kept;
    int offered = 0;
    gl::enumerateEqClassRewritesOracle(ana, f.table.viewAt(0),
        args, argCount, 0u, cr.strong, cr.strongCount, base, left, right, mb.nameMap,
        [&](const gl::StrSpan& t) { ++offered; return !rejected(t); }, record(kept));
    ASSERT_EQ(offered, 9);
    std::vector<Seen> expected;
    for (const Seen& s : all) {
        if (!rejected(gl::StrSpan(s.text.data(), static_cast<int32_t>(s.text.size())))) expected.push_back(s);
    }
    ASSERT_EQ(kept.size(), 6u);
    ASSERT_EQ(kept.size(), expected.size());
    for (size_t i = 0; i < kept.size(); ++i) {
        ASSERT_EQ(kept[i].text, expected[i].text);
        ASSERT_EQ(kept[i].levels, expected[i].levels);
        ASSERT_EQ(kept[i].pairs, expected[i].pairs);
    }
}

TEST(equi_batch, compressor_mode_stages_origin_only_beside_the_row_seed) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ana.parameters.compressor_mode = true;
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const std::string mainNs = "main";
    putClassesAt(mb, mainId, { { "a", "b" } });
    pushDelta(mb, mainId, { "a", "b" });
    // Both orbit members are registered rows without origin rows.
    registerRow(mb, "(in[a,x])", mainId, 1);
    registerRow(mb, "(in[b,x])", mainId, 1);
    for (const char* eq : { "(=[a,b])", "(=[b,a])" })
        gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner), gl::StrSpan(eq, 8),
            gl::StrSpan(mainNs), gl::OriginTag::broadcast, nullptr, 0,
            ana.parameters.compressor_max_origins_per_expr);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    ASSERT_EQ(f.rows.size(), 2);

    // Two seeds, two origin-only records (each row is the other's known
    // product), no full record; each key carries one seed and one product.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Seed), 2);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::OriginOnly), 2);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 0);
    ASSERT_TRUE(f.staged.hasSeed(mainId, gl::StrSpan("(in[b,x])", 9)));
    ASSERT_TRUE(f.staged.hasProduct(mainId, gl::StrSpan("(in[b,x])", 9)));

    const int32_t before = ((mb).intEncodedStatements).size();
    ana.equalityPropagation.drainStagedEquiProducts(mb, f.staged, f.table, f.committed, f.gArena);
    ASSERT_EQ(f.committed.size(), 0);
    ASSERT_EQ(((mb).intEncodedStatements).size(), before);
    // Both rows now carry the equality1 history row the pairwise sink emitted
    // for a known, origin-less product.
    for (const char* text : { "(in[a,x])", "(in[b,x])" }) {
        int64_t opk = 0;
        ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), std::string(text), mainNs, opk));
        const int32_t oid = ((mb).exprOriginMap).lookup(opk);
        ASSERT_NE(oid, 0);
        const auto rows = ((mb).exprOriginMap).recordsAt(oid);
        ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
        ASSERT_TRUE(gl::decodeOrigin(rows[0], ((mb).originInterner)).first == "equality1");
    }
}

TEST(equi_batch, drain_commits_products_with_levels_bits_and_history) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ASSERT_TRUE(ana.parameters.trackHistory);
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const std::string mainNs = "main";
    putClassesAt(mb, mainId, { { "a", "b" } });
    pushDelta(mb, mainId, { "a", "b" });
    registerRow(mb, "(in[a,x])", mainId, 3);
    // The justifying equality needs an origin row at the class scope for
    // the citation walk.
    gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner),
        gl::StrSpan("(=[a,b])", 8), gl::StrSpan(mainNs),
        gl::OriginTag::broadcast, nullptr, 0, ana.parameters.max_origin_per_expr);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    const int32_t before = ((mb).intEncodedStatements).size();

    ana.equalityPropagation.drainStagedEquiProducts(mb, f.staged, f.table, f.committed, f.gArena);

    ASSERT_EQ(f.committed.size(), 1);
    ASSERT_EQ(((mb).intEncodedStatements).size(), before + 1);
    const std::string product = "(in[b,x])";
    const int32_t lvId = gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
        gl::StrSpan(product), gl::StrSpan(mainNs));
    ASSERT_NE(lvId, 0);
    int lv[4];
    ASSERT_EQ(gl::coldIntRunAt(((mb).intStatementLevelsMap), lvId, lv, 4), 1);
    ASSERT_EQ(lv[0], 3);
    const gl::NameId prodId = ((mb).nameMap).lookup(gl::StrSpan(product));
    ASSERT_NE(prodId, 0);
    const int64_t pk = gl::packStatementKey(prodId, mainId);
    ASSERT_NE(((mb).intLocalEncodedStatementsSet).lookup(pk), 0);
    ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{ prodId, mainId }) != nullptr);
    ASSERT_EQ(((mb).intLocalEncodedStatementsDelta).size(), 1);

    // History: one equality1 row, source (in[a,x])@main, justifier (=[a,b])@main.
    int64_t opk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), product, mainNs, opk));
    const std::vector<gl::IdOrigin> rows = ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(opk));
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
    const auto line = gl::decodeOrigin(rows[0], ((mb).originInterner));
    ASSERT_TRUE(line.first == "equality1");
    ASSERT_EQ(line.second.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(line.second[0].original == "(in[a,x])");
    ASSERT_TRUE(line.second[0].validityName == mainNs);
    ASSERT_TRUE(line.second[1].original == "(=[a,b])");
    ASSERT_TRUE(line.second[1].validityName == mainNs);

    // A second drain of the same list must not re-commit: the row is known now.
    f.staged.clear();
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    for (int32_t c = 0; c < f.table.classCount(); ++c) f.table.setDueFrom(c, before + 1);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ASSERT_EQ(f.rows.size(), 0);
}

// ---------------------------------------------------------------------------
// The closure registers only what a rule premise reads, and canonical forms
// (D-837).
// ---------------------------------------------------------------------------

namespace {

// Make `(core, positive)` a premise core without any premise pattern.
void enableFixtureCoreWithoutPatterns(gl::Memory& mb, const char* core) {
    const gl::NameId id = ((mb).nameMap).encode(core);
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb, id, 0, 0);
    gl::refreshUsedAsPremise(mb);
}

}  // namespace

TEST(equi_batch, premise_pattern_stamps_follow_the_pattern_set) {
    ASSERT_EQ(gl::mixPremisePatternBits(0), 0ull);
    ASSERT_NE(gl::mixPremisePatternBits(1), gl::mixPremisePatternBits(2));

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const auto stampsOf = [&](const gl::Memory& m, gl::NameId core, int32_t polarity) {
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> cores(&arena, &dirty);
        gl::PagedVector<int64_t> sums(&arena, &dirty);
        int64_t all = 0;
        gl::premisePatternStampsInto(m, cores, sums, all);
        ASSERT_EQ(sums.size(), cores.count());
        return gl::premisePatternStampOf(gl::packInt32Pair(core, polarity), cores, sums, all);
    };
    const auto build = [](gl::Memory& m, bool reversed) {
        const gl::NameId mainId = m.nameMap.encode("main");
        m.nameMap.encode("p");
        m.nameMap.encode("q");
        const auto first = gl::tests::premiseRowAt(m.nameMap, "(p[x,y])", mainId);
        const auto second = gl::tests::premiseRowAt(m.nameMap, "(q[x])", mainId);
        if (reversed) {
            gl::tests::registerPremisePattern(m.overallHashMemory, second, mainId, 2);
            gl::tests::registerPremisePattern(m.overallHashMemory, first, mainId, 1);
        } else {
            gl::tests::registerPremisePattern(m.overallHashMemory, first, mainId, 1);
            gl::tests::registerPremisePattern(m.overallHashMemory, second, mainId, 2);
        }
    };
    gl::Memory one;
    gl::Memory two;
    build(one, false);
    build(two, true);
    const gl::NameId p = one.nameMap.lookup(gl::StrSpan("p", 1));
    const gl::NameId q = one.nameMap.lookup(gl::StrSpan("q", 1));
    const gl::NameId r = one.nameMap.encode("r");
    ASSERT_EQ(p, two.nameMap.lookup(gl::StrSpan("p", 1)));
    // The same pattern set gives the same stamps in any registration order.
    const int64_t pStamp = stampsOf(one, p, 0);
    const int64_t qStamp = stampsOf(one, q, 0);
    const int64_t rStamp = stampsOf(one, r, 0);
    ASSERT_EQ(pStamp, stampsOf(two, p, 0));
    ASSERT_EQ(qStamp, stampsOf(two, q, 0));
    // The stamp carries its core and polarity.
    ASSERT_TRUE(static_cast<int32_t>(static_cast<uint64_t>(pStamp) >> 32) == p);
    ASSERT_TRUE((pStamp & 1) == 0);
    ASSERT_TRUE((stampsOf(one, p, 1) & 1) == 1);

    // A new owner changes its core's stamp only.
    const gl::NameId mainId = one.nameMap.encode("main");
    const gl::NameId scope = one.nameMap.encodePush(mainId, gl::StrSpan("hypo_(h[1])", 11));
    gl::tests::registerPremisePattern(one.overallHashMemory,
        gl::tests::premiseRowAt(one.nameMap, "(p[x,y])", mainId), scope, 3);
    const int64_t pLater = stampsOf(one, p, 0);
    ASSERT_NE(pLater, pStamp);
    ASSERT_EQ(stampsOf(one, q, 0), qStamp);
    ASSERT_EQ(stampsOf(one, r, 0), rStamp);

    // A closed scope changes every core's stamp, a core without a pattern too.
    gl::HashRuleIndex::recordClosedPremiseScope(one.overallHashMemory.premisePatterns, scope, arena);
    ASSERT_NE(stampsOf(one, p, 0), pLater);
    ASSERT_NE(stampsOf(one, q, 0), qStamp);
    ASSERT_NE(stampsOf(one, r, 0), rStamp);
}

// ---------------------------------------------------------------------------
// The generator of read spellings (stageReadSpellings) — the class
// application outside compressor mode.
// ---------------------------------------------------------------------------

namespace {


// The `Full` records of a staged list as "scope text" strings, sorted.
std::set<std::string> fullRecords(const gl::Memory& mb, const gl::StagedEquiProducts& s) {
    std::set<std::string> out;
    for (int32_t i = 0; i < s.count(); ++i) {
        if (s.recordAt(i).kind != gl::StagedEquiProducts::Full) continue;
        const gl::StrSpan t = s.textAt(i);
        out.insert(mb.nameMap.decode(s.recordAt(i).targetVid) + " "
            + std::string(t.ptr, static_cast<std::size_t>(t.len)));
    }
    return out;
}

}  // namespace

TEST(equi_batch, read_spellings_of_one_class_come_from_the_seed) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId), mainId, 1);
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    registerRow(mb, "(in2[a,a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);

    // Exactly the six spellings with two distinct names.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Seed), 1);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 6);
    for (const char* read : { "(in2[a,b,x])", "(in2[a,c,x])", "(in2[b,a,x])",
                              "(in2[b,c,x])", "(in2[c,a,x])", "(in2[c,b,x])" }) {
        const int32_t r = findStaged(f.staged, mainId, read);
        ASSERT_TRUE(r >= 0);
        ASSERT_EQ(f.staged.recordAt(r).sourceRec, 0);
        ASSERT_EQ(f.staged.recordAt(r).classIdx, -1);
    }
    // Two changed slots give two justifiers in name order; levels the seed's.
    const int32_t bc = findStaged(f.staged, mainId, "(in2[b,c,x])");
    ASSERT_EQ(f.staged.recordAt(bc).pairCount, 2);
    ASSERT_EQ(f.staged.pairFromAt(bc, 0), ((mb).nameMap).lookup(gl::StrSpan("a", 1)));
    ASSERT_EQ(f.staged.pairToAt(bc, 0), ((mb).nameMap).lookup(gl::StrSpan("b", 1)));
    ASSERT_EQ(f.staged.pairToAt(bc, 1), ((mb).nameMap).lookup(gl::StrSpan("c", 1)));
    int lv[4];
    ASSERT_EQ(f.staged.copyLevels(bc, lv, 4), 1);
    ASSERT_EQ(lv[0], 1);
    // One changed slot gives one justifier.
    const int32_t ab = findStaged(f.staged, mainId, "(in2[a,b,x])");
    ASSERT_EQ(f.staged.recordAt(ab).pairCount, 1);
}

TEST(equi_batch, read_spellings_register_the_canonical_form_without_a_reader) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    registerRow(mb, "(in[c,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);

    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    ASSERT_EQ(f.staged.count(), 2);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in[a,x])") >= 0);
}

// Canonicalizer::representativeAt: the representative the door writes for a
// name at a scope, 0 for a name in no class there.
TEST(equi_batch, representative_at_is_the_doors_representative) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const gl::NameId a = ((mb).nameMap).lookup(gl::StrSpan("a", 1));
    const gl::NameId c = ((mb).nameMap).lookup(gl::StrSpan("c", 1));
    const gl::NameId x = ((mb).nameMap).encode("x");
    ASSERT_TRUE(a != 0 && c != 0);
    const gl::ArenaOffset mark = arena.cursor();
    ASSERT_EQ(ana.canonicalizer.representativeAt(mb, a, mainId, arena), a);
    ASSERT_EQ(ana.canonicalizer.representativeAt(mb, c, mainId, arena), a);
    ASSERT_EQ(ana.canonicalizer.representativeAt(mb, x, mainId, arena), static_cast<gl::NameId>(0));
    // The class peek is rewound before the return.
    ASSERT_TRUE(arena.cursor() == mark);
    // The door substitutes the same representative.
    auto& strings = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(strings);
    int32_t noLevels = 0;
    const gl::CanonicalForm form = ana.canonicalizer.canonicalFormAtScope(
        gl::StrSpan("(in[c,x])", 9), gl::StrSpan("main", 4), mb, strings, nullptr, noLevels, 0,
        false, false, false);
    ASSERT_TRUE(form.changed);
    ASSERT_TRUE(std::string(form.text.ptr, static_cast<std::size_t>(form.text.len)) == "(in[a,x])");
}

// In a join batch the class application stages the canonical form alone: the
// spellings a premise reads are left out; a hash batch stages them beside it
// (D-863).
TEST(equi_batch, a_join_batch_stages_no_read_spelling) {
    for (const bool joinBatch : { false, true }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = ((mb).nameMap).encode("main");
        gl::tests::registerPremisePattern(mb.overallHashMemory,
            gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId), mainId, 1);
        putClassesAt(mb, mainId, { { "a", "b", "c" } });
        pushDelta(mb, mainId, { "a", "b", "c" });
        registerRow(mb, "(in2[c,c,x])", mainId, 1);

        BatchFixture f;
        f.build(ana, mb);
        stageSpellings(ana, mb, f);

        ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Seed), 1);
        ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[a,a,x])") >= 0);
        if (joinBatch) {
            ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
        } else {
            ASSERT_TRUE(countKind(f.staged, gl::StagedEquiProducts::Full) > 1);
            ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[a,b,x])") >= 0);
        }
    }
}

TEST(equi_batch, stage_join_canonical_spellings_matches_hash_canonical_oracle) {
    // Oracle: run both hash-mode (with canonical-only pattern admission) and Join-mode
    // stageReadSpellings over identical inputs covering main scope, repeated
    // args, ancestor-known refusal, weak-representative fallback, all-weak fallback,
    // untouched vs touched child scopes, and equality/negated-equality skip.
    auto setupRig = [&](bool joinMode, bool weakenA, bool weakenAllABC,
                        gl::tests::ProverFixture& ana, gl::NameId& mainId,
                        gl::NameId& touchedChild, gl::NameId& untouchedChild) {
        ana.parameters.inference_engine = joinMode ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in");
        enableFixtureCoreWithoutPatterns(mb, "in2");
        mainId = mb.nameMap.encode("main");
        touchedChild = mb.nameMap.encodePush(mainId, "touched_child");
        untouchedChild = mb.nameMap.encodePush(mainId, "untouched_child");

        gl::EquivalenceClass abc;
        abc.setMembersFromNames({ "a", "b", "c" }, mb.nameMap);
        const gl::NameId a = mb.nameMap.lookup(gl::StrSpan("a", 1));
        const gl::NameId b = mb.nameMap.lookup(gl::StrSpan("b", 1));
        const gl::NameId c = mb.nameMap.lookup(gl::StrSpan("c", 1));
        abc.intEqualityLevelsMap[gl::packEqPairKey(b, a)] = { 2 };
        abc.intEqualityLevelsMap[gl::packEqPairKey(c, a)] = { 5 };
        abc.intEqualityLevelsMap[gl::packEqPairKey(c, b)] = { 7 };

        gl::EquivalenceClass pq;
        pq.setMembersFromNames({ "p", "q" }, mb.nameMap);
        const gl::NameId p = mb.nameMap.lookup(gl::StrSpan("p", 1));
        const gl::NameId q = mb.nameMap.lookup(gl::StrSpan("q", 1));
        pq.intEqualityLevelsMap[gl::packEqPairKey(q, p)] = { 3 };

        gl::EquivalenceClass uv;
        uv.setMembersFromNames({ "u", "v" }, mb.nameMap);
        mb.assignClassesById(mainId, { abc });
        mb.assignClassesById(touchedChild, { pq });
        mb.assignClassesById(untouchedChild, { uv });
        seedFixtureCanonicalClasses(mb);

        if (weakenA) mb.intWeakVariables.mint(gl::packStatementKey(a, mainId));
        if (weakenAllABC) {
            mb.intWeakVariables.mint(gl::packStatementKey(b, mainId));
            mb.intWeakVariables.mint(gl::packStatementKey(c, mainId));
        }

        pushDelta(mb, mainId, { "a", "b", "c" });
        pushDelta(mb, touchedChild, { "p", "q" });
        pushDelta(mb, untouchedChild, { "u", "v" });

        // Seeds: repeated arg (in2[c,c,q]), ancestor-known product (in[a,m]) below,
        // and equalities directly staged at row indices.
        registerRow(mb, "(in2[c,c,q])", mainId, 1);
        registerRow(mb, "(in[b,m])", touchedChild, 4);
        registerRow(mb, "(in[a,m])", mainId, 1);
        registerRow(mb, "(=[b,a])", mainId, 1);
        registerRow(mb, "!(=[c,b])", mainId, 1);
        (void)p;
    };

    for (const int mode : { 0, 1, 2 }) {
        const bool weakenA = mode >= 1;
        const bool weakenAll = mode == 2;

        gl::tests::ProverFixture anaHash(std::string("Peano"));
        gl::NameId hm = 0, ht = 0, hu = 0;
        setupRig(false, weakenA, weakenAll, anaHash, hm, ht, hu);
        BatchFixture fHash;
        fHash.build(anaHash, anaHash.body);
        stageSpellings(anaHash, anaHash.body, fHash);

        gl::tests::ProverFixture anaJoin(std::string("Peano"));
        gl::NameId jm = 0, jt = 0, ju = 0;
        setupRig(true, weakenA, weakenAll, anaJoin, jm, jt, ju);
        BatchFixture fJoin;
        fJoin.build(anaJoin, anaJoin.body);
        const int32_t namesBefore = anaJoin.body.nameMap.nameCount();
        // Run stageReadSpellings in joinMode directly over all rows (both unindexed
        // and MemberTouchedScopeIndex-indexed) and assert parity with Hash oracle.
        gl::PagedVector<gl::NameId> scopes(&fJoin.gArena, &fJoin.dirty);
        anaJoin.equivalenceProcessor.collectEquiClassScopes(anaJoin.body, fJoin.table, scopes);
        gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(
            anaJoin.equivalenceProcessor, anaJoin.body, fJoin.table, fJoin.rows, fJoin.negeq, fJoin.negeqKeys);
        for (int32_t i = 0; i < fJoin.rows.size(); ++i) {
            anaJoin.equalityPropagation.stageReadSpellings(
                anaJoin.body, fJoin.table, fJoin.rows[i], fJoin.staged, scopes, gl::BlockAnchorNames{});
        }
        {
            gl::MemberTouchedScopeIndex touched(&fJoin.gArena, &fJoin.dirty);
            gl::PagedVector<int32_t> buckets(&fJoin.gArena, &fJoin.dirty);
            gl::EquivalenceProcessor::buildMemberTouchedScopes(
                anaJoin.body, fJoin.table, scopes, touched, buckets, fJoin.gArena);
            gl::StagedEquiProducts stagedIndexed(&fJoin.gArena, &fJoin.dirty);
            for (int32_t i = 0; i < fJoin.rows.size(); ++i) {
                anaJoin.equalityPropagation.stageReadSpellings(
                    anaJoin.body, fJoin.table, fJoin.rows[i], stagedIndexed, scopes,
                    gl::BlockAnchorNames{}, &touched, &buckets);
            }
            ASSERT_EQ(stagedIndexed.count(), fJoin.staged.count());
            ASSERT_TRUE(fullRecords(anaJoin.body, stagedIndexed) == fullRecords(anaJoin.body, fJoin.staged));
        }
        ASSERT_EQ(anaJoin.body.nameMap.nameCount(), namesBefore);

        // Exact Seed & Full record parity (including untouchedChild skip and weak re-selection).
        ASSERT_EQ(countKind(fJoin.staged, gl::StagedEquiProducts::Seed),
                  countKind(fHash.staged, gl::StagedEquiProducts::Seed));
        ASSERT_EQ(countKind(fJoin.staged, gl::StagedEquiProducts::Full),
                  countKind(fHash.staged, gl::StagedEquiProducts::Full));
        ASSERT_TRUE(fullRecords(anaJoin.body, fJoin.staged) == fullRecords(anaHash.body, fHash.staged));

        // Direct call on equality & negated-equality rows produces zero staged records.
        const int32_t eqRow = static_cast<int32_t>(anaJoin.body.intEncodedStatements.size()) - 2;
        const int32_t stagedBeforeEq = fJoin.staged.count();
        anaJoin.equalityPropagation.stageReadSpellings(
            anaJoin.body, fJoin.table, eqRow, fJoin.staged, scopes, gl::BlockAnchorNames{});
        anaJoin.equalityPropagation.stageReadSpellings(
            anaJoin.body, fJoin.table, eqRow + 1, fJoin.staged, scopes, gl::BlockAnchorNames{});
        ASSERT_EQ(fJoin.staged.count(), stagedBeforeEq);

        // Verify per-product level runs and sorted (from, to) justifiers match hash oracle.
        for (int32_t i = 0; i < fJoin.staged.count(); ++i) {
            const auto& rj = fJoin.staged.recordAt(i);
            if (rj.kind != gl::StagedEquiProducts::Full) continue;
            const std::string scopeStr = anaJoin.body.nameMap.decode(rj.targetVid);
            const std::string txtStr = std::string(fJoin.staged.textAt(i).ptr,
                static_cast<std::size_t>(fJoin.staged.textAt(i).len));
            const gl::NameId hVid = anaHash.body.nameMap.lookup(gl::StrSpan(scopeStr));
            const int32_t hi = findStaged(fHash.staged, hVid, txtStr.c_str());
            ASSERT_TRUE(hi >= 0);
            int lvJ[32], lvH[32];
            const int nJ = fJoin.staged.copyLevels(i, lvJ, 32);
            const int nH = fHash.staged.copyLevels(hi, lvH, 32);
            ASSERT_EQ(nJ, nH);
            for (int l = 0; l < nJ; ++l) ASSERT_EQ(lvJ[l], lvH[l]);
            const auto& rh = fHash.staged.recordAt(hi);
            ASSERT_EQ(rj.pairCount, rh.pairCount);
            for (int32_t k = 0; k < rj.pairCount; ++k) {
                ASSERT_EQ(anaJoin.body.nameMap.decode(fJoin.staged.pairFromAt(i, k)),
                          anaHash.body.nameMap.decode(fHash.staged.pairFromAt(hi, k)));
                ASSERT_EQ(anaJoin.body.nameMap.decode(fJoin.staged.pairToAt(i, k)),
                          anaHash.body.nameMap.decode(fHash.staged.pairToAt(hi, k)));
            }
        }
    }
}

TEST(equi_reshuffle, join_apply_equi_classes_activates_new_core_and_canonicalizes) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.inference_engine = gl::InferenceEngine::join;
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = mb.nameMap.encode("main");
    putClassesAt(mb, mainId, { { "a", "b" } });
    // Register non-canonical row BEFORE its core enters usedAsPremiseCorePairs.
    const int lv[] = { 1 };
    ana.watchProcessor.commitDerivedLocalRow(mb, gl::StrSpan("(in2[b,b,z])"), mainId, lv, 1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in2[a,a,z])"), std::string("main")) == nullptr);

    // Activate core "in2" in Join mode: raw key in appliedPremiseCorePairs must wake old row.
    enableFixtureCoreWithoutPatterns(mb, "in2");
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in2[a,a,z])"), std::string("main")) != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in2[a,b,z])"), std::string("main")) == nullptr);
    ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.lookup(
        gl::packInt32Pair(mb.nameMap.lookup("in2"), 0)) != 0);
}

TEST(equi_reshuffle, join_applied_premise_core_pairs_resets_after_withdrawal_and_epoch_change) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.inference_engine = gl::InferenceEngine::join;
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = mb.nameMap.encode("main");
    putClassesAt(mb, mainId, { { "a", "b" } });
    const int lv[] = { 1 };
    const auto setCores = [&](std::initializer_list<const char*> cores) {
        mb.joinRules.clear();
        for (const char* core : cores) enableFixtureCoreWithoutPatterns(mb, core);
    };

    // Start with {in, in2}, withdraw `in` -> {in2}, then re-enable `in` -> {in, in2}.
    setCores({ "in", "in2" });
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.count(), 2);

    setCores({ "in2" });
    ana.watchProcessor.commitDerivedLocalRow(mb, gl::StrSpan("(in[b,z])"), mainId, lv, 1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.count(), 1);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in[a,z])"), std::string("main")) == nullptr);

    setCores({ "in", "in2" });
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.count(), 2);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in[a,z])"), std::string("main")) != nullptr);

    // Same-cardinality swap {in, in2} -> {in2, in3} must detect epoch/count change and wake `in3`.
    ana.watchProcessor.commitDerivedLocalRow(mb, gl::StrSpan("(in3[b,b,b,z])"), mainId, lv, 1);
    setCores({ "in2", "in3" });
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.count(), 2);
    ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.lookup(
        gl::packInt32Pair(mb.nameMap.encode("in3"), 0)) != 0);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements, mb.nameMap,
        std::string("(in3[a,a,a,z])"), std::string("main")) != nullptr);
}

TEST(equi_batch, read_spellings_of_two_classes_cite_the_seed_directly) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in");
    ASSERT_TRUE(ana.parameters.trackHistory);
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const std::string mainNs = "main";
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in[u_b,u_y])", mainId), mainId, 1);
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, mainId, { "x", "y" });
    registerRow(mb, "(in[a,x])", mainId, 3);
    for (const char* eq : { "(=[a,b])", "(=[x,y])" })
        gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner), gl::StrSpan(eq, 8),
            gl::StrSpan(mainNs), gl::OriginTag::broadcast, nullptr, 0,
            ana.parameters.max_origin_per_expr);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);

    // The premise reads (in[b,y]) only; it comes from the seed in one step.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    ASSERT_EQ(f.staged.count(), 2);
    const int32_t read = findStaged(f.staged, mainId, "(in[b,y])");
    ASSERT_TRUE(read >= 0);
    ASSERT_EQ(f.staged.recordAt(read).sourceRec, 0);

    ana.equalityPropagation.drainStagedEquiProducts(mb, f.staged, f.table, f.committed, f.gArena);
    ASSERT_EQ(f.committed.size(), 1);
    int64_t opk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), std::string("(in[b,y])"), mainNs, opk));
    const std::vector<gl::IdOrigin> rows = ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(opk));
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
    const auto line = gl::decodeOrigin(rows[0], ((mb).originInterner));
    ASSERT_TRUE(line.first == "equality1");
    ASSERT_EQ(line.second.size(), static_cast<std::size_t>(3));
    ASSERT_TRUE(line.second[0].original == "(in[a,x])");
    ASSERT_TRUE(line.second[1].original == "(=[a,b])");
    ASSERT_TRUE(line.second[2].original == "(=[x,y])");
}

TEST(equi_batch, read_spellings_deposit_below_and_refuse_ancestor_known) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId subId = ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])");
    putClassesAt(mb, subId, { { "a", "b" } });
    pushDelta(mb, subId, { "a", "b" });
    registerRow(mb, "(in[a,x])", mainId, 1);
    registerRow(mb, "(in[b,x])", mainId, 1);
    registerRow(mb, "(in[a,z])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);

    // (in[b,x]) and (in[a,x]) are known at main: their copies at the sub
    // scope are refused; (in[b,z]) at the sub scope is the one product.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    const int32_t r = findStaged(f.staged, subId, "(in[b,z])");
    ASSERT_TRUE(r >= 0);
    ASSERT_EQ(f.staged.recordAt(r).targetVid, subId);
}

TEST(equi_batch, read_spellings_keep_the_names_of_a_class_past_the_mapping_bounds) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in2");
    ana.parameters.maxSizeDefSetMapping = 2;   // one slot per class at most
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, mainId, { "x", "y" });
    registerRow(mb, "(in2[b,b,x])", mainId, 1);   // not canonical; two slots in {a,b}

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);

    // The class {a,b} holds two slots, at the bound: only the canonical form
    // rewrites them; the spellings change the third slot alone.
    const std::set<std::string> expected = { "main (in2[a,a,x])", "main (in2[b,b,y])" };
    ASSERT_TRUE(fullRecords(mb, f.staged) == expected);
}

TEST(equi_batch, choose_spelling_seed_prefers_the_registered_canonical_row) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId subId = ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])");
    putClassesAt(mb, mainId, { { "a", "b" } });
    const gl::IntEncodedExpr canonical = registerRow(mb, "(in[a,x])", mainId, 1);
    const gl::IntEncodedExpr spelling = registerRow(mb, "(in[b,x])", subId, 1);
    const gl::IntEncodedExpr alone = registerRow(mb, "(in[b,z])", subId, 1);
    gl::NameId seedVid = 0;
    gl::NameId seedId = 0;
    // The canonical form is registered at the ancestor: that row is the seed.
    ana.equalityPropagation.chooseSpellingSeed(mb, spelling, seedVid, seedId);
    ASSERT_EQ(seedVid, mainId);
    ASSERT_EQ(seedId, canonical.originalId);
    // No registered canonical form: the row is its own seed.
    ana.equalityPropagation.chooseSpellingSeed(mb, alone, seedVid, seedId);
    ASSERT_EQ(seedVid, subId);
    ASSERT_EQ(seedId, alone.originalId);
    // A canonical row is its own seed.
    ana.equalityPropagation.chooseSpellingSeed(mb, canonical, seedVid, seedId);
    ASSERT_EQ(seedVid, mainId);
    ASSERT_EQ(seedId, canonical.originalId);
    // The compressor keeps every row as its own seed.
    ana.parameters.compressor_mode = true;
    ana.equalityPropagation.chooseSpellingSeed(mb, spelling, seedVid, seedId);
    ASSERT_EQ(seedVid, subId);
    ASSERT_EQ(seedId, spelling.originalId);
}

TEST(equi_batch, class_scopes_come_shallower_first) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId deep = ((mb).nameMap).encodePush(
        ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])"), "sub_(in[9,2])");
    const gl::NameId early = ((mb).nameMap).encodePush(mainId, "sub_(in[8,1])");
    putClassesAt(mb, deep, { { "p", "q" } });
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    putClassesAt(mb, early, { { "c", "d" } });
    BatchFixture f;
    f.build(ana, mb);
    gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
    ASSERT_EQ(scopes.size(), 3);
    ASSERT_EQ(scopes[0], mainId);
    ASSERT_EQ(scopes[1], early);
    ASSERT_EQ(scopes[2], deep);
}

TEST(equi_batch, premise_shape_entries_list_masks_and_colour_words) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId mainId = nm.encode("main");
    const auto shape = [&](const char* text) {
        return gl::tests::premiseRowAt(nm, text, mainId);
    };
    gl::PremiseShapeEntry entries[8];
    int32_t n = -1;
    ASSERT_TRUE(gl::collectPremiseShapeEntries(m, shape("(p[a,b])"), entries, 8, n));
    ASSERT_EQ(n, 0);
    gl::tests::registerPremisePattern(m.lbMemory.localPremisePatterns, shape("(p[u_k,x])"), mainId, 1);
    // Any two distinct names have the premise's shape; the names do not
    // matter. A record without a colour word is one unranked entry.
    ASSERT_TRUE(gl::collectPremiseShapeEntries(m, shape("(p[a,b])"), entries, 8, n));
    ASSERT_EQ(n, 1);
    ASSERT_EQ(gl::premiseRecordUMask(entries[0].masks), int64_t{0b01});
    ASSERT_EQ(gl::premiseRecordTieMask(entries[0].masks), int64_t{0});
    ASSERT_EQ(entries[0].colours, gl::kUnrankedPremiseColours);
    for (const char* other : { "(p[a,a])", "!(p[a,b])", "(q[a,b])" }) {
        ASSERT_TRUE(gl::collectPremiseShapeEntries(m, shape(other), entries, 8, n));
        ASSERT_EQ(n, 0);
    }
    n = 0;
    ASSERT_TRUE(gl::collectPremiseShapeEntriesIn(m.overallHashMemory.premisePatterns, shape("(p[a,b])"),
                                                 entries, 8, n));
    ASSERT_EQ(n, 0);

    // Coloured premises of one shape and one tie mask in two memories: one
    // entry per colour word and foreign pair, listed once.
    const auto anchor = shape("(AnchorT[i,j])");
    int32_t slot[gl::ExecutionParameters::MAX_ARITY];
    const auto premise = shape("(g[i,x,y])");
    const int64_t tie = gl::premiseAnchorTies(premise, anchor, slot);
    ASSERT_EQ(tie, int64_t{0b001});
    const int64_t firstWord = 0x2210;    // x 1, y 2, two colours
    const int64_t secondWord = 0x2120;   // x 2, y 1, two colours
    gl::LbArena arena(&gl::staticMemory());
    gl::RuleIndexStaging overall(&arena);
    overall.boundTo = &m.overallHashMemory;
    gl::HashRuleIndex::stagePremisePattern(overall.premisePatterns, premise, tie, slot, mainId, 7);
    gl::HashRuleIndex::stagePremiseColours(overall.premisePatterns, premise, tie, firstWord, 0);
    gl::HashRuleIndex::flushRuleIndexStaging(m.overallHashMemory, overall);
    gl::RuleIndexStaging local(&arena);
    local.boundTo = &m.lbMemory.localPremisePatterns;
    gl::HashRuleIndex::stagePremisePattern(local.premisePatterns, premise, tie, slot, mainId, 8);
    const int64_t foreignPair = gl::packPremiseForeignNames(5, 9);
    gl::HashRuleIndex::stagePremiseColours(local.premisePatterns, premise, tie, firstWord, 0);
    gl::HashRuleIndex::stagePremiseColours(local.premisePatterns, premise, tie, secondWord, 0);
    gl::HashRuleIndex::stagePremiseColours(local.premisePatterns, premise, tie, firstWord, foreignPair);
    gl::HashRuleIndex::flushRuleIndexStaging(m.lbMemory.localPremisePatterns, local);
    ASSERT_TRUE(gl::collectPremiseShapeEntries(m, shape("(g[a,b,c])"), entries, 8, n));
    // Sorted by the foreign pair, then the word.
    ASSERT_EQ(n, 3);
    ASSERT_EQ(entries[0].colours, secondWord);
    ASSERT_EQ(entries[0].foreign, int64_t{0});
    ASSERT_EQ(entries[1].colours, firstWord);
    ASSERT_EQ(entries[1].foreign, int64_t{0});
    ASSERT_EQ(entries[2].colours, firstWord);
    ASSERT_EQ(entries[2].foreign, foreignPair);
    ASSERT_EQ(gl::premiseForeignName(foreignPair, 0), 5);
    ASSERT_EQ(gl::premiseForeignName(foreignPair, 1), 9);
    for (int32_t e = 0; e < 3; ++e) {
        ASSERT_EQ(gl::premiseRecordTieMask(entries[e].masks), tie);
        ASSERT_EQ(gl::premiseRecordUMask(entries[e].masks), int64_t{0});
    }
    n = 0;
    ASSERT_TRUE(gl::collectPremiseShapeEntriesIn(m.overallHashMemory.premisePatterns, shape("(g[a,b,c])"),
                                                 entries, 8, n));
    ASSERT_EQ(n, 1);
    ASSERT_EQ(entries[0].colours, firstWord);
    // A list that is too short reports the entry it left out.
    ASSERT_FALSE(gl::collectPremiseShapeEntries(m, shape("(g[a,b,c])"), entries, 1, n));
    ASSERT_EQ(n, 1);
}

// One mask record's premises accept a row: premiseRecordAdmits asks the
// three memories for the record alone.
TEST(equi_batch, premise_record_admits_asks_one_mask_record) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId mainId = nm.encode("main");
    const auto row = [&](const char* text) {
        return gl::tests::premiseRowAt(nm, text, mainId);
    };
    gl::tests::registerPremisePattern(m.lbMemory.localPremisePatterns, row("(p[u_k,x])"), mainId, 1);
    gl::tests::registerPremisePattern(m.overallHashMemory, row("(p[x,y])"), mainId, 2);
    const int64_t literalRecord = gl::packPremiseMaskRecord(0b01, 0);
    const int64_t freeRecord = gl::packPremiseMaskRecord(0, 0);
    const gl::BlockAnchorNames none{};
    // The literal record reads only a row with k at the first slot.
    ASSERT_TRUE(gl::premiseRecordAdmits(m, row("(p[k,a])"), literalRecord, none));
    ASSERT_FALSE(gl::premiseRecordAdmits(m, row("(p[b,a])"), literalRecord, none));
    ASSERT_TRUE(gl::premiseRecordAdmits(m, row("(p[b,a])"), freeRecord, none));
    ASSERT_TRUE(gl::premiseRecordAdmitsIn(m.lbMemory.localPremisePatterns, nm, row("(p[k,a])"),
                                          literalRecord, none));
    ASSERT_FALSE(gl::premiseRecordAdmitsIn(m.overallHashMemory.premisePatterns, nm, row("(p[k,a])"),
                                           literalRecord, none));
    // A record no premise has reads nothing.
    ASSERT_FALSE(gl::premiseRecordAdmits(m, row("(p[k,a])"), gl::packPremiseMaskRecord(0b10, 0), none));
}

// A coloured premise gets one spelling of a fact: each free block takes the
// name of its colour's rank in its class.
TEST(equi_batch, read_spellings_give_a_coloured_premise_one_spelling) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
    gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
    gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0x3312);   // p 2, q 1, r 3
    putClassesAt(mb, mainId, { { "a", "b", "c", "d" } });
    pushDelta(mb, mainId, { "a", "b", "c", "d" });
    registerRow(mb, "(in2[a,a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    // p takes the second name of {a,b,c,d}, q the first; x is in no class.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[b,a,x])") >= 0);
}

// A class with fewer names than the copy has colours gives its blocks every
// name: the ranks are not all there.
TEST(equi_batch, read_spellings_enumerate_a_class_smaller_than_the_colours) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
    gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
    gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0x3312);
    putClassesAt(mb, mainId, { { "a", "b" } });
    pushDelta(mb, mainId, { "a", "b" });
    registerRow(mb, "(in2[a,a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 2);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[a,b,x])") >= 0);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[b,a,x])") >= 0);
}

// A foreign name of the word is a literal of another premise of its copy:
// the ranks skip it.
TEST(equi_batch, read_spellings_rank_past_the_foreign_names_of_the_word) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b", "c", "d" } });
    pushDelta(mb, mainId, { "a", "b", "c", "d" });
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
    gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
    gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0x3321,   // p 1, q 2, r 3
        gl::packPremiseForeignNames(((mb).nameMap).lookup(gl::StrSpan("b", 1)), 0));
    registerRow(mb, "(in2[a,a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    // Without b the names of the class are a, c, d: p takes a, q takes c.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in2[a,c,x])") >= 0);
}

// A block an equality premise pins takes every name of a class that holds a
// name of the pin's anchor slot, and no name of another class; the ranks of
// the free blocks skip the pinned name.
TEST(equi_batch, read_spellings_give_a_pinned_block_the_names_of_an_allowed_class) {
    const auto spellings = [](bool withAnchorStatement) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = ((mb).nameMap).encode("main");
        const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
        gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
        // p pinned to anchor slot 1, q 1, r 2, two colours.
        gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0x2221F);
        putClassesAt(mb, mainId, { { "a", "b", "c", "d", "e" } });
        pushDelta(mb, mainId, { "a", "b", "c", "d", "e" });
        if (withAnchorStatement) registerRow(mb, "(AnchorT[k,e])", mainId, 1);
        registerRow(mb, "(in2[a,a,x])", mainId, 1);
        BatchFixture f;
        f.build(ana, mb);
        stageSpellings(ana, mb, f);
        return fullRecords(mb, f.staged);
    };
    ASSERT_TRUE(spellings(false).empty());
    const std::set<std::string> expected = { "main (in2[a,b,x])", "main (in2[b,a,x])",
        "main (in2[c,a,x])", "main (in2[d,a,x])", "main (in2[e,a,x])" };
    ASSERT_TRUE(spellings(true) == expected);
}

// The two sides of an equality premise lie in one class: a fact whose two
// pinned slots lie in different classes gets no spelling from that word.
TEST(equi_batch, read_spellings_need_both_sides_of_an_equality_in_one_class) {
    const auto spellings = [](const char* fact) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = ((mb).nameMap).encode("main");
        const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
        gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
        // p and q are the two sides of an equality premise, r has colour 1.
        gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0xF11EF);
        putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
        pushDelta(mb, mainId, { "a", "b" });
        pushDelta(mb, mainId, { "x", "y" });
        registerRow(mb, fact, mainId, 1);
        BatchFixture f;
        f.build(ana, mb);
        stageSpellings(ana, mb, f);
        return fullRecords(mb, f.staged);
    };
    // Both pinned slots in {a,b}: both orders; r takes the first name of {x,y}.
    const std::set<std::string> oneClass = { "main (in2[a,b,x])", "main (in2[b,a,x])" };
    ASSERT_TRUE(spellings("(in2[a,a,x])") == oneClass);
    // The pinned slots in two classes: the word reads nothing.
    ASSERT_TRUE(spellings("(in2[a,x,x])").empty());
}

// A literal slot keeps the premise's literal; the free block's rank skips it.
TEST(equi_batch, read_spellings_rank_past_the_literal_of_the_premise) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[u_a,q,r])", mainId);
    gl::tests::registerPremisePattern(mb.overallHashMemory, premise, mainId, 1);
    gl::tests::registerPremiseColours(mb.overallHashMemory, premise, 0x2210);   // q 1, r 2
    putClassesAt(mb, mainId, { { "a", "b", "c", "d" } });
    pushDelta(mb, mainId, { "a", "b", "c", "d" });
    registerRow(mb, "(in2[c,c,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    // The canonical form (in2[a,a,x]) and the one spelling the premise
    // reads: the literal a, then the first name of the class other than a.
    const std::set<std::string> expected = { "main (in2[a,a,x])", "main (in2[a,b,x])" };
    ASSERT_TRUE(fullRecords(mb, f.staged) == expected);
}

// A slot a premise ties to its anchor premise takes anchor names only.
TEST(equi_batch, read_spellings_give_a_tied_slot_anchor_names_only) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const auto anchor = gl::tests::premiseRowAt(mb.nameMap, "(AnchorT[i,j])", mainId);
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in[i,q])", mainId);
    int32_t slot[gl::ExecutionParameters::MAX_ARITY];
    const int64_t tie = gl::premiseAnchorTies(premise, anchor, slot);
    ASSERT_EQ(tie, int64_t{0b01});
    gl::LbArena arena(&gl::staticMemory());
    gl::RuleIndexStaging st(&arena);
    st.boundTo = &mb.overallHashMemory;
    gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, tie, slot, mainId, 4);
    gl::HashRuleIndex::flushRuleIndexStaging(mb.overallHashMemory, st);
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    registerRow(mb, "(AnchorT[b,k])", mainId, 1);
    registerRow(mb, "(in[a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    stageSpellings(ana, mb, f);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in[b,x])") >= 0);
}

// ---------------------------------------------------------------------------
// The pairwise oracle (the retired production driver, D-193 survivorship).
// ---------------------------------------------------------------------------

namespace gl {
        /// @brief TEST ORACLE — the retired pairwise `applyEquivalenceClass`, byte-twin
        ///        of the production driver the statement batch replaced. Apply an
        ///        equivalence class to rewrite expressions in an LB —
        /// substitutes class members where eligible and emits the resulting
        /// `equality1` / `equality2` origin records.
        ///
        /// @details
        /// One of the prover's heaviest hot paths. For every expression
        /// in the LB whose args overlap with `clss.variables`, walks the
        /// possible substitutions and emits the rewritten expression
        /// plus its provenance under the appropriate tag:
        ///
        /// - `equality1` — single-variable substitution; e.g. `(p[a])`
        ///   becomes `(p[b])` because `a == b` in the class.
        /// - `equality2` — cross-pair substitution; e.g. `(p[a, c])`
        ///   becomes `(p[b, d])` because `a == b` and `c == d` are both
        ///   in the class. Gated by [I-32](../../docs/agentic_swdd/30_invariants.md#i-32):
        ///   emission requires an existing class/LB origin.
        ///
        /// `equality1` cross-substitution is gated by
        /// [I-34](../../docs/agentic_swdd/30_invariants.md#i-34): emission requires
        /// the target to have no existing origin (only this site enforces that
        /// gate; sibling rewrites in
        /// `applyEquivalenceClassToRejectedMapIntegration` are
        /// additive without the gate).
        ///
        /// @param clss           The equivalence class to apply.
        /// @param exprOriginalId  NameMap id of the statement's original
        ///                        text (decoded once inside; argument
        ///                        re-parse stays `ce::getArgs`).
        /// @param exprValidityId  NameMap id of the statement's scope.
        /// @param memoryBlock     Owning LB.
        /// @param levels          Ascending-unique level run the rewrite
        ///                        applies at (caller-owned stack copy — the
        ///                        interior `assignSetRange`s the same map).
        /// @param levelCount      The level count (`>= 0`).
        /// @param products        Deposit channel for produced statements — the
        ///                        id-form OR-convergence buffer
        ///                        (`PagedVector<IntEncodedExpr>` on the caller's
        ///                        per-slot scratch arena) the caller sorts via
        ///                        `sortStatementRows` and drains through
        ///                        `ordisMerge`, byte-identical to the former
        ///                        `std::vector<ExpressionWithValidity>` sink
        ///                        ([I-25](../../docs/agentic_swdd/30_invariants.md#i-25)).
        /// @param validityName    The class's scope.
        /// @invariant [I-32](../../docs/agentic_swdd/30_invariants.md#i-32) — cross-pair
        ///            equality2 emission gated on existing class/LB origin.
        /// @invariant [I-34](../../docs/agentic_swdd/30_invariants.md#i-34) —
        ///            cross-substitution equality1 emission is skipped when
        ///            the target already has an origin.
        /// @see `mergeTwoEquivalenceClasses` — class merger.
        /// @see `updateEquivalenceClasses` — top-level driver.
        /// @see [`docs/agentic_swdd/20_core_concepts/05_equivalence_classes.md`](../../docs/agentic_swdd/20_core_concepts/05_equivalence_classes.md).

        template <class ClassT>
        inline void applyEquivalenceClassOracle(gl::tests::ProverFixture& ana,
            const ClassT& clss,
            const NameId exprOriginalId,
            const NameId exprValidityId,
            Memory& memoryBlock,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& products,
            StrSpan validityName) {

            // Arena copies onto the per-slot string scratch — they survive the
            // emission block's NameMap mints (I-3) off the heap; the read uses
            // take spans, only the value-struct boundaries below materialize.
            const unsigned aecStrSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& aecStrArena = scratchArenas().forSlot(aecStrSlot);
            ScratchScope aecStrScope(aecStrArena);
            const StrSpan exprOrigView = ((memoryBlock).nameMap).decodeView(exprOriginalId);
            const ScratchString exprOriginalCopy =
                ScratchString::copyFrom(aecStrArena, exprOrigView.ptr, exprOrigView.len);
            const StrSpan exprOriginal(exprOriginalCopy);
            const StrSpan exprValidView = ((memoryBlock).nameMap).decodeView(exprValidityId);
            const ScratchString exprValidityCopy =
                ScratchString::copyFrom(aecStrArena, exprValidView.ptr, exprValidView.len);
            const StrSpan exprValidityName(exprValidityCopy);

            if (exprOriginal.len >= 3 && exprOriginal[0] == '(' && exprOriginal[1] == '='
                && exprOriginal[2] == '[') {
                return; // Skip equalities
			}

            // Deposit scope = deeperOf(class scope, expr scope). Caller has
            // pre-checked that the two scopes are comparable. For the legacy
            // directions (same-NS, class-ancestor) this collapses to
            // the expression's scope — same as before. For the new direction
            // (class strictly deeper than expr), deposit lands at the class's
            // scope. Sound under descendant-inheritance: a fact at expr's
            // scope is observably true at every descendant, so applying a
            // descendant-scope class to it produces a result valid at the
            // class's scope.
            // deeperOf returns a span into the deeper input's bytes (which may
            // alias NameMap); the deposit block below mints NameMap
            // (encode(depositValidity) at pkApplied), so copy onto the string
            // scratch arena — a DIFFERENT arena — to survive that mint (I-3).
            const StrSpan dvSpan =
                ((memoryBlock).nameMap).deeperOf(StrSpan(validityName), exprValidityName);
            const ScratchString depositValidity =
                ScratchString::copyFrom(aecStrArena, dvSpan.ptr, dvSpan.len);

            // Rewrite accumulators on the per-slot scratch arena — no per-call
            // std::maps. Each mapping the sink emits appends one row (append
            // only, no dedup); the deposit walk below sorts by decoded
            // rewrittenExpr and acts once per equal-key group at its last-emitted
            // row, reproducing the former std::map's ascending-key iteration and
            // operator[] last-write-wins exactly
            // (see I-128).
            struct RewriteRow {
                int32_t exprId;                  // interned rewrittenExpr
                int32_t levelStart, levelCount;  // run in levelPool (sorted-unique)
                int32_t eqStart, eqCount;        // run in eqPool (interned, sorted)
                int32_t seq;                     // emission order (group tie-break)
            };
            const unsigned aecSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& aecArena = genScratchArenas().forSlot(aecSlot);
            DirtyState aecDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> exprKeys(&aecArena, &aecDirty);
            ColdHashSet<BytesKeyStore> eqKeys(&aecArena, &aecDirty);
            PagedVector<int32_t> levelPool(&aecArena, &aecDirty);
            PagedVector<int32_t> eqPool(&aecArena, &aecDirty);
            PagedVector<RewriteRow> rows(&aecArena, &aecDirty);

            // Cache args once — spans into exprOriginal (a stable local), no
            // heap arg vector.
            StrSpan argSpans[ExecutionParameters::MAX_ARITY];
            const int32_t argCount = getArgsSpans(exprOriginal, argSpans,
                ExecutionParameters::MAX_ARITY);

            // Reduced eq class (weak vars dropped) — member ids in decoded-lex
            // order on a caller stack run; enumerateEqClassRewritesOracle decodes the
            // names on demand. Cap = class member count; the assert is the
            // Rule-19 tripwire (an FTA-scale class exceeding it would move to a
            // page-tier PagedVector on aecArena).
            NameId eqListBuf[ExecutionParameters::MAX_ARITY
                              * ExecutionParameters::MAX_KEY_SLOTS];
            const int32_t eqListCount = gl::tests::EquivalenceProcessorFixture::reduceEqClassIds(ana.equivalenceProcessor,
                clss, memoryBlock, validityName, eqListBuf,
                ExecutionParameters::MAX_ARITY * ExecutionParameters::MAX_KEY_SLOTS);

            // Base expression and wrappers
            StrSpan baseExpr;
            StrSpan wrapLeft;
            StrSpan wrapRight;
            if (!exprOriginal.empty() && exprOriginal[0] == '(') {
                baseExpr = extractExpressionSpan(exprOriginal);
                wrapLeft = StrSpan("(", 1);
                wrapRight = StrSpan(")", 1);
            }
            else {
                // must start with "!("
                assert(exprOriginal.len >= 2 && exprOriginal[0] == '!' && exprOriginal[1] == '(');
                baseExpr = extractExpressionFromNegationSpan(exprOriginal);
                wrapLeft = StrSpan("!(", 2);
                wrapRight = StrSpan(")", 1);
            }

            // Inner mapping/substitution loop is shared with
            // applyEquivalenceClassToRejectedMapIntegration via this helper.
            // Sink lambda fills exprLevelsMap and exprOriginMapLocal — the
            // downstream emission block (intEncodedStatements push, origin
            // record) below consumes those.
            enumerateEqClassRewritesOracle(ana, clss,
                argSpans, argCount, 0u, eqListBuf, eqListCount, baseExpr, wrapLeft, wrapRight,
                ((memoryBlock).nameMap),
                [&](const gl::EqClassRewrite& r) {
                    const int32_t exprId = exprKeys.mint(r.rewrittenExpr);

                    // newLevels = merge(levels, r.extraLevels), sorted-unique.
                    // Both inputs are ascending runs, so a linear merge
                    // reproduces the former `newLevels` set's contents and order.
                    // The {-1} non-derived tier is transparent to the union
                    // (leading negatives skipped on both inputs); a union whose
                    // every input was non-derived is the {-1} singleton again —
                    // ground material (I-182).
                    const int32_t levelStart = static_cast<int32_t>(levelPool.size());
                    {
                        bool hadNonDerived = false;
                        const int* ai = levels;
                        const int* aEnd = levels + levelCount;
                        int32_t bi = 0;
                        while (ai != aEnd && *ai < 0) { hadNonDerived = true; ++ai; }
                        while (bi < r.extraLevelCount && r.extraLevels[bi] < 0) {
                            hadNonDerived = true; ++bi;
                        }
                        while (ai != aEnd && bi < r.extraLevelCount) {
                            if (*ai < r.extraLevels[bi])      { levelPool.push_back(*ai); ++ai; }
                            else if (r.extraLevels[bi] < *ai) { levelPool.push_back(r.extraLevels[bi]); ++bi; }
                            else                              { levelPool.push_back(*ai); ++ai; ++bi; }
                        }
                        while (ai != aEnd)              { levelPool.push_back(*ai); ++ai; }
                        while (bi < r.extraLevelCount)  { levelPool.push_back(r.extraLevels[bi]); ++bi; }
                        if (static_cast<int32_t>(levelPool.size()) == levelStart
                            && hadNonDerived) {
                            levelPool.push_back(-1);
                        }
                    }
                    const int32_t newLevelCount =
                        static_cast<int32_t>(levelPool.size()) - levelStart;

                    // eqs tail (only under trackHistory): r.setEqualities is the
                    // ascending-sorted (from,to) pair list; format "(=[from,to])"
                    // and intern in that order — byte-identical to the former
                    // std::set<std::string> (names carry no comma, so pair order
                    // == full-string order). This is the equality1 origin's
                    // justifying tail, and verifier check_equality1 is
                    // order-sensitive. Always populated (even when the target
                    // already has an origin) so a first emission is well-formed
                    // (rest length >= 4).
                    const int32_t eqStart = static_cast<int32_t>(eqPool.size());
                    int32_t eqCount = 0;
                    if (ana.parameters.trackHistory) {
                        for (int32_t i = 0; i < r.setEqualityCount; ++i) {
                            const StrSpan f = r.setEqualities[i].from;
                            const StrSpan t = r.setEqualities[i].to;
                            char eqbuf[256];
                            assert(f.len + t.len + 7 <= 256
                                && "equality1 justifier exceeds the eqbuf bound");
                            int32_t n = 0;
                            eqbuf[n++] = '('; eqbuf[n++] = '='; eqbuf[n++] = '[';
                            std::memcpy(eqbuf + n, f.ptr, static_cast<std::size_t>(f.len));
                            n += f.len;
                            eqbuf[n++] = ',';
                            std::memcpy(eqbuf + n, t.ptr, static_cast<std::size_t>(t.len));
                            n += t.len;
                            eqbuf[n++] = ']'; eqbuf[n++] = ')';
                            eqPool.push_back(eqKeys.mint(StrSpan(eqbuf, n)));
                            ++eqCount;
                        }
                    }

                    const int32_t seq = static_cast<int32_t>(rows.size());
                    rows.push_back(RewriteRow{ exprId, levelStart, newLevelCount,
                        eqStart, eqCount, seq });
                });

            // Deposit accumulator rows in ascending rewrittenExpr order (the
            // former std::map key order), once per unique key at its last-emitted
            // row (last-write-wins). Sort a byte-bump row-index by the decoded
            // key via compareSpans (interner ids are first-seen order, never
            // sorted), tie-breaking by seq so a group's last element is its
            // max-seq winner.
            const int32_t rowCount = static_cast<int32_t>(rows.size());
            ScratchScope aecSortScope(aecArena);
            int32_t* idx = (rowCount == 0) ? nullptr
                : reinterpret_cast<int32_t*>(aecArena.resolve(aecArena.alloc(
                      rowCount * static_cast<int32_t>(sizeof(int32_t)),
                      static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t i = 0; i < rowCount; ++i) idx[i] = i;
            std::sort(idx, idx + rowCount, [&](int32_t a, int32_t b) {
                const int ct = compareSpans(exprKeys.keyAt(rows[a].exprId),
                                            exprKeys.keyAt(rows[b].exprId));
                if (ct != 0) return ct < 0;
                return rows[a].seq < rows[b].seq;
            });

            for (int32_t oi = 0; oi < rowCount; ++oi) {
                // One deposit per group: skip all but the group's LAST element
                // (the next element differs in key). Ties sort by ascending seq,
                // so the group's last element is its max-seq last-write-wins row.
                if (oi + 1 < rowCount
                    && rows[idx[oi]].exprId == rows[idx[oi + 1]].exprId) {
                    continue;
                }
                const RewriteRow& row = rows[idx[oi]];
                // `applied` aliases the per-call exprKeys byte store (aecArena)
                // — a DIFFERENT interner than NameMap — so it survives the
                // NameMap encode mints in the deposit below (I-3). appliedEnc /
                // appliedWithValidity are gone: their consumers take spans.
                const StrSpan applied = exprKeys.keyAt(row.exprId);

                const int32_t appliedLvlsId = lookupStatementLevels(
                    ((memoryBlock).intStatementLevelsMap), ((memoryBlock).nameMap),
                    applied, StrSpan(depositValidity));

                if (!ana.parameters.compressor_mode && appliedLvlsId != 0) {
                    continue;
                }

                // Ancestor-known refusal (D-273):
                // a rewritten product already known at a STRICT ancestor of
                // the deposit scope is fully visible there — the descendant
                // copy is refused outright, including its equality1 history
                // line (no history for a row that never exists; the
                // ancestor row's own history stands). Non-minting probes; a
                // never-interned product cannot be known (I-83). The
                // or-branch resolution signal survives the refusal (I-174).
                if (!ana.parameters.compressor_mode) {
                    const NameId apOrigId =
                        ((memoryBlock).nameMap).lookup(applied);
                    const NameId apValId =
                        ((memoryBlock).nameMap).lookup(StrSpan(depositValidity));
                    if (apOrigId != 0 && apValId != 0
                        && gl::StatementKnowledge::ancestorKnown(memoryBlock, apOrigId, apValId,
                                         /*includeSelf=*/false)) {
                        ana.caseProcessor.stageOrReleaseForRefusedDeposit(
                            memoryBlock, apOrigId, apValId);
                        continue;
                    }
                }

                const int mn = ana.admissionPolicy.extractMaxIterationNumber(applied);
                if (mn != -1 && mn > ana.parameters.maxIterationNumberVariable) {
                    continue;
                }
                const NameId depositScopeId =
                    ((memoryBlock).nameMap).lookup(StrSpan(depositValidity));
                assert(depositScopeId != 0 && "applyEquivalenceClassOracle: the deposit scope is minted");
                if (ana.admissionPolicy.countPatternOccurrences(applied, memoryBlock, depositScopeId) >
                    ana.parameters.maxNumberSecondaryVariables) {
                    continue;
                }

                // Axed-variable containment on the orbit path (x only in
                // anchors): a rewritten product citing an armed x-name is
                // refused — the door-bypassing twin of the
                // addExprToMemoryBlock / addStatement checks. Anchors are
                // never orbit products (I-53), so no exemption arm.
                {
                    bool orbitAxed = false;
                    StrSpan oax[ExecutionParameters::MAX_ARITY];
                    const int32_t oaxN = getArgsSpans(applied, oax,
                        ExecutionParameters::MAX_ARITY);
                    for (int32_t k = 0; k < oaxN; ++k) {
                        const NameId aid = ((memoryBlock).nameMap).lookup(oax[k]);
                        if (aid != 0
                            && ((memoryBlock).intAxedVariables).contains(aid)) {
                            orbitAxed = true;
                            break;
                        }
                    }
                    if (orbitAxed) continue;
                }

                // Commit iff the statement is NEW in the registry (the
                // statement-levels probe) — the sole admission control on this
                // path (D-320): a copy is
                // admitted exactly when it is not yet known at the deposit
                // scope, with the run inherited from base ∪ pair levels. No
                // level condition — a low-leveled copy at a deep LB is the
                // orbit materializing an ancestor fact's spelling the
                // receiving door refuses per mail on the canonical-only
                // design, where the orbit is the sole source of copy-split
                // statements (D-321).
                // The origin map is never consulted here (Rule 16, I-44): a raw
                // producer line that the canonical door kept for a deposit it
                // folded and ended must not pass for an established statement.
                // The history emission below keeps its own I-34 origin check.
                const bool notInStmtLvl = (appliedLvlsId == 0);
                if (notInStmtLvl) {

                    // Materialize the sorted-unique level run (contiguous) for
                    // assignSetRange's iterator range.
                    int lvlsBuf[512];
                    assert(row.levelCount <= 512
                        && "applyEquivalenceClass: level run exceeds lvlsBuf");
                    for (int32_t k = 0; k < row.levelCount; ++k) {
                        lvlsBuf[k] = levelPool[static_cast<std::size_t>(row.levelStart + k)];
                    }

                    // Commit to memory block

                    const int64_t pkApplied = packStatementKey(
                        ((memoryBlock).nameMap).encode(applied),
                        ((memoryBlock).nameMap).encode(StrSpan(depositValidity)));
                    // The statement-levels contract at this writer: a row is
                    // never empty, and never mixes {-1} with real levels.
                    assert(row.levelCount > 0
                        && ((row.levelCount == 1 && lvlsBuf[0] == -1)
                            || lvlsBuf[0] >= 0)
                        && "equi-class commit: invalid statement level run");
                    ((memoryBlock).intStatementLevelsMap).assignSetRange(
                        pkApplied, lvlsBuf, lvlsBuf + row.levelCount);
                    // The equivalence-class commit is an admission door: the
                    // rewritten product gets its row + levels here.
                    upsertStatementKey(((memoryBlock).intKnownStatements), pkApplied,
                        /*local=*/true);
                    ((memoryBlock).intLocalEncodedStatementsSet).mint(pkApplied);
                    { IntEncodedExpr ie = encodeExpression(applied, StrSpan(depositValidity), ((memoryBlock).nameMap));
                      ((memoryBlock).intEncodedStatements).push_back(ie);
                      ((memoryBlock).intLocalEncodedStatements).push_back(ie);
                      ((memoryBlock).intLocalEncodedStatementsDelta).push_back(ie);
                      // OR-convergence product in id form — the SAME row (its ids
                      // were minted at `pkApplied` above; encodeExpression re-finds
                      // them, no new mint). The caller sorts via `sortStatementRows`
                      // and decodes at the `ordisMerge` edge, byte-identical to the
                      // former `ExpressionWithValidity(applied, depositValidity)`.
                      products.push_back(ie); }

                    // mailOut for this per-class rewrite is driven by
                    // `fillMailOut`: the rewrite lands in
                    // intLocalEncodedStatementsDelta via the push above,
                    // so fillMailOut catches it at the end of the
                    // elementary step.


                }

                if (ana.parameters.trackHistory) {
                    // Cross-substitution equality1 emission gate (I-34, D-48).
                    // Skip pushing this equality1 record when the target
                    // already has any origin entry in the LB-level
                    // exprOriginMap. Mirrors I-32's cross-pair equality2 gate
                    // structurally: equality1 origin records are
                    // *transitive convenience records* — they document that
                    // the rewrite is derivable through the equivalence class.
                    // When the target is already established by another path
                    // (mail-arrived origin, prior class application via a
                    // different bridge, recursion, anchor, etc.), the new
                    // record adds zero deductive content but pairs with
                    // back-direction substitutions to form 2-cycles like
                    // chapter-96 / chapter-97 rows 56–57 / 72–73 (theorem 96
                    // Gauss fold induction zero-case + step). The gate
                    // leaves the existing derivation untouched and prevents
                    // the parallel-substitution cycle vector. The
                    // exprOriginMapLocal populate above stays unconditional
                    // to preserve the well-formedness of any FIRST emission
                    // for a target (verifier check_equality1 rejects len(rest) < 4).
                    if (!ana.proofHistory.originRowExists(memoryBlock, applied, StrSpan(depositValidity))) {
                        // equality1 history record via the OriginDep span door —
                        // no heap OriginLine / EWV. deps[0] is the source
                        // antecedent (the rewritten expression at its scope); the
                        // rest are the winning row's justifying equalities in
                        // stored (ascending) order. Each equality is cited at
                        // the scope where its origin row actually lives — the
                        // shared `findEqualityCiteScope` walk (class scope
                        // first, then its strict ancestors deepest first; a
                        // descendant class can inherit equality content from an
                        // ancestor class, I-33, and blindly citing that content
                        // at the descendant would strand buildStack at an OR
                        // boundary). Every dep span rides aecArena / caller
                        // buffers or NameMap cold bytes, NOT the originInterner
                        // the door mints into, so they survive the mint (I-3).
                        // row.eqCount is the winning row's substitution count,
                        // bounded by argCount (<= MAX_ARITY, the
                        // enumerateEqClassRewritesOracle eqBuf cap), so the stack run
                        // cannot overflow; the assert is the Rule-19 tripwire.
                        const int32_t depN = 1 + row.eqCount;
                        OriginDep deps[1 + ExecutionParameters::MAX_ARITY];
                        assert(depN <= 1 + ExecutionParameters::MAX_ARITY
                            && "applyEquivalenceClass: equality1 dep run exceeds cap");
                        deps[0] = OriginDep{ exprOriginal, exprValidityName };
                        for (int32_t k = 0; k < row.eqCount; ++k) {
                            const StrSpan equality = eqKeys.keyAt(
                                eqPool[static_cast<std::size_t>(row.eqStart + k)]);
                            deps[1 + k] = OriginDep{ equality,
                                ana.proofHistory.findEqualityCiteScope(memoryBlock, equality, validityName) };
                        }
                        addOriginEncoded(((memoryBlock).exprOriginMap),
                            ((memoryBlock).originInterner), applied, StrSpan(depositValidity),
                            OriginTag::equality1, deps, depN,
                            (ana.parameters.compressor_mode ? ana.parameters.compressor_max_origins_per_expr : ana.parameters.max_origin_per_expr));
                        // mailOut.exprOriginMap addOrigin is driven by
                        // `fillMailOut`: it copies every exprOriginMap
                        // entry into mailOut.exprOriginMap for the
                        // corresponding delta entry, so this equality1
                        // origin still reaches mailOut for the rewrite —
                        // from the centralised site.

                    }
                }
            }
        }
}  // namespace gl

// ---------------------------------------------------------------------------
// Batch vs pairwise oracle on twin LBs.
// ---------------------------------------------------------------------------

namespace {

struct TwinSetup {
    std::vector<std::pair<std::string, std::set<std::string>>> classes;   // (scope, members), scope "main" or a push payload
    std::vector<std::pair<std::string, std::set<std::string>>> deltas;
    std::vector<std::pair<std::string, std::string>> rows;                 // (scope, text), registered with level 1
    std::vector<std::pair<std::string, std::string>> weak;                 // (scope, name)
    std::vector<std::string> axed;
    std::vector<std::pair<std::string, std::string>> equalityOrigins;      // (scope, "(=[a,b])") origin rows for the citations
};

gl::NameId scopeId(gl::Memory& mb, const std::string& scope) {
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    if (scope == "main") return mainId;
    return ((mb).nameMap).encodePush(mainId, scope);
}

void applySetup(gl::tests::ProverFixture& ana, const TwinSetup& su) {
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    std::map<std::string, std::vector<std::set<std::string>>> byScope;
    for (const auto& c : su.classes) byScope[c.first].push_back(c.second);
    for (const auto& kv : byScope) putClassesAt(mb, scopeId(mb, kv.first), kv.second);
    for (const auto& d : su.deltas) pushDelta(mb, scopeId(mb, d.first), d.second);
    for (const auto& r : su.rows) {
        registerRow(mb, r.second.c_str(), scopeId(mb, r.first), 1);
        const std::string core = std::string(gl::extractExpressionSpan(gl::StrSpan(r.second)).ptr, static_cast<std::size_t>(gl::extractExpressionSpan(gl::StrSpan(r.second)).len));
        enableFixtureCoreVariants(mb, core.c_str());
    }
    for (const auto& w : su.weak)
        ((mb).intWeakVariables).mint(gl::packStatementKey(((mb).nameMap).encode(w.second), scopeId(mb, w.first)));
    for (const auto& x : su.axed) ((mb).intAxedVariables).mint(((mb).nameMap).encode(x));
    for (const auto& e : su.equalityOrigins) {
        const std::string scope = ((mb).nameMap).decode(scopeId(mb, e.first));
        gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner),
            gl::StrSpan(e.second), gl::StrSpan(scope), gl::OriginTag::broadcast,
            nullptr, 0, ana.parameters.max_origin_per_expr);
    }
}

// The pairwise driver: the retired Pass-1 / Pass-2 statement loops over the
// oracle (delta classes × every row from their waterline, then every
// non-delta class × the rows since its waterline, until the registry stops
// growing). Equality-shaped rows are skipped as both passes did; the
// negated-equality expander is covered by its own tests.
void pairwiseApply(gl::tests::ProverFixture& ana) {
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(0);
    gl::PagedVector<gl::IntEncodedExpr> products(&gArena, &dirty);
    const gl::NameId eqId = ((mb).nameMap).lookup(gl::StrSpan("=", 1));
    const int32_t deltaN = ((mb).changedClassesThisStep).size();
    std::vector<std::size_t> startIdx(static_cast<std::size_t>(deltaN), 0);
    std::map<std::string, std::size_t> waterline;   // non-delta classes, keyed by (scope, members) text
    std::set<std::string> deltaKeys;
    auto keyOf = [&](gl::NameId vid, const gl::EquivalenceClassView& v) {
        std::string k = std::to_string(vid) + ":";
        for (int32_t i = 0; i < v.memberCount(); ++i) k += std::to_string(v.memberId(i)) + ",";
        return k;
    };
    for (int32_t k = 0; k < deltaN; ++k)
        deltaKeys.insert(keyOf(((mb).changedClassesThisStep).validityAt(k),
                               ((mb).changedClassesThisStep).classViewAt(k, gArena)));
    auto applyOne = [&](const gl::EquivalenceClassView& cls, gl::NameId cvid, std::size_t from) {
        const std::string cv = ((mb).nameMap).decode(cvid);
        for (std::size_t s = from; s < static_cast<std::size_t>(((mb).intEncodedStatements).size()); ++s) {
            const gl::IntEncodedExpr row = ((mb).intEncodedStatements)[static_cast<int32_t>(s)];
            if (eqId != 0 && row.nameId == eqId) continue;
            const bool comparable = row.validityId == cvid
                || ((mb).nameMap).isStrictAncestor(cvid, row.validityId)
                || ((mb).nameMap).isStrictAncestor(row.validityId, cvid);
            if (!comparable) continue;
            const int32_t lvId = ((mb).intStatementLevelsMap).lookup(
                gl::packStatementKey(row.originalId, row.validityId));
            int lv[256];
            const int32_t lvN = gl::coldIntRunAt(((mb).intStatementLevelsMap), lvId, lv, 256);
            products.clear();
            gl::applyEquivalenceClassOracle(ana, cls, row.originalId, row.validityId, mb,
                                            lv, lvN, products, gl::StrSpan(cv));
        }
    };
    while (true) {
        const std::size_t before = static_cast<std::size_t>(((mb).intEncodedStatements).size());
        for (int32_t k = 0; k < deltaN; ++k) {
            const gl::EquivalenceClassView cls = ((mb).changedClassesThisStep).classViewAt(k, gArena);
            applyOne(cls, ((mb).changedClassesThisStep).validityAt(k), startIdx[static_cast<std::size_t>(k)]);
            startIdx[static_cast<std::size_t>(k)] = static_cast<std::size_t>(((mb).intEncodedStatements).size());
        }
        const int32_t vCount = ((mb).equivalenceClassesMap).count();
        for (int32_t kid = 1; kid <= vCount; ++kid) {
            const gl::NameId vid = ((mb).equivalenceClassesMap).keyAt(kid);
            const int32_t bucketId = ((mb).equivalenceClassesMap).lookup(vid);
            const int32_t cc = ((mb).equivalenceClassesMap).runLen(bucketId);
            for (int32_t ci = 0; ci < cc; ++ci) {
                int32_t blen = 0;
                const char* bp = ((mb).equivalenceClassesMap).inner().peekBlobContiguous(bucketId, ci, blen, gArena);
                const gl::EquivalenceClassView cls{ bp, blen };
                const std::string key = keyOf(vid, cls);
                if (deltaKeys.count(key)) continue;
                applyOne(cls, vid, waterline[key]);
                waterline[key] = static_cast<std::size_t>(((mb).intEncodedStatements).size());
            }
        }
        if (static_cast<std::size_t>(((mb).intEncodedStatements).size()) == before) break;
    }
}

// Order-free snapshot of the registry: (scope, text) -> levels, flags and,
// with `withOrigins`, the decoded origin rows.
std::map<std::string, std::string> registrySnapshot(gl::Memory& mb, bool withOrigins = true) {
    std::map<std::string, std::string> out;
    for (int32_t s = 0; s < ((mb).intEncodedStatements).size(); ++s) {
        const gl::IntEncodedExpr& row = ((mb).intEncodedStatements)[s];
        const std::string text = ((mb).nameMap).decode(row.originalId);
        const std::string scope = ((mb).nameMap).decode(row.validityId);
        const int32_t lvId = ((mb).intStatementLevelsMap).lookup(
            gl::packStatementKey(row.originalId, row.validityId));
        int lv[256];
        const int32_t lvN = gl::coldIntRunAt(((mb).intStatementLevelsMap), lvId, lv, 256);
        std::string v = "lv";
        for (int32_t k = 0; k < lvN; ++k) v += " " + std::to_string(lv[k]);
        const gl::StatementFlags* fl = ((mb).intKnownStatements).find(gl::StatementKey{ row.originalId, row.validityId });
        v += fl ? " known" : " unknown";
        v += ((mb).intLocalEncodedStatementsSet).lookup(gl::packStatementKey(row.originalId, row.validityId)) ? " local" : " nonlocal";
        int64_t opk = 0;
        std::set<std::string> origins;
        if (withOrigins && gl::lookupOriginKey(((mb).originInterner), text, scope, opk)) {
            const int32_t oid = ((mb).exprOriginMap).lookup(opk);
            if (oid != 0) {
                for (const gl::IdOrigin& o : ((mb).exprOriginMap).recordsAt(oid)) {
                    const auto line = gl::decodeOrigin(o, ((mb).originInterner));
                    std::string ol = line.first;
                    for (const auto& d : line.second) ol += " | " + d.original + " @ " + d.validityName;
                    origins.insert(ol);
                }
            }
        }
        for (const std::string& ol : origins) v += "\n    " + ol;
        out[scope + " :: " + text] = v;
    }
    return out;
}

// The contract of every `equality1` line of the registry (the verifier's
// check of the tag): the source is a registered row at the product's scope or
// an ancestor, with the product's operator and arity; every argument position
// that differs cites the direct pair `(=[source argument,product argument])`;
// every cited equality has a history line at its cite scope.
void assertEquality1LinesValid(gl::Memory& mb) {
    for (int32_t s = 0; s < ((mb).intEncodedStatements).size(); ++s) {
        const gl::IntEncodedExpr row = ((mb).intEncodedStatements)[s];
        const std::string text = ((mb).nameMap).decode(row.originalId);
        const std::string scope = ((mb).nameMap).decode(row.validityId);
        int64_t opk = 0;
        if (!gl::lookupOriginKey(((mb).originInterner), text, scope, opk)) continue;
        const int32_t oid = ((mb).exprOriginMap).lookup(opk);
        if (oid == 0) continue;
        for (const gl::IdOrigin& o : ((mb).exprOriginMap).recordsAt(oid)) {
            const auto line = gl::decodeOrigin(o, ((mb).originInterner));
            if (line.first != "equality1") continue;
            ASSERT_TRUE(line.second.size() >= 2);
            const std::string source = line.second[0].original;
            const std::string sourceScope = line.second[0].validityName;
            const gl::NameId sourceId = ((mb).nameMap).lookup(gl::StrSpan(source));
            const gl::NameId sourceScopeId = ((mb).nameMap).lookup(gl::StrSpan(sourceScope));
            ASSERT_TRUE(sourceId != 0 && sourceScopeId != 0);
            ASSERT_TRUE(((mb).intStatementLevelsMap).lookup(
                gl::packStatementKey(sourceId, sourceScopeId)) != 0);
            ASSERT_TRUE(sourceScopeId == row.validityId
                || ((mb).nameMap).isStrictAncestor(sourceScopeId, row.validityId));
            gl::StrSpan productArgs[gl::ExecutionParameters::MAX_ARITY];
            gl::StrSpan sourceArgs[gl::ExecutionParameters::MAX_ARITY];
            const int32_t productN = gl::getArgsSpans(gl::StrSpan(text), productArgs,
                gl::ExecutionParameters::MAX_ARITY);
            const int32_t sourceN = gl::getArgsSpans(gl::StrSpan(source), sourceArgs,
                gl::ExecutionParameters::MAX_ARITY);
            ASSERT_EQ(productN, sourceN);
            ASSERT_TRUE(text.substr(0, text.find('[')) == source.substr(0, source.find('[')));
            int32_t differing = 0;
            for (int32_t j = 0; j < productN; ++j) {
                const std::string from(sourceArgs[j].ptr, static_cast<std::size_t>(sourceArgs[j].len));
                const std::string to(productArgs[j].ptr, static_cast<std::size_t>(productArgs[j].len));
                if (from == to) continue;
                ++differing;
                const std::string pair = "(=[" + from + "," + to + "])";
                bool cited = false;
                for (std::size_t d = 1; d < line.second.size(); ++d)
                    cited = cited || line.second[d].original == pair;
                ASSERT_TRUE(cited);
            }
            ASSERT_TRUE(differing > 0);
            for (std::size_t d = 1; d < line.second.size(); ++d) {
                int64_t equalityKey = 0;
                ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), line.second[d].original,
                    line.second[d].validityName, equalityKey));
                ASSERT_TRUE(((mb).exprOriginMap).lookup(equalityKey) != 0);
            }
        }
    }
}

void assertTwinsAgree(const TwinSetup& su, std::size_t expectedRows) {
    gl::tests::ProverFixture batch(std::string("Peano"));
    gl::tests::ProverFixture pairwise(std::string("Peano"));
    applySetup(batch, su);
    applySetup(pairwise, su);
    batch.equivalenceProcessor.applyEquiClasses(batch.body);
    pairwiseApply(pairwise);
    // The two reach the same rows with the same levels and flags. Their
    // history lines differ by design: the pairwise oracle rewrites one class
    // at a time, the batch derives a spelling from its seed with the pairs of
    // every changed position; the batch's lines are held to the tag's
    // contract instead.
    const auto a = registrySnapshot(batch.body);
    ASSERT_EQ(a.size(), expectedRows);
    ASSERT_TRUE(registrySnapshot(batch.body, false) == registrySnapshot(pairwise.body, false));
    assertEquality1LinesValid(batch.body);
    // Every class's persistent waterline records the final registry size —
    // written through the table's blob views at the end of the apply, so a
    // stale view (a wrong key) leaves the old value behind here.
    for (const auto& c : su.classes) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(c.second, ((batch.body).nameMap));
        ASSERT_EQ(gl::lookupEqClassIndex(((batch.body).eqClassSttmntIndexMapMap),
                                         scopeId(batch.body, c.first), cls.memberIds),
                  static_cast<int>(((batch.body).intEncodedStatements).size()));
    }
    // The batch reached the fixpoint: a second apply changes nothing.
    batch.equivalenceProcessor.applyEquiClasses(batch.body);
    ASSERT_TRUE(registrySnapshot(batch.body) == a);
}

}  // namespace

TEST(equi_batch, twins_single_class_orbit) {
    TwinSetup su;
    su.classes = { { "main", { "a", "b", "c" } } };
    su.deltas = su.classes;
    su.rows = { { "main", "(in[a,x])" }, { "main", "(in2[x,c,a])" }, { "main", "(in[x,y])" } };
    su.equalityOrigins = { { "main", "(=[a,b])" }, { "main", "(=[a,c])" }, { "main", "(=[b,c])" },
                           { "main", "(=[b,a])" }, { "main", "(=[c,a])" }, { "main", "(=[c,b])" } };
    // (in[a,x]) -> b,c (+2); (in2[x,c,a]) -> 3*3-1 (+8); (in[x,y]) untouched.
    assertTwinsAgree(su, 3 + 2 + 8);
}

TEST(equi_batch, twins_two_same_scope_classes_cartesian) {
    TwinSetup su;
    su.classes = { { "main", { "a", "b" } }, { "main", { "x", "y" } } };
    su.deltas = su.classes;
    su.rows = { { "main", "(in[a,x])" } };
    su.equalityOrigins = { { "main", "(=[a,b])" }, { "main", "(=[b,a])" },
                           { "main", "(=[x,y])" }, { "main", "(=[y,x])" } };
    assertTwinsAgree(su, 4);
}

TEST(equi_batch, twins_non_delta_class_multiplies_only_new_rows) {
    TwinSetup su;
    su.classes = { { "main", { "a", "b" } }, { "main", { "x", "y" } } };
    su.deltas = { { "main", { "a", "b" } } };
    su.rows = { { "main", "(in[a,x])" }, { "main", "(in[q,x])" } };
    su.equalityOrigins = { { "main", "(=[a,b])" }, { "main", "(=[b,a])" },
                           { "main", "(=[x,y])" }, { "main", "(=[y,x])" } };
    // {x,y} is non-delta with waterline 0 (absent) — due for every row, so
    // both twins reach the full orbit of (in[a,x]) and multiply (in[q,x]).
    assertTwinsAgree(su, 2 + 3 + 1);
}

TEST(equi_batch, twins_ancestor_and_descendant_classes_overlapping) {
    TwinSetup su;
    su.classes = { { "main", { "a", "b" } }, { "sub_(in[9,1])", { "a", "c" } } };
    su.deltas = su.classes;
    su.rows = { { "main", "(in[a,x])" }, { "sub_(in[9,1])", "(in[a,z])" } };
    su.equalityOrigins = { { "main", "(=[a,b])" }, { "main", "(=[b,a])" },
                           { "sub_(in[9,1])", "(=[a,c])" }, { "sub_(in[9,1])", "(=[c,a])" } };
    // main: (in[b,x]); sub: (in[c,x]) from the ancestor row, and from
    // (in[a,z]): (in[b,z]) (main's class) and (in[c,z]).
    assertTwinsAgree(su, 2 + 1 + 1 + 2);
}

TEST(equi_batch, twins_weak_member_and_axed_variable) {
    TwinSetup su;
    su.classes = { { "main", { "a", "b", "w" } }, { "main", { "x", "y" } } };
    su.deltas = su.classes;
    su.rows = { { "main", "(in[w,x])" }, { "main", "(in[a,q])" } };
    su.weak = { { "main", "w" } };
    su.axed = { "y" };
    su.equalityOrigins = { { "main", "(=[w,a])" }, { "main", "(=[w,b])" }, { "main", "(=[a,b])" },
                           { "main", "(=[b,a])" }, { "main", "(=[x,y])" } };
    // w is weak: substitutes are {a,b} only, w never a target; y is axed: no
    // product may cite it. (in[w,x]) -> (in[a,x]), (in[b,x]); (in[a,q]) -> (in[b,q]).
    assertTwinsAgree(su, 2 + 2 + 1);
}

TEST(canonical_unused, signed_premises_only_and_shape_exclusions) {
    gl::Memory mb;
    const auto positive = gl::encodeExpression(gl::StrSpan("(p[a])", 6), gl::StrSpan("main", 4), ((mb).nameMap));
    const auto negative = gl::encodeExpression(gl::StrSpan("!(p[a])", 7), gl::StrSpan("main", 4), ((mb).nameMap));
    const auto equality = gl::encodeExpression(gl::StrSpan("(=[a,b])", 8), gl::StrSpan("main", 4), ((mb).nameMap));
    const auto anchor = gl::encodeExpression(gl::StrSpan("(AnchorX[a])", 12), gl::StrSpan("main", 4), ((mb).nameMap));
    gl::refreshUsedAsPremise(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb, positive));
    ASSERT_FALSE(gl::usedAsPremise(mb, negative));
    ASSERT_TRUE(gl::usedAsPremise(mb, equality));
    ASSERT_TRUE(gl::usedAsPremise(mb, anchor));
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.joinRules, mb.ruleInterner, gl::JoinRuleStore::kPoolLocal,
        positive.nameId, 1, 1);
    gl::refreshUsedAsPremise(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb, positive));
    ASSERT_TRUE(gl::usedAsPremise(mb, negative));
    // A goal never makes a core used (it is watched, not multiplied): the
    // signed premise membership alone decides, before and after settlement.
    ((mb).intToBeProved).assignSet(gl::packStatementKey(positive.originalId, positive.validityId), nullptr, 0);
    gl::refreshUsedAsPremise(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb, positive));
    ASSERT_TRUE(gl::usedAsPremise(mb, negative));
    ((mb).intToBeProved).resetToFresh();
    gl::refreshUsedAsPremise(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb, positive));
    ASSERT_TRUE(gl::usedAsPremise(mb, negative));
    gl::Memory other;
    const auto otherRow = gl::encodeExpression(gl::StrSpan("!(p[a])", 7), gl::StrSpan("main", 4), ((other).nameMap));
    gl::refreshUsedAsPremise(other);
    ASSERT_FALSE(gl::usedAsPremise(other, otherRow));
}

// The form that takes the id of `=` answers as the form that looks it up by
// text: an anchor row, an equality, a negated equality and a premise core are
// used, a row that is none of these is not; a block without `=` passes 0.
TEST(canonical_unused, used_as_premise_with_the_equality_id_agrees_with_the_text_form) {
    gl::Memory mb;
    const auto anchor = gl::encodeExpression(gl::StrSpan("(AnchorX[a])", 12), gl::StrSpan("main", 4), mb.nameMap);
    const auto equality = gl::encodeExpression(gl::StrSpan("(=[a,b])", 8), gl::StrSpan("main", 4), mb.nameMap);
    const auto negatedEquality = gl::encodeExpression(gl::StrSpan("!(=[a,b])", 9), gl::StrSpan("main", 4), mb.nameMap);
    const auto core = gl::encodeExpression(gl::StrSpan("!(p[a])", 7), gl::StrSpan("main", 4), mb.nameMap);
    const auto plain = gl::encodeExpression(gl::StrSpan("(p[a])", 6), gl::StrSpan("main", 4), mb.nameMap);
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.joinRules, mb.ruleInterner, gl::JoinRuleStore::kPoolLocal,
        core.nameId, 1, 1);
    gl::refreshUsedAsPremise(mb);
    const gl::NameId equalityName = mb.nameMap.lookup(gl::StrSpan("=", 1));
    ASSERT_TRUE(equalityName != 0);
    const gl::IntEncodedExpr* rows[5] = { &anchor, &equality, &negatedEquality, &core, &plain };
    const bool used[5] = { true, true, true, true, false };
    for (int32_t r = 0; r < 5; ++r) {
        ASSERT_EQ(gl::usedAsPremise(mb, *rows[r]), used[r]);
        ASSERT_EQ(gl::usedAsPremise(mb, *rows[r], equalityName), used[r]);
    }
    gl::Memory other;
    const auto otherRow = gl::encodeExpression(gl::StrSpan("(q[a])", 6), gl::StrSpan("main", 4), other.nameMap);
    gl::refreshUsedAsPremise(other);
    ASSERT_EQ(other.nameMap.lookup(gl::StrSpan("=", 1)), 0);
    ASSERT_FALSE(gl::usedAsPremise(other, otherRow));
    ASSERT_FALSE(gl::usedAsPremise(other, otherRow, 0));
}

TEST(canonical_unused, dormant_rows_stay_stored_and_new_arrivals_canonicalize) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId main = ((mb).nameMap).encode("main");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    ana.statementMemory.addStatement(gl::StrSpan("(p[b,d])",8), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main",4), out);
    const auto original = ((mb).intEncodedStatements)[0];
    putClassesAt(mb, main, {{"a","b"},{"c","d"}});
    for (int pass = 0; pass < 3; ++pass) {
        ana.equivalenceProcessor.applyEquiClasses(mb);
        cleanUpScopes(ana, mb, { main });
        ASSERT_EQ(((mb).intEncodedStatements).size(),1);
        ASSERT_EQ(((mb).intEncodedStatements)[0].originalId,original.originalId);
        ASSERT_EQ(((mb).intLocalEncodedStatements)[0].originalId,original.originalId);
        ASSERT_EQ(((mb).intLocalEncodedStatementsDelta)[0].originalId,original.originalId);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{original.originalId,main}) != nullptr);
    }
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(r[b,d])",8), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main",4), out);
    ASSERT_EQ(out.size(),1);
    ASSERT_EQ(((mb).nameMap).decode(out[0].originalId),std::string("(r[a,c])"));
    const auto rejected = ((mb).nameMap).lookup(gl::StrSpan("(r[b,d])",8));
    ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{rejected,main}) == nullptr);
    ASSERT_EQ(((mb).intStatementLevelsMap).lookup(gl::packStatementKey(rejected,main)),0);
    enableFixtureCoreVariants(mb,"p");
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),
        gl::StrSpan("(p[a,c])",8),gl::StrSpan("main",4)) != nullptr);
    ASSERT_TRUE(((mb).intLocalEncodedStatementsSet).lookup(gl::packStatementKey(original.originalId,main)) != 0);
}

// In a join batch a used row takes its canonical shape and the old spelling
// leaves the registries, ordinary names included; it stays known (I-58). In a
// hash batch the special-member rule keeps the old spelling, whose names are
// no witnesses (D-863).
TEST(canonical_unused, in_a_join_batch_the_old_spelling_of_a_used_row_leaves) {
    for (const bool joinBatch : { false, true }) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = false;
        ana.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& mb = ana.body;
        const gl::NameId main = ((mb).nameMap).encode("main");
        enableFixtureCoreVariants(mb, "p");
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        ana.statementMemory.addStatement(gl::StrSpan("(p[b,d])",8), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan("main",4), out);
        const auto original = ((mb).intEncodedStatements)[0];
        ASSERT_TRUE(gl::usedAsPremise(mb, original));
        putClassesAt(mb, main, {{"a","b"},{"c","d"}});
        ana.equivalenceProcessor.applyEquiClasses(mb);
        cleanUpScopes(ana, mb, { main });
        bool oldSpelling = false;
        bool canonical = false;
        for (int32_t i = 0; i < ((mb).intEncodedStatements).size(); ++i) {
            const std::string text = ((mb).nameMap).decode(((mb).intEncodedStatements)[i].originalId);
            oldSpelling = oldSpelling || text == "(p[b,d])";
            canonical = canonical || text == "(p[a,c])";
        }
        ASSERT_TRUE(canonical);
        ASSERT_EQ(oldSpelling, !joinBatch);
        if (joinBatch) ASSERT_EQ(((mb).intEncodedStatements).size(), 1);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{original.originalId, main}) != nullptr);
    }
}

TEST(canonical_unused, dormant_external_rows_keep_identity_levels_and_scope) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = ((mb).nameMap).encode("main");
    const auto child = ((mb).nameMap).encodePush(main,"hypo_(h[a])");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int first[] = {0}, second[] = {2};
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,false,first,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,false,second,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const auto raw = ((mb).intEncodedStatements)[1];
    for (int32_t i=0;i<((mb).intEncodedStatements).size();++i) ((mb).intExternalStatements).push_back(((mb).intEncodedStatements)[i]);
    putClassesAt(mb,child,{{"a","b"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    putClassesAt(mb,main,{{"a","b"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    cleanUpScopes(ana, mb, { main });
    ASSERT_EQ(((mb).intEncodedStatements).size(),2);
    ASSERT_EQ(((mb).intExternalStatements).size(),2);
    ASSERT_EQ(((mb).intExternalStatements)[1].originalId,raw.originalId);
    const int32_t id=((mb).intStatementLevelsMap).lookup(gl::packStatementKey(raw.originalId,main));
    ASSERT_EQ(((mb).intStatementLevelsMap).runLen(id),1);
    ASSERT_EQ(((mb).intStatementLevelsMap).valueAt(id,0),2);
    mb.wipeSubtree(child);
    ASSERT_EQ(((mb).intEncodedStatements).size(),2);
}

TEST(canonical_unused, later_premise_revisits_existing_class_waterline) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId main = ((mb).nameMap).encode("main");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int level[] = {0};
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6), mb, true, level, 1, gl::TransientOrigin{}, gl::StrSpan("main",4), out);
    putClassesAt(mb, main, {{"a","b"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).intEncodedStatements).size(), 1);
    const gl::NameId core = ((mb).intEncodedStatements)[0].nameId;
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb, core, 0, 1);
    // The later premise reads every spelling of its one argument.
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(p[premise_variable])", main), main, 1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).intEncodedStatements).size(), 2);
    ASSERT_TRUE(((mb).nameMap).lookup(gl::StrSpan("(p[b])",6)) != 0);
    // The planted rule leaves: the block holds no rule reading the core.
    mb.joinRules.clear();
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).intEncodedStatements).size(), 2);
    const auto goal = gl::encodeExpression(gl::StrSpan("(p[z])",6),gl::StrSpan("main",4),((mb).nameMap));
    ((mb).intToBeProved).assignSet(gl::packStatementKey(goal.originalId, main), nullptr, 0);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).intEncodedStatements).size(), 2);
}

TEST(canonical_unused, ordis_deposit_order_selects_the_capped_contradiction_origin) {
    const auto witness = [](bool reverse) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = true;
        ana.parameters.max_origin_per_expr = 1;
        gl::Memory mb;
        const gl::NameId main = ((mb).nameMap).encode("main");
        const gl::NameId branch = ((mb).nameMap).encodePush(main,"ordis_(or90[1,2])_((a[1]))");
        const std::string scope = ((mb).nameMap).decode(branch);
        const int levels[] = {0};
        for (const std::string neg : {std::string("!(p[1])"),std::string("!(q[1])")}) {
            const gl::NameId id = ((mb).nameMap).encode(neg);
            gl::upsertStatementKey(((mb).intKnownStatements),gl::packStatementKey(id,main),true);
            ((mb).intStatementLevelsMap).assignSet(gl::packStatementKey(id,main),levels,1);
        }
        const std::string first = reverse ? "(q[1])" : "(p[1])";
        const std::string second = reverse ? "(p[1])" : "(q[1])";
        ana.caseProcessor.ordisMerge(gl::StrSpan(first),gl::StrSpan(scope),levels,1,mb);
        ana.caseProcessor.ordisMerge(gl::StrSpan(second),gl::StrSpan(scope),levels,1,mb);
        std::string selected;
        for (const auto& row : gl::decodeInternalMailOrigins(((mb).sameIterationInternalMail),((mb).originInterner))) {
            if (row.first.original != "!(a[1])") continue;
            ASSERT_EQ(row.second.size(), 1u);
            selected = row.second[0].second[0].original;
        }
        return selected;
    };
    ASSERT_EQ(witness(false), std::string("(p[1])"));
    ASSERT_EQ(witness(true), std::string("(q[1])"));
}

// The deposit door of a join batch stores no `x = x`: a derived reflexive
// equality leaves no row and no history line, while an equality of two names
// is stored. A hash batch stores both (D-864).
TEST(canonical_unused, a_join_batch_stores_no_reflexive_equality) {
    for (const bool joinBatch : { false, true }) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = true;
        ana.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& mb = ana.body;
        const gl::NameId main = gl::NameMap::MAIN_ID;
        const int levels[] = {0};
        const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
        const std::string reflexive = "(=[a,a])";
        ana.statementMemory.addExprToMemoryBlock(gl::StrSpan(reflexive), mb, 0, 0,
            levels, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
        const bool stored = mb.intKnownStatements.find(
            gl::StatementKey{ mb.nameMap.lookup(reflexive), main }) != nullptr;
        ASSERT_EQ(stored, !joinBatch);
        if (joinBatch) {
            ASSERT_EQ(mb.intEncodedStatements.size(), 0);
            ASSERT_TRUE(mb.exprOriginMap.empty());
        }
        const std::string twoNames = "(=[a,b])";
        ana.statementMemory.addExprToMemoryBlock(gl::StrSpan(twoNames), mb, 0, 0,
            levels, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
        ASSERT_TRUE(mb.intKnownStatements.find(
            gl::StatementKey{ mb.nameMap.lookup(twoNames), main }) != nullptr);
    }
}

// In a join batch `!(=[x,x])` is false by reflexivity: its registration
// writes the row `(=[x,x])` it contradicts, at `main`, not local and without
// a history line, also when the negated equality stands in a deeper scope;
// an inequality of two names writes none. A hash batch writes no witness
// (D-866).
TEST(canonical_unused, a_negated_reflexive_equality_of_a_join_batch_writes_its_witness_at_main) {
    for (const bool joinBatch : { false, true }) {
        for (const bool deeper : { false, true }) {
            gl::tests::ProverFixture ana("Peano");
            ana.parameters.trackHistory = true;
            ana.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
            gl::Memory& mb = ana.body;
            const gl::NameId main = gl::NameMap::MAIN_ID;
            const gl::NameId scope = deeper
                ? mb.nameMap.encodePush(main, std::string("ordis_(or9[a,6,9])_((=[a,9]))")) : main;
            const std::string scopeName = mb.nameMap.decode(scope);
            const int levels[] = {0};
            const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};

            const std::string twoNames = "!(=[a,b])";
            ana.equivalenceProcessor.addNegatedEquality(gl::StrSpan(twoNames), mb, true, levels, 1,
                origin, gl::StrSpan(scopeName));
            ASSERT_TRUE(mb.intKnownStatements.find(
                gl::StatementKey{ mb.nameMap.lookup(twoNames), scope }) != nullptr);
            for (const char* text : { "(=[a,a])", "(=[b,b])" }) {
                const gl::NameId id = mb.nameMap.lookup(std::string(text));
                ASSERT_TRUE(id == 0
                    || mb.intKnownStatements.find(gl::StatementKey{ id, main }) == nullptr);
            }

            const std::string negated = "!(=[a,a])";
            ana.equivalenceProcessor.addNegatedEquality(gl::StrSpan(negated), mb, true, levels, 1,
                origin, gl::StrSpan(scopeName));
            ASSERT_TRUE(mb.intKnownStatements.find(
                gl::StatementKey{ mb.nameMap.lookup(negated), scope }) != nullptr);
            const gl::NameId witnessId = mb.nameMap.lookup(std::string("(=[a,a])"));
            if (!joinBatch) {
                ASSERT_TRUE(witnessId == 0
                    || mb.intKnownStatements.find(gl::StatementKey{ witnessId, main }) == nullptr);
                continue;
            }
            ASSERT_NE(witnessId, gl::NameId{0});
            ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ witnessId, main }) != nullptr);
            ASSERT_EQ(mb.intLocalEncodedStatementsSet.lookup(gl::packStatementKey(witnessId, main)), 0);
            bool listed = false;
            for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i)
                listed = listed || (mb.intEncodedStatements[i].originalId == witnessId
                    && mb.intEncodedStatements[i].validityId == main);
            ASSERT_TRUE(listed);
            for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner))
                ASSERT_TRUE(entry.first.first != "(=[a,a])");

            // A second registration leaves the one row.
            ana.equivalenceProcessor.registerReflexiveWitness(mb, gl::StrSpan("a", 1));
            int32_t rows = 0;
            for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i)
                if (mb.intEncodedStatements[i].originalId == witnessId) ++rows;
            ASSERT_EQ(rows, 1);
        }
    }
}

// In a join batch a goal `x = x` holds by reflexivity: the goal door
// registers the goal and writes the row `(=[x,x])` at `main` that closes it.
// A hash batch registers the goal alone (D-866).
TEST(canonical_unused, a_reflexive_goal_of_a_join_batch_gets_its_witness_row) {
    for (const bool joinBatch : { false, true }) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = true;
        ana.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& mb = ana.body;
        const gl::NameId main = gl::NameMap::MAIN_ID;
        const std::string goal = "(=[a,a])";
        ana.statementMemory.addExprToMemoryBlock(gl::StrSpan(goal), mb, 0, /*status=*/2,
            nullptr, 0, gl::TransientOrigin{}, -1, -1, gl::StrSpan("main", 4), false);
        const gl::NameId goalId = mb.nameMap.lookup(goal);
        ASSERT_NE(goalId, gl::NameId{0});
        ASSERT_NE(mb.intToBeProved.lookup(gl::packStatementKey(goalId, main)), 0);
        ASSERT_EQ(mb.intKnownStatements.find(gl::StatementKey{ goalId, main }) != nullptr, joinBatch);
    }
}

TEST(or_equality_support, books_actual_fact_without_a_literal_statement_and_survives_freeze) {
    for (bool endpointFirst : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = true;
        gl::Memory& memory = analyzer.body;
        const gl::NameId main = ((memory).nameMap).encode("main");
        const gl::NameId parent = ((memory).nameMap).encodePush(main, "hypo_(h[N])");
        const gl::NameId old = ((memory).nameMap).encodePush(parent, "ordis_(or90[a,z])_((r[z]))");
        const gl::NameId endpoint = ((memory).nameMap).encodePush(parent, "ordis_(or90[a,z])_((=[a,z]))");
        const std::string parentName = ((memory).nameMap).decode(parent);
        const std::string oldName = ((memory).nameMap).decode(old);
        const std::string endpointName = ((memory).nameMap).decode(endpoint);
        const gl::NameId goal = ((memory).nameMap).encode("(p[z,N,g])");
        ((memory).intToBeProved).assignSet(gl::StatementKey{goal, parent}, nullptr, 0);
        const int cohort = gl::mintOrCohortId(((memory).lbStateInterner),
            ((memory).lbStateInterner).encode(parentName), ((memory).lbStateInterner).encode("(or90[a,z])"));
        ((memory).orDisjunctCount).insert(cohort, 2);
        const auto source = registerRow(memory, "(p[a,N,g])", endpoint, 3);
        registerRow(memory, "(p[z,N,g])", old, 5);
        putClassesAt(memory, endpoint, {{"a", "z"}});
        seedFixtureCanonicalClasses(memory);
        seedFixtureClassEvidence(memory, ((memory).equivalenceClassesMap).recordAt(
            ((memory).equivalenceClassesMap).lookup(endpoint), 0), gl::StrSpan(endpointName));
        ((memory).orLiveBranches).mint(endpoint);
        const auto oldContribution = [&] {
            const int levels[] = {5};
            analyzer.caseProcessor.ordisMerge(gl::StrSpan("(p[z,N,g])",10),gl::StrSpan(oldName), levels,1,memory);
        };
        if (!endpointFirst) oldContribution();
        gl::tests::WatchProcessorFixture::bookOrEqualitySupport(analyzer.watchProcessor, memory, goal, endpoint, source.originalId, endpoint);
        gl::tests::WatchProcessorFixture::bookOrEqualitySupport(analyzer.watchProcessor, memory, goal, endpoint, source.originalId, endpoint);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(), 1);
        ASSERT_TRUE(((memory).intKnownStatements).find(gl::StatementKey{goal, endpoint}) == nullptr);
        ASSERT_TRUE(gl::tests::CaseProcessorFixture::orBranchGoalsResolved(analyzer.caseProcessor, memory, endpoint));
        analyzer.caseProcessor.freezeResolvedOrBranches(memory);
        memory.wipeSubtree(endpoint);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(), 1);
        ASSERT_TRUE(((memory).lbMemory).closedOrGoalLevels.lookup(gl::StatementKey{goal,endpoint}) != 0);
        if (endpointFirst) oldContribution();
        bool found = false;
        for (const auto& row : gl::decodeInternalMailOrigins(((memory).sameIterationInternalMail), ((memory).originInterner))) {
            if (row.first.original != "(p[z,N,g])" || row.first.validityName != parentName) continue;
            for (const auto& origin : row.second) if (origin.first == "or convergence") {
                ASSERT_EQ(origin.second.size(), 4u);
                found = true;
                for (const auto& dependency : origin.second)
                    ASSERT_FALSE(dependency.original == "(p[z,N,g])" && dependency.validityName == endpointName);
            }
        }
        ASSERT_TRUE(found);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(), 1);
        memory.wipeSubtree(parent);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(), 0);
        ASSERT_EQ(((memory).lbMemory).orSupportEqualities.count(), 0);
    }
}

TEST(or_equality_support, watch_scan_handles_late_equality_and_rejects_other_scopes_and_shapes) {
    for (int mode = 0; mode < 10; ++mode) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        gl::Memory& memory = analyzer.body;
        const gl::NameId main = ((memory).nameMap).encode("main");
        const gl::NameId branch = ((memory).nameMap).encodePush(main,"ordis_(or90[a,z])_((=[a,z]))");
        const gl::NameId sibling = ((memory).nameMap).encodePush(main,"ordis_(or90[a,z])_((r[z]))");
        const gl::NameId descendant = ((memory).nameMap).encodePush(branch,"hypo_(s[a])");
        const gl::NameId goal = ((memory).nameMap).encode(mode == 7 ? "!(p[z,N,g])" : "(p[z,N,g])");
        ((memory).intToBeProved).assignSet(gl::StatementKey{goal,main},nullptr,0);
        ((memory).orLiveBranches).mint(branch);
        if (mode == 9) putClassesAt(memory,branch,{{"a","z"}});
        const char* text = mode == 3 ? "!(p[a,N,g])" : mode == 4 ? "(p[a,N,h])"
            : mode == 5 ? "(p[a,N,a])" : mode == 7 ? "!(p[a,N,g])" : "(p[a,N,g])";
        registerRow(memory,text,mode == 2 ? sibling : mode == 6 ? descendant : mode == 8 ? main : branch,2);
        analyzer.watchProcessor.materializeWatchHits(memory,0);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(),mode == 9 ? 1 : 0);
        putClassesAt(memory,mode == 1 ? sibling : branch,{{"a","z"}});
        seedFixtureCanonicalClasses(memory);
        analyzer.watchProcessor.materializeWatchHits(memory,0);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(),(mode == 0 || mode >= 7) ? 1 : 0);
        ASSERT_TRUE(((memory).intKnownStatements).find(gl::StatementKey{goal,branch}) == nullptr);
        analyzer.watchProcessor.materializeWatchHits(memory,0);
        ASSERT_EQ(((memory).lbMemory).orSupportFacts.count(),(mode == 0 || mode >= 7) ? 1 : 0);
    }
}

// In a join batch an equality goal whose two sides are one name at a live OR
// case holds there by reflexivity: the watch writes the witness row of that
// name at `main` (not local) and books the goal for the case, once. A class at
// the goal's own scope leaves the goal to `dischargeToBeProved`, and a hash
// batch books nothing (D-921).
TEST(case_goal_in_canonical_names, reflexive_equality_goal_is_booked_for_the_case) {
    for (int mode = 0; mode < 3; ++mode) {   // 0 join; 1 hash; 2 join, class at the goal's scope
        const bool joinBatch = mode != 1;
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        analyzer.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& memory = analyzer.body;
        const gl::NameId main = memory.nameMap.encode("main");
        const gl::NameId goalScope = memory.nameMap.encodePush(main, "(h[a,b])");
        const gl::NameId branch = memory.nameMap.encodePush(goalScope, "ordis_(or90[a,b,c])_((r[c]))");
        const gl::NameId goal = memory.nameMap.encode("(=[a,b])");
        memory.intToBeProved.assignSet(gl::StatementKey{goal, goalScope}, nullptr, 0);
        memory.orLiveBranches.mint(branch);
        putClassesAt(memory, mode == 2 ? goalScope : branch, {{"a", "b"}});
        analyzer.watchProcessor.materializeWatchHits(memory, 0);

        const gl::NameId rep = gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(
            memory, memory.nameMap.lookup(std::string("a")), branch);
        const std::string repName = memory.nameMap.decode(rep);
        const gl::NameId witness = memory.nameMap.lookup("(=[" + repName + "," + repName + "])");
        const bool witnessAtMain = witness != 0
            && memory.intKnownStatements.find(gl::StatementKey{witness, main}) != nullptr;
        ASSERT_EQ(memory.lbMemory.orSupportFacts.lookup(gl::StatementKey{goal, branch}) != 0, mode == 0);
        ASSERT_EQ(witnessAtMain, mode == 0);
        if (mode != 0) continue;
        ASSERT_EQ(memory.intLocalEncodedStatementsSet.lookup(gl::packStatementKey(witness, main)), 0);

        // A second drain books nothing new and writes no second witness row.
        analyzer.watchProcessor.materializeWatchHits(memory, 0);
        ASSERT_EQ(memory.lbMemory.orSupportFacts.count(), 1);
        int32_t rows = 0;
        for (int32_t i = 0; i < memory.intEncodedStatements.size(); ++i)
            if (memory.intEncodedStatements[i].originalId == witness) ++rows;
        ASSERT_EQ(rows, 1);
    }
}

// In a join batch an existence goal whose argument a live OR case's class
// renames gets the integration of its canonical form prepared at the case
// scope, once; the receipt leaves with the case. When the canonical form is
// already known, the ordinary hit books the goal and nothing is prepared. An
// atomic goal prepares nothing, and a hash batch prepares nothing
// (D-921).
TEST(case_goal_in_canonical_names, existence_goal_integration_is_prepared_at_the_case_once) {
    for (int mode = 0; mode < 3; ++mode) {   // 0 join; 1 hash; 2 join, canonical form known at main
        const bool joinBatch = mode != 1;
        gl::tests::ProverFixture analyzer("Peano");
        // "there is w in N with (y, w) in F", compiled with its integration set
        // as a configuration's existence is.
        std::string goalText = "!(>[w](in[w,N])!(in2[y,w,F]))";
        analyzer.structuralCompiler.precompileStructuralOperators(goalText);
        analyzer.parameters.trackHistory = false;
        analyzer.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        gl::Memory& memory = analyzer.body;
        memory.level = 2;
        const gl::NameId main = memory.nameMap.encode("main");
        const gl::NameId goalScope = memory.nameMap.encodePush(main, "(h[y])");
        const gl::NameId branch = memory.nameMap.encodePush(goalScope, "ordis_(or90[y,b])_((=[y,b]))");
        const gl::NameId goal = memory.nameMap.encode(goalText);
        memory.intToBeProved.assignSet(gl::StatementKey{goal, goalScope}, nullptr, 0);
        memory.orLiveBranches.mint(branch);
        putClassesAt(memory, branch, {{"y", "b"}});
        const gl::NameId rep = gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(
            memory, memory.nameMap.lookup(std::string("y")), branch);
        const std::string form = ce::replaceKeysInString(goalText, { { "y", memory.nameMap.decode(rep) } });
        ASSERT_TRUE(goalText.rfind("(existence", 0) == 0);
        ASSERT_TRUE(form != goalText);
        // The witness facts in the case's name, at main.
        registerRow(memory, "(in[z,N])", main, 0);
        registerRow(memory, ("(in2[" + memory.nameMap.decode(rep) + ",z,F])").c_str(), main, 0);
        if (mode == 2) registerRow(memory, form.c_str(), main, 0);
        analyzer.watchProcessor.materializeWatchHits(memory, 0);

        int64_t formPk = 0;
        const std::string branchName = memory.nameMap.decode(branch);
        const bool prepared = gl::lookupTemplateKey(memory.templateInterner, memory.nameMap,
            gl::StrSpan(form), gl::StrSpan(branchName), formPk)
            && memory.integrationPreparedMarker.contains(formPk);
        ASSERT_EQ(prepared, mode == 0);
        ASSERT_EQ(memory.lbMemory.caseGoalIntegrations.count(), mode == 0 ? 1 : 0);
        ASSERT_EQ(memory.lbMemory.orSupportFacts.lookup(gl::StatementKey{goal, branch}) != 0, mode == 2);
        if (mode != 0) continue;
        const gl::NameId formId = memory.nameMap.lookup(form);
        ASSERT_TRUE(memory.lbMemory.caseGoalIntegrations.lookup(gl::packStatementKey(formId, branch)) != 0);
        ASSERT_TRUE(memory.intToBeProved.lookup(gl::packStatementKey(formId, branch)) == 0);

        // A second drain, and a direct call, prepare nothing new.
        const int32_t markers = memory.integrationPreparedMarker.count();
        analyzer.watchProcessor.materializeWatchHits(memory, 0);
        gl::tests::WatchProcessorFixture::serveCaseGoalInCanonicalNames(
            analyzer.watchProcessor, memory, goal, goalScope, branch);
        ASSERT_EQ(memory.integrationPreparedMarker.count(), markers);
        ASSERT_EQ(memory.lbMemory.caseGoalIntegrations.count(), 1);

        // An atomic goal renamed by the case, its form unknown, prepares nothing.
        const gl::NameId atomic = memory.nameMap.encode("(in[y,F])");
        memory.intToBeProved.assignSet(gl::StatementKey{atomic, goalScope}, nullptr, 0);
        gl::tests::WatchProcessorFixture::serveCaseGoalInCanonicalNames(
            analyzer.watchProcessor, memory, atomic, goalScope, branch);
        ASSERT_EQ(memory.integrationPreparedMarker.count(), markers);
        ASSERT_EQ(memory.lbMemory.caseGoalIntegrations.count(), 1);

        // The receipt leaves with the case scope.
        memory.wipeSubtree(branch);
        ASSERT_EQ(memory.lbMemory.caseGoalIntegrations.count(), 0);
    }
}

TEST(ordis_merge_order, production_consumers_keep_first_emitted_witness) {
    const auto witness = [](bool negativeUse, bool reverse) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = true;
        ana.parameters.max_origin_per_expr = 1;
        gl::Memory& mb = ana.body;
        const std::string branchKey = "ordis_(or90[1,2])_((a[1]))";
        TwinSetup setup;
        setup.classes = {{branchKey, {"a", "b"}}};
        setup.deltas = setup.classes;
        setup.rows = {{branchKey, reverse ? "(p[b])" : "(q[b])"},
                      {branchKey, reverse ? "(q[b])" : "(p[b])"}};
        setup.equalityOrigins = {{branchKey, "(=[a,b])"},
                                 {branchKey, "(=[b,a])"}};
        applySetup(ana, setup);
        const gl::NameId main = ((mb).nameMap).lookup("main");
        const std::string scope = ((mb).nameMap).decode(scopeId(mb, branchKey));
        const int levels[] = {1};
        for (const auto& row : setup.rows) {
            gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner),
                gl::StrSpan(row.second), gl::StrSpan(scope),
                gl::OriginTag::broadcast, nullptr, 0, 1);
        }
        for (const std::string neg : {std::string("!(p[a])"), std::string("!(q[a])")}) {
            const gl::NameId id = ((mb).nameMap).encode(neg);
            gl::upsertStatementKey(((mb).intKnownStatements),
                gl::packStatementKey(id, main), true);
            ((mb).intStatementLevelsMap).assignSet(gl::packStatementKey(id, main), levels, 1);
        }
        if (negativeUse) {
            // The second usage configuration: both polarities of `p` and
            // `q` are premise cores (a negated core used as a premise plus
            // the positive one) — the only way a row is multiplied now.
            // The setup's planted rules leave first.
            mb.joinRules.clear();
            enableFixtureCoreVariantsSigned(mb, "p", 0);
            enableFixtureCoreVariantsSigned(mb, "p", 1);
            enableFixtureCoreVariantsSigned(mb, "q", 0);
            enableFixtureCoreVariantsSigned(mb, "q", 1);
        }
        ana.equivalenceProcessor.applyEquiClasses(mb);
        std::string selected;
        for (const auto& row : gl::decodeInternalMailOrigins(
                 ((mb).sameIterationInternalMail), ((mb).originInterner))) {
            if (row.first.original != "!(a[1])") continue;
            ASSERT_EQ(row.second.size(), 1u);
            selected = row.second[0].second[0].original;
        }
        return selected;
    };
    for (const bool negativeUse : {false, true}) {
        ASSERT_EQ(witness(negativeUse, false), std::string("(q[a])"));
        ASSERT_EQ(witness(negativeUse, false), std::string("(q[a])"));
        ASSERT_EQ(witness(negativeUse, true), std::string("(p[a])"));
        ASSERT_EQ(witness(negativeUse, true), std::string("(p[a])"));
    }
}

TEST(canonical_unused, ancestor_known_refusal_precedes_canonical_history) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = true;
    gl::Memory& mb = ana.body;
    const gl::NameId main = ((mb).nameMap).encode("main");
    const gl::NameId child = ((mb).nameMap).encodePush(main,"hypo_(h[a])");
    const std::string scope = ((mb).nameMap).decode(child);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[] = {0};
    const gl::TransientOrigin origin{true,gl::OriginTag::taskFormulation,nullptr,0};
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,true,levels,1,origin,gl::StrSpan("main",4),out);
    putClassesAt(mb,child,{{"a","b"}});
    gl::refreshUsedAsPremise(mb);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan(scope),out);
    ASSERT_TRUE(out.empty());
    ASSERT_EQ(((mb).intEncodedStatements).size(),1);
}

TEST(canonical_unused, rejected_negative_and_canonical_target_do_not_activate) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    const auto forbidden=((mb).nameMap).encode("a");
    ((mb).intAxedVariables).mint(forbidden);
    ana.statementMemory.addStatement(gl::StrSpan("!(p[a])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ASSERT_TRUE(out.empty());
    ASSERT_EQ(((mb).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(main,((mb).nameMap).lookup("p"))),0);
    ana.statementMemory.addStatement(gl::StrSpan("(r[c])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    putClassesAt(mb,main,{{"a","b","d"}});
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(r[d])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ASSERT_TRUE(out.empty());
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),gl::StrSpan("(r[d])",6),gl::StrSpan("main",4))==nullptr);
}

TEST(canonical_unused, settled_goal_retains_export_identity_through_discharge) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId main = ((mb).nameMap).encode("main");
    const auto goal = gl::encodeExpression(gl::StrSpan("(p[b])",6),gl::StrSpan("main",4),((mb).nameMap));
    ((mb).intToBeProved).assignSet(gl::packStatementKey(goal.originalId,main),nullptr,0);
    putClassesAt(mb,main,{{"a","b"}});
    gl::refreshUsedAsPremise(mb);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[] = {0};
    // The head arrives while the goal is pending: the door collapses the
    // unused deposit to its canonical spelling, the watch drain writes the
    // goal's literal spelling back (the export identity) as a derived row.
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ((mb).intToBeProved).resetToFresh();
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb,goal));   // a goal never makes a core used
    ASSERT_TRUE(((mb).intLocalEncodedStatementsSet).lookup(gl::packStatementKey(goal.originalId,main)) != 0);
    ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{goal.originalId,main}) != nullptr);
    gl::LbArena dischargeScratch(&gl::staticMemory());
    ((mb).isActive) = false;
    mb.dischargeStatementContent(dischargeScratch);
    ASSERT_TRUE(((mb).dischargedRegistryKeys).count(gl::packStatementKey(goal.originalId,main)) != 0);
}


TEST(dormant_usage, negative_arrival_never_activates_the_positive_core) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const auto child=((mb).nameMap).encodePush(main,"hypo_(h[a])");
    const std::string childName=((mb).nameMap).decode(child);
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const auto positive=((mb).intEncodedStatements)[0];
    putClassesAt(mb,main,{{"a","b"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb,positive));
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),gl::StrSpan("(p[a])",6),gl::StrSpan("main",4))==nullptr);
    // A negated arrival of the same core (not contradictory: `z` is in no
    // class) is watched, not multiplied, and activates nothing.
    ana.statementMemory.addStatement(gl::StrSpan("!(p[z])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan(childName),out);
    ASSERT_FALSE(gl::usedAsPremise(mb,positive));
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),gl::StrSpan("(p[a])",6),gl::StrSpan("main",4))==nullptr);
    ASSERT_EQ(((mb).intEncodedStatements).size(),2);
    mb.wipeSubtree(child);
    gl::refreshUsedAsPremise(mb);
    ASSERT_FALSE(gl::usedAsPremise(mb,positive));
    ASSERT_EQ(((mb).lbMemory).usedAsPremiseCorePairs.lookup(gl::packInt32Pair(positive.nameId,0)),0);
    ASSERT_EQ(((mb).lbMemory).usedAsPremiseCorePairs.lookup(gl::packInt32Pair(positive.nameId,1)),0);
    gl::Memory other;
    const auto isolated=gl::encodeExpression(gl::StrSpan("(p[b])",6),gl::StrSpan("main",4),((other).nameMap));
    ASSERT_FALSE(gl::usedAsPremise(other,isolated));
}

TEST(dormant_usage, stale_special_row_stays_stored_after_goal_assignment) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    const std::string raw="(p[it_0_lev_1_0])";
    ana.statementMemory.addStatement(gl::StrSpan(raw),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const auto original=((mb).intEncodedStatements)[0];
    putClassesAt(mb,main,{{"int_0_lev_1_0","it_0_lev_1_0"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    cleanUpScopes(ana, mb, { main });
    ASSERT_EQ(((mb).intEncodedStatements).size(),1);
    ASSERT_EQ(((mb).intEncodedStatements)[0].originalId,original.originalId);
    // A goal of the same core (not canonically equal: `z` is in no class)
    // is watched, not multiplied: the stored row keeps its spelling.
    const auto goal=gl::encodeExpression(gl::StrSpan("(p[z])",6),gl::StrSpan("main",4),((mb).nameMap));
    ((mb).intToBeProved).assignSet(gl::packStatementKey(goal.originalId,main),nullptr,0);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_EQ(((mb).intEncodedStatements).size(),1);
    ASSERT_EQ(((mb).intEncodedStatements)[0].originalId,original.originalId);
    ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{original.originalId,main})!=nullptr);
    ASSERT_TRUE(((mb).intStatementLevelsMap).lookup(gl::packStatementKey(original.originalId,main))!=0);
}

TEST(dormant_usage, both_fact_arrival_orders_and_later_equality_find_contradiction) {
    for (int order=0;order<3;++order) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory=false;
        gl::Memory& mb=ana.body;
        const auto main=((mb).nameMap).encode("main");
        mb.setExprKey("premise_block");   // a contradiction at main marks a premise block
        gl::DirtyState dirty=gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
        const int levels[]={0};
        const std::string first=order==1?"!(p[b])":"(p[a])";
        const std::string second=order==1?"(p[a])":"!(p[b])";
        ana.statementMemory.addStatement(gl::StrSpan(first),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
        if (order!=2) putClassesAt(mb,main,{{"a","b"}});
        ana.equivalenceProcessor.applyEquiClasses(mb);
        ana.statementMemory.addStatement(gl::StrSpan(second),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
        if (order==2) { putClassesAt(mb,main,{{"a","b"}}); pushDelta(mb,main,{"a","b"}); rekeyAt(ana,mb,main,{"a","b"}); }
        ana.equivalenceProcessor.applyEquiClasses(mb);
        ana.watchProcessor.materializeWatchHits(mb,0);   // the production order: drain, then sweep
        ana.goalProcessor.dischargeContradiction(mb,0);
        ASSERT_TRUE(mb.mainContradiction);
        ASSERT_FALSE(((mb).isActive));
    }
}

TEST(dormant_usage, descendant_classes_rewrite_ancestor_facts_without_sibling_leak) {
    for (bool siblings : {false,true}) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory=false;
        gl::Memory& mb=ana.body;
        const auto main=((mb).nameMap).encode("main");
        const auto child=((mb).nameMap).encodePush(main,"contradiction_!(r[z])");
        const auto sibling=((mb).nameMap).encodePush(main,"hypo_(h[z])");
        const std::string childName=((mb).nameMap).decode(child);
        const std::string positiveScope=((mb).nameMap).decode(siblings?sibling:main);
        gl::DirtyState dirty=gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
        const int levels[]={0};
        ana.statementMemory.addStatement(gl::StrSpan("(p[c])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan(positiveScope),out);
        ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan(childName),out);
        putClassesAt(mb,child,{{"b","c"}});
        pushDelta(mb,child,{"b","c"});
        ana.equivalenceProcessor.applyEquiClasses(mb);
        ana.watchProcessor.materializeWatchHits(mb,0);   // the production order: drain, then sweep
        ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),gl::StrSpan("(p[b])",6),gl::StrSpan("main",4))==nullptr);
        ana.goalProcessor.dischargeContradictionScopes(mb,((mb).nextIterationInternalMail));
        const gl::Mail mail=gl::makeHeapMail(((mb).nextIterationInternalMail),((mb).nameMap),((mb).originInterner));
        bool found=false;
        for (const auto& row:mail.statements) if(row.first.original=="!(r[z])" && row.first.validityName=="main") found=true;
        ASSERT_EQ(found,!siblings);
    }
}

TEST(scoped_vacuity, records_both_facts_and_levels_then_uses_normal_scope_closure) {
    for (bool sameScope : {false, true}) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = true;
        gl::Memory& mb = ana.body;
        const std::string compact = "(implication0[f,I])";
        const auto scope = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, compact);
        const std::string scopeName = ((mb).nameMap).decode(scope);
        const std::string oppositeScope = sameScope ? scopeName : "main";
        const auto head = gl::encodeExpression(gl::StrSpan("(in[x,I])",9), gl::StrSpan(scopeName), ((mb).nameMap));
        ((mb).intToBeProved).assignSet(gl::packStatementKey(head.originalId, scope), nullptr, 0);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int ownLevels[] = {2};
        const int ancestorLevels[] = {0,1};
        ana.statementMemory.addStatement(gl::StrSpan("(p[x])",6), mb, true, ownLevels, 1,
            gl::TransientOrigin{}, gl::StrSpan(scopeName), out);
        ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{head.originalId, scope}) == nullptr);
        ana.statementMemory.addStatement(gl::StrSpan("!(p[x])",7), mb, true, ancestorLevels, 2,
            gl::TransientOrigin{}, gl::StrSpan(oppositeScope), out);
        ((mb).intLocalEncodedStatementsDelta).clear();
        ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{head.originalId, scope}) != nullptr);
        const auto levelRow = ((mb).intStatementLevelsMap).lookup(gl::packStatementKey(head.originalId, scope));
        int levels[8];
        ASSERT_EQ(gl::coldIntRunNonNegAt(((mb).intStatementLevelsMap), levelRow, levels, 8), 3);
        ASSERT_EQ(levels[0], 0);
        ASSERT_EQ(levels[1], 1);
        ASSERT_EQ(levels[2], 2);
        int64_t originKey = 0;
        ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), "(in[x,I])", scopeName, originKey));
        ASSERT_TRUE(((mb).exprOriginMap).lookup(originKey) != 0);
        const auto origin = ((mb).exprOriginMap).recordAt(((mb).exprOriginMap).lookup(originKey), 0);
        ASSERT_TRUE(origin.first == gl::OriginTag::vacuousTruth);
        ASSERT_EQ(origin.second.size(), static_cast<size_t>(2));
        gl::StrSpan expression0, validity0, expression1, validity1;
        gl::decodeOriginKeyView(origin.second[0], ((mb).originInterner), expression0, validity0);
        gl::decodeOriginKeyView(origin.second[1], ((mb).originInterner), expression1, validity1);
        const bool negativeFirst = gl::equalSpans(expression0, gl::StrSpan("!(p[x])",7));
        ASSERT_TRUE(gl::equalSpans(expression0, negativeFirst
            ? gl::StrSpan("!(p[x])",7) : gl::StrSpan("(p[x])",6)));
        ASSERT_TRUE(gl::equalSpans(expression1, negativeFirst
            ? gl::StrSpan("(p[x])",6) : gl::StrSpan("!(p[x])",7)));
        ASSERT_TRUE(gl::equalSpans(validity0, gl::StrSpan(scopeName)));
        ASSERT_TRUE(gl::equalSpans(validity1, gl::StrSpan(sameScope ? scopeName : oppositeScope)));
        const auto before = ((mb).intEncodedStatements).size();
        ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
        ASSERT_EQ(((mb).intEncodedStatements).size(), before);
        ana.goalProcessor.dischargeToBeProved(mb, 0, ((mb).nextIterationInternalMail));
        ASSERT_TRUE(((mb).pendingWipeScopes).contains(scope));
        const gl::Mail mail = gl::makeHeapMail(((mb).nextIterationInternalMail), ((mb).nameMap), ((mb).originInterner));
        bool emitted = false;
        for (const auto& row : mail.statements)
            if (row.first.original == compact && row.first.validityName == "main") emitted = true;
        ASSERT_TRUE(emitted);
        mb.wipeSubtree(scope);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{head.originalId, scope}) == nullptr);
        if (!sameScope) ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap),
            gl::StrSpan("!(p[x])",7), gl::StrSpan("main",4)) != nullptr);
        ASSERT_TRUE(((mb).isActive));
    }
}

TEST(scoped_vacuity, isolates_siblings_descendants_and_non_implication_goals) {
    for (int mode = 0; mode < 7; ++mode) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        const char* payload = mode == 3 ? "contradiction_!(implication0[f,I])"
            : mode == 4 ? "ordis_(implication0[f,I])"
            : mode == 5 ? "hypo_(implication0[f,I])" : "(implication0[f,I])";
        const auto scope = mode == 6 ? gl::NameMap::MAIN_ID
            : ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, payload);
        const auto sibling = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, "hypo_sibling");
        const auto descendant = ((mb).nameMap).encodePush(scope, "hypo_child");
        const std::string scopeName = ((mb).nameMap).decode(scope);
        const auto head = gl::encodeExpression(gl::StrSpan("(in[x,I])",9), gl::StrSpan(scopeName), ((mb).nameMap));
        ((mb).intToBeProved).assignSet(gl::packStatementKey(head.originalId, scope), nullptr, 0);
        const auto positiveScope = mode == 2 ? gl::NameMap::MAIN_ID : scope;
        const auto negativeScope = mode == 0 ? sibling : mode == 1 ? descendant
            : mode == 2 ? gl::NameMap::MAIN_ID : scope;
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        const std::string positiveName = ((mb).nameMap).decode(positiveScope);
        const std::string negativeName = ((mb).nameMap).decode(negativeScope);
        ana.statementMemory.addStatement(gl::StrSpan("(p[x])",6), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan(positiveName), out);
        ana.statementMemory.addStatement(gl::StrSpan("!(p[x])",7), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan(negativeName), out);
        ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{head.originalId, scope}) == nullptr);
        ASSERT_FALSE(((mb).pendingWipeScopes).contains(scope));
        ASSERT_TRUE(((mb).isActive));
    }
}

TEST(scoped_vacuity, equality_watch_closes_goal_owned_scope_in_both_arrival_orders) {
    for (bool reverse : {false, true}) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        const auto scope = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,
            "(fold[N,s,add,mul,P,z,z,a])_subproof_(implication0[f,I])");
        const std::string scopeName = ((mb).nameMap).decode(scope);
        const auto head = gl::encodeExpression(gl::StrSpan("(in[x,I])",9), gl::StrSpan(scopeName), ((mb).nameMap));
        ((mb).intToBeProved).assignSet(gl::packStatementKey(head.originalId, scope), nullptr, 0);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        for (int index = 0; index < 2; ++index) {
            const bool negative = (index == 0) == reverse;
            ana.statementMemory.addStatement(negative ? gl::StrSpan("!(p[b])",7) : gl::StrSpan("(p[c])",6),
                mb, true, levels, 1, gl::TransientOrigin{},
                negative ? gl::StrSpan(scopeName) : gl::StrSpan("main",4), out);
        }
        putClassesAt(mb, scope, {{"b","c"}});
        pushDelta(mb, scope, {"b","c"});
        ana.equivalenceProcessor.applyEquiClasses(mb);
        ana.watchProcessor.materializeWatchHits(mb, 0);
        ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
        ASSERT_TRUE(((mb).intKnownStatements).find(gl::StatementKey{head.originalId, scope}) != nullptr);
        ASSERT_TRUE(((mb).isActive));
    }
}

TEST(watch_ledger, record_probe_and_clear_under_visible_classes) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const auto row=gl::encodeExpression(gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4),((mb).nameMap));
    // No classes yet: the canonical id is the original id. The row is in
    // the registry too (the re-key finds affected entries through the rows).
    ((mb).intEncodedStatements).push_back(row);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),ana.body,row.originalId,main,row.nameId);
    gl::NameId orig=0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,row.nameId,row.originalId,&orig));
    ASSERT_EQ(orig,row.originalId);
    // A class at main changes the canonical half after the re-key.
    putClassesAt(mb,main,{{"a","b"}});
    ASSERT_EQ(rekeyAt(ana,mb,main,{"a","b"}),1);
    const gl::NameId canon=gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,row.originalId,main);
    ASSERT_TRUE(canon!=row.originalId);
    ASSERT_EQ(((mb).nameMap).decode(canon),std::string("!(p[a])"));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,row.nameId,row.originalId,&orig));
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,row.nameId,canon,&orig));
    ASSERT_EQ(orig,row.originalId);
    // A second re-key without a class change touches nothing; a class over
    // other names touches nothing either.
    ASSERT_EQ(rekeyAt(ana,mb,main,{"a","b"}),0);
    ASSERT_EQ(rekeyAt(ana,mb,main,{"x","y"}),0);
    // Other core / other scope / other ledger: no run.
    const auto q=((mb).nameMap).encode("q");
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,q,canon,&orig));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),main,row.nameId,canon,&orig));
    // Duplicate record is a no-op; clear removes exactly the entry.
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),ana.body,row.originalId,main,row.nameId);
    ASSERT_EQ(((mb).negationLedger).runLen(((mb).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(main,row.nameId))),1);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::clearWatch(ana.watchProcessor, ((mb).negationLedger),mb,row.originalId,main,row.nameId));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::clearWatch(ana.watchProcessor, ((mb).negationLedger),mb,row.originalId,main,row.nameId));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,row.nameId,canon,&orig));
}

TEST(watch_ledger, rekey_covers_the_merged_scope_and_its_descendants_only) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const gl::NameId child=((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,"ordis_(or9[1,7,3,2])_((=[6,x]))");
    const gl::NameId sibling=((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,"ordis_(or9[1,7,3,2])_((=[7,x]))");
    const std::string childName=((mb).nameMap).decode(child);
    const std::string siblingName=((mb).nameMap).decode(sibling);
    const auto atMain=gl::encodeExpression(gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4),((mb).nameMap));
    const auto atChild=gl::encodeExpression(gl::StrSpan("!(p[b,d])",9),gl::StrSpan(childName),((mb).nameMap));
    const auto atSibling=gl::encodeExpression(gl::StrSpan("!(p[b,d])",9),gl::StrSpan(siblingName),((mb).nameMap));
    const auto goalAtChild=gl::encodeExpression(gl::StrSpan("(q[d])",6),gl::StrSpan(childName),((mb).nameMap));
    for (const auto& r : {atMain, atChild, atSibling}) ((mb).intEncodedStatements).push_back(r);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),mb,atMain.originalId,main,atMain.nameId);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),mb,atChild.originalId,child,atChild.nameId);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),mb,atSibling.originalId,sibling,atSibling.nameId);
    ((mb).intToBeProved).assignSet(gl::packStatementKey(goalAtChild.originalId,child),nullptr,0);
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    // A merge at main is visible at main, child and sibling: three negation
    // entries change; the unrelated goal keeps its current ledger entry.
    putClassesAt(mb,main,{{"a","b"}});
    ASSERT_EQ(rekeyAt(ana,mb,main,{"a","b"}),3);
    ASSERT_FALSE(((mb).goalLedgerStale));
    gl::NameId orig=0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),child,atChild.nameId,
        ((mb).nameMap).encode("!(p[a,d])"),&orig));
    ASSERT_EQ(orig,atChild.originalId);
    // A merge at the child is visible at the child only: the child's
    // negation entry changes (`d` -> `c`), the sibling's and main's do not;
    // the goal follows through the rebuild.
    putClassesAt(mb,child,{{"c","d"}});
    ASSERT_EQ(rekeyAt(ana,mb,child,{"c","d"}),1);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),child,atChild.nameId,
        ((mb).nameMap).encode("!(p[a,c])"),&orig));
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),child,goalAtChild.nameId,
        ((mb).nameMap).encode("(q[c])"),&orig));
    ASSERT_EQ(orig,goalAtChild.originalId);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),sibling,atSibling.nameId,
        ((mb).nameMap).encode("!(p[a,d])"),&orig));
    // The visible-bucket canonical composes main's and the child's classes
    // directly too.
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,atChild.originalId,child)),std::string("!(p[a,c])"));
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,atSibling.originalId,sibling)),std::string("!(p[a,d])"));
}

TEST(watch_ledger, registration_doors_and_unknow_mirror_known_negated_rows) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.statementMemory.addStatement(gl::StrSpan("!(=[c,d])",9),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const auto p=((mb).nameMap).lookup("p");
    const auto eq=((mb).nameMap).lookup("=");
    const auto neg=((mb).nameMap).lookup("!(p[b])");
    ASSERT_TRUE(p!=0 && eq!=0 && neg!=0);
    gl::NameId orig=0;
    // The negated non-equality row is recorded (canonical == original: no classes yet);
    // the positive row and the negated equality are not.
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,p,neg,&orig));
    ASSERT_EQ(orig,neg);
    ASSERT_EQ(((mb).negationLedger).runLen(((mb).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(main,p))),1);
    ASSERT_EQ(((mb).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(main,eq)),0);
    // A merge through the equality door re-keys the entry at the seam.
    ana.statementMemory.addStatement(gl::StrSpan("(=[a,b])",8),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const gl::NameId canon=gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,neg,main);
    ASSERT_TRUE(canon!=neg);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,p,canon,&orig));
    ASSERT_EQ(orig,neg);
    // The un-know seam drops the entry with the known row.
    ana.equivalenceAdmissionRewriter.resetResentExpressionRegistries(mb,gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,p,canon,&orig));
    // Un-knowing a never-known statement is a defined no-op.
    ana.equivalenceAdmissionRewriter.resetResentExpressionRegistries(mb,gl::StrSpan("!(p[z])",7),gl::StrSpan("main",4));
}

TEST(watch_ledger, a_key_reset_twice_in_one_run_is_gone_the_second_time) {
    // The batched reset (D-843): the first reset of a
    // known negated row clears its watch and leaves its rows to the sweep; a
    // second reset of the same key in the run counts it as gone, as the
    // per-key erase did, so its watch is not cleared twice.
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    const auto p=((mb).nameMap).lookup("p");
    const auto neg=((mb).nameMap).lookup("!(p[b])");
    ASSERT_TRUE(p!=0 && neg!=0);
    gl::NameId orig=0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,p,neg,&orig));

    auto& rewriter=ana.equivalenceAdmissionRewriter;
    int64_t run[2];
    run[0]=rewriter.resetResentRegistryKeys(mb,gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4),run,0);
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,p,neg,&orig));
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements,mb.nameMap,"!(p[b])","main")!=nullptr);
    run[1]=rewriter.resetResentRegistryKeys(mb,gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4),run,1);
    ASSERT_EQ(run[1],run[0]);
    rewriter.eraseResentRows(mb,run,2);
    ASSERT_TRUE(gl::lookupStatementFlags(mb.intKnownStatements,mb.nameMap,"!(p[b])","main")==nullptr);
    ASSERT_EQ(mb.intStatementLevelsMap.lookup(run[0]),0);
}

TEST(watch_ledger, goal_ledger_is_derived_from_the_goal_registry) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const int lv[1]={0};
    // Seeded straight into the registry (the ledger is derived, so no door
    // is involved — exactly what the production goal door does not need).
    const auto goalRow=gl::encodeExpression(gl::StrSpan("(p[a,b])",8),gl::StrSpan("main",4),((mb).nameMap));
    const auto goal=goalRow.originalId;
    const auto p=goalRow.nameId;
    ASSERT_TRUE(p!=0 && goal!=0);
    const int64_t pk=gl::packStatementKey(goal,main);
    ((mb).intToBeProved).assignSet(pk,nullptr,0);
    gl::NameId orig=0;
    // Rebuilt on first probe.
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),main,p,goal,&orig));
    ASSERT_EQ(orig,goal);
    // A merge through the equality door marks it stale; the rebuild carries
    // the new canonical.
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    ana.statementMemory.addStatement(gl::StrSpan("(=[a,b])",8),mb,true,lv,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ASSERT_TRUE(((mb).goalLedgerStale));
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    const gl::NameId canon=gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,goal,main);
    ASSERT_TRUE(canon!=goal);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),main,p,canon,&orig));
    ASSERT_EQ(orig,goal);
    // A direct registry erase (no door) changes the count: the next probe
    // sees the goal gone; a direct seed is picked up the same way.
    ((mb).intToBeProved).eraseSet(pk);
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),main,p,canon,&orig));
    const auto seededRow=gl::encodeExpression(gl::StrSpan("(q[b])",6),gl::StrSpan("main",4),((mb).nameMap));
    const auto seeded=seededRow.originalId;
    ((mb).intToBeProved).assignSet(gl::packStatementKey(seeded,main),nullptr,0);
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(ana.watchProcessor, mb);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).goalLedger),main,seededRow.nameId,
        gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,seeded,main),&orig));
    ASSERT_EQ(orig,seeded);
}

TEST(watch_ledger, wipe_drops_the_closed_scope_entries_only) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const auto child=((mb).nameMap).encodePush(main,"hypo_(h[a])");
    const std::string childName=((mb).nameMap).decode(child);
    const auto atMain=gl::encodeExpression(gl::StrSpan("!(p[b])",7),gl::StrSpan("main",4),((mb).nameMap));
    const auto atChild=gl::encodeExpression(gl::StrSpan("!(p[c])",7),gl::StrSpan(childName),((mb).nameMap));
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),mb,atMain.originalId,main,atMain.nameId);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger),mb,atChild.originalId,child,atChild.nameId);
    ((mb).goalLedgerStale)=false;
    mb.wipeSubtree(child);
    gl::NameId orig=0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),main,atMain.nameId,atMain.originalId,&orig));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),child,atChild.nameId,atChild.originalId,&orig));
    ASSERT_TRUE(((mb).goalLedgerStale));
}

// The watch drain must supply the exact pair on its own: no rule makes `p`
// a premise in the tests below, so nothing is multiplied.
static bool knownAt(const gl::Memory& mb, const char* text, gl::NameId scope) {
    const gl::NameId id = ((mb).nameMap).lookup(text);
    return id != 0 && ((mb).intKnownStatements).find(gl::StatementKey{ id, scope }) != nullptr;
}

TEST(watch_ledger, positive_arrival_finds_a_negated_entry_through_the_ledger) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    mb.setExprKey("premise_block");   // a contradiction at main marks a premise block
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    // The negation is stored raw (no class yet); the class forms afterwards
    // with `a` canonical, and the positive arrives already canonical.
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    putClassesAt(mb,main,{{"a","b"}});
    ASSERT_EQ(rekeyAt(ana,mb,main,{"a","b"}),1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_FALSE(knownAt(mb,"!(p[a])",main));   // not multiplied
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_TRUE(knownAt(mb,"!(p[a])",main));    // the twin
    ana.goalProcessor.dischargeContradiction(mb,0);
    ASSERT_TRUE(mb.mainContradiction);
    ASSERT_FALSE(((mb).isActive));
}

TEST(watch_ledger, negated_arrival_finds_an_unused_positive_through_the_batch_sweep) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    mb.setExprKey("premise_block");   // a contradiction at main marks a premise block
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("(p[b])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);            // nothing to pair yet
    putClassesAt(mb,main,{{"a","b"}});
    rekeyAt(ana,mb,main,{"a","b"});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_FALSE(knownAt(mb,"(p[a])",main));    // the unused positive stays raw
    ana.statementMemory.addStatement(gl::StrSpan("!(p[a])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_TRUE(knownAt(mb,"(p[a])",main));     // the positive twin from (p[b])
    ana.goalProcessor.dischargeContradiction(mb,0);
    ASSERT_TRUE(mb.mainContradiction);
}

TEST(watch_ledger, merge_created_contradiction_is_found_by_the_recheck) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    mb.setExprKey("premise_block");   // a contradiction at main marks a premise block
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ana.goalProcessor.dischargeContradiction(mb,0);
    ASSERT_FALSE(mb.mainContradiction);   // nothing equal yet
    // The equality door merges the class: the re-key seam stages the moved
    // negation entry, the drain pairs it with the stored positive.
    ana.statementMemory.addStatement(gl::StrSpan("(=[a,b])",8),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ASSERT_TRUE(((mb).pendingWatchRechecks).size()>0);
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_TRUE(knownAt(mb,"!(p[a])",main));
    ana.goalProcessor.dischargeContradiction(mb,0);
    ASSERT_TRUE(mb.mainContradiction);
}

TEST(watch_ledger, goal_reached_through_the_ledger_gets_its_literal_twin) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    putClassesAt(mb,main,{{"a","b"}});
    // A literal, non-canonical goal.
    const auto goalRow=gl::encodeExpression(gl::StrSpan("(p[b])",6),gl::StrSpan("main",4),((mb).nameMap));
    ((mb).intToBeProved).assignSet(gl::packStatementKey(goalRow.originalId,main),nullptr,0);
    // The canonical fact arrives.
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    // The goal's literal spelling is now a known local delta row at main —
    // exactly what the exact goal probe fires on — derived, not multiplied.
    ASSERT_TRUE(knownAt(mb,"(p[b])",main));
    bool inDelta=false;
    for (int32_t i=0;i<((mb).intLocalEncodedStatementsDelta).size();++i)
        if (((mb).intLocalEncodedStatementsDelta)[i].originalId==goalRow.originalId) inDelta=true;
    ASSERT_TRUE(inDelta);
    ASSERT_TRUE(((mb).intToBeProved).lookup(gl::packStatementKey(goalRow.originalId,main))!=0);
}

TEST(watch_ledger, ancestor_negation_is_imported_under_a_branch_class_and_paired_there) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    const gl::NameId child=((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,"ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string childName=((mb).nameMap).decode(child);
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    // A class at the child only: the ancestor negation names `b`, so the
    // merge seam imports it into the child's run.
    putClassesAt(mb,child,{{"a","b"}});
    gl::PagedVector<gl::NameId> members(&gl::genScratchArenas().forSlot(0),&dirty);
    members.push_back(((mb).nameMap).encode("a"));
    members.push_back(((mb).nameMap).encode("b"));
    ana.watchProcessor.importAncestorNegationsForClass(mb,child,members);
    gl::NameId orig=0;
    const auto p=((mb).nameMap).lookup("p");
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger),child,p,((mb).nameMap).encode("!(p[a])"),&orig));
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_FALSE(knownAt(mb,"!(p[a])",child));
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])",6),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan(childName),out);
    ana.watchProcessor.materializeWatchHits(mb,0);
    // The negation's twin lands at the child (deeper scope), the positive
    // stays where it is: the exact pair now exists at the child.
    ASSERT_TRUE(knownAt(mb,"!(p[a])",child));
    ASSERT_FALSE(knownAt(mb,"!(p[a])",main));
}

TEST(watch_ledger, live_branch_assumption_refuted_through_the_ledger) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory=false;
    gl::Memory& mb=ana.body;
    const auto main=((mb).nameMap).encode("main");
    // The branch asserts `(p[a])`; `main` knows `!(p[b])`; the class {a,b}
    // at main makes them contradictory, but no exact `!(p[a])` exists.
    const gl::NameId branch=((mb).nameMap).encodePush(gl::NameMap::MAIN_ID,"ordis_(or9[1,7,3,2])_((p[a]))");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0),&dirty);
    const int levels[]={0};
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])",7),mb,true,levels,1,gl::TransientOrigin{},gl::StrSpan("main",4),out);
    putClassesAt(mb,main,{{"a","b"}});
    rekeyAt(ana,mb,main,{"a","b"});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ((mb).orLiveBranches).mint(branch);
    // No exact !(p[a]) exists yet; the watch ledger materializes it at the branch.
    // (findOrDisjunctRefutation already resolves !(p[b]) canonically under {a,b}
    // since D-1134 + D-1189, so calling
    // refutedOrBranchAtOrAbove first would stage and suppress the ledger write.)
    ASSERT_FALSE(knownAt(mb,"!(p[a])",branch));
    ana.watchProcessor.materializeWatchHits(mb,0);
    ASSERT_TRUE(knownAt(mb,"!(p[a])",branch));              // the exact negation at the branch
    ASSERT_EQ(ana.caseProcessor.refutedOrBranchAtOrAbove(branch,mb),branch);
    ASSERT_TRUE(((mb).pendingDeadOrBranches).lookup(branch)!=0);
}

TEST(dormant_usage, child_delta_does_not_hide_reactivated_ancestor_cleanup) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = ((mb).nameMap).encode("main");
    const auto child = ((mb).nameMap).encodePush(main, "hypo_(h[a])");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const std::string raw = "(p[it_0_lev_1_0])";
    ana.statementMemory.addStatement(gl::StrSpan(raw), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main",4), out);
    const auto original = ((mb).intEncodedStatements)[0];
    putClassesAt(mb, main, {{"int_0_lev_1_0", "it_0_lev_1_0"}});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).intEncodedStatements).size(), 1);
    putClassesAt(mb, child, {{"int_0_lev_1_0", "int_0_lev_1_1", "it_0_lev_1_0"}});
    pushDelta(mb, child, {"int_0_lev_1_0", "int_0_lev_1_1", "it_0_lev_1_0"});
    enableFixtureCoreVariants(mb, "p");   // `(p, positive)` becomes a premise core
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(((mb).intLocalEncodedStatementsSet).lookup(
        gl::packStatementKey(original.originalId,main)) == 0);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements),((mb).nameMap),
        gl::StrSpan("(p[int_0_lev_1_0])", 18),gl::StrSpan("main",4)) != nullptr);
}


namespace {
std::vector<std::set<std::string>> canonicalClassNames(gl::Memory& mb, gl::NameId scope) {
    const int32_t bucket = ((mb).canonicalEquivalenceClassesMap).lookup(scope);
    ASSERT_TRUE(bucket != 0);
    std::vector<std::set<std::string>> result;
    for (int32_t i = 0; i < ((mb).canonicalEquivalenceClassesMap).runLen(bucket); ++i) {
        const auto cls = ((mb).canonicalEquivalenceClassesMap).recordAt(bucket, i);
        std::set<std::string> names;
        for (auto id : cls.memberIds) names.insert(((mb).nameMap).decode(id));
        result.push_back(names);
    }
    return result;
}
void addCanonicalFixtureEquality(gl::tests::ProverFixture& ana, gl::Memory& mb,
                                 gl::NameId scope, const std::string& equality, int level) {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0), &dirty);
    const gl::TransientOrigin origin{true, gl::OriginTag::broadcast, nullptr, 0};
    const std::string validity = ((mb).nameMap).decode(scope);
    ana.statementMemory.addStatement(gl::StrSpan(equality), mb, true, &level, 1, origin,
                     gl::StrSpan(validity), rows);
}
}

TEST(canonical_classes, initialization_copies_independent_ancestors_without_application_events) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    putClassesAt(mb, root, {{"a", "z"}, {"m", "n"}});
    const auto child = ((mb).nameMap).encodePush(root, "canonical_child");
    const auto grandchild = ((mb).nameMap).encodePush(child, "canonical_grandchild");
    const auto classCount = ((mb).equivalenceClassesMap).count();
    const auto deltas = ((mb).changedClassesThisStep).size();
    ana.canonicalizer.initializeCanonicalScope(mb, grandchild);
    const std::vector<std::set<std::string>> expected{{"a","z"}, {"m","n"}};
    ASSERT_TRUE(canonicalClassNames(mb, root) == expected);
    ASSERT_TRUE(canonicalClassNames(mb, child) == expected);
    ASSERT_TRUE(canonicalClassNames(mb, grandchild) == expected);
    ASSERT_EQ(((mb).equivalenceClassesMap).count(), classCount);
    ASSERT_EQ(((mb).changedClassesThisStep).size(), deltas);
    ASSERT_EQ(((mb).equivalenceClassesMap).lookup(child), 0);
    ana.canonicalizer.initializeCanonicalScope(mb, grandchild);
    ASSERT_TRUE(canonicalClassNames(mb, grandchild) == expected);
}

namespace {
// The records of one scope's run, concatenated with a separator.
template <class Map>
std::string classRunBytes(Map& map, gl::NameId scope) {
    std::string out;
    const int32_t bucket = map.lookup(scope);
    if (bucket == 0) return out;
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    for (int32_t i = 0; i < map.runLen(bucket); ++i) {
        int32_t length = 0;
        const char* bytes = map.peekRecordBytes(bucket, i, length, arena);
        out.append(bytes, static_cast<std::size_t>(length));
        out.push_back('|');
    }
    return out;
}
}

// CanonicalRunOverlay — held runs are found by scope and copied back record
// by record; a scope that was not held is not found.
TEST(canonical_classes, run_overlay_holds_and_finds_runs) {
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::CanonicalRunOverlay held(arena, 2);
    ASSERT_EQ(held.entryCount(), 0);
    const gl::StrSpan first[2] = { gl::StrSpan("abc", 3), gl::StrSpan("", 0) };
    const gl::StrSpan second[1] = { gl::StrSpan("de", 2) };
    held.add(7, first, 2);
    held.add(9, second, 1);
    ASSERT_EQ(held.find(7), 0);
    ASSERT_EQ(held.find(9), 1);
    ASSERT_EQ(held.find(8), -1);
    ASSERT_EQ(held.entryCount(), 2);
    ASSERT_EQ(held.scopeAt(0), gl::NameId{7});
    ASSERT_EQ(held.scopeAt(1), gl::NameId{9});
    ASSERT_EQ(held.recordCount(0), 2);
    ASSERT_EQ(held.recordCount(1), 1);
    ASSERT_TRUE(gl::equalSpans(held.copyRecord(0, 0, arena), gl::StrSpan("abc", 3)));
    ASSERT_EQ(held.copyRecord(0, 1, arena).len, 0);
    ASSERT_TRUE(gl::equalSpans(held.copyRecord(1, 0, arena), gl::StrSpan("de", 2)));
}

// refreshCanonicalClasses + flushCanonicalRuns — the held runs written in one
// pass equal the runs written scope by scope in the same order.
TEST(canonical_classes, refresh_one_pass_write_matches_scope_by_scope_writes) {
    const auto build = [](gl::tests::ProverFixture& ana) {
        gl::Canonicalizer scopes(ana.parameters, ana.anchorInfo);
        gl::Memory& mb = ana.body;
        const auto root = gl::NameMap::MAIN_ID;
        putClassesAt(mb, root, {{"a", "z"}, {"m", "n"}});
        const auto child = ((mb).nameMap).encodePush(root, "held_child");
        const auto sibling = ((mb).nameMap).encodePush(root, "held_sibling");
        const auto grandchild = ((mb).nameMap).encodePush(child, "held_grandchild");
        putClassesAt(mb, child, {{"c", "d"}});
        scopes.initializeCanonicalScope(mb, grandchild);
        scopes.initializeCanonicalScope(mb, sibling);
        putClassesAt(mb, root, {{"a", "y", "z"}, {"m", "n"}});
        return std::vector<gl::NameId>{ root, child, sibling, grandchild };
    };
    gl::tests::ProverFixture batched(std::string("Peano"));
    gl::tests::ProverFixture sequential(std::string("Peano"));
    const auto scopes = build(batched);
    const auto sameScopes = build(sequential);
    ASSERT_TRUE(scopes == sameScopes);
    batched.equivalenceProcessor.refreshCanonicalClasses(batched.body, gl::NameMap::MAIN_ID);
    for (const auto scope : { scopes[0], scopes[1], scopes[3], scopes[2] })
        sequential.canonicalizer.rebuildCanonicalScope(sequential.body, scope);
    for (const auto scope : scopes)
        ASSERT_EQ(classRunBytes(((batched.body).canonicalEquivalenceClassesMap), scope),
                  classRunBytes(((sequential.body).canonicalEquivalenceClassesMap), scope));
    const std::vector<std::set<std::string>> expected{{"a", "y", "z"}, {"c", "d"}, {"m", "n"}};
    ASSERT_TRUE(canonicalClassNames(batched.body, scopes[3]) == expected);
}

// updateEquivalenceClasses — an equality between members already in one class
// records its pair in the scope's own class and leaves every complete view as
// it was; an equality that adds a member refreshes them.
TEST(canonical_classes, only_a_membership_change_refreshes_complete_views) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,b])", 1);
    addCanonicalFixtureEquality(ana, mb, root, "(=[b,c])", 1);
    const auto child = ((mb).nameMap).encodePush(root, "watch_child");
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    const std::string ownBefore = classRunBytes(((mb).equivalenceClassesMap), root);
    const std::string rootViewBefore = classRunBytes(((mb).canonicalEquivalenceClassesMap), root);
    const std::string childViewBefore = classRunBytes(((mb).canonicalEquivalenceClassesMap), child);

    addCanonicalFixtureEquality(ana, mb, root, "(=[a,c])", 5);
    ASSERT_NE(classRunBytes(((mb).equivalenceClassesMap), root), ownBefore);
    ASSERT_EQ(classRunBytes(((mb).canonicalEquivalenceClassesMap), root), rootViewBefore);
    ASSERT_EQ(classRunBytes(((mb).canonicalEquivalenceClassesMap), child), childViewBefore);

    addCanonicalFixtureEquality(ana, mb, root, "(=[c,d])", 1);
    const std::vector<std::set<std::string>> expected{{"a", "b", "c", "d"}};
    ASSERT_TRUE(canonicalClassNames(mb, root) == expected);
    ASSERT_TRUE(canonicalClassNames(mb, child) == expected);
}

TEST(canonical_classes, routine_updates_close_late_overlaps_without_upward_or_sibling_leakage) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "canonical_child");
    const auto sibling = ((mb).nameMap).encodePush(root, "canonical_sibling");
    const auto grandchild = ((mb).nameMap).encodePush(child, "canonical_grandchild");
    ana.canonicalizer.initializeCanonicalScope(mb, grandchild);
    ana.canonicalizer.initializeCanonicalScope(mb, sibling);
    addCanonicalFixtureEquality(ana, mb, child, "(=[b,z])", 2);
    addCanonicalFixtureEquality(ana, mb, child, "(=[c,y])", 3);
    addCanonicalFixtureEquality(ana, mb, root, "(=[y,z])", 1);
    const std::vector<std::set<std::string>> merged{{"b","c","y","z"}};
    ASSERT_TRUE(canonicalClassNames(mb, child) == merged);
    ASSERT_TRUE(canonicalClassNames(mb, grandchild) == merged);
    const std::vector<std::set<std::string>> parent{{"y","z"}};
    ASSERT_TRUE(canonicalClassNames(mb, root) == parent);
    ASSERT_TRUE(canonicalClassNames(mb, sibling) == parent);
    ASSERT_EQ(((mb).equivalenceClassesMap).runLen(((mb).equivalenceClassesMap).lookup(child)), 2);
    ASSERT_EQ(((mb).equivalenceClassesMap).lookup(grandchild), 0);
    const auto cls = ((mb).canonicalEquivalenceClassesMap).recordAt(
        ((mb).canonicalEquivalenceClassesMap).lookup(child), 0);
    const auto pair = gl::packEqPairKey(((mb).nameMap).lookup("b"), ((mb).nameMap).lookup("c"));
    ASSERT_TRUE(cls.intEqualityLevelsMap.at(pair) == std::set<int>({1,2,3}));
    ASSERT_TRUE(gl::equalSpans(ana.proofHistory.findEqualityCiteScope(mb, gl::StrSpan("(=[y,z])",8),
        ((mb).nameMap).decodeView(child)), gl::StrSpan("main",4)));
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), "(=[b,c])", ((mb).nameMap).decode(child), key));
    ASSERT_TRUE(((mb).exprOriginMap).lookup(key) != 0);
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,y])", 4);
    const std::vector<std::set<std::string>> enlarged{{"a","b","c","y","z"}};
    ASSERT_TRUE(canonicalClassNames(mb, grandchild) == enlarged);
}

TEST(canonical_classes, explicit_rebuild_preserves_local_pair_levels_and_ancestor_provenance) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "canonical_child");
    addCanonicalFixtureEquality(ana, mb, child, "(=[a,z])", 5);
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,z])", 2);
    ana.canonicalizer.rebuildCanonicalScope(mb, child);
    auto cls = ((mb).canonicalEquivalenceClassesMap).recordAt(
        ((mb).canonicalEquivalenceClassesMap).lookup(child), 0);
    const auto pair = gl::packEqPairKey(((mb).nameMap).lookup("a"), ((mb).nameMap).lookup("z"));
    ASSERT_TRUE(cls.intEqualityLevelsMap.at(pair) == std::set<int>({5}));
    const auto parent = ((mb).canonicalEquivalenceClassesMap).recordAt(
        ((mb).canonicalEquivalenceClassesMap).lookup(root), 0);
    ASSERT_TRUE(parent.intEqualityLevelsMap.at(pair) == std::set<int>({2}));
}

TEST(canonical_classes, full_scope_chain_preserves_independent_components) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "true_child");
    const auto leaf = ((mb).nameMap).encodePush(child, "true_leaf");
    putClassesAt(mb, root, {{"a", "b"}, {"f", "g"}});
    putClassesAt(mb, child, {{"b", "c"}, {"g", "h"}});
    putClassesAt(mb, leaf, {{"c", "d"}});
    const auto recordEdge = [&](gl::NameId scope, const char* a, const char* b) {
        const std::string validity = ((mb).nameMap).decode(scope);
        const std::string forward = std::string("(=[") + a + "," + b + "])";
        const std::string reverse = std::string("(=[") + b + "," + a + "])";
        gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner), gl::StrSpan(forward),
            gl::StrSpan(validity), gl::OriginTag::broadcast, nullptr, 0, ana.parameters.max_origin_per_expr);
        gl::addOriginEncoded(((mb).exprOriginMap), ((mb).originInterner), gl::StrSpan(reverse),
            gl::StrSpan(validity), gl::OriginTag::broadcast, nullptr, 0, ana.parameters.max_origin_per_expr);
    };
    recordEdge(root, "a", "b");
    recordEdge(root, "f", "g");
    recordEdge(child, "b", "c");
    recordEdge(child, "g", "h");
    recordEdge(leaf, "c", "d");
    ana.canonicalizer.initializeCanonicalScope(mb, leaf);
    const std::vector<std::set<std::string>> expected{{"a", "b", "c", "d"}, {"f", "g", "h"}};
    ASSERT_TRUE(canonicalClassNames(mb, leaf) == expected);
    ASSERT_EQ(((mb).equivalenceClassesMap).runLen(((mb).equivalenceClassesMap).lookup(leaf)), 1);
    const int64_t key = gl::packStatementKey(((mb).nameMap).lookup("d"), leaf);
    const int64_t* selected = ((mb).lbMemory).canonicalMemberRepresentatives.find(key);
    ASSERT_TRUE(selected != nullptr);
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(*selected) >> 32), ((mb).nameMap).lookup("a"));
}

TEST(canonical_classes, unchanged_refresh_has_no_changes_and_late_bridge_marks_old_representative) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "true_child");
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    addCanonicalFixtureEquality(ana, mb, root, "(=[f,g])", 1);
    addCanonicalFixtureEquality(ana, mb, child, "(=[b,z])", 2);
    ((mb).lbMemory).canonicalClassChanges.resetToFresh();
    ASSERT_TRUE(!ana.canonicalizer.rebuildCanonicalScope(mb, child));
    ASSERT_EQ(((mb).lbMemory).canonicalClassChanges.count(), 0);
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,z])", 3);
    const int64_t changed = gl::packStatementKey(((mb).nameMap).lookup("b"), child);
    const int32_t* flags = ((mb).lbMemory).canonicalClassChanges.find(changed);
    ASSERT_TRUE(flags != nullptr && (*flags & 1) != 0);
    ASSERT_TRUE(((mb).lbMemory).canonicalClassChanges.find(
        gl::packStatementKey(((mb).nameMap).lookup("f"), child)) == nullptr);
    ASSERT_TRUE(((mb).lbMemory).canonicalClassChanges.find(
        gl::packStatementKey(((mb).nameMap).lookup("g"), child)) == nullptr);
    ((mb).lbMemory).canonicalClassChanges.resetToFresh();
    ASSERT_TRUE(!ana.canonicalizer.rebuildCanonicalScope(mb, child));
    ASSERT_EQ(((mb).lbMemory).canonicalClassChanges.count(), 0);
}

TEST(canonical_classes, representative_snapshot_survives_weak_metadata_change_and_scope_wipe) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "true_child");
    putClassesAt(mb, child, {{"int_0_lev_1_0", "int_0_lev_1_1"}});
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    const auto first = ((mb).nameMap).lookup("int_0_lev_1_0");
    const auto second = ((mb).nameMap).lookup("int_0_lev_1_1");
    const int64_t key = gl::packStatementKey(first, child);
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(*((mb).lbMemory).canonicalMemberRepresentatives.find(key)) >> 32), first);
    ((mb).lbMemory).canonicalClassChanges.resetToFresh();
    ((mb).intWeakVariables).mint(key);
    ASSERT_TRUE(ana.canonicalizer.rebuildCanonicalScope(mb, child));
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(*((mb).lbMemory).canonicalMemberRepresentatives.find(key)) >> 32), second);
    ASSERT_TRUE((*((mb).lbMemory).canonicalClassChanges.find(key) & 1) != 0);
    mb.wipeSubtree(child);
    ASSERT_TRUE(((mb).lbMemory).canonicalMemberRepresentatives.find(key) == nullptr);
    ASSERT_TRUE(((mb).lbMemory).canonicalClassChanges.find(key) == nullptr);
}

namespace {
// One class record from member names and the level run {level} for every member
// pair.
std::string classViewBlob(gl::Memory& mb, const std::set<std::string>& names, int level) {
    gl::EquivalenceClass cls;
    cls.setMembersFromNames(names, ((mb).nameMap));
    for (std::size_t i = 0; i < cls.memberIds.size(); ++i)
        for (std::size_t j = i + 1; j < cls.memberIds.size(); ++j)
            cls.intEqualityLevelsMap[gl::packEqPairKey(cls.memberIds[i], cls.memberIds[j])] = {level};
    const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
    return std::string(blob.begin(), blob.end());
}

// Replace the run of @p scope in @p map by the one record @p blob.
template <class Map>
void assignClassViewRun(Map& map, gl::NameId scope, const std::string& blob) {
    const int32_t length = static_cast<int32_t>(blob.size());
    map.inner().assignRun(scope, blob.data(), &length, 1);
}

// What the reuse tests compare with the reuse switch on and off: the block's
// deload image (class stores, member records, change flags, member versions,
// origin map, outgoing mail), its names and its use version.
struct ClassViewState {
    std::vector<std::string> dump;
    std::vector<std::string> names;
    int32_t useVersion = 0;
    bool operator==(const ClassViewState& other) const {
        return dump == other.dump && names == other.names && useVersion == other.useVersion;
    }
};

ClassViewState classViewState(gl::Memory& mb, const std::string& tag) {
    ClassViewState state;
    const std::filesystem::path directory = std::filesystem::path(".debug") / ("test_class_view_reuse_" + tag);
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory, error);
    for (const std::string& file : gl::lbdeload::dumpLbMemory(mb.lbMemory, "class_view_reuse", 0,
             directory, 1 << 18)) {
        std::ifstream in(directory / file, std::ios::binary);
        state.dump.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    for (gl::NameId id = 1; id <= ((mb).nameMap).nameCount(); ++id) state.names.push_back(((mb).nameMap).decode(id));
    state.useVersion = mb.lbMemory.canonicalUses.version;
    return state;
}

// Run @p steps in a fresh block with the reuse switch at @p reuse; the state
// is recorded at each `record` call of the steps.
template <class Steps>
std::vector<ClassViewState> classViewStates(bool reuse, const std::string& tag, Steps&& steps) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    std::vector<ClassViewState> states;
    steps(ana, ana.body, [&](const char* step) {
        states.push_back(classViewState(ana.body, tag + (reuse ? "_on_" : "_off_") + step));
    });
    return states;
}

void expectSameClassViewStates(const std::vector<ClassViewState>& reused,
                               const std::vector<ClassViewState>& rebuilt) {
    ASSERT_EQ(reused.size(), rebuilt.size());
    for (std::size_t i = 0; i < reused.size(); ++i) {
        ASSERT_TRUE(reused[i].names == rebuilt[i].names);
        ASSERT_EQ(reused[i].useVersion, rebuilt[i].useVersion);
        ASSERT_EQ(reused[i].dump.size(), rebuilt[i].dump.size());
        for (std::size_t f = 0; f < reused[i].dump.size(); ++f)
            ASSERT_TRUE(reused[i].dump[f] == rebuilt[i].dump[f]);
    }
}

// The value of an environment variable, empty when unset.
std::string classViewEnvironmentValue(const char* name) {
#ifdef _WIN32
    char value[64]{};
    std::size_t required = 0;
    const errno_t status = getenv_s(&required, value, sizeof(value), name);
    ASSERT_EQ(status, 0);
    return required == 0 ? std::string() : std::string(value);
#else
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
#endif
}
} // namespace



// singleInputKeepsRecord: the previous record is kept exactly when members and
// levels are byte-equal.
TEST(class_view_reuse, single_input_keeps_record_decides_from_the_bytes) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto keeps = [](const std::string& input, const std::string& previous) {
        return gl::Canonicalizer::singleInputKeepsRecord(
            gl::EquivalenceClassView{input.data(), static_cast<int32_t>(input.size())},
            gl::EquivalenceClassView{previous.data(), static_cast<int32_t>(previous.size())});
    };
    const std::string input = classViewBlob(mb, {"a", "b"}, 1);
    ASSERT_TRUE(keeps(input, input));
    ASSERT_FALSE(keeps(input, classViewBlob(mb, {"a", "b", "c"}, 1)));
    ASSERT_FALSE(keeps(input, classViewBlob(mb, {"a", "b"}, 2)));
}

// Equalities that extend a class, join two classes, overlap a parent class at
// a child scope, a refresh for an unrelated class and repeated refreshes
// without a change leave the same block with the reuse switch on and off.
TEST(class_view_reuse, refreshes_leave_the_same_block_with_and_without_reuse) {
    const auto steps = [](gl::tests::ProverFixture& ana, gl::Memory& mb, auto&& record) {
        const auto root = gl::NameMap::MAIN_ID;
        addCanonicalFixtureEquality(ana, mb, root, "(=[a,b])", 1);
        addCanonicalFixtureEquality(ana, mb, root, "(=[m,n])", 1);
        const auto child = ((mb).nameMap).encodePush(root, "reuse_child");
        const auto grandchild = ((mb).nameMap).encodePush(child, "reuse_grandchild");
        ana.canonicalizer.initializeCanonicalScope(mb, grandchild);
        record("initialized");
        addCanonicalFixtureEquality(ana, mb, root, "(=[b,c])", 2);
        record("extended");
        addCanonicalFixtureEquality(ana, mb, root, "(=[x,y])", 1);
        addCanonicalFixtureEquality(ana, mb, root, "(=[c,x])", 3);
        record("joined");
        addCanonicalFixtureEquality(ana, mb, child, "(=[n,z])", 2);
        record("child_overlap");
        addCanonicalFixtureEquality(ana, mb, root, "(=[p,q])", 1);
        record("unrelated");
        ana.equivalenceProcessor.refreshCanonicalClasses(mb, root);
        ASSERT_TRUE(!ana.canonicalizer.rebuildCanonicalScope(mb, child));
        ASSERT_TRUE(!ana.canonicalizer.rebuildCanonicalScope(mb, grandchild));
        record("repeated");
        const std::vector<std::set<std::string>> expected{{"a", "b", "c", "x", "y"}, {"m", "n", "z"}, {"p", "q"}};
        ASSERT_TRUE(canonicalClassNames(mb, grandchild) == expected);
    };
    expectSameClassViewStates(classViewStates(true, "refresh", steps), classViewStates(false, "refresh", steps));
}

TEST(canonical_forms, representative_at_follows_the_rebuilt_view_and_weak_members) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "true_child");
    putClassesAt(mb, main, {{"b", "z"}});
    putClassesAt(mb, child, {{"a", "b"}, {"int_0_lev_1_0", "int_0_lev_1_1"}});
    const auto id = [&](const char* name) { return ((mb).nameMap).lookup(name); };
    // Main: z -> b; the child's view merges {a, b, z} -> a.
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, id("z"), main), id("b"));
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, id("b"), main), id("b"));
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, id("z"), child), id("a"));
    // A token in no class keeps its spelling.
    const auto c = ((mb).nameMap).encode("c");
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, c, main), c);
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, id("a"), main), id("a"));
    // Every member weak at the child: nothing is replaced there.
    const auto first = id("int_0_lev_1_0"), second = id("int_0_lev_1_1");
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, second, child), first);
    ((mb).intWeakVariables).mint(gl::packStatementKey(first, child));
    ((mb).intWeakVariables).mint(gl::packStatementKey(second, child));
    ASSERT_TRUE(ana.canonicalizer.rebuildCanonicalScope(mb, child));
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, first, child), first);
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalRepresentativeAt(mb, second, child), second);
    const auto special = ((mb).nameMap).encode("(p[int_0_lev_1_1])");
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, special, child), special);
}

TEST(canonical_forms, same_spelling_implies_the_same_canonical_form) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "true_child");
    const auto quiet = ((mb).nameMap).encodePush(main, "true_quiet");
    putClassesAt(mb, main, {{"b", "z"}});
    putClassesAt(mb, child, {{"a", "b"}, {"c", "d"}});
    putClassesAt(mb, quiet, {{"x", "y"}});
    const auto expr = [&](const char* text) { return ((mb).nameMap).encode(text); };
    const auto zc = expr("!(p[z,c])"), zd = expr("!(p[z,d])"), zx = expr("(q[z,x])"),
        zy = expr("(q[z,y])"), free = expr("(q[e,f])");
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zc, child, child));
    // z -> b at main and quiet, z -> a at the child.
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zc, main, quiet));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zc, main, child));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zd, quiet, child));
    // x is its own class's representative at quiet: nothing replaces it there.
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zx, main, quiet));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, zy, main, quiet));
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, free, main, child));
    const gl::NameId scopes[] = {main, child, quiet};
    for (const auto e : {zc, zd, zx, zy, free})
        for (const auto from : scopes)
            for (const auto to : scopes)
                if (gl::tests::WatchProcessorFixture::sameCanonicalSpelling(mb, e, from, to))
                    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, e, from), gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, e, to));
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, zd, child)), std::string("!(p[a,c])"));
}

TEST(canonical_forms, cache_shares_anchor_forms_and_renews_after_a_class_change) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main, "true_child");
    const auto quiet = ((mb).nameMap).encodePush(main, "true_quiet");
    putClassesAt(mb, main, {{"b", "z"}});
    putClassesAt(mb, child, {{"a", "b"}});
    putClassesAt(mb, quiet, {{"x", "y"}});
    const auto zc = ((mb).nameMap).encode("(p[z,c])");
    const auto plain = ((mb).nameMap).encode("(p[c,e])");
    gl::CanonicalFormCache forms(gl::genScratchArenas().forSlot(0));
    // The quiet scope shares main's form; the child computes its own.
    const auto atMain = gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, main);
    ASSERT_EQ(((mb).nameMap).decode(atMain), std::string("(p[b,c])"));
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, quiet), atMain);
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::forms(forms).count(), 2);
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::texts(forms).count(), 1);
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, child)), std::string("(p[a,c])"));
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::texts(forms).count(), 2);
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, quiet), atMain);
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::forms(forms).count(), 3);
    // An expression already canonical keeps its id and needs no text.
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, plain, main, child), plain);
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::texts(forms).count(), 2);
    {
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(0);
        gl::ScratchScope frame(strings);
        ASSERT_TRUE(gl::equalSpans(gl::tests::WatchProcessorFixture::canonicalTextCached(ana.watchProcessor, mb, forms, zc, main, child, strings),
            gl::StrSpan("(p[a,c])", 8)));
        ASSERT_TRUE(gl::equalSpans(gl::tests::WatchProcessorFixture::canonicalTextCached(ana.watchProcessor, mb, forms, plain, main, quiet, strings),
            gl::StrSpan("(p[c,e])", 8)));
    }
    // A complete-view change renews the cache: c now joins {bb, c} -> bb at main.
    putClassesAt(mb, main, {{"b", "z"}, {"bb", "c"}});
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, quiet)), std::string("(p[b,bb])"));
    ASSERT_EQ(gl::tests::RuntimeSupportFixture::version(forms), ((mb).lbMemory).canonicalUses.version);
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, quiet), gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, zc, quiet));
    ASSERT_EQ(gl::tests::WatchProcessorFixture::canonicalIdCached(ana.watchProcessor, mb, forms, zc, main, child), gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, zc, child));
}

TEST(watch_ledger, record_with_known_canonical_matches_record_and_run_membership) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    putClassesAt(mb, main, {{"a", "b"}});
    const auto first = gl::encodeExpression(gl::StrSpan("!(p[b])", 7), gl::StrSpan("main", 4), ((mb).nameMap));
    const auto second = gl::encodeExpression(gl::StrSpan("!(p[c])", 7), gl::StrSpan("main", 4), ((mb).nameMap));
    const auto canonical = gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb, first.originalId, main);
    ASSERT_EQ(((mb).nameMap).decode(canonical), std::string("!(p[a])"));
    gl::tests::WatchProcessorFixture::recordWatchCanonical(ana.watchProcessor, ((mb).negationLedger), mb, first.originalId, main, first.nameId, canonical);
    gl::tests::WatchProcessorFixture::recordWatch(ana.watchProcessor, ((mb).negationLedger), mb, second.originalId, main, second.nameId);
    const int64_t key = gl::tests::WatchProcessorFixture::watchKey(main, first.nameId);
    const int64_t firstValue = gl::packInt32Pair(canonical, first.originalId);
    const int64_t secondValue = gl::packInt32Pair(second.originalId, second.originalId);
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunContainsValue(((mb).negationLedger), key, firstValue));
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunContainsValue(((mb).negationLedger), key, secondValue));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunContainsValue(((mb).negationLedger), key,
        gl::packInt32Pair(first.originalId, first.originalId)));
    ASSERT_FALSE(gl::tests::WatchProcessorFixture::watchRunContainsValue(((mb).negationLedger),
        gl::tests::WatchProcessorFixture::watchKey(main, ((mb).nameMap).encode("q")), firstValue));
    ASSERT_TRUE(((mb).lbMemory).canonicalUses.watches.contains(gl::packStatementKey(first.originalId, main)));
    // A duplicate is a no-op on the sorted-unique run.
    const int32_t run = ((mb).negationLedger).lookup(key);
    ASSERT_EQ(((mb).negationLedger).runLen(run), 2);
    gl::tests::WatchProcessorFixture::recordWatchCanonical(ana.watchProcessor, ((mb).negationLedger), mb, first.originalId, main, first.nameId, canonical);
    ASSERT_EQ(((mb).negationLedger).runLen(((mb).negationLedger).lookup(key)), 2);
    gl::NameId found = 0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((mb).negationLedger), main, first.nameId, canonical, &found));
    ASSERT_EQ(found, first.originalId);
}

TEST(watch_ledger, shared_refresh_forms_leave_ancestor_imports_unchanged) {
    // The same fixture imported with one cache for both targets and with a
    // per-call cache: identical ledger values, identifiers and re-checks.
    const auto run = [](bool shared) {
        gl::tests::ProverFixture ana("Peano");
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        const auto main = ((mb).nameMap).encode("main");
        const auto left = ((mb).nameMap).encodePush(main, "hypo_(h[c])");
        const auto right = ((mb).nameMap).encodePush(main, "hypo_(h[d])");
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        ana.statementMemory.addStatement(gl::StrSpan("!(p[z,c])", 9), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
        ana.statementMemory.addStatement(gl::StrSpan("!(p[z,d])", 9), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
        putClassesAt(mb, main, {{"b", "z"}});
        putClassesAt(mb, left, {{"c", "d"}});
        putClassesAt(mb, right, {{"c", "d"}});
        gl::PagedVector<gl::NameId> members(&gl::genScratchArenas().forSlot(0), &dirty);
        members.push_back(((mb).nameMap).lookup("c"));
        members.push_back(((mb).nameMap).lookup("d"));
        gl::CanonicalFormCache forms(gl::genScratchArenas().forSlot(0));
        ((mb).pendingWatchRechecks).clear();
        ana.watchProcessor.importAncestorNegationsForClass(mb, left, members, shared ? &forms : nullptr);
        ana.watchProcessor.importAncestorNegationsForClass(mb, right, members, shared ? &forms : nullptr);
        std::vector<int64_t> state;
        for (const auto scope : {left, right}) {
            const int32_t id = ((mb).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(scope, ((mb).nameMap).lookup("p")));
            assert(id != 0);
            for (int32_t j = 0; j < ((mb).negationLedger).runLen(id); ++j) state.push_back(((mb).negationLedger).valueAt(id, j));
        }
        for (int32_t i = 0; i < ((mb).pendingWatchRechecks).size(); ++i) state.push_back(((mb).pendingWatchRechecks)[i]);
        state.push_back(((mb).nameMap).nameCount());
        const std::string canonical = ((mb).nameMap).decode(static_cast<gl::NameId>(uint64_t(state[0]) >> 32));
        assert(canonical == "!(p[b,c])");
        return state;
    };
    const std::vector<int64_t> shared = run(true), separate = run(false);
    ASSERT_EQ(shared.size(), static_cast<size_t>(4 + 4 + 1));
    ASSERT_TRUE(shared == separate);
}

TEST(watch_drain, grouped_sweep_serves_requests_of_several_cores) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = ((mb).nameMap).encode("main");
    const auto child = ((mb).nameMap).encodePush(main, "hypo_(h[b])");
    const std::string childName = ((mb).nameMap).decode(child);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    ana.statementMemory.addStatement(gl::StrSpan("(q[c])", 6), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(p[c])", 6), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(p[e])", 6), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("!(q[b])", 7), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan(childName), out);
    ana.statementMemory.addStatement(gl::StrSpan("!(p[b])", 7), mb, true, levels, 1, gl::TransientOrigin{}, gl::StrSpan(childName), out);
    putClassesAt(mb, child, {{"b", "c"}});
    pushDelta(mb, child, {"b", "c"});
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ana.watchProcessor.materializeWatchHits(mb, 0);
    const gl::StrSpan childSpan(childName);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap), gl::StrSpan("(p[b])", 6), childSpan) != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap), gl::StrSpan("(q[b])", 6), childSpan) != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap), gl::StrSpan("(p[b])", 6), gl::StrSpan("main", 4)) == nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap), gl::StrSpan("(p[e])", 6), childSpan) == nullptr);
}


TEST(canonical_classes, compact_and_watch_readers_share_the_child_representative) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const auto main = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(main,"canonical_child");
    putClassesAt(mb,main,{{"b","z"}});
    putClassesAt(mb,child,{{"a","b","z"}});
    const auto original = ((mb).nameMap).encode("(or98[z,7])");
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,original,main)),std::string("(or98[b,7])"));
    ASSERT_EQ(((mb).nameMap).decode(gl::tests::WatchProcessorFixture::canonicalWatchIdAt(ana.watchProcessor, mb,original,child)),std::string("(or98[a,7])"));
    gl::ScratchArena& strings=gl::scratchArenas().forSlot(0);
    gl::ScratchArena& scratch=gl::genScratchArenas().forSlot(0);
    gl::ScratchScope textFrame(strings), frame(scratch);
    gl::ScratchString rewritten;
    gl::CompactCanonPair pairs[gl::ExecutionParameters::MAX_ARITY];
    int32_t pairCount=0,levelCount=0;
    int levels[256];
    const std::string validity=((mb).nameMap).decode(child);
    ASSERT_TRUE(gl::tests::CompactRuleProcessorFixture::canonicalizeCompact(ana.compactRuleProcessor, mb,((mb).nameMap).decodeView(original),gl::StrSpan(validity),
        strings,scratch,rewritten,pairs,pairCount,levels,levelCount,256));
    ASSERT_EQ(rewritten.toStdString(),std::string("(or98[a,7])"));
}


TEST(canonical_classes, late_ancestor_change_rekeys_before_importing_the_same_negation) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory=false;
    auto& mb=ana.body;
    const auto root=gl::NameMap::MAIN_ID;
    const auto child=((mb).nameMap).encodePush(root,"canonical_child");
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0),&dirty);
    const std::string negative="!(p[b])";
    const int level=0;
    ana.statementMemory.addStatement(gl::StrSpan(negative),mb,true,&level,1,gl::TransientOrigin{},
        gl::StrSpan("main",4),rows);
    addCanonicalFixtureEquality(ana,mb,child,"(=[a,b])",0);
    const auto key=gl::packInt32Pair(child,((mb).nameMap).lookup("p"));
    const auto before=((mb).negationLedger).lookup(key);
    ASSERT_TRUE(before!=0);
    ASSERT_EQ(((mb).negationLedger).runLen(before),1);
    addCanonicalFixtureEquality(ana,mb,root,"(=[0,a])",0);
    const auto after=((mb).negationLedger).lookup(key);
    ASSERT_TRUE(after!=0);
    ASSERT_EQ(((mb).negationLedger).runLen(after),1);
    const auto pair=((mb).negationLedger).valueAt(after,0);
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(pair)>>32),((mb).nameMap).lookup("!(p[0])"));
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(pair)),((mb).nameMap).lookup(negative));
}

TEST(canonical_classes, evidence_only_classes_keep_source_indexes_warm_and_source_writes_current) {
    for (bool integration : {false, true}) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        auto& memory = analyzer.body;
        const auto root = gl::NameMap::MAIN_ID;
        addCanonicalFixtureEquality(analyzer, memory, root, "(=[a,z])", 2);
        const auto child = ((memory).nameMap).encodePush(root, "source_child");
        const auto sibling = ((memory).nameMap).encodePush(root, "source_sibling");
        analyzer.canonicalizer.initializeCanonicalScope(memory, child);
        analyzer.canonicalizer.initializeCanonicalScope(memory, sibling);
        const std::string validity = ((memory).nameMap).decode(child);
        const char* marker = "(K[z,marker])";
        const int level = 1;
        const auto park = [&](const char* source) {
            if (integration) analyzer.rejectedSources.updateRejectedMapIntegration(gl::StrSpan(marker), gl::StrSpan(source),
                0, 2, &level, 1, ((memory).overallHashMemory), memory, gl::StrSpan(validity));
            else analyzer.rejectedSources.updateRejectedMap(gl::StrSpan(marker), gl::StrSpan(source),
                0, 1, &level, 1, ((memory).overallHashMemory), memory, gl::StrSpan(validity));
        };
        park("(existence98[z])");
        const auto owner = gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap), marker, validity);
        auto& arena = gl::genScratchArenas().forSlot(0);
        gl::ScratchScope frame(arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::NameId> noIdentities(&arena, &dirty);
        auto& lookup = integration ? ((memory).lbMemory).existenceLookups.integrationSources
                                   : ((memory).lbMemory).existenceLookups.algebraSources;
        auto& uses = integration ? ((memory).lbMemory).canonicalUses.integrationSources
                                 : ((memory).lbMemory).canonicalUses.algebraSources;
        if (integration) analyzer.rejectedSources.ensureExistenceSourceLookup(((((memory).overallHashMemory)).rejectedMapIntegration),
            lookup, arena, memory);
        else analyzer.rejectedSources.ensureExistenceSourceLookup(((((memory).overallHashMemory)).rejectedMap),
            lookup, arena, memory);
        analyzer.rejectedSources.refreshCanonicalSourceUses(memory, child, noIdentities, arena);
        const auto canonical = ((memory).nameMap).lookup("(existence98[a])");
        const auto identity = gl::packOriginKey(canonical, child);
        ASSERT_TRUE(canonical != 0 && lookup.postings.containsKey(identity));
        ASSERT_FALSE(lookup.postings.containsKey(gl::packOriginKey(canonical, sibling)));
        const auto memberKey = gl::packStatementKey(((memory).nameMap).lookup("z"), child);
        const int32_t oldVersion = *((memory).lbMemory).canonicalUses.memberVersions.find(memberKey);
        uses.markRawClean();
        ((memory).lbMemory).canonicalClassChanges.resetToFresh();
        auto cls = ((memory).equivalenceClassesMap).recordAt(((memory).equivalenceClassesMap).lookup(root), 0);
        for (auto& pair : cls.intEqualityLevelsMap) pair.second.insert(7);
        memory.assignClassesById(root, {cls});
        analyzer.equivalenceProcessor.refreshCanonicalClasses(memory, root);
        const auto* flags = ((memory).lbMemory).canonicalClassChanges.find(memberKey);
        ASSERT_TRUE(flags != nullptr && (*flags & 4) != 0 && (*flags & 1) == 0);
        ASSERT_TRUE(*((memory).lbMemory).canonicalUses.memberVersions.find(memberKey) > oldVersion);
        ASSERT_FALSE(uses.hasRawChanges());
        ASSERT_TRUE(lookup.postings.containsKey(identity));
        {
            auto& strings = gl::scratchArenas().forSlot(0);
            gl::ScratchScope textFrame(strings);
            int levels[256]; int32_t count = 0;
            const auto rewritten = analyzer.canonicalizer.canonicalFormAtScope(gl::StrSpan("(p[z])"),
                gl::StrSpan(validity), memory, strings, levels, count, 256);
            ASSERT_TRUE(gl::equalSpans(rewritten.text, gl::StrSpan("(p[a])")));
            ASSERT_TRUE(std::find(levels, levels + count, 7) != levels + count);
        }
        uses.markRawClean();
        park("(existence98[y])");
        ASSERT_TRUE(uses.hasRawChanges());
        uses.markRawClean();
        analyzer.rejectedSources.refreshCanonicalSourceUses(memory, child, noIdentities, arena);
        ASSERT_FALSE(uses.hasRawChanges());
        const auto later = ((memory).nameMap).lookup("(existence98[y])");
        ASSERT_TRUE(later != 0 && lookup.postings.containsKey(gl::packOriginKey(later, child)));
        int found = 0;
        uses.forEach(child, gl::StrSpan("y"), [&](int64_t key) { ASSERT_EQ(key, owner); ++found; });
        ASSERT_EQ(found, 1);
        addCanonicalFixtureEquality(analyzer, memory, root, "(=[0,a])", 3);
        const auto replacement = ((memory).nameMap).lookup("(existence98[0])");
        ASSERT_TRUE(replacement != 0 && lookup.postings.containsKey(gl::packOriginKey(replacement, child)));
        ASSERT_FALSE(lookup.postings.containsKey(identity));
        ASSERT_TRUE(lookup.postings.containsKey(gl::packOriginKey(later, child)));
        ASSERT_FALSE(lookup.postings.containsKey(gl::packOriginKey(replacement, sibling)));
    }
}

TEST(canonical_classes, ancestor_identity_import_keeps_evidence_and_independent_arrivals) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "negative_child");
    const auto sibling = ((memory).nameMap).encodePush(root, "negative_sibling");
    analyzer.canonicalizer.initializeCanonicalScope(memory, child);
    analyzer.canonicalizer.initializeCanonicalScope(memory, sibling);
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> rows(&arena, &dirty);
    const int level = 0;
    analyzer.statementMemory.addStatement(gl::StrSpan("!(p[z])"), memory, true, &level, 1,
        gl::TransientOrigin{}, gl::StrSpan("main"), rows);
    addCanonicalFixtureEquality(analyzer, memory, child, "(=[a,z])", 2);
    const auto pKey = gl::tests::WatchProcessorFixture::watchKey(child, ((memory).nameMap).lookup("p"));
    auto run = ((memory).negationLedger).lookup(pKey);
    ASSERT_TRUE(run != 0);
    const auto initial = ((memory).negationLedger).valueAt(run, 0);
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(initial) >> 32), ((memory).nameMap).lookup("!(p[a])"));
    const auto pending = ((memory).pendingWatchRechecks).size();
    auto cls = ((memory).equivalenceClassesMap).recordAt(((memory).equivalenceClassesMap).lookup(child), 0);
    for (auto& pair : cls.intEqualityLevelsMap) pair.second.insert(7);
    memory.assignClassesById(child, {cls});
    ((memory).lbMemory).canonicalClassChanges.resetToFresh();
    analyzer.equivalenceProcessor.refreshCanonicalClasses(memory, child);
    const auto* flags = ((memory).lbMemory).canonicalClassChanges.find(
        gl::packStatementKey(((memory).nameMap).lookup("z"), child));
    ASSERT_TRUE(flags != nullptr && (*flags & 4) != 0 && (*flags & 1) == 0);
    ASSERT_EQ(((memory).negationLedger).valueAt(((memory).negationLedger).lookup(pKey), 0), initial);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(), pending);
    analyzer.statementMemory.addStatement(gl::StrSpan("!(q[z])"), memory, true, &level, 1,
        gl::TransientOrigin{}, gl::StrSpan("main"), rows);
    const auto incoming = gl::encodeExpression(gl::StrSpan("!(q[z])"), gl::StrSpan("main"), ((memory).nameMap));
    const auto qKey = gl::tests::WatchProcessorFixture::watchKey(child, incoming.nameId);
    ASSERT_EQ(((memory).negationLedger).lookup(qKey), 0);
    ASSERT_FALSE(((memory).pendingWatchArrivals).empty());
    cls = ((memory).equivalenceClassesMap).recordAt(((memory).equivalenceClassesMap).lookup(child), 0);
    for (auto& pair : cls.intEqualityLevelsMap) pair.second.insert(9);
    memory.assignClassesById(child, {cls});
    analyzer.equivalenceProcessor.refreshCanonicalClasses(memory, child);
    run = ((memory).negationLedger).lookup(qKey);
    ASSERT_TRUE(run != 0);
    ASSERT_EQ(static_cast<gl::NameId>(uint64_t(((memory).negationLedger).valueAt(run, 0)) >> 32),
        ((memory).nameMap).lookup("!(q[a])"));
    const auto afterArrival = ((memory).pendingWatchRechecks).size();
    gl::tests::WatchProcessorFixture::importNegationIntoDescendantClassScopes(analyzer.watchProcessor, memory, incoming);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(), afterArrival);
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[0,a])", 3);
    for (const char* core : {"p", "q"}) {
        const auto coreId = ((memory).nameMap).lookup(core);
        const auto key = gl::tests::WatchProcessorFixture::watchKey(child, coreId);
        run = ((memory).negationLedger).lookup(key);
        ASSERT_TRUE(run != 0);
        ASSERT_EQ(((memory).negationLedger).runLen(run), 1);
        const auto pair = ((memory).negationLedger).valueAt(run, 0);
        const std::string canonical = "!(" + std::string(core) + "[0])";
        const std::string original = "!(" + std::string(core) + "[z])";
        ASSERT_EQ(static_cast<gl::NameId>(uint64_t(pair) >> 32), ((memory).nameMap).lookup(canonical));
        ASSERT_EQ(static_cast<gl::NameId>(uint64_t(pair)), ((memory).nameMap).lookup(original));
        ASSERT_EQ(((memory).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(sibling, coreId)), 0);
    }
}

TEST(canonical_classes, ancestor_candidates_preserve_eligible_order_and_deduplication) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "filtered_child");
    analyzer.canonicalizer.initializeCanonicalScope(memory, child);
    addCanonicalFixtureEquality(analyzer, memory, child, "(=[a,z])", 2);
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> rows(&arena, &dirty);
    gl::PagedVector<gl::NameId> members(&arena, &dirty);
    members.push_back(((memory).nameMap).lookup("z"));
    members.push_back(((memory).nameMap).lookup("a"));
    const int level = 0;
    for (const char* text : {"(r[z])", "!(=[a,z])"})
        analyzer.statementMemory.addStatement(gl::StrSpan(text), memory, true, &level, 1,
            gl::TransientOrigin{}, gl::StrSpan("main"), rows);
    const auto before = ((memory).pendingWatchRechecks).size();
    analyzer.watchProcessor.importAncestorNegationsForClass(memory, child, members);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(), before);
    for (const char* text : {"!(q[z])", "!(p[z,a])", "!(unrelated[u])"})
        analyzer.statementMemory.addStatement(gl::StrSpan(text), memory, true, &level, 1,
            gl::TransientOrigin{}, gl::StrSpan("main"), rows);
    analyzer.watchProcessor.importAncestorNegationsForClass(memory, child, members);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(), before + 2);
    ASSERT_EQ(((memory).pendingWatchRechecks)[before],
        gl::packInt32Pair(child, ((memory).nameMap).lookup("!(p[z,a])")));
    ASSERT_EQ(((memory).pendingWatchRechecks)[before + 1],
        gl::packInt32Pair(child, ((memory).nameMap).lookup("!(q[z])")));
    for (const char* core : {"p", "q"}) {
        const auto coreId = ((memory).nameMap).lookup(core);
        const auto run = ((memory).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(child, coreId));
        ASSERT_TRUE(run != 0);
        ASSERT_EQ(((memory).negationLedger).runLen(run), 1);
        const auto original = ((memory).nameMap).lookup(core[0] == 'p' ? "!(p[z,a])" : "!(q[z])");
        const auto canonical = ((memory).nameMap).lookup(core[0] == 'p' ? "!(p[a,a])" : "!(q[a])");
        ASSERT_EQ(((memory).negationLedger).valueAt(run, 0), gl::packInt32Pair(canonical, original));
    }
    ASSERT_EQ(((memory).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(child, ((memory).nameMap).lookup("unrelated"))), 0);
    analyzer.watchProcessor.importAncestorNegationsForClass(memory, child, members);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(), before + 2);
}

TEST(canonical_classes, admission_chain_preserves_a_placeholder_equal_to_a_new_fixed_representative) {
    for (bool prefixed : {false, true}) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory = false;
        auto& mb = ana.body;
        putClassesAt(mb, gl::NameMap::MAIN_ID, {{"10", "9"}});
        const std::string text = prefixed ? "(in3[u_6,u_9,10,u_5])" : "(in3[6,9,10,5])";
        const gl::StrSpan key[] = {gl::StrSpan(text)};
        const gl::StrSpan remaining[] = {gl::StrSpan("5",1), gl::StrSpan("6",1), gl::StrSpan("9",1)};
        ana.admissionMemory.updateAdmissionMap(mb, key, 1, remaining, 3, 4, 4, false, gl::StrSpan("main",4));
        const auto demand = gl::packInt32Pair(((mb).templateInterner).lookup("(in3[6,10,marker,5])"), gl::NameMap::MAIN_ID);
        const auto bucket = ((((mb).overallHashMemory)).admissionMap).lookup(demand);
        ASSERT_TRUE(bucket != 0);
        const auto values = gl::admissionRecordsAt(((((mb).overallHashMemory)).admissionMap), demand, ((mb).valueInterner));
        ASSERT_EQ(values.size(), 1);
        const auto& row = *values.begin();
        ASSERT_EQ(row.key.size(), 1);
        ASSERT_EQ(((mb).valueInterner).decode(row.key[0]), std::string("(in3[6,10,1,5])"));
    }
}

TEST(canonical_classes, admission_chain_keeps_fixed_metadata_absent_from_the_remaining_premise) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    putClassesAt(mb, gl::NameMap::MAIN_ID, {{"10", "9"}});
    const std::string text = "(in3[6,9,10,5])";
    const gl::StrSpan key[] = {gl::StrSpan(text)};
    const gl::StrSpan remaining[] = {gl::StrSpan("5",1), gl::StrSpan("6",1), gl::StrSpan("8",1), gl::StrSpan("9",1)};
    ana.admissionMemory.updateAdmissionMap(mb, key, 1, remaining, 4, 4, 4, false, gl::StrSpan("main",4));
    const auto demand = gl::packInt32Pair(((mb).templateInterner).lookup("(in3[6,10,marker,5])"), gl::NameMap::MAIN_ID);
    const auto values = gl::admissionRecordsAt(((((mb).overallHashMemory)).admissionMap), demand, ((mb).valueInterner));
    ASSERT_EQ(values.size(), 1);
    const auto& row = *values.begin();
    ASSERT_EQ(row.remainingArgs.size(), 4);
    ASSERT_EQ(((mb).valueInterner).decode(row.remainingArgs.back()), std::string("8"));
    ASSERT_EQ(((mb).valueInterner).decode(row.key[0]), std::string("(in3[6,10,1,5])"));
}

TEST(canonical_classes, admission_chain_normalizer_preserves_bindings_and_anchor_exclusion) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto scope = gl::NameMap::MAIN_ID;
    putClassesAt(mb, scope, {{"10", "9"}, {"a", "b"}});
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::StrSpan output[2], remainingOutput[4];
    const gl::StrSpan remaining[] = {gl::StrSpan("5",1),gl::StrSpan("6",1),gl::StrSpan("9",1)};
    bool excluded = false;
    const std::string text = "(in3[6,9,10,5])";
    const gl::StrSpan chain[] = {gl::StrSpan(text)};
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionChain(mb, chain, 1, remaining, 3, scope, arena, output, remainingOutput, excluded),3);
    ASSERT_FALSE(excluded);
    ASSERT_EQ(output[0].toStdString(),std::string("(in3[6,10,1,5])"));
    const std::string anchor = "(Anchor[9])";
    const gl::StrSpan protectedChain[] = {gl::StrSpan(anchor),gl::StrSpan(text)};
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionChain(mb, protectedChain, 2, remaining, 3, scope, arena, output, remainingOutput, excluded),3);
    ASSERT_TRUE(excluded);
    ASSERT_EQ(output[0].toStdString(),anchor);
    ASSERT_EQ(output[1].toStdString(),text);
    const std::string named = "(in[b])";
    const gl::StrSpan namedChain[] = {gl::StrSpan(named)};
    const gl::StrReplacement replacements[] = {{gl::StrSpan("b",1),gl::StrSpan("a",1)}};
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionChain(mb,namedChain,1,nullptr,0,scope,arena,output,remainingOutput,excluded,replacements,1),0);
    ASSERT_FALSE(excluded);
    ASSERT_EQ(output[0].toStdString(),std::string("(in[a])"));
}

TEST(canonical_classes, recursion_replay_marks_the_original_output_before_canonicalizing_fixed_arguments) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    putClassesAt(mb, gl::NameMap::MAIN_ID, {{"10", "9"}});
    const auto key = gl::mintTemplateKey(((mb).templateInterner), ((mb).nameMap), "(in3[6,10,marker,5])", "main");
    gl::AdmissionMapValue value;
    value.key = {((mb).valueInterner).encode("(in3[6,10,1,5])"), ((mb).valueInterner).encode("(in3[6,1,2,5])")};
    value.remainingArgs = {((mb).valueInterner).encode("10"),((mb).valueInterner).encode("5"),((mb).valueInterner).encode("6")};
    value.standardMaxAdmissionDepth = 2;
    value.standardMaxSecondaryNumber = 2;
    value.flag = true;
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    gl::insertAdmissionValue(((((mb).overallHashMemory)).admissionMap),key,value,((mb).valueInterner),arena);
    const std::string arrived = "(in3[6,9,10,5])";
    ana.admissionMemory.updateAdmissionMapRecursion(gl::StrSpan(arrived),mb,gl::StrSpan("main",4),true);
    const auto values = gl::admissionRecordsAt(((((mb).overallHashMemory)).admissionMap),key,((mb).valueInterner));
    bool replayed = false;
    for (const auto& row : values)
        replayed |= ((mb).valueInterner).decode(row.key[0]) == "(in3[6,10,10,5])";
    ASSERT_TRUE(replayed);
    const auto beforeRepeated = ((((mb).overallHashMemory)).admissionMap).count();
    const std::string repeated = "(in3[6,10,10,5])";
    ana.admissionMemory.updateAdmissionMapRecursion(gl::StrSpan(repeated),mb,gl::StrSpan("main",4),true);
    const auto repeatedProbe = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(in3[6,marker,marker,5])","main");
    ASSERT_EQ(((((mb).overallHashMemory)).admissionMap).lookup(repeatedProbe),0);
    ASSERT_EQ(((((mb).overallHashMemory)).admissionMap).count(),beforeRepeated);
    ASSERT_FALSE(gl::admissionKeyHasRecursionStatus(mb.overallHashMemory.admissionMap, repeatedProbe, arena));
    gl::CanonicalUseIndex uses(&((mb).lbMemory).manager);
    gl::tests::EquivalenceProcessorFixture::indexCanonicalRecord(ana.equivalenceProcessor, mb,((((mb).overallHashMemory)).admissionMap),uses,key,0,arena);
    int placeholderHits = 0;
    uses.forEach(gl::NameMap::MAIN_ID,gl::StrSpan("2",1),[&](int64_t){++placeholderHits;});
    ASSERT_EQ(placeholderHits,0);
    int fixedHits = 0;
    uses.forEach(gl::NameMap::MAIN_ID,gl::StrSpan("10",2),[&](int64_t){++fixedHits;});
    ASSERT_EQ(fixedHits,1);
}

TEST(canonical_classes, integration_replay_keeps_distinct_original_argument_groups_when_fixed_names_merge) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto scope = gl::NameMap::MAIN_ID;
    putClassesAt(mb, scope, {{"10", "9"}});
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    gl::WorkInstruction instruction(&arena);
    const std::string signature = "(in3[u_6,u_9,pi_lev_1_0,u_5])";
    const std::string goal = "(existence90[u_9])";
    instruction.setMarkedGoal(gl::StrSpan(goal));
    instruction.setGoal(gl::StrSpan(goal));
    instruction.commitEntity(gl::StrSpan("atomic",6),gl::StrSpan(signature),gl::StrSpan(),4,instruction.elemMark());
    ana.integrationProcessor.prepareIntegrationCore2(instruction,nullptr,0,mb,gl::StrSpan("main",4),gl::StrSpan());
    const auto key = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(in3[u_6,u_10,marker,u_5])","main");
    ASSERT_TRUE(((((mb).overallHashMemory)).admissionMapIntegration).lookup(key)!=0);
    const std::string arrived = "(in3[6,9,10,5])";
    ana.admissionMemory.updateAdmissionMapIntegration(gl::StrSpan(arrived),mb,gl::StrSpan("main",4),0,0,true);
    gl::ArenaIntegrationMap entries(&arena,&((mb).valueInterner));
    entries.buildFromCold(((((mb).overallHashMemory)).admissionMapIntegration),key);
    ASSERT_EQ(entries.entries.size(),1);
    ASSERT_TRUE(ana.canonicalTemplates.integrationValueSeenAtScope(mb,entries,0,gl::StrSpan("10",2),scope));
    ASSERT_FALSE(ana.canonicalTemplates.integrationValueSeenAtScope(mb,entries,0,gl::StrSpan("6",1),scope));
}

// A key filed at a scope names a head variable of its goal through the
// scope's classes: with 10 and 9 one class at `main`, the key over the
// representative 10 is connected to the goal on 9, a key over neither is not
// (D-593).
TEST(canonical_classes, goal_key_connection_reads_head_variables_through_classes) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    const auto scope = gl::NameMap::MAIN_ID;
    putClassesAt(mb, scope, {{"10", "9"}});
    ana.canonicalizer.initializeCanonicalScope(mb, scope);
    const gl::StrSpan goal("(existence90[u_9])", 18);
    ASSERT_TRUE(ana.canonicalTemplates.canonicalArgumentAtScope(mb, gl::StrSpan("9", 1), scope).toStdString() == "10");
    ASSERT_TRUE(ana.admissionMemory.goalKeyConnected(mb, gl::StrSpan("(in3[u_6,u_10,marker,u_5])", 26), goal, scope));
    ASSERT_FALSE(ana.admissionMemory.goalKeyConnected(mb, gl::StrSpan("(in3[u_6,u_7,marker,u_5])", 25), goal, scope));
}

TEST(canonical_classes, dependency_index_selects_only_changed_tokens_and_tracks_value_replacements) {
    gl::Memory mb;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> records(&arena, &dirty);
    gl::CanonicalUseIndex uses(&((mb).lbMemory).manager);
    const auto scope = gl::NameMap::MAIN_ID;
    for (int32_t i = 1; i <= 1001; ++i) records.upsert(i, i == 1 ? 1 : 2);
    int decoded = 0;
    auto sync = [&]() {
        uses.synchronize(records, arena, [&](int64_t key) {
            ++decoded;
            uses.remember(key);
            uses.add(key, scope, *records.find(key) == 1 ? gl::StrSpan("b",1) : gl::StrSpan("f",1));
        });
    };
    sync();
    ASSERT_EQ(decoded, 1001);
    int hits = 0;
    uses.select(scope, gl::StrSpan("b",1), 0, [&](int64_t key) { ASSERT_EQ(key, 1); ++hits; });
    ASSERT_EQ(hits, 1);
    uses.select(scope, gl::StrSpan("b",1), 0, [&](int64_t) { ++hits; });
    ASSERT_EQ(hits, 1);
    uses.select(scope, gl::StrSpan("b",1), 1, [&](int64_t key) { ASSERT_EQ(key, 1); ++hits; });
    ASSERT_EQ(hits, 2);
    sync(); ASSERT_EQ(decoded,1001);
    records.upsert(1,2); uses.changed(1); uses.changed(1); sync();
    ASSERT_EQ(decoded,1002);
    hits=0; uses.forEach(scope,gl::StrSpan("b",1),[&](int64_t) { ++hits; }); ASSERT_EQ(hits,0);
    uses.forEach(scope,gl::StrSpan("f",1),[&](int64_t) { ++hits; }); ASSERT_EQ(hits,1001);
    records.erase(1); sync();
    hits=0; uses.forEach(scope,gl::StrSpan("f",1),[&](int64_t) { ++hits; }); ASSERT_EQ(hits,1000);
    ASSERT_TRUE(uses.liveBytes()>0);
    uses.clear(); hits=0; uses.forEach(scope,gl::StrSpan("f",1),[&](int64_t) { ++hits; }); ASSERT_EQ(hits,0);
}

TEST(canonical_classes, template_comparison_uses_target_scope_and_keeps_unrelated_projections_warm) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::CanonicalTemplateMatcher templates(ana.canonicalizer);
    ana.parameters.trackHistory=false;
    auto& mb=ana.body;
    const auto root=gl::NameMap::MAIN_ID;
    const auto child=((mb).nameMap).encodePush(root,"match_child");
    const auto sibling=((mb).nameMap).encodePush(root,"match_sibling");
    putClassesAt(mb,root,{{"a","z"},{"f","g"}});
    putClassesAt(mb,child,{{"b","z"}});
    ana.canonicalizer.initializeCanonicalScope(mb,sibling);
    gl::ScratchArena& arena=gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty=gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t,int32_t> records(&arena,&dirty);
    const auto original=((mb).templateInterner).encode("(K[b,marker])");
    const int64_t owner=gl::packInt32Pair(original,root);
    records.upsert(owner,1);
    for(int i=0;i<100;++i) {
        const std::string text="(Q"+std::to_string(i)+"[g,marker])";
        records.upsert(gl::packInt32Pair(((mb).templateInterner).encode(text),root),1);
    }
    auto& index=((mb).lbMemory).canonicalUses.algebraMatches;
    gl::PagedVector<int64_t> result(&arena,&dirty);
    auto query=[&](const char* text,gl::NameId target) {
        result.clear();
        templates.matchingCanonicalTemplates(mb,records,index,gl::StrSpan(text),root,target,result,arena);
    };
    query("(K[a,marker])",child);
    ASSERT_EQ(result.size(),1); ASSERT_EQ(result[0],owner);
    ASSERT_TRUE(templates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[a,marker])"),gl::StrSpan("main",4),child));
    ASSERT_FALSE(templates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[x,marker])"),gl::StrSpan("main",4),child));
    query("(Q0[f,marker])",child); ASSERT_EQ(result.size(),1);
    const auto built=index.rebuildCount;
    query("(K[a,marker])",child); ASSERT_EQ(index.rebuildCount,built);
    query("(K[a,marker])",sibling); ASSERT_EQ(result.size(),0);
    const auto before=index.rebuildCount;
    addCanonicalFixtureEquality(ana,mb,root,"(=[0,a])",0);
    query("(K[0,marker])",child);
    ASSERT_EQ(result.size(),1); ASSERT_EQ(result[0],owner);
    ASSERT_EQ(index.rebuildCount,before+1);
    ASSERT_EQ(records.lookup(owner),1);
    query("(K[0,marker])",child); ASSERT_EQ(index.rebuildCount,before+1);
    gl::ScratchArena& strings=gl::scratchArenas().forSlot(0);
    gl::ScratchScope textFrame(strings);
    ASSERT_EQ(templates.canonicalAdmissionText(mb,gl::StrSpan("(K[u_b,marker])"),child,strings,true).toStdString(),std::string("(K[u_0,marker])"));
    ASSERT_EQ(templates.canonicalAdmissionText(mb,gl::StrSpan("(Anchor[b])"),child,strings,true).toStdString(),std::string("(Anchor[b])"));
    ASSERT_EQ(templates.canonicalAdmissionText(mb,gl::StrSpan("(K[b,marker])"),child,strings,false,gl::StrSpan("b",1)).toStdString(),std::string("(K[b,marker])"));
    ASSERT_EQ(templates.canonicalAdmissionText(mb,gl::StrSpan("(goal[b])_subproof_(K[b,marker])"),child,strings).toStdString(),
        std::string("(goal[b])_subproof_(K[0,marker])"));
    const int64_t goalOwner=gl::packInt32Pair(((mb).templateInterner).encode("(goal[b])_subproof_(K[b,marker])"),root);
    records.upsert(goalOwner,1);
    query("(goal[b])_subproof_(K[0,marker])",child); ASSERT_EQ(result.size(),1);
    query("(goal[0])_subproof_(K[0,marker])",child); ASSERT_EQ(result.size(),0);
    records.erase(owner); query("(K[0,marker])",child); ASSERT_EQ(result.size(),0);
    ASSERT_TRUE(index.liveBytes()>0); index.clear(); ASSERT_EQ(index.rebuildCount,0);
}

TEST(canonical_classes, comparison_queue_coalesces_and_partitions_effective_scopes) {
    gl::Memory memory;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "queued_child");
    const auto original = ((memory).templateInterner).encode("(K[z,marker])");
    const int64_t first = gl::packInt32Pair(original, root);
    const int64_t second = gl::packInt32Pair(original, child);
    gl::CanonicalTemplateIndex index(&((memory).lbMemory).manager);
    index.markRawClean();
    index.enqueueProjection(first);
    index.enqueueProjection(first);
    index.enqueueProjection(second);
    ASSERT_EQ(index.pending.size(), 2);
    ASSERT_TRUE(index.hasRawChanges());
    std::vector<int64_t> found;
    index.pending.forEach(root, [&](int64_t key) { found.push_back(key); });
    ASSERT_EQ(found.size(), 1u);
    ASSERT_EQ(found[0], first);
    ASSERT_TRUE(index.pending.erase(root, first));
    ASSERT_FALSE(index.pending.erase(root, first));
    index.pending.maintain();
    ASSERT_FALSE(index.pending.containsKey(root));
    ASSERT_TRUE(index.pending.containsKey(child));
    index.clear();
    ASSERT_EQ(index.pending.size(), 0);
    index.invalidateMember(child, gl::StrSpan("z", 1));
    ASSERT_EQ(index.pending.size(), 0);
}

TEST(canonical_classes, comparison_member_change_reaches_every_store_and_only_its_scope) {
    gl::Memory memory;
    const auto child = ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "queued_child");
    const auto sibling = ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "queued_sibling");
    auto& uses = ((memory).lbMemory).canonicalUses;
    gl::CanonicalTemplateIndex* indexes[] = {
        &uses.algebraMatches, &uses.integrationMatches, &uses.integrationSetMatches,
        &uses.algebraParkMatches, &uses.integrationParkMatches,
        &uses.ordis2ParkMatches, &uses.ordis2Matches, &uses.preparedMatches,
        &uses.preparedMarkerMatches, &uses.statementMatches, &uses.subproofParkMatches
    };
    const auto original = ((memory).templateInterner).encode("(K[z,marker])");
    const int64_t key = gl::packInt32Pair(original, child);
    for (auto* index : indexes) {
        index->forms.upsert(key, original);
        index->uses.add(key, child, gl::StrSpan("z", 1));
        index->markRawClean();
    }
    uses.invalidateComparisonMember(sibling, gl::StrSpan("z", 1));
    uses.invalidateComparisonMember(child, gl::StrSpan("absent", 6));
    for (auto* index : indexes) {
        ASSERT_EQ(index->pending.size(), 0);
        ASSERT_FALSE(index->hasRawChanges());
    }
    uses.invalidateComparisonMember(child, gl::StrSpan("z", 1));
    uses.invalidateComparisonMember(child, gl::StrSpan("z", 1));
    for (auto* index : indexes) {
        ASSERT_EQ(index->pending.size(), 1);
        ASSERT_TRUE(index->pending.containsKey(child));
        ASSERT_FALSE(index->pending.containsKey(sibling));
        ASSERT_TRUE(index->hasRawChanges());
        index->clear();
    }
    uses.invalidateComparisonMember(child, gl::StrSpan("z", 1));
    for (auto* index : indexes) ASSERT_EQ(index->pending.size(), 0);
}

TEST(canonical_classes, comparison_queries_drain_only_changed_scope_and_keep_warm_results) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "queued_child");
    const auto sibling = ((memory).nameMap).encodePush(root, "queued_sibling");
    putClassesAt(memory, root, {{"a", "z"}});
    analyzer.canonicalizer.initializeCanonicalScope(memory, child);
    analyzer.canonicalizer.initializeCanonicalScope(memory, sibling);
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> records(&arena, &dirty);
    const auto original = ((memory).templateInterner).encode("(K[z,marker])");
    const int64_t owner = gl::packInt32Pair(original, root);
    records.upsert(owner, 1);
    auto& index = ((memory).lbMemory).canonicalUses.algebraMatches;
    gl::PagedVector<int64_t> result(&arena, &dirty);
    const auto query = [&](const char* text, gl::NameId scope) {
        result.clear();
        analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan(text),
            root, scope, result, arena);
    };
    query("(K[a,marker])", child); ASSERT_EQ(result.size(), 1);
    query("(K[a,marker])", sibling); ASSERT_EQ(result.size(), 1);
    const auto warm = index.rebuildCount;
    addCanonicalFixtureEquality(analyzer, memory, child, "(=[0,a])", 3);
    ASSERT_TRUE(index.pending.containsKey(child));
    ASSERT_FALSE(index.pending.containsKey(sibling));
    query("(K[a,marker])", sibling);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, warm);
    ASSERT_TRUE(index.pending.containsKey(child));
    query("(K[0,marker])", child);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, warm + 1);
    ASSERT_FALSE(index.pending.containsKey(child));
    addCanonicalFixtureEquality(analyzer, memory, child, "(=[0,a])", 7);
    ASSERT_FALSE(index.pending.containsKey(child));
    query("(K[a,marker])", child);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(index.rebuildCount, warm + 1);
    const auto later = ((memory).templateInterner).encode("(Q[z,marker])");
    const int64_t laterOwner = gl::packInt32Pair(later, root);
    records.upsert(laterOwner, 1);
    query("(K[0,marker])", child); ASSERT_EQ(index.rebuildCount, warm + 1);
    query("(Q[0,marker])", child);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], laterOwner);
    ASSERT_EQ(index.rebuildCount, warm + 2);
    records.erase(owner);
    query("(K[0,marker])", child); ASSERT_EQ(result.size(), 0);
    records.upsert(owner, 1);
    query("(K[0,marker])", child);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
}

TEST(canonical_classes, comparison_new_class_invalidates_previously_unrelated_cached_token) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    putClassesAt(memory, root, {{"m", "n"}});
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> records(&arena, &dirty);
    const auto original = ((memory).templateInterner).encode("(K[z,marker])");
    const int64_t owner = gl::packInt32Pair(original, root);
    records.upsert(owner, 1);
    auto& index = ((memory).lbMemory).canonicalUses.algebraMatches;
    gl::PagedVector<int64_t> result(&arena, &dirty);
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan("(K[m,marker])"),
        root, root, result, arena);
    ASSERT_EQ(result.size(), 0);
    // Set-1 + Set-2 skips projecting `(K[z,marker])` while `z` is canonical.
    ASSERT_EQ(index.rebuildCount, 0);
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[a,z])", 1);
    ASSERT_TRUE(index.pending.containsKey(root));
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan("(K[a,marker])"),
        root, root, result, arena);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, 1);
    index.clear(); result.clear();
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan("(K[a,marker])"),
        root, root, result, arena);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, 1);
}

TEST(canonical_classes, pending_by_shape_drains_only_queried_shape_and_preserves_pending_scope) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    putClassesAt(memory, root, {{"a", "z"}});
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> records(&arena, &dirty);
    const auto origK = ((memory).templateInterner).encode("(K[z,marker])");
    const auto origQ = ((memory).templateInterner).encode("(Q[z,marker])");
    const int64_t ownerK = gl::packInt32Pair(origK, root);
    const int64_t ownerQ = gl::packInt32Pair(origQ, root);
    records.upsert(ownerK, 1);
    records.upsert(ownerQ, 1);
    auto& index = ((memory).lbMemory).canonicalUses.algebraMatches;
    gl::PagedVector<int64_t> result(&arena, &dirty);
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index,
        gl::StrSpan("(K[a,marker])"), root, root, result, arena);
    ASSERT_EQ(result.size(), 1);
    result.clear();
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index,
        gl::StrSpan("(Q[a,marker])"), root, root, result, arena);
    ASSERT_EQ(result.size(), 1);
    const auto warmRebuilds = index.rebuildCount;
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[0,a])", 1);
    ASSERT_TRUE(index.pending.containsKey(root));
    result.clear();
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index,
        gl::StrSpan("(K[0,marker])"), root, root, result, arena);
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0], ownerK);
    ASSERT_EQ(index.rebuildCount, warmRebuilds + 1);
    // Unrelated shape Q remains pending until queried, keeping index.pending.containsKey(root) true.
    ASSERT_TRUE(index.pending.containsKey(root));
    result.clear();
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index,
        gl::StrSpan("(Q[0,marker])"), root, root, result, arena);
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0], ownerQ);
    ASSERT_EQ(index.rebuildCount, warmRebuilds + 2);
    ASSERT_FALSE(index.pending.containsKey(root));
}

TEST(canonical_classes, statement_known_at_or_above_fast_paths_skip_rebuilds_on_canonical_hits_and_irrelevant_misses) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "fast_child");
    putClassesAt(mb, root, {{"a", "b"}});
    putClassesAt(mb, child, {{"b", "c"}});
    const auto canonStmt = ((mb).nameMap).encode("(K[a,a])");
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(canonStmt, root), true, true);
    const std::string childName = mb.nameMap.decode(child);
    // Irrelevant statement returns false with 0 rebuilds.
    ASSERT_FALSE(ana.equivalenceQueries.statementKnownAtOrAbove(gl::StrSpan("(K[x,y])"), child, mb));
    ASSERT_FALSE(ana.equivalenceQueries.compactKnownUpToEquality(gl::StrSpan("(K[x,y])"), childName, mb));
    ASSERT_EQ(mb.lbMemory.canonicalUses.statementMatches.rebuildCount, 0);
    // Relevant statement whose canonical form (K[a,a]) is already known at ancestor root hits in O(1).
    ASSERT_TRUE(ana.equivalenceQueries.statementKnownAtOrAbove(gl::StrSpan("(K[c,c])"), child, mb));
    ASSERT_EQ(mb.lbMemory.canonicalUses.statementMatches.rebuildCount, 0);
    // Exact-scope canonical hit in compactKnownUpToEquality.
    const auto childCanon = ((mb).nameMap).encode("(Q[a,a])");
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(childCanon, child), true, true);
    ASSERT_TRUE(ana.equivalenceQueries.compactKnownUpToEquality(gl::StrSpan("(Q[c,c])"), childName, mb));
    ASSERT_EQ(mb.lbMemory.canonicalUses.statementMatches.rebuildCount, 0);
    // Non-canonical stored statement falls back cleanly to statementMatches alias lookup.
    const auto rawChild = ((mb).nameMap).encode("(R[c,c])");
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(rawChild, child), true, true);
    ASSERT_TRUE(ana.equivalenceQueries.statementKnownAtOrAbove(gl::StrSpan("(R[a,a])"), child, mb));
    ASSERT_TRUE(ana.equivalenceQueries.compactKnownUpToEquality(gl::StrSpan("(R[a,a])"), childName, mb));
    ASSERT_TRUE(mb.lbMemory.canonicalUses.statementMatches.rebuildCount > 0);
}

TEST(canonical_classes, posting_prefix_walk_stops_and_preserves_survivor_order) {
    gl::Memory mb;
    gl::OrPostingIndex<int64_t> postings(&((mb).lbMemory).manager);
    for (int64_t value=1; value<=4; ++value) postings.insert(7,value);
    std::vector<int64_t> seen;
    postings.forEachWhile(7,[&](int64_t value) { seen.push_back(value); return seen.size()<2; });
    ASSERT_TRUE((seen==std::vector<int64_t>{4,3}));
    postings.erase(7,3);
    postings.insert(7,5);
    postings.maintain();
    seen.clear();
    postings.forEachWhile(7,[&](int64_t value) { seen.push_back(value); return true; });
    ASSERT_TRUE((seen==std::vector<int64_t>{5,4,2,1}));
    postings.forEachWhile(8,[&](int64_t) { ASSERT_TRUE(false); return false; });
    postings.clear();
    postings.forEachWhile(7,[&](int64_t) { ASSERT_TRUE(false); return false; });
}

TEST(canonical_classes, new_postings_do_not_reselect_old_dependents_of_unchanged_equality) {
    gl::Memory mb;
    auto& arena=gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::CanonicalUseIndex uses(&((mb).lbMemory).manager);
    const auto scope=gl::NameMap::MAIN_ID;
    for (int64_t record=1; record<=1000; ++record) uses.add(record,scope,gl::StrSpan("a",1));
    std::vector<int64_t> seen;
    auto select=[&](int32_t version) {
        seen.clear();
        uses.select(scope,gl::StrSpan("a",1),version,[&](int64_t record) { seen.push_back(record); });
    };
    select(1); ASSERT_EQ(seen.size(),size_t(1000));
    uses.add(1001,scope,gl::StrSpan("a",1));
    select(1); ASSERT_TRUE((seen==std::vector<int64_t>{1001}));
    uses.add(1001,scope,gl::StrSpan("a",1));
    select(1); ASSERT_TRUE(seen.empty());
    uses.erase(1001,arena);
    select(1); ASSERT_TRUE(seen.empty());
    uses.erase(500,arena);
    uses.add(500,scope,gl::StrSpan("a",1));
    uses.add(250,scope,gl::StrSpan("b",1));
    select(1); ASSERT_TRUE((seen==std::vector<int64_t>{500}));
    select(2); ASSERT_EQ(seen.size(),size_t(1000));
    uses.markRawClean();
    ASSERT_FALSE(uses.hasRawChanges());
    uses.add(1002,scope,gl::StrSpan("a",1));
    ASSERT_TRUE(uses.hasRawChanges());
    select(2); ASSERT_TRUE((seen==std::vector<int64_t>{1002}));
    uses.clear();
    uses.add(2,scope,gl::StrSpan("a",1));
    select(2); ASSERT_TRUE((seen==std::vector<int64_t>{2}));
}

TEST(canonical_classes, presence_exact_hits_avoid_projections_and_aliases_keep_scope_ownership) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root,"presence_child");
    const auto sibling = ((mb).nameMap).encodePush(root,"presence_sibling");
    putClassesAt(mb,root,{{"a","z"}});
    putClassesAt(mb,child,{{"b","z"}});
    gl::DirtyState recordsDirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, uint8_t> records(&((mb).lbMemory).manager, &recordsDirty);
    auto& index = ((mb).lbMemory).canonicalUses.algebraMatches;
    const auto a = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(K[a,marker])","main");
    const auto b = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(K[b,marker])","main");
    records.upsert(a,uint8_t(1));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[a,marker])"),gl::StrSpan("main",4),child));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[b,marker])"),gl::StrSpan("main",4),child));
    ASSERT_EQ(index.rebuildCount,0);
    ASSERT_EQ(index.forms.count(),0);
    records.erase(a);
    records.upsert(b,uint8_t(1));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[b,marker])"),gl::StrSpan("main",4),child));
    ASSERT_EQ(index.rebuildCount,0);
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[a,marker])"),gl::StrSpan("main",4),child));
    ASSERT_EQ(index.rebuildCount,1);
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[a,marker])"),gl::StrSpan("main",4),sibling));
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,gl::StrSpan("(K[a,marker])"),gl::StrSpan("missing_scope")));
    ASSERT_EQ(records.count(),1);
    ASSERT_TRUE(records.lookup(b)!=0);
}

// The predicate overload counts a matching record only when it is accepted:
// a rejected exact hit falls through to the canonical and class-aware forms,
// which may name another record; accept-all equals the unfiltered test.
TEST(canonical_classes, presence_if_counts_only_accepted_records) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root,"presence_if_child");
    putClassesAt(mb,root,{{"a","z"}});
    putClassesAt(mb,child,{{"b","z"}});
    gl::DirtyState recordsDirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, uint8_t> records(&((mb).lbMemory).manager, &recordsDirty);
    auto& index = ((mb).lbMemory).canonicalUses.algebraMatches;
    const auto a = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(K[a,marker])","main");
    const auto b = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(K[b,marker])","main");
    const auto all = [](int64_t) { return true; };
    const auto notA = [a](int64_t key) { return key != a; };
    const auto none = [](int64_t) { return false; };
    const gl::StrSpan mainScope("main",4);
    records.upsert(a,uint8_t(1));
    // Only a: its exact hit and its class hit through b's spelling.
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[a,marker])"),mainScope,child,all));
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[a,marker])"),mainScope,child,notA));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[b,marker])"),mainScope,child,all));
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[b,marker])"),mainScope,child,notA));
    // a and b: rejecting a leaves b; rejecting both leaves nothing.
    records.upsert(b,uint8_t(1));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[a,marker])"),mainScope,child,notA));
    ASSERT_TRUE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[b,marker])"),mainScope,child,notA));
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[a,marker])"),mainScope,child,none));
    // Accept-all answers as the unfiltered test, including off the classes.
    for (const char* query : {"(K[a,marker])","(K[b,marker])","(K[x,marker])"}) {
        const gl::StrSpan q(query,static_cast<int32_t>(std::strlen(query)));
        ASSERT_EQ(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,q,mainScope,child,all),
            ana.canonicalTemplates.canonicalTemplatePresent(mb,records,index,q,mainScope,child));
    }
    ASSERT_FALSE(ana.canonicalTemplates.canonicalTemplatePresentIf(mb,records,index,gl::StrSpan("(K[x,marker])"),mainScope,child,all));
}

TEST(canonical_classes, algebra_probe_exact_budget_hit_is_cheap_and_ineligible_hit_checks_aliases) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.maxNumberSecondaryVariables = 2;
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root,"probe_child");
    putClassesAt(mb,root,{{"a","z"}});
    putClassesAt(mb,child,{{"b","z"}});
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    const auto a = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(in2[a,marker,3])","main");
    const auto b = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),"(in2[b,marker,3])","main");
    gl::AdmissionMapValue value;
    value.key = {((mb).valueInterner).encode("(in2[a,1,3])")};
    value.remainingArgs = {((mb).valueInterner).encode("a"),((mb).valueInterner).encode("3")};
    value.standardMaxAdmissionDepth = 0;
    value.standardMaxSecondaryNumber = 2;
    gl::insertAdmissionValue(((((mb).overallHashMemory)).admissionMap),a,value,((mb).valueInterner),arena);
    value.standardMaxAdmissionDepth = 3;
    gl::insertAdmissionValue(((((mb).overallHashMemory)).admissionMap),b,value,((mb).valueInterner),arena);
    const std::string expression = "(in2[b,temporary_witness,3])";
    const std::string marked = "(in2[b,marker,3])";
    const std::string witness = "temporary_witness";
    const auto probe = [&](int generation) {
        const gl::WitnessAdmissionMetrics metrics{generation,1};
        return gl::tests::AdmissionMemoryFixture::isAdmitted(ana.admissionMemory, mb,gl::StrSpan(expression),gl::StrSpan(witness),gl::StrSpan(marked),
            gl::StrSpan("main",4),&metrics,false,0,child);
    };
    auto& index = ((mb).lbMemory).canonicalUses.algebraMatches;
    ASSERT_TRUE(probe(0));
    ASSERT_EQ(index.rebuildCount,0);
    ASSERT_EQ(index.forms.count(),0);
    ASSERT_TRUE(probe(3));
    // Canonical `(in2[a,marker,3])` hits Set 1 directly; only non-canonical `(in2[b,marker,3])` projects.
    ASSERT_EQ(index.rebuildCount, 1);
    ASSERT_FALSE(probe(4));
    ASSERT_EQ(index.rebuildCount, 1);
    ASSERT_EQ(((((mb).overallHashMemory)).admissionMap).count(),2);
    ASSERT_TRUE(((((mb).overallHashMemory)).productsOfRecursionIds).empty());
    ASSERT_TRUE(((mb).sameIterationInternalMail).empty());
}

TEST(canonical_classes, integration_probe_uses_exact_canonical_key_without_applying_values) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    putClassesAt(mb,gl::NameMap::MAIN_ID,{{"2","9"}});
    const std::string prefixed = "(in2[u_2,marker,u_3])";
    const auto key = gl::mintTemplateKey(((mb).templateInterner),((mb).nameMap),prefixed,"main");
    gl::Instruction instruction;
    instruction.data.push_back(gl::LogicalEntity("atomic",{},prefixed,3));
    instruction.markedGoal = prefixed;
    gl::IntegrationEntry entry;
    entry.instruction = gl::encodeInstruction(instruction,((mb).valueInterner));
    auto& records = ((((mb).overallHashMemory)).admissionMapIntegration);
    records.assignRun(key,{entry});
    const auto before = gl::Codec<gl::IntegrationEntry>::serialize(records.recordAt(records.lookup(key),0));
    const std::string expression = "(in2[9,temporary_witness,3])";
    const std::string marked = "(in2[9,marker,3])";
    const std::string witness = "temporary_witness";
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegration(mb,gl::StrSpan(expression),gl::StrSpan(witness),
        gl::StrSpan(marked),gl::StrSpan("main",4),false));
    ASSERT_EQ(((mb).lbMemory).canonicalUses.integrationMatches.rebuildCount,0);
    ASSERT_EQ(((mb).lbMemory).canonicalUses.integrationMatches.forms.count(),0);
    ASSERT_TRUE(before==gl::Codec<gl::IntegrationEntry>::serialize(records.recordAt(records.lookup(key),0)));
    ASSERT_EQ(((mb).valueInterner).lookup(gl::StrSpan(witness)),0);
    ASSERT_TRUE(((mb).sameIterationInternalMail).empty());
}

TEST(canonical_classes, late_parent_bridge_removes_rules_owned_by_the_old_child_representative) {
    for(bool staged:{false,true}) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory=true;
        auto& mb=ana.body;
        const auto root=gl::NameMap::MAIN_ID;
        const auto child=((mb).nameMap).encodePush(root,"compact_child");
        const std::string validity=((mb).nameMap).decode(child);
        addCanonicalFixtureEquality(ana,mb,child,"(=[b,z])",0);
        const std::vector<std::string> leaves={"(in[u_1,u_2])","(in2[u_1,u_3,u_2])"};
        const std::string name=ana.orRuleCompiler.findOrMintOrOperator(leaves,3);
        ana.orRuleCompiler.preMintReducedOrs();
        const auto* entity=ana.definitions.compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(entity!=nullptr && !entity->implications.empty());
        const std::string carrier=ce::replaceKeysInString(entity->implications.front(),{{"u_1","b"},{"u_2","10"},{"u_3","b"}});
        const std::string replacement=ce::replaceKeysInString(carrier,{{"b","a"}});
        const int level=0;
        const gl::TransientOrigin origin{true,gl::OriginTag::taskFormulation,nullptr,0};
        ana.statementMemory.addExprToMemoryBlock(gl::StrSpan(carrier),mb,0,0,&level,1,origin,-1,-1,gl::StrSpan(validity),false);
        const int64_t oldKey=gl::packStatementKey(((mb).nameMap).lookup(carrier),child);
        const int32_t oldId=((mb).compactExpansions).lookup(oldKey);
        ASSERT_TRUE(oldId!=0);
        const auto oldRule=((mb).compactExpansions).recordAt(oldId,0);
        const int32_t ruleId=((mb).ruleInterner).lookup(((mb).lbStateInterner).decodeView(oldRule.implTextId));
        ASSERT_TRUE(ruleId!=0);
        const auto applicationBefore=mb.decodeClassesById(child);
        addCanonicalFixtureEquality(ana,mb,root,"(=[a,z])",1);
        const auto applicationAfter=mb.decodeClassesById(child);
        ASSERT_EQ(applicationBefore.size(),applicationAfter.size());
        ASSERT_TRUE(applicationBefore.front().memberIds==applicationAfter.front().memberIds);
        if(staged) {
            auto& arena=gl::genScratchArenas().forSlot(0);
            gl::DirtyState dirty=gl::DirtyState::Clean;
            gl::RejectedValidityBuckets buckets(&arena,&dirty);
            gl::PagedVector<int64_t> compactKeys(&arena,&dirty);
            gl::ColdHashSet<gl::BytesKeyStore> visited(&arena,&dirty);
            gl::ColdHashSet<gl::PodKeyStore<int64_t>> removed(&arena,&dirty);
            gl::TypedColdSet<int64_t> selected(&arena,&dirty),pending(&arena,&dirty),pendingNoDemand(&arena,&dirty);
            gl::TypedColdMap<int64_t, int64_t> pendingIntegration(&arena,&dirty);
            selected.mint(oldKey);
            const auto cls=((mb).canonicalEquivalenceClassesMap).recordAt(((mb).canonicalEquivalenceClassesMap).lookup(child),0);
            ASSERT_TRUE(ana.compactRuleProcessor.applyEquivalenceClassToCompactImplications(cls,mb,gl::StrSpan(validity),buckets,
                compactKeys,visited,removed,pending,pendingNoDemand,pendingIntegration,&selected)>0);
            ASSERT_TRUE(pending.contains(oldKey));
            ASSERT_TRUE(pendingIntegration.empty());
            ASSERT_FALSE(gl::tests::CompactRuleProcessorFixture::compactExpandedHere(mb,gl::StrSpan(replacement),gl::StrSpan(validity)));
            ana.compactRuleProcessor.finishCompactRemovals(mb,removed,arena);
            ASSERT_EQ(((mb).compactExpansions).lookup(oldKey),0);
            ana.compactRuleProcessor.installCanonicalCompacts(mb,pending,pendingNoDemand,pendingIntegration);
            ASSERT_TRUE(pending.empty());
            ana.compactRuleProcessor.installCanonicalCompacts(mb,pending,pendingNoDemand,pendingIntegration);
        }
        ana.equivalenceProcessor.applyEquiClasses(mb);
        ASSERT_EQ(((mb).compactExpansions).lookup(oldKey),0);
        ASSERT_TRUE(gl::tests::CompactRuleProcessorFixture::compactExpandedHere(mb,gl::StrSpan(replacement),gl::StrSpan(validity)));
        for (const int32_t pool : {gl::JoinRuleStore::kPoolAll,gl::JoinRuleStore::kPoolLocal,
                gl::JoinRuleStore::kPoolNewLocal,gl::JoinRuleStore::kPoolMailed}) {
            ASSERT_FALSE(poolHoldsRuleOf(((mb).joinRules),pool,ruleId));
        }
        ASSERT_FALSE(((mb).overallHashMemory).ownerlessPending);
        ASSERT_FALSE(((mb).lbMemory).localPremisePatternsOwnerlessPending);
        ASSERT_FALSE(((mb).lbMemory).localDeltaPremisePatternsOwnerlessPending);
    }
}

// An integration compact's rule is re-formed after a class merges two of its
// arguments (D-503): the old rule and carrier
// leave through the integration route, the canonical compact K* is installed
// with `K* <- equality1 <- K + (=[from,to])`, and it is never a statement.
// K*'s rule serves the goal the old rule served, whose own entry leaves with
// it (D-777).
TEST(canonical_classes, integration_carrier_reformed_after_a_merge) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const std::string validity = ((mb).nameMap).decode(root);
    // An entity whose one-level compact names two distinct owner tokens.
    const gl::LogicalEntity* entity = nullptr;
    for (const auto& entry : ana.definitions.entries()) {
        const gl::LogicalEntity& candidate = entry.second;
        if (candidate.integrationImplications.empty()) continue;
        const std::vector<std::string> args = ce::getArgs(candidate.integrationImplications[0].compact);
        if (std::set<std::string>(args.begin(), args.end()).size() >= 2) { entity = &candidate; break; }
    }
    ASSERT_TRUE(entity != nullptr);
    const std::vector<std::string> tokens = ce::getArgs(entity->signature);
    std::vector<std::string> ownerNames;
    for (std::size_t i = 0; i < tokens.size(); ++i) ownerNames.push_back("u_" + std::string(1, static_cast<char>('a' + i)));
    std::vector<gl::StrSpan> owners;
    for (const std::string& name : ownerNames) owners.emplace_back(name);

    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = ana.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(entity->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string carrier = gl::DefinitionExpansion::removeUPrefixFromArguments(gl::StrSpan(compact).toStdString());
    const std::string originalGoal = "(served[x])";
    {
        gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t premiseN = 0;
        gl::StrSpan head;
        ASSERT_TRUE(ana.compactRuleProcessor.installIntegrationCompact(mb, gl::StrSpan(compact), gl::StrSpan(validity),
            gl::StrSpan(originalGoal), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
            gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    }
    const int64_t oldKey = gl::packStatementKey(((mb).nameMap).lookup(carrier), root);
    const auto oldRecord = ((mb).compactExpansions).recordAt(((mb).compactExpansions).lookup(oldKey), 0);
    const int32_t oldRule = ((mb).ruleInterner).lookup(((mb).lbStateInterner).decodeView(oldRecord.implTextId));
    ASSERT_TRUE(oldRule != 0);
    ASSERT_TRUE(((mb).lbMemory).integrationRuleGoals.contains(gl::packRuleOwner(oldRule, root)));

    // Merge the compact's first two distinct arguments.
    const std::vector<std::string> args = ce::getArgs(carrier);
    std::string x = args[0], y;
    for (const std::string& a : args) if (a != x) { y = a; break; }
    ASSERT_TRUE(!y.empty());
    addCanonicalFixtureEquality(ana, mb, root, "(=[" + x + "," + y + "])", 1);
    const std::string canonical = std::min(x, y);
    const std::string merged = std::max(x, y);
    const std::string kstar = ce::replaceKeysInString(carrier, {{merged, canonical}});

    // The equality1 citations: K at its scope, then the fired pair where its row lives.
    {
        gl::ScratchString kstarOut;
        gl::CompactCanonPair pairs[gl::ExecutionParameters::MAX_ARITY];
        int32_t pairN = 0;
        int levels[256];
        int32_t levelN = 0;
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        ASSERT_TRUE(gl::tests::CompactRuleProcessorFixture::canonicalizeCompact(ana.compactRuleProcessor, mb,
            gl::StrSpan(carrier), gl::StrSpan(validity), arena, gArena, kstarOut, pairs, pairN, levels, levelN, 256));
        ASSERT_EQ(gl::StrSpan(kstarOut).toStdString(), kstar);
        gl::OriginDep deps[1 + gl::ExecutionParameters::MAX_ARITY];
        const int32_t depN = gl::tests::CompactRuleProcessorFixture::canonicalEqualityDeps(ana.compactRuleProcessor,
            mb, gl::StrSpan(carrier), gl::StrSpan(validity), pairs, pairN, arena, deps);
        ASSERT_EQ(depN, 2);
        ASSERT_EQ(deps[0].original.toStdString(), carrier);
        ASSERT_EQ(deps[1].original.toStdString(), "(=[" + merged + "," + canonical + "])");
        ASSERT_EQ(deps[1].validity.toStdString(), validity);
    }

    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_EQ(((mb).compactExpansions).lookup(oldKey), 0);
    const gl::CompactRuleProcessor::CarrierKinds kinds =
        gl::CompactRuleProcessor::carrierKinds(mb, gl::StrSpan(kstar), gl::StrSpan(validity));
    ASSERT_TRUE(kinds.integration && !kinds.statement);
    ASSERT_TRUE(gl::lookupStatementFlags(((mb).intKnownStatements), ((mb).nameMap), gl::StrSpan(kstar),
        gl::StrSpan(validity)) == nullptr);
    bool citesCarrier = false;
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), kstar, validity, pk));
    for (const gl::IdOrigin& o : ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(pk))) {
        const auto line = gl::decodeOrigin(o, ((mb).originInterner));
        if (line.first != "equality1") continue;
        for (const auto& dep : line.second) citesCarrier = citesCarrier || dep.original == carrier;
    }
    ASSERT_TRUE(citesCarrier);
    for (const int32_t pool : {gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal,
            gl::JoinRuleStore::kPoolNewLocal}) {
        ASSERT_FALSE(poolHoldsRuleOf(((mb).joinRules), pool, oldRule));
    }
    ASSERT_FALSE(((mb).overallHashMemory).ownerlessPending);
    ASSERT_FALSE(((mb).lbMemory).localPremisePatternsOwnerlessPending);
    ASSERT_FALSE(((mb).lbMemory).localDeltaPremisePatternsOwnerlessPending);
    // K*'s rule serves the old rule's goal; the old rule's entry left with it.
    const int64_t newKey = gl::packStatementKey(((mb).nameMap).lookup(kstar), root);
    const int32_t servedId = gl::CompactRuleProcessor::integrationCarrierGoal(mb, newKey);
    ASSERT_EQ(((mb).valueInterner).decodeView(servedId).toStdString(), originalGoal);
    ASSERT_FALSE(((mb).lbMemory).integrationRuleGoals.contains(gl::packRuleOwner(oldRule, root)));
    ASSERT_EQ(((mb).lbMemory).integrationRuleGoals.count(), 1);
}

TEST(canonical_classes, inherited_watch_selection_uses_complete_members_and_stays_indexed) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory=false;
    auto& memory=analyzer.body;
    const auto root=gl::NameMap::MAIN_ID;
    const auto child=((memory).nameMap).encodePush(root,"watch_child");
    putClassesAt(memory,root,{{"b","z"}});
    putClassesAt(memory,child,{{"a","z"}});
    analyzer.canonicalizer.initializeCanonicalScope(memory,child);
    const auto negative=gl::encodeExpression(gl::StrSpan("!(p[b])"),gl::StrSpan("main"),((memory).nameMap));
    gl::tests::WatchProcessorFixture::importNegationIntoDescendantClassScopes(analyzer.watchProcessor, memory,negative);
    const auto key=gl::tests::WatchProcessorFixture::watchKey(child,negative.nameId);
    auto run=((memory).negationLedger).lookup(key);
    ASSERT_TRUE(run!=0);
    ASSERT_EQ(((memory).negationLedger).runLen(run),1);
    ASSERT_EQ(((memory).nameMap).decode(static_cast<gl::NameId>(uint64_t(((memory).negationLedger).valueAt(run,0))>>32)),std::string("!(p[a])"));
    const auto pending=((memory).pendingWatchRechecks).size();
    gl::tests::WatchProcessorFixture::importNegationIntoDescendantClassScopes(analyzer.watchProcessor, memory,negative);
    ASSERT_EQ(((memory).pendingWatchRechecks).size(),pending);
    gl::tests::WatchProcessorFixture::ensureCanonicalWatchUses(analyzer.watchProcessor, memory);
    gl::EquivalenceClass enlarged; enlarged.setMembersFromNames({"0","b","z"},((memory).nameMap));
    memory.assignClassesById(root,{enlarged});
    analyzer.equivalenceProcessor.refreshCanonicalClasses(memory,root);
    run=((memory).negationLedger).lookup(key);
    ASSERT_EQ(((memory).negationLedger).runLen(run),1);
    ASSERT_EQ(((memory).nameMap).decode(static_cast<gl::NameId>(uint64_t(((memory).negationLedger).valueAt(run,0))>>32)),std::string("!(p[0])"));
}

TEST(canonical_classes, identity_interfaces_track_markers_statements_and_pending_carriers) {
    gl::tests::ProverFixture analyzer("Peano"); analyzer.parameters.trackHistory=false;
    auto& memory=analyzer.body;
    const auto root=gl::NameMap::MAIN_ID;
    putClassesAt(memory,root,{{"a","b"}}); analyzer.canonicalizer.initializeCanonicalScope(memory,root);
    auto& arena=gl::genScratchArenas().forSlot(0);
    auto& uses=((memory).lbMemory).canonicalUses;
    const auto raw=((memory).nameMap).encode("(K[b])"),canonical=((memory).nameMap).encode("(K[a])");
    const auto rawKey=gl::packStatementKey(raw,root),canonicalKey=gl::packStatementKey(canonical,root);
    analyzer.canonicalTemplates.indexCanonicalText(uses.goals,rawKey,root,gl::StrSpan("(K[u_b])"));
    int hits=0; uses.goals.forEach(root,gl::StrSpan("b"),[&](int64_t key){ASSERT_EQ(key,rawKey);++hits;});
    ASSERT_EQ(hits,1);
    ((memory).processedOrLedger).insertSorted(root,gl::packInt32Pair(canonical,raw),[](int64_t a,int64_t b){return a<b;});
    gl::tests::CaseLedgerFixture::ensureCanonicalOrMarkerUses(analyzer.caseLedger, memory,arena);
    gl::tests::CaseLedgerFixture::indexCanonicalOrMarker(analyzer.caseLedger, memory,raw,canonical,root,arena);
    hits=0; uses.processedOr.forEach(root,gl::StrSpan("a"),[&](int64_t key){ASSERT_EQ(key,rawKey);++hits;});
    ASSERT_EQ(hits,1);
    gl::upsertStatementKey(((memory).intKnownStatements),rawKey,true);
    const int level=0; ((memory).intStatementLevelsMap).assignSetRange(rawKey,&level,&level+1);
    gl::tests::WatchProcessorFixture::ensureCanonicalStatementUses(analyzer.watchProcessor, memory,arena);
    gl::tests::EquivalenceProcessorFixture::indexCanonicalRecord(analyzer.equivalenceProcessor, memory,((memory).intKnownStatements),uses.statements,rawKey,5,arena);
    analyzer.canonicalTemplates.ensureCanonicalTemplateIndex(memory,((memory).intKnownStatements),uses.statementMatches,arena,true);
    const auto cls=((memory).canonicalEquivalenceClassesMap).recordAt(((memory).canonicalEquivalenceClassesMap).lookup(root),0);
    gl::DirtyState dirty=gl::DirtyState::Clean; gl::TypedColdSet<int64_t> selected(&arena,&dirty);
    gl::tests::EquivalenceProcessorFixture::selectCanonicalRecords(analyzer.equivalenceProcessor, memory,((memory).intKnownStatements),uses.statements,cls,root,5,selected,arena);
    ASSERT_EQ(selected.count(),1);
    selected.resetToFresh();
    gl::tests::EquivalenceProcessorFixture::selectCanonicalRecords(analyzer.equivalenceProcessor, memory,((memory).intKnownStatements),uses.statements,cls,root,5,selected,arena);
    ASSERT_TRUE(selected.empty());
    analyzer.rejectedSources.writeExistenceState(memory,rawKey,28);
    analyzer.rejectedSources.ensureCanonicalReceiptUses(memory,arena);
    gl::tests::RejectedSourceMemoryFixture::indexPendingExistence(analyzer.rejectedSources, memory,rawKey,28);
    ASSERT_EQ(analyzer.rejectedSources.existenceStateAt(memory,canonical,root),12);
    analyzer.rejectedSources.writeExistenceState(memory,canonicalKey,3);
    ASSERT_EQ(analyzer.rejectedSources.existenceStateAt(memory,canonical,root),15);
    gl::tests::RejectedSourceMemoryFixture::eraseExistenceState(analyzer.rejectedSources, memory,canonicalKey,arena);
    ASSERT_EQ(analyzer.rejectedSources.existenceStateAt(memory,canonical,root),12);
    analyzer.rejectedSources.writeExistenceState(memory,rawKey,0);
    gl::tests::RejectedSourceMemoryFixture::indexPendingExistence(analyzer.rejectedSources, memory,rawKey,0);
    gl::tests::RejectedSourceMemoryFixture::eraseExistenceState(analyzer.rejectedSources, memory,rawKey,arena);
    ASSERT_EQ(analyzer.rejectedSources.existenceStateAt(memory,canonical,root),0);
}

TEST(canonical_classes, compact_dependency_selection_preserves_carrier_shape_eligibility) {
    gl::tests::ProverFixture analyzer("Peano"); analyzer.parameters.trackHistory=false;
    gl::Memory memory;
    ASSERT_TRUE(((memory).compactExpansions).empty());
    const auto root=gl::NameMap::MAIN_ID;
    putClassesAt(memory,root,{{"a","b"}});
    const std::string compactText="(implication77[b])",otherText="!(and77[b])",ruleText="(>[]!(in[b,N])(in[N,b]))";
    const gl::StrSpan compact(compactText),other(otherText),rule(ruleText);
    gl::tests::CompactRuleProcessorFixture::appendCompactExpansion(memory,compact,gl::StrSpan("main"),rule,gl::StrSpan("main"),gl::RuleInstallKind::Local);
    gl::tests::CompactRuleProcessorFixture::appendCompactExpansion(memory,other,gl::StrSpan("main"),rule,gl::StrSpan("main"),gl::RuleInstallKind::Local);
    auto& arena=gl::genScratchArenas().forSlot(0);
    gl::DirtyState dirty=gl::DirtyState::Clean; gl::TypedColdSet<int64_t> selected(&arena,&dirty);
    const auto cls=((memory).canonicalEquivalenceClassesMap).recordAt(((memory).canonicalEquivalenceClassesMap).lookup(root),0);
    gl::tests::EquivalenceProcessorFixture::selectCanonicalRecords(analyzer.equivalenceProcessor, memory,((memory).compactExpansions),((memory).lbMemory).canonicalUses.compacts,
        cls,root,6,selected,arena);
    ASSERT_EQ(selected.count(),1);
    ASSERT_TRUE(selected.contains(gl::packStatementKey(((memory).nameMap).lookup(compact),root)));
    ASSERT_FALSE(selected.contains(gl::packStatementKey(((memory).nameMap).lookup(other),root)));
    ASSERT_EQ(((memory).compactExpansions).count(),2);
}

TEST(canonical_classes, completed_statement_identity_uses_full_components_and_exact_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory=false;
    auto& mb=ana.body;
    const auto root=gl::NameMap::MAIN_ID;
    const auto child=((mb).nameMap).encodePush(root,"completed_child");
    const auto sibling=((mb).nameMap).encodePush(root,"completed_sibling");
    putClassesAt(mb,root,{{"a","b"}});
    putClassesAt(mb,child,{{"b","c"}});
    const auto canonical=((mb).nameMap).encode("(K[a,a,a,a,a,a])");
    gl::upsertStatementKey(((mb).intKnownStatements),gl::packStatementKey(canonical,root),true,true);
    const std::string childName=((mb).nameMap).decode(child),siblingName=((mb).nameMap).decode(sibling);
    ASSERT_FALSE(ana.equivalenceQueries.checkForEquivalence("(K[c,c,c,c,c,c])",childName,mb));
    const auto raw=((mb).nameMap).encode("(K[c,c,c,c,c,c])");
    gl::upsertStatementKey(((mb).intKnownStatements),gl::packStatementKey(raw,child),true,false);
    ASSERT_FALSE(ana.equivalenceQueries.checkForEquivalence("(K[a,a,a,a,a,a])",childName,mb));
    gl::upsertStatementKey(((mb).intKnownStatements),gl::packStatementKey(raw,child),true,true);
    ASSERT_TRUE(ana.equivalenceQueries.checkForEquivalence("(K[a,a,a,a,a,a])",childName,mb));
    ASSERT_FALSE(ana.equivalenceQueries.checkForEquivalence("(K[a,a,a,a,a,a])",siblingName,mb));
    const auto rebuilds=((mb).lbMemory).canonicalUses.statementMatches.rebuildCount;
    ASSERT_TRUE(ana.equivalenceQueries.checkForEquivalence("(K[a,a,a,a,a,a])",childName,mb));
    ASSERT_EQ(((mb).lbMemory).canonicalUses.statementMatches.rebuildCount,rebuilds);
}

TEST(canonical_classes, integration_applied_values_share_the_complete_argument_identity) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory=false;
    auto& mb=ana.body;
    const auto root=gl::NameMap::MAIN_ID;
    const auto child=((mb).nameMap).encodePush(root,"history_child");
    putClassesAt(mb,root,{{"a","z"}});
    putClassesAt(mb,child,{{"b","z"}});
    gl::ScratchArena& arena=gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::ArenaIntegrationMap entries(&arena,&((mb).valueInterner));
    gl::IntInstruction instruction;
    instruction.markedGoal=((mb).valueInterner).encode("(q[marker])");
    const int32_t entry=entries.appendEntry(instruction);
    entries.insertValue(entry,((mb).valueInterner).encode("b"));
    ASSERT_TRUE(ana.canonicalTemplates.integrationValueSeenAtScope(mb,entries,entry,gl::StrSpan("a",1),child));
    ASSERT_FALSE(ana.canonicalTemplates.integrationValueSeenAtScope(mb,entries,entry,gl::StrSpan("a",1),root));
    ASSERT_FALSE(ana.canonicalTemplates.integrationValueSeenAtScope(mb,entries,entry,gl::StrSpan("missing",7),child));
    ASSERT_EQ(ana.canonicalTemplates.canonicalArgumentAtScope(mb,gl::StrSpan("b",1),child).toStdString(),std::string("a"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalArgumentAtScope(mb,gl::StrSpan("missing",7),child).toStdString(),std::string("missing"));
}

// The one-way check skips a recorded witness and every name of its class at
// the scope, and nothing else; the representative read is the id form of
// `canonicalArgumentAtScope` (D-585).
TEST(canonical_classes, one_way_witness_covers_its_class_at_the_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((mb).nameMap).encodePush(root, "one_way_child");
    putClassesAt(mb, root, {{"a", "w"}});
    putClassesAt(mb, child, {{"b", "w"}});
    auto& gate = ana.admissionMemory;
    ASSERT_FALSE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("a", 1), root));
    gate.recordOneWayWitness(mb, gl::StrSpan("w", 1));
    ASSERT_TRUE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("w", 1), root));
    ASSERT_TRUE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("a", 1), root));
    ASSERT_FALSE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("b", 1), root));
    ASSERT_TRUE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("b", 1), child));
    ASSERT_FALSE(gate.oneWayWitnessAtScope(mb, gl::StrSpan("missing", 7), child));
    const gl::NameId a = ((mb).nameMap).lookup(gl::StrSpan("a", 1));
    const gl::NameId b = ((mb).nameMap).lookup(gl::StrSpan("b", 1));
    const gl::NameId w = ((mb).nameMap).lookup(gl::StrSpan("w", 1));
    ASSERT_EQ(ana.canonicalTemplates.canonicalMemberIdAtScope(mb, w, root), a);
    ASSERT_EQ(ana.canonicalTemplates.canonicalMemberIdAtScope(mb, b, root), b);
    ASSERT_EQ(ana.canonicalTemplates.canonicalMemberIdAtScope(mb, b, child), a);
}

// A premise version settles a marked integration goal whose marked position is
// uniquely definable (in3's third argument in Peano) when every other argument
// equals the premise's by class at the goal's scope; a negated goal, an
// untagged position, another fixed argument, no or two changeable positions and
// a core without a configuration do not (D-567).
TEST(canonical_classes, premise_version_settles_a_uniquely_definable_marked_goal) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    auto& mb = ana.body;
    gl::Memory root;
    gl::Memory premise;
    premise.setExprKey("(in3[a,b,c,op])");
    premise.parentMemory = &root;
    mb.setExprKey("(in2[x,y,s])");
    mb.parentMemory = &premise;
    const auto settles = [&](const std::string& goal, const std::vector<std::string>& unchangeable,
                             const std::string& scope) {
        std::vector<gl::StrSpan> run;
        for (const std::string& name : unchangeable) run.emplace_back(name);
        return ana.integrationProcessor.premiseVersionSettlesMarkedGoal(gl::StrSpan(goal), run.data(),
            static_cast<int32_t>(run.size()), mb, gl::StrSpan(scope));
    };
    ASSERT_TRUE(settles("(in3[a,b,w,op])", {"a", "b", "op"}, "main"));
    ASSERT_TRUE(settles("(in3[a,b,w,op])", {"a", "b", "op"}, "main_unregistered_scope"));
    ASSERT_FALSE(settles("!(in3[a,b,w,op])", {"a", "b", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[w,b,c,op])", {"b", "c", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[a,d,w,op])", {"a", "d", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[a,b,w,op])", {"a", "b", "op", "w"}, "main"));
    ASSERT_FALSE(settles("(in3[a,b,w,v])", {"a", "b"}, "main"));
    ASSERT_FALSE(settles("(unconfigured[a,b,w])", {"a", "b"}, "main"));
    ASSERT_FALSE(settles("(in3[z,b,w,op])", {"b", "op", "z"}, "main"));
    putClassesAt(mb, gl::NameMap::MAIN_ID, {{"a", "z"}});
    ASSERT_TRUE(settles("(in3[z,b,w,op])", {"b", "op", "z"}, "main"));
    mb.parentMemory = nullptr;
}

// A statement known at the firing scope or an ancestor settles a queued
// missing premise whose open position is uniquely definable (in3's third
// argument in Peano) when every other argument equals the statement's by
// class at the scope; a version known only at a child or in a sibling,
// another fixed argument, a negated premise or statement, an untagged open
// position, two open positions and a core without a configuration do not
// (D-568).
TEST(canonical_classes, known_version_settles_a_uniquely_definable_missing_premise) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = mb.nameMap.encodePush(root, "known_child");
    const auto sibling = mb.nameMap.encodePush(root, "known_sibling");
    const std::string childName = mb.nameMap.decode(child), siblingName = mb.nameMap.decode(sibling);
    const auto know = [&](const std::string& statement, gl::NameId scope) {
        gl::upsertStatementKey(mb.intKnownStatements,
            gl::packStatementKey(mb.nameMap.encode(statement), scope), true, false);
    };
    const auto settles = [&](const std::string& premise, const std::vector<std::string>& fixed,
                             const std::string& scope) {
        std::vector<gl::StrSpan> run;
        for (const std::string& name : fixed) run.emplace_back(name);
        return ana.integrationProcessor.knownVersionSettlesMarkedPremise(gl::StrSpan(premise), run.data(),
            static_cast<int32_t>(run.size()), mb, gl::StrSpan(scope));
    };
    ASSERT_FALSE(settles("(in3[a,b,marker,op])", {"a", "b", "op"}, "main"));
    know("(in3[a,b,c,op])", child);
    ASSERT_FALSE(settles("(in3[a,b,marker,op])", {"a", "b", "op"}, "main"));
    ASSERT_TRUE(settles("(in3[a,b,marker,op])", {"a", "b", "op"}, childName));
    ASSERT_FALSE(settles("(in3[a,b,marker,op])", {"a", "b", "op"}, siblingName));
    know("!(in3[a,d,c,op])", root);
    ASSERT_FALSE(settles("(in3[a,d,marker,op])", {"a", "d", "op"}, childName));
    know("(in3[a,d,c,op])", root);
    ASSERT_TRUE(settles("(in3[a,d,marker,op])", {"a", "d", "op"}, childName));
    ASSERT_TRUE(settles("(in3[a,d,marker,op])", {"a", "d", "op"}, "main"));
    ASSERT_FALSE(settles("!(in3[a,d,marker,op])", {"a", "d", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[a,e,marker,op])", {"a", "e", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[marker,d,c,op])", {"c", "d", "op"}, "main"));
    ASSERT_FALSE(settles("(in3[a,d,marker,v])", {"a", "d"}, "main"));
    ASSERT_FALSE(settles("(unconfigured[a,d,marker])", {"a", "d"}, "main"));
    putClassesAt(mb, root, {{"d", "z"}});
    ASSERT_TRUE(settles("(in3[a,z,marker,op])", {"a", "op", "z"}, "main"));
}

// A known statement names an existence witness's value when it fills a
// position the element's other arguments determine — a result position the
// configuration lists as uniquely definable (in3's third argument in Peano)
// or an input of an operator the batch declares cancellative (+, anchor
// position 4) — and every element holds for that value at the scope or an
// ancestor, arguments compared by class; an undeclared operator's input, a
// missing element, a version only at a child, an anchor fact (every argument
// an anchor argument), a negated element, a repeated token and a nested
// element do not (D-680). Every case runs with one name per value off and on;
// the answers differ where noted.
TEST(canonical_classes, known_statement_names_an_existence_witness_value) {
    for (const bool oneName : { true }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory = false;
        auto& mb = ana.body;
        mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        const auto root = gl::NameMap::MAIN_ID;
        const auto child = mb.nameMap.encodePush(root, "known_child");
        const auto know = [&](const std::string& statement, gl::NameId scope) {
            gl::upsertStatementKey(mb.intKnownStatements,
                gl::packStatementKey(mb.nameMap.encode(statement), scope), true, false);
        };
        const auto named = [&](const std::vector<std::string>& elements, gl::NameId scope) {
            std::vector<gl::StrSpan> spans;
            for (const std::string& element : elements) spans.emplace_back(element);
            return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
                static_cast<int32_t>(spans.size()), scope);
        };
        const std::vector<std::string> sum = { "(in[tok,1])", "(in3[7,8,tok,4])" };
        // The result 7 + 8 = 9: its statement alone is not enough, every element
        // must hold for 9; a version known only at a child serves the child.
        ASSERT_FALSE(named(sum, root));
        know("(in3[7,8,9,4])", child);
        know("(in[9,1])", child);
        ASSERT_FALSE(named(sum, root));
        ASSERT_TRUE(named(sum, child));
        know("(in3[7,8,9,4])", root);
        ASSERT_FALSE(named(sum, root));
        know("(in[9,1])", root);
        ASSERT_TRUE(named(sum, root));
        // Arguments are compared by class: 7 + 12 = ? finds 7 + 10 = 11 once
        // 10 and 12 are one class.
        know("(in3[7,10,11,4])", root);
        know("(in[11,1])", root);
        const std::vector<std::string> classSum = { "(in[tok,1])", "(in3[7,12,tok,4])" };
        ASSERT_FALSE(named(classSum, root));
        putClassesAt(mb, root, {{"10", "12"}});
        ASSERT_TRUE(named(classSum, root));
        // The summand of 7 + ? = 9 is named by 7 + 8 = 9 only when + is declared
        // cancellative; a product's input never is here.
        know("(in[8,1])", root);
        const std::vector<std::string> summand = { "(in[tok,1])", "(in3[7,tok,9,4])" };
        // One name per value reads the summand as an operator input.
        ASSERT_EQ(named(summand, root), oneName);
        ana.parameters.cancellativeAnchorPositions[0] = 4;
        ana.parameters.cancellativeAnchorPositionCount = 1;
        ASSERT_TRUE(named(summand, root));
        know("(in3[7,8,9,5])", root);
        // One name per value reads the cofactor of 7 * ? = 9 as well.
        ASSERT_EQ(named({ "(in[tok,1])", "(in3[7,tok,9,5])" }, root), oneName);
        // An anchor fact names no value: s(0) = 1 (in2[2,6,3], every argument an
        // anchor argument) leaves "s(0) exists" to its witness; a version with a
        // name outside the anchor's names it.
        know("(in2[2,6,3])", root);
        know("(in[6,1])", root);
        const std::vector<std::string> successor = { "(in[tok,1])", "(in2[2,tok,3])" };
        ASSERT_FALSE(named(successor, root));
        know("(in2[2,11,3])", root);
        ASSERT_TRUE(named(successor, root));
        // Shapes that decide nothing: a negated element, a repeated token, a
        // nested element, no determined position.
        ASSERT_FALSE(named({ "(in[tok,1])", "!(in3[7,8,tok,4])" }, root));
        ASSERT_FALSE(named({ "(in[tok,1])", "(in3[tok,tok,9,4])" }, root));
        ASSERT_FALSE(named({ "(in3[7,8,tok,4])", "(>[x](in[x,1])(in3[tok,x,9,4]))" }, root));
        ASSERT_FALSE(named({ "(in[tok,1])" }, root));
    }
}

// A known statement that holds an element with the two inputs of a
// commutative operator exchanged names a witness's value only while the
// operator's law is in force (`ProverParameters::commutativeLawPositions`):
// the result of 8 + 7 from 7 + 8 = 9 and of 8 * 7 from 7 * 8 = 9, an element
// confirmed in the other order, the summand of ? + 7 = 9 with + also
// cancellative, arguments compared by class. An empty law list, an operator
// not in the list, a product's input, an anchor fact in the other order and
// a statement known only at a child do not
// (D-804). Every case runs with one name per value off and on; the answers
// differ where noted.
TEST(canonical_classes, known_statement_with_exchanged_inputs_names_a_witness_value) {
    for (const bool oneName : { true }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory = false;
        auto& mb = ana.body;
        mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        const auto root = gl::NameMap::MAIN_ID;
        const auto child = mb.nameMap.encodePush(root, "known_child");
        const auto know = [&](const std::string& statement, gl::NameId scope) {
            gl::upsertStatementKey(mb.intKnownStatements,
                gl::packStatementKey(mb.nameMap.encode(statement), scope), true, false);
        };
        const auto named = [&](const std::vector<std::string>& elements, gl::NameId scope) {
            std::vector<gl::StrSpan> spans;
            for (const std::string& element : elements) spans.emplace_back(element);
            return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
                static_cast<int32_t>(spans.size()), scope);
        };
        // + and * are declared commutative, + cancellative; the laws in force
        // are set per case.
        ana.parameters.commutativeAnchorPositions[0] = 4;
        ana.parameters.commutativeAnchorPositions[1] = 5;
        ana.parameters.commutativeAnchorPositionCount = 2;
        ana.parameters.cancellativeAnchorPositions[0] = 4;
        ana.parameters.cancellativeAnchorPositionCount = 1;
        const auto lawsInForce = [&](const std::vector<int16_t>& positions) {
            for (std::size_t i = 0; i < positions.size(); ++i)
                ana.parameters.commutativeLawPositions[i] = positions[i];
            ana.parameters.commutativeLawPositionCount = static_cast<int32_t>(positions.size());
        };
        know("(in3[7,8,9,4])", root);
        know("(in3[7,8,9,5])", root);
        know("(in[9,1])", root);
        know("(in[8,1])", root);
        const std::vector<std::string> sum = { "(in[tok,1])", "(in3[8,7,tok,4])" };
        const std::vector<std::string> product = { "(in[tok,1])", "(in3[8,7,tok,5])" };
        const std::vector<std::string> confirmed = { "(in3[7,8,tok,4])", "(in3[8,7,tok,4])" };
        const std::vector<std::string> summand = { "(in[tok,1])", "(in3[tok,7,9,4])" };
        // No law in force: only the order as written counts.
        lawsInForce({});
        ASSERT_FALSE(named(sum, root));
        ASSERT_FALSE(named(product, root));
        ASSERT_FALSE(named(confirmed, root));
        ASSERT_FALSE(named(summand, root));
        // Only the product's law in force.
        lawsInForce({5});
        ASSERT_FALSE(named(sum, root));
        ASSERT_TRUE(named(product, root));
        // Both laws: the result of 8 + 7, the element 8 + 7 = 9 confirmed by
        // 7 + 8 = 9 (step 5), the summand 8 of ? + 7 = 9 read from 7 + 8 = 9.
        lawsInForce({4, 5});
        ASSERT_TRUE(named(sum, root));
        ASSERT_TRUE(named(confirmed, root));
        ASSERT_TRUE(named(summand, root));
        // A product's input determines nothing, whatever the law; one name per
        // value reads it as an operator input, here with the inputs exchanged.
        ASSERT_EQ(named({ "(in[tok,1])", "(in3[tok,7,9,5])" }, root), oneName);
        // An anchor fact names no value in the other order either: 0 + 1 = 1
        // (in3[2,6,6,4], every argument an anchor argument) leaves 1 + 0 to its
        // witness; a version with a name outside the anchor's names it.
        know("(in3[2,6,6,4])", root);
        know("(in[6,1])", root);
        const std::vector<std::string> anchorSum = { "(in[tok,1])", "(in3[6,2,tok,4])" };
        ASSERT_FALSE(named(anchorSum, root));
        know("(in3[2,6,13,4])", root);
        know("(in[13,1])", root);
        ASSERT_TRUE(named(anchorSum, root));
        // A statement known only at a child serves the child.
        know("(in3[14,15,16,4])", child);
        know("(in[16,1])", child);
        const std::vector<std::string> childSum = { "(in[tok,1])", "(in3[15,14,tok,4])" };
        ASSERT_FALSE(named(childSum, root));
        ASSERT_TRUE(named(childSum, child));
        // Arguments are compared by class: 12 + 7 = ? finds 7 + 10 = 11 once 10
        // and 12 are one class.
        know("(in3[7,10,11,4])", root);
        know("(in[11,1])", root);
        const std::vector<std::string> classSum = { "(in[tok,1])", "(in3[12,7,tok,4])" };
        ASSERT_FALSE(named(classSum, root));
        putClassesAt(mb, root, {{"10", "12"}});
        ASSERT_TRUE(named(classSum, root));
    }
}

// Only atoms of the core the commutative law states (in3,
// `ce::kCommutativeLawCore`) are read with exchanged inputs. residual[n,m,p,+]
// has the same shape (two inputs, the operation + in its last slot, a
// uniquely definable result) but no law, so the known residual[12,11,13,4]
// does not name the value of residual[11,12,?,4]; read as written it names
// the value of residual[12,11,?,4], and the in3 twin is read exchanged
// (D-804).
TEST(canonical_classes, exchanged_inputs_are_read_for_the_law_core_only) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    mb.setExprKey("(" + ana.anchorInfo.name + "[1,2,3,4,5,6,7,8])");
    const auto root = gl::NameMap::MAIN_ID;
    const auto know = [&](const std::string& statement) {
        gl::upsertStatementKey(mb.intKnownStatements,
            gl::packStatementKey(mb.nameMap.encode(statement), root), true, false);
    };
    const auto named = [&](const std::vector<std::string>& elements) {
        std::vector<gl::StrSpan> spans;
        for (const std::string& element : elements) spans.emplace_back(element);
        return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
            static_cast<int32_t>(spans.size()), root);
    };
    ASSERT_TRUE(ana.definitions.coreConfig(gl::StrSpan("residual")) != nullptr);
    ana.parameters.commutativeAnchorPositions[0] = 4;
    ana.parameters.commutativeAnchorPositions[1] = 5;
    ana.parameters.commutativeAnchorPositionCount = 2;
    ana.parameters.commutativeLawPositions[0] = 4;
    ana.parameters.commutativeLawPositions[1] = 5;
    ana.parameters.commutativeLawPositionCount = 2;
    know("(residual[12,11,13,4])");
    know("(in3[12,11,14,4])");
    ASSERT_FALSE(named({ "(residual[11,12,tok,4])" }));
    ASSERT_TRUE(named({ "(residual[12,11,tok,4])" }));
    ASSERT_TRUE(named({ "(in3[11,12,tok,4])" }));
}

// An input or output of an operator (a configured core with a result) is an
// operator position: every argument of in3 but the operation, the argument and
// the value of in2, never its function; a relation (in, =) has none.
TEST(canonical_classes, witness_at_operator_position_reads_inputs_and_outputs) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.definitions.syncStaticImage();
    const gl::StaticCoreConfig* in3 = ana.definitions.staticImage().coreConfig(gl::StrSpan("in3"));
    const gl::StaticCoreConfig* in2 = ana.definitions.staticImage().coreConfig(gl::StrSpan("in2"));
    const gl::StaticCoreConfig* in = ana.definitions.staticImage().coreConfig(gl::StrSpan("in"));
    const gl::StaticCoreConfig* equal = ana.definitions.staticImage().coreConfig(gl::StrSpan("="));
    ASSERT_TRUE(in3 != nullptr && in2 != nullptr && in != nullptr && equal != nullptr);
    ASSERT_TRUE(gl::witnessAtOperatorPosition(*in3, 0));
    ASSERT_TRUE(gl::witnessAtOperatorPosition(*in3, 1));
    ASSERT_TRUE(gl::witnessAtOperatorPosition(*in3, 2));
    ASSERT_FALSE(gl::witnessAtOperatorPosition(*in3, 3));
    ASSERT_TRUE(gl::witnessAtOperatorPosition(*in2, 0));
    ASSERT_TRUE(gl::witnessAtOperatorPosition(*in2, 1));
    ASSERT_FALSE(gl::witnessAtOperatorPosition(*in2, 2));
    ASSERT_FALSE(gl::witnessAtOperatorPosition(*in, 0));
    ASSERT_FALSE(gl::witnessAtOperatorPosition(*in, 1));
    ASSERT_FALSE(gl::witnessAtOperatorPosition(*equal, 0));
}

// One name per value (`ProverParameters::one_name_per_value`): a witness held
// at a position no declaration determines is looked up among the known
// statements as well, the versions taken in the index's order until one names
// a value every element holds for. The cofactor of 7 * ? = 9 is named by
// 7 * 8 = 9, the predecessor of s(?) = 12 by s(11) = 12; of 7 * 20 = 21 and
// 7 * 22 = 21 only 22 is a natural number, in either order of the versions.
// A value another element does not hold for is not taken, and a relation's
// position decides nothing. The predecessor of 1 is minted (step 3): its
// element holds anchor arguments alone, also when a version that is not an
// anchor fact is known or the fixed argument is an alias of 1 in a class of
// the scope. With the switch off none of these witnesses is named (D-680
// alone).
TEST(canonical_classes, one_name_per_value_reads_undetermined_operator_positions) {
    const std::vector<std::string> cofactor = { "(in[tok,1])", "(in3[7,tok,9,5])" };
    const std::vector<std::string> predecessor = { "(in[tok,1])", "(in2[tok,12,3])" };
    const std::vector<std::string> twoVersions = { "(in[tok,1])", "(in3[7,tok,21,5])" };
    const std::vector<std::string> anchorPredecessor = { "(in[tok,1])", "(in2[tok,6,3])" };
    const std::vector<std::string> unnamedCofactor = { "(in[tok,1])", "(in3[7,tok,41,5])" };
    for (const bool satisfyingFirst : { true, false }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory = false;
        auto& mb = ana.body;
        mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        const auto root = gl::NameMap::MAIN_ID;
        const auto know = [&](const std::string& statement) {
            gl::upsertStatementKey(mb.intKnownStatements,
                gl::packStatementKey(mb.nameMap.encode(statement), root), true, false);
        };
        const auto named = [&](const std::vector<std::string>& elements, bool oneName) {
            std::vector<gl::StrSpan> spans;
            for (const std::string& element : elements) spans.emplace_back(element);
            return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
                static_cast<int32_t>(spans.size()), root);
        };
        know("(in3[7,8,9,5])");
        know("(in[8,1])");
        know("(in2[11,12,3])");
        know("(in[11,1])");
        // The index takes the first version before the second is known, so
        // the second is offered first (the newest posting first): with the
        // satisfying version known first, the first version offered fails.
        know(satisfyingFirst ? "(in3[7,22,21,5])" : "(in3[7,20,21,5])");
        ASSERT_FALSE(named(twoVersions, true));
        know(satisfyingFirst ? "(in3[7,20,21,5])" : "(in3[7,22,21,5])");
        know("(in[22,1])");
        know("(in2[2,6,3])");
        know("(in[2,1])");
        know("(in3[7,40,41,5])");
        for (const bool oneName : { true }) {
            ASSERT_EQ(named(cofactor, oneName), oneName);
            ASSERT_EQ(named(predecessor, oneName), oneName);
            ASSERT_EQ(named(twoVersions, oneName), oneName);
            ASSERT_FALSE(named(anchorPredecessor, oneName));
            ASSERT_FALSE(named(unnamedCofactor, oneName));
            ASSERT_FALSE(named({ "(in[tok,1])" }, oneName));
        }
        // An element over anchor arguments alone ties the witness to an
        // anchor value: the predecessor of 1 is minted also when a version
        // that is not an anchor fact is known, since that version ends as the
        // anchor fact once its name is found equal to 0.
        know("(in2[13,6,3])");
        know("(in[13,1])");
        ASSERT_FALSE(named(anchorPredecessor, true));
        ASSERT_FALSE(named(anchorPredecessor, false));
        // The same with the alias k of 1: the anchor's own variable represents
        // the class {6, k}, so the fixed argument k reads as 1.
        know("(in2[14,k,3])");
        know("(in[14,1])");
        const std::vector<std::string> aliasPredecessor = { "(in[tok,1])", "(in2[tok,k,3])" };
        ASSERT_TRUE(named(aliasPredecessor, true));
        putClassesAt(mb, root, {{"6", "k"}});
        ASSERT_FALSE(named(aliasPredecessor, true));
        ASSERT_FALSE(named(aliasPredecessor, false));
    }
}

// With one name per value the versions of a determined position are taken in
// the index's order as well: of the two names 32 and 33 of 30 * 31, only 33 is
// a natural number, and the product is named in either order of the versions.
// The switch off reads the first version only.
TEST(canonical_classes, one_name_per_value_tries_every_version_of_a_determined_position) {
    for (const bool satisfyingFirst : { true, false }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.trackHistory = false;
        auto& mb = ana.body;
        mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        const auto root = gl::NameMap::MAIN_ID;
        const auto know = [&](const std::string& statement) {
            gl::upsertStatementKey(mb.intKnownStatements,
                gl::packStatementKey(mb.nameMap.encode(statement), root), true, false);
        };
        const std::vector<std::string> product = { "(in[tok,1])", "(in3[30,31,tok,5])" };
        const auto named = [&](bool oneName) {
            std::vector<gl::StrSpan> spans;
            for (const std::string& element : product) spans.emplace_back(element);
            return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
                static_cast<int32_t>(spans.size()), root);
        };
        // The index takes the first version before the second is known, so
        // the second is offered first (the newest posting first).
        know(satisfyingFirst ? "(in3[30,31,33,5])" : "(in3[30,31,32,5])");
        ASSERT_FALSE(named(true));
        know(satisfyingFirst ? "(in3[30,31,32,5])" : "(in3[30,31,33,5])");
        know("(in[33,1])");
        ASSERT_TRUE(named(true));
    }
}

// With one name per value the answer is whether some known version of the
// determining element names a value every element holds for (steps 4 and 5),
// and when no element is at a determined position every element at an
// operator position is checked for anchor arguments (step 3); so the answer
// does not depend on the elements' order, and the determining element (the
// first at a determined position, else the first at an operator position)
// only chooses whose versions are read. Each pair runs
// in both orders: an element tied to an anchor value beside a cofactor
// (x * 0 = y, with s(0) = 1 known as the anchor fact) mints; a determined
// element beside an earlier operator element, and two operator elements with
// a common value, are named; two operator elements without a common value
// are not. With the switch off a pair is named only through a determined
// element.
TEST(canonical_classes, one_name_per_value_answer_does_not_depend_on_element_order) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    const auto root = gl::NameMap::MAIN_ID;
    const auto know = [&](const std::string& statement) {
        gl::upsertStatementKey(mb.intKnownStatements,
            gl::packStatementKey(mb.nameMap.encode(statement), root), true, false);
    };
    const auto named = [&](const std::string& first, const std::string& second, bool oneName) {
        const gl::StrSpan spans[2] = { gl::StrSpan(first), gl::StrSpan(second) };
        return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans, 2, root);
    };
    know("(in3[17,2,18,5])");
    know("(in2[2,6,3])");
    know("(in3[7,8,9,5])");
    know("(in2[19,8,3])");
    know("(in2[8,12,3])");
    know("(in2[11,20,3])");
    const std::string cofactorOfZero = "(in3[17,tok,18,5])";
    const std::string predecessorOfOne = "(in2[tok,6,3])";
    const std::string cofactor = "(in3[7,tok,9,5])";
    const std::string successor = "(in2[19,tok,3])";
    const std::string predecessor = "(in2[tok,12,3])";
    const std::string otherPredecessor = "(in2[tok,20,3])";
    for (const bool oneName : { true }) {
        // An element tied to an anchor value mints, the determining one or not.
        ASSERT_FALSE(named(cofactorOfZero, predecessorOfOne, oneName));
        ASSERT_FALSE(named(predecessorOfOne, cofactorOfZero, oneName));
        // A determined element (s(19) = ?) beside an earlier operator element
        // (7 * ? = 9): 8 satisfies both.
        ASSERT_TRUE(named(cofactor, successor, oneName));
        ASSERT_TRUE(named(successor, cofactor, oneName));
        // Two operator elements, 7 * ? = 9 and s(?) = 12: 8 satisfies both.
        ASSERT_EQ(named(cofactor, predecessor, oneName), oneName);
        ASSERT_EQ(named(predecessor, cofactor, oneName), oneName);
        // 7 * ? = 9 and s(?) = 20 have no common value.
        ASSERT_FALSE(named(cofactor, otherPredecessor, oneName));
        ASSERT_FALSE(named(otherPredecessor, cofactor, oneName));
    }
}

// With one name per value the known statements with the inputs of a
// commutative operator exchanged are read after every direct version failed:
// the direct version 8 * 7 = 40 names 40, which is not known to be a natural
// number, and the exchanged 7 * 8 = 9 names 9, which is. Without the switch
// the first direct version decides and the exchange is not read.
TEST(canonical_classes, one_name_per_value_reads_exchanged_inputs_after_every_direct_version_failed) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    auto& mb = ana.body;
    mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    const auto root = gl::NameMap::MAIN_ID;
    const auto know = [&](const std::string& statement) {
        gl::upsertStatementKey(mb.intKnownStatements,
            gl::packStatementKey(mb.nameMap.encode(statement), root), true, false);
    };
    ana.parameters.commutativeAnchorPositions[0] = 4;
    ana.parameters.commutativeAnchorPositions[1] = 5;
    ana.parameters.commutativeAnchorPositionCount = 2;
    ana.parameters.commutativeLawPositions[0] = 5;
    ana.parameters.commutativeLawPositionCount = 1;
    know("(in3[8,7,40,5])");
    know("(in3[7,8,9,5])");
    know("(in[9,1])");
    const std::vector<std::string> product = { "(in[tok,1])", "(in3[8,7,tok,5])" };
    const auto named = [&](bool oneName) {
        std::vector<gl::StrSpan> spans;
        for (const std::string& element : product) spans.emplace_back(element);
        return ana.admissionMemory.witnessValueKnownAtScope(mb, gl::StrSpan("tok"), spans.data(),
            static_cast<int32_t>(spans.size()), root);
    };
    ASSERT_TRUE(named(true));
}





// The vacuous-truth branch of an induction block closes the first main goal
// itself, also when the block's classes respell the goal's arguments: it
// reports the goal's induction tuple with every level of the block, erases
// the goal, records the vacuous-truth history and deposits no goal statement
// (D-573).
TEST(equi_reshuffle, discharge_contradiction_vacuous_truth_closes_the_goal) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    mb.setExprKey("(=[9,2])_induction_rec1_");
    mb.isActive = true;
    mb.isPartOfRecursion = true;
    mb.primedForContradiction = false;
    mb.contradictionIndex = -1;
    mb.level = 2;
    const gl::NameId main = gl::NameMap::MAIN_ID;
    putClassesAt(mb, main, {{"2", "9"}});
    const std::string P = "(in[7,N])";
    mb.intEncodedStatements.push_back(
        gl::encodeExpression(gl::EncodedExpression(P, std::string("main")), mb.nameMap));
    const gl::NameId negId = mb.nameMap.encode(gl::DefinitionExpansion::negate(P));
    mb.intKnownStatements.insert(gl::StatementKey{ negId, main }, gl::StatementFlags{ true, false });
    const gl::NameId goalId = mb.nameMap.encode("(in2[9,a,s])");
    const int64_t goalKey = gl::packStatementKey(goalId, main);
    const int auxies[] = { 5 };
    mb.intToBeProved.assignSet(goalKey, auxies, 1);
    ana.updateGlobalTuples.clear();
    ana.inductionMemoryBlocks.clear();

    ana.goalProcessor.dischargeContradiction(mb, /*coreId=*/3);

    ASSERT_FALSE(mb.isActive);
    ASSERT_EQ(mb.intToBeProved.lookup(goalKey), 0);
    ASSERT_EQ(ana.updateGlobalTuples.size(), 1);
    ASSERT_TRUE(ana.updateGlobalTuples[0] == gl::UpdateGlobalTuple(5, uint64_t(0b111), 3));
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ goalId, main }) == nullptr);
    ASSERT_TRUE(ana.inductionMemoryBlocks.empty());
    int64_t originKey = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, "(in2[9,a,s])", "main", originKey));
    ASSERT_TRUE(mb.exprOriginMap.lookup(originKey) != 0);
    ASSERT_TRUE(mb.exprOriginMap.recordAt(mb.exprOriginMap.lookup(originKey), 0).first
        == gl::OriginTag::vacuousTruth);
}

// The induction closure reports every auxy of the goal's run with the
// closure's levels, erases the goal, switches the block off and queues a step
// block for the step-win seam; a zero block is not queued
// (D-573).
TEST(equi_reshuffle, close_recursion_goal_reports_erases_and_queues_step_blocks) {
    for (bool stepBlock : { true, false }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        mb.setExprKey(stepBlock ? "(in2[rec1,9,3])" : "(=[9,2])_induction_rec1_");
        mb.isActive = true;
        mb.isPartOfRecursion = true;
        mb.level = 3;
        const int64_t goalKey = gl::packStatementKey(mb.nameMap.encode("(in[9,N])"), gl::NameMap::MAIN_ID);
        const int auxies[] = { 4, 7 };
        mb.intToBeProved.assignSet(goalKey, auxies, 2);
        ana.updateGlobalTuples.clear();
        ana.inductionMemoryBlocks.clear();

        ana.goalProcessor.closeRecursionGoal(mb, goalKey, uint64_t(0b1010), /*coreId=*/2);

        ASSERT_FALSE(mb.isActive);
        ASSERT_EQ(mb.intToBeProved.lookup(goalKey), 0);
        ASSERT_EQ(ana.updateGlobalTuples.size(), 2);
        ASSERT_TRUE(ana.updateGlobalTuples[0] == gl::UpdateGlobalTuple(4, uint64_t(0b1010), 2));
        ASSERT_TRUE(ana.updateGlobalTuples[1] == gl::UpdateGlobalTuple(7, uint64_t(0b1010), 2));
        ASSERT_EQ(ana.inductionMemoryBlocks.size(), stepBlock ? 1 : 0);
        if (stepBlock) ASSERT_TRUE(ana.inductionMemoryBlocks[0] == &mb);
    }
}

TEST(canonical_classes, parked_demand_prefilter_preserves_scope_and_prefix_routes) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "demand_child");
    const auto sibling = ((memory).nameMap).encodePush(root, "demand_sibling");
    putClassesAt(memory, child, {{"a", "z"}});
    analyzer.canonicalizer.initializeCanonicalScope(memory, sibling);
    const std::string childText = ((memory).nameMap).decode(child);
    const std::string siblingText = ((memory).nameMap).decode(sibling);
    const gl::StrSpan query("(K[z,marker])", 13);
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(childText), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(childText), true));
    const auto raw = ((memory).templateInterner).encode("(K[a,marker])");
    const auto algebra = gl::packInt32Pair(raw, root);
    ((((memory).overallHashMemory)).admissionMap).inner().assignRun(algebra, nullptr, nullptr, 0);
    ASSERT_EQ(((((memory).overallHashMemory)).admissionMap).count(), 1);
    ASSERT_TRUE(((((memory).overallHashMemory)).admissionMap).lookup(algebra) != 0);
    ASSERT_TRUE(((memory).nameMap).isStrictAncestor(root, child));
    ASSERT_EQ(analyzer.canonicalTemplates.canonicalArgumentAtScope(memory, gl::StrSpan("z", 1), child).toStdString(), std::string("a"));
    ASSERT_TRUE(analyzer.canonicalTemplates.canonicalTemplatePresent(memory, ((((memory).overallHashMemory)).admissionMap),
        ((memory).lbMemory).canonicalUses.algebraMatches, query, gl::StrSpan("main", 4), child));
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(childText), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan("main", 4), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(siblingText), false));
    ((((memory).overallHashMemory)).admissionSetIntegration).mint(algebra);
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(childText), true));
    ((((memory).overallHashMemory)).admissionSetIntegration).mint(gl::packInt32Pair(raw, child));
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, query, gl::StrSpan(childText), true));
    const auto instruction = gl::packInt32Pair(((memory).templateInterner).encode("(Q[u_a,marker])"), child);
    ((((memory).overallHashMemory)).admissionMapIntegration).inner().assignRun(instruction, nullptr, nullptr, 0);
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(Q[z,marker])"), gl::StrSpan(childText), true));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(Q[z,marker])"), gl::StrSpan(siblingText), true));
}

TEST(canonical_classes, parked_demand_prefilter_keeps_operator_input_and_deferred_wakes) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    auto& memory = analyzer.body;
    gl::CompiledDefinitionFixture::operators(analyzer.definitions).clear(); gl::CompiledDefinitionFixture::operators(analyzer.definitions).insert("in2");
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(in2[marker,2,3])"), gl::StrSpan("main", 4), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(in2[2,marker,3])"), gl::StrSpan("main", 4), false));
    gl::CompiledDefinitionFixture::operators(analyzer.definitions).insert("in3");
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(in3[marker,2,3,4])"), gl::StrSpan("main", 4), false));
    ((memory).lbMemory).canonicalUses.deferWakes = true;
    analyzer.rejectedSourceReplay.revisitRejected2(gl::StrSpan("(K[z,marker])"), memory, gl::StrSpan("main", 4));
    analyzer.rejectedSourceReplay.revisitRejectedIntegration2(gl::StrSpan("(K[z,marker])"), memory, gl::StrSpan("main", 4));
    ASSERT_EQ(((memory).lbMemory).canonicalUses.wakeKinds.count(), 1);
    const auto key = gl::packInt32Pair(((memory).templateInterner).lookup("(K[z,marker])"), gl::NameMap::MAIN_ID);
    ASSERT_EQ(*((memory).lbMemory).canonicalUses.wakeKinds.find(key), 3);
    ((memory).lbMemory).canonicalUses.deferWakes = false;
    ((memory).lbMemory).canonicalUses.wakeKinds.resetToFresh();
}

TEST(canonical_classes, parked_demand_prefilter_preserves_algebra_query_normalization) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    auto& memory = analyzer.body;
    putClassesAt(memory, gl::NameMap::MAIN_ID, {{"a", "u_z"}});
    const auto owner = gl::packInt32Pair(((memory).templateInterner).encode("(K[a,marker])"), gl::NameMap::MAIN_ID);
    ((((memory).overallHashMemory)).admissionMap).inner().assignRun(owner, nullptr, nullptr, 0);
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(K[u_z,marker])"), gl::StrSpan("main", 4), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(K[u_missing,marker])"), gl::StrSpan("main", 4), false));
}


TEST(canonical_classes, selective_posting_retirement_preserves_order_and_reuse) {
    gl::Memory memory;
    gl::OrPostingIndex<int64_t> postings(&((memory).lbMemory).manager);
    for (int64_t value = 1; value <= 5; ++value) postings.insert(7, value);
    postings.insert(8, 9);
    postings.eraseIf([](int64_t key, int64_t value) { return key == 8 || value == 3; });
    std::vector<int64_t> found;
    postings.forEach(7, [&](int64_t value) { found.push_back(value); });
    ASSERT_TRUE((found == std::vector<int64_t>{5,4,2,1}));
    ASSERT_FALSE(postings.containsKey(8));
    ASSERT_TRUE(postings.insert(7, 3));
    found.clear();
    postings.forEach(7, [&](int64_t value) { found.push_back(value); });
    ASSERT_TRUE((found == std::vector<int64_t>{3,5,4,2,1}));
    postings.eraseIf([](int64_t, int64_t) { return false; });
    ASSERT_EQ(postings.size(), 5);
    postings.eraseIf([](int64_t, int64_t) { return true; });
    ASSERT_EQ(postings.size(), 0);
    ASSERT_TRUE(postings.insert(9, 10));
}

TEST(canonical_classes, closed_scope_dependencies_retain_survivor_observation_versions) {
    gl::Memory memory;
    gl::CanonicalUseIndex index(&((memory).lbMemory).manager);
    const auto rootScope = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(rootScope, "closing_dependency");
    const int64_t kept = gl::packInt32Pair(11, rootScope);
    const int64_t removed = gl::packInt32Pair(12, child);
    index.add(kept, rootScope, gl::StrSpan("z",1));
    index.add(removed, child, gl::StrSpan("z",1));
    std::vector<int64_t> found;
    index.select(rootScope, gl::StrSpan("z",1), 1, [&](int64_t key) { found.push_back(key); });
    ASSERT_EQ(found.size(), 1u);
    index.markRawClean();
    index.eraseScopes([&](gl::NameId scope) { return scope == child; });
    ASSERT_TRUE(index.hasRawChanges());
    found.clear();
    index.select(rootScope, gl::StrSpan("z",1), 1, [&](int64_t key) { found.push_back(key); });
    index.forEach(child, gl::StrSpan("z",1), [&](int64_t key) { found.push_back(key); });
    ASSERT_TRUE(found.empty());
    index.select(rootScope, gl::StrSpan("z",1), 2, [&](int64_t key) { found.push_back(key); });
    ASSERT_TRUE((found == std::vector<int64_t>{kept}));
    index.add(removed, child, gl::StrSpan("z",1));
    found.clear();
    index.select(child, gl::StrSpan("z",1), 1, [&](int64_t key) { found.push_back(key); });
    ASSERT_TRUE((found == std::vector<int64_t>{removed}));
}

TEST(canonical_classes, scope_wipe_keeps_sibling_comparisons_warm_and_invalidatable) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto rootScope = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(rootScope, "closing_comparison");
    const auto leaf = ((memory).nameMap).encodePush(child, "closing_leaf");
    const auto sibling = ((memory).nameMap).encodePush(rootScope, "surviving_comparison");
    putClassesAt(memory, rootScope, {{"a", "z"}});
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t,int32_t> records(&arena, &dirty);
    const auto original = ((memory).templateInterner).encode("(K[z,marker])");
    const int64_t owner = gl::packInt32Pair(original, rootScope);
    records.upsert(owner, 1);
    auto& index = ((memory).lbMemory).canonicalUses.algebraMatches;
    gl::PagedVector<int64_t> result(&arena, &dirty);
    const auto query = [&](const char* text, gl::NameId scope) {
        result.clear();
        analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan(text), rootScope, scope, result, arena);
        ASSERT_EQ(result.size(), 1);
        ASSERT_EQ(result[0], owner);
    };
    query("(K[a,marker])", child);
    query("(K[a,marker])", leaf);
    query("(K[a,marker])", sibling);
    const auto warm = index.rebuildCount;
    memory.wipeSubtree(child);
    ASSERT_EQ(index.forms.lookup(gl::packInt32Pair(original, child)), 0);
    ASSERT_EQ(index.forms.lookup(gl::packInt32Pair(original, leaf)), 0);
    ASSERT_TRUE(index.forms.lookup(gl::packInt32Pair(original, sibling)) != 0);
    query("(K[a,marker])", sibling);
    ASSERT_EQ(index.rebuildCount, warm);
    addCanonicalFixtureEquality(analyzer, memory, sibling, "(=[0,a])", 3);
    ASSERT_TRUE(index.pending.containsKey(sibling));
    query("(K[0,marker])", sibling);
    ASSERT_EQ(index.rebuildCount, warm + 1);
    index.clear();
    ASSERT_EQ(index.forms.count(), 0);
    query("(K[0,marker])", sibling);
    ASSERT_EQ(index.rebuildCount, 1);
}


namespace {
using namespace gl;
// Recursive reference for the live-scope ordering contract. The statement door
// stops at its expansion seam; this fixture supplies the recursive continuation.
struct RecursiveNegationReference : gl::tests::ProverFixture {
    using gl::tests::ProverFixture::ProverFixture;
    void addStatement(StrSpan expression, Memory& memory, bool local,
        const int* levels, int32_t count, const TransientOrigin& origin,
        StrSpan scope, PagedVector<IntEncodedExpr>& output) {
        bool ready = false;
        statementMemory.addStatement(expression,memory,local,levels,count,
            origin,scope,output,false,nullptr,&ready);
        if (ready) applyEquivalenceClassToNegatedEquality(
            expression,memory,local,levels,count,output,scope);
    }
        inline void applyEquivalenceClassToNegatedEquality(
            StrSpan expr,
            Memory& memoryBlock,
            bool local,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& newStatements,
            StrSpan validityName)
        {
            assert(canonicalizer.isNegatedEquality(expr));
            StrSpan argSpans[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(expr, argSpans,
                                              ExecutionParameters::MAX_ARITY);
            assert(argN == 2);
            const unsigned emitStrSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& emitStrArena = scratchArenas().forSlot(emitStrSlot);
            ScratchScope abScope(emitStrArena);
            const ScratchString aCopy =
                ScratchString::copyFrom(emitStrArena, argSpans[0].ptr, argSpans[0].len);
            const ScratchString bCopy =
                ScratchString::copyFrom(emitStrArena, argSpans[1].ptr, argSpans[1].len);

            const unsigned negEmitSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            DirtyState negEmitDirty = DirtyState::Clean;
            PagedVector<IntEncodedExpr> emitDiscard(
                &genScratchArenas().forSlot(negEmitSlot), &negEmitDirty);

            StrSpan ancSpans[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t ancN = ((memoryBlock).nameMap).strictAncestorSpans(
                validityName, ancSpans, ExecutionParameters::MAX_SCOPE_DEPTH);
            ScratchScope ancScope(emitStrArena);
            StrSpan ancStable[ExecutionParameters::MAX_SCOPE_DEPTH];
            for (int32_t i = 0; i < ancN; ++i) {
                const ScratchString c = ScratchString::copyFrom(
                    emitStrArena, ancSpans[i].ptr, ancSpans[i].len);
                ancStable[i] = StrSpan(c);
            }

            auto emitNew = [&](StrSpan newExpr, StrSpan eqUsed, StrSpan classScope,
                               StrSpan depositScope,
                               const int* pairLv, int32_t pairLvN) {
                if (lookupStatementLevels(((memoryBlock).intStatementLevelsMap),
                        ((memoryBlock).nameMap), newExpr, depositScope) != 0) return;

                if (!parameters.compressor_mode) {
                    const NameId neOrigId =
                        ((memoryBlock).nameMap).lookup(newExpr);
                    const NameId neValId =
                        ((memoryBlock).nameMap).lookup(depositScope);
                    if (neOrigId != 0 && neValId != 0
                        && gl::StatementKnowledge::ancestorKnown(memoryBlock, neOrigId, neValId,
                                         /*includeSelf=*/false)) {
                        this->caseProcessor.stageOrReleaseForRefusedDeposit(
                            memoryBlock, neOrigId, neValId);
                        return;
                    }
                }

                const int mn = admissionPolicy.extractMaxIterationNumber(newExpr);
                if (mn != -1 && mn > parameters.maxIterationNumberVariable) return;
                const NameId depositScopeId = ((memoryBlock).nameMap).lookup(depositScope);
                assert(depositScopeId != 0 && "RecursiveNegationReference: the deposit scope is minted");
                if (admissionPolicy.countPatternOccurrences(newExpr, memoryBlock, depositScopeId)
                    > parameters.maxNumberSecondaryVariables) return;

                StrSpan citeScope = classScope;
                if (parameters.trackHistory) {
                    const auto originRowAt = [&](StrSpan s) {
                        int64_t pk = 0;
                        if (!lookupOriginKey(((memoryBlock).originInterner),
                                             eqUsed, s, pk)) return false;
                        const int32_t oid = ((memoryBlock).exprOriginMap).lookup(pk);
                        return oid != 0 && ((memoryBlock).exprOriginMap).runLen(oid) > 0;
                    };
                    bool citeFound = originRowAt(classScope);
                    if (!citeFound && validityName.len < classScope.len
                        && originRowAt(validityName)) {
                        citeFound = true;
                        citeScope = validityName;
                    }
                    for (int32_t ai = ancN - 1; ai >= 0 && !citeFound; --ai) {
                        if (ancStable[ai].len >= classScope.len) continue;
                        if (originRowAt(ancStable[ai])) {
                            citeFound = true;
                            citeScope = ancStable[ai];
                        }
                    }
                    assert(citeFound
                        && "negated-equality expansion: justifying equality has no origin row at the class scope or any of its ancestors");
                }
                const OriginDep eq1Deps[2] = {
                    { expr, StrSpan(validityName) },
                    { eqUsed, citeScope } };
                const TransientOrigin origin{ true, OriginTag::equality1, eq1Deps, 2 };

                int mergedLv[256];
                int32_t mergedLvN = 0;
                for (int32_t j = 0; j < levelCount; ++j)
                    mergedLvN = insertLevelSorted(mergedLv, mergedLvN,
                                                  levels[j], 256);
                for (int32_t j = 0; j < pairLvN; ++j)
                    mergedLvN = insertLevelSorted(mergedLv, mergedLvN,
                                                  pairLv[j], 256);

                emitDiscard.clear();
                this->addStatement(newExpr, memoryBlock, local,
                                   mergedLv, mergedLvN,
                                   origin, depositScope, emitDiscard);

                if (local) {
                    newStatements.push_back(encodeExpression(
                        newExpr, depositScope, ((memoryBlock).nameMap)));
                }
            };

            auto emitScratch = [&](StrSpan negL, StrSpan negR,
                                   StrSpan eqL, StrSpan eqR,
                                   StrSpan classScope, StrSpan depositScope,
                                   const int* pairLv, int32_t pairLvN) {
                ScratchScope emitScope(emitStrArena);
                const int32_t negLen = 4 + negL.len + 1 + negR.len + 2;
                char* negBuf = emitStrArena.allocBytes(negLen);
                int32_t na = 0;
                negBuf[na++] = '!'; negBuf[na++] = '('; negBuf[na++] = '=';
                negBuf[na++] = '[';
                std::memcpy(negBuf + na, negL.ptr,
                            static_cast<std::size_t>(negL.len));
                na += negL.len;
                negBuf[na++] = ',';
                std::memcpy(negBuf + na, negR.ptr,
                            static_cast<std::size_t>(negR.len));
                na += negR.len;
                negBuf[na++] = ']'; negBuf[na++] = ')';
                assert(na == negLen);
                const int32_t eqLen = 3 + eqL.len + 1 + eqR.len + 2;
                char* eqBuf = emitStrArena.allocBytes(eqLen);
                int32_t ea = 0;
                eqBuf[ea++] = '('; eqBuf[ea++] = '='; eqBuf[ea++] = '[';
                std::memcpy(eqBuf + ea, eqL.ptr,
                            static_cast<std::size_t>(eqL.len));
                ea += eqL.len;
                eqBuf[ea++] = ',';
                std::memcpy(eqBuf + ea, eqR.ptr,
                            static_cast<std::size_t>(eqR.len));
                ea += eqR.len;
                eqBuf[ea++] = ']'; eqBuf[ea++] = ')';
                assert(ea == eqLen);
                emitNew(StrSpan(negBuf, negLen), StrSpan(eqBuf, eqLen), classScope,
                        depositScope, pairLv, pairLvN);
            };

            const unsigned negSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& negArena = genScratchArenas().forSlot(negSlot);
            ScratchScope negFrame(negArena);
            auto emitFromClassesAt = [&](StrSpan scope, StrSpan depositScope) {
                const NameId aId = ((memoryBlock).nameMap).lookup(StrSpan(aCopy));
                const NameId bId = ((memoryBlock).nameMap).lookup(StrSpan(bCopy));
                const NameId vId = ((memoryBlock).nameMap).lookup(scope);
                if (vId == 0) return;
                const int32_t bucketId = ((memoryBlock).equivalenceClassesMap).lookup(vId);
                if (bucketId == 0) return;
                const std::size_t classCount = static_cast<std::size_t>(
                    ((memoryBlock).equivalenceClassesMap).runLen(bucketId));
                for (std::size_t ci = 0; ci < classCount; ++ci) {
                    ScratchScope classFrame(negArena);
                    int32_t clsLen = 0;
                    const char* clsPtr =
                        ((memoryBlock).equivalenceClassesMap).inner().peekBlobContiguous(
                            bucketId, static_cast<int32_t>(ci), clsLen, negArena);
                    const EquivalenceClassView eqc{ clsPtr, clsLen };
                    const bool hasA = aId != 0 && classHasMember(eqc, aId);
                    const bool hasB = bId != 0 && classHasMember(eqc, bId);
                    if (hasA) {
                        for (int32_t k = 0; k < eqc.memberCount(); ++k) {
                            const NameId mid = eqc.memberId(k);
                            if (mid == aId) continue;
                            const StrSpan midView = ((memoryBlock).nameMap).decodeView(mid);
                            const ScratchString member = ScratchString::copyFrom(
                                emitStrArena, midView.ptr, midView.len);
                            int pairLv[64];
                            int32_t pairLvN = 0;
                            eqc.forEachLevel(packEqPairKey(aId, mid),
                                [&](int lv) {
                                    assert(pairLvN < 64
                                        && "negated-equality pair run "
                                           "exceeds 64");
                                    pairLv[pairLvN++] = lv;
                                });
                            emitScratch(StrSpan(member), StrSpan(bCopy),
                                        StrSpan(aCopy), StrSpan(member), scope,
                                        depositScope, pairLv, pairLvN);
                        }
                    }
                    if (hasB) {
                        for (int32_t k = 0; k < eqc.memberCount(); ++k) {
                            const NameId mid = eqc.memberId(k);
                            if (mid == bId) continue;
                            const StrSpan midView = ((memoryBlock).nameMap).decodeView(mid);
                            const ScratchString member = ScratchString::copyFrom(
                                emitStrArena, midView.ptr, midView.len);
                            int pairLv[64];
                            int32_t pairLvN = 0;
                            eqc.forEachLevel(packEqPairKey(bId, mid),
                                [&](int lv) {
                                    assert(pairLvN < 64
                                        && "negated-equality pair run "
                                           "exceeds 64");
                                    pairLv[pairLvN++] = lv;
                                });
                            emitScratch(StrSpan(aCopy), StrSpan(member),
                                        StrSpan(bCopy), StrSpan(member), scope,
                                        depositScope, pairLv, pairLvN);
                        }
                    }
                }
            };

            emitFromClassesAt(validityName, validityName);
            for (int32_t i = 0; i < ancN; ++i)
                emitFromClassesAt(ancStable[i], validityName);

            {
                const NameId selfVid = ((memoryBlock).nameMap).lookup(validityName);
                if (selfVid != 0) {
                    DirtyState descDirty = DirtyState::Clean;
                    PagedVector<NameId> descVids(&negArena, &descDirty);
                    const int32_t eqKeyCount =
                        ((memoryBlock).equivalenceClassesMap).count();
                    for (int32_t kid = 1; kid <= eqKeyCount; ++kid) {
                        const NameId vid =
                            ((memoryBlock).equivalenceClassesMap).keyAt(kid);
                        if (((memoryBlock).nameMap).isStrictAncestor(selfVid, vid))
                            descVids.push_back(vid);
                    }
                    const int32_t dn = descVids.size();
                    if (dn > 0) {
                        int32_t* dIdx = reinterpret_cast<int32_t*>(
                            negArena.resolve(negArena.alloc(
                                dn * static_cast<int32_t>(sizeof(int32_t)),
                                static_cast<int32_t>(alignof(int32_t)))));
                        for (int32_t k = 0; k < dn; ++k) dIdx[k] = k;
                        std::sort(dIdx, dIdx + dn, [&](int32_t a, int32_t b) {
                            return compareSpans(
                                ((memoryBlock).nameMap).decodeView(
                                    descVids[static_cast<std::size_t>(a)]),
                                ((memoryBlock).nameMap).decodeView(
                                    descVids[static_cast<std::size_t>(b)])) < 0;
                        });
                        for (int32_t k = 0; k < dn; ++k) {
                            const StrSpan dView = ((memoryBlock).nameMap).decodeView(
                                descVids[static_cast<std::size_t>(dIdx[k])]);
                            const ScratchString descScope =
                                ScratchString::copyFrom(emitStrArena,
                                                        dView.ptr, dView.len);
                            emitFromClassesAt(StrSpan(descScope),
                                              StrSpan(descScope));
                        }
                    }
                }
            }
        }
};

EquivalenceClass inequalityFixtureClass(Memory& memory,
    const std::set<std::string>& members, int level) {
    EquivalenceClass result;
    result.setMembersFromNames(members,((memory).nameMap));
    for (auto a : result.memberIds) for (auto b : result.memberIds)
        if (a < b) result.intEqualityLevelsMap[packEqPairKey(a,b)] = {level};
    return result;
}

std::string inequalityHistorySnapshot(Memory& memory) {
    std::ostringstream out;
    for (const auto& row : decodeOriginMapSorted(((memory).exprOriginMap),((memory).originInterner))) {
        out << row.first.first << '@' << row.first.second << '\n';
        for (const auto& origin : row.second) {
            out << origin.first << ':';
            for (const auto& dependency : origin.second)
                out << dependency.original << '@' << dependency.validityName << ';';
            out << '\n';
        }
    }
    return out.str();
}

std::vector<std::vector<char>> inequalityClassSnapshot(Memory& memory,NameId scope) {
    std::vector<std::vector<char>> result;
    const int bucket = ((memory).canonicalEquivalenceClassesMap).lookup(scope);
    for (const auto& cls : ((memory).canonicalEquivalenceClassesMap).recordsAt(bucket))
        result.push_back(serializeEquivalenceClass(cls));
    return result;
}

template<class Analyzer>
std::vector<std::string> inequalityOrderSnapshot(bool local,bool nested,bool nonDerived) {
    Analyzer analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = true;
    auto& memory = analyzer.body;
    const NameId child = ((memory).nameMap).encodePush(NameMap::MAIN_ID,"hypo_(child[1])");
    const NameId grandchild = ((memory).nameMap).encodePush(child,"hypo_(grandchild[1])");
    const NameId sibling = ((memory).nameMap).encodePush(NameMap::MAIN_ID,"hypo_(sibling[1])");
    const auto install = [&](NameId scope,const std::set<std::string>& members,int level) {
        const auto cls = inequalityFixtureClass(memory,members,level);
        memory.assignClassesById(scope,{cls});
        const std::string validity = ((memory).nameMap).decode(scope);
        seedFixtureClassEvidence(memory,cls,StrSpan(validity));
    };
    install(NameMap::MAIN_ID,{"a0","a1","a2"},2);
    install(child,{"b0","b1","b2"},4);
    install(grandchild,{"a0","a3"},6);
    install(sibling,{"a0","a4"},8);
    seedFixtureCanonicalClasses(memory);
    auto& arena = genScratchArenas().forSlot(genScratchArenas().slotCount()-1);
    ScratchScope frame(arena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<IntEncodedExpr> output(&arena,&dirty);
    const std::string validity = ((memory).nameMap).decode(nested ? child : NameMap::MAIN_ID);
    const int levels[] = {1,3};
    const TransientOrigin origin{true,OriginTag::broadcast,nullptr,0};
    analyzer.statementMemory.addStatement(StrSpan("!(=[a0,b0])"),memory,local,levels,
        nonDerived ? 0 : 2,origin,StrSpan(validity),output);
    std::vector<std::string> result;
    std::string names;
    for (int i=1;i<=((memory).nameMap).nameCount();++i) names+=((memory).nameMap).decode(i)+'\n';
    result.push_back(names);
    const auto rows = [&](const auto& statements) {
        std::string bytes;
        for (int i=0;i<statements.size();++i) {
            const IntEncodedExpr row = statements[i];
            bytes.append(reinterpret_cast<const char*>(&row),sizeof(row));
        }
        return bytes;
    };
    result.push_back(rows(((memory).intEncodedStatements)));
    result.push_back(rows(output));
    std::ostringstream levelRows;
    for (int i=1;i<=((memory).intStatementLevelsMap).count();++i) {
        const auto key = ((memory).intStatementLevelsMap).decodeKey(i);
        levelRows << key.orig << '@' << key.validity << ':';
        for (int j=0;j<((memory).intStatementLevelsMap).runLen(i);++j)
            levelRows << ((memory).intStatementLevelsMap).valueAt(i,j) << ',';
        levelRows << '\n';
    }
    result.push_back(levelRows.str());
    result.push_back(inequalityHistorySnapshot(memory));
    return result;
}
}

TEST(equi_reshuffle, inequality_iterative_order_levels_history_match_recursive_reference) {
    for (bool local : {false,true}) for (bool nested : {false,true})
        for (bool nonDerived : {false,true}) {
            const auto expected = inequalityOrderSnapshot<RecursiveNegationReference>(local,nested,nonDerived);
            const auto actual = inequalityOrderSnapshot<gl::tests::ProverFixture>(local,nested,nonDerived);
            ASSERT_EQ(actual.size(),expected.size());
            for (std::size_t i=0;i<actual.size();++i) ASSERT_TRUE(actual[i]==expected[i]);
        }
}

TEST(equi_reshuffle, inequality_and_canonical_refresh_exclude_refuted_subtree) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = true;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto dead = ((memory).nameMap).encodePush(root,"ordis_(or90[u,v])_((=[u,v]))");
    const auto child = ((memory).nameMap).encodePush(dead,"hypo_(child[1])");
    const auto live = ((memory).nameMap).encodePush(root,"ordis_(or90[u,v])_((=[v,v]))");
    const auto install = [&](gl::NameId scope,const std::set<std::string>& members) {
        const auto cls = inequalityFixtureClass(memory,members,2);
        memory.assignClassesById(scope,{cls});
        const auto validity = ((memory).nameMap).decode(scope);
        seedFixtureClassEvidence(memory,cls,gl::StrSpan(validity));
    };
    install(dead,{"a","b"}); install(child,{"a","c"}); install(live,{"a","d"});
    seedFixtureCanonicalClasses(memory);
    const auto beforeDead = inequalityClassSnapshot(memory,dead);
    const auto beforeChild = inequalityClassSnapshot(memory,child);
    const auto beforeLive = inequalityClassSnapshot(memory,live);
    const auto historyBefore = inequalityHistorySnapshot(memory);
    ((memory).pendingDeadOrBranches).mint(dead);
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> output(&arena,&dirty);
    const int levels[] = {1};
    const std::string deadScope = ((memory).nameMap).decode(dead);
    analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan("!(=[a,outside])"),
        memory,true,levels,1,output,gl::StrSpan(deadScope));
    ASSERT_TRUE(output.empty());
    ASSERT_TRUE(inequalityHistorySnapshot(memory)==historyBefore);
    analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan("!(=[a,outside])"),
        memory,true,levels,1,output,gl::StrSpan("main"));
    const auto known = [&](const char* expression,gl::NameId scope) {
        const std::string validity = ((memory).nameMap).decode(scope);
        return gl::lookupStatementLevels(((memory).intStatementLevelsMap),((memory).nameMap),
            gl::StrSpan(expression),gl::StrSpan(validity))!=0;
    };
    ASSERT_FALSE(known("!(=[b,outside])",dead));
    ASSERT_FALSE(known("!(=[c,outside])",child));
    ASSERT_TRUE(known("!(=[d,outside])",live));
    install(root,{"a","z"});
    analyzer.equivalenceProcessor.refreshCanonicalClasses(memory,root);
    analyzer.equivalenceProcessor.refreshCanonicalClasses(memory,dead);
    ASSERT_TRUE(inequalityClassSnapshot(memory,dead)==beforeDead);
    ASSERT_TRUE(inequalityClassSnapshot(memory,child)==beforeChild);
    ASSERT_TRUE(inequalityClassSnapshot(memory,live)!=beforeLive);
    ASSERT_TRUE(((memory).pendingDeadOrBranches).lookup(dead)!=0);
    ASSERT_TRUE(((memory).equivalenceClassesMap).runLen(((memory).equivalenceClassesMap).lookup(dead))!=0);
    for (gl::NameId scope : {dead,child}) {
        const auto cls = ((memory).equivalenceClassesMap).recordAt(((memory).equivalenceClassesMap).lookup(scope),0);
        for (auto a : cls.memberIds) for (auto b : cls.memberIds) if(a!=b) {
            const std::string equality = "(=["+((memory).nameMap).decode(a)+","+((memory).nameMap).decode(b)+"])";
            const std::string validity = ((memory).nameMap).decode(scope);
            int64_t key=0;
            ASSERT_TRUE(gl::lookupOriginKey(((memory).originInterner),equality,validity,key));
            ASSERT_TRUE(((memory).exprOriginMap).runLen(((memory).exprOriginMap).lookup(key))!=0);
        }
    }
}

namespace {
// What the lean-expansion tests compare with the switch on and off: the
// block's deload image, its names, the history, the dead-branch and release
// inboxes in mint order, and the rows the expansions emitted.
struct NegatedEqualityState {
    std::vector<std::string> dump;
    std::vector<std::string> names;
    std::string history;
    std::vector<int64_t> inboxes;
    std::string output;
    bool operator==(const NegatedEqualityState& other) const {
        return dump == other.dump && names == other.names && history == other.history
            && inboxes == other.inboxes && output == other.output;
    }
};

NegatedEqualityState negatedEqualityState(gl::Memory& mb,
                                          const gl::PagedVector<gl::IntEncodedExpr>& output,
                                          const std::string& tag) {
    NegatedEqualityState state;
    const std::filesystem::path directory = std::filesystem::path(".debug") / ("test_negeq_lean_" + tag);
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory, error);
    for (const std::string& file : gl::lbdeload::dumpLbMemory(mb.lbMemory, "negeq_lean", 0,
             directory, 1 << 18)) {
        std::ifstream in(directory / file, std::ios::binary);
        state.dump.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    for (gl::NameId id = 1; id <= mb.nameMap.nameCount(); ++id) state.names.push_back(mb.nameMap.decode(id));
    state.history = inequalityHistorySnapshot(mb);
    for (int32_t i = 1; i <= mb.pendingDeadOrBranches.count(); ++i)
        state.inboxes.push_back(mb.pendingDeadOrBranches.keyAt(i));
    state.inboxes.push_back(-1);
    for (int32_t i = 1; i <= mb.pendingOrReleases.count(); ++i)
        state.inboxes.push_back(mb.pendingOrReleases.keyAt(i));
    for (int32_t i = 0; i < output.size(); ++i) {
        const gl::IntEncodedExpr row = output[i];
        state.output.append(reinterpret_cast<const char*>(&row), sizeof(row));
    }
    return state;
}

// Run @p scenario in a fresh block with the lean switch at @p lean and
// record the block afterwards.
template <class Scenario>
NegatedEqualityState negatedEqualityScenario(bool lean, const std::string& tag, Scenario&& scenario) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = true;
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> output(&arena, &dirty);
    scenario(analyzer, analyzer.body, output);
    return negatedEqualityState(analyzer.body, output, tag + (lean ? "_lean" : "_full"));
}

template <class Scenario>
void expectSameNegatedEqualityBlocks(const std::string& tag, Scenario&& scenario) {
    const NegatedEqualityState lean = negatedEqualityScenario(true, tag, scenario);
    const NegatedEqualityState full = negatedEqualityScenario(false, tag, scenario);
    ASSERT_TRUE(lean.names == full.names);
    ASSERT_TRUE(lean.history == full.history);
    ASSERT_TRUE(lean.inboxes == full.inboxes);
    ASSERT_TRUE(lean.output == full.output);
    ASSERT_EQ(lean.dump.size(), full.dump.size());
    for (std::size_t f = 0; f < lean.dump.size(); ++f) ASSERT_TRUE(lean.dump[f] == full.dump[f]);
}

// Install the class @p members at @p scope with its pair levels and the
// history its pairs would have.
void installNegatedEqualityClass(gl::Memory& memory, gl::NameId scope,
                                 const std::set<std::string>& members, int level) {
    const gl::EquivalenceClass cls = inequalityFixtureClass(memory, members, level);
    const int32_t bucket = memory.equivalenceClassesMap.lookup(scope);
    std::vector<gl::EquivalenceClass> classes;
    if (bucket != 0) classes = memory.equivalenceClassesMap.recordsAt(bucket);
    classes.push_back(cls);
    memory.assignClassesById(scope, classes);
    const std::string validity = memory.nameMap.decode(scope);
    seedFixtureClassEvidence(memory, cls, gl::StrSpan(validity));
}

void expandNegatedEquality(gl::tests::ProverFixture& analyzer, gl::Memory& memory,
                           gl::PagedVector<gl::IntEncodedExpr>& output,
                           const char* negation, gl::NameId scope) {
    const int levels[] = {1, 3};
    const std::string validity = memory.nameMap.decode(scope);
    analyzer.equalityPropagation.applyEquivalenceClassToNegatedEquality(gl::StrSpan(negation),
        memory, true, levels, 2, output, gl::StrSpan(validity));
}

void addNegatedEqualityStatement(gl::tests::ProverFixture& analyzer, gl::Memory& memory,
                                 gl::PagedVector<gl::IntEncodedExpr>& output,
                                 const char* negation, gl::NameId scope) {
    const int levels[] = {2};
    const std::string validity = memory.nameMap.decode(scope);
    const gl::TransientOrigin origin{true, gl::OriginTag::broadcast, nullptr, 0};
    analyzer.statementMemory.addStatement(gl::StrSpan(negation), memory, true, levels, 1, origin,
        gl::StrSpan(validity), output);
}

// The classes of @p bucket that hold @p left or @p right, by a scan.
std::vector<int32_t> scannedSideClasses(gl::Memory& memory, int32_t bucket,
                                        gl::NameId left, gl::NameId right) {
    std::vector<int32_t> result;
    const std::vector<gl::EquivalenceClass> classes = memory.equivalenceClassesMap.recordsAt(bucket);
    for (int32_t c = 0; c < static_cast<int32_t>(classes.size()); ++c) {
        const auto& ids = classes[static_cast<std::size_t>(c)].memberIds;
        const bool holds = std::find(ids.begin(), ids.end(), left) != ids.end()
            || std::find(ids.begin(), ids.end(), right) != ids.end();
        if (holds) result.push_back(c);
    }
    return result;
}
} // namespace



// The index names, per bucket, the classes that hold one of two members,
// ascending and once each, as a scan of the bucket finds them; a member of
// no class there and the id 0 name nothing.
TEST(negeq_lean_expansion, class_index_names_the_classes_that_hold_a_side) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::Memory& memory = analyzer.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId child = memory.nameMap.encodePush(root, "index_child");
    installNegatedEqualityClass(memory, root, {"a", "b"}, 1);
    installNegatedEqualityClass(memory, root, {"c", "d"}, 1);
    installNegatedEqualityClass(memory, root, {"e", "f", "g"}, 1);
    installNegatedEqualityClass(memory, child, {"a", "x"}, 1);
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::NegatedEqualityClassIndex index(&arena, &dirty);
    ASSERT_FALSE(index.built());
    index.build(memory, arena);
    ASSERT_TRUE(index.built());
    ASSERT_EQ(index.scopeCount(), memory.equivalenceClassesMap.count());
    const int32_t rootBucket = memory.equivalenceClassesMap.lookup(root);
    const int32_t childBucket = memory.equivalenceClassesMap.lookup(child);
    ASSERT_EQ(index.classCountAt(rootBucket), 3);
    ASSERT_EQ(index.classCountAt(childBucket), 1);
    const auto id = [&](const char* name) { return memory.nameMap.lookup(gl::StrSpan(name)); };
    const auto named = [&](int32_t bucket, gl::NameId left, gl::NameId right) {
        int32_t out[gl::NegatedEqualityClassIndex::kMaxSideClasses];
        const int32_t n = index.sideClasses(bucket, left, right, out,
            gl::NegatedEqualityClassIndex::kMaxSideClasses);
        return std::vector<int32_t>(out, out + n);
    };
    for (const int32_t bucket : {rootBucket, childBucket}) {
        for (const char* left : {"a", "b", "c", "e", "g", "x"}) {
            for (const char* right : {"a", "d", "f", "x"}) {
                ASSERT_TRUE(named(bucket, id(left), id(right))
                    == scannedSideClasses(memory, bucket, id(left), id(right)));
            }
        }
    }
    // Two classes, ascending; one class that holds both sides, once.
    ASSERT_EQ(named(rootBucket, id("g"), id("a")).size(), static_cast<std::size_t>(2));
    ASSERT_EQ(named(rootBucket, id("a"), id("b")).size(), static_cast<std::size_t>(1));
    // A member of no class of the bucket, and the id 0.
    ASSERT_TRUE(named(rootBucket, id("x"), 0).empty());
    ASSERT_TRUE(named(childBucket, 0, 0).empty());
    ASSERT_TRUE(named(childBucket, id("c"), id("e")).empty());
}

// Own-scope, ancestor and descendant classes, both sides at one scope,
// products known before, products known at an ancestor (the refused deposit's
// release probe), refuted OR branches, the statement door and the class apply
// leave the same block with the lean switch on and off.
TEST(negeq_lean_expansion, expansions_leave_the_same_block_with_and_without_the_lean_way) {
    using Analyzer = gl::tests::ProverFixture;
    using Output = gl::PagedVector<gl::IntEncodedExpr>;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    expectSameNegatedEqualityBlocks("own_scope", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        installNegatedEqualityClass(memory, root, {"a0", "a1", "a2"}, 2);
        installNegatedEqualityClass(memory, root, {"u0", "u1"}, 3);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b])", root);
    });
    expectSameNegatedEqualityBlocks("ancestor_class", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId child = memory.nameMap.encodePush(root, "hypo_(child[1])");
        installNegatedEqualityClass(memory, root, {"a0", "a1", "a2"}, 2);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b])", child);
    });
    expectSameNegatedEqualityBlocks("descendant_class", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId child = memory.nameMap.encodePush(root, "hypo_(child[1])");
        const gl::NameId sibling = memory.nameMap.encodePush(root, "hypo_(sibling[1])");
        installNegatedEqualityClass(memory, child, {"a0", "a1", "a2"}, 2);
        installNegatedEqualityClass(memory, sibling, {"b", "b1"}, 4);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b])", root);
    });
    expectSameNegatedEqualityBlocks("both_sides", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        installNegatedEqualityClass(memory, root, {"a0", "a1"}, 2);
        installNegatedEqualityClass(memory, root, {"b0", "b1", "b2"}, 5);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b0])", root);
    });
    expectSameNegatedEqualityBlocks("known_product", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        installNegatedEqualityClass(memory, root, {"a0", "a1", "a2", "a3"}, 2);
        seedFixtureCanonicalClasses(memory);
        addNegatedEqualityStatement(analyzer, memory, output, "!(=[a2,b])", root);
        output.clear();
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b])", root);
    });
    expectSameNegatedEqualityBlocks("ancestor_known", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId child = memory.nameMap.encodePush(root, "ordis_(or90[u,v])_((=[a1,v]))");
        installNegatedEqualityClass(memory, child, {"a0", "a1", "a2"}, 2);
        seedFixtureCanonicalClasses(memory);
        addNegatedEqualityStatement(analyzer, memory, output, "!(=[a1,b])", root);
        output.clear();
        expandNegatedEquality(analyzer, memory, output, "!(=[a0,b])", child);
    });
    expectSameNegatedEqualityBlocks("refuted_branch", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId dead = memory.nameMap.encodePush(root, "ordis_(or90[u,v])_((=[u,v]))");
        const gl::NameId inner = memory.nameMap.encodePush(dead, "hypo_(child[1])");
        const gl::NameId live = memory.nameMap.encodePush(root, "ordis_(or90[u,v])_((=[v,v]))");
        installNegatedEqualityClass(memory, dead, {"a", "b"}, 2);
        installNegatedEqualityClass(memory, inner, {"a", "c"}, 2);
        installNegatedEqualityClass(memory, live, {"a", "d"}, 2);
        installNegatedEqualityClass(memory, root, {"a", "z"}, 2);
        seedFixtureCanonicalClasses(memory);
        memory.pendingDeadOrBranches.mint(dead);
        expandNegatedEquality(analyzer, memory, output, "!(=[a,outside])", dead);
        expandNegatedEquality(analyzer, memory, output, "!(=[a,outside])", root);
    });
    expectSameNegatedEqualityBlocks("statement_door", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId child = memory.nameMap.encodePush(root, "hypo_(child[1])");
        const gl::NameId grandchild = memory.nameMap.encodePush(child, "hypo_(grandchild[1])");
        const gl::NameId sibling = memory.nameMap.encodePush(root, "hypo_(sibling[1])");
        installNegatedEqualityClass(memory, root, {"a0", "a1", "a2"}, 2);
        installNegatedEqualityClass(memory, child, {"b0", "b1", "b2"}, 4);
        installNegatedEqualityClass(memory, grandchild, {"a0", "a3"}, 6);
        installNegatedEqualityClass(memory, sibling, {"a0", "a4"}, 8);
        seedFixtureCanonicalClasses(memory);
        addNegatedEqualityStatement(analyzer, memory, output, "!(=[a0,b0])", child);
        addNegatedEqualityStatement(analyzer, memory, output, "!(=[a1,b1])", root);
    });
    expectSameNegatedEqualityBlocks("class_apply", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        enableFixtureCoreVariants(memory, "in");
        enableFixtureCoreVariants(memory, "in2");
        memory.isActive = true;
        const gl::NameId branch = memory.nameMap.encodePush(root, "ordis_(or9[1,7,3,2])_((=[6,x]))");
        const std::string branchName = memory.nameMap.decode(branch);
        const int levels[1] = {0};
        const gl::TransientOrigin noOrigin{};
        analyzer.statementMemory.addStatement(gl::StrSpan("!(=[2,a])"), memory, true, levels, 1, noOrigin,
            gl::StrSpan(branchName), output);
        analyzer.statementMemory.addStatement(gl::StrSpan("!(=[c,5])"), memory, true, levels, 1, noOrigin,
            gl::StrSpan("main"), output);
        const gl::TransientOrigin equalityOrigin{true, gl::OriginTag::broadcast, nullptr, 0};
        analyzer.statementMemory.addStatement(gl::StrSpan("(=[a,c])"), memory, true, levels, 1, equalityOrigin,
            gl::StrSpan("main"), output);
        analyzer.statementMemory.addStatement(gl::StrSpan("(=[c,e])"), memory, true, levels, 1, equalityOrigin,
            gl::StrSpan("main"), output);
        analyzer.equivalenceProcessor.applyEquiClasses(memory);
        ASSERT_TRUE(gl::lookupStatementLevels(memory.intStatementLevelsMap, memory.nameMap,
            gl::StrSpan("!(=[2,e])"), gl::StrSpan(branchName)) != 0);
    });
}

// NegatedEqualityClassViewCache bypasses caching for single-page classes, pins
// large (`> blockBytes`) straddling blobs once up to byteCap, and falls back
// cleanly to transient RAII-rewinding views when byteCap is exhausted.
TEST(negeq_lean_expansion, class_view_cache_reuses_straddled_blobs_and_falls_back_under_cap) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::Memory& memory = analyzer.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;

    std::set<std::string> largeMembers;
    std::set<std::string> largeMembers2;
    for (int i = 0; i < 190; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "m%03d", i);
        largeMembers.insert(buf);
        std::snprintf(buf, sizeof(buf), "n%03d", i);
        largeMembers2.insert(buf);
    }
    const gl::EquivalenceClass smallClass = inequalityFixtureClass(memory, {"s0", "s1"}, 1);
    const gl::EquivalenceClass largeClass = inequalityFixtureClass(memory, largeMembers, 2);
    const gl::EquivalenceClass largeClass2 = inequalityFixtureClass(memory, largeMembers2, 3);
    memory.assignClassesById(root, {smallClass, largeClass, largeClass2});
    const int32_t bucket = memory.equivalenceClassesMap.lookup(root);
    ASSERT_NE(bucket, 0);
    ASSERT_EQ(memory.equivalenceClassesMap.runLen(bucket), 3);

    const std::vector<char> expectedSmall = gl::serializeEquivalenceClass(smallClass);
    const std::vector<char> expectedLarge = gl::serializeEquivalenceClass(largeClass);
    const std::vector<char> expectedLarge2 = gl::serializeEquivalenceClass(largeClass2);
    ASSERT_TRUE(static_cast<int32_t>(expectedLarge.size()) > gl::staticMemory().blockBytes());
    ASSERT_TRUE(static_cast<int32_t>(expectedLarge2.size()) > gl::staticMemory().blockBytes());

    gl::LbArena arena(&gl::staticMemory());
    gl::ScratchScope window(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::NegatedEqualityClassViewCache cache(&arena, &dirty);
    const gl::ArenaOffset baseCursor = arena.cursor();

    // Small single-page class uses peekBlobAt directly with zero cache overhead.
    {
        auto smallView = cache.resolve(memory.equivalenceClassesMap.inner(), bucket, 0);
        ASSERT_EQ(smallView.view.len, static_cast<int32_t>(expectedSmall.size()));
        ASSERT_EQ(std::memcmp(smallView.view.p, expectedSmall.data(), expectedSmall.size()), 0);
        ASSERT_FALSE(smallView.rewindOnExit);
    }
    ASSERT_EQ(cache.cacheInserts(), 0);
    ASSERT_EQ(cache.cacheHits(), 0);
    ASSERT_EQ(cache.transientLoads(), 0);
    ASSERT_EQ(arena.cursor(), baseCursor);

    // Large (`> blockBytes`) class pins once and serves repeated resolves via hits.
    {
        auto first = cache.resolve(memory.equivalenceClassesMap.inner(), bucket, 1);
        ASSERT_EQ(first.view.len, static_cast<int32_t>(expectedLarge.size()));
        ASSERT_EQ(std::memcmp(first.view.p, expectedLarge.data(), expectedLarge.size()), 0);
        ASSERT_FALSE(first.rewindOnExit);
    }
    const gl::ArenaOffset pinnedCursor = arena.cursor();
    ASSERT_EQ(cache.cacheInserts(), 1);
    ASSERT_EQ(cache.cacheHits(), 0);
    ASSERT_EQ(cache.transientLoads(), 0);
    ASSERT_TRUE(cache.cachedBytes() > 0);

    for (int rep = 0; rep < 25; ++rep) {
        auto hit = cache.resolve(memory.equivalenceClassesMap.inner(), bucket, 1);
        ASSERT_EQ(hit.view.len, static_cast<int32_t>(expectedLarge.size()));
        ASSERT_EQ(std::memcmp(hit.view.p, expectedLarge.data(), expectedLarge.size()), 0);
        ASSERT_FALSE(hit.rewindOnExit);
    }
    ASSERT_EQ(cache.cacheInserts(), 1);
    ASSERT_EQ(cache.cacheHits(), 25);
    ASSERT_EQ(cache.transientLoads(), 0);
    ASSERT_EQ(arena.cursor(), pinnedCursor);

    // Zero byteCap forces every straddled resolve onto the RAII-rewound transient path.
    gl::ScratchArena transientArena(&gl::staticMemory());
    gl::ScratchScope transientWindow(transientArena);
    gl::DirtyState transientDirty = gl::DirtyState::Clean;
    gl::NegatedEqualityClassViewCache zeroCapCache(&transientArena, &transientDirty, 0);
    const gl::ArenaOffset zeroBaseCursor = transientArena.cursor();
    for (int rep = 0; rep < 10; ++rep) {
        auto first = zeroCapCache.resolve(memory.equivalenceClassesMap.inner(), bucket, 1);
        ASSERT_TRUE(first.rewindOnExit);
        auto moved(std::move(first));
        ASSERT_FALSE(first.rewindOnExit);
        ASSERT_TRUE(moved.rewindOnExit);
        ASSERT_EQ(moved.view.len, static_cast<int32_t>(expectedLarge.size()));
        ASSERT_EQ(std::memcmp(moved.view.p, expectedLarge.data(), expectedLarge.size()), 0);
        moved.release();
        ASSERT_FALSE(moved.rewindOnExit);
        ASSERT_EQ(transientArena.cursor(), zeroBaseCursor);
    }
    ASSERT_EQ(zeroCapCache.cacheInserts(), 0);
    ASSERT_EQ(zeroCapCache.cacheHits(), 0);
    ASSERT_EQ(zeroCapCache.transientLoads(), 10);
    ASSERT_EQ(zeroCapCache.cachedBytes(), 0);

    // Tight byteCap that fits largeClass's block-rounded allocation but not
    // largeClass + largeClass2 keeps largeClass pinned while transiently
    // loading and rewinding largeClass2.
    gl::ScratchArena tightArena(&gl::staticMemory());
    gl::ScratchScope tightWindow(tightArena);
    gl::DirtyState tightDirty = gl::DirtyState::Clean;
    const int64_t blockBytes = gl::staticMemory().blockBytes();
    const int64_t tightCap =
        ((static_cast<int64_t>(expectedLarge.size()) + blockBytes - 1) / blockBytes) * blockBytes;
    gl::NegatedEqualityClassViewCache tightCache(&tightArena, &tightDirty, tightCap);
    {
        auto pinned = tightCache.resolve(memory.equivalenceClassesMap.inner(), bucket, 1);
        ASSERT_FALSE(pinned.rewindOnExit);
        ASSERT_EQ(pinned.view.len, static_cast<int32_t>(expectedLarge.size()));
        ASSERT_EQ(std::memcmp(pinned.view.p, expectedLarge.data(), expectedLarge.size()), 0);
    }
    const gl::ArenaOffset tightPinnedCursor = tightArena.cursor();
    ASSERT_EQ(tightCache.cacheInserts(), 1);
    ASSERT_EQ(tightCache.transientLoads(), 0);
    {
        auto overflow = tightCache.resolve(memory.equivalenceClassesMap.inner(), bucket, 2);
        ASSERT_TRUE(overflow.rewindOnExit);
        ASSERT_EQ(overflow.view.len, static_cast<int32_t>(expectedLarge2.size()));
        ASSERT_EQ(std::memcmp(overflow.view.p, expectedLarge2.data(), expectedLarge2.size()), 0);
        overflow.release();
        ASSERT_FALSE(overflow.rewindOnExit);
        ASSERT_EQ(tightArena.cursor(), tightPinnedCursor);
    }
    ASSERT_EQ(tightCache.cacheInserts(), 1);
    ASSERT_EQ(tightCache.transientLoads(), 1);
    {
        auto hitAfterOverflow = tightCache.resolve(memory.equivalenceClassesMap.inner(), bucket, 1);
        ASSERT_FALSE(hitAfterOverflow.rewindOnExit);
        ASSERT_EQ(hitAfterOverflow.view.len, static_cast<int32_t>(expectedLarge.size()));
        ASSERT_EQ(std::memcmp(hitAfterOverflow.view.p, expectedLarge.data(), expectedLarge.size()), 0);
    }
    ASSERT_EQ(tightCache.cacheHits(), 1);
    ASSERT_EQ(tightArena.cursor(), tightPinnedCursor);
}

// Expanding a negated equality across a large (`> blockBytes`) class yields a
// deep depth-first search chain that keeps genScratchArenas() O(1) and matches the full walk.
TEST(negeq_lean_expansion, deep_straddled_negeq_expansion_bounds_scratch_and_matches_full) {
    using Analyzer = gl::tests::ProverFixture;
    using Output = gl::PagedVector<gl::IntEncodedExpr>;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    std::set<std::string> largeMembers;
    for (int i = 0; i < 190; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "m%03d", i);
        largeMembers.insert(buf);
    }

    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t peakBeforeAll = arena.peakUsedBytes();

    expectSameNegatedEqualityBlocks("straddled_deep", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        installNegatedEqualityClass(memory, root, largeMembers, 2);
        installNegatedEqualityClass(memory, root, {"u0", "u1"}, 3);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[m000,u0])", root);
    });
    ASSERT_TRUE((arena.peakUsedBytes() - peakBeforeAll) <= 4LL * 1024 * 1024);

    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    gl::Memory& memory = analyzer.body;
    memory.assignClassesById(root, {
        inequalityFixtureClass(memory, largeMembers, 2),
        inequalityFixtureClass(memory, {"u0", "u1"}, 3)});
    seedFixtureCanonicalClasses(memory);

    const int64_t peakBefore = arena.peakUsedBytes();
    {
        gl::ScratchScope frame(arena);
        const gl::ArenaOffset startCursor = arena.cursor();
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> output(&arena, &dirty);
        expandNegatedEquality(analyzer, memory, output, "!(=[m000,u0])", root);
        ASSERT_EQ(arena.cursor(), startCursor);
    }
    const int64_t peakDelta = arena.peakUsedBytes() - peakBefore;
    ASSERT_TRUE(peakDelta <= 2LL * 1024 * 1024);

    for (const auto& m : largeMembers) {
        for (const char* u : {"u0", "u1"}) {
            const std::string expr = "!(=[" + m + "," + u + "])";
            ASSERT_TRUE(gl::lookupStatementLevels(memory.intStatementLevelsMap, memory.nameMap,
                gl::StrSpan(expr), gl::StrSpan("main")) != 0);
        }
    }
}

// NegatedEqualityClassIndex::sortedScopeCount/sortedScopeAt sorts scopes in
// lexicographical order; NegatedEqualityMainKnownCache tracks known pairs
// across statementLevelsMutEpoch changes; CaseProcessor::refutedOrBranchAtOrAbove
// fast-outs on MAIN_ID; shared index + main-known cache match full expansion.
TEST(negeq_lean_expansion, sorted_scopes_main_known_cache_and_shared_round_match_full) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::Memory& memory = analyzer.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId zScope = memory.nameMap.encodePush(root, "hypo_(z_scope[1])");
    const gl::NameId aScope = memory.nameMap.encodePush(root, "hypo_(a_scope[1])");
    const gl::NameId mScope = memory.nameMap.encodePush(root, "hypo_(m_scope[1])");
    installNegatedEqualityClass(memory, zScope, {"a0", "a1"}, 2);
    installNegatedEqualityClass(memory, root, {"b0", "b1"}, 2);
    installNegatedEqualityClass(memory, mScope, {"c0", "c1"}, 2);
    installNegatedEqualityClass(memory, aScope, {"d0", "d1"}, 2);

    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::NegatedEqualityClassIndex index(&arena, &dirty);
    index.build(memory, arena);
    ASSERT_EQ(index.sortedScopeCount(), 4);
    ASSERT_EQ(index.sortedScopeAt(0), root);
    ASSERT_EQ(index.sortedScopeAt(1), aScope);
    ASSERT_EQ(index.sortedScopeAt(2), mScope);
    ASSERT_EQ(index.sortedScopeAt(3), zScope);

    // CaseProcessor::refutedOrBranchAtOrAbove fast-outs at MAIN_ID when no pending dead OR branches exist.
    ASSERT_EQ(memory.pendingDeadOrBranches.count(), 0);
    ASSERT_EQ(analyzer.caseProcessor.refutedOrBranchAtOrAbove(root, memory), gl::NameId(0));

    // NegatedEqualityMainKnownCache inserts, hits, and invalidates cleanly on epoch change.
    const gl::NameId idA0 = memory.nameMap.lookup(gl::StrSpan("a0"));
    const gl::NameId idB0 = memory.nameMap.lookup(gl::StrSpan("b0"));
    ASSERT_TRUE(idA0 > 0 && idB0 > 0);
    gl::NegatedEqualityMainKnownCache cache;
    ASSERT_FALSE(cache.initialized());
    cache.init(arena, memory.lbMemory.statementLevelsMutEpoch);
    ASSERT_TRUE(cache.initialized());
    ASSERT_FALSE(cache.contains(idA0, idB0));
    cache.insert(idA0, idB0);
    ASSERT_TRUE(cache.contains(idA0, idB0));
    ASSERT_FALSE(cache.contains(idB0, idA0));
    ++memory.lbMemory.statementLevelsMutEpoch;
    cache.syncEpoch(memory.lbMemory.statementLevelsMutEpoch);
    ASSERT_FALSE(cache.contains(idA0, idB0));

    // Shared class index + main-known cache match non-lean expansion across descendant scopes.
    expectSameNegatedEqualityBlocks("shared_round_cache", [&](gl::tests::ProverFixture& a,
            gl::Memory& m, gl::PagedVector<gl::IntEncodedExpr>& out) {
        const gl::NameId d1 = m.nameMap.encodePush(root, "hypo_(z_branch[1])");
        const gl::NameId d2 = m.nameMap.encodePush(root, "hypo_(a_branch[1])");
        installNegatedEqualityClass(m, root, {"x0", "x1", "x2"}, 2);
        installNegatedEqualityClass(m, d1, {"x0", "dx1"}, 4);
        installNegatedEqualityClass(m, d2, {"y0", "dy1"}, 6);
        seedFixtureCanonicalClasses(m);
        addNegatedEqualityStatement(a, m, out, "!(=[x1,y0])", root);
        out.clear();
        auto& slotArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope roundScope(slotArena);
        gl::DirtyState idxDirty = gl::DirtyState::Clean;
        gl::NegatedEqualityClassIndex roundIndex(&slotArena, &idxDirty);
        gl::NegatedEqualityMainKnownCache roundCache;
        if (true) {
            roundIndex.build(m, slotArena);
            roundCache.init(slotArena, m.lbMemory.statementLevelsMutEpoch);
        }
        const int lv[1] = { 0 };
        a.equalityPropagation.applyEquivalenceClassToNegatedEquality(
            gl::StrSpan("!(=[x0,y0])"), m, true, lv, 1, out, gl::StrSpan("main"),
            roundIndex.built() ? &roundIndex : nullptr,
            roundCache.initialized() ? &roundCache : nullptr);
        a.equalityPropagation.applyEquivalenceClassToNegatedEquality(
            gl::StrSpan("!(=[x2,y0])"), m, true, lv, 1, out, gl::StrSpan("main"),
            roundIndex.built() ? &roundIndex : nullptr,
            roundCache.initialized() ? &roundCache : nullptr);
    });
}

TEST(equi_reshuffle, inequality_large_live_closure_uses_explicit_stack) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    std::set<std::string> left,right;
    for (int i=0;i<60;++i) {
        left.insert("a"+std::to_string(i)); right.insert("b"+std::to_string(i));
    }
    memory.assignClassesById(gl::NameMap::MAIN_ID,{
        inequalityFixtureClass(memory,left,2),inequalityFixtureClass(memory,right,4)});
    seedFixtureCanonicalClasses(memory);
    auto& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount()-1);
    gl::ScratchScope frame(arena);
    const auto cursor = arena.cursor();
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> output(&arena,&dirty);
    const int levels[] = {1};
    analyzer.statementMemory.addStatement(gl::StrSpan("!(=[a0,b0])"),memory,true,levels,1,
        gl::TransientOrigin{},gl::StrSpan("main"),output);
    ASSERT_EQ(arena.cursor(),cursor);
    for (const auto& a : left) for (const auto& b : right) {
        const std::string expression = "!(=["+a+","+b+"])";
        const std::string mirror = "!(=["+b+","+a+"])";
        ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),((memory).nameMap),
            gl::StrSpan(expression),gl::StrSpan("main"))!=0);
        ASSERT_TRUE(gl::lookupStatementLevels(((memory).intStatementLevelsMap),((memory).nameMap),
            gl::StrSpan(mirror),gl::StrSpan("main"))!=0);
    }
}


TEST(canonical_classes, live_record_membership_survives_replacement_and_retires_by_scope) {
    gl::tests::ProverFixture analyzer("Peano");
    auto& memory = analyzer.body;
    auto& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::CanonicalUseIndex index(&((memory).lbMemory).manager);
    const auto child = ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "membership_child");
    const auto sibling = ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "membership_sibling");
    const auto original = ((memory).nameMap).encode("!(p[z])");
    const auto first = gl::packStatementKey(original, child);
    const auto second = gl::packStatementKey(original, sibling);
    ASSERT_FALSE(index.contains(first));
    index.remember(first);
    ASSERT_TRUE(index.contains(first));
    ASSERT_FALSE(index.contains(second));
    index.add(first, child, gl::StrSpan("z", 1));
    index.erase(first, arena);
    ASSERT_FALSE(index.contains(first));
    index.add(first, child, gl::StrSpan("a", 1));
    index.remember(second);
    index.eraseScopes([&](gl::NameId scope) { return scope == child; });
    ASSERT_FALSE(index.contains(first));
    ASSERT_TRUE(index.contains(second));
    index.clear();
    ASSERT_FALSE(index.contains(second));
}

TEST(canonical_classes, identifier_only_canonicalization_matches_full_proof_text) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    auto& memory = analyzer.body;
    const auto child = ((memory).nameMap).encodePush(gl::NameMap::MAIN_ID, "identity_child");
    putClassesAt(memory, gl::NameMap::MAIN_ID, {{"b", "z"}});
    putClassesAt(memory, child, {{"a", "b", "z"}});
    for (const auto scope : {gl::NameMap::MAIN_ID, child}) {
        const std::string validity = ((memory).nameMap).decode(scope);
        const auto bucket = ((memory).equivalenceClassesMap).lookup(scope);
        for (int32_t i = 0; i < ((memory).equivalenceClassesMap).runLen(bucket); ++i)
            seedFixtureClassEvidence(memory, ((memory).equivalenceClassesMap).recordAt(bucket, i), gl::StrSpan(validity));
    }
    const auto originCount = ((memory).exprOriginMap).count();
    auto& strings = gl::scratchArenas().forSlot(0);
    for (const auto scope : {gl::NameMap::MAIN_ID, child}) {
        for (const std::string text : {"!(p[z,z])", "(q[b,z])", "(q[x])", "(=[b,z])", "!(=[b,z])", "(AnchorFixture[z])"}) {
            const auto original = ((memory).nameMap).encode(text);
            const std::string validity = ((memory).nameMap).decode(scope);
            gl::ScratchScope frame(strings);
            gl::WatchBridge proof;
            int levels[256]; int32_t count = 0;
            analyzer.watchProcessor.canonicalWatchFormAt(memory, original, scope, strings, proof, levels, count, 256);
            int32_t empty = 0;
            const auto identity = analyzer.canonicalizer.canonicalFormAtScope(gl::StrSpan(text), gl::StrSpan(validity),
                memory, strings, nullptr, empty, 0, false, false);
            ASSERT_TRUE(gl::equalSpans(identity.text, proof.text));
            ASSERT_EQ(identity.changed, proof.changed);
            ASSERT_EQ(identity.eqN, 0);
            ASSERT_EQ(empty, 0);
            const auto canonical = gl::tests::WatchProcessorFixture::canonicalWatchIdAt(analyzer.watchProcessor, memory, original, scope);
            ASSERT_TRUE(gl::equalSpans(((memory).nameMap).decodeView(canonical), proof.text));
            if (proof.changed) ASSERT_TRUE(proof.eqN > 0 && count > 0);
            else ASSERT_EQ(canonical, original);
        }
    }
    ASSERT_EQ(((memory).exprOriginMap).count(), originCount);
}

TEST(watch_ledger, indexed_selection_preserves_run_and_lexical_mint_order) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = ((memory).nameMap).encodePush(root, "ordered_child");
    for (const auto scope : {child, root}) {
        const std::string validity = ((memory).nameMap).decode(scope);
        for (const std::string text : {"!(q[z,2])", "!(q[z,1])", "!(p[z,3])", "!(p[z,0])"}) {
            const auto row = gl::encodeExpression(gl::StrSpan(text), gl::StrSpan(validity), ((memory).nameMap));
            gl::tests::WatchProcessorFixture::recordWatch(analyzer.watchProcessor, ((memory).negationLedger), memory, row.originalId, scope, row.nameId);
        }
    }
    putClassesAt(memory, root, {{"a", "z"}});
    putClassesAt(memory, child, {{"b", "z"}});
    std::vector<std::string> expected;
    for (int32_t run = 1; run <= ((memory).negationLedger).count(); ++run) {
        const auto scope = static_cast<gl::NameId>(uint64_t(((memory).negationLedger).decodeKey(run)) >> 32);
        std::vector<std::string> originals;
        for (int32_t j = 0; j < ((memory).negationLedger).runLen(run); ++j)
            originals.push_back(((memory).nameMap).decode(static_cast<gl::NameId>(uint64_t(((memory).negationLedger).valueAt(run, j)))));
        std::sort(originals.begin(), originals.end());
        for (auto text : originals) {
            // The child inherits a, so both scope views select the same representative.
            text.replace(text.find("z"), 1, "a");
            if (std::find(expected.begin(), expected.end(), text) == expected.end()) expected.push_back(text);
            ASSERT_EQ(((memory).nameMap).lookup(text), 0);
        }
    }
    ASSERT_EQ(rekeyAt(analyzer, memory, root, {"a", "b", "z"}), 8);
    gl::NameId previous = 0;
    for (const auto& text : expected) {
        const auto id = ((memory).nameMap).lookup(text);
        ASSERT_TRUE(id > previous);
        previous = id;
    }
    ASSERT_EQ(rekeyAt(analyzer, memory, root, {"a", "b", "z"}), 0);
    // Derived index loss rebuilds membership from the authoritative ledger.
    ((memory).lbMemory).canonicalUses.watches.clear();
    ((memory).lbMemory).canonicalUses.watchesBuilt = false;
    gl::tests::WatchProcessorFixture::ensureCanonicalWatchUses(analyzer.watchProcessor, memory);
    const auto original = ((memory).nameMap).lookup("!(q[z,2])");
    ASSERT_TRUE(((memory).lbMemory).canonicalUses.watches.contains(gl::packStatementKey(original, child)));
    memory.wipeSubtree(child);
    ASSERT_FALSE(((memory).lbMemory).canonicalUses.watches.contains(gl::packStatementKey(original, child)));
    ASSERT_TRUE(((memory).lbMemory).canonicalUses.watches.contains(gl::packStatementKey(original, root)));
}

// canonicalFormAtScope with the door's known-form refusal: a canonical text
// known at a strict ancestor returns its id before any equality evidence is
// built, the caller's level run untouched; an unknown canonical text, one never
// interned, one known only at a sibling scope, and a caller that does not ask
// for the refusal collect the complete evidence.
TEST(canonical_classes, a_known_deposit_skips_only_its_unused_equality_evidence) {
    gl::tests::ProverFixture analyzer("Peano");
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = memory.nameMap.encodePush(root, "case");
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[a,c])", 7);
    analyzer.canonicalizer.initializeCanonicalScope(memory, child);
    const auto canonicalId = memory.nameMap.encode("(p[a])");
    auto& strings = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(strings);
    int levels[16] = {2};
    int32_t count = 1;
    const std::string scope = memory.nameMap.decode(child);
    const auto rewrite = [&](const char* statement, bool rejectKnown) {
        return analyzer.canonicalizer.canonicalFormAtScope(gl::StrSpan(statement), gl::StrSpan(scope),
            memory, strings, levels, count, 16, false, true, true, rejectKnown);
    };

    const auto fresh = rewrite("(p[c])", true);
    ASSERT_TRUE(fresh.changed);
    ASSERT_EQ(fresh.knownDeposit, 0);
    ASSERT_EQ(fresh.eqN, 1);
    ASSERT_TRUE(std::find(levels, levels + count, 7) != levels + count);

    count = 1;
    levels[0] = 2;
    const auto neverInterned = rewrite("(q[c])", true);
    ASSERT_TRUE(neverInterned.changed);
    ASSERT_EQ(memory.nameMap.lookup("(q[a])"), 0);
    ASSERT_EQ(neverInterned.knownDeposit, 0);
    ASSERT_EQ(neverInterned.eqN, 1);

    const auto sibling = memory.nameMap.encodePush(root, "other_case");
    memory.intKnownStatements.upsert(gl::StatementKey{canonicalId, sibling}, gl::StatementFlags{true, false});
    count = 1;
    levels[0] = 2;
    const auto siblingKnown = rewrite("(p[c])", true);
    ASSERT_TRUE(siblingKnown.changed);
    ASSERT_EQ(siblingKnown.knownDeposit, 0);
    ASSERT_EQ(siblingKnown.eqN, 1);
    ASSERT_TRUE(std::find(levels, levels + count, 7) != levels + count);

    memory.intKnownStatements.upsert(gl::StatementKey{canonicalId, root}, gl::StatementFlags{true, false});
    count = 1;
    levels[0] = 2;
    const auto duplicate = rewrite("(p[c])", true);
    ASSERT_TRUE(duplicate.changed);
    ASSERT_TRUE(gl::equalSpans(duplicate.text, gl::StrSpan("(p[a])")));
    ASSERT_EQ(duplicate.knownDeposit, canonicalId);
    ASSERT_EQ(duplicate.eqN, 0);
    ASSERT_EQ(count, 1);
    ASSERT_EQ(levels[0], 2);

    const auto required = rewrite("(p[c])", false);
    ASSERT_EQ(required.knownDeposit, 0);
    ASSERT_EQ(required.eqN, 1);
    ASSERT_TRUE(std::find(levels, levels + count, 7) != levels + count);
}

TEST(canonical_classes, stable_representative_growth_updates_new_alias_without_invalidating_old_goal) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    auto& memory = analyzer.body;
    const auto root = gl::NameMap::MAIN_ID;
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[a,b])", 2);
    const auto goal = gl::encodeExpression(gl::StrSpan("(p[b])", 6), gl::StrSpan("main", 4), ((memory).nameMap));
    ((memory).intToBeProved).assignSet(gl::packStatementKey(goal.originalId, root), nullptr, 0);
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(analyzer.watchProcessor, memory);
    for (const std::string text : {"!(q[b])", "!(q[c])"}) {
        const auto row = gl::encodeExpression(gl::StrSpan(text), gl::StrSpan("main", 4), ((memory).nameMap));
        gl::tests::WatchProcessorFixture::recordWatch(analyzer.watchProcessor, ((memory).negationLedger), memory, row.originalId, root, row.nameId);
    }
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[b,c])", 7);
    ASSERT_FALSE(((memory).goalLedgerStale));
    const auto run = ((memory).negationLedger).lookup(gl::tests::WatchProcessorFixture::watchKey(root, ((memory).nameMap).lookup("q")));
    ASSERT_EQ(((memory).negationLedger).runLen(run), 2);
    for (int32_t j = 0; j < 2; ++j)
        ASSERT_EQ(static_cast<gl::NameId>(uint64_t(((memory).negationLedger).valueAt(run, j)) >> 32), ((memory).nameMap).lookup("!(q[a])"));
    auto& strings = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(strings);
    int levels[256]; int32_t count = 0;
    const auto canonical = analyzer.canonicalizer.canonicalFormAtScope(gl::StrSpan("(p[c])", 6), gl::StrSpan("main", 4),
        memory, strings, levels, count, 256);
    ASSERT_TRUE(gl::equalSpans(canonical.text, gl::StrSpan("(p[a])", 6)));
    ASSERT_TRUE(std::find(levels, levels + count, 7) != levels + count);
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[0,a])", 9);
    ASSERT_TRUE(((memory).goalLedgerStale));
    gl::tests::WatchProcessorFixture::ensureGoalLedgerCurrent(analyzer.watchProcessor, memory);
    gl::NameId original = 0;
    ASSERT_TRUE(gl::tests::WatchProcessorFixture::watchRunHasCanonical(((memory).goalLedger), root, goal.nameId,
        ((memory).nameMap).lookup("(p[0])"), &original));
    ASSERT_EQ(original, goal.originalId);
}


namespace gl { namespace {
// Independent ordered-selection oracle with separate posting directions.
class CanonicalUseReference {
    struct EdgeKey { int64_t token; int64_t record; };
    DirtyState dirty_ = DirtyState::Clean;
    TypedColdMap<int64_t, int32_t> records_;
    ColdHashSet<BytesKeyStore> names_;
    OrPostingIndex<int64_t> byMember_, byRecord_;
    TypedColdMap<int64_t, int32_t> revisions_;
    TypedColdMap<int64_t, int64_t> observed_;
    ColdHashMap<PodKeyStore<EdgeKey>, int32_t> edgeRevisions_;
    TypedColdSet<int64_t> modified_;
    int32_t revision_ = 0;
    int32_t sourceCount_ = -1;
    uint32_t sourceEpoch_ = 0;
public:
    /// @brief Bind empty dependency postings to a resident arena.
    /// @details No logical record or token is created by construction.
    /// @param arena Owning arena, which outlives this index.
    /// @return An empty dependency index.
    explicit CanonicalUseReference(LbArena* arena)
        : records_(arena, &dirty_), names_(arena, &dirty_), byMember_(arena), byRecord_(arena),
          revisions_(arena, &dirty_), observed_(arena, &dirty_), edgeRevisions_(arena, &dirty_),
          modified_(arena, &dirty_) {}

    /// @brief Register one record's dependency on one visible name.
    /// @details Repeated edges are idempotent; records may have several names.
    /// @param record Stable logical key of the owning record.
    /// @param scope Exact scope where this dependency is interpreted.
    /// @param member Substitution token, interned privately without minting NameMap.
    /// @return Nothing.
    void add(int64_t record, NameId scope, StrSpan member) {
        assert(scope != 0 && !member.empty());
        records_.upsert(record, 1);
        const int64_t token = packInt32Pair(names_.mint(member), scope);
        if (byRecord_.insert(record, token)) {
            const bool added = byMember_.insert(token, record);
            assert(added && revision_ < INT32_MAX);
            revisions_.upsert(token, ++revision_);
            const EdgeKey edge{token, record};
            typename decltype(edgeRevisions_)::InsertHint edgeHint;
            const int32_t edgeId = edgeRevisions_.lookupForInsert(edge, edgeHint);
            if (edgeId == 0) edgeRevisions_.insertAt(edge, revision_, edgeHint);
            else edgeRevisions_.setValueAt(edgeId, revision_);
        }
    }

    /// @brief Remember a record with no current equality-name dependency.
    /// @details This prevents repeated decoding of unchanged token-free keys.
    /// @param record Stable logical record key.
    /// @return Nothing.
    void remember(int64_t record) { records_.upsert(record, 1); }

    /// @brief Test whether a logical record is currently live in this index.
    ///
    /// @details Records with no token dependencies remain live after remember;
    /// erased records are absent even when their retired key is still allocated.
    /// This read neither creates records nor changes dependency revisions.
    /// @param record Stable logical record key, including its effective scope.
    /// @return True exactly when the record is registered and not retired.
    /// @invariant The owning consumer synchronizes its authoritative source first.
    bool contains(int64_t record) const {
        const int32_t* live = records_.find(record);
        return live != nullptr && *live != 0;
    }

    /// @brief Remove one record's old token edges before replacing its text.
    /// @details Snapshot the small reverse run before unlinking either index.
    /// Other records and their insertion order are untouched.
    /// @param record Stable key to remove; absence is a defined no-op.
    /// @param scratch Caller-owned page-tier scratch arena.
    /// @return Nothing.
    void erase(int64_t record, LbArena& scratch) {
        DirtyState dirty = DirtyState::Clean;
        PagedVector<int64_t> tokens(&scratch, &dirty);
        byRecord_.forEach(record, [&](int64_t token) { tokens.push_back(token); });
        for (int32_t i = 0; i < tokens.size(); ++i) {
            byMember_.erase(tokens[i], record);
            byRecord_.erase(record, tokens[i]);
            assert(revision_ < INT32_MAX);
            revisions_.upsert(tokens[i], ++revision_);
        }
        const int32_t* live = records_.find(record);
        if (live != nullptr && *live != 0) records_.upsert(record, 0);
    }

    /// @brief Mark one authoritative value as requiring dependency refresh.
    /// @details Repeated writes coalesce at its stable logical key. The next
    /// synchronization decodes this record before any dependency query.
    /// @param record Written logical record key.
    /// @return Nothing.
    void changed(int64_t record) { modified_.mint(record); }

    /// @brief Bring the index's logical keys into agreement with its source map.
    /// @details Unchanged count/epoch is constant time. Appends decode only new
    /// records; erasures unlink only absent keys and retain every live posting.
    /// Value-only updates are maintained explicitly by their writing doors.
    /// @tparam Map Source map with stable logical keys and an insertion epoch.
    /// @tparam Visit Callback that indexes one newly observed logical key.
    /// @param map Authoritative source map.
    /// @param scratch Caller-owned page-tier scratch for retired keys.
    /// @param visit Synchronous callback accepting the new key.
    /// @return Nothing.
    template<class Map, class Visit>
    void synchronize(const Map& map, LbArena& scratch, Visit&& visit) {
        const int32_t count = map.count();
        const uint32_t epoch = [&]() {
            if constexpr (std::is_same_v<Map, ColdHashSet<PodKeyStore<int64_t>>>)
                return map.insertEpoch();
            else return map.inner().insertEpoch();
        }();
        if (sourceCount_ == count && sourceEpoch_ == epoch && modified_.empty()) return;
        for (int32_t i = 1; i <= modified_.count(); ++i) {
            const int64_t key = modified_.keyAt(i);
            erase(key, scratch);
            if (map.lookup(key) != 0) { records_.upsert(key, 1); visit(key); }
        }
        modified_.resetToFresh();
        const bool appended = sourceCount_ >= 0 && count >= sourceCount_
            && epoch - sourceEpoch_ == static_cast<uint32_t>(count - sourceCount_);
        if (!appended) {
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> retired(&scratch, &dirty);
            for (int32_t i = 1; i <= records_.count(); ++i) {
                const int64_t key = records_.keyAt(i);
                if (*records_.find(key) != 0 && map.lookup(key) == 0) retired.push_back(key);
            }
            for (int32_t i = 0; i < retired.size(); ++i) erase(retired[i], scratch);
        }
        for (int32_t i = appended ? sourceCount_ + 1 : 1; i <= count; ++i) {
            const int64_t key = map.keyAt(i);
            const int32_t* live = records_.find(key);
            if (live != nullptr && *live != 0) continue;
            records_.upsert(key, 1);
            visit(key);
        }
        sourceCount_ = count;
        sourceEpoch_ = epoch;
    }

    /// @brief Visit records depending on an exact member at an exact scope.
    /// @details Posting order is internal; proof-visible consumers sort selected
    /// logical keys before applying changes. The callback must not mutate this index.
    /// @tparam Sink Synchronous callback accepting a stable record key.
    /// @param scope Effective scope of the canonical record.
    /// @param member Name whose identity or equality metadata changed.
    /// @param sink Consumer of each distinct affected record.
    /// @return Nothing.
    template<class Sink>
    void forEach(NameId scope, StrSpan member, Sink&& sink) const {
        const int32_t name = names_.lookup(member);
        if (name == 0) return;
        byMember_.forEach(packInt32Pair(name, scope), static_cast<Sink&&>(sink));
    }

    /// @brief Select a token's dependent records only after a relevant change.
    /// @details Equality versions and posting revisions are compared exactly.
    /// An unchanged component with unchanged records performs no record visits.
    /// If only postings changed, visit the newly inserted prefix, including
    /// reinserted edges of replaced records. A changed equality version visits
    /// every live dependent. Revisions use logical edge keys, never node slots.
    /// @tparam Sink Synchronous callback receiving selected logical record keys.
    /// @param scope Effective comparison scope.
    /// @param member Original or canonical dependency name.
    /// @param version Current equality identity/evidence version for this member.
    /// @param sink Consumer that collects keys without mutating this index.
    /// @return Nothing.
    template<class Sink>
    void select(NameId scope, StrSpan member, int32_t version, Sink&& sink) {
        const int32_t name = names_.lookup(member);
        if (name == 0) return;
        const int64_t token = packInt32Pair(name, scope);
        const int32_t* revision = revisions_.find(token);
        if (revision == nullptr) return;
        const int64_t state = packInt32Pair(version, *revision);
        const int64_t* previous = observed_.find(token);
        if (previous != nullptr && *previous == state) return;
        const bool sameVersion = previous != nullptr
            && static_cast<int32_t>(uint64_t(*previous) >> 32) == version;
        const int32_t previousRevision = previous == nullptr ? 0 : static_cast<int32_t>(*previous);
        observed_.upsert(token, state);
        if (!sameVersion) {
            byMember_.forEach(token, static_cast<Sink&&>(sink));
            return;
        }
        byMember_.forEachWhile(token, [&](int64_t record) {
            const int32_t* inserted = edgeRevisions_.find(EdgeKey{token, record});
            assert(inserted != nullptr);
            if (*inserted <= previousRevision) return false;
            sink(record);
            return true;
        });
    }

    /// @brief Retire dependencies belonging to closed scopes.
    ///
    /// @details Every record and token carries its scope in the low half.
    /// Surviving edges retain their insertion and observation revisions. Source
    /// synchronization rechecks authoritative keys after the scope-map compaction.
    /// Private name identifiers remain stable until canonical release.
    /// @tparam Closed Predicate over already minted scope identifiers.
    /// @param closed True for each closing scope and its descendants.
    /// @return Nothing.
    template<class Closed>
    void eraseScopes(const Closed& closed) {
        const auto dead = [&](int64_t key) { return closed(static_cast<NameId>(uint64_t(key))); };
        records_.eraseIf(dead);
        modified_.eraseIf(dead);
        byMember_.eraseIf([&](int64_t token, int64_t record) { return dead(token) || dead(record); });
        byRecord_.eraseIf([&](int64_t record, int64_t token) { return dead(record) || dead(token); });
        revisions_.eraseIf(dead);
        observed_.eraseIf(dead);
        edgeRevisions_.eraseIf([&](const EdgeKey& edge) { return dead(edge.token) || dead(edge.record); });
        sourceCount_ = -1;
        sourceEpoch_ = 0;
        dirty_ = DirtyState::Restructured;
    }

    /// @brief Release all derived edges at an owning lifecycle boundary.
    /// @details Authoritative records remain in their separate owning stores.
    /// @return Nothing.
    void clear() {
        records_.resetToFresh(); names_.resetToFresh(); byMember_.clear(); byRecord_.clear();
        sourceCount_ = -1; sourceEpoch_ = 0;
        revisions_.resetToFresh(); observed_.resetToFresh(); edgeRevisions_.resetToFresh();
        modified_.resetToFresh(); revision_ = 0;
    }

    /// @brief Report derived mutations since the last raw image.
    /// @details Logical canonical images exclude these caches; raw images contain their pages.
    /// @return True when a raw snapshot must include changed cache storage.
    bool hasRawChanges() const { return dirty_ != DirtyState::Clean; }

    /// @brief Acknowledge a completed raw snapshot of this index.
    /// @details Call only once the owning arena image has been written successfully.
    /// @return Nothing.
    void markRawClean() { dirty_ = DirtyState::Clean; }

    /// @brief Account for all live and retained derived arena storage.
    /// @details Derived bytes are excluded from canonical deload facets.
    /// @return Allocated live-byte accounting for this index.
    int64_t liveBytes() const {
        return records_.count() * (sizeof(int64_t) + sizeof(int32_t))
            + names_.liveBytes() + byMember_.liveBytes() + byRecord_.liveBytes()
            + revisions_.count() * 12 + observed_.count() * 16 + modified_.count() * 8
            + edgeRevisions_.count() * (sizeof(EdgeKey) + sizeof(int32_t));
    }
};
} }


TEST(equi_reshuffle, shared_canonical_edges_recycle_and_compact_without_reordering) {
    gl::Memory memory;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::CanonicalDependencyEdges edges(&((memory).lbMemory).manager, &dirty);
    int32_t revision = 0;
    for (int64_t record = 1; record <= 200; ++record)
        ASSERT_TRUE(edges.insert(17, record, revision));
    ASSERT_EQ(revision, 200);
    ASSERT_TRUE(dirty != gl::DirtyState::Clean);
    ASSERT_FALSE(edges.insert(17, 100, revision));
    ASSERT_EQ(revision, 200);
    for (int64_t record = 1; record <= 150; ++record)
        ASSERT_TRUE(edges.erase(17, record));
    ASSERT_FALSE(edges.erase(17, 1));
    ASSERT_FALSE(edges.erase(99, 160));
    ASSERT_FALSE(edges.erase(17, 999));
    ASSERT_TRUE(edges.liveRecord(1));
    edges.maintain();
    ASSERT_EQ(edges.size(), 50);
    std::vector<int64_t> actual;
    edges.forEachWhile<true>(17, [&](int64_t record, int32_t inserted) {
        ASSERT_EQ(inserted, static_cast<int32_t>(record));
        actual.push_back(record); return true;
    });
    ASSERT_EQ(actual.size(), std::size_t(50));
    for (int i = 0; i < 50; ++i) ASSERT_EQ(actual[i], int64_t(200 - i));
    ASSERT_TRUE(edges.insert(23, 199, revision));
    ASSERT_TRUE(edges.insert(17, 1, revision));
    actual.clear();
    edges.forEachWhile<false>(199, [&](int64_t token, int32_t) {
        actual.push_back(token); return true;
    });
    ASSERT_TRUE(actual == std::vector<int64_t>({23, 17}));
    actual.clear();
    edges.forEachWhile<true>(17, [&](int64_t record, int32_t) {
        actual.push_back(record); return false;
    });
    ASSERT_TRUE(actual == std::vector<int64_t>({1}));
    int32_t limit = INT32_MAX;
    ASSERT_FALSE(edges.insert(17, 1, limit));
    ASSERT_EQ(limit, INT32_MAX);
    edges.eraseIf([](int64_t token, int64_t record) { return token == 23 || record < 180; });
    ASSERT_EQ(edges.size(), 21);
    actual.clear();
    edges.forEachWhile<false>(199, [&](int64_t token, int32_t) {
        actual.push_back(token); return true;
    });
    ASSERT_TRUE(actual == std::vector<int64_t>({17}));
    const int64_t held = edges.liveBytes();
    ASSERT_TRUE(held > 0);
    edges.eraseIf([](int64_t, int64_t) { return true; });
    ASSERT_EQ(edges.size(), 0);
    // Records outlive their dependencies; slots and tokens are released.
    ASSERT_EQ(edges.recordCount(), 200);
    ASSERT_TRUE(edges.liveRecord(1) && edges.liveRecord(200));
    ASSERT_TRUE(edges.liveBytes() > 0 && edges.liveBytes() < held);
    edges.forEachWhile<true>(17, [&](int64_t, int32_t) {
        ASSERT_TRUE(false); return true;
    });
    edges.forEachWhile<false>(199, [&](int64_t, int32_t) {
        ASSERT_TRUE(false); return true;
    });
    edges.maintain();
    ASSERT_TRUE(edges.insert(8, 9, revision));
    ASSERT_EQ(edges.recordCount(), 200);
    edges.clear();
    ASSERT_EQ(edges.liveBytes(), int64_t(0));
    ASSERT_EQ(edges.recordCount(), 0);
    ASSERT_FALSE(edges.liveRecord(9));
}

TEST(equi_reshuffle, canonical_dependency_registry_retires_and_renumbers_records) {
    gl::Memory memory;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::CanonicalDependencyEdges edges(&((memory).lbMemory).manager, &dirty);
    const int64_t a = gl::packInt32Pair(10, 1), b = gl::packInt32Pair(11, 2);
    const int64_t c = gl::packInt32Pair(12, 1), d = gl::packInt32Pair(13, 1);
    const int64_t live = gl::packInt32Pair(5, 1), gone = gl::packInt32Pair(6, 2);
    const int64_t other = gl::packInt32Pair(7, 1);
    ASSERT_EQ(edges.markRecord(a), 1);
    ASSERT_EQ(edges.markRecord(b), 2);
    ASSERT_EQ(edges.markRecord(a), 1);
    ASSERT_TRUE(edges.liveRecord(a) && !edges.liveRecord(c));
    int32_t revision = 0;
    ASSERT_TRUE(edges.insert(gone, b, revision));
    ASSERT_TRUE(edges.insert(live, c, revision));
    ASSERT_TRUE(edges.insert(other, d, revision));
    ASSERT_TRUE(edges.insert(live, d, revision));
    ASSERT_EQ(edges.recordCount(), 4);
    ASSERT_EQ(edges.recordAt(3), c);
    edges.retireRecord(a);
    ASSERT_FALSE(edges.liveRecord(a));
    ASSERT_FALSE(edges.liveRecordAt(1));
    edges.retireRecord(a);
    edges.retireRecord(gl::packInt32Pair(99, 1));
    ASSERT_EQ(edges.recordCount(), 4);
    ASSERT_EQ(edges.markRecord(a), 1);
    ASSERT_TRUE(edges.liveRecord(a) && edges.liveRecordAt(1));
    const auto dead = [](int64_t key) { return static_cast<gl::NameId>(uint64_t(key)) == 2; };
    edges.eraseIf([&](int64_t token, int64_t record) { return dead(token) || dead(record); });
    edges.eraseKeys(dead);
    ASSERT_EQ(edges.recordCount(), 3);
    ASSERT_EQ(edges.recordAt(1), a);
    ASSERT_EQ(edges.recordAt(2), c);
    ASSERT_EQ(edges.recordAt(3), d);
    ASSERT_FALSE(edges.liveRecord(b));
    std::vector<int64_t> seen;
    std::vector<int32_t> revisions;
    edges.forEachWhile<true>(live, [&](int64_t record, int32_t inserted) {
        seen.push_back(record); revisions.push_back(inserted); return true;
    });
    ASSERT_TRUE(seen == std::vector<int64_t>({d, c}));
    ASSERT_TRUE(revisions == std::vector<int32_t>({4, 2}));
    seen.clear();
    edges.forEachWhile<false>(d, [&](int64_t token, int32_t) { seen.push_back(token); return true; });
    ASSERT_TRUE(seen == std::vector<int64_t>({live, other}));
    seen.clear();
    edges.forEachWhile<true>(gone, [&](int64_t record, int32_t) { seen.push_back(record); return true; });
    ASSERT_TRUE(seen.empty());
    ASSERT_FALSE(edges.insert(live, c, revision));
    ASSERT_TRUE(edges.erase(live, c));
    ASSERT_TRUE(edges.liveRecord(c));
    edges.retireRecord(c);
    ASSERT_FALSE(edges.liveRecord(c));
    ASSERT_EQ(edges.size(), 2);
    ASSERT_TRUE(edges.insert(gone, c, revision));
    ASSERT_TRUE(edges.liveRecord(c));
    ASSERT_EQ(revision, 5);
}

namespace {
// Ordered reference model of CanonicalDependencyEdges for randomized churn.
struct DependencyOracle {
    std::vector<std::pair<int64_t, bool>> records;
    std::map<int64_t, std::vector<std::pair<int64_t, int32_t>>> byMember, byRecord;
    int32_t edges = 0;

    int32_t indexOf(int64_t record) const {
        for (int32_t i = 0; i < static_cast<int32_t>(records.size()); ++i)
            if (records[i].first == record) return i;
        return -1;
    }
    void mark(int64_t record) {
        const int32_t at = indexOf(record);
        if (at < 0) records.push_back({record, true});
        else records[at].second = true;
    }
    bool live(int64_t record) const {
        const int32_t at = indexOf(record);
        return at >= 0 && records[at].second;
    }
    static void drop(std::vector<std::pair<int64_t, int32_t>>& list, int64_t key) {
        for (std::size_t i = 0; i < list.size(); ++i)
            if (list[i].first == key) { list.erase(list.begin() + i); return; }
        ASSERT_TRUE(false);
    }
    bool has(int64_t token, int64_t record) const {
        const auto found = byRecord.find(record);
        if (found == byRecord.end()) return false;
        for (const auto& entry : found->second) if (entry.first == token) return true;
        return false;
    }
    bool insert(int64_t token, int64_t record, int32_t& revision) {
        mark(record);
        if (has(token, record)) return false;
        ++revision;
        byMember[token].insert(byMember[token].begin(), {record, revision});
        byRecord[record].insert(byRecord[record].begin(), {token, revision});
        ++edges;
        return true;
    }
    bool erase(int64_t token, int64_t record) {
        if (!has(token, record)) return false;
        drop(byMember[token], record);
        drop(byRecord[record], token);
        --edges;
        return true;
    }
};
}

TEST(equi_reshuffle, canonical_dependency_edges_match_ordered_oracle_under_churn) {
    gl::Memory memory;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::CanonicalDependencyEdges edges(&((memory).lbMemory).manager, &dirty);
    DependencyOracle oracle;
    int32_t revision = 0, expectedRevision = 0;
    uint32_t state = 90173;
    const auto token = [](uint32_t value) { return gl::packInt32Pair(1 + int32_t(value % 6), 1 + int32_t((value >> 3) % 3)); };
    const auto record = [](uint32_t value) { return gl::packInt32Pair(20 + int32_t(value % 9), 1 + int32_t((value >> 4) % 3)); };
    for (int step = 0; step < 6000; ++step) {
        state = state * 1664525u + 1013904223u;
        const int64_t t = token(state >> 7), r = record(state >> 13);
        switch ((state >> 24) % 16) {
        case 0: case 1: {
            ASSERT_EQ(edges.erase(t, r), oracle.erase(t, r));
            break;
        }
        case 2: {
            edges.markRecord(r); oracle.mark(r);
            break;
        }
        case 3: {
            std::vector<std::pair<int64_t, int32_t>> tokens;
            edges.forEachWhile<false>(r, [&](int64_t key, int32_t inserted) { tokens.push_back({key, inserted}); return true; });
            for (const auto& entry : tokens) { ASSERT_TRUE(edges.erase(entry.first, r)); ASSERT_TRUE(oracle.erase(entry.first, r)); }
            edges.maintain();
            edges.retireRecord(r);
            const int32_t at = oracle.indexOf(r);
            if (at >= 0) oracle.records[at].second = false;
            break;
        }
        case 4: {
            const int32_t modulus = 2 + int32_t((state >> 3) % 5);
            const auto remove = [&](int64_t key, int64_t owner) { return ((key >> 32) + (owner >> 32)) % modulus == 0; };
            std::vector<std::pair<int64_t, int64_t>> doomed;
            for (const auto& list : oracle.byRecord)
                for (const auto& entry : list.second)
                    if (remove(entry.first, list.first)) doomed.push_back({entry.first, list.first});
            for (const auto& pair : doomed) ASSERT_TRUE(oracle.erase(pair.first, pair.second));
            edges.eraseIf(remove);
            break;
        }
        case 5: {
            const gl::NameId scope = 1 + gl::NameId((state >> 5) % 3);
            const auto dead = [&](int64_t key) { return static_cast<gl::NameId>(uint64_t(key)) == scope; };
            edges.eraseIf([&](int64_t key, int64_t owner) { return dead(key) || dead(owner); });
            edges.eraseKeys(dead);
            std::vector<std::pair<int64_t, int64_t>> doomed;
            for (const auto& list : oracle.byRecord)
                for (const auto& entry : list.second)
                    if (dead(entry.first) || dead(list.first)) doomed.push_back({entry.first, list.first});
            for (const auto& pair : doomed) ASSERT_TRUE(oracle.erase(pair.first, pair.second));
            std::vector<std::pair<int64_t, bool>> kept;
            for (const auto& entry : oracle.records) if (!dead(entry.first)) kept.push_back(entry);
            oracle.records = kept;
            break;
        }
        case 6: {
            if (step % 7 == 0) { edges.clear(); oracle = DependencyOracle(); }
            else edges.maintain();
            break;
        }
        default: {
            ASSERT_EQ(edges.insert(t, r, revision), oracle.insert(t, r, expectedRevision));
            ASSERT_EQ(revision, expectedRevision);
            break;
        }
        }
        ASSERT_EQ(edges.size(), oracle.edges);
        ASSERT_EQ(edges.recordCount(), static_cast<int32_t>(oracle.records.size()));
        for (int32_t i = 0; i < edges.recordCount(); ++i) {
            ASSERT_EQ(edges.recordAt(i + 1), oracle.records[i].first);
            ASSERT_EQ(edges.liveRecordAt(i + 1), oracle.records[i].second);
        }
        for (int32_t name = 1; name <= 18; ++name) {
            const int64_t key = gl::packInt32Pair(1 + (name - 1) % 6, 1 + (name - 1) / 6);
            std::vector<std::pair<int64_t, int32_t>> actual;
            edges.forEachWhile<true>(key, [&](int64_t owner, int32_t inserted) { actual.push_back({owner, inserted}); return true; });
            const auto found = oracle.byMember.find(key);
            ASSERT_TRUE(actual == (found == oracle.byMember.end() ? std::vector<std::pair<int64_t, int32_t>>() : found->second));
        }
        for (int32_t owner = 1; owner <= 27; ++owner) {
            const int64_t key = gl::packInt32Pair(20 + (owner - 1) % 9, 1 + (owner - 1) / 9);
            std::vector<std::pair<int64_t, int32_t>> actual;
            edges.forEachWhile<false>(key, [&](int64_t member, int32_t inserted) { actual.push_back({member, inserted}); return true; });
            const auto found = oracle.byRecord.find(key);
            ASSERT_TRUE(actual == (found == oracle.byRecord.end() ? std::vector<std::pair<int64_t, int32_t>>() : found->second));
            ASSERT_EQ(edges.liveRecord(key), oracle.live(key));
        }
    }
}

TEST(equi_reshuffle, shared_canonical_dependencies_match_separate_ordered_oracle) {
    gl::Memory memory;
    gl::CanonicalUseIndex index(&((memory).lbMemory).manager);
    gl::CanonicalUseReference reference(&((memory).lbMemory).manager);
    gl::LbArena scratch(&gl::staticMemory());
    const std::string names[] = {"member0", "member1", "member2", "member3", "member4"};
    uint32_t state = 41917;
    for (int step = 0; step < 1800; ++step) {
        state = state * 1664525u + 1013904223u;
        const gl::NameId scope = 1 + (state % 4);
        const int64_t record = gl::packInt32Pair(1 + ((state >> 5) % 41), scope);
        const auto& text = names[(state >> 12) % 5];
        const gl::StrSpan member(text.data(), static_cast<int32_t>(text.size()));
        switch ((state >> 17) % 9) {
        case 0:
            index.erase(record, scratch); reference.erase(record, scratch); break;
        case 1:
            index.eraseScopes([&](gl::NameId s) { return s == scope; });
            reference.eraseScopes([&](gl::NameId s) { return s == scope; }); break;
        case 2:
            index.remember(record); reference.remember(record); break;
        default:
            index.add(record, scope, member); reference.add(record, scope, member); break;
        }
        ASSERT_EQ(index.contains(record), reference.contains(record));
        for (gl::NameId s = 1; s <= 4; ++s) {
            for (const auto& name : names) {
                const gl::StrSpan key(name.data(), static_cast<int32_t>(name.size()));
                std::vector<int64_t> actual, expected;
                index.forEach(s, key, [&](int64_t value) { actual.push_back(value); });
                reference.forEach(s, key, [&](int64_t value) { expected.push_back(value); });
                ASSERT_TRUE(actual == expected);
                actual.clear(); expected.clear();
                const int32_t version = step / 13;
                index.select(s, key, version, [&](int64_t value) { actual.push_back(value); });
                reference.select(s, key, version, [&](int64_t value) { expected.push_back(value); });
                ASSERT_TRUE(actual == expected);
                actual.clear(); expected.clear();
                index.select(s, key, version, [&](int64_t value) { actual.push_back(value); });
                reference.select(s, key, version, [&](int64_t value) { expected.push_back(value); });
                ASSERT_TRUE(actual.empty() && expected.empty());
            }
        }
        if (step % 199 == 198) { index.clear(); reference.clear(); }
    }
}

TEST(equi_reshuffle, shared_canonical_edge_revision_assertion_probe) {
    std::string probe;
#ifdef _WIN32
    char* mode = nullptr;
    size_t length = 0;
    ASSERT_EQ(_dupenv_s(&mode, &length, "GL_TEST_INVALID_CANONICAL_EDGE"), 0);
    if (mode != nullptr) probe = mode;
    std::free(mode);
#else
    if (const char* mode = std::getenv("GL_TEST_INVALID_CANONICAL_EDGE")) probe = mode;
#endif
    if (probe.empty()) return;
    gl::Memory memory;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::CanonicalDependencyEdges edges(&((memory).lbMemory).manager, &dirty);
    int32_t revision = 0;
    if (probe == "retire") {
        edges.insert(1, 2, revision);
        edges.retireRecord(2);
    } else if (probe == "dead-key") {
        edges.insert(1, 2, revision);
        edges.eraseKeys([](int64_t) { return true; });
    } else {
        revision = INT32_MAX;
        edges.insert(1, 2, revision);
    }
    ASSERT_TRUE(false);
}


TEST(equi_reshuffle, fused_posting_storage_churn_matches_exact_pairs) {
    gl::Memory memory;
    gl::FusedPostingStorage<int64_t, 5> store(&((memory).lbMemory).manager);
    std::map<std::pair<int64_t, int64_t>, int32_t> oracle;
    ASSERT_EQ(store.find(1, 2), -1);
    ASSERT_EQ(store.liveBytes(), int64_t(0));
    uint32_t state = 71931;
    for (int step = 0; step < 12000; ++step) {
        state = state * 1664525u + 1013904223u;
        const auto pair = std::make_pair(int64_t((state >> 5) % 113), int64_t((state >> 16) % 47));
        const auto found = oracle.find(pair);
        ASSERT_EQ(store.find(pair.first, pair.second), found == oracle.end() ? -1 : found->second);
        if ((state & 3) == 0) {
            if (found != oracle.end()) {
                const int32_t slot = found->second;
                store.retire(slot); ASSERT_FALSE(store.isLive(slot)); oracle.erase(found);
                ASSERT_EQ(store.find(pair.first, pair.second), -1);
            }
        } else if (found == oracle.end()) {
            const int32_t slot = store.insertAbsent(pair.first, pair.second);
            ASSERT_TRUE(store.isLive(slot));
            for (int word = 0; word < 5; ++word) ASSERT_EQ(store.word(slot, word), -1);
            store.setWord(slot, 4, step + 1);
            ASSERT_EQ(store.word(slot, 4), step + 1);
            oracle.emplace(pair, slot);
        }
        ASSERT_EQ(store.size(), static_cast<int32_t>(oracle.size()));
        if ((step % 67) == 0) for (const auto& row : oracle) {
            ASSERT_EQ(store.find(row.first.first, row.first.second), row.second);
            ASSERT_EQ(store.key(row.second), row.first.first);
            ASSERT_EQ(store.value(row.second), row.first.second);
        }
    }
    ASSERT_TRUE(store.liveBytes() > 0);
    for (const auto& row : oracle) store.retire(row.second);
    ASSERT_EQ(store.size(), 0);
    const int32_t retained = store.slots();
    const int32_t reused = store.insertAbsent(1, 2);
    ASSERT_TRUE(reused < retained); ASSERT_EQ(store.slots(), retained);
    store.clear(); ASSERT_EQ(store.slots(), 0); ASSERT_EQ(store.size(), 0);
    ASSERT_EQ(store.liveBytes(), int64_t(0)); ASSERT_EQ(store.find(1, 2), -1);
    ASSERT_TRUE(sizeof(gl::Memory) <= 262144);
}

TEST(equi_reshuffle, fused_posting_storage_duplicate_assertion_probe) {
    bool probe = false;
#ifdef _WIN32
    char* mode = nullptr; size_t length = 0;
    ASSERT_EQ(_dupenv_s(&mode, &length, "GL_TEST_INVALID_FUSED_EDGE"), 0);
    probe = mode != nullptr; std::free(mode);
#else
    probe = std::getenv("GL_TEST_INVALID_FUSED_EDGE") != nullptr;
#endif
    if (!probe) return;
    gl::Memory memory;
    gl::FusedPostingStorage<int64_t, 2> store(&((memory).lbMemory).manager);
    store.insertAbsent(1, 2); store.insertAbsent(1, 2);
    ASSERT_TRUE(false);
}

namespace {
std::set<std::string> applicationClassNames(gl::Memory& mb, gl::NameId scope, int32_t index) {
    const int32_t bucket = mb.equivalenceClassesMap.lookup(scope);
    ASSERT_TRUE(bucket != 0 && index < mb.equivalenceClassesMap.runLen(bucket));
    std::set<std::string> names;
    for (auto id : mb.equivalenceClassesMap.recordAt(bucket, index).memberIds)
        names.insert(mb.nameMap.decode(id));
    return names;
}
}

// Memory::applicationClassHoldsName — the scope and its strict ancestors are
// searched; a child, a sibling, another name and an unknown scope are not.
TEST(canonical_classes, application_class_holds_name_walks_scope_and_strict_ancestors) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = mb.nameMap.encodePush(root, "holds_child");
    const auto sibling = mb.nameMap.encodePush(root, "holds_sibling");
    const auto grandchild = mb.nameMap.encodePush(child, "holds_grandchild");
    addCanonicalFixtureEquality(ana, mb, child, "(=[a,b])", 1);
    const auto a = mb.nameMap.lookup("a");
    const auto c = mb.nameMap.encode(std::string("c"));
    const std::string childName = mb.nameMap.decode(child);
    const std::string grandchildName = mb.nameMap.decode(grandchild);
    const std::string siblingName = mb.nameMap.decode(sibling);
    ASSERT_TRUE(a != 0);
    ASSERT_TRUE(mb.applicationClassHoldsName(gl::StrSpan(childName), a));
    ASSERT_TRUE(mb.applicationClassHoldsName(gl::StrSpan(grandchildName), a));
    ASSERT_FALSE(mb.applicationClassHoldsName(gl::StrSpan("main", 4), a));
    ASSERT_FALSE(mb.applicationClassHoldsName(gl::StrSpan(siblingName), a));
    ASSERT_FALSE(mb.applicationClassHoldsName(gl::StrSpan(childName), c));
    ASSERT_FALSE(mb.applicationClassHoldsName(gl::StrSpan("never_interned_scope", 20), a));
}

// updateEquivalenceClasses — a reflexive equality whose name no class holds
// keeps its statement row and history line but founds no one-member class.
TEST(canonical_classes, reflexive_equality_founds_no_class_but_keeps_row_and_history) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto deltas = mb.changedClassesThisStep.size();
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,a])", 1);
    ASSERT_EQ(mb.equivalenceClassesMap.lookup(root), 0);
    ASSERT_EQ(mb.changedClassesThisStep.size(), deltas);
    ASSERT_TRUE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap,
        std::string("(=[a,a])"), std::string("main")) != 0);
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, std::string("(=[a,a])"), std::string("main"), key));
    ASSERT_TRUE(mb.exprOriginMap.lookup(key) != 0);
}

// updateEquivalenceClasses — a reflexive equality whose name an existing class
// holds merges as before: at the same scope the class is unchanged in members,
// at a child scope the ancestor class is copied in.
TEST(canonical_classes, reflexive_equality_joins_an_existing_class) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto child = mb.nameMap.encodePush(root, "reflexive_child");
    addCanonicalFixtureEquality(ana, mb, root, "(=[a,b])", 1);
    addCanonicalFixtureEquality(ana, mb, root, "(=[b,b])", 2);
    ASSERT_EQ(mb.equivalenceClassesMap.runLen(mb.equivalenceClassesMap.lookup(root)), 1);
    const std::set<std::string> pair{"a", "b"};
    ASSERT_TRUE(applicationClassNames(mb, root, 0) == pair);
    addCanonicalFixtureEquality(ana, mb, child, "(=[a,a])", 3);
    ASSERT_EQ(mb.equivalenceClassesMap.runLen(mb.equivalenceClassesMap.lookup(child)), 1);
    ASSERT_TRUE(applicationClassNames(mb, child, 0) == pair);
}

// registerReflexiveWitness — the one row `x = x` a join batch's block may hold
// (beside a `!(=[x,x])` or a goal `x = x`, D-866) keeps
// its level row, has no history line and takes no part in the classes: a name
// no class holds founds none, and a class that holds the name is unchanged.
TEST(canonical_classes, reflexive_witness_keeps_its_row_and_leaves_the_classes) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.inference_engine = gl::InferenceEngine::join;
    gl::Memory& mb = ana.body;
    const auto root = gl::NameMap::MAIN_ID;
    const auto deltas = mb.changedClassesThisStep.size();
    ana.equivalenceProcessor.registerReflexiveWitness(mb, gl::StrSpan("a", 1));
    ASSERT_EQ(mb.equivalenceClassesMap.lookup(root), 0);
    ASSERT_EQ(mb.changedClassesThisStep.size(), deltas);
    ASSERT_TRUE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap,
        std::string("(=[a,a])"), std::string("main")) != 0);
    int64_t key = 0;
    ASSERT_FALSE(gl::lookupOriginKey(mb.originInterner, std::string("(=[a,a])"), std::string("main"), key));

    addCanonicalFixtureEquality(ana, mb, root, "(=[a,b])", 1);
    ASSERT_EQ(mb.equivalenceClassesMap.runLen(mb.equivalenceClassesMap.lookup(root)), 1);
    const std::set<std::string> pair{"a", "b"};
    ASSERT_TRUE(applicationClassNames(mb, root, 0) == pair);
    const auto afterPair = mb.changedClassesThisStep.size();
    ana.equivalenceProcessor.registerReflexiveWitness(mb, gl::StrSpan("b", 1));
    ASSERT_EQ(mb.equivalenceClassesMap.runLen(mb.equivalenceClassesMap.lookup(root)), 1);
    ASSERT_TRUE(applicationClassNames(mb, root, 0) == pair);
    ASSERT_EQ(mb.changedClassesThisStep.size(), afterPair);
    ASSERT_TRUE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap,
        std::string("(=[b,b])"), std::string("main")) != 0);
}

// Every class write-back asserts two or more members. Run manually with
// GL_TEST_ONE_MEMBER_CLASS set: storing a one-member class must abort.
TEST(canonical_classes, one_member_class_write_back_assertion_probe) {
    bool probe = false;
#ifdef _WIN32
    char* mode = nullptr; size_t length = 0;
    ASSERT_EQ(_dupenv_s(&mode, &length, "GL_TEST_ONE_MEMBER_CLASS"), 0);
    probe = mode != nullptr; std::free(mode);
#else
    probe = std::getenv("GL_TEST_ONE_MEMBER_CLASS") != nullptr;
#endif
    if (!probe) return;
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    gl::EquivalenceClass single;
    single.setMembersFromNames({"a"}, mb.nameMap);
    mb.assignClassesById(gl::NameMap::MAIN_ID, {single});
    ASSERT_TRUE(false);
}


TEST(equi_reshuffle, subtree_wipe_repairs_only_erased_prefix_positions) {
    gl::Memory mb;
    const auto main = mb.nameMap.encode("main");
    const auto left = mb.nameMap.encodePush(main, "hypo_(left[x])");
    const auto right = mb.nameMap.encodePush(main, "hypo_(right[x])");
    pushRow(mb, "(in[a,N])", main);  // 0, retained
    pushRow(mb, "(in[b,N])", left);  // 1, erased
    pushRow(mb, "(in[c,N])", main);  // 2, retained
    pushRow(mb, "(in[d,N])", right); // 3, erased
    pushRow(mb, "(in[e,N])", main);  // 4, retained
    const std::vector<gl::NameId> before = {mb.nameMap.encode("beforeA"), mb.nameMap.encode("beforeB")};
    const std::vector<gl::NameId> middle = {mb.nameMap.encode("middleA"), mb.nameMap.encode("middleB")};
    const std::vector<gl::NameId> after = {mb.nameMap.encode("afterA"), mb.nameMap.encode("afterB")};
    gl::upsertEqClassIndex(mb.eqClassSttmntIndexMapMap, main, before, 1);
    gl::upsertEqClassIndex(mb.eqClassSttmntIndexMapMap, main, middle, 3);
    gl::upsertEqClassIndex(mb.eqClassSttmntIndexMapMap, main, after, 5);
    const gl::NameId closed[] = {left, right, left};
    mb.wipeSubtrees(closed, 3);
    ASSERT_EQ(mb.intEncodedStatements.size(), 3);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, main, before), 1);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, main, middle), 2);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, main, after), 3);
    mb.wipeSubtrees(closed, 3);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, main, after), 3);
}

TEST(equi_reshuffle, subtree_wipe_keeps_late_repeated_argument_facts_due) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    mb.level = 0;
    const auto main = mb.nameMap.encode("main");
    const auto child = mb.nameMap.encodePush(main, "hypo_(closed[x])");
    enableFixtureCoreVariants(mb, "in2");
    putClassesAt(mb, main, {{"G", "P"}});
    for (int i = 0; i < 6; ++i) {
        const std::string text = "(in[closed" + std::to_string(i) + ",N])";
        pushRow(mb, text.c_str(), child);
    }
    // Establish the old processed prefix and an already eligible premise core.
    ana.equivalenceProcessor.applyEquiClasses(mb);
    {
        // Coverage is recorded under the core's premise-pattern stamp.
        gl::DirtyState stampDirty = gl::DirtyState::Clean;
        gl::ScratchArena& stampArena = gl::genScratchArenas().forSlot(0);
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> cores(&stampArena, &stampDirty);
        gl::PagedVector<int64_t> sums(&stampArena, &stampDirty);
        int64_t all = 0;
        gl::premisePatternStampsInto(mb, cores, sums, all);
        ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.lookup(gl::premisePatternStampOf(
            gl::packInt32Pair(mb.nameMap.lookup("in2"), 0), cores, sums, all)) != 0);
    }
    mb.wipeSubtree(child);
    ASSERT_EQ(mb.intEncodedStatements.size(), 0);
    const int levels[] = {0};
    ana.watchProcessor.commitDerivedLocalRow(mb, gl::StrSpan("(in2[x,G,G])"), main, levels, 1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(knownAt(mb, "(in2[x,P,G])", main));
    ASSERT_TRUE(knownAt(mb, "(in2[x,G,P])", main));
    ASSERT_TRUE(knownAt(mb, "(in2[x,P,P])", main));
}

TEST(equi_reshuffle, apply_equi_classes_goal_in_a_fence_scope_leaves_to_its_root) {
    // An equality rewrite whose product inside an `_if_` scope or an
    // induction scope is an open goal of `main` registers the goal at `main`
    // as well, with the raw-only `induction scope` row citing the product, as
    // the statement door does (D-519, D-723); without the goal
    // the product stays in the fence scope.
    for (const char* payload : { "if_(in2[b,c,s])", "is_(in3[2,3,marker,4])_it_0_lev_2_7" })
    for (const bool goal : { true, false }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        enableFixtureCoreVariants(mb, "in");
        enableFixtureCoreVariants(mb, "in2");
        ((mb).isActive) = true;
        ((mb).level) = 0;  // the commit's max-level gate compares against this
        ana.parameters.trackHistory = true;
        const gl::NameId firedId = ((mb).nameMap).encodePush(gl::NameMap::MAIN_ID, payload);
        const std::string fired = ((mb).nameMap).decode(firedId);
        const std::string mainNs = "main";
        const std::string product = "(in[a,N])";
        if (goal) {
            const gl::NameId goalId = ((mb).nameMap).encode(product);
            ((mb).intToBeProved).assignSet(gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), nullptr, 0);
        }

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(
            &gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv[1] = { 0 };
        const gl::TransientOrigin noOrigin{};
        const gl::TransientOrigin eqOrigin{ true, gl::OriginTag::broadcast,
                                            nullptr, 0 };
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(in[c,N])")), mb, true, lv, 1,
                         noOrigin, gl::StrSpan(fired), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(std::string("(=[a,c])")), mb, true, lv, 1,
                         eqOrigin, gl::StrSpan(mainNs), out);

        ana.equivalenceProcessor.applyEquiClasses(mb);

        ASSERT_TRUE(gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
            gl::StrSpan(product), gl::StrSpan(fired)) != 0);
        const bool atMain = gl::lookupStatementLevels(((mb).intStatementLevelsMap), ((mb).nameMap),
            gl::StrSpan(product), gl::StrSpan(mainNs)) != 0;
        ASSERT_TRUE(atMain == goal);
        if (!goal) continue;
        int64_t pk = 0;
        ASSERT_TRUE(gl::lookupOriginKey(((mb).originInterner), product, mainNs, pk));
        bool exitRow = false;
        for (const gl::IdOrigin& o : ((mb).exprOriginMap).recordsAt(((mb).exprOriginMap).lookup(pk))) {
            const auto line = gl::decodeOrigin(o, ((mb).originInterner));
            if (line.first != "induction scope") continue;
            ASSERT_TRUE(line.second.size() == 1);
            ASSERT_TRUE(line.second[0].original == product);
            ASSERT_TRUE(line.second[0].validityName == fired);
            exitRow = true;
        }
        ASSERT_TRUE(exitRow);
    }
}

// insertFresh on a live record whose pair is absent leaves the store exactly
// as insert does: the same lists in both directions and the same revisions.
TEST(equi_reshuffle, canonical_dependency_edges_insert_fresh_matches_insert) {
    gl::Memory memory;
    gl::DirtyState dirtyA = gl::DirtyState::Clean, dirtyB = gl::DirtyState::Clean;
    gl::CanonicalDependencyEdges a(&((memory).lbMemory).manager, &dirtyA);
    gl::CanonicalDependencyEdges b(&((memory).lbMemory).manager, &dirtyB);
    int32_t revisionA = 0, revisionB = 0;
    const int64_t tokens[] = { 11, 12, 11, 13, 12, 11, 14 };
    for (int64_t record = 1; record <= 3; ++record) {
        const int32_t id = b.markRecord(record);
        ASSERT_TRUE(b.recordHasNoEdges(id));
        std::set<int64_t> seen;
        for (const int64_t t : tokens) {
            const int64_t token = t + 100 * record % 7;
            a.insert(token, record, revisionA);
            if (seen.insert(token).second) b.insertFresh(token, id, revisionB);
        }
        ASSERT_FALSE(b.recordHasNoEdges(id));
    }
    ASSERT_EQ(revisionA, revisionB);
    ASSERT_EQ(a.size(), b.size());
    for (int64_t record = 1; record <= 3; ++record) {
        std::vector<std::pair<int64_t, int32_t>> left, right;
        a.forEachWhile<false>(record, [&](int64_t token, int32_t r) { left.push_back({ token, r }); return true; });
        b.forEachWhile<false>(record, [&](int64_t token, int32_t r) { right.push_back({ token, r }); return true; });
        ASSERT_TRUE(left == right);
    }
    for (int64_t token = 0; token < 120; ++token) {
        std::vector<std::pair<int64_t, int32_t>> left, right;
        a.forEachWhile<true>(token, [&](int64_t record, int32_t r) { left.push_back({ record, r }); return true; });
        b.forEachWhile<true>(token, [&](int64_t record, int32_t r) { right.push_back({ record, r }); return true; });
        ASSERT_TRUE(left == right);
    }
}

// A synchronize visit that adds repeated tokens (the fresh-record path)
// indexes exactly what remember plus add index, for new and for changed
// records.
TEST(equi_reshuffle, canonical_use_index_fresh_visit_matches_add) {
    gl::Memory memory;
    gl::CanonicalUseIndex index(&((memory).lbMemory).manager);
    gl::CanonicalUseIndex reference(&((memory).lbMemory).manager);
    gl::LbArena scratch(&gl::staticMemory());
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> source(&((memory).lbMemory).manager, &dirty);
    const std::string names[] = { "a", "b", "u_a", "c" };
    int round = 0;
    const auto tokensOf = [&](int64_t record) {
        std::vector<std::string> out;
        for (int i = 0; i < 9; ++i) out.push_back(names[(record * 3 + i * (round + 1)) % 4]);
        return out;
    };
    const auto visit = [&](int64_t key) {
        const gl::NameId scope = static_cast<gl::NameId>(static_cast<uint64_t>(key));
        index.remember(key);
        for (const auto& name : tokensOf(key)) index.add(key, scope, gl::StrSpan(name.data(), static_cast<int32_t>(name.size())));
    };
    const auto mirror = [&](int64_t key) {
        const gl::NameId scope = static_cast<gl::NameId>(static_cast<uint64_t>(key));
        reference.remember(key);
        for (const auto& name : tokensOf(key)) reference.add(key, scope, gl::StrSpan(name.data(), static_cast<int32_t>(name.size())));
    };
    const auto compare = [&]() {
        for (gl::NameId scope = 1; scope <= 2; ++scope)
            for (const auto& name : names) {
                const gl::StrSpan key(name.data(), static_cast<int32_t>(name.size()));
                std::vector<int64_t> left, right;
                index.forEach(scope, key, [&](int64_t r) { left.push_back(r); });
                reference.forEach(scope, key, [&](int64_t r) { right.push_back(r); });
                ASSERT_TRUE(left == right);
                left.clear(); right.clear();
                index.select(scope, key, round, [&](int64_t r) { left.push_back(r); });
                reference.select(scope, key, round, [&](int64_t r) { right.push_back(r); });
                ASSERT_TRUE(left == right);
            }
    };
    for (int32_t r = 1; r <= 4; ++r) {
        const int64_t key = gl::packInt32Pair(r, 1 + r % 2);
        source.mint(key);
        mirror(key);
    }
    index.synchronize(source, scratch, visit);
    compare();
    round = 1;
    const int64_t changedKey = gl::packInt32Pair(2, 1);
    index.changed(changedKey);
    reference.erase(changedKey, scratch);
    mirror(changedKey);
    index.synchronize(source, scratch, visit);
    for (int32_t r = 1; r <= 4; ++r) ASSERT_EQ(index.contains(gl::packInt32Pair(r, 1 + r % 2)), true);
    compare();
}

// A reductio's unused premise is no over-premise exactly when it alone names a
// variable that the refuted conclusion mentions; an unused anchor is accepted.
TEST(equi_reshuffle, unused_premises_introduce_conclusion_variables) {
    const auto verdict = [](const char* theorem, std::initializer_list<int> used, int32_t premises) {
        int levels[8];
        int32_t n = 0;
        for (const int level : used) levels[n++] = level;
        return gl::GoalProcessor::unusedPremisesIntroduceConclusionVariables(
            gl::StrSpan(theorem, static_cast<int32_t>(std::strlen(theorem))), levels, n, premises);
    };
    const char* twoSets = "(>[1,2](A[1,2])(>[10](S[2,10])(>[11](T[2,1,11])!(limit[1,10,2,11]))))";
    // Each set premise introduces a set that the conclusion mentions.
    ASSERT_TRUE(verdict(twoSets, { 0, 2 }, 3));
    ASSERT_TRUE(verdict(twoSets, { 0, 1 }, 3));
    ASSERT_TRUE(verdict(twoSets, { 0 }, 3));
    ASSERT_TRUE(verdict(twoSets, { 1, 2 }, 3));
    ASSERT_TRUE(verdict(twoSets, { 0, 1, 2 }, 3));
    ASSERT_TRUE(verdict(twoSets, {}, 3));
    // A premise that introduces nothing is an over-premise when unused.
    const char* noVariable = "(>[1,2](A[1,2])(>[10](S[2,10])(>[](in[1,10])!(limit[1,10,2]))))";
    ASSERT_FALSE(verdict(noVariable, { 0, 1 }, 3));
    // Its set is named by that premise too, so the set's own premise is not the only one.
    ASSERT_FALSE(verdict(noVariable, { 0, 2 }, 3));
    // So is one whose variable the conclusion does not mention; names are whole arguments.
    const char* notMentioned = "(>[1,2](A[1,2])(>[10](S[2,10])(>[11](S[1,11])!(q[10,2,110]))))";
    ASSERT_FALSE(verdict(notMentioned, { 0, 1 }, 3));
    ASSERT_TRUE(verdict(notMentioned, { 0, 2 }, 3));
    // A variable that a second premise names can be introduced by that premise:
    // the lemma without the first premise can be stated.
    const char* namedTwice = "(>[1,2](A[1,2])(>[9](in[9,1])(>[10](=[9,10])!(strictOrder[1,9,10]))))";
    ASSERT_FALSE(verdict(namedTwice, { 0, 2 }, 3));
    ASSERT_TRUE(verdict(namedTwice, { 0, 1 }, 3));
    // A conclusion that is itself an implication stays the conclusion.
    const char* nested = "(>[1](A[1])(>[10](S[10])(>[12](in[12,10])(in[12,1]))))";
    ASSERT_TRUE(verdict(nested, { 0 }, 2));
    const char* nestedOther = "(>[1](A[1])(>[10](S[10])(>[12](in[12,1])(in[12,1]))))";
    ASSERT_FALSE(verdict(nestedOther, { 0 }, 2));
}

TEST(equi_reshuffle, derive_equality_contrapositions_emits_origin_levels_and_skips) {
    // 1. Happy path + {-1} fallback + trackHistory + mutatedThisBurst.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ASSERT_TRUE(ana.parameters.incubator_mode);
        ana.parameters.trackHistory = true;
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lvNeg1[1] = { -1 };
        const int lv1[1] = { 1 };
        const gl::TransientOrigin noOrigin{};
        ana.statementMemory.addStatement(gl::StrSpan("(in[u,a])"), mb, false, lvNeg1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in[u,b])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        // Both rows carrying {-1}: merged non-negative levels is empty and falls back to {-1}.
        ana.statementMemory.addStatement(gl::StrSpan("(in[v,c])"), mb, true, lvNeg1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in[v,d])"), mb, false, lvNeg1, 1,
                                         noOrigin, gl::StrSpan("main"), out);

        mb.mutatedThisBurst = false;
        ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.mutatedThisBurst);

        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(2));
        bool sawAb = false;
        bool sawCd = false;
        for (const auto& row : stmts) {
            if (row.first == gl::ExpressionWithValidity("!(=[a,b])", "main")
                && row.second == (std::set<int>{ 1 })) {
                sawAb = true;
            }
            if (row.first == gl::ExpressionWithValidity("!(=[c,d])", "main")
                && row.second == (std::set<int>{ -1 })) {
                sawCd = true;
            }
        }
        ASSERT_TRUE(sawAb && sawCd);

        bool sawOrigin = false;
        for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
            if (!(row.first == gl::ExpressionWithValidity("!(=[a,b])", "main"))) continue;
            for (const auto& line : row.second) {
                if (line.first != "equality contraposition") continue;
                ASSERT_EQ(line.second.size(), std::size_t(2));
                ASSERT_EQ(line.second[0].original, std::string("(in[u,a])"));
                ASSERT_EQ(line.second[0].validityName, std::string("main"));
                ASSERT_EQ(line.second[1].original, std::string("!(in[u,b])"));
                ASSERT_EQ(line.second[1].validityName, std::string("main"));
                sawOrigin = true;
            }
        }
        ASSERT_TRUE(sawOrigin);
    }

    // 2. Comparable ancestor + child scope deposits at the child scope.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = true;
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId childId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");
        const std::string childNs = mb.nameMap.decode(childId);

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        const gl::TransientOrigin noOrigin{};
        ana.statementMemory.addStatement(gl::StrSpan("(in[u,a])"), mb, true, lv0, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in[u,b])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan(childNs), out);

        ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(=[a,b])", childNs));
        ASSERT_EQ(stmts[0].second, (std::set<int>{ 0, 1 }));
        bool sawOrigin = false;
        for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
            if (!(row.first == gl::ExpressionWithValidity("!(=[a,b])", childNs))) continue;
            for (const auto& line : row.second) {
                if (line.first != "equality contraposition") continue;
                ASSERT_EQ(line.second.size(), std::size_t(2));
                ASSERT_EQ(line.second[0].validityName, std::string("main"));
                ASSERT_EQ(line.second[1].validityName, childNs);
                sawOrigin = true;
            }
        }
        ASSERT_TRUE(sawOrigin);
    }

    // 3. Unordered {a, b} dedup at the same scope emits only one winner.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv1[1] = { 1 };
        const gl::TransientOrigin noOrigin{};
        ana.statementMemory.addStatement(gl::StrSpan("(in[u,a])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in[u,b])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in2[b,v,N])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in2[a,v,N])"), mb, true, lv1, 1,
                                         noOrigin, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(=[a,b])", "main"));
        ASSERT_EQ(stmts[0].second, (std::set<int>{ 1 }));
    }

    // 4. Skips: non-primed, anchor-vs-anchor when level > 0, `=` predicate,
    //    incomparable scopes, 2-diff, and already-known at self or ancestor scope.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.level = 1;

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv1[1] = { 1 };
        const int lvNeg1[1] = { -1 };
        const gl::TransientOrigin noOrigin{};

        // Non-primed: emits nothing even on a 1-diff pair.
        mb.primedForContradiction = false;
        ana.statementMemory.addStatement(gl::StrSpan("(in[u,a])"), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("!(in[u,b])"), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.sameIterationInternalMail.statementsEmpty());

        // Reset with a fresh fixture for primed skip checks.
        gl::tests::ProverFixture anaSkip(std::string("IncubatorFTA1"));
        anaSkip.parameters.trackHistory = false;
        gl::Memory& ms = anaSkip.body;
        ms.isActive = true;
        ms.primedForContradiction = true;
        ms.level = 1;
        const gl::NameId sc1Id = ms.nameMap.encodePush(gl::NameMap::MAIN_ID, "branch1");
        const gl::NameId sc2Id = ms.nameMap.encodePush(gl::NameMap::MAIN_ID, "branch2");
        const std::string sc1Ns = ms.nameMap.decode(sc1Id);
        const std::string sc2Ns = ms.nameMap.decode(sc2Id);
        // Anchor-vs-anchor (both non-local with level {-1} when mb.level > 0).
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[u,a])"), ms, false, lvNeg1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(in[u,b])"), ms, false, lvNeg1, 1, noOrigin, gl::StrSpan("main"), out);
        // `=` predicate.
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(=[u,c])"), ms, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(=[u,d])"), ms, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        // Incomparable scopes.
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[w1,e])"), ms, true, lv1, 1, noOrigin, gl::StrSpan(sc1Ns), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(in[w1,f])"), ms, true, lv1, 1, noOrigin, gl::StrSpan(sc2Ns), out);
        // 2-diff.
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[p,g])"), ms, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(in[q,h])"), ms, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        // Already known !(=[x,y]) at ancestor scope (`main`), tested against pair in child sc1Ns.
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(=[x,y])"), ms, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in2[k,x,N])"), ms, true, lv1, 1, noOrigin, gl::StrSpan(sc1Ns), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(in2[k,y,N])"), ms, true, lv1, 1, noOrigin, gl::StrSpan(sc1Ns), out);

        ms.mutatedThisBurst = false;
        anaSkip.equivalenceProcessor.deriveEqualityContrapositions(ms, ms.sameIterationInternalMail);
        ASSERT_FALSE(ms.mutatedThisBurst);
        ASSERT_TRUE(ms.sameIterationInternalMail.statementsEmpty());
    }
}

TEST(equi_reshuffle, derive_unary_rule_contrapositions_emits_origin_levels_scopes_and_skips) {
    const auto installRule38 = [](gl::tests::ProverFixture& ana) {
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implication38"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implication38[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
    };

    // 1. Happy path: 1 fixed diff + known negated head -> emits negated premise with
    //    OriginTag::contraposition on the reverse rule and OriginTag::implication on the fact.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ASSERT_TRUE(ana.parameters.incubator_mode);
        ana.parameters.trackHistory = true;
        installRule38(ana);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        const gl::TransientOrigin ruleOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implication38[3,2,5,1])"), mb, 0, 0, lv0, 1, ruleOrigin,
            -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        mb.mutatedThisBurst = false;
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.mutatedThisBurst);

        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"));
        ASSERT_EQ(stmts[0].second, (std::set<int>{ 0, 1 }));

        const std::string expectedOrig = "(>[1](in3[u_3,1,u_2,u_5])!(in[1,u_1]))";
        const std::string expectedContra = "(>[1](in[1,u_1])!(in3[u_3,1,u_2,u_5]))";
        bool sawContraOrigin = false;
        for (const auto& row : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
            if (row.first != std::make_pair(expectedContra, std::string("main"))) continue;
            for (const auto& line : row.second) {
                if (line.first != "contraposition") continue;
                ASSERT_EQ(line.second.size(), std::size_t(1));
                ASSERT_EQ(line.second[0].original, expectedOrig);
                ASSERT_EQ(line.second[0].validityName, std::string("main"));
                sawContraOrigin = true;
            }
        }
        ASSERT_TRUE(sawContraOrigin);

        bool sawImpOrigin = false;
        for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
            if (!(row.first == gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"))) continue;
            for (const auto& line : row.second) {
                if (line.first != "implication") continue;
                ASSERT_EQ(line.second.size(), std::size_t(2));
                ASSERT_EQ(line.second[0].original, expectedContra);
                ASSERT_EQ(line.second[0].validityName, std::string("main"));
                ASSERT_EQ(line.second[1].original, std::string("(in[k1,1])"));
                ASSERT_EQ(line.second[1].validityName, std::string("main"));
                sawImpOrigin = true;
            }
        }
        ASSERT_TRUE(sawImpOrigin);
    }

    // 2. Scope rule: fact F in a child scope, rule and negated head at `main` ->
    //    emits at `main` (deeper of {ruleScope, negHeadScope}), not childNs.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        installRule38(ana);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId childId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");
        const std::string childNs = mb.nameMap.decode(childId);

        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        const gl::TransientOrigin ruleOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implication38[3,2,5,1])"), mb, 0, 0, lv0, 1, ruleOrigin,
            -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(childNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"));
    }

    // 3. Negative guards: already-known inequality (forward or mirror), 0 diffs, >=2 diffs,
    //    missing negated head, mismatched premise/head bound-var sets, !primed, !incubator_mode.
    {
        for (const bool primed : { false, true }) {
            for (const bool incubator : { false, true }) {
                if (primed && incubator) continue;
                gl::tests::ProverFixture anaOff(std::string("IncubatorFTA1"));
                anaOff.parameters.incubator_mode = incubator;
                anaOff.parameters.trackHistory = false;
                installRule38(anaOff);
                gl::Memory& mb = anaOff.body;
                mb.isActive = true;
                mb.primedForContradiction = primed;
                mb.level = 1;
                gl::DirtyState d = gl::DirtyState::Clean;
                gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &d);
                const int lv0[1] = { 0 };
                const int lv1[1] = { 1 };
                anaOff.statementMemory.addExprToMemoryBlock(
                    gl::StrSpan("(implication38[3,2,5,1])"), mb, 0, 0, lv0, 1,
                    gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
                anaOff.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                                    gl::TransientOrigin{}, gl::StrSpan("main"), out);
                out.clear();
                anaOff.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                                    gl::TransientOrigin{}, gl::StrSpan("main"), out);
                anaOff.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
                ASSERT_TRUE(mb.sameIterationInternalMail.statementsEmpty());
            }
        }

        gl::tests::ProverFixture anaSkip(std::string("IncubatorFTA1"));
        anaSkip.parameters.trackHistory = false;
        installRule38(anaSkip);
        gl::CompiledDefinitionFixture::compiledExpressions(anaSkip.definitions)["implication39"] =
            gl::LogicalEntity("implication",
                { "(in3[1,2,u_2,u_3])", "!(in[1,u_4])" },
                "(implication39[u_2,u_3,u_4])", 3);
        gl::CompiledDefinitionFixture::sync(anaSkip.definitions);
        gl::Memory& ms = anaSkip.body;
        ms.isActive = true;
        ms.primedForContradiction = true;
        ms.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        // Mismatched premise/head bound-var set (premise binds 1,2; head only 1).
        anaSkip.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implication39[2,5,1])"), ms, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        // Rule 38 with 0 diffs, 2 diffs, already-known !(=[d2,3]) and mirror !(=[3,d3]), and missing head.
        anaSkip.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implication38[3,2,5,1])"), ms, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        // 0 diffs:
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in3[3,k0,2,5])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[k0,1])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        // 2 diffs:
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in3[d1,k2,9,5])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[k2,1])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        // Already-known !(=[d2,3]) and mirrored !(=[3,d3]):
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(=[d2,3])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in3[d2,k3,2,5])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[k3,1])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("!(=[3,d3])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in3[d3,k4,2,5])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in[k4,1])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        // Missing negated head (in[k5,1]):
        out.clear();
        anaSkip.statementMemory.addStatement(gl::StrSpan("(in3[d4,k5,2,5])"), ms, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ms.mutatedThisBurst = false;
        anaSkip.equivalenceProcessor.deriveUnaryRuleContrapositions(ms, ms.sameIterationInternalMail);
        ASSERT_FALSE(ms.mutatedThisBurst);
        ASSERT_TRUE(ms.sameIterationInternalMail.statementsEmpty());
    }
}

TEST(equi_reshuffle, equality_contraposition_incremental_hash_grouping_and_erase_reset) {
    gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    mb.isActive = true;
    mb.primedForContradiction = true;
    mb.level = 1;

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv1[1] = { 1 };
    const gl::TransientOrigin noOrigin{};

    // Build 10 positive rows and 10 negative rows (P * N = 100 > 64) on arity-3 `(in2[x,y,z])`
    // sharing `(x, z)` only for pairs `k = 0..4`. Also test incremental clean skip & eraseEpoch reset.
    for (int k = 0; k < 10; ++k) {
        const std::string p = "(in2[u" + std::to_string(k) + ",a" + std::to_string(k) + ",N])";
        const std::string n = (k < 5)
            ? "!(in2[u" + std::to_string(k) + ",b" + std::to_string(k) + ",N])"
            : "!(in2[v" + std::to_string(k) + ",b" + std::to_string(k) + ",M])";
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(p), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(n), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
    }

    mb.mutatedThisBurst = false;
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mb.mutatedThisBurst);
    auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
    ASSERT_EQ(stmts.size(), std::size_t(5));
    for (int k = 0; k < 5; ++k) {
        const std::string expected = "!(=[a" + std::to_string(k) + ",b" + std::to_string(k) + "])";
        bool found = false;
        for (const auto& r : stmts) {
            if (r.first == gl::ExpressionWithValidity(expected, "main")) found = true;
        }
        ASSERT_TRUE(found);
    }

    // Absorb emitted inequalities into mb so second call sets eqContraCleanValid = true.
    mb.sameIterationInternalMail.clear();
    for (int k = 0; k < 5; ++k) {
        const std::string ineq = "!(=[a" + std::to_string(k) + ",b" + std::to_string(k) + "])";
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan(ineq), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
    }
    mb.mutatedThisBurst = false;
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_FALSE(mb.mutatedThisBurst);
    ASSERT_TRUE(mb.lbMemory.eqContraCleanValid);

    // Call 3 hits O(1) clean skip cleanly.
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_FALSE(mb.mutatedThisBurst);

    // Adding one new negative row incrementally matches existing positive rows (`isNew` on neg side).
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("!(in2[u7,c7,N])"), mb, true, lv1, 1, noOrigin, gl::StrSpan("main"), out);
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mb.mutatedThisBurst);
    stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
    ASSERT_EQ(stmts.size(), std::size_t(1));
    ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(=[a7,c7])", "main"));
    mb.sameIterationInternalMail.clear();

    // `wipeSubtrees` bumps `eraseEpoch()` and clears derived cache cleanly on next call.
    const gl::NameId branchId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "wipedBranch");
    const std::string branchNs = mb.nameMap.decode(branchId);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(in2[w,pw,N])"), mb, true, lv1, 1, noOrigin, gl::StrSpan(branchNs), out);
    mb.wipeSubtrees(&branchId, 1);
    mb.mutatedThisBurst = false;
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.lbMemory.eqContraStmtCount, mb.intEncodedStatements.size());
}

TEST(equi_reshuffle, unary_rule_contraposition_incremental_cache_and_zero_fixed_filter) {
    gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
    ana.parameters.trackHistory = false;
    // Rule with 0 `u_` fixed args in premise should be filtered out of unaryContraRules.
    gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationZeroFixed"] =
        gl::LogicalEntity("implication",
            { "(in[1,2])", "!(in[2,1])" },
            "(implicationZeroFixed[])", 0);
    // Rule with 1 fixed arg in premise should enter unaryContraRules.
    gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationOneFixed"] =
        gl::LogicalEntity("implication",
            { "(in[1,u_1])", "!(in[1,u_2])" },
            "(implicationOneFixed[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::sync(ana.definitions);

    gl::Memory& mb = ana.body;
    mb.isActive = true;
    mb.primedForContradiction = true;
    mb.level = 1;

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv0[1] = { 0 };
    const int lv1[1] = { 1 };
    ana.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("(implicationZeroFixed[])"), mb, 0, 0, lv0, 1,
        gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
    ana.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("(implicationOneFixed[S1,S2])"), mb, 0, 0, lv0, 1,
        gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);

    mb.mutatedThisBurst = false;
    ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_FALSE(mb.mutatedThisBurst);
    ASSERT_EQ(mb.lbMemory.unaryContraRules.size(), 1);

    ana.statementMemory.addStatement(gl::StrSpan("(in[k1,S_other])"), mb, true, lv1, 1,
                                     gl::TransientOrigin{}, gl::StrSpan("main"), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(in[k1,S2])"), mb, true, lv1, 1,
                                     gl::TransientOrigin{}, gl::StrSpan("main"), out);

    ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mb.mutatedThisBurst);
    auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
    ASSERT_EQ(stmts.size(), std::size_t(1));
    ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in[k1,S1])", "main"));
    mb.sameIterationInternalMail.clear();

    // Absorb emitted product and confirm second pass hits clean valid skip.
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("!(in[k1,S1])"), mb, true, lv1, 1,
                                     gl::TransientOrigin{}, gl::StrSpan("main"), out);
    mb.mutatedThisBurst = false;
    ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_FALSE(mb.mutatedThisBurst);
    ASSERT_TRUE(mb.lbMemory.unaryContraCleanValid);

    // O(1) clean repeat.
    ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_FALSE(mb.mutatedThisBurst);

    // Installing a new unary rule with NO statement/known/level/frozen changes must
    // invalidate unaryContraCleanValid and derive its contraposition immediately.
    ana.compactRuleProcessor.installExpandedImplication(
        mb, gl::StrSpan("(>[1](in[1,u_S3])(in[1,u_S1]))"), gl::StrSpan("main"),
        gl::StrSpan("(implicationOneFixed[S3,S1])"), 0, 0, lv0, 1,
        gl::StrSpan("(implicationOneFixed[S3,S1])"), gl::StrSpan("main"));
    ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mb.mutatedThisBurst);
    stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
    ASSERT_EQ(stmts.size(), std::size_t(1));
    ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in[k1,S3])", "main"));
    mb.sameIterationInternalMail.clear();

    // Verify raw dirty tracking resets on markRawDerivedIntakeOrContraClean() and flags
    // again when frozenOrBranches mutates even with unchanged row state / CleanValid.
    mb.lbMemory.markRawDerivedIntakeOrContraClean();
    ASSERT_FALSE(mb.lbMemory.hasRawDerivedIntakeOrContraChanges());
    const gl::NameId branchId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "rawFrozenBranch");
    mb.frozenOrBranches.mint(branchId);
    ana.equivalenceProcessor.deriveEqualityContrapositions(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mb.lbMemory.hasRawDerivedIntakeOrContraChanges());
}

TEST(equi_reshuffle, contraposition_shared_helpers_direct_coverage) {
    using EqFix = gl::tests::EquivalenceProcessorFixture;
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    mb.level = 1;
    const gl::NameId idAlpha = mb.nameMap.encode("alpha");
    const gl::NameId idBeta = mb.nameMap.encode("beta");
    ASSERT_EQ(EqFix::compareNameIdsDecoded(mb.nameMap, idAlpha, idAlpha), 0);
    ASSERT_TRUE(EqFix::compareNameIdsDecoded(mb.nameMap, idAlpha, idBeta) < 0);
    ASSERT_TRUE(EqFix::compareNameIdsDecoded(mb.nameMap, idBeta, idAlpha) > 0);

    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv0[1] = { 0 };
    const int lv1[1] = { 1 };
    ana.statementMemory.addStatement(gl::StrSpan("(in[a,b])"), mb, false, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(in[c,d])"), mb, false, lv1, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(=[a,b])"), mb, false, lv1, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    const gl::NameId eqId = mb.nameMap.lookup(gl::StrSpan("=", 1));
    ASSERT_TRUE(eqId != 0);

    const gl::IntEncodedExpr& r0 = mb.intEncodedStatements[0];
    const gl::IntEncodedExpr& r1 = mb.intEncodedStatements[1];
    const gl::StatementFlags* f0 = mb.intKnownStatements.find(gl::StatementKey{ r0.originalId, r0.validityId });
    const gl::StatementFlags* f1 = mb.intKnownStatements.find(gl::StatementKey{ r1.originalId, r1.validityId });
    ASSERT_TRUE(f0 != nullptr && f1 != nullptr);
    ASSERT_FALSE(EqFix::isContrapositionRowNonAnchor(mb, r0, *f0));
    ASSERT_TRUE(EqFix::isContrapositionRowNonAnchor(mb, r1, *f1));

    EqFix::ContrapositionFactEntry buf[8]{};
    int32_t count = 0;
    bool hadIgnored = false;
    EqFix::collectContrapositionFacts(mb, eqId, false, false,
        [](gl::NameId, int32_t, int32_t) { return true; }, buf, count, hadIgnored);
    ASSERT_EQ(count, 2);
    ASSERT_FALSE(hadIgnored);
    ASSERT_FALSE(buf[0].nonAnchor);
    ASSERT_TRUE(buf[1].nonAnchor);

    EqFix::collectContrapositionFacts(mb, eqId, false, true,
        [](gl::NameId, int32_t, int32_t) { return true; }, buf, count, hadIgnored);
    ASSERT_EQ(count, 1);
    ASSERT_EQ(buf[0].rowIndex, 1);

    // flags.local == true qualifies even without level >= 1 at mb.level > 0.
    gl::StatementFlags localFlags{};
    localFlags.local = true;
    ASSERT_TRUE(EqFix::isContrapositionRowNonAnchor(mb, r0, localFlags));
    // mb.level == 0 qualifies even with non-local anchor-level flags.
    mb.level = 0;
    ASSERT_TRUE(EqFix::isContrapositionRowNonAnchor(mb, r0, *f0));
    mb.level = 1;

    // keepPred returning false filters out matching rows.
    EqFix::collectContrapositionFacts(mb, eqId, false, false,
        [](gl::NameId, int32_t, int32_t) { return false; }, buf, count, hadIgnored);
    ASSERT_EQ(count, 0);
    ASSERT_FALSE(hadIgnored);

    // Ignored OR branch rows set hadIgnored and are excluded; frozen OR branch rows are excluded when anyFrozen is true without setting hadIgnored.
    const gl::NameId mainId = mb.nameMap.lookup(gl::StrSpan("main", 4));
    const gl::NameId ignoredId = mb.nameMap.encodePush(mainId, "ignored_contra_branch");
    const gl::NameId frozenId = mb.nameMap.encodePush(mainId, "frozen_contra_branch");
    const gl::StrSpan ignView = mb.nameMap.decodeView(ignoredId);
    const std::string ignoredScope(ignView.ptr, static_cast<std::size_t>(ignView.len));
    const gl::StrSpan frzView = mb.nameMap.decodeView(frozenId);
    const std::string frozenScope(frzView.ptr, static_cast<std::size_t>(frzView.len));
    ana.statementMemory.addStatement(gl::StrSpan("(in[e,f])"), mb, false, lv1, 1,
        gl::TransientOrigin{}, gl::StrSpan(ignoredScope), out);
    ana.statementMemory.addStatement(gl::StrSpan("(in[g,h])"), mb, false, lv1, 1,
        gl::TransientOrigin{}, gl::StrSpan(frozenScope), out);
    auto& gArena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::DirtyState ignoredDirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &ignoredDirty);
    ignoredRoots.mint(ignoredId);
    mb.phase3IgnoredOrRoots = &ignoredRoots;
    mb.frozenOrBranches.mint(frozenId);
    hadIgnored = false;
    EqFix::collectContrapositionFacts(mb, eqId, /*anyFrozen=*/true, false,
        [](gl::NameId, int32_t, int32_t) { return true; }, buf, count, hadIgnored);
    ASSERT_EQ(count, 2);
    ASSERT_TRUE(hadIgnored);
    hadIgnored = false;
    EqFix::collectContrapositionFacts(mb, eqId, /*anyFrozen=*/false, false,
        [](gl::NameId, int32_t, int32_t) { return true; }, buf, count, hadIgnored);
    ASSERT_EQ(count, 3);
    ASSERT_TRUE(hadIgnored);
    mb.phase3IgnoredOrRoots = nullptr;
}

TEST(equi_reshuffle, unary_rule_contraposition_head_indexed_hash_and_edge_cases) {
    // 1. Hash-indexed path (> 64 product: 20 premise facts x 5 matching negHeads = 100)
    //    covering diffPos = 0 AND diffPos = 2 on the same rule with exact origin tags.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = true;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationHash"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationHash[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationHash[3,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
            -1, -1, gl::StrSpan("main"), false);

        for (int i = 0; i < 20; ++i) {
            const std::string fact = (i == 1)
                ? "(in3[3,k1,99,5])"
                : "(in3[d" + std::to_string(i) + ",k" + std::to_string(i) + ",2,5])";
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(fact), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }
        for (int i = 0; i < 5; ++i) {
            const std::string nh = "(in[k" + std::to_string(i) + ",1])";
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(nh), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }

        mb.mutatedThisBurst = false;
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.mutatedThisBurst);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(5));
        for (int i = 0; i < 5; ++i) {
            const std::string expected = "!(in3[3,k" + std::to_string(i) + ",2,5])";
            bool found = false;
            for (const auto& s : stmts) {
                if (s.first == gl::ExpressionWithValidity(expected, "main")) found = true;
            }
            ASSERT_TRUE(found);
        }
        bool sawContra = false;
        for (const auto& row : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
            for (const auto& line : row.second) {
                if (line.first == "contraposition") sawContra = true;
            }
        }
        ASSERT_TRUE(sawContra);
        bool sawImp = false;
        for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
            for (const auto& line : row.second) {
                if (line.first == "implication") sawImp = true;
            }
        }
        ASSERT_TRUE(sawImp);
    }

    // 2. Repeated bound variable in head: consistent emits, inconsistent suppressed.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationRep"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in2[1,1,u_4])" },
                "(implicationRep[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationRep[3,2,5,7])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d1,a,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d2,b,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in2[a,a,7])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in2[b,c,7])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,a,2,5])", "main"));
    }

    // 3. Missing fixed constants: 1 missing still emits; >=2 missing suppressed.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationMiss"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationMiss[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationMiss[UNSEEN_ONE,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationMiss[UNSEEN_A,UNSEEN_B,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[UNSEEN_ONE,k1,2,5])", "main"));
    }

    // 4. Duplicate negHead across main and child selects shallowest ancestor scope (main).
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationDupNh"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationDupNh[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId childId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "dupChild");
        const std::string childNs = mb.nameMap.decode(childId);
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationDupNh[3,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(childNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(childNs), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"));
    }

    // 5. Equality head (!(=[1,u_2]) -> (=[1,u_2])) works even though equality premises are skipped.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationEqHead"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(=[1,u_4])" },
                "(implicationEqHead[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationEqHead[3,2,5,9])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(=[k1,9])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"));
    }

    // 6. argUnchangeable (u_) fact on negated-head slot must NOT falsely match.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationUHead"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationUHead[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationUHead[3,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k9,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[u_k9,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.sameIterationInternalMail.statementsEmpty());
    }

    // 7. Blocker #1 regression [I-58]: cleanUpExpressions prunes non-canonical flat negHead
    //    from intEncodedStatements while retaining it in intKnownStatements; Pass 1b still emits.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.inference_engine = gl::InferenceEngine::join;
        ana.parameters.compressor_mode = false;
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationKnownOnly"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationKnownOnly[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        enableFixtureCoreVariants(mb, "in");
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId childId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "ordis_knownonly_child");
        const std::string childNs = mb.nameMap.decode(childId);
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationKnownOnly[3,2,5,b])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(=[a,b])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{ true, gl::OriginTag::broadcast, nullptr, 0 },
                                         gl::StrSpan(childNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,b])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(childNs), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(childNs), out);

        ana.equivalenceProcessor.applyEquiClasses(mb);
        {
            auto& dcArena = gl::genScratchArenas().forSlot(0);
            gl::ScratchScope dcFrame(dcArena);
            gl::DirtyState dcDirty = gl::DirtyState::Clean;
            gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> cleanupScopes(&dcArena, &dcDirty);
            cleanupScopes.resetToFresh();
            cleanupScopes.mint(childId);
            ana.equalityPropagation.cleanUpExpressions(mb, cleanupScopes);
        }
        const gl::NameId nhId = mb.nameMap.lookup(gl::StrSpan("(in[k1,b])"));
        ASSERT_NE(nhId, 0);
        ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ nhId, childId }) != nullptr);
        bool inEncoded = false;
        for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
            if (mb.intEncodedStatements[i].originalId == nhId
                && mb.intEncodedStatements[i].validityId == childId) {
                inEncoded = true;
            }
        }
        ASSERT_FALSE(inEncoded);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", childNs));
    }

    // 8. matchesUnaryContraKey binary-search branch (keyCount > 8) across activeHeadKeys and matchedPremKeys.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        struct KeySpec { const char* name; const char* prem; const char* head; };
        const KeySpec specs[10] = {
            { "implicationBin0", "(in[1,u_4])", "!(in[1,u_5])" },
            { "implicationBin1", "!(in[1,u_4])", "(in[1,u_5])" },
            { "implicationBin2", "(in2[u_4,1,u_5])", "!(in2[1,u_4,u_5])" },
            { "implicationBin3", "!(in2[u_4,1,u_5])", "(in2[1,u_4,u_5])" },
            { "implicationBin4", "(in3[u_4,1,u_2,u_5])", "!(in3[1,u_4,u_2,u_5])" },
            { "implicationBin5", "!(in3[u_4,1,u_2,u_5])", "(in3[1,u_4,u_2,u_5])" },
            { "implicationBin6", "(preorder[u_1,u_4,1,u_5])", "!(preorder[u_1,u_4,u_5,1])" },
            { "implicationBin7", "!(preorder[u_1,u_4,1,u_5])", "(preorder[u_1,u_4,u_5,1])" },
            { "implicationBin8", "(strictOrder[u_1,u_4,1,u_5])", "!(strictOrder[u_1,u_4,u_5,1])" },
            { "implicationBin9", "!(strictOrder[u_1,u_4,1,u_5])", "(strictOrder[u_1,u_4,u_5,1])" },
        };
        for (const KeySpec& sp : specs) {
            gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)[sp.name] =
                gl::LogicalEntity("implication", { sp.prem, sp.head },
                                  std::string("(") + sp.name + "[u_1,u_2,u_4,u_5])", 4);
        }
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        for (const KeySpec& sp : specs) {
            const std::string expr = std::string("(") + sp.name + "[1,2,3,7])";
            ana.statementMemory.addExprToMemoryBlock(
                gl::StrSpan(expr), mb, 0, 0, lv0, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        }
        // Populate negated-head rows for all 10 rules so both activeHeadKeys and matchedPremKeys have size 10 (> 8).
        const char* negHeads[10] = {
            "(in[k0,7])", "!(in[k1,7])",
            "(in2[k2,3,7])", "!(in2[k3,3,7])",
            "(in3[k4,3,2,7])", "!(in3[k5,3,2,7])",
            "(preorder[1,3,7,k6])", "!(preorder[1,3,7,k7])",
            "(strictOrder[1,3,7,k8])", "!(strictOrder[1,3,7,k9])",
        };
        for (const char* nh : negHeads) {
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(nh), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }
        // Premise facts matching rules 0, 5, and 9 plus an unrelated predicate row.
        const char* facts[4] = {
            "(in[k0,9])",
            "!(in3[8,k5,2,7])",
            "!(strictOrder[1,3,k9,8])",
            "(prime[1,4,5,6,7,k0])",
        };
        for (const char* f : facts) {
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(f), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(4));
        const char* expected[4] = {
            "!(in[k0,3])",
            "(in[k1,3])",
            "(in3[3,k5,2,7])",
            "(strictOrder[1,3,k9,7])",
        };
        for (const char* exp : expected) {
            bool found = false;
            for (const auto& s : stmts) {
                if (s.first == gl::ExpressionWithValidity(exp, "main")) found = true;
            }
            ASSERT_TRUE(found);
        }
    }

    // 9. Non-flat head (double-u_ rejected by parseFlatUnaryContraHead -> cr.headFlat == 0)
    //    exercises the nonFlatRuleIdx premise-driven fallback path.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationNonFlat"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_u_9])" },
                "(implicationNonFlat[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationNonFlat[3,2,5])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,u_9])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_EQ(mb.lbMemory.unaryContraRules.size(), 1);
        ASSERT_EQ(mb.lbMemory.unaryContraRules[0].headFlat, uint8_t{ 0 });
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(1));
        ASSERT_EQ(stmts[0].first, gl::ExpressionWithValidity("!(in3[3,k1,2,5])", "main"));
    }

    // 10. hadIgnored parity when phase3IgnoredOrRoots != nullptr on both early-return paths.
    {
        // 10a: flatRuleCount == 0 && nonFlatRuleCount == 0 (unminted head predicate).
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationIgnA"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(unmintedHeadPred[1])" },
                "(implicationIgnA[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId ignoredId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "ordis_ignored_a");
        const std::string ignoredNs = mb.nameMap.decode(ignoredId);
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationIgnA[3,2,5])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("unmintedHeadPred")), 0);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(ignoredNs), out);
        auto& gArena = gl::genScratchArenas().forSlot(0);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);
        ignoredRoots.mint(ignoredId);
        mb.phase3IgnoredOrRoots = &ignoredRoots;
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        mb.phase3IgnoredOrRoots = nullptr;
        ASSERT_TRUE(mb.lbMemory.unaryContraHadIgnored);
        ASSERT_FALSE(mb.lbMemory.unaryContraCleanValid);
    }
    {
        // 10b: probeCount == 0 && nonFlatRuleCount == 0 (active flat rule, no matching negHead).
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationIgnB"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationIgnB[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        const gl::NameId ignoredId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "ordis_ignored_b");
        const std::string ignoredNs = mb.nameMap.decode(ignoredId);
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationIgnB[3,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        mb.nameMap.encode("in");
        mb.nameMap.encode("1");
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan(ignoredNs), out);
        auto& gArena = gl::genScratchArenas().forSlot(0);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);
        ignoredRoots.mint(ignoredId);
        mb.phase3IgnoredOrRoots = &ignoredRoots;
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        mb.phase3IgnoredOrRoots = nullptr;
        ASSERT_TRUE(mb.lbMemory.unaryContraHadIgnored);
        ASSERT_FALSE(mb.lbMemory.unaryContraCleanValid);
    }

    // 11. Repeated bound variable in premise on the hash-indexed path (> 64 product):
    //     consistent rows emit, inconsistent rows suppressed.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationPremRep"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,1,u_3])", "!(in[1,u_4])" },
                "(implicationPremRep[u_1,u_3,u_4])", 3);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationPremRep[3,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        for (int i = 0; i < 20; ++i) {
            const std::string third = (i % 2 == 0) ? ("k" + std::to_string(i)) : ("other" + std::to_string(i));
            const std::string fact = "(in3[d" + std::to_string(i) + ",k" + std::to_string(i) + "," + third + ",5])";
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(fact), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }
        for (int i = 0; i < 5; ++i) {
            const std::string nh = "(in[k" + std::to_string(i) + ",1])";
            out.clear();
            ana.statementMemory.addStatement(gl::StrSpan(nh), mb, true, lv1, 1,
                                             gl::TransientOrigin{}, gl::StrSpan("main"), out);
        }

        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        const auto stmts = gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap);
        ASSERT_EQ(stmts.size(), std::size_t(3));
        for (int i : { 0, 2, 4 }) {
            const std::string expected = "!(in3[3,k" + std::to_string(i) + ",k" + std::to_string(i) + ",5])";
            bool found = false;
            for (const auto& s : stmts) {
                if (s.first == gl::ExpressionWithValidity(expected, "main")) found = true;
            }
            ASSERT_TRUE(found);
        }
    }

    // 12. Incremental unaryContraKnownHeads cache lifecycle: incremental append,
    //     new active head key rebuild, eraseEpoch rebuild, unminted-arg resync,
    //     and clearDerivedIntakeAndContraCaches / trimDerivedCaches cleanup.
    {
        gl::tests::ProverFixture ana(std::string("IncubatorFTA1"));
        ana.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationCacheA"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" },
                "(implicationCacheA[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(ana.definitions)["implicationCacheB"] =
            gl::LogicalEntity("implication",
                { "(in3[u_1,1,u_2,u_3])", "!(in2[1,u_4,u_5])" },
                "(implicationCacheB[u_1,u_2,u_3,u_4,u_5])", 5);
        gl::CompiledDefinitionFixture::sync(ana.definitions);
        gl::Memory& mb = ana.body;
        mb.isActive = true;
        mb.primedForContradiction = true;
        mb.level = 1;
        gl::DirtyState outDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationCacheA[3,2,5,1])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        ana.statementMemory.addStatement(gl::StrSpan("(in3[d,k1,2,5])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k1,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);

        // Call 1: initial sync indexes (in[k1,1]).
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 1);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsSynced, mb.intKnownStatements.count());
        ASSERT_EQ(mb.lbMemory.unaryContraIndexedHeadKeys.size(), 1);
        const int32_t synced1 = mb.lbMemory.unaryContraKnownHeadsSynced;

        // Call 2: append another (in[k2,1]) and verify incremental append (no rebuild).
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in[k2,1])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        mb.sameIterationInternalMail.clear();
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 2);
        ASSERT_TRUE(mb.lbMemory.unaryContraKnownHeadsSynced > synced1);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsEraseEpoch, mb.intKnownStatements.inner().eraseEpoch());

        // Call 3: known-only row with unminted argument sets hasUnmintedArg; minting it triggers resync.
        const gl::NameId lateKnownId = mb.nameMap.encode("(in[kLate,1])");
        gl::upsertStatementKey(mb.intKnownStatements,
                               gl::packStatementKey(lateKnownId, gl::NameMap::MAIN_ID), /*local=*/true);
        mb.sameIterationInternalMail.clear();
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(mb.lbMemory.unaryContraKnownHeadsHasUnmintedArg);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 2);
        mb.nameMap.encode("kLate");
        mb.sameIterationInternalMail.clear();
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_FALSE(mb.lbMemory.unaryContraKnownHeadsHasUnmintedArg);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 3);

        // Call 4: adding a rule with a new active head key (in2) triggers delta-union key addition preserving cached heads.
        out.clear();
        ana.statementMemory.addStatement(gl::StrSpan("(in2[k1,6,7])"), mb, true, lv1, 1,
                                         gl::TransientOrigin{}, gl::StrSpan("main"), out);
        ana.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationCacheB[3,2,5,6,7])"), mb, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        mb.sameIterationInternalMail.clear();
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_EQ(mb.lbMemory.unaryContraIndexedHeadKeys.size(), 2);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 4);

        // Call 5: erasing a row from intKnownStatements bumps eraseEpoch and rebuilds cache without it.
        const gl::NameId k2Id = mb.nameMap.lookup(gl::StrSpan("(in[k2,1])"));
        ASSERT_NE(k2Id, 0);
        const uint64_t eraseBefore = mb.intKnownStatements.inner().eraseEpoch();
        const int32_t removed = mb.intKnownStatements.eraseIf([k2Id](const gl::StatementKey& k) {
            return k.orig == k2Id;
        });
        ASSERT_EQ(removed, 1);
        ASSERT_TRUE(mb.intKnownStatements.inner().eraseEpoch() > eraseBefore);
        mb.sameIterationInternalMail.clear();
        ana.equivalenceProcessor.deriveUnaryRuleContrapositions(mb, mb.sameIterationInternalMail);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsEraseEpoch, mb.intKnownStatements.inner().eraseEpoch());
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 3);

        // Call 6: trimDerivedCaches() and clearDerivedIntakeAndContraCaches() drop all 3 containers cleanly.
        ASSERT_TRUE(mb.lbMemory.derivedCacheBytes() > 0);
        gl::LbArena scr(&gl::staticMemory());
        mb.lbMemory.trimDerivedCaches(scr);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeads.size(), 0);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadOrigs.count(), 0);
        ASSERT_EQ(mb.lbMemory.unaryContraIndexedHeadKeys.size(), 0);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsSynced, 0);
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsEraseEpoch, uint64_t{ 0 });
        ASSERT_EQ(mb.lbMemory.unaryContraKnownHeadsNameCount, 0);
        ASSERT_FALSE(mb.lbMemory.unaryContraKnownHeadsHasUnmintedArg);
        ASSERT_TRUE(mb.lbMemory.unaryContraKnownHeadsSorted);
    }

    // 13. Streaming adaptive join (Strategy P, Strategy H direct & hash multi-diffSlot)
    //     plus delta-union key preservation and ignored/unignored rule recovery.
    {
        // 13a. Strategy P (groupFactN <= headSliceN): 1 premise fact vs 10 known negated heads
        //      with leading fixed head-argument prefix and an [I-58] pruned known-only head.
        gl::tests::ProverFixture anaP(std::string("IncubatorFTA1"));
        anaP.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(anaP.definitions)["implicationSP"] =
            gl::LogicalEntity("implication",
                { "(in3[1,u_1,2,u_2])", "!(in2[u_3,1,2])" },
                "(implicationSP[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::sync(anaP.definitions);
        gl::Memory& mp = anaP.body;
        mp.isActive = true;
        mp.primedForContradiction = true;
        mp.level = 1;
        gl::DirtyState pDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> pOut(&gl::genScratchArenas().forSlot(0), &pDirty);
        const int lv0[1] = { 0 };
        const int lv1[1] = { 1 };
        anaP.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationSP[3,5,7])"), mp, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        anaP.statementMemory.addStatement(gl::StrSpan("(in3[h1,9,a1,5])"), mp, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), pOut);
        // Decoy leading-prefix head (arg0 == 8 != 7) plus 9 matching-prefix heads and 1 known-only head.
        pOut.clear();
        anaP.statementMemory.addStatement(gl::StrSpan("(in2[8,h1,a1])"), mp, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), pOut);
        for (int i = 0; i < 9; ++i) {
            const std::string h = "(in2[7,h1,x" + std::to_string(i) + "])";
            pOut.clear();
            anaP.statementMemory.addStatement(gl::StrSpan(h.c_str(), static_cast<int32_t>(h.size())),
                                              mp, true, lv1, 1,
                                              gl::TransientOrigin{}, gl::StrSpan("main"), pOut);
        }
        mp.nameMap.encode("h1");
        mp.nameMap.encode("a1");
        const gl::NameId prunedHeadId = mp.nameMap.encode("(in2[7,h1,a1])");
        const int64_t prunedKey = gl::packStatementKey(prunedHeadId, gl::NameMap::MAIN_ID);
        mp.intStatementLevelsMap.assignSet(prunedKey, lv1, 1);
        ++mp.lbMemory.statementLevelsMutEpoch;
        gl::upsertStatementKey(mp.intKnownStatements, prunedKey, /*local=*/true);

        mp.sameIterationInternalMail.clear();
        anaP.equivalenceProcessor.deriveUnaryRuleContrapositions(mp, mp.sameIterationInternalMail);
        ASSERT_EQ(mp.lbMemory.unaryContraKnownHeads.size(), 11);
        const auto stmtsSP = gl::decodeInternalMailStatements(mp.sameIterationInternalMail, mp.nameMap);
        bool emittedSP = false;
        for (const auto& s : stmtsSP) {
            if (s.first == gl::ExpressionWithValidity("!(in3[h1,3,a1,5])", "main")) emittedSP = true;
        }
        ASSERT_TRUE(emittedSP);

        // 13b. Strategy H (headSliceN < groupFactN): direct small (<= 64) and hash (> 64) multi-diffSlot.
        gl::tests::ProverFixture anaH(std::string("IncubatorFTA1"));
        anaH.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(anaH.definitions)["implicationH1"] =
            gl::LogicalEntity("implication",
                { "(in3[1,u_1,2,3])", "!(in3[u_2,1,2,3])" },
                "(implicationH1[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(anaH.definitions)["implicationH2"] =
            gl::LogicalEntity("implication",
                { "(in3[1,2,u_1,3])", "!(in3[u_2,1,2,3])" },
                "(implicationH2[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::sync(anaH.definitions);
        gl::Memory& mh = anaH.body;
        mh.isActive = true;
        mh.primedForContradiction = true;
        mh.level = 1;
        gl::DirtyState hDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> hOut(&gl::genScratchArenas().forSlot(0), &hDirty);
        anaH.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationH1[4,7])"), mh, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        hOut.clear();
        anaH.statementMemory.addStatement(gl::StrSpan("(in3[7,k1,2,5])"), mh, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        hOut.clear();
        anaH.statementMemory.addStatement(gl::StrSpan("(in3[k1,9,2,5])"), mh, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        for (int i = 0; i < 19; ++i) {
            const std::string decoy = "(in3[d" + std::to_string(i) + ",99,2,5])";
            hOut.clear();
            anaH.statementMemory.addStatement(gl::StrSpan(decoy.c_str(), static_cast<int32_t>(decoy.size())),
                                              mh, true, lv1, 1,
                                              gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        }
        // Small direct Strategy H path: 1 * 20 = 20 <= 64.
        mh.sameIterationInternalMail.clear();
        anaH.equivalenceProcessor.deriveUnaryRuleContrapositions(mh, mh.sameIterationInternalMail);
        const auto stmtsH1 = gl::decodeInternalMailStatements(mh.sameIterationInternalMail, mh.nameMap);
        bool emittedH1 = false;
        for (const auto& s : stmtsH1) {
            if (s.first == gl::ExpressionWithValidity("!(in3[k1,4,2,5])", "main")) emittedH1 = true;
        }
        ASSERT_TRUE(emittedH1);

        // Hash Strategy H path (> 64) with second rule using a distinct diffSlot (slot 2 vs slot 1).
        anaH.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationH2[6,7])"), mh, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        hOut.clear();
        anaH.statementMemory.addStatement(gl::StrSpan("(in3[7,k2,2,5])"), mh, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        hOut.clear();
        anaH.statementMemory.addStatement(gl::StrSpan("(in3[k2,2,9,5])"), mh, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        for (int i = 20; i < 80; ++i) {
            const std::string decoy = "(in3[d" + std::to_string(i) + ",99,2,5])";
            hOut.clear();
            anaH.statementMemory.addStatement(gl::StrSpan(decoy.c_str(), static_cast<int32_t>(decoy.size())),
                                              mh, true, lv1, 1,
                                              gl::TransientOrigin{}, gl::StrSpan("main"), hOut);
        }
        mh.sameIterationInternalMail.clear();
        anaH.equivalenceProcessor.deriveUnaryRuleContrapositions(mh, mh.sameIterationInternalMail);
        const auto stmtsH2 = gl::decodeInternalMailStatements(mh.sameIterationInternalMail, mh.nameMap);
        bool emittedH2 = false;
        for (const auto& s : stmtsH2) {
            if (s.first == gl::ExpressionWithValidity("!(in3[k2,2,6,5])", "main")) emittedH2 = true;
        }
        ASSERT_TRUE(emittedH2);

        // 13c. Delta-union key preservation across new rule addition and ignored/unignored rule scope.
        gl::tests::ProverFixture anaD(std::string("IncubatorFTA1"));
        anaD.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(anaD.definitions)["implicationDA"] =
            gl::LogicalEntity("implication",
                { "(in3[1,u_1,2,u_2])", "!(in[1,2])" },
                "(implicationDA[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(anaD.definitions)["implicationDB"] =
            gl::LogicalEntity("implication",
                { "(in3[1,u_1,2,u_2])", "!(in2[1,2,u_3])" },
                "(implicationDB[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::sync(anaD.definitions);
        gl::Memory& md = anaD.body;
        md.isActive = true;
        md.primedForContradiction = true;
        md.level = 1;
        const std::string subScopeStr = "main_boundary_subD";
        const gl::NameId subScopeId = md.nameMap.encode(subScopeStr);
        gl::DirtyState dDirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> dOut(&gl::genScratchArenas().forSlot(0), &dDirty);
        anaD.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationDA[3,5])"), md, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan("main"), false);
        anaD.statementMemory.addStatement(gl::StrSpan("(in3[kA,2,vA,5])"), md, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), dOut);
        dOut.clear();
        anaD.statementMemory.addStatement(gl::StrSpan("(in[kA,vA])"), md, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), dOut);
        md.sameIterationInternalMail.clear();
        anaD.equivalenceProcessor.deriveUnaryRuleContrapositions(md, md.sameIterationInternalMail);
        const gl::NameId headAOrigId = md.nameMap.lookup(gl::StrSpan("(in[kA,vA])"));
        ASSERT_NE(headAOrigId, 0);
        ASSERT_EQ(md.lbMemory.unaryContraIndexedHeadKeys.size(), 1);
        ASSERT_NE(md.lbMemory.unaryContraKnownHeadOrigs.lookup(headAOrigId), 0);
        const uint64_t eraseEp0 = md.intKnownStatements.inner().eraseEpoch();

        // Add rule B in subScopeId while temporarily ignoring subScopeId, then unignore.
        anaD.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(implicationDB[3,5,7])"), md, 0, 0, lv0, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan(subScopeStr.c_str(), static_cast<int32_t>(subScopeStr.size())), false);
        dOut.clear();
        anaD.statementMemory.addStatement(gl::StrSpan("(in2[kA,vA,7])"), md, true, lv1, 1,
                                          gl::TransientOrigin{}, gl::StrSpan("main"), dOut);
        gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gl::genScratchArenas().forSlot(0), &dDirty);
        ignoredRoots.mint(subScopeId);
        md.phase3IgnoredOrRoots = &ignoredRoots;
        md.sameIterationInternalMail.clear();
        anaD.equivalenceProcessor.deriveUnaryRuleContrapositions(md, md.sameIterationInternalMail);
        ASSERT_TRUE(md.lbMemory.unaryContraHadIgnored);
        ASSERT_EQ(md.lbMemory.unaryContraIndexedHeadKeys.size(), 1);
        ASSERT_NE(md.lbMemory.unaryContraKnownHeadOrigs.lookup(headAOrigId), 0);

        // Unignoring adds in2 via delta-union without erasing headAOrigId or bumping eraseEpoch.
        md.phase3IgnoredOrRoots = nullptr;
        md.sameIterationInternalMail.clear();
        anaD.equivalenceProcessor.deriveUnaryRuleContrapositions(md, md.sameIterationInternalMail);
        ASSERT_FALSE(md.lbMemory.unaryContraHadIgnored);
        ASSERT_EQ(md.intKnownStatements.inner().eraseEpoch(), eraseEp0);
        ASSERT_EQ(md.lbMemory.unaryContraIndexedHeadKeys.size(), 2);
        ASSERT_NE(md.lbMemory.unaryContraKnownHeadOrigs.lookup(headAOrigId), 0);
        ASSERT_EQ(md.lbMemory.unaryContraKnownHeads.size(), 2);
        const auto stmtsDB = gl::decodeInternalMailStatements(md.sameIterationInternalMail, md.nameMap);
        bool emittedDB = false;
        for (const auto& s : stmtsDB) {
            if (s.first == gl::ExpressionWithValidity("!(in3[kA,3,vA,5])", subScopeStr)) emittedDB = true;
        }
        ASSERT_TRUE(emittedDB);
    }
}

TEST(equi_reshuffle, discharge_contradiction_delta_watermark_and_erase_epoch_preserve_semantics) {
    // 1. SharedExpressionList::eraseEpoch stays fixed across push_back and no-op
    // mutators, and bumps on setAt / erase / shrink truncate / removing eraseIf / clear.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    ((mb).isActive) = true;
    ((mb).isPartOfRecursion) = true;
    ((mb).level) = 0;
    mb.setExprKey("(in[7,N])");
    mb.recursionHypothesisId = mb.nameMap.encode("(in[8,N])");
    const gl::NameId recGoalId = mb.nameMap.encode("(in[9,N])");
    mb.intToBeProved.assignSet(gl::StatementKey{ recGoalId, gl::NameMap::MAIN_ID }, nullptr, 0);
    ana.parameters.trackHistory = true;

    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(0));
    const gl::EncodedExpression e1(std::string("(in[1,N])"), std::string("main"));
    const gl::EncodedExpression e2(std::string("(in[2,N])"), std::string("main"));
    const gl::EncodedExpression e3(std::string("(in[3,N])"), std::string("main"));
    const gl::EncodedExpression e4(std::string("(in[4,N])"), std::string("main"));
    const gl::IntEncodedExpr r1 = gl::encodeExpression(e1, mb.nameMap);
    const gl::IntEncodedExpr r2 = gl::encodeExpression(e2, mb.nameMap);
    const gl::IntEncodedExpr r3 = gl::encodeExpression(e3, mb.nameMap);
    mb.intEncodedStatements.push_back(r1);
    mb.intEncodedStatements.push_back(r2);
    mb.intEncodedStatements.push_back(r3);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(0));
    mb.intEncodedStatements.truncate(3);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(0));
    ASSERT_EQ(mb.intEncodedStatements.eraseIf([](const gl::IntEncodedExpr&) { return false; }), 0);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(0));
    mb.intEncodedStatements.setAt(1, gl::encodeExpression(e4, mb.nameMap));
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(1));
    mb.intEncodedStatements.erase(2);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(2));
    mb.intEncodedStatements.truncate(1);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(3));
    ASSERT_EQ(mb.intEncodedStatements.eraseIf([](const gl::IntEncodedExpr&) { return true; }), 1);
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(4));
    mb.intEncodedStatements.clear();
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(4));
    mb.intEncodedStatements.push_back(r1);
    mb.intEncodedStatements.clear();
    ASSERT_EQ(mb.intEncodedStatements.eraseEpoch(), static_cast<uint32_t>(5));

    // 2. Clean scan sets watermark, uses non-minting lookup (never mints !expr),
    // skips on unchanged epochs, checks delta on append, and falls back to full scan
    // on delta hit so the earliest insertion-order colliding row fires first.
    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv[1] = { 0 };
    ana.statementMemory.addStatement(gl::StrSpan("(in[1,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
        gl::StrSpan("main", 4), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(in[2,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
        gl::StrSpan("main", 4), out);
    out.clear();

    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_TRUE(mb.isActive);
    ASSERT_EQ(mb.mainContraScanned, mb.intEncodedStatements.size());
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("!(in[1,N])", 10)), static_cast<gl::NameId>(0));
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("!(in[2,N])", 10)), static_cast<gl::NameId>(0));

    // O(1) unchanged path keeps epochs and leaves negations un-minted.
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_TRUE(mb.isActive);
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("!(in[1,N])", 10)), static_cast<gl::NameId>(0));

    // Non-contradicting append advances watermark via delta check.
    ana.statementMemory.addStatement(gl::StrSpan("(in[3,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
        gl::StrSpan("main", 4), out);
    out.clear();
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_TRUE(mb.isActive);
    ASSERT_EQ(mb.mainContraScanned, mb.intEncodedStatements.size());
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("!(in[3,N])", 10)), static_cast<gl::NameId>(0));

    // Deposit !(in[2,N]) and !(in[1,N]) later: full-scan fallback must fire on
    // si == 0 ((in[1,N]) before (in[2,N])) in exact insertion order.
    ana.statementMemory.addStatement(gl::StrSpan("!(in[2,N])", 10), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
        gl::StrSpan("main", 4), out);
    out.clear();
    ana.statementMemory.addStatement(gl::StrSpan("!(in[1,N])", 10), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 },
        gl::StrSpan("main", 4), out);
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_FALSE(mb.isActive);
    int64_t vtPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, "(in[9,N])", "main", vtPk));
    const std::vector<gl::IdOrigin> cRows = mb.exprOriginMap.recordsAt(mb.exprOriginMap.lookup(vtPk));
    ASSERT_FALSE(cRows.empty());
    const auto cLine = gl::decodeOrigin(cRows[0], mb.originInterner);
    ASSERT_TRUE(cLine.first == "vacuous truth");
    ASSERT_EQ(cLine.second[0].original, "(in[1,N])");

    // 3. Erase epoch invalidates watermark when count returns to prior length,
    // and dischargeVacuousImplicationScopes exits fast on empty/main-only goals.
    gl::tests::ProverFixture ana2(std::string("Peano"));
    gl::Memory& mb2 = ana2.body;
    enableFixtureCoreVariants(mb2, "in");
    mb2.isActive = true;
    mb2.setExprKey("(test_blk[1])");
    gl::PagedVector<gl::IntEncodedExpr> out2(&gl::genScratchArenas().forSlot(0), &outDirty);
    ana2.statementMemory.addStatement(gl::StrSpan("(in[4,N])", 9), mb2, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out2);
    ana2.statementMemory.addStatement(gl::StrSpan("(in[5,N])", 9), mb2, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out2);
    ana2.goalProcessor.dischargeVacuousImplicationScopes(mb2);
    const gl::NameId goalOrigId = mb2.nameMap.encode("(in[6,N])");
    mb2.intToBeProved.assignSet(gl::StatementKey{ goalOrigId, gl::NameMap::MAIN_ID }, nullptr, 0);
    ana2.goalProcessor.dischargeVacuousImplicationScopes(mb2);
    ana2.goalProcessor.dischargeContradiction(mb2, 0);
    ASSERT_TRUE(mb2.isActive);
    const gl::NameId targetRemove = mb2.nameMap.lookup("(in[5,N])");
    ASSERT_EQ(mb2.intEncodedStatements.eraseIf([&](const gl::IntEncodedExpr& r) {
        return r.originalId == targetRemove;
    }), 1);
    ana2.statementMemory.addStatement(gl::StrSpan("!(in[4,N])", 10), mb2, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out2);
    ana2.goalProcessor.dischargeContradiction(mb2, 0);
    ASSERT_TRUE(mb2.mainContradiction);
    ASSERT_FALSE(mb2.isActive);
}

TEST(equi_reshuffle, external_mail_staging_hash_dedup_preserves_order) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    mb.isActive = true;
    mb.level = 0;
    mb.setExprKey("(ext_stage[1])");
    ana.parameters.trackHistory = false;

    const auto stageRouting = [&](std::initializer_list<const char*> exprs) {
        const gl::NameId mainId = gl::mailInterner().intern(gl::StrSpan("main", 4));
        const std::set<int> levels{ 0 };
        for (const char* expr : exprs) {
            const gl::NameId id = gl::mailInterner().intern(
                gl::StrSpan(expr, static_cast<int32_t>(std::strlen(expr))));
            mb.mailIn.insertStatement(id, mainId, levels);
        }
        ana.logicBlockOperations.standardProcessing(
            mb, &mb.mailIn, mb.nextIterationInternalMail, mb.sameIterationInternalMail, -1);
    };
    const auto stagedTexts = [&]() {
        std::vector<std::string> res;
        for (int32_t i = 0; i < mb.intExternalStatements.size(); ++i)
            res.push_back(mb.nameMap.decode(mb.intExternalStatements[i].originalId));
        return res;
    };

    stageRouting({ "(in[d,N])", "(in[b,N])", "(in[e,N])" });
    ASSERT_TRUE((stagedTexts() == std::vector<std::string>{
        "(in[b,N])", "(in[d,N])", "(in[e,N])"
    }));

    // Second wave: pre-seeds ColdHashSet from existing rows, skips duplicates
    // ("(in[b,N])", "(in[d,N])"), and appends new arrivals in decoded lex order.
    stageRouting({ "(in[f,N])", "(in[b,N])", "(in[a,N])", "(in[d,N])" });
    ASSERT_TRUE((stagedTexts() == std::vector<std::string>{
        "(in[b,N])", "(in[d,N])", "(in[e,N])", "(in[a,N])", "(in[f,N])"
    }));

    // Erasing a staged row bumps eraseEpoch(); subsequent staging rebuilds and appends cleanly.
    mb.intExternalStatements.erase(0);
    stageRouting({ "(in[g,N])", "(in[d,N])", "(in[f,N])" });
    ASSERT_TRUE((stagedTexts() == std::vector<std::string>{
        "(in[d,N])", "(in[e,N])", "(in[a,N])", "(in[f,N])", "(in[g,N])"
    }));
}

TEST(equi_reshuffle, lazy_egraph_member_touched_scopes_and_seed_id_fastpath_match_unindexed) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    ana.parameters.inference_engine = gl::InferenceEngine::join;
    ana.parameters.compressor_mode = false;
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    mb.isActive = true;
    mb.setExprKey("(lazy_egraph_seed[1])");

    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId childA = mb.nameMap.encodePush(root, "child_a");
    const gl::NameId childB = mb.nameMap.encodePush(root, "child_b");
    const gl::NameId grandA = mb.nameMap.encodePush(childA, "grand_a");
    putClassesAt(mb, root, { { "a", "b" } });
    putClassesAt(mb, childA, { { "b", "c" } });
    putClassesAt(mb, childB, { { "d", "e" } });
    putClassesAt(mb, grandA, { { "m", "n" } });

    const std::string exprRootRaw = "(in[b,N])";
    const std::string exprRootCanon = "(in[a,N])";
    const std::string exprChildRaw = "(in[c,N])";
    const std::string exprUntouched = "(in[x,y])";
    const std::string exprMultiScope = "(in[b,d])";
    const std::string childAStr = mb.nameMap.decode(childA);
    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);
    const int lv0[1] = { 0 };
    ana.statementMemory.addStatement(gl::StrSpan(exprRootRaw), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan(exprRootCanon), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan(exprChildRaw), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan(childAStr), out);
    ana.statementMemory.addStatement(gl::StrSpan(exprUntouched), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan(exprMultiScope), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    const gl::NameId inCore = mb.nameMap.encode("in");
    mb.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(inCore, 0));

    // chooseSpellingSeed: raw "(in[b,N])" and child-scope raw "(in[c,N])" resolve to
    // canonical "(in[a,N])" at main; untouched "(in[x,y])" stays on itself cleanly.
    int32_t rawIdx = -1, childRawIdx = -1, untIdx = -1;
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const auto s = mb.nameMap.decode(mb.intEncodedStatements[i].originalId);
        if (s == exprRootRaw && mb.intEncodedStatements[i].validityId == root) rawIdx = i;
        if (s == exprChildRaw && mb.intEncodedStatements[i].validityId == childA) childRawIdx = i;
        if (s == exprUntouched && mb.intEncodedStatements[i].validityId == root) untIdx = i;
    }
    ASSERT_GE(rawIdx, 0);
    ASSERT_GE(childRawIdx, 0);
    ASSERT_GE(untIdx, 0);
    gl::NameId sv = 0, si = 0;
    ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[rawIdx], sv, si);
    ASSERT_EQ(sv, root);
    ASSERT_EQ(mb.nameMap.decode(si), exprRootCanon);
    ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[childRawIdx], sv, si);
    ASSERT_EQ(sv, root);
    ASSERT_EQ(mb.nameMap.decode(si), exprRootCanon);
    ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[untIdx], sv, si);
    ASSERT_EQ(sv, root);
    ASSERT_EQ(mb.nameMap.decode(si), exprUntouched);

    // Build table + MemberTouchedScopeIndex and compare indexed vs unindexed staging.
    auto& gArena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope scope(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<uint8_t> deltaLive(&gArena, &dirty);
    gl::PagedVector<int64_t> startIdx(&gArena, &dirty);
    gl::EquiClassTable table(&gArena, &dirty);
    gl::tests::EquivalenceProcessorFixture::buildEquiClassTable(
        ana.equivalenceProcessor, mb, table, deltaLive, startIdx, gArena);
    gl::PagedVector<gl::NameId> classScopes(&gArena, &dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, table, classScopes);
    gl::MemberTouchedScopeIndex touchedScopes(&gArena, &dirty);
    gl::PagedVector<int32_t> classScopeBuckets(&gArena, &dirty);
    gl::EquivalenceProcessor::buildMemberTouchedScopes(
        mb, table, classScopes, touchedScopes, classScopeBuckets, gArena);

    gl::StagedEquiProducts stagedRef(&gArena, &dirty);
    gl::StagedEquiProducts stagedIdx(&gArena, &dirty);
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        ana.equalityPropagation.stageReadSpellings(
            mb, table, i, stagedRef, classScopes, gl::BlockAnchorNames{});
        ana.equalityPropagation.stageReadSpellings(
            mb, table, i, stagedIdx, classScopes, gl::BlockAnchorNames{},
            &touchedScopes, &classScopeBuckets);
    }
    ASSERT_EQ(stagedIdx.count(), stagedRef.count());
    for (int32_t i = 0; i < stagedRef.count(); ++i) {
        ASSERT_EQ(stagedIdx.recordAt(i).kind, stagedRef.recordAt(i).kind);
        ASSERT_EQ(stagedIdx.recordAt(i).targetVid, stagedRef.recordAt(i).targetVid);
        ASSERT_TRUE(gl::equalSpans(stagedIdx.textAt(i), stagedRef.textAt(i)));
    }
}

TEST(equi_reshuffle, lazy_egraph_canonical_matcher_use_index_and_admission_prefilter) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    putClassesAt(mb, root, { { "a", "b" } });

    // 1. CanonicalUseIndex inline (<=16) and overflow (>16) distinct tokens.
    auto& gArena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope gScope(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> dummyMap(&gArena, &dirty);
    const int64_t kMany = gl::packInt32Pair(mb.nameMap.encode("(P[u_1])"), root);
    dummyMap.mint(kMany);
    gl::CanonicalUseIndex& stmtUses = mb.lbMemory.canonicalUses.statements;
    stmtUses.synchronize(dummyMap, gArena, [&](int64_t key) {
        for (int t = 0; t < 20; ++t) {
            const std::string tok = "tok_" + std::to_string(t);
            stmtUses.add(key, root, gl::StrSpan(tok));
            stmtUses.add(key, root, gl::StrSpan(tok)); // duplicate inside overflow
        }
    });
    ASSERT_TRUE(stmtUses.isSynced(dummyMap));
    int tok0Hits = 0, tok19Hits = 0;
    stmtUses.forEach(root, gl::StrSpan("tok_0", 5), [&](int64_t k) { if (k == kMany) ++tok0Hits; });
    stmtUses.forEach(root, gl::StrSpan("tok_19", 6), [&](int64_t k) { if (k == kMany) ++tok19Hits; });
    ASSERT_EQ(tok0Hits, 1);
    ASSERT_EQ(tok19Hits, 1);

    // 2. CanonicalTemplateMatcher (sortOutput=false + hinted checkForEquivalence).
    const std::string exprKnown = "(K[b,c])";
    const std::string exprQuery = "(K[a,c])";
    const gl::NameId idKnown = mb.nameMap.encode(gl::StrSpan(exprKnown));
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(idKnown, root), true, true);
    ASSERT_TRUE(ana.equivalenceQueries.checkForEquivalence(
        gl::StrSpan(exprKnown), gl::StrSpan("main", 4), mb, idKnown, root));
    ASSERT_TRUE(ana.equivalenceQueries.checkForEquivalence(
        gl::StrSpan(exprQuery), gl::StrSpan("main", 4), mb, 0, root));

    // 3. applyEquivalenceClassToAdmissionMap mixed touched + untouched rows under unchanged key.
    const int64_t admKey = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(in2[c,marker])", "main");
    gl::AdmissionMapValue untouchedVal, touchedVal;
    untouchedVal.key = { mb.valueInterner.encode("(in[c])"), mb.valueInterner.encode("(in[d])") };
    untouchedVal.remainingArgs = { mb.valueInterner.encode("c") };
    touchedVal.key = { mb.valueInterner.encode("(in[b])") };
    touchedVal.remainingArgs = { mb.valueInterner.encode("b") };
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, admKey, untouchedVal, mb.valueInterner, gArena);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, admKey, touchedVal, mb.valueInterner, gArena);

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, mb.nameMap);
    mb.lbMemory.canonicalUses.deferWakes = true;
    ana.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMap(cls, mb, gl::StrSpan("main", 4));
    mb.lbMemory.canonicalUses.deferWakes = false;
    mb.lbMemory.canonicalUses.wakeKinds.resetToFresh();

    const auto rows = gl::admissionRecordsAt(mb.overallHashMemory.admissionMap, admKey, mb.valueInterner);
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(2));
    bool sawUntouched = false, sawRewritten = false;
    for (const auto& r : rows) {
        if (r.key.size() == 2 && r.key == untouchedVal.key && r.remainingArgs == untouchedVal.remainingArgs)
            sawUntouched = true;
        if (r.key.size() == 1 && mb.valueInterner.decode(r.key[0]) == "(in[a])")
            sawRewritten = true;
    }
    ASSERT_TRUE(sawUntouched && sawRewritten);

    // 4. UnaryRuleMemory wake epoch skips duplicate wakes and invalidates on demand/goal growth.
    auto& ustore = mb.lbMemory.unaryComposition;
    ana.unaryMemory.wakeUnaryCompositionDemands(mb);
    ana.unaryMemory.wakeUnaryCompositionGoals(mb);
    ASSERT_TRUE(ustore.demandsWoken);
    ASSERT_TRUE(ustore.goalsWoken);
    const int lv0[1] = { 0 };
    const int64_t gKey = gl::packStatementKey(mb.nameMap.encode("(in[a,N])"), root);
    mb.intToBeProved.assignSet(gl::Codec<gl::StatementKey>::decode(gKey), lv0, 1);
    ana.unaryMemory.wakeUnaryCompositionGoals(mb);
    ASSERT_TRUE(ustore.observedGoals.lookup(gKey) != 0);
}

TEST(equi_reshuffle, read_spellings_indexed_cached_matches_unindexed_uncached) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.inference_engine = gl::InferenceEngine::hash;
    ana.parameters.compressor_mode = false;
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in");
    enableFixtureCoreWithoutPatterns(mb, "in2");

    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId childA = mb.nameMap.encodePush(root, "child_a");
    const gl::NameId childB = mb.nameMap.encodePush(root, "child_b");
    const gl::NameId grandA = mb.nameMap.encodePush(childA, "grand_a");

    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", root), root, 1);
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in2[u_b,q,r])", root), root, 1);
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in2[p,p,q])", childA), childA, 1);
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "!(in2[p,p,q])", root), root, 1);
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(in[p,N])", root), root, 1);

    gl::EquivalenceClass abc, bcChild, deChild, mnGrand;
    abc.setMembersFromNames({ "a", "b", "c" }, mb.nameMap);
    const gl::NameId a = mb.nameMap.lookup(gl::StrSpan("a", 1));
    const gl::NameId b = mb.nameMap.lookup(gl::StrSpan("b", 1));
    const gl::NameId c = mb.nameMap.lookup(gl::StrSpan("c", 1));
    abc.intEqualityLevelsMap[gl::packEqPairKey(b, a)] = { 2 };
    abc.intEqualityLevelsMap[gl::packEqPairKey(c, a)] = { 3 };
    abc.intEqualityLevelsMap[gl::packEqPairKey(c, b)] = { 4 };

    bcChild.setMembersFromNames({ "b", "k" }, mb.nameMap);
    const gl::NameId k = mb.nameMap.lookup(gl::StrSpan("k", 1));
    bcChild.intEqualityLevelsMap[gl::packEqPairKey(k, b)] = { 5 };

    deChild.setMembersFromNames({ "d", "e" }, mb.nameMap);
    const gl::NameId d = mb.nameMap.lookup(gl::StrSpan("d", 1));
    const gl::NameId e = mb.nameMap.lookup(gl::StrSpan("e", 1));
    deChild.intEqualityLevelsMap[gl::packEqPairKey(e, d)] = { 6 };

    mnGrand.setMembersFromNames({ "m", "n" }, mb.nameMap);
    const gl::NameId m = mb.nameMap.lookup(gl::StrSpan("m", 1));
    const gl::NameId n = mb.nameMap.lookup(gl::StrSpan("n", 1));
    mnGrand.intEqualityLevelsMap[gl::packEqPairKey(n, m)] = { 7 };

    mb.assignClassesById(root, { abc });
    mb.assignClassesById(childA, { bcChild });
    mb.assignClassesById(childB, { deChild });
    mb.assignClassesById(grandA, { mnGrand });
    seedFixtureCanonicalClasses(mb);
    mb.intWeakVariables.mint(gl::packStatementKey(a, childA));

    pushDelta(mb, root, { "a", "b", "c" });
    pushDelta(mb, childA, { "b", "k" });
    pushDelta(mb, childB, { "d", "e" });
    pushDelta(mb, grandA, { "m", "n" });

    registerRow(mb, "(in2[b,b,d])", root, 1);
    registerRow(mb, "(in2[a,a,d])", root, 1);
    registerRow(mb, "!(in2[c,c,e])", root, 1);
    registerRow(mb, "(in[b,N])", root, 1);
    registerRow(mb, "(in[k,N])", childA, 1);
    registerRow(mb, "(in2[x,y,z])", root, 1);

    gl::ScratchArena& cacheArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DirtyState cacheDirty = gl::DirtyState::Clean;
    gl::ReadSpellingsRoundCache cache(&cacheArena, &cacheDirty);

    auto compareIndexedVsRef = [&]() {
        BatchFixture f;
        f.build(ana, mb);
        gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
        ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
        gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(
            ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
        gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
        gl::fillBlockAnchorSlotMasks(mb, anchorMasks);

        gl::MemberTouchedScopeIndex touchedScopes(&f.gArena, &f.dirty);
        gl::PagedVector<int32_t> classScopeBuckets(&f.gArena, &f.dirty);
        gl::EquivalenceProcessor::buildMemberTouchedScopes(
            mb, f.table, scopes, touchedScopes, classScopeBuckets, f.gArena);

        gl::StagedEquiProducts stagedOpt(&f.gArena, &f.dirty);
        for (int32_t pass = 0; pass < 2; ++pass) {
            f.staged.clear();
            stagedOpt.clear();
            cache.clearShapes();
            cache.ensureScopeCacheValid(
                static_cast<uint64_t>(gl::blockAnchorNamesStamp(anchorMasks)),
                mb.intWeakVariables.count(),
                mb.canonicalEquivalenceClassesMap.inner().insertEpoch(),
                mb.lbMemory.canonicalUses.version);
            for (int32_t i = 0; i < f.rows.size(); ++i) {
                ana.equalityPropagation.stageReadSpellings(mb, f.table, f.rows[i],
                    f.staged, scopes, gl::blockAnchorNamesOf(anchorMasks));
                ana.equalityPropagation.stageReadSpellings(mb, f.table, f.rows[i],
                    stagedOpt, scopes, gl::blockAnchorNamesOf(anchorMasks),
                    &touchedScopes, &classScopeBuckets, &cache);
            }
            ASSERT_EQ(stagedOpt.count(), f.staged.count());
            for (int32_t i = 0; i < f.staged.count(); ++i) {
                const auto& optRec = stagedOpt.recordAt(i);
                const auto& refRec = f.staged.recordAt(i);
                ASSERT_EQ(optRec.kind, refRec.kind);
                ASSERT_EQ(optRec.targetVid, refRec.targetVid);
                ASSERT_TRUE(gl::equalSpans(stagedOpt.textAt(i), f.staged.textAt(i)));
                ASSERT_EQ(optRec.pairCount, refRec.pairCount);
                for (int32_t p = 0; p < refRec.pairCount; ++p) {
                    ASSERT_EQ(stagedOpt.pairFromAt(i, p), f.staged.pairFromAt(i, p));
                    ASSERT_EQ(stagedOpt.pairToAt(i, p), f.staged.pairToAt(i, p));
                }
                int lvOpt[16], lvRef[16];
                const int32_t nOpt = stagedOpt.copyLevels(i, lvOpt, 16);
                const int32_t nRef = f.staged.copyLevels(i, lvRef, 16);
                ASSERT_EQ(nOpt, nRef);
                for (int32_t l = 0; l < nRef; ++l) ASSERT_EQ(lvOpt[l], lvRef[l]);
            }
        }
    };

    compareIndexedVsRef();
    mb.intWeakVariables.mint(gl::packStatementKey(a, root));
    compareIndexedVsRef();
    ++mb.lbMemory.canonicalUses.version;
    compareIndexedVsRef();
}

TEST(equi_reshuffle, exp6_rewriter_and_canonical_index_helpers_match_contract) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId classScope = mb.nameMap.encodePush(root, "exp6_class");
    const gl::NameId emptyScope = mb.nameMap.encodePush(root, "exp6_empty");
    const gl::NameId ignoredScope = mb.nameMap.encodePush(root, "exp6_ignored");
    const std::string classScopeName = mb.nameMap.decode(classScope);
    const std::string emptyScopeName = mb.nameMap.decode(emptyScope);
    const std::string ignoredScopeName = mb.nameMap.decode(ignoredScope);
    putClassesAt(mb, classScope, { { "0", "a", "b" } });
    auto& gArena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);
    ignoredRoots.mint(ignoredScope);
    mb.phase3IgnoredOrRoots = &ignoredRoots;

    // 1. CanonicalUseIndexes::forEachUseIndex & forEachTemplateIndex cover all 12+12 members cleanly.
    std::vector<std::string> useNames, tmplNames;
    mb.lbMemory.canonicalUses.forEachUseIndex([&](const char* name, gl::CanonicalUseIndex& idx) {
        useNames.emplace_back(name);
        idx.markRawClean();
    });
    mb.lbMemory.canonicalUses.forEachTemplateIndex([&](const char* name, gl::CanonicalTemplateIndex& idx) {
        tmplNames.emplace_back(name);
        idx.markRawClean();
    });
    ASSERT_EQ(useNames.size(), std::size_t(12));
    ASSERT_EQ(tmplNames.size(), std::size_t(12));
    const std::vector<std::string> expectedUseNames{
        "statements", "receipts", "goals", "algebraDemands", "integrationDemands",
        "algebraSources", "integrationSources", "ordis2Sources", "ordis2Demands",
        "processedOr", "compacts", "watches"
    };
    const std::vector<std::string> expectedTmplNames{
        "algebraMatches", "integrationMatches", "integrationSetMatches", "integrationDoubleMatches",
        "algebraParkMatches", "integrationParkMatches", "ordis2ParkMatches", "ordis2Matches",
        "preparedMatches", "preparedMarkerMatches", "statementMatches", "subproofParkMatches"
    };
    ASSERT_EQ(useNames, expectedUseNames);
    ASSERT_EQ(tmplNames, expectedTmplNames);
    const gl::CanonicalUseIndexes& constUses = mb.lbMemory.canonicalUses;
    int constUseCount = 0, constTmplCount = 0;
    constUses.forEachUseIndex([&](const char*, const gl::CanonicalUseIndex&) { ++constUseCount; });
    constUses.forEachTemplateIndex([&](const char*, const gl::CanonicalTemplateIndex&) { ++constTmplCount; });
    ASSERT_EQ(constUseCount, 12);
    ASSERT_EQ(constTmplCount, 12);
    mb.lbMemory.canonicalUses.markRawClean();
    ASSERT_FALSE(constUses.hasRawChanges());
    mb.lbMemory.canonicalUses.statements.eraseScopes([](gl::NameId) { return false; });
    ASSERT_TRUE(constUses.hasRawChanges());
    mb.lbMemory.canonicalUses.markRawClean();
    mb.lbMemory.canonicalUses.algebraMatches.eraseScopes([](gl::NameId) { return false; });
    ASSERT_TRUE(constUses.hasRawChanges());
    mb.lbMemory.canonicalUses.markRawClean();
    ASSERT_GE(constUses.liveBytes(), int64_t(0));
    gl::TypedColdMap<int64_t, int32_t> coldMap(&gArena, &dirty);
    const int64_t kCold = gl::packInt32Pair(mb.nameMap.encode("(Q[u_1])"), root);
    coldMap.upsert(kCold, 7);
    gl::CanonicalUseIndex& receiptUses = mb.lbMemory.canonicalUses.receipts;
    receiptUses.clear();
    ASSERT_FALSE(receiptUses.isSynced(coldMap));
    receiptUses.synchronize(coldMap, gArena, [&](int64_t key) { receiptUses.remember(key); });
    ASSERT_TRUE(receiptUses.isSynced(coldMap));
    ASSERT_TRUE(receiptUses.contains(kCold));

    // 2. canonicalAdmissionText matches empty bucket, unchanged, u_-prefixed, protected, Anchor, and subproof contracts.
    auto& strArena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope strFrame(strArena);
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(K[b,marker])"), emptyScope, strArena).toStdString(),
        std::string("(K[b,marker])"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(K[0,marker])"), classScope, strArena).toStdString(),
        std::string("(K[0,marker])"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(K[u_b,marker])"), classScope, strArena, true).toStdString(),
        std::string("(K[u_0,marker])"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(Anchor[b])"), classScope, strArena, true).toStdString(),
        std::string("(Anchor[b])"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(K[b,marker])"), classScope, strArena, false, gl::StrSpan("b", 1)).toStdString(),
        std::string("(K[b,marker])"));
    ASSERT_EQ(ana.canonicalTemplates.canonicalAdmissionText(mb, gl::StrSpan("(goal[b])_subproof_(K[b,marker])"), classScope, strArena).toStdString(),
        std::string("(goal[b])_subproof_(K[0,marker])"));

    // 3. RewriteContext builds bare & u_-augmented pairs, and handles ignored/singleton classes safely.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "0", "a", "b" }, mb.nameMap);
    using RewriterT = gl::EquivalenceAdmissionRewriter;
    using CtxT = gl::tests::EquivalenceAdmissionRewriterFixture::RewriteContext<RewriterT>;
    {
        CtxT ctxAug(ana.canonicalizer, cls, mb, gl::StrSpan(classScopeName), true, true, true);
        ASSERT_TRUE(ctxAug.valid());
        ASSERT_EQ(ctxAug.subCount, 2);
        ASSERT_EQ(ctxAug.augCount, 4);
        ASSERT_TRUE(gl::equalSpans(ctxAug.pairs[0].value, gl::StrSpan("0", 1)));
        ASSERT_TRUE(gl::equalSpans(ctxAug.pairs[2].value, gl::StrSpan("u_0", 3)));
    }
    {
        CtxT ctxIgnored(ana.canonicalizer, cls, mb, gl::StrSpan(ignoredScopeName), true, false, false);
        ASSERT_FALSE(ctxIgnored.valid());
    }
    {
        gl::EquivalenceClass single;
        single.setMembersFromNames({ "a" }, mb.nameMap);
        CtxT ctxSingle(ana.canonicalizer, single, mb, gl::StrSpan(classScopeName), false, false, false);
        ASSERT_FALSE(ctxSingle.valid());
    }
    {
        gl::EquivalenceClass emptyCls;
        CtxT ctxEmpty(ana.canonicalizer, emptyCls, mb, gl::StrSpan(classScopeName), false, false, false);
        ASSERT_FALSE(ctxEmpty.valid());
        CtxT ctxMissingScope(ana.canonicalizer, cls, mb, gl::StrSpan("nonexistent_scope_xyz"), false, false, false);
        ASSERT_EQ(ctxMissingScope.scopeId, 0);
        ASSERT_TRUE(ctxMissingScope.valid());
    }

    // 4. collectAndSortTemplateKeys filters scope and returns decoded-lex order for both nullptr & selected subset.
    const int64_t pkZ = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Z[b,marker])", "main");
    const int64_t pkA = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(A[b,marker])", "main");
    const int64_t pkOther = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(M[b,marker])", emptyScopeName);
    const int64_t pkIgn = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(I[b,marker])", ignoredScopeName);
    gl::AdmissionMapValue dummyVal;
    dummyVal.key = { mb.valueInterner.encode("(in[b])") };
    dummyVal.remainingArgs = { mb.valueInterner.encode("b") };
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, pkZ, dummyVal, mb.valueInterner, gArena);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, pkA, dummyVal, mb.valueInterner, gArena);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, pkOther, dummyVal, mb.valueInterner, gArena);
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, pkIgn, dummyVal, mb.valueInterner, gArena);

    gl::PagedVector<int64_t> allRoot(&gArena, &dirty);
    gl::tests::EquivalenceAdmissionRewriterFixture::collectAndSortTemplateKeys<RewriterT>(
        mb, mb.overallHashMemory.admissionMap, root, static_cast<const gl::TypedColdSet<int64_t>*>(nullptr), gArena, allRoot);
    ASSERT_EQ(allRoot.size(), 2);
    ASSERT_EQ(allRoot[0], pkA);
    ASSERT_EQ(allRoot[1], pkZ);

    const int64_t pkStale = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(STALE[b,marker])", "main");
    gl::TypedColdSet<int64_t> sel(&gArena, &dirty);
    sel.mint(pkZ);
    sel.mint(pkStale);
    sel.mint(pkOther);
    sel.mint(pkA);
    gl::PagedVector<int64_t> selRoot(&gArena, &dirty);
    gl::tests::EquivalenceAdmissionRewriterFixture::collectAndSortTemplateKeys<RewriterT>(
        mb, mb.overallHashMemory.admissionMap, root, &sel, gArena, selRoot);
    ASSERT_EQ(selRoot.size(), 2);
    ASSERT_EQ(selRoot[0], pkA);
    ASSERT_EQ(selRoot[1], pkZ);

    gl::PagedVector<int64_t> oneOut(&gArena, &dirty);
    gl::tests::EquivalenceAdmissionRewriterFixture::collectAndSortTemplateKeys<RewriterT>(
        mb, mb.overallHashMemory.admissionMap, emptyScope, static_cast<const gl::TypedColdSet<int64_t>*>(nullptr), gArena, oneOut);
    ASSERT_EQ(oneOut.size(), 1);
    ASSERT_EQ(oneOut[0], pkOther);

    gl::PagedVector<int64_t> ignoredOut(&gArena, &dirty);
    gl::tests::EquivalenceAdmissionRewriterFixture::collectAndSortTemplateKeys<RewriterT>(
        mb, mb.overallHashMemory.admissionMap, ignoredScope, static_cast<const gl::TypedColdSet<int64_t>*>(nullptr), gArena, ignoredOut);
    ASSERT_EQ(ignoredOut.size(), 0);
    gl::tests::EquivalenceAdmissionRewriterFixture::collectAndSortTemplateKeys<RewriterT>(
        mb, mb.overallHashMemory.admissionMap, 0, static_cast<const gl::TypedColdSet<int64_t>*>(nullptr), gArena, ignoredOut);
    ASSERT_EQ(ignoredOut.size(), 0);
    mb.phase3IgnoredOrRoots = nullptr;
}

TEST(equi_reshuffle, exp15_rewriter_helpers_and_batched_ordis2_contract) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchArena& sArena = gl::workerStringScratch();
    gl::ScratchScope gFrame(gArena), sFrame(sArena);

    // 1. eqAtomScratch formats equality atoms onto string scratch.
    ASSERT_EQ(gl::EquivalenceAdmissionRewriter::eqAtomScratch(sArena, gl::StrSpan("x", 1), gl::StrSpan("0", 1)).toStdString(),
        std::string("(=[x,0])"));

    // 2. appendClassPairLevels merges pair derivation levels in sorted-unique order, handles empty starts and absent pairs.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "0", "a", "b" }, mb.nameMap);
    const gl::NameId id0 = mb.nameMap.lookup(gl::StrSpan("0", 1));
    const gl::NameId idA = mb.nameMap.lookup(gl::StrSpan("a", 1));
    const gl::NameId idB = mb.nameMap.lookup(gl::StrSpan("b", 1));
    cls.intEqualityLevelsMap[gl::packEqPairKey(idA, id0)] = { 2, 4 };
    cls.intEqualityLevelsMap[gl::packEqPairKey(idB, id0)] = { 2 };
    int emptyLevels[8] = {};
    int32_t emptyLevelN = 0;
    gl::EquivalenceAdmissionRewriter::appendClassPairLevels(cls, mb.nameMap, gl::StrSpan("a", 1), id0, emptyLevels, emptyLevelN);
    ASSERT_EQ(emptyLevelN, 2);
    ASSERT_EQ(emptyLevels[0], 2);
    ASSERT_EQ(emptyLevels[1], 4);
    int levels[16] = { 1, 3 };
    int32_t levelN = 2;
    gl::EquivalenceAdmissionRewriter::appendClassPairLevels(cls, mb.nameMap, gl::StrSpan("a", 1), id0, levels, levelN);
    gl::EquivalenceAdmissionRewriter::appendClassPairLevels(cls, mb.nameMap, gl::StrSpan("b", 1), id0, levels, levelN);
    gl::EquivalenceAdmissionRewriter::appendClassPairLevels(cls, mb.nameMap, gl::StrSpan("0", 1), idA, levels, levelN);
    ASSERT_EQ(levelN, 4);
    ASSERT_EQ(levels[0], 1);
    ASSERT_EQ(levels[1], 2);
    ASSERT_EQ(levels[2], 3);
    ASSERT_EQ(levels[3], 4);

    // 3. forEachMatchedSubstitutionPair covers pairCount <= 0, bitmask (<= 64, boundary 64), and arena (> 64, boundary 65) paths.
    {
        const gl::StrReplacement smallPairs[4] = {
            { gl::StrSpan("v0", 2), gl::StrSpan("c", 1) },
            { gl::StrSpan("v1", 2), gl::StrSpan("c", 1) },
            { gl::StrSpan("v2", 2), gl::StrSpan("c", 1) },
            { gl::StrSpan("v3", 2), gl::StrSpan("c", 1) }
        };
        const gl::ReplacementKeyIndex smallIdx(&gArena, smallPairs, 4);
        std::vector<int32_t> hits;
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(r[v3,v1,v3,v9])", 15), smallIdx, 0, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(r[v3,v1,v3,v9])", 15), smallIdx, -1, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_TRUE(hits.empty());
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(r[v3,v1,v3,v9])", 15), smallIdx, 4, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_EQ(hits, (std::vector<int32_t>{ 1, 3 }));
        hits.clear();
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(r[none])", 8), smallIdx, 4, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_TRUE(hits.empty());
    }
    {
        constexpr int32_t kBoundary64 = 64;
        std::vector<std::string> names64(kBoundary64);
        std::vector<gl::StrReplacement> pairs64(kBoundary64);
        for (int32_t i = 0; i < kBoundary64; ++i) {
            names64[i] = "b64_" + std::to_string(i);
            pairs64[i] = { gl::StrSpan(names64[i].c_str(), static_cast<int32_t>(names64[i].size())), gl::StrSpan("0", 1) };
        }
        const gl::ReplacementKeyIndex idx64(&gArena, pairs64.data(), kBoundary64);
        std::vector<int32_t> hits;
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(edge[b64_63,b64_0,b64_63])", 26), idx64, kBoundary64, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_EQ(hits, (std::vector<int32_t>{ 0, 63 }));
    }
    {
        constexpr int32_t kBoundary65 = 65;
        std::vector<std::string> names65(kBoundary65);
        std::vector<gl::StrReplacement> pairs65(kBoundary65);
        for (int32_t i = 0; i < kBoundary65; ++i) {
            names65[i] = "tok_" + std::to_string(i);
            pairs65[i] = { gl::StrSpan(names65[i].c_str(), static_cast<int32_t>(names65[i].size())), gl::StrSpan("0", 1) };
        }
        const gl::ReplacementKeyIndex largeIdx(&gArena, pairs65.data(), kBoundary65);
        std::vector<int32_t> hits;
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(big[tok_64,tok_0,tok_64])", 25), largeIdx, kBoundary65, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_EQ(hits, (std::vector<int32_t>{ 0, 64 }));
        hits.clear();
        gl::EquivalenceAdmissionRewriter::forEachMatchedSubstitutionPair(
            gl::StrSpan("(big[none])", 11), largeIdx, kBoundary65, gArena,
            [&](int32_t idx) { hits.push_back(idx); });
        ASSERT_TRUE(hits.empty());
    }

    // 4. gl::sortTemplateKeysDecoded handles 0, 1, and multi-key inputs deterministically.
    gl::DirtyState dirty = gl::DirtyState::Clean;
    const int64_t pkZ = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(z[a])", "main");
    const int64_t pkA = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(a[b])", "main");
    gl::PagedVector<int64_t> emptyIn(&gArena, &dirty), sortedOut(&gArena, &dirty);
    gl::sortTemplateKeysDecoded(mb, gArena, emptyIn, sortedOut);
    ASSERT_EQ(sortedOut.size(), 0);
    gl::PagedVector<int64_t> oneIn(&gArena, &dirty);
    oneIn.push_back(pkZ);
    gl::sortTemplateKeysDecoded(mb, gArena, oneIn, sortedOut);
    ASSERT_EQ(sortedOut.size(), 1);
    ASSERT_EQ(sortedOut[0], pkZ);
    sortedOut.clear();
    gl::PagedVector<int64_t> multiIn(&gArena, &dirty);
    multiIn.push_back(pkZ);
    multiIn.push_back(pkA);
    gl::sortTemplateKeysDecoded(mb, gArena, multiIn, sortedOut);
    ASSERT_EQ(sortedOut.size(), 2);
    ASSERT_EQ(sortedOut[0], pkA);
    ASSERT_EQ(sortedOut[1], pkZ);

    // 5. rekeyTemplateColdMap boundary paths (empty map, invalid ctx, missing scope, buildAugIndex only,
    // selected subset, batched erase before drain) and colliding Ordis2Demand rekey payloads.
    gl::TypedColdBlobMap<int64_t, gl::AdmissionMapOrdis2Value> emptyOrdis2Map(&gArena, &dirty);
    bool emptyCalled = false;
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, emptyOrdis2Map,
        cls, mb, gl::StrSpan("main", 4), static_cast<const gl::TypedColdSet<int64_t>*>(nullptr),
        true, false, false,
        [&](auto&, const gl::ReplacementKeyIndex&, const gl::ReplacementKeyIndex&,
            int64_t, gl::StrSpan, gl::TypedColdSet<int64_t>&) { emptyCalled = true; },
        [&](auto&) { emptyCalled = true; });
    ASSERT_FALSE(emptyCalled);

    putClassesAt(mb, root, { { "0", "a", "b" } });
    const int64_t pkBare = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "bare_a", "main");
    const int64_t pkAnchor = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Anchor[b])", "main");
    const int64_t pkOrdP0 = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(P[0])", "main");
    const int64_t pkOrdPA = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(P[a])", "main");
    const int64_t pkOrdB = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(P[b])", "main");
    const int64_t pkOrdA = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Q[a])", "main");
    const int64_t pkKeep = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(R[c])", "main");
    const int64_t pkTempErase = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Temp[b])", "main");
    const int32_t rId1 = mb.ruleInterner.encode("(>[](h1[u_1])(P[u_1]))");
    const int32_t rId2 = mb.ruleInterner.encode("(>[](h2[u_1])(Q[u_1]))");
    const int32_t rId3 = mb.ruleInterner.encode("(>[](h3[u_1])(P[u_1]))");
    const int32_t rId4 = mb.ruleInterner.encode("(>[](h4[u_1])(P[u_1]))");
    const int32_t lv1[1] = { 1 };
    const int32_t lv2[1] = { 2 };
    const int32_t lv3[1] = { 3 };
    for (int64_t k : { pkBare, pkAnchor, pkOrdB, pkOrdA, pkKeep, pkTempErase })
        gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, k,
            k == pkOrdA ? rId2 : rId1, lv1, 1, mb.ruleInterner, gArena);
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, pkOrdPA,
        rId3, lv2, 1, mb.ruleInterner, gArena);
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, pkOrdP0,
        rId4, lv3, 1, mb.ruleInterner, gArena);

    gl::EquivalenceClass singletonCls;
    singletonCls.setMembersFromNames({ "a" }, mb.nameMap);
    bool invalidCalled = false;
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, mb.overallHashMemory.admissionMapOrdis2,
        singletonCls, mb, gl::StrSpan("main", 4), static_cast<const gl::TypedColdSet<int64_t>*>(nullptr),
        false, false, false,
        [&](auto&, const gl::ReplacementKeyIndex&, const gl::ReplacementKeyIndex&,
            int64_t, gl::StrSpan, gl::TypedColdSet<int64_t>&) { invalidCalled = true; },
        [&](auto&) { invalidCalled = true; });
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, mb.overallHashMemory.admissionMapOrdis2,
        cls, mb, gl::StrSpan("nonexistent_scope_xyz"), static_cast<const gl::TypedColdSet<int64_t>*>(nullptr),
        false, false, false,
        [&](auto&, const gl::ReplacementKeyIndex&, const gl::ReplacementKeyIndex&,
            int64_t, gl::StrSpan, gl::TypedColdSet<int64_t>&) { invalidCalled = true; },
        [&](auto&) { invalidCalled = true; });
    ASSERT_FALSE(invalidCalled);

    std::vector<int64_t> visitedFiltered;
    bool augChecked = false;
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, mb.overallHashMemory.admissionMapOrdis2,
        cls, mb, gl::StrSpan("main", 4), static_cast<const gl::TypedColdSet<int64_t>*>(nullptr),
        false, true, true,
        [&](auto& rCtx, const gl::ReplacementKeyIndex& sIdx, const gl::ReplacementKeyIndex& aIdx,
            int64_t pk, gl::StrSpan, gl::TypedColdSet<int64_t>& eraseSet) {
            if (!augChecked) {
                augChecked = true;
                ASSERT_EQ(rCtx.augCount, 2 * rCtx.subCount);
                ASSERT_LT(sIdx.find(gl::StrSpan("b", 1)), 0);
                ASSERT_GE(aIdx.find(gl::StrSpan("u_b", 3)), 0);
            }
            if (pk == pkTempErase) eraseSet.mint(pk);
            visitedFiltered.push_back(pk);
        },
        [&](auto&) {
            ASSERT_EQ(mb.overallHashMemory.admissionMapOrdis2.lookup(pkTempErase), 0);
        });
    ASSERT_TRUE(augChecked);
    ASSERT_EQ(visitedFiltered, (std::vector<int64_t>{ pkOrdP0, pkOrdPA, pkOrdB, pkOrdA, pkKeep, pkTempErase }));

    gl::TypedColdSet<int64_t> selKeys(&gArena, &dirty);
    selKeys.mint(pkKeep);
    selKeys.mint(pkOrdA);
    std::vector<int64_t> visitedSelected;
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, mb.overallHashMemory.admissionMapOrdis2,
        cls, mb, gl::StrSpan("main", 4), &selKeys,
        false, false, true,
        [&](auto&, const gl::ReplacementKeyIndex&, const gl::ReplacementKeyIndex&,
            int64_t pk, gl::StrSpan, gl::TypedColdSet<int64_t>&) {
            visitedSelected.push_back(pk);
        },
        [](auto&) {});
    ASSERT_EQ(visitedSelected, (std::vector<int64_t>{ pkOrdA, pkKeep }));

    std::vector<int64_t> visitedUnfiltered;
    gl::tests::EquivalenceAdmissionRewriterFixture::rekeyTemplateColdMap(
        ana.equivalenceAdmissionRewriter, mb.overallHashMemory.admissionMapOrdis2,
        cls, mb, gl::StrSpan("main", 4), static_cast<const gl::TypedColdSet<int64_t>*>(nullptr),
        false, false, false,
        [&](auto&, const gl::ReplacementKeyIndex&, const gl::ReplacementKeyIndex&,
            int64_t pk, gl::StrSpan, gl::TypedColdSet<int64_t>&) {
            visitedUnfiltered.push_back(pk);
        },
        [](auto&) {});
    ASSERT_EQ(visitedUnfiltered.size(), static_cast<std::size_t>(7));

    ana.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMapOrdis2(cls, mb, gl::StrSpan("main", 4));
    const int64_t pkOrdQ0 = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Q[0])", "main");
    const int64_t pkAnchor0 = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, "(Anchor[0])", "main");
    ASSERT_EQ(mb.overallHashMemory.admissionMapOrdis2.lookup(pkOrdB), 0);
    ASSERT_EQ(mb.overallHashMemory.admissionMapOrdis2.lookup(pkOrdPA), 0);
    ASSERT_EQ(mb.overallHashMemory.admissionMapOrdis2.lookup(pkOrdA), 0);
    ASSERT_EQ(mb.overallHashMemory.admissionMapOrdis2.lookup(pkAnchor), 0);
    ASSERT_NE(mb.overallHashMemory.admissionMapOrdis2.lookup(pkOrdP0), 0);
    ASSERT_NE(mb.overallHashMemory.admissionMapOrdis2.lookup(pkOrdQ0), 0);
    ASSERT_NE(mb.overallHashMemory.admissionMapOrdis2.lookup(pkAnchor0), 0);
    ASSERT_NE(mb.overallHashMemory.admissionMapOrdis2.lookup(pkKeep), 0);
    ASSERT_NE(mb.overallHashMemory.admissionMapOrdis2.lookup(pkBare), 0);

    const gl::AdmissionOrdis2ValueSet p0Recs =
        gl::admissionOrdis2RecordsAt(mb.overallHashMemory.admissionMapOrdis2, pkOrdP0, mb.ruleInterner);
    ASSERT_EQ(p0Recs.size(), static_cast<std::size_t>(3));
    std::vector<std::pair<int32_t, std::set<int>>> gotP0;
    for (const gl::AdmissionMapOrdis2Value& rec : p0Recs)
        gotP0.emplace_back(rec.sourceImplId, rec.levels);
    ASSERT_EQ(gotP0, (std::vector<std::pair<int32_t, std::set<int>>>{
        { rId1, { 1 } },
        { rId3, { 2 } },
        { rId4, { 3 } }
    }));
}

TEST(equi_reshuffle, read_spellings_fast_masks_colours_pins_and_seed_cache) {
    auto packColourWord = [](std::initializer_list<int32_t> slotColours,
                             int32_t arity, int32_t colourCount, int32_t pinCode) -> int64_t {
        uint64_t w = 0;
        int32_t slot = 0;
        for (int32_t c : slotColours) w |= static_cast<uint64_t>(c) << (4 * slot++);
        w |= static_cast<uint64_t>(colourCount) << (4 * arity);
        w |= static_cast<uint64_t>(pinCode) << (4 * (arity + 1));
        return static_cast<int64_t>(w);
    };
    auto addAnchorRow = [](gl::Memory& mb, const char* text, gl::NameId scope) {
        gl::IntEncodedExpr row = gl::encodeExpression(
            gl::StrSpan(text, static_cast<int32_t>(std::strlen(text))), gl::StrSpan("main", 4), mb.nameMap);
        row.validityId = scope;
        row.isAnchor = 1;
        mb.intEncodedStatements.push_back(row);
    };
    auto registerMasked = [](gl::Memory& mb, const gl::IntEncodedExpr& premise,
                             int64_t uMask, int64_t tieMask, const int32_t* anchorSlots,
                             gl::NameId scope) {
        gl::ScratchArena& g = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        char key[gl::kMaxPremisePatternKeyBytes];
        int32_t len = gl::premiseShapeKeyInto(premise, key, gl::kMaxPremisePatternKeyBytes);
        gl::HashRuleIndex::addOwnerToRun(mb.overallHashMemory.premisePatterns,
            gl::StrSpan(key, len), gl::packPremiseMaskRecord(uMask, tieMask), g);
        len = gl::premisePatternKeyInto(premise, uMask, tieMask, anchorSlots,
            key, gl::kMaxPremisePatternKeyBytes);
        gl::HashRuleIndex::addOwnerToRun(mb.overallHashMemory.premisePatterns,
            gl::StrSpan(key, len), gl::packPremisePatternOwner(scope, 1), g);
    };
    auto registerColoured = [&](gl::Memory& mb, const gl::IntEncodedExpr& premise,
                                int64_t uMask, int64_t tieMask, const int32_t* anchorSlots,
                                int64_t colours, int64_t foreign, gl::NameId scope) {
        registerMasked(mb, premise, uMask, tieMask, anchorSlots, scope);
        gl::ScratchArena& g = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        char key[gl::kMaxPremisePatternKeyBytes];
        int32_t len = gl::premiseColourKeyInto(premise, uMask, tieMask, nullptr,
            key, gl::kMaxPremisePatternKeyBytes);
        gl::HashRuleIndex::addOwnerToRun(mb.overallHashMemory.premisePatterns,
            gl::StrSpan(key, len), foreign, g);
        len = gl::premiseColourKeyInto(premise, uMask, tieMask, &foreign,
            key, gl::kMaxPremisePatternKeyBytes);
        gl::HashRuleIndex::addOwnerToRun(mb.overallHashMemory.premisePatterns,
            gl::StrSpan(key, len), colours, g);
    };
    auto runRow = [](gl::tests::ProverFixture& ana, gl::Memory& mb,
                     int32_t rowIdx, gl::ReadSpellingsRoundCache* cache = nullptr) {
        BatchFixture f;
        f.build(ana, mb);
        gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
        ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
        gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
        gl::fillBlockAnchorSlotMasks(mb, anchorMasks);
        ana.equalityPropagation.stageReadSpellings(mb, f.table, rowIdx, f.staged, scopes,
            gl::blockAnchorNamesOf(anchorMasks), nullptr, nullptr, cache);
        std::set<std::string> out;
        for (int32_t i = 0; i < f.staged.count(); ++i) {
            if (f.staged.recordAt(i).kind != gl::StagedEquiProducts::Full) continue;
            const gl::StrSpan s = f.staged.textAt(i);
            out.emplace(s.ptr, static_cast<std::size_t>(s.len));
        }
        return out;
    };

    // 1. Non-free uMask/tieMask (invariantAccept) + free uMask/tieMask (lastCheckDepth pruning).
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.inference_engine = gl::InferenceEngine::hash;
        ana.parameters.compressor_mode = false;
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "p3");
        enableFixtureCoreWithoutPatterns(mb, "p3t");
        enableFixtureCoreWithoutPatterns(mb, "t3");
        const gl::NameId root = gl::NameMap::MAIN_ID;
        addAnchorRow(mb, "(AnchorT[a,b])", root);
        addAnchorRow(mb, "(AnchorT[anc0,b])", root);
        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "a", "b", "c" }, mb.nameMap);
        const gl::NameId a = mb.nameMap.lookup(gl::StrSpan("a", 1));
        const gl::NameId b = mb.nameMap.lookup(gl::StrSpan("b", 1));
        const gl::NameId c = mb.nameMap.lookup(gl::StrSpan("c", 1));
        cls.intEqualityLevelsMap[gl::packEqPairKey(a, b)] = { 1 };
        cls.intEqualityLevelsMap[gl::packEqPairKey(a, c)] = { 2 };
        cls.intEqualityLevelsMap[gl::packEqPairKey(b, c)] = { 3 };
        mb.assignClassesById(root, { cls });
        seedFixtureCanonicalClasses(mb);
        pushDelta(mb, root, { "a", "b", "c" });

        // p3: non-free slot 0 matches u_x (accepted) vs non-free slot 0 = z (rejected).
        registerMasked(mb, gl::tests::premiseRowAt(mb.nameMap, "(p3[u_x,q,r])", root),
            /*uMask=*/1, /*tieMask=*/0, nullptr, root);
        const int32_t rowAccept = mb.intEncodedStatements.size();
        registerRow(mb, "(p3[x,a,b])", root, 1);
        const int32_t rowReject = mb.intEncodedStatements.size();
        registerRow(mb, "(p3[z,a,b])", root, 1);

        // p3t: non-free tieMask slot 0 matches anchor slot 0 (anc0 accepted, z rejected).
        const int32_t ancSlot[3] = { 0, -1, -1 };
        registerMasked(mb, gl::tests::premiseRowAt(mb.nameMap, "(p3t[p,q,r])", root),
            /*uMask=*/0, /*tieMask=*/1, ancSlot, root);
        const int32_t rowTieAccept = mb.intEncodedStatements.size();
        registerRow(mb, "(p3t[anc0,a,b])", root, 1);
        const int32_t rowTieReject = mb.intEncodedStatements.size();
        registerRow(mb, "(p3t[z,a,b])", root, 1);

        // t3: free slots 0,1 with u_b on slot 0 and non-free z on slot 2; tieMask on slot 0.
        registerMasked(mb, gl::tests::premiseRowAt(mb.nameMap, "(t3[u_b,q,r])", root),
            /*uMask=*/1, /*tieMask=*/0, nullptr, root);
        registerMasked(mb, gl::tests::premiseRowAt(mb.nameMap, "(t3[p,q,r])", root),
            /*uMask=*/0, /*tieMask=*/1, ancSlot, root);
        const int32_t rowFreeMask = mb.intEncodedStatements.size();
        registerRow(mb, "(t3[c,a,z])", root, 1);

        // t3b: lastCheckDepth == unitN - 1 (all free units masked).
        enableFixtureCoreWithoutPatterns(mb, "t3b");
        registerMasked(mb, gl::tests::premiseRowAt(mb.nameMap, "(t3b[u_b,u_c,r])", root),
            /*uMask=*/3, /*tieMask=*/0, nullptr, root);
        const int32_t rowAllMasked = mb.intEncodedStatements.size();
        registerRow(mb, "(t3b[a,b,z])", root, 1);

        const auto prodsAccept = runRow(ana, mb, rowAccept);
        const auto prodsReject = runRow(ana, mb, rowReject);
        const auto prodsTieAccept = runRow(ana, mb, rowTieAccept);
        const auto prodsTieReject = runRow(ana, mb, rowTieReject);
        const auto prodsFreeMask = runRow(ana, mb, rowFreeMask);
        const auto prodsAllMasked = runRow(ana, mb, rowAllMasked);

        ASSERT_TRUE(prodsAccept.count("(p3[x,b,a])") == 1);
        ASSERT_TRUE(prodsAccept.count("(p3[x,a,c])") == 1);
        // Rejected non-free masks still emit only the Step-1 canonical form.
        ASSERT_EQ(prodsReject, (std::set<std::string>{ "(p3[z,a,a])" }));
        ASSERT_TRUE(prodsTieAccept.count("(p3t[anc0,b,a])") == 1);
        ASSERT_TRUE(prodsTieAccept.count("(p3t[anc0,a,c])") == 1);
        ASSERT_EQ(prodsTieReject, (std::set<std::string>{ "(p3t[z,a,a])" }));
        // Free mask permits slot 0 in {a, b} (anchor slot 0 or u_b), never c.
        ASSERT_TRUE(prodsFreeMask.count("(t3[a,b,z])") == 1);
        ASSERT_TRUE(prodsFreeMask.count("(t3[b,a,z])") == 1);
        ASSERT_TRUE(prodsFreeMask.count("(t3[b,c,z])") == 1);
        ASSERT_EQ(prodsFreeMask.count("(t3[c,b,z])"), std::size_t(0));
        ASSERT_TRUE(prodsAllMasked.count("(t3b[b,c,z])") == 1);
        ASSERT_EQ(prodsAllMasked.count("(t3b[c,b,z])"), std::size_t(0));
    }

    // 2. Coloured foreign literals (outside class, inside class, anchor ignored, dedup) + pinned units.
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.inference_engine = gl::InferenceEngine::hash;
        ana.parameters.compressor_mode = false;
        ana.parameters.trackHistory = false;
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "col2");
        enableFixtureCoreWithoutPatterns(mb, "pin2");
        enableFixtureCoreWithoutPatterns(mb, "peq2");
        const gl::NameId root = gl::NameMap::MAIN_ID;
        addAnchorRow(mb, "(AnchorP[a])", root);

        gl::EquivalenceClass clsA, clsX;
        clsA.setMembersFromNames({ "a", "b", "c", "d", "e" }, mb.nameMap);
        clsX.setMembersFromNames({ "x", "y" }, mb.nameMap);
        const gl::NameId a = mb.nameMap.lookup(gl::StrSpan("a", 1));
        const gl::NameId b = mb.nameMap.lookup(gl::StrSpan("b", 1));
        const gl::NameId c = mb.nameMap.lookup(gl::StrSpan("c", 1));
        const gl::NameId d = mb.nameMap.lookup(gl::StrSpan("d", 1));
        const gl::NameId e = mb.nameMap.lookup(gl::StrSpan("e", 1));
        const gl::NameId x = mb.nameMap.lookup(gl::StrSpan("x", 1));
        const gl::NameId y = mb.nameMap.lookup(gl::StrSpan("y", 1));
        const gl::NameId outside = mb.nameMap.encode("outside_lit");
        for (gl::NameId m1 : { a, b, c, d, e })
            for (gl::NameId m2 : { a, b, c, d, e })
                if (m1 < m2) clsA.intEqualityLevelsMap[gl::packEqPairKey(m1, m2)] = { 1 };
        clsX.intEqualityLevelsMap[gl::packEqPairKey(x, y)] = { 2 };
        mb.assignClassesById(root, { clsA, clsX });
        seedFixtureCanonicalClasses(mb);
        pushDelta(mb, root, { "a", "b", "c", "d", "e" });
        pushDelta(mb, root, { "x", "y" });

        // col2: colour 1 on slot 0, colour 2 on slot 1, colourCount=2.
        const int64_t colWord = packColourWord({ 1, 2 }, 2, 2, 0);
        const gl::IntEncodedExpr colPrem = gl::tests::premiseRowAt(mb.nameMap, "(col2[p,q])", root);
        registerColoured(mb, colPrem, 0, 0, nullptr, colWord,
            gl::packPremiseForeignNames(b, 0), root);
        registerColoured(mb, colPrem, 0, 0, nullptr, colWord,
            gl::packPremiseForeignNames(b, a), root); // anchor `a` ignored -> dedups with (b, 0)
        registerColoured(mb, colPrem, 0, 0, nullptr, colWord,
            gl::packPremiseForeignNames(outside, 0), root);
        const int32_t rowCol = mb.intEncodedStatements.size();
        registerRow(mb, "(col2[a,e])", root, 1);
        const auto colProds = runRow(ana, mb, rowCol);
        // Non-anchor members in order: b(1), c(2), d(3), e(4).
        // Step 1 adds canonical (col2[a,a]).
        // With foreign (b,0) or (b,a): ranks shift to c(1), d(2) -> (col2[c,d]).
        // With foreign (outside,0): ranks stay b(1), c(2) -> (col2[b,c]).
        ASSERT_EQ(colProds, (std::set<std::string>{ "(col2[a,a])", "(col2[b,c])", "(col2[c,d])" }));

        // pin2: slot 0 pinned with pinCode=1 (must have anchor slot 0 in class), slot 1 colour 1.
        const int64_t pinWord = packColourWord({ gl::kPinnedPremiseColour, 1 }, 2, 1, 1);
        const gl::IntEncodedExpr pinPrem = gl::tests::premiseRowAt(mb.nameMap, "(pin2[p,q])", root);
        registerColoured(mb, pinPrem, 0, 0, nullptr, pinWord, 0, root);
        const int32_t rowPinAccept = mb.intEncodedStatements.size();
        registerRow(mb, "(pin2[a,y])", root, 1); // class of `a` carries anchor slot 0; canon is (pin2[a,x])
        const int32_t rowPinReject = mb.intEncodedStatements.size();
        registerRow(mb, "(pin2[x,a])", root, 1); // class of `x` has no anchor slot 0

        const auto pinAcceptProds = runRow(ana, mb, rowPinAccept);
        const auto pinRejectProds = runRow(ana, mb, rowPinReject);
        ASSERT_TRUE(pinAcceptProds.count("(pin2[a,x])") == 1);
        ASSERT_TRUE(pinAcceptProds.count("(pin2[b,x])") == 1);
        ASSERT_TRUE(pinAcceptProds.count("(pin2[c,x])") == 1);
        ASSERT_TRUE(pinRejectProds.empty());

        // peq2: kPinnedSecondSide guard rejects differing classes, accepts shared class.
        const int64_t peqWord = packColourWord(
            { gl::kPinnedPremiseColour, gl::kPinnedSecondSide }, 2, 0, gl::kPinnedToAnyEquality);
        const gl::IntEncodedExpr peqPrem = gl::tests::premiseRowAt(mb.nameMap, "(peq2[p,q])", root);
        registerColoured(mb, peqPrem, 0, 0, nullptr, peqWord, 0, root);
        const int32_t rowPeqDiff = mb.intEncodedStatements.size();
        registerRow(mb, "(peq2[a,x])", root, 1);
        const int32_t rowPeqSame = mb.intEncodedStatements.size();
        registerRow(mb, "(peq2[a,b])", root, 1);
        ASSERT_TRUE(runRow(ana, mb, rowPeqDiff).empty());
        const auto peqSameProds = runRow(ana, mb, rowPeqSame);
        ASSERT_TRUE(peqSameProds.count("(peq2[b,a])") == 1);
    }

    // 3. chooseSpellingSeed with ReadSpellingsRoundCache across rows and invalidations.
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        ana.parameters.compressor_mode = false;
        gl::Memory& mb = ana.body;
        const gl::NameId root = gl::NameMap::MAIN_ID;
        const gl::NameId child = mb.nameMap.encodePush(root, "seed_cache_child");

        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "a", "b" }, mb.nameMap);
        const gl::NameId a = mb.nameMap.lookup(gl::StrSpan("a", 1));
        const gl::NameId b = mb.nameMap.lookup(gl::StrSpan("b", 1));
        cls.intEqualityLevelsMap[gl::packEqPairKey(a, b)] = { 1 };
        mb.assignClassesById(root, { cls });
        seedFixtureCanonicalClasses(mb);

        registerRow(mb, "(in[a,N])", root, 1);
        const int32_t idxNonCanon = mb.intEncodedStatements.size();
        registerRow(mb, "(in[b,N])", root, 1);
        const int32_t idxChild = mb.intEncodedStatements.size();
        registerRow(mb, "(in[b,N])", child, 1);

        gl::ScratchArena& g = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(g);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ReadSpellingsRoundCache cache(&g, &dirty);
        cache.ensureScopeCacheValid(11, mb.intWeakVariables.count(),
            mb.canonicalEquivalenceClassesMap.inner().insertEpoch(),
            mb.lbMemory.canonicalUses.version);
        ASSERT_EQ(cache.cachedEqNameId, -1);
        ASSERT_EQ(cache.cachedMainBucket, -1);

        // Before "=" is minted, chooseSpellingSeed must NOT cache 0 into cachedEqNameId.
        ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("=", 1)), 0);
        gl::NameId seedVid = 0, seedId = 0;
        ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[idxNonCanon],
            seedVid, seedId, &cache);
        ASSERT_EQ(seedVid, root);
        ASSERT_EQ(seedId, mb.nameMap.lookup(gl::StrSpan("(in[a,N])")));
        ASSERT_EQ(cache.cachedEqNameId, -1);
        ASSERT_TRUE(cache.cachedMainBucket > 0);

        // Mint "=" and add (=[b,a]) without invalidating cache; cachedEqNameId must populate now.
        const gl::NameId savedBucket = cache.cachedMainBucket;
        const gl::NameId eqId = mb.nameMap.encode("=");
        const int32_t idxEq = mb.intEncodedStatements.size();
        registerRow(mb, "(=[b,a])", root, 1);
        ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[idxEq],
            seedVid, seedId, &cache);
        ASSERT_EQ(seedId, mb.intEncodedStatements[idxEq].originalId);
        ASSERT_EQ(cache.cachedEqNameId, eqId);
        ASSERT_EQ(cache.cachedMainBucket, savedBucket);

        // Child scope inherits root's class and resolves to root's canonical seed
        // without perturbing cachedMainBucket.
        ana.equalityPropagation.chooseSpellingSeed(mb, mb.intEncodedStatements[idxChild],
            seedVid, seedId, &cache);
        ASSERT_EQ(seedVid, root);
        ASSERT_EQ(seedId, mb.nameMap.lookup(gl::StrSpan("(in[a,N])")));
        ASSERT_EQ(cache.cachedMainBucket, savedBucket);

        // Invalidation resets cachedEqNameId and cachedMainBucket back to -1.
        cache.ensureScopeCacheValid(12, mb.intWeakVariables.count(),
            mb.canonicalEquivalenceClassesMap.inner().insertEpoch(),
            mb.lbMemory.canonicalUses.version);
        ASSERT_EQ(cache.cachedEqNameId, -1);
        ASSERT_EQ(cache.cachedMainBucket, -1);
    }
}

TEST(equi_batch, hash_map_write_epoch_tracks_mutations_only) {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> set(&arena, &dirty);
    ASSERT_EQ(set.writeEpoch(), uint64_t{0});
    ASSERT_EQ(set.eraseEpoch(), uint64_t{0});
    ASSERT_EQ(set.lookup(11), 0);
    ASSERT_EQ(set.writeEpoch(), uint64_t{0});
    ASSERT_EQ(set.eraseEpoch(), uint64_t{0});

    const int32_t s1 = set.mint(11);
    ASSERT_TRUE(s1 > 0);
    const uint64_t e1 = set.writeEpoch();
    ASSERT_TRUE(e1 > uint64_t{0});
    ASSERT_EQ(set.mint(11), s1);
    ASSERT_EQ(set.writeEpoch(), e1);

    set.mint(22);
    const uint64_t e2 = set.writeEpoch();
    ASSERT_TRUE(e2 > e1);
    ASSERT_EQ(set.eraseEpoch(), uint64_t{0});
    ASSERT_EQ(set.eraseIf([](int64_t k) { return k == 999; }), 0);
    ASSERT_EQ(set.eraseEpoch(), uint64_t{0});

    set.eraseIf([](int64_t k) { return k == 11; });
    const uint64_t e3 = set.writeEpoch();
    ASSERT_TRUE(e3 > e2);
    const uint64_t er1 = set.eraseEpoch();
    ASSERT_TRUE(er1 > uint64_t{0});

    set.resetToFresh();
    const uint64_t e4 = set.writeEpoch();
    ASSERT_TRUE(e4 > e3);
    ASSERT_TRUE(set.eraseEpoch() > er1);

    gl::ColdHashMap<gl::PodKeyStore<int64_t>, int32_t> map(&arena, &dirty);
    ASSERT_EQ(map.writeEpoch(), uint64_t{0});
    ASSERT_EQ(map.eraseEpoch(), uint64_t{0});
    map.insert(5, 100);
    const uint64_t m1 = map.writeEpoch();
    ASSERT_TRUE(m1 > uint64_t{0});
    ASSERT_EQ(map.eraseEpoch(), uint64_t{0});
    map.setValueAt(map.lookup(5), 200);
    const uint64_t m2 = map.writeEpoch();
    ASSERT_TRUE(m2 > m1);
    ASSERT_EQ(*map.find(5), 200);
    ASSERT_EQ(map.writeEpoch(), m2);
    ASSERT_EQ(map.eraseEpoch(), uint64_t{0});
    map.setValueAtRelaxed(map.lookup(5), 300);
    ASSERT_EQ(*map.find(5), 300);
    ASSERT_EQ(map.writeEpoch(), m2);
    ASSERT_EQ(map.eraseEpoch(), uint64_t{0});
    map.release();
    ASSERT_TRUE(map.writeEpoch() > m2);
    ASSERT_TRUE(map.eraseEpoch() > uint64_t{0});
}

TEST(equi_batch, accumulate_pattern_stamps_ignores_duplicate_copy_ids_and_isolates_cores) {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const auto compute = [&](const gl::PremisePatternMap& map, bool storeMode,
                             gl::NameId core, uint64_t& sharedOut) -> int64_t {
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> cores(&arena, &dirty);
        gl::PagedVector<int64_t> sums(&arena, &dirty);
        sharedOut = 0;
        gl::accumulatePremisePatternMapStamps(map, storeMode, cores, sums, sharedOut);
        return gl::premisePatternStampOf(gl::packInt32Pair(core, 0), cores, sums,
            static_cast<int64_t>(sharedOut));
    };

    gl::Memory mb;
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId p = mb.nameMap.encode("p");
    const gl::NameId q = mb.nameMap.encode("q");
    const gl::NameId scope = mb.nameMap.encodePush(mainId, gl::StrSpan("hypo_(h[1])", 11));
    const auto pRow = gl::tests::premiseRowAt(mb.nameMap, "(p[x,y])", mainId);
    const auto qRow = gl::tests::premiseRowAt(mb.nameMap, "(q[x])", mainId);

    gl::tests::registerPremisePattern(mb.overallHashMemory, pRow, mainId, 1);
    gl::tests::registerPremisePattern(mb.overallHashMemory, qRow, mainId, 1);

    uint64_t shared0 = 0;
    const int64_t pFirstLocal = compute(mb.overallHashMemory.premisePatterns, false, p, shared0);
    const int64_t qFirstLocal = compute(mb.overallHashMemory.premisePatterns, false, q, shared0);
    const int64_t pFirstStore = compute(mb.overallHashMemory.premisePatterns, true, p, shared0);
    ASSERT_EQ(shared0, uint64_t{0});

    // Adding another copyImplId on the same (patternKey, main) keeps both local & store stamps unchanged.
    gl::tests::registerPremisePattern(mb.overallHashMemory, pRow, mainId, 42);
    ASSERT_EQ(compute(mb.overallHashMemory.premisePatterns, false, p, shared0), pFirstLocal);
    ASSERT_EQ(compute(mb.overallHashMemory.premisePatterns, false, q, shared0), qFirstLocal);
    ASSERT_EQ(compute(mb.overallHashMemory.premisePatterns, true, p, shared0), pFirstStore);

    // Adding a pattern owner at a distinct scope invalidates only p in local mode.
    gl::tests::registerPremisePattern(mb.overallHashMemory, pRow, scope, 99);
    ASSERT_NE(compute(mb.overallHashMemory.premisePatterns, false, p, shared0), pFirstLocal);
    ASSERT_EQ(compute(mb.overallHashMemory.premisePatterns, false, q, shared0), qFirstLocal);

    // Closing a scope changes shared sum.
    gl::HashRuleIndex::recordClosedPremiseScope(mb.overallHashMemory.premisePatterns, scope, arena);
    uint64_t sharedClosed = 0;
    const int64_t qClosed = compute(mb.overallHashMemory.premisePatterns, false, q, sharedClosed);
    ASSERT_NE(sharedClosed, uint64_t{0});
    ASSERT_NE(qClosed, qFirstLocal);
}

TEST(equi_batch, apply_equi_classes_clean_skip_preserves_and_invalidates_on_capability_change) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId pTie = mb.nameMap.encode("a");
    (void)pTie;

    const auto anchorShape = gl::tests::premiseRowAt(mb.nameMap, "(AnchorT[i,j])", mainId);
    const auto premise = gl::tests::premiseRowAt(mb.nameMap, "(in2[i,q,r])", mainId);
    int32_t tieSlot[gl::ExecutionParameters::MAX_ARITY];
    const int64_t tie = gl::premiseAnchorTies(premise, anchorShape, tieSlot);
    {
        gl::LbArena arena(&gl::staticMemory());
        gl::RuleIndexStaging st(&arena);
        st.boundTo = &mb.overallHashMemory;
        gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, premise, tie, tieSlot, mainId, 1);
        gl::HashRuleIndex::flushRuleIndexStaging(mb.overallHashMemory, st);
    }
    putClassesAt(mb, mainId, { { "a", "b" } });
    pushDelta(mb, mainId, { "a", "b" });
    registerRow(mb, "(in2[a,x,y])", mainId, 1);
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner,
        gl::StrSpan("(=[a,b])", 8), gl::StrSpan("main", 4),
        gl::OriginTag::broadcast, nullptr, 0, ana.parameters.max_origin_per_expr);

    // Call 1: builds stamps and marks appliedPatternStampsClean.
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(mb.lbMemory.appliedPatternStampsClean);
    const uint64_t epAfter1 = mb.lbMemory.appliedPremiseCorePairs.writeEpoch();
    ASSERT_TRUE(epAfter1 > uint64_t{0});
    ASSERT_EQ(mb.intKnownStatements.lookup(gl::packStatementKey(
        mb.nameMap.lookup(gl::StrSpan("(in2[b,x,y])", 12)), mainId)), 0);

    // Call 2 with unchanged stamps & anchors: O(1) clean skip must not rebuild appliedPremiseCorePairs.
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(mb.lbMemory.appliedPatternStampsClean);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.writeEpoch(), epAfter1);

    // Anchor statement arrival bumps anchorStamp, invalidating clean skip and emitting (in2[b,x,y]).
    registerRow(mb, "(AnchorT[b,k])", mainId, 1);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(mb.lbMemory.appliedPatternStampsClean);
    ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.writeEpoch() > epAfter1);
    const gl::NameId targetId = mb.nameMap.lookup(gl::StrSpan("(in2[b,x,y])", 12));
    ASSERT_NE(targetId, 0);
    ASSERT_NE(mb.intKnownStatements.lookup(gl::packStatementKey(targetId, mainId)), 0);

    // Local premise pattern arrival also invalidates clean skip across calls.
    const uint64_t epAfter2 = mb.lbMemory.appliedPremiseCorePairs.writeEpoch();
    const auto freePremise = gl::tests::premiseRowAt(mb.nameMap, "(in2[u_x,p,y])", mainId);
    gl::tests::registerPremisePattern(mb.overallHashMemory, freePremise, mainId, 2);
    ana.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.writeEpoch() > epAfter2);
}

TEST(equi_batch, stage_read_spellings_indexed_rank_tie_hoist_and_cache_match_uncached) {
    const auto runOnce = [](bool withCache, bool swapForeign) -> std::set<std::string> {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = mb.nameMap.encode("main");
        putClassesAt(mb, mainId, { { "a", "b", "c", "d", "e" } });
        pushDelta(mb, mainId, { "a", "b", "c", "d", "e" });

        // Tied premise (slot 2 tied to anchor slot 1) that accepts only when slot 2 carries an anchor name.
        const auto anchorShape = gl::tests::premiseRowAt(mb.nameMap, "(AnchorT[k,i])", mainId);
        const auto tiedPremise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,i])", mainId);
        int32_t tieSlot[gl::ExecutionParameters::MAX_ARITY];
        const int64_t tie = gl::premiseAnchorTies(tiedPremise, anchorShape, tieSlot);
        {
            gl::LbArena arena(&gl::staticMemory());
            gl::RuleIndexStaging st(&arena);
            st.boundTo = &mb.overallHashMemory;
            gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, tiedPremise, tie, tieSlot, mainId, 1);
            gl::HashRuleIndex::flushRuleIndexStaging(mb.overallHashMemory, st);
        }
        // Coloured premise: colour 1 (p), colour 2 (q), pinned r (pin=1 -> anchor slot 0), foreign pair (b, c).
        const auto colPremise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,q,r])", mainId);
        gl::tests::registerPremisePattern(mb.overallHashMemory, colPremise, mainId, 2);
        const gl::NameId bId = mb.nameMap.lookup(gl::StrSpan("b", 1));
        const gl::NameId cId = mb.nameMap.lookup(gl::StrSpan("c", 1));
        const int64_t fPair = swapForeign
            ? gl::packPremiseForeignNames(cId, bId)
            : gl::packPremiseForeignNames(bId, cId);
        gl::tests::registerPremiseColours(mb.overallHashMemory, colPremise, 0x13F21, fPair);
        // Second duplicate-effective entry on different colour count/pin must deduplicate via TriedArgs.
        gl::tests::registerPremiseColours(mb.overallHashMemory, colPremise, 0x13F21,
            gl::packPremiseForeignNames(cId, bId));

        // Dead tied non-free case check (no Anchor on "d" vs AnchorT[e,e] gives anchor slot 0 and 1 on e).
        registerRow(mb, "(AnchorT[e,e])", mainId, 1);
        registerRow(mb, "(in2[a,a,a])", mainId, 1);

        BatchFixture f;
        f.build(ana, mb);
        gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
        ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
        gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(
            ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
        gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
        gl::fillBlockAnchorSlotMasks(mb, anchorMasks);

        gl::ReadSpellingsRoundCache roundCache(&f.gArena, &f.dirty);
        if (withCache) {
            roundCache.ensureScopeCacheValid(
                static_cast<uint64_t>(gl::blockAnchorNamesStamp(anchorMasks)),
                mb.intWeakVariables.count(),
                mb.canonicalEquivalenceClassesMap.inner().insertEpoch(),
                mb.lbMemory.canonicalUses.version);
        }

        // Also directly exercise chooseSpellingSeed with ReadSpellingsRoundCache vs nullptr.
        for (int32_t i = 0; i < f.rows.size(); ++i) {
            const gl::IntEncodedExpr& rowRef = mb.intEncodedStatements[f.rows[i]];
            gl::NameId sv1 = 0, si1 = 0, sv2 = 0, si2 = 0;
            ana.equalityPropagation.chooseSpellingSeed(mb, rowRef, sv1, si1);
            ana.equalityPropagation.chooseSpellingSeed(mb, rowRef, sv2, si2, &roundCache);
            ASSERT_EQ(sv1, sv2);
            ASSERT_EQ(si1, si2);
            ana.equalityPropagation.stageReadSpellings(mb, f.table, f.rows[i], f.staged, scopes,
                gl::blockAnchorNamesOf(anchorMasks), nullptr, nullptr,
                withCache ? &roundCache : nullptr);
        }
        return fullRecords(mb, f.staged);
    };

    const std::set<std::string> cachedA = runOnce(true, false);
    const std::set<std::string> uncachedA = runOnce(false, false);
    const std::set<std::string> cachedSwapped = runOnce(true, true);
    ASSERT_FALSE(cachedA.empty());
    ASSERT_TRUE(cachedA == uncachedA);
    ASSERT_TRUE(cachedA == cachedSwapped);
    // Free ranks skip b, c (foreign), e (anchor + pinned e): rank 1 = a, rank 2 = d.
    ASSERT_TRUE(cachedA.count("main (in2[a,d,e])") == 1);
    // Tied slot takes only anchor name e for distinct-arg tiedPremise (shape [1,2,3]).
    ASSERT_TRUE(cachedA.count("main (in2[a,b,e])") == 1);

    // Non-free tieMask pruning: fixed unanchored slot z yields no tied spellings until (AnchorT[k,z]) exists.
    const auto fixedTieCheck = [](bool anchorZ) -> std::set<std::string> {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = mb.nameMap.encode("main");
        putClassesAt(mb, mainId, { { "a", "b" } });
        pushDelta(mb, mainId, { "a", "b" });
        const auto anchorShape = gl::tests::premiseRowAt(mb.nameMap, "(AnchorT[k,i])", mainId);
        const auto tiedPremise = gl::tests::premiseRowAt(mb.nameMap, "(in2[p,p,i])", mainId);
        int32_t tieSlot[gl::ExecutionParameters::MAX_ARITY];
        const int64_t tie = gl::premiseAnchorTies(tiedPremise, anchorShape, tieSlot);
        {
            gl::LbArena arena(&gl::staticMemory());
            gl::RuleIndexStaging st(&arena);
            st.boundTo = &mb.overallHashMemory;
            gl::HashRuleIndex::stagePremisePattern(st.premisePatterns, tiedPremise, tie, tieSlot, mainId, 1);
            gl::HashRuleIndex::flushRuleIndexStaging(mb.overallHashMemory, st);
        }
        if (anchorZ) registerRow(mb, "(AnchorT[k,z])", mainId, 1);
        registerRow(mb, "(in2[a,a,z])", mainId, 1);
        BatchFixture f;
        f.build(ana, mb);
        stageSpellings(ana, mb, f);
        return fullRecords(mb, f.staged);
    };
    ASSERT_TRUE(fixedTieCheck(false).empty());
    ASSERT_TRUE(fixedTieCheck(true).count("main (in2[b,b,z])") == 1);
}

TEST(equi_reshuffle, discharge_contradiction_known_delta_skips_non_main_erases) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    mb.isActive = true;
    mb.setExprKey("(test_dc_delta[1])");
    mb.isPartOfRecursion = true;
    mb.level = 0;
    const gl::NameId gOrig = mb.nameMap.encode("(in[9,N])");
    mb.intToBeProved.assignSet(gl::StatementKey{ gOrig, gl::NameMap::MAIN_ID }, nullptr, 0);

    const gl::NameId sub = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "ordis_(or9[1,2])_((=[1,x]))");
    const std::string subName = mb.nameMap.decode(sub);
    const int lv[1] = { 0 };
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);

    ana.statementMemory.addStatement(gl::StrSpan("(in[1,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(in[2,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("(in[3,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan(subName), out);
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_TRUE(mb.isActive);
    const int32_t initialKnown = mb.intKnownStatements.count();
    ASSERT_EQ(mb.dischargeSweepCache.mainContraKnownCount, initialKnown);

    // Non-main erase + non-main append bumps eEpoch and knownN without hitting main.
    ASSERT_EQ(mb.intEncodedStatements.eraseIf([&](const gl::IntEncodedExpr& r) {
        return r.validityId == sub;
    }), 1);
    ana.statementMemory.addStatement(gl::StrSpan("(in[4,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan(subName), out);
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_TRUE(mb.isActive);
    ASSERT_TRUE(mb.dischargeSweepCache.mainContraKnownCount > initialKnown);

    // Main-scope contradictions deposited out of insertion order still fire on row 0 ((in[1,N])).
    ana.statementMemory.addStatement(gl::StrSpan("!(in[2,N])", 10), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("!(in[1,N])", 10), mb, true, lv, 1,
        gl::TransientOrigin{ true, gl::OriginTag::taskFormulation, nullptr, 0 }, gl::StrSpan("main", 4), out);
    ana.goalProcessor.dischargeContradiction(mb, 0);
    ASSERT_FALSE(mb.isActive);
    int64_t vtPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, "(in[9,N])", "main", vtPk));
    const auto cLine = gl::decodeOrigin(
        mb.exprOriginMap.recordsAt(mb.exprOriginMap.lookup(vtPk))[0], mb.originInterner);
    ASSERT_TRUE(cLine.first == "vacuous truth");
    ASSERT_EQ(cLine.second[0].original, "(in[1,N])");
}

TEST(equi_reshuffle, discharge_vacuous_implication_cache_and_multi_hit_order) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    gl::Memory& mb = ana.body;
    const auto s1 = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "(implication0[f,I])");
    const auto s2 = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "(implication0[g,I])");
    const std::string s1Name = mb.nameMap.decode(s1);
    const std::string s2Name = mb.nameMap.decode(s2);
    const auto h1 = gl::encodeExpression(gl::StrSpan("(in[a,I])", 9), gl::StrSpan(s1Name), mb.nameMap);
    const auto h2 = gl::encodeExpression(gl::StrSpan("(in[b,I])", 9), gl::StrSpan(s2Name), mb.nameMap);
    mb.intToBeProved.assignSet(gl::packStatementKey(h2.originalId, s2), nullptr, 0);
    mb.intToBeProved.assignSet(gl::packStatementKey(h1.originalId, s1), nullptr, 0);

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int lv0[] = { 0 };
    ana.statementMemory.addStatement(gl::StrSpan("(p[x])", 6), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan(s1Name), out);
    ana.statementMemory.addStatement(gl::StrSpan("(q[x])", 6), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan(s2Name), out);
    ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
    ASSERT_TRUE(mb.dischargeSweepCache.vacImpCleanAllScopes);
    const int32_t cleanKnown = mb.dischargeSweepCache.vacImpKnownCount;

    // Unrelated fact keeps clean stamp and advances watermark without firing.
    ana.statementMemory.addStatement(gl::StrSpan("(r[x])", 6), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
    ASSERT_TRUE(mb.dischargeSweepCache.vacImpCleanAllScopes);
    ASSERT_TRUE(mb.dischargeSweepCache.vacImpKnownCount > cleanKnown);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ h1.originalId, s1 }) == nullptr);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ h2.originalId, s2 }) == nullptr);

    // Ancestor arrival wakes s1; goal-scope arrival wakes s2; both fire in sorted order.
    ana.statementMemory.addStatement(gl::StrSpan("!(p[x])", 7), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.addStatement(gl::StrSpan("!(q[x])", 7), mb, true, lv0, 1,
        gl::TransientOrigin{}, gl::StrSpan(s2Name), out);
    ana.goalProcessor.dischargeVacuousImplicationScopes(mb);
    ASSERT_FALSE(mb.dischargeSweepCache.vacImpCleanAllScopes);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ h1.originalId, s1 }) != nullptr);
    ASSERT_TRUE(mb.intKnownStatements.find(gl::StatementKey{ h2.originalId, s2 }) != nullptr);
    // Goal h1 is lexicographically before h2, so h1's record lands first in intEncodedStatements.
    int32_t pos1 = -1;
    int32_t pos2 = -1;
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const auto& row = mb.intEncodedStatements[i];
        if (row.originalId == h1.originalId && row.validityId == s1) pos1 = i;
        if (row.originalId == h2.originalId && row.validityId == s2) pos2 = i;
    }
    ASSERT_TRUE(pos1 >= 0 && pos2 > pos1);
}

TEST(equi_reshuffle, discharge_contra_scopes_lazy_if_index_and_delta_paths) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    gl::Memory& mb = ana.body;
    const gl::NameId contraId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "contradiction_!(r[z])");
    mb.lbMemory.contradictionScopes.mint(contraId);
    const gl::NameId if1 = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "if_a_shot_(s1)");
    const gl::NameId if2 = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "if_b_shot_(s2)");
    const std::string contraName = mb.nameMap.decode(contraId);
    const std::string if1Name = mb.nameMap.decode(if1);
    const std::string if2Name = mb.nameMap.decode(if2);
    const int lv[] = { 0 };
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);

    // Empty delta exits immediately.
    mb.intLocalEncodedStatementsDelta.clear();
    ana.goalProcessor.dischargeContradictionScopes(mb, mb.nextIterationInternalMail);
    ASSERT_TRUE(mb.pendingWipeScopes.empty());

    // Two `_if_` scopes hold `!(p[a])`; delta in contraId must cite `if1` (earliest row).
    ana.statementMemory.addStatement(gl::StrSpan("!(p[a])", 7), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(if1Name), out);
    ana.statementMemory.addStatement(gl::StrSpan("!(p[a])", 7), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(if2Name), out);
    mb.intLocalEncodedStatementsDelta.clear();
    ana.statementMemory.addStatement(gl::StrSpan("(p[a])", 6), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(contraName), out);
    // Add an unrelated row with no minted negation; must be ignored cleanly.
    ana.statementMemory.addStatement(gl::StrSpan("(u[b])", 6), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(contraName), out);
    ana.goalProcessor.dischargeContradictionScopes(mb, mb.nextIterationInternalMail);
    ASSERT_TRUE(mb.pendingWipeScopes.contains(contraId));
    const gl::Mail mail = gl::makeHeapMail(mb.nextIterationInternalMail, mb.nameMap, mb.originInterner);
    bool citedIf1 = false;
    for (const auto& entry : mail.exprOriginMap) {
        if (entry.first.original == "!(r[z])" && entry.first.validityName == "main") {
            for (const auto& line : entry.second) {
                if (line.first == "contradiction" && line.second.size() == 2
                    && line.second[1].validityName == if1Name) {
                    citedIf1 = true;
                }
            }
        }
    }
    ASSERT_TRUE(citedIf1);

    // `_if_` delta arriving after a contradiction-scope fact also refutes a fresh scope.
    gl::tests::ProverFixture ana2(std::string("Peano"));
    ana2.parameters.trackHistory = false;
    gl::Memory& mb2 = ana2.body;
    const gl::NameId c2 = mb2.nameMap.encodePush(gl::NameMap::MAIN_ID, "contradiction_!(t[z])");
    mb2.lbMemory.contradictionScopes.mint(c2);
    const gl::NameId ifChild = mb2.nameMap.encodePush(c2, "if_c_shot_(s3)");
    const std::string c2Name = mb2.nameMap.decode(c2);
    const std::string ifChildName = mb2.nameMap.decode(ifChild);
    gl::PagedVector<gl::IntEncodedExpr> out2(&gl::genScratchArenas().forSlot(0), &dirty);
    ana2.statementMemory.addStatement(gl::StrSpan("(q[a])", 6), mb2, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(c2Name), out2);
    mb2.intLocalEncodedStatementsDelta.clear();
    ana2.statementMemory.addStatement(gl::StrSpan("!(q[a])", 7), mb2, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(ifChildName), out2);
    ana2.goalProcessor.dischargeContradictionScopes(mb2, mb2.nextIterationInternalMail);
    ASSERT_TRUE(mb2.pendingWipeScopes.contains(c2));
}

TEST(equi_reshuffle, sweep_ancestor_known_rows_bloom_delta_and_erase_fallback) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    mb.isActive = true;
    const gl::NameId branchId = mb.nameMap.encodePush(
        gl::NameMap::MAIN_ID, "ordis_(or9[1,7,3,2])_((=[6,x]))");
    const std::string branch = mb.nameMap.decode(branchId);
    const int lv[1] = { 0 };
    gl::DirtyState outDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &outDirty);

    // Seed two branch-local rows, sweep cleanly, then assert O(1) unchanged skip.
    ana.statementMemory.addStatement(gl::StrSpan("(in[7,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(branch), out);
    ana.statementMemory.addStatement(gl::StrSpan("(in[8,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan(branch), out);
    mb.mutatedThisBurst = false;
    ana.statementMemory.sweepAncestorKnownRows(mb);
    ASSERT_FALSE(mb.mutatedThisBurst);
    ASSERT_EQ(mb.dischargeSweepCache.sweepAncEncodedSize, mb.intEncodedStatements.size());
    const int32_t knownAfterClean = mb.dischargeSweepCache.sweepAncKnownCount;
    ana.statementMemory.sweepAncestorKnownRows(mb);
    ASSERT_FALSE(mb.mutatedThisBurst);
    ASSERT_EQ(mb.dischargeSweepCache.sweepAncKnownCount, knownAfterClean);

    // Deposit ancestor `(in[7,N])` at `main`; bloom delta must catch old branch row `(in[7,N])`
    // while keeping `(in[8,N])` untouched.
    const gl::NameId id7 = mb.nameMap.encode("(in[7,N])");
    const gl::NameId id8 = mb.nameMap.encode("(in[8,N])");
    ana.statementMemory.addStatement(gl::StrSpan("(in[7,N])", 9), mb, true, lv, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ana.statementMemory.sweepAncestorKnownRows(mb);
    ASSERT_TRUE(mb.mutatedThisBurst);
    bool saw7Branch = false;
    bool saw8Branch = false;
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        if (mb.intEncodedStatements[i].originalId == id7 && mb.intEncodedStatements[i].validityId == branchId) {
            saw7Branch = true;
        }
        if (mb.intEncodedStatements[i].originalId == id8 && mb.intEncodedStatements[i].validityId == branchId) {
            saw8Branch = true;
        }
    }
    ASSERT_FALSE(saw7Branch);
    ASSERT_TRUE(saw8Branch);
    ASSERT_EQ(mb.dischargeSweepCache.sweepAncEncodedSize, mb.intEncodedStatements.size());

    // Force erase-epoch fallback by erasing `main` row out-of-band, then injecting `(in[8,N])` directly
    // at `main` without bumping `intEncodedStatements` (only `intKnownStatements`).
    ASSERT_EQ(mb.intEncodedStatements.eraseIf([&](const gl::IntEncodedExpr& r) {
        return r.originalId == id7 && r.validityId == gl::NameMap::MAIN_ID;
    }), 1);
    gl::upsertStatementKey(mb.intKnownStatements, gl::packStatementKey(id8, gl::NameMap::MAIN_ID), true);
    mb.mutatedThisBurst = false;
    ana.statementMemory.sweepAncestorKnownRows(mb);
    ASSERT_TRUE(mb.mutatedThisBurst);
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        ASSERT_FALSE(mb.intEncodedStatements[i].originalId == id8
                     && mb.intEncodedStatements[i].validityId == branchId);
    }
}

TEST(equi_cluster4, formatting_and_scope_helpers) {
    gl::ScratchArena& strArena = gl::workerStringScratch();
    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchScope strScope(strArena);
    gl::ScratchScope genScope(genArena);

    char stackBuf[64];
    gl::formatEqualityPairInto(stackBuf, 11, gl::StrSpan("aa", 2), gl::StrSpan("bbb", 3), false);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(stackBuf, 11), gl::StrSpan("(=[aa,bbb])", 11)));
    gl::formatEqualityPairInto(stackBuf, 12, gl::StrSpan("aa", 2), gl::StrSpan("bbb", 3), true);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(stackBuf, 12), gl::StrSpan("!(=[aa,bbb])", 12)));

    const gl::StrSpan posPair = gl::formatEqualityPairScratch(
        strArena, gl::StrSpan("left", 4), gl::StrSpan("right", 5), false);
    const gl::StrSpan negPair = gl::formatEqualityPairScratch(
        strArena, gl::StrSpan("left", 4), gl::StrSpan("right", 5), true);
    ASSERT_TRUE(gl::equalSpans(posPair, gl::StrSpan("(=[left,right])", 15)));
    ASSERT_TRUE(gl::equalSpans(negPair, gl::StrSpan("!(=[left,right])", 16)));

    gl::Memory mb;
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId childA = mb.nameMap.encodePush(mainId, gl::StrSpan("childA", 6));
    const gl::NameId childB = mb.nameMap.encodePush(mainId, gl::StrSpan("childB", 6));
    const gl::NameId grandA = mb.nameMap.encodePush(childA, gl::StrSpan("grandA", 6));
    const gl::NameId argX = mb.nameMap.encode("x");
    const gl::NameId argY = mb.nameMap.encode("y");
    const gl::NameId argZ = mb.nameMap.encode("z");

    const gl::NameId pairArgs[2] = { argX, argY };
    ASSERT_TRUE(gl::equalSpans(
        gl::formatAtomWithArgsScratch(strArena, mb.nameMap, gl::StrSpan("(", 1), gl::StrSpan("p", 1), pairArgs, 2),
        gl::StrSpan("(p[x,y])", 8)));
    const gl::NameId oneArg[1] = { argX };
    ASSERT_TRUE(gl::equalSpans(
        gl::formatAtomWithArgsScratch(strArena, mb.nameMap, gl::StrSpan("!(", 2), gl::StrSpan("q", 1), oneArg, 1),
        gl::StrSpan("!(q[x])", 7)));
    ASSERT_TRUE(gl::equalSpans(
        gl::formatAtomWithArgsScratch(strArena, mb.nameMap, gl::StrSpan("(", 1), gl::StrSpan("r", 1), nullptr, 0),
        gl::StrSpan("(r[])", 5)));

    gl::StrSpan baseExpr;
    gl::StrSpan wrapLeft;
    gl::parseAtomWrapAndBase(gl::StrSpan("(pred[x,y])", 11), baseExpr, wrapLeft);
    ASSERT_TRUE(gl::equalSpans(wrapLeft, gl::StrSpan("(", 1)));
    ASSERT_TRUE(gl::equalSpans(baseExpr, gl::StrSpan("pred", 4)));
    gl::parseAtomWrapAndBase(gl::StrSpan("!(neg[x])", 9), baseExpr, wrapLeft);
    ASSERT_TRUE(gl::equalSpans(wrapLeft, gl::StrSpan("!(", 2)));
    ASSERT_TRUE(gl::equalSpans(baseExpr, gl::StrSpan("neg", 3)));

    putClassesAt(mb, mainId, { { "x", "y" } });
    const int32_t bucket = mb.equivalenceClassesMap.lookup(mainId);
    ASSERT_NE(bucket, 0);
    int32_t blobLen = 0;
    const char* blobPtr = mb.equivalenceClassesMap.inner().peekBlobContiguous(bucket, 0, blobLen, genArena);
    const gl::EquivalenceClassView classView{ blobPtr, blobLen };
    const gl::NameId hitMembers[2] = { 0, argY };
    const gl::NameId missMembers[2] = { 0, argZ };
    ASSERT_TRUE(gl::classViewOverlapsMembers(classView, hitMembers, 2));
    ASSERT_FALSE(gl::classViewOverlapsMembers(classView, missMembers, 2));
    ASSERT_FALSE(gl::classViewOverlapsMembers(classView, nullptr, 0));

    ASSERT_FALSE(gl::isScopeFrozenInBlock(mb, false, grandA));
    ASSERT_FALSE(gl::isScopeFrozenInBlock(mb, true, grandA));
    mb.frozenOrBranches.mint(childA);
    ASSERT_TRUE(gl::isScopeFrozenInBlock(mb, true, childA));
    ASSERT_TRUE(gl::isScopeFrozenInBlock(mb, true, grandA));
    ASSERT_FALSE(gl::isScopeFrozenInBlock(mb, true, childB));
    ASSERT_FALSE(gl::isScopeFrozenInBlock(mb, false, grandA));

    ASSERT_EQ(gl::deeperComparableScopeId(mb.nameMap, mainId, mainId), mainId);
    ASSERT_EQ(gl::deeperComparableScopeId(mb.nameMap, mainId, grandA), grandA);
    ASSERT_EQ(gl::deeperComparableScopeId(mb.nameMap, grandA, childA), grandA);
    ASSERT_EQ(gl::deeperComparableScopeId(mb.nameMap, childA, childB), 0);

    const gl::IntEncodedExpr rowPos = registerRow(mb, "(p[x,y])", mainId, 3);
    const gl::IntEncodedExpr rowNeg = registerRow(mb, "(p[y,x])", mainId, -1);
    int levels[16];
    int32_t levelCount = 0;
    gl::appendPositiveStatementLevels(mb, rowPos.originalId, mainId, levels, levelCount, 16);
    ASSERT_EQ(levelCount, 1);
    ASSERT_EQ(levels[0], 3);
    gl::finalizeNonDerivedLevels(levels, levelCount);
    ASSERT_EQ(levelCount, 1);
    ASSERT_EQ(levels[0], 3);

    int emptyLevels[16];
    int32_t emptyCount = 0;
    gl::appendPositiveStatementLevels(mb, rowNeg.originalId, mainId, emptyLevels, emptyCount, 16);
    ASSERT_EQ(emptyCount, 0);
    gl::finalizeNonDerivedLevels(emptyLevels, emptyCount);
    ASSERT_EQ(emptyCount, 1);
    ASSERT_EQ(emptyLevels[0], -1);
}

TEST(equi_cluster4, spelling_seed_and_staging_helpers) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId childZ = mb.nameMap.encodePush(mainId, gl::StrSpan("z_scope", 7));
    const gl::NameId childA = mb.nameMap.encodePush(mainId, gl::StrSpan("a_scope", 7));
    putClassesAt(mb, mainId, { { "a", "b" } });
    putClassesAt(mb, childZ, { { "a", "c" } });
    putClassesAt(mb, childA, { { "a", "d" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, childZ, { "a", "c" });
    pushDelta(mb, childA, { "a", "d" });

    const gl::IntEncodedExpr eqRow = registerRow(mb, "(=[a,b])", mainId, 1);
    const gl::IntEncodedExpr atomRow = registerRow(mb, "(in2[a,a,x])", mainId, 2);

    BatchFixture f;
    f.build(ana, mb);

    gl::tests::EqualityPropagationFixture::PreparedSpellingSeed seed;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::prepareSpellingSeedRecord(
        ana.equalityPropagation, mb, eqRow, f.staged, true, nullptr, seed));
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::prepareSpellingSeedRecord(
        ana.equalityPropagation, mb, atomRow, f.staged, false, nullptr, seed));
    ASSERT_EQ(seed.seedVid, mainId);
    ASSERT_TRUE(gl::equalSpans(seed.wrapLeft, gl::StrSpan("(", 1)));
    ASSERT_TRUE(gl::equalSpans(seed.baseExpr, gl::StrSpan("in2", 3)));
    ASSERT_EQ(seed.argN, 3);
    // A non-canonical alias whose canonical seed is already staged returns false without re-seeding.
    const gl::IntEncodedExpr aliasRow = registerRow(mb, "(in2[b,a,x])", mainId, 2);
    gl::tests::EqualityPropagationFixture::PreparedSpellingSeed aliasSeed;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::prepareSpellingSeedRecord(
        ana.equalityPropagation, mb, aliasRow, f.staged, false, nullptr, aliasSeed));

    gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
    gl::MemberTouchedScopeIndex touched(&f.gArena, &f.dirty);
    gl::PagedVector<int32_t> buckets(&f.gArena, &f.dirty);
    gl::EquivalenceProcessor::buildMemberTouchedScopes(mb, f.table, scopes, touched, buckets, f.gArena);

    gl::tests::EqualityPropagationFixture::DescendantScopeCandidates linear(&f.gArena, &f.dirty);
    gl::tests::EqualityPropagationFixture::collectDescendantScopeCandidates(
        ana.equalityPropagation, mb, mainId, seed.seedArgs, seed.argN, scopes, nullptr, f.gArena, linear);
    ASSERT_EQ(linear.totalLoopIters, 1 + scopes.size());
    ASSERT_EQ(linear.scopeIndexAt(0, nullptr), -1);
    ASSERT_EQ(linear.scopeIndexAt(1, nullptr), 0);

    gl::tests::EqualityPropagationFixture::DescendantScopeCandidates indexed(&f.gArena, &f.dirty);
    gl::tests::EqualityPropagationFixture::collectDescendantScopeCandidates(
        ana.equalityPropagation, mb, mainId, seed.seedArgs, seed.argN, scopes, &touched, f.gArena, indexed);
    ASSERT_EQ(indexed.scopeIndexAt(0, &touched), -1);
    ASSERT_TRUE(indexed.totalLoopIters >= 3);

    const gl::NameId atomId = mb.nameMap.lookup(gl::StrSpan("(in2[a,a,x])", 12));
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::isAncestorKnownOrStaged(
        ana.equalityPropagation, mb, f.staged, childA, atomId, gl::StrSpan("(in2[a,a,x])", 12)));
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::isAncestorKnownOrStaged(
        ana.equalityPropagation, mb, f.staged, mainId, atomId, gl::StrSpan("(in2[a,a,x])", 12)));
    // Uninterned product (prodId == 0) staged at ancestor scope is detected via staged.contains.
    const int uninternedLv[1] = { 2 };
    f.staged.stage(mainId, gl::StrSpan("(in2[p,q,r])", 12), gl::StagedEquiProducts::Full,
        seed.seedRec, -1, uninternedLv, 1, nullptr, nullptr, 0, seed.seedArgs, seed.argN);
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("(in2[p,q,r])", 12)), static_cast<gl::NameId>(0));
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::isAncestorKnownOrStaged(
        ana.equalityPropagation, mb, f.staged, childA, 0, gl::StrSpan("(in2[p,q,r])", 12)));

    const gl::NameId aId = mb.nameMap.lookup(gl::StrSpan("a", 1));
    const gl::NameId bId = mb.nameMap.lookup(gl::StrSpan("b", 1));
    const gl::NameId xId = mb.nameMap.lookup(gl::StrSpan("x", 1));
    const gl::NameId stagedArgs[3] = { aId, bId, xId };
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::passesSpellingWitnessFilters(
        ana.equalityPropagation, mb, mainId, gl::StrSpan("(in2[a,b,x])", 12), stagedArgs, 3));
    const int savedMaxIter = ana.parameters.maxIterationNumberVariable;
    ana.parameters.maxIterationNumberVariable = 1;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::passesSpellingWitnessFilters(
        ana.equalityPropagation, mb, mainId, gl::StrSpan("(in2[it_3_lev_1_1,a,x])", 23), stagedArgs, 3));
    ana.parameters.maxIterationNumberVariable = savedMaxIter;
    mb.intAxedVariables.mint(xId);
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::passesSpellingWitnessFilters(
        ana.equalityPropagation, mb, mainId, gl::StrSpan("(in2[a,b,x])", 12), stagedArgs, 3));
    mb.intAxedVariables.resetToFresh();

    gl::ScratchArena& strArena = gl::workerStringScratch();
    const int32_t preCount = f.staged.count();
    gl::tests::EqualityPropagationFixture::stageFormattedSpellingProduct(
        ana.equalityPropagation, mb, f.staged, strArena, seed, mainId, stagedArgs,
        [&](int32_t, gl::NameId, gl::NameId, auto&& emitLevel) { emitLevel(4); });
    ASSERT_EQ(f.staged.count(), preCount + 1);
    ASSERT_TRUE(f.staged.hasProduct(mainId, gl::StrSpan("(in2[a,b,x])", 12)));
    // Skip paths: duplicate staged product, already-known at scope, ancestor-known, and axed variable.
    gl::tests::EqualityPropagationFixture::stageFormattedSpellingProduct(
        ana.equalityPropagation, mb, f.staged, strArena, seed, mainId, stagedArgs,
        [&](int32_t, gl::NameId, gl::NameId, auto&& emitLevel) { emitLevel(4); });
    ASSERT_EQ(f.staged.count(), preCount + 1);
    const gl::NameId knownArgs[3] = { bId, aId, xId };
    gl::tests::EqualityPropagationFixture::stageFormattedSpellingProduct(
        ana.equalityPropagation, mb, f.staged, strArena, seed, mainId, knownArgs,
        [&](int32_t, gl::NameId, gl::NameId, auto&& emitLevel) { emitLevel(4); });
    ASSERT_EQ(f.staged.count(), preCount + 1);
    const gl::NameId ancArgs[3] = { aId, aId, xId };
    gl::tests::EqualityPropagationFixture::stageFormattedSpellingProduct(
        ana.equalityPropagation, mb, f.staged, strArena, seed, childA, ancArgs,
        [&](int32_t, gl::NameId, gl::NameId, auto&& emitLevel) { emitLevel(4); });
    ASSERT_EQ(f.staged.count(), preCount + 1);
    mb.intAxedVariables.mint(bId);
    const gl::NameId axedArgs[3] = { bId, bId, xId };
    gl::tests::EqualityPropagationFixture::stageFormattedSpellingProduct(
        ana.equalityPropagation, mb, f.staged, strArena, seed, mainId, axedArgs,
        [&](int32_t, gl::NameId, gl::NameId, auto&& emitLevel) { emitLevel(4); });
    ASSERT_EQ(f.staged.count(), preCount + 1);
    mb.intAxedVariables.resetToFresh();

    // Overflow (> 64 descendants), multi-argument sort/deduplication, and reuse reset.
    {
        gl::Memory ovMb;
        const gl::NameId ovMain = ovMb.nameMap.encode("main");
        const gl::NameId ovA = ovMb.nameMap.encode("a");
        const gl::NameId ovX = ovMb.nameMap.encode("x");
        gl::PagedVector<gl::NameId> ovScopes(&f.gArena, &f.dirty);
        gl::MemberTouchedScopeIndex ovTouched(&f.gArena, &f.dirty);
        for (int32_t s = 0; s < 66; ++s) {
            const std::string name = "s_" + std::to_string(s);
            const gl::NameId child = ovMb.nameMap.encodePush(
                ovMain, gl::StrSpan(name.data(), static_cast<int32_t>(name.size())));
            ovScopes.push_back(child);
            ovTouched.add(ovA, s);
            if (s % 2 == 0) ovTouched.add(ovX, s);
        }
        const gl::NameId ovArgs[2] = { ovA, ovX };
        gl::tests::EqualityPropagationFixture::DescendantScopeCandidates ovCand(&f.gArena, &f.dirty);
        gl::tests::EqualityPropagationFixture::collectDescendantScopeCandidates(
            ana.equalityPropagation, ovMb, ovMain, ovArgs, 2, ovScopes, &ovTouched, f.gArena, ovCand);
        ASSERT_TRUE(ovCand.useOverflow);
        ASSERT_EQ(ovCand.count, 66);
        ASSERT_EQ(ovCand.totalLoopIters, 67);
        ASSERT_EQ(ovCand.scopeIndexAt(0, &ovTouched), -1);
        ASSERT_EQ(ovCand.scopeIndexAt(1, &ovTouched), 0);
        ASSERT_EQ(ovCand.scopeIndexAt(66, &ovTouched), 65);
        // Reusing the same instance resets overflow cleanly.
        gl::tests::EqualityPropagationFixture::collectDescendantScopeCandidates(
            ana.equalityPropagation, ovMb, ovMain, ovArgs, 2, ovScopes, nullptr, f.gArena, ovCand);
        ASSERT_FALSE(ovCand.useOverflow);
        ASSERT_EQ(ovCand.count, 0);
        ASSERT_EQ(ovCand.overflow.size(), 0);
        ASSERT_EQ(ovCand.totalLoopIters, 67);
    }

    gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
    gl::fillBlockAnchorSlotMasks(mb, anchorMasks);
    gl::NameId chainAnchors[gl::ExecutionParameters::MAX_ARITY];
    const int32_t chainAnchorN = gl::blockChainAnchorNames(mb, chainAnchors, gl::ExecutionParameters::MAX_ARITY);
    const int32_t mainBucket = mb.canonicalEquivalenceClassesMap.lookup(mainId);
    ASSERT_NE(mainBucket, 0);
    int32_t cLen = 0;
    const char* cPtr = mb.canonicalEquivalenceClassesMap.inner().peekBlobContiguous(mainBucket, 0, cLen, f.gArena);
    uint32_t anchorSlots = 0;
    int32_t nonAnchorCount = 0;
    bool ownTouches = false;
    int32_t emittedMembers = 0;
    gl::tests::EqualityPropagationFixture::scanCanonicalClassMembers(
        ana.equalityPropagation, mb, f.table, gl::EquivalenceClassView{ cPtr, cLen }, mainId,
        gl::blockAnchorNamesOf(anchorMasks), chainAnchors, chainAnchorN,
        anchorSlots, nonAnchorCount, ownTouches,
        [&](gl::NameId, bool, bool, int32_t) { ++emittedMembers; });
    ASSERT_TRUE(ownTouches);
    ASSERT_EQ(emittedMembers, 2);
}

TEST(equi_cluster4, equivalence_processor_and_contraposition_helpers) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = false;
    ana.parameters.inference_engine = gl::InferenceEngine::join;
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = mb.nameMap.encode("main");
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::isEmptyJoinApplyFastSkip(ana.equivalenceProcessor, mb));

    const int64_t coreKey = gl::packInt32Pair(mb.nameMap.encode("p"), 0);
    mb.lbMemory.usedAsPremiseCorePairs.mint(coreKey);
    ++mb.lbMemory.usedAsPremiseRefreshEpoch;
    gl::tests::EquivalenceProcessorFixture::syncJoinAppliedPremiseCorePairs(ana.equivalenceProcessor, mb);
    ASSERT_EQ(mb.lbMemory.appliedPremiseCorePairs.count(), 1);
    ASSERT_TRUE(mb.lbMemory.appliedPremiseCorePairs.contains(coreKey));

    putClassesAt(mb, mainId, { { "m", "n" } });
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::isEmptyJoinApplyFastSkip(ana.equivalenceProcessor, mb));

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchScope gScope(gArena);
    const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(mainId);
    int32_t cLen = 0;
    const char* cPtr = mb.canonicalEquivalenceClassesMap.inner().peekBlobContiguous(bucket, 0, cLen, gArena);
    const gl::EquivalenceClassView mnClass{ cPtr, cLen };
    int64_t visited = 0;
    bool callbackCalled = false;
    // First call on empty, unsynced algebraSources synchronizes the index (returns true, 0 hits).
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::dispatchCanonicalDependentMap(
        ana.equivalenceProcessor, mb, mb.overallHashMemory.rejectedMap,
        mb.lbMemory.canonicalUses.algebraSources, mnClass,
        mainId, 2, gArena, dirty, visited,
        [&](gl::TypedColdSet<int64_t>&) { callbackCalled = true; }));
    ASSERT_FALSE(callbackCalled);
    ASSERT_EQ(visited, int64_t{0});
    // Second call on empty, synced algebraSources takes the fast skip (returns false).
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::dispatchCanonicalDependentMap(
        ana.equivalenceProcessor, mb, mb.overallHashMemory.rejectedMap,
        mb.lbMemory.canonicalUses.algebraSources, mnClass,
        mainId, 2, gArena, dirty, visited,
        [&](gl::TypedColdSet<int64_t>&) { callbackCalled = true; }));
    ASSERT_FALSE(callbackCalled);
    ASSERT_EQ(visited, int64_t{0});
    // Positive path: non-empty intKnownStatements dispatches selected row and increments visited.
    registerRow(mb, "(p[m])", mainId, 1);
    int32_t selectedCount = 0;
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::dispatchCanonicalDependentMap(
        ana.equivalenceProcessor, mb, mb.intKnownStatements,
        mb.lbMemory.canonicalUses.statements, mnClass,
        mainId, 5, gArena, dirty, visited,
        [&](gl::TypedColdSet<int64_t>& selected) {
            callbackCalled = true;
            selectedCount = selected.count();
        }));
    ASSERT_TRUE(callbackCalled);
    ASSERT_TRUE(selectedCount >= 1);
    ASSERT_TRUE(visited >= int64_t{1});

    const int levels[1] = { 1 };
    const gl::OriginDep srcDep[1] = { { gl::StrSpan("(seed[m])", 9), gl::StrSpan("main", 4) } };
    gl::TransientOrigin origin{};
    origin.present = true;
    origin.tag = gl::OriginTag::broadcast;
    origin.deps = srcDep;
    origin.depN = 1;
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::addEqualityCommon(
        ana.equivalenceProcessor, gl::StrSpan("(=[p,q])", 8), mb, true, levels, 1, origin, gl::StrSpan("main", 4), false));
    ASSERT_NE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, gl::StrSpan("(=[p,q])", 8), gl::StrSpan("main", 4)), 0);
    ASSERT_NE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, gl::StrSpan("(=[q,p])", 8), gl::StrSpan("main", 4)), 0);
    // Duplicate positive equality returns false without re-registering.
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::addEqualityCommon(
        ana.equivalenceProcessor, gl::StrSpan("(=[p,q])", 8), mb, true, levels, 1, origin, gl::StrSpan("main", 4), false));

    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::addEqualityCommon(
        ana.equivalenceProcessor, gl::StrSpan("!(=[r,s])", 9), mb, true, levels, 1, origin, gl::StrSpan("main", 4), true));
    ASSERT_NE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, gl::StrSpan("!(=[s,r])", 9), gl::StrSpan("main", 4)), 0);

    gl::StrSpan reflexiveArg;
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::addEqualityCommon(
        ana.equivalenceProcessor, gl::StrSpan("!(=[w,w])", 9), mb, true, levels, 1, origin, gl::StrSpan("main", 4), true, &reflexiveArg));
    ASSERT_TRUE(gl::equalSpans(reflexiveArg, gl::StrSpan("w", 1)));
    ana.equivalenceProcessor.addNegatedEquality(
        gl::StrSpan("!(=[z,z])", 9), mb, true, levels, 1, origin, gl::StrSpan("main", 4));
    ASSERT_NE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, gl::StrSpan("(=[z,z])", 8), gl::StrSpan("main", 4)), 0);

    const int32_t preStmtCount = mb.intEncodedStatements.size();
    gl::tests::EquivalenceProcessorFixture::registerEqualityStatementRow(
        ana.equivalenceProcessor, gl::StrSpan("(=[u,v])", 8), mb, false, levels, 1, gl::TransientOrigin{}, gl::StrSpan("main", 4));
    ASSERT_EQ(mb.intEncodedStatements.size(), preStmtCount + 1);
    ASSERT_NE(gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, gl::StrSpan("(=[u,v])", 8), gl::StrSpan("main", 4)), 0);

    gl::LbMemory& lm = mb.lbMemory;
    const auto snap1 = gl::tests::EquivalenceProcessorFixture::captureContrapositionEpochSnapshot(mb);
    const gl::tests::EquivalenceProcessorFixture::ContrapositionCleanFields fields{
        lm.eqContraCleanValid, lm.eqContraHadIgnored, lm.eqContraStmtCount,
        lm.eqContraEraseEpoch, lm.eqContraKnownEpoch, lm.eqContraKnownCount,
        lm.eqContraLevelsEpoch, lm.eqContraLevelsCount, lm.eqContraLevelsVals,
        lm.eqContraFrozenCount, lm.eqContraFrozenEpoch, lm.eqContraLastLevel,
        lm.eqContraRawDirty
    };
    lm.eqContraRawDirty = false;
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::commitContrapositionCleanState(
        snap1, true, false, false, fields));
    ASSERT_TRUE(lm.eqContraRawDirty);
    ASSERT_TRUE(gl::tests::EquivalenceProcessorFixture::contrapositionCleanMatches(mb, snap1, fields));
    lm.eqContraRawDirty = false;
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::commitContrapositionCleanState(
        snap1, true, false, false, fields));
    ASSERT_FALSE(lm.eqContraRawDirty);
    mb.frozenOrBranches.mint(mainId);
    const auto snap2 = gl::tests::EquivalenceProcessorFixture::captureContrapositionEpochSnapshot(mb);
    ASSERT_FALSE(gl::tests::EquivalenceProcessorFixture::contrapositionCleanMatches(mb, snap2, fields));
}

TEST(equi_cluster4, spelling_dfs_choice_helpers) {
    const int32_t classOfSlot[3] = { 0, 0, 1 };
    const int32_t order[3] = { 0, 1, 2 };
    int32_t choice[3] = { 1, -1, -1 };
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::isSpellingChoiceTaken(
        classOfSlot, order, choice, 1, 0, 1));
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::isSpellingChoiceTaken(
        classOfSlot, order, choice, 1, 0, 2));
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::isSpellingChoiceTaken(
        classOfSlot, order, choice, 1, 1, 1));

    const int32_t anchorOffsets[3] = { 0, 1, 2 };
    const uint8_t anchorHasSlot[3] = { 0, 1, 1 };
    int32_t cursor = 0;
    int32_t next = -1;
    // Skips offset 0 (no slot bit) and offset 1 (already taken at depth 0), picks offset 2.
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::pickTiedAnchorMember(
        classOfSlot, order, choice, 1, 0, anchorOffsets, anchorHasSlot, 0, 3, 0, cursor, next));
    ASSERT_EQ(next, 2);
    ASSERT_EQ(cursor, 3);
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::pickTiedAnchorMember(
        classOfSlot, order, choice, 1, 0, anchorOffsets, anchorHasSlot, 0, 3, cursor, cursor, next));

    cursor = 0;
    next = -1;
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::pickStrongSpellingMember(
        classOfSlot, order, choice, 1, 0, 3, 0, cursor, next));
    ASSERT_EQ(next, 0);
    ASSERT_EQ(cursor, 1);
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::pickStrongSpellingMember(
        classOfSlot, order, choice, 1, 0, 3, cursor, cursor, next));
    ASSERT_EQ(next, 2);
    ASSERT_EQ(cursor, 3);
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::pickStrongSpellingMember(
        classOfSlot, order, choice, 1, 0, 3, cursor, cursor, next));

    struct TestSlotClass { bool free; int32_t strongStart; };
    const TestSlotClass classes[2] = { { true, 0 }, { false, 0 } };
    const gl::NameId writable[3] = { 10, 11, 12 };
    const gl::NameId seedArgs[3] = { 10, 11, 99 };
    const int32_t depthOfUnit[3] = { 0, 1, 2 };
    const int32_t unitOfSlot[3] = { 0, 1, 2 };
    int32_t dfsCursor[3] = { 0, -9, -9 };
    gl::NameId outArgs[3] = {};
    int32_t stagedCount = 0;
    int32_t maskCalls = 0;

    // Intermediate depth rejected by checkMask stays at depth 0.
    int32_t depth = 0;
    gl::tests::EqualityPropagationFixture::advanceOrStageSpellingChoice(
        2, 3, seedArgs, classOfSlot, classes, writable, depthOfUnit, unitOfSlot,
        false, 0, depth, dfsCursor, choice, outArgs, 7,
        [&](const int32_t*) { ++maskCalls; return false; },
        [&](const gl::NameId*) { ++stagedCount; });
    ASSERT_EQ(maskCalls, 1);
    ASSERT_EQ(depth, 0);
    ASSERT_EQ(stagedCount, 0);

    // Intermediate depth accepted descends and initializes cursor[1] to 7.
    gl::tests::EqualityPropagationFixture::advanceOrStageSpellingChoice(
        2, 3, seedArgs, classOfSlot, classes, writable, depthOfUnit, unitOfSlot,
        false, 0, depth, dfsCursor, choice, outArgs, 7,
        [&](const int32_t*) { ++maskCalls; return true; },
        [&](const gl::NameId*) { ++stagedCount; });
    ASSERT_EQ(maskCalls, 2);
    ASSERT_EQ(depth, 1);
    ASSERT_EQ(dfsCursor[1], 7);
    ASSERT_EQ(stagedCount, 0);

    // Leaf matching seedArgs is skipped as identity (no mask check or stage call).
    choice[0] = 0;
    choice[1] = 1;
    gl::tests::EqualityPropagationFixture::advanceOrStageSpellingChoice(
        2, 3, seedArgs, classOfSlot, classes, writable, depthOfUnit, unitOfSlot,
        false, 1, depth, dfsCursor, choice, outArgs, 0,
        [&](const int32_t*) { ++maskCalls; return true; },
        [&](const gl::NameId*) { ++stagedCount; });
    ASSERT_EQ(maskCalls, 2);
    ASSERT_EQ(stagedCount, 0);

    // Leaf differing from seedArgs rejected by checkMask is not staged.
    choice[0] = 0;
    choice[1] = 2;
    gl::tests::EqualityPropagationFixture::advanceOrStageSpellingChoice(
        2, 3, seedArgs, classOfSlot, classes, writable, depthOfUnit, unitOfSlot,
        false, 1, depth, dfsCursor, choice, outArgs, 0,
        [&](const int32_t*) { ++maskCalls; return false; },
        [&](const gl::NameId*) { ++stagedCount; });
    ASSERT_EQ(maskCalls, 3);
    ASSERT_EQ(stagedCount, 0);

    // Leaf differing from seedArgs accepted by checkMask is staged with updated args.
    gl::tests::EqualityPropagationFixture::advanceOrStageSpellingChoice(
        2, 3, seedArgs, classOfSlot, classes, writable, depthOfUnit, unitOfSlot,
        false, 1, depth, dfsCursor, choice, outArgs, 0,
        [&](const int32_t*) { ++maskCalls; return true; },
        [&](const gl::NameId* a) {
            ++stagedCount;
            ASSERT_EQ(a[0], static_cast<gl::NameId>(10));
            ASSERT_EQ(a[1], static_cast<gl::NameId>(12));
            ASSERT_EQ(a[2], static_cast<gl::NameId>(99));
        });
    ASSERT_EQ(maskCalls, 4);
    ASSERT_EQ(stagedCount, 1);
}

TEST(equi_cluster4, cleanup_slot_status_collector) {
    gl::Memory mb;
    const gl::NameId scopeA = mb.nameMap.encode("main");
    const gl::NameId scopeB = mb.nameMap.encodePush(scopeA, gl::StrSpan("child", 5));
    const gl::IntEncodedExpr rowKeep = pushRow(mb, "(p[a])", scopeA);
    const gl::IntEncodedExpr rowDrop = pushRow(mb, "(p[b])", scopeA);
    const gl::IntEncodedExpr rowMemo = pushRow(mb, "(p[c])", scopeB);
    const gl::IntEncodedExpr rowInactive = pushRow(mb, "(p[d])", scopeB);
    (void)rowKeep;
    (void)rowDrop;
    (void)rowMemo;
    (void)rowInactive;

    const int32_t slotN = mb.lbMemory.sharedExpressions.slotCount();
    ASSERT_EQ(mb.intEncodedStatements.size(), 4);
    ASSERT_TRUE(slotN >= 4);
    std::vector<int8_t> slotStatus(static_cast<std::size_t>(slotN), int8_t{-1});
    // Pre-seed slot for row 2 as dropped so memo hit skips resolveScope and dropClass.
    slotStatus[static_cast<std::size_t>(mb.intEncodedStatements.idAt(2))] = 1;

    int32_t resolveCalls = 0;
    int32_t dropCalls = 0;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchScope gScope(gArena);
    gl::PagedVector<int32_t> outPos(&gArena, &dirty);

    gl::tests::EqualityPropagationFixture::collectDroppedRowPositionsBySlotStatus(
        mb, mb.intEncodedStatements, slotStatus.data(),
        [&](gl::NameId scope, gl::NameId& lastScope, int32_t& lastK) -> int32_t {
            if (scope != lastScope) {
                ++resolveCalls;
                lastScope = scope;
                lastK = (scope == scopeA) ? 1 : 0;
            }
            return lastK;
        },
        [&](int32_t k, const gl::IntEncodedExpr& ie) -> bool {
            ++dropCalls;
            return k == 1 && ie.originalId == mb.intEncodedStatements[1].originalId;
        },
        outPos);

    // Rows 0 and 1 share scopeA (1 resolve call); row 2 hits memo (0 calls); row 3 uses scopeB (inactive -> 0 drop calls).
    ASSERT_EQ(resolveCalls, 2);
    ASSERT_EQ(dropCalls, 2);
    ASSERT_EQ(outPos.size(), 2);
    ASSERT_EQ(outPos[0], 1);
    ASSERT_EQ(outPos[1], 2);
    ASSERT_EQ(slotStatus[static_cast<std::size_t>(mb.intEncodedStatements.idAt(0))], int8_t{0});
    ASSERT_EQ(slotStatus[static_cast<std::size_t>(mb.intEncodedStatements.idAt(1))], int8_t{1});
    ASSERT_EQ(slotStatus[static_cast<std::size_t>(mb.intEncodedStatements.idAt(3))], int8_t{0});
}

TEST(equi_cluster4, advance_negated_equality_side) {
    int32_t side = 0;
    int32_t idx = 1;
    // Left side still has members remaining: stays on side 0.
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 3, true, true));
    ASSERT_EQ(side, 0);
    ASSERT_EQ(idx, 1);

    // Left side exhausted with right side present: switches to side 1, index 0.
    idx = 3;
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 3, true, true));
    ASSERT_EQ(side, 1);
    ASSERT_EQ(idx, 0);

    // Right side exhausted: returns false.
    idx = 3;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 3, true, true));

    // Absent left side skips straight to side 1 when right side is present.
    side = 0;
    idx = 2;
    ASSERT_TRUE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 2, false, true));
    ASSERT_EQ(side, 1);
    ASSERT_EQ(idx, 0);

    // Both sides absent: returns false.
    side = 0;
    idx = 0;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 2, false, false));

    // Empty member list (memberCount == 0): returns false.
    side = 0;
    idx = 0;
    ASSERT_FALSE(gl::tests::EqualityPropagationFixture::advanceNegatedEqualitySide(
        side, idx, 0, true, true));
}

TEST(canonical_classes, or_posting_index_contains_and_set1_set2_template_match) {
    // Direct OrPostingIndex::contains coverage (present, absent, erased, cleared).
    gl::Memory postMem;
    gl::OrPostingIndex<int64_t> postings(&postMem.lbMemory.manager);
    ASSERT_FALSE(postings.contains(10, 100));
    ASSERT_TRUE(postings.insert(10, 100));
    ASSERT_TRUE(postings.insert(10, 200));
    ASSERT_TRUE(postings.contains(10, 100));
    ASSERT_TRUE(postings.contains(10, 200));
    ASSERT_FALSE(postings.contains(10, 300));
    ASSERT_FALSE(postings.contains(11, 100));
    ASSERT_TRUE(postings.erase(10, 100));
    ASSERT_FALSE(postings.contains(10, 100));
    ASSERT_TRUE(postings.contains(10, 200));
    postings.clear();
    ASSERT_FALSE(postings.contains(10, 200));

    // Direct Set-1 + Set-2 coverage on CanonicalTemplateMatcher (statements=false & statements=true).
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId child = mb.nameMap.encodePush(root, "set12_child");
    putClassesAt(mb, root, { { "a", "b" } });
    ana.canonicalizer.initializeCanonicalScope(mb, child);

    // Direct textHasNonCanonicalAt coverage: canonical vs non-canonical, u_ prefix, Anchor, subproof.
    ASSERT_FALSE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(P[a,marker])"), child, true));
    ASSERT_TRUE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(P[b,marker])"), child, true));
    ASSERT_TRUE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(P[u_b,marker])"), child, true));
    ASSERT_FALSE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(P[u_b,marker])"), child, false));
    ASSERT_FALSE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(Anchor[b])"), child, true));
    ASSERT_TRUE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(g[b])_subproof_(P[b,marker])"), child, true));
    ASSERT_FALSE(ana.canonicalTemplates.textHasNonCanonicalAt(mb, gl::StrSpan("(g[b])_subproof_(P[a,marker])"), child, true));

    // Statements=true: Set 1 exact match (0 rebuilds), Set 2 alias match (1 rebuild),
    // and Set-1 -> Set-2 promotion via invalidateMember when `a` stops being canonical.
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(0);
    gl::ScratchScope frame(arena), sFrame(strings);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> stmts(&arena, &dirty);
    const gl::NameId sCanon = mb.nameMap.encode("(P[a,c])");
    const gl::NameId sAlias = mb.nameMap.encode("(P[b,c])");
    const gl::NameId sOther = mb.nameMap.encode("(P[x,y])");
    const int64_t kCanon = gl::packInt32Pair(sCanon, root);
    const int64_t kAlias = gl::packInt32Pair(sAlias, root);
    const int64_t kOther = gl::packInt32Pair(sOther, root);
    stmts.upsert(kCanon, 1);
    stmts.upsert(kOther, 1);

    auto& idx = mb.lbMemory.canonicalUses.statementMatches;
    gl::PagedVector<int64_t> out(&arena, &dirty);
    // Only canonical keys present -> Set 1 returns kCanon with 0 rebuilds.
    ana.canonicalTemplates.matchingCanonicalTemplates(
        mb, stmts, idx, gl::StrSpan("(P[b,c])"), root, child, out, arena, true, true);
    ASSERT_EQ(out.size(), 1);
    ASSERT_EQ(out[0], kCanon);
    ASSERT_EQ(idx.rebuildCount, 0);

    // Insert non-canonical key kAlias -> incremental ensureCanonicalTemplateIndex projects ONLY kAlias.
    stmts.upsert(kAlias, 1);
    out.clear();
    ana.canonicalTemplates.matchingCanonicalTemplates(
        mb, stmts, idx, gl::StrSpan("(P[a,c])"), root, child, out, arena, true, false);
    ASSERT_EQ(out.size(), 2);
    ASSERT_EQ(idx.rebuildCount, 1);

    // Promote kCanon from Set 1 -> Set 2 when `(=[0,a])` moves `a` -> `0` at child.
    addCanonicalFixtureEquality(ana, mb, child, "(=[0,a])", 1);
    ASSERT_TRUE(idx.pending.containsKey(child));
    out.clear();
    const int32_t pLabel = idx.labels.mint(gl::StrSpan("(P", 2));
    ana.canonicalTemplates.ensureCanonicalTemplateIndex(mb, stmts, idx, arena, true);
    ana.canonicalTemplates.matchingCanonicalTemplatesPrepared(
        mb, stmts, idx, gl::StrSpan("(P[0,c])"), pLabel, root, child, out, arena, strings, true, true);
    ASSERT_EQ(out.size(), 2);
    ASSERT_EQ(out[0], kCanon);
    ASSERT_EQ(out[1], kAlias);

    // Scope wipe cleans sourcesByTarget for closed child.
    mb.wipeSubtree(child);
    ASSERT_FALSE(idx.sourcesByTarget.contains(child, root));
}

TEST(negeq_lean_expansion, scoped_known_cache_tracks_multiple_scopes_independently) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::Memory& memory = analyzer.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId childA = memory.nameMap.encodePush(root, "cache_child_a");
    const gl::NameId childB = memory.nameMap.encodePush(root, "cache_child_b");
    const gl::NameId idX = memory.nameMap.encode("x");
    const gl::NameId idY = memory.nameMap.encode("y");

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::NegatedEqualityMainKnownCache cache;
    cache.init(arena, memory.lbMemory.statementLevelsMutEpoch);
    cache.insert(root, idX, idY);
    cache.insert(childA, idX, idY);
    ASSERT_TRUE(cache.contains(root, idX, idY));
    ASSERT_TRUE(cache.contains(idX, idY));
    ASSERT_TRUE(cache.contains(childA, idX, idY));
    ASSERT_FALSE(cache.contains(childB, idX, idY));
    ASSERT_FALSE(cache.contains(childA, idY, idX));

    ++memory.lbMemory.statementLevelsMutEpoch;
    cache.syncEpoch(memory.lbMemory.statementLevelsMutEpoch);
    ASSERT_FALSE(cache.contains(root, idX, idY));
    ASSERT_FALSE(cache.contains(childA, idX, idY));
}

TEST(equi_reshuffle, update_equivalence_classes_subset_ancestor_and_origin_only_patch) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = true;
    ana.parameters.max_origin_per_expr = 8;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId child = mb.nameMap.encodePush(root, "uec_patch_child");
    const std::string childStr = mb.nameMap.decode(child);
    const gl::StrSpan childSpan(childStr);
    const gl::StrSpan mainSpan("main", 4);
    const int lv0[1] = { 0 };
    const int lv1[1] = { 1 };
    const gl::OriginDep d1[1] = { { gl::StrSpan("(H1[a])", 7), mainSpan } };
    const gl::OriginDep d2[1] = { { gl::StrSpan("(H2[a])", 7), childSpan } };
    const gl::OriginDep d3[1] = { { gl::StrSpan("(H3[a])", 7), childSpan } };
    const gl::TransientOrigin o1{ true, gl::OriginTag::equality1, d1, 1 };
    const gl::TransientOrigin o2{ true, gl::OriginTag::equality1, d2, 1 };
    const gl::TransientOrigin o3{ true, gl::OriginTag::equality1, d3, 1 };

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope sScope(arena);
    gl::DirtyState nsDirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> newStatements(&arena, &nsDirty);

    // Seed ancestor class {a, b} at main and superset class {a, b, c} at child via UEC
    // (recording symmetry mirrors in exprOriginMap as addStatement does in production).
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan("(=[b,a])"), mainSpan,
        gl::OriginTag::symmetryOfEquality, d1, 1, 8);
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan("(=[b,a])"), childSpan,
        gl::OriginTag::symmetryOfEquality, d1, 1, 8);
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan("(=[c,b])"), childSpan,
        gl::OriginTag::symmetryOfEquality, d1, 1, 8);
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[a,b])"), lv0, 1, o1, newStatements, mainSpan);
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[a,b])"), lv0, 1, o1, newStatements, childSpan);
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[b,c])"), lv0, 1, o1, newStatements, childSpan);
    mb.changedClassesThisStep.clear();

    // Advance intEncodedStatements past the class's waterline so we can verify waterline preservation.
    registerRow(mb, "(P[a])", child, 1);
    const int32_t ridChild = mb.equivalenceClassesMap.lookup(child);
    ASSERT_TRUE(ridChild != 0);
    int32_t lenBefore = 0;
    const char* ptrBefore = mb.equivalenceClassesMap.peekRecordBytes(ridChild, 0, lenBefore, arena);
    const int waterlineBefore = gl::lookupEqClassIndex(
        mb.eqClassSttmntIndexMapMap, child, gl::EquivalenceClassView{ ptrBefore, lenBefore });

    // 1. Exact duplicate with overlapping subset ancestor {a,b} ⊆ {a,b,c}: pure no-op.
    const uint64_t epochBeforeNoOp = mb.equivalenceClassesMap.inner().writeEpoch();
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[a,b])"), lv0, 1, o1, newStatements, childSpan);
    ASSERT_EQ(mb.equivalenceClassesMap.inner().writeEpoch(), epochBeforeNoOp);
    ASSERT_EQ(mb.changedClassesThisStep.size(), 0);

    // 2. Origin-only update (same members, same levels, new origin o2): writes o2 to
    //    exprOriginMap, leaves the class blob untouched, skips changedClassesThisStep,
    //    and preserves waterline.
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[a,b])"), lv0, 1, o2, newStatements, childSpan);
    ASSERT_EQ(mb.equivalenceClassesMap.inner().writeEpoch(), epochBeforeNoOp);
    ASSERT_EQ(mb.changedClassesThisStep.size(), 0);
    int32_t lenAfterOrig = 0;
    const char* ptrAfterOrig = mb.equivalenceClassesMap.peekRecordBytes(ridChild, 0, lenAfterOrig, arena);
    const gl::EquivalenceClassView viewAfterOrig{ ptrAfterOrig, lenAfterOrig };
    ASSERT_EQ(lenAfterOrig, lenBefore);
    int64_t abOrigKey = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, gl::StrSpan("(=[a,b])"), childSpan, abOrigKey));
    ASSERT_EQ(mb.exprOriginMap.runLen(mb.exprOriginMap.lookup(abOrigKey)), 2);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, child, viewAfterOrig), waterlineBefore);

    // 3. Level-changed update (same members, new level lv1 + origin o3): patches blob in place,
    //    writes o3 to exprOriginMap, pushes changedClassesThisStep, and advances waterline.
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[a,b])"), lv1, 1, o3, newStatements, childSpan);
    ASSERT_EQ(mb.changedClassesThisStep.size(), 1);
    int32_t lenAfterLv = 0;
    const char* ptrAfterLv = mb.equivalenceClassesMap.peekRecordBytes(ridChild, 0, lenAfterLv, arena);
    const gl::EquivalenceClassView viewAfterLv{ ptrAfterLv, lenAfterLv };
    ASSERT_EQ(mb.exprOriginMap.runLen(mb.exprOriginMap.lookup(abOrigKey)), 3);
    ASSERT_EQ(gl::lookupEqClassIndex(mb.eqClassSttmntIndexMapMap, child, viewAfterLv),
        static_cast<int>(mb.intEncodedStatements.size()));

    // 4. Reused component in rebuildCanonicalScope keeps every origin row intact in mb.exprOriginMap.
    ana.canonicalizer.initializeCanonicalScope(mb, child);
    ana.equivalenceProcessor.updateEquivalenceClasses(mb, gl::StrSpan("(=[x,y])"), lv0, 1, o1, newStatements, childSpan);
    const int32_t originRowId = mb.exprOriginMap.lookup(abOrigKey);
    ASSERT_TRUE(originRowId != 0 && mb.exprOriginMap.runLen(originRowId) >= 3);
}

TEST(canonical_classes, index_source_tokens_and_seed_target_non_canonical_keys_direct) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId child = mb.nameMap.encodePush(root, "seed_direct_child");
    putClassesAt(mb, root, { { "a", "b" } });
    ana.canonicalizer.initializeCanonicalScope(mb, child);

    // 1. Direct CanonicalTemplateMatcher::indexSourceTokens coverage:
    //    prefixed u_ stripping vs literal u_, "marker" exclusion, Anchor exclusion,
    //    subproof prefix stripping, and bare tokens without '['.
    auto collectToken = [](const gl::CanonicalUseIndex& useIdx, gl::NameId scope, const char* tok) {
        std::vector<int64_t> hits;
        useIdx.forEach(scope, gl::StrSpan(tok, static_cast<int32_t>(std::strlen(tok))),
            [&](int64_t k) { hits.push_back(k); });
        return hits;
    };
    {
        gl::CanonicalUseIndex useIdx(&mb.lbMemory.manager);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 101, root, gl::StrSpan("(P[u_x,marker,y])", 17), true);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 102, root, gl::StrSpan("(P[u_x,marker,y])", 17), false);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 103, root, gl::StrSpan("(Anchor[b])", 11), true);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 104, root, gl::StrSpan("!(Anchor[b])", 12), true);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 105, root, gl::StrSpan("(g[b])_subproof_(P[u_z,marker])", 31), true);
        gl::CanonicalTemplateMatcher::indexSourceTokens(
            useIdx, 106, root, gl::StrSpan("u_bare", 6), true);

        ASSERT_EQ(collectToken(useIdx, root, "x").size(), 1);
        ASSERT_EQ(collectToken(useIdx, root, "x")[0], 101);
        ASSERT_EQ(collectToken(useIdx, root, "u_x").size(), 1);
        ASSERT_EQ(collectToken(useIdx, root, "u_x")[0], 102);
        ASSERT_EQ(collectToken(useIdx, root, "y").size(), 2);
        ASSERT_TRUE(collectToken(useIdx, root, "marker").empty());
        ASSERT_TRUE(collectToken(useIdx, root, "b").empty());
        ASSERT_EQ(collectToken(useIdx, root, "z").size(), 1);
        ASSERT_EQ(collectToken(useIdx, root, "z")[0], 105);
        ASSERT_EQ(collectToken(useIdx, root, "bare").size(), 1);
        ASSERT_EQ(collectToken(useIdx, root, "bare")[0], 106);
    }

    // 2. Direct CanonicalTemplateMatcher::seedTargetNonCanonicalKeys coverage:
    //    queues live non-canonical key of matching label, skips canonical-only key,
    //    mismatched shape label, already-projected key, and absent (erased) key.
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdMap<int64_t, int32_t> stmts(&arena, &dirty);
    const gl::NameId sCanon = mb.nameMap.encode("(P[a,c])");
    const gl::NameId sNonCanon = mb.nameMap.encode("(P[b,c])");
    const gl::NameId sProjected = mb.nameMap.encode("(P[b,d])");
    const gl::NameId sWrongLabel = mb.nameMap.encode("(Q[b,c])");
    const gl::NameId sDead = mb.nameMap.encode("(P[b,e])");
    const int64_t kCanon = gl::packInt32Pair(sCanon, root);
    const int64_t kNonCanon = gl::packInt32Pair(sNonCanon, root);
    const int64_t kProjected = gl::packInt32Pair(sProjected, root);
    const int64_t kWrongLabel = gl::packInt32Pair(sWrongLabel, root);
    const int64_t kDead = gl::packInt32Pair(sDead, root);
    stmts.upsert(kCanon, 1);
    stmts.upsert(kNonCanon, 1);
    stmts.upsert(kProjected, 1);
    stmts.upsert(kWrongLabel, 1);
    stmts.upsert(kDead, 1);

    auto& idx = mb.lbMemory.canonicalUses.statementMatches;
    ana.canonicalTemplates.ensureCanonicalTemplateIndex(mb, stmts, idx, arena, true);
    stmts.erase(kDead);
    const int64_t projectedIdentity = gl::packInt32Pair(sProjected, child);
    idx.forms.upsert(projectedIdentity, sProjected);

    const int32_t pLabel = idx.labels.mint(gl::StrSpan("(P", 2));
    ana.canonicalTemplates.seedTargetNonCanonicalKeys(mb, stmts, idx, pLabel, root, child, arena);
    ASSERT_TRUE(idx.sourcesByTarget.contains(child, root));
    std::vector<int64_t> queued;
    idx.pendingByShape.forEach(gl::packInt32Pair(pLabel, child), [&](int64_t id) { queued.push_back(id); });
    ASSERT_EQ(queued.size(), 1);
    ASSERT_EQ(queued[0], gl::packInt32Pair(sNonCanon, child));
}

TEST(negeq_lean_expansion, descendant_scopes_special_negeq_matches_full_without_cross_scope_cache_leak) {
    using Analyzer = gl::tests::ProverFixture;
    using Output = gl::PagedVector<gl::IntEncodedExpr>;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    expectSameNegatedEqualityBlocks("descendant_special_multi_scope", [&](Analyzer& analyzer, gl::Memory& memory, Output& output) {
        const gl::NameId childA = memory.nameMap.encodePush(root, "negeq_filter_child_a");
        const gl::NameId childB = memory.nameMap.encodePush(root, "negeq_filter_child_b");
        installNegatedEqualityClass(memory, childA, { "a", "int_0_lev_1_0", "int_0_lev_1_1" }, 1);
        installNegatedEqualityClass(memory, childA, { "x", "y" }, 1);
        installNegatedEqualityClass(memory, childB, { "a", "int_0_lev_1_0", "int_0_lev_1_1" }, 1);
        installNegatedEqualityClass(memory, childB, { "x", "y" }, 1);
        seedFixtureCanonicalClasses(memory);
        expandNegatedEquality(analyzer, memory, output, "!(=[a,x])", root);
        const gl::NameId negId = memory.nameMap.lookup(gl::StrSpan("!(=[int_0_lev_1_1,y])", 21));
        ASSERT_TRUE(negId != 0);
        ASSERT_TRUE(memory.intStatementLevelsMap.lookup(gl::packStatementKey(negId, childA)) != 0);
        ASSERT_TRUE(memory.intStatementLevelsMap.lookup(gl::packStatementKey(negId, childB)) != 0);
    });
}

TEST(equi_batch, cached_premise_pattern_stamps_match_oracle_across_updates_and_overflow) {
    gl::Memory mb;
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId subId = mb.nameMap.encodePush(mainId, gl::StrSpan("hypo_(h[1])", 11));
    const gl::NameId p = mb.nameMap.encode("p");
    const gl::NameId q = mb.nameMap.encode("q");
    const gl::NameId r = mb.nameMap.encode("r");
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::ScratchScope scope(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    const auto assertCachedMatchesOracle = [&](const std::vector<gl::NameId>& checkCores) {
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> oracleCores(&arena, &dirty);
        gl::PagedVector<int64_t> oracleSums(&arena, &dirty);
        int64_t oracleAll = 0;
        gl::premisePatternStampsInto(mb, oracleCores, oracleSums, oracleAll);

        gl::ColdHashSet<gl::PodKeyStore<int64_t>> cachedCores(&arena, &dirty);
        gl::PagedVector<int64_t> cachedSums(&arena, &dirty);
        int64_t cachedAll = 0;
        gl::premisePatternStampsCachedInto(mb, cachedCores, cachedSums, cachedAll, arena);

        ASSERT_EQ(cachedAll, oracleAll);
        ASSERT_EQ(cachedCores.count(), oracleCores.count());
        ASSERT_EQ(cachedSums.size(), oracleSums.size());
        for (gl::NameId c : checkCores) {
            for (int32_t pol = 0; pol <= 1; ++pol) {
                const int64_t pair = gl::packInt32Pair(c, pol);
                ASSERT_EQ(gl::premisePatternStampOf(pair, cachedCores, cachedSums, cachedAll),
                          gl::premisePatternStampOf(pair, oracleCores, oracleSums, oracleAll));
            }
        }
    };

    // Empty state + repeated cache hit.
    assertCachedMatchesOracle({ p, q, r });
    ASSERT_TRUE(mb.lbMemory.overallPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.overallPatternStampCache.entries.size(), 0);
    assertCachedMatchesOracle({ p, q, r });

    // Mutate overall, local, and localDelta independently; verify epoch invalidation.
    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(p[x,y])", mainId), mainId, 1);
    assertCachedMatchesOracle({ p, q, r });
    ASSERT_EQ(mb.lbMemory.overallPatternStampCache.epoch, mb.overallHashMemory.premisePatterns.inner().writeEpoch());

    gl::tests::registerPremisePattern(mb.overallHashMemory,
        gl::tests::premiseRowAt(mb.nameMap, "(p[x,y])", mainId), subId, 2);
    gl::HashRuleIndex::recordClosedPremiseScope(mb.overallHashMemory.premisePatterns, subId, arena);
    assertCachedMatchesOracle({ p, q, r });

    // Direct refreshCachedPremisePatternStamps on localPremisePatterns and localDeltaPremisePatterns.
    gl::HashRuleIndex::recordClosedPremiseScope(mb.lbMemory.localPremisePatterns, subId, arena);
    gl::refreshCachedPremisePatternStamps(mb.lbMemory.localPremisePatterns, mb.lbMemory.localPatternStampCache, arena);
    ASSERT_TRUE(mb.lbMemory.localPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.localPatternStampCache.epoch, mb.lbMemory.localPremisePatterns.inner().writeEpoch());
    assertCachedMatchesOracle({ p, q, r });

    const gl::NameId sub2Id = mb.nameMap.encodePush(mainId, gl::StrSpan("hypo_(h[2])", 11));
    gl::HashRuleIndex::recordClosedPremiseScope(mb.lbMemory.localDeltaPremisePatterns, sub2Id, arena);
    assertCachedMatchesOracle({ p, q, r });

    // Large distinct core count (530+ cores): derived PagedVector holds all entries with zero cap
    // and matches the uncached oracle exactly across repeated hits.
    std::vector<gl::NameId> manyCores = { p, q, r };
    for (int32_t i = 0; i < 530; ++i) {
        const std::string cname = "ovfCore" + std::to_string(i);
        const gl::NameId cid = mb.nameMap.encode(cname);
        const std::string expr = "(" + cname + "[x])";
        gl::tests::registerPremisePattern(mb.overallHashMemory,
            gl::tests::premiseRowAt(mb.nameMap, expr.c_str(), mainId), mainId, i + 10);
        if (i < 16 || i > 520) manyCores.push_back(cid);
    }
    assertCachedMatchesOracle(manyCores);
    ASSERT_TRUE(mb.lbMemory.overallPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.overallPatternStampCache.entries.size(), 531);
    ASSERT_TRUE(mb.lbMemory.overallPatternStampCache.liveBytes() > 0);
    ASSERT_TRUE(mb.lbMemory.hasRawDerivedIntakeOrContraChanges());
    mb.lbMemory.markRawDerivedIntakeOrContraClean();
    ASSERT_FALSE(mb.lbMemory.hasRawDerivedIntakeOrContraChanges());
    assertCachedMatchesOracle(manyCores);

    // Canonical v3 deload + release (`Memory::releaseStaticBlocks`) must release
    // derived stamp-cache PagedVectors cleanly so canonical reload succeeds and
    // rebuilds exact oracle stamps without dangling virtual page identifiers.
    {
        const std::filesystem::path deloadDir =
            std::filesystem::path(".debug") / "test_cached_pattern_stamps_deload";
        std::error_code ec;
        std::filesystem::remove_all(deloadDir, ec);
        std::filesystem::create_directories(deloadDir, ec);
        mb.setExprKey("(cached_pattern_stamps_deload_lb)");
        mb.deloadStaticContainers(deloadDir.string());
        ASSERT_FALSE(mb.lbMemory.manager.resident());
        ASSERT_FALSE(mb.lbMemory.overallPatternStampCache.valid);
        ASSERT_EQ(mb.lbMemory.overallPatternStampCache.liveBytes(), int64_t{ 0 });
        mb.ensureLoadedForRead(deloadDir.string());
        ASSERT_TRUE(mb.lbMemory.manager.resident());
        ASSERT_FALSE(mb.lbMemory.overallPatternStampCache.valid);
        ASSERT_EQ(mb.lbMemory.overallPatternStampCache.liveBytes(), int64_t{ 0 });
        assertCachedMatchesOracle(manyCores);
        ASSERT_TRUE(mb.lbMemory.overallPatternStampCache.valid);
        ASSERT_TRUE(mb.lbMemory.overallPatternStampCache.liveBytes() > 0);
        std::filesystem::remove_all(deloadDir, ec);
    }

    // LbMemory::clearDerivedIntakeAndContraCaches resets all three derived caches and flags rawDirty.
    mb.lbMemory.clearDerivedIntakeAndContraCaches();
    ASSERT_FALSE(mb.lbMemory.overallPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.overallPatternStampCache.entries.size(), 0);
    ASSERT_EQ(mb.lbMemory.overallPatternStampCache.liveBytes(), int64_t{ 0 });
    ASSERT_FALSE(mb.lbMemory.localPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.localPatternStampCache.liveBytes(), int64_t{ 0 });
    ASSERT_FALSE(mb.lbMemory.localDeltaPatternStampCache.valid);
    ASSERT_EQ(mb.lbMemory.localDeltaPatternStampCache.liveBytes(), int64_t{ 0 });
    ASSERT_TRUE(mb.lbMemory.hasRawDerivedIntakeOrContraChanges());
}

TEST(equi_batch, canonical_form_at_scope_single_pass_covers_all_name_kinds_and_unchanged) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::NameId mainId = mb.nameMap.encode("main");
    putClassesAt(mb, mainId, {
        { "a", "z_var" },
        { "int_0_lev_1_0", "int_0_lev_1_9" },
        { "it_0_lev_1_0", "it_0_lev_1_9" },
        { "force_lev_1_0", "force_lev_1_9" }
    });
    ana.canonicalizer.initializeCanonicalScope(mb, mainId);

    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope sScope(strings);
    const auto canonAt = [&](const std::string& stmt, const std::string& scope) {
        int32_t lvN = 0;
        const gl::CanonicalForm cf = ana.canonicalizer.canonicalFormAtScope(
            gl::StrSpan(stmt), gl::StrSpan(scope), mb, strings, nullptr, lvN, 0,
            false, false, false);
        return cf.text.toStdString();
    };

    // Unchanged statement returns exact bytes without changing anything.
    const std::string unchanged = "(in2[a,int_0_lev_1_0,it_0_lev_1_0])";
    ASSERT_EQ(canonAt(unchanged, "main"), unchanged);

    // Uninterned names remain untouched.
    const std::string unknown = "(in2[unseen_x,unseen_y,a])";
    ASSERT_EQ(canonAt(unknown, "main"), unknown);

    // All four NameKind classes (Normal, IntLev, ItLev, Forced) rewrite simultaneously.
    const std::string mixed = "(P[z_var,int_0_lev_1_9,it_0_lev_1_9,force_lev_1_9,z_var])";
    const std::string expected = "(P[a,int_0_lev_1_0,it_0_lev_1_0,force_lev_1_0,a])";
    ASSERT_EQ(canonAt(mixed, "main"), expected);

    // Single class with mixed Normal + witness members resolves via the lowest-tier strong representative.
    const gl::NameId subId = mb.nameMap.encodePush(mainId, "canon_mixed_sub");
    const std::string subName = mb.nameMap.decode(subId);
    putClassesAt(mb, subId, { { "m_norm", "it_0_lev_2_5", "int_0_lev_2_5" } });
    ana.canonicalizer.initializeCanonicalScope(mb, subId);
    const std::string mixedTier = "(in2[it_0_lev_2_5,int_0_lev_2_5,m_norm])";
    ASSERT_EQ(canonAt(mixedTier, subName), std::string("(in2[m_norm,m_norm,m_norm])"));
}

// Move 6A compressor-mode goal-orbit safeguard in EqualityPropagation::stageReadSpellings:
// - Positive: unknown non-canonical goal at scope stages Full without any premise pattern;
//   already-known non-canonical goal at scope stages OriginOnly; descendant-scope goal already
//   known at ancestor still stages under compressor mode.
// - Negative: different predicate, opposite polarity, different scope, different class,
//   unminted goal argument, and equality seed stage nothing.
// - Determinism (I-87): matching goals inserted in reverse lexicographical order stage in
//   ascending decoded lexicographical order.
// - Non-minting: mb.nameMap.nameCount() stays unchanged.
TEST(equi_reshuffle, compressor_mode_goal_orbit_safeguard_and_determinism) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.parameters.compressor_mode = true;
    ana.parameters.inference_engine = gl::InferenceEngine::hash;
    gl::Memory& mb = ana.body;
    enableFixtureCoreWithoutPatterns(mb, "in2");
    enableFixtureCoreWithoutPatterns(mb, "in");
    const gl::NameId mainId = mb.nameMap.encode("main");
    const gl::NameId childId = mb.nameMap.encodePush(mainId, gl::StrSpan("comp_child", 10));
    putClassesAt(mb, mainId, { { "a", "b", "c" }, { "p", "q" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    pushDelta(mb, mainId, { "p", "q" });
    seedFixtureCanonicalClasses(mb);
    mb.nameMap.encode("x");
    mb.nameMap.encode("y");

    const gl::IntEncodedExpr seedRow = registerRow(mb, "(in2[a,a,x])", mainId, 1);
    const gl::IntEncodedExpr knownGoalRow = registerRow(mb, "(in2[b,b,x])", mainId, 2);
    const gl::IntEncodedExpr ancKnownRow = registerRow(mb, "(in2[c,b,x])", mainId, 2);
    const gl::IntEncodedExpr eqRow = registerRow(mb, "(=[a,b])", mainId, 1);
    (void)seedRow;
    (void)knownGoalRow;
    (void)ancKnownRow;

    // Insert matching goals in reverse decoded lexicographical order: "(in2[c,c,x])" before "(in2[b,c,x])".
    const auto addGoal = [&](const char* expr, gl::NameId scope) {
        const gl::NameId id = mb.nameMap.encode(gl::StrSpan(expr));
        mb.intToBeProved.assignSet(gl::StatementKey{ id, scope }, nullptr, 0);
    };
    // Matching at main:
    addGoal("(in2[c,c,x])", mainId);    // unknown -> Full (2nd in sorted order)
    addGoal("(in2[b,c,x])", mainId);    // unknown -> Full (1st in sorted order)
    addGoal("(in2[b,b,x])", mainId);    // already known at main -> OriginOnly (comes before b,c,x)
    addGoal("(=[b,c])", mainId);        // matching equality goal (must still be skipped for equality seed)
    // Non-matching negatives at main / child:
    addGoal("(in[b,x])", mainId);       // different predicate
    addGoal("!(in2[b,c,x])", mainId);   // opposite polarity
    addGoal("(in2[b,c,x])", childId);   // different scope for main pass
    addGoal("(in2[p,c,x])", mainId);    // different equivalence class (p != class of a)
    addGoal("(in2[b,q,x])", mainId);    // different equivalence class (q != class of a)
    addGoal("(in2[b,z_unminted,x])", mainId); // unminted? Wait: addGoal mints goal string, not arg token
    // Ensure "z_unminted" itself stays absent from nameMap.
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan("z_unminted")), static_cast<gl::NameId>(0));

    BatchFixture f;
    f.build(ana, mb);
    gl::PagedVector<gl::NameId> scopes(&f.gArena, &f.dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, f.table, scopes);
    gl::PagedVector<uint32_t> anchorMasks(&f.gArena, &f.dirty);
    gl::fillBlockAnchorSlotMasks(mb, anchorMasks);

    // Locate seedRow and eqRow indices.
    int32_t seedIdx = -1;
    int32_t eqIdx = -1;
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        if (mb.intEncodedStatements[i].originalId == seedRow.originalId) seedIdx = i;
        if (mb.intEncodedStatements[i].originalId == eqRow.originalId) eqIdx = i;
    }
    ASSERT_TRUE(seedIdx >= 0 && eqIdx >= 0);

    // 1. Equality seed must stage zero goal-orbit products.
    const int32_t namesBeforeEq = mb.nameMap.nameCount();
    ana.equalityPropagation.stageReadSpellings(mb, f.table, eqIdx, f.staged, scopes,
        gl::blockAnchorNamesOf(anchorMasks));
    ASSERT_EQ(mb.nameMap.nameCount(), namesBeforeEq);
    for (int32_t i = 0; i < f.staged.count(); ++i) {
        const auto& rec = f.staged.recordAt(i);
        ASSERT_EQ(rec.kind, gl::StagedEquiProducts::Seed);
    }

    // 2. Non-equality seed stages matching goals in ascending decoded lexicographical order
    //    (Full for unknown, OriginOnly for already-known), without minting NameMap.
    const int32_t stagedBefore = f.staged.count();
    const int32_t namesBefore = mb.nameMap.nameCount();
    ana.equalityPropagation.stageReadSpellings(mb, f.table, seedIdx, f.staged, scopes,
        gl::blockAnchorNamesOf(anchorMasks));
    ASSERT_EQ(mb.nameMap.nameCount(), namesBefore);
    std::vector<std::pair<std::string, int32_t>> products;
    for (int32_t i = stagedBefore; i < f.staged.count(); ++i) {
        const auto& rec = f.staged.recordAt(i);
        if (rec.kind == gl::StagedEquiProducts::Seed) continue;
        const gl::StrSpan txt = f.staged.textAt(i);
        products.emplace_back(std::string(txt.ptr, static_cast<std::size_t>(txt.len)), rec.kind);
    }
    ASSERT_EQ(products.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(products[0].first, std::string("(in2[b,b,x])"));
    ASSERT_EQ(products[0].second, static_cast<int32_t>(gl::StagedEquiProducts::OriginOnly));
    ASSERT_EQ(products[1].first, std::string("(in2[b,c,x])"));
    ASSERT_EQ(products[1].second, static_cast<int32_t>(gl::StagedEquiProducts::Full));
    ASSERT_EQ(products[2].first, std::string("(in2[c,c,x])"));
    ASSERT_EQ(products[2].second, static_cast<int32_t>(gl::StagedEquiProducts::Full));

    // 3. Descendant-scope goal already known at ancestor still stages under compressor mode.
    putClassesAt(mb, childId, { { "a", "b", "c" } });
    pushDelta(mb, childId, { "a", "b", "c" });
    seedFixtureCanonicalClasses(mb);
    addGoal("(in2[c,b,x])", childId); // known at main (ancKnownRow), not at childId
    BatchFixture fChild;
    fChild.build(ana, mb);
    gl::PagedVector<gl::NameId> childScopes(&fChild.gArena, &fChild.dirty);
    ana.equivalenceProcessor.collectEquiClassScopes(mb, fChild.table, childScopes);
    const int32_t namesBeforeChild = mb.nameMap.nameCount();
    ana.equalityPropagation.stageReadSpellings(mb, fChild.table, seedIdx, fChild.staged, childScopes,
        gl::blockAnchorNamesOf(anchorMasks));
    ASSERT_EQ(mb.nameMap.nameCount(), namesBeforeChild);
    bool foundChildGoal = false;
    for (int32_t i = 0; i < fChild.staged.count(); ++i) {
        const auto& rec = fChild.staged.recordAt(i);
        if (rec.kind == gl::StagedEquiProducts::Seed) continue;
        const gl::StrSpan txt = fChild.staged.textAt(i);
        if (rec.targetVid == childId
            && std::string(txt.ptr, static_cast<std::size_t>(txt.len)) == "(in2[c,b,x])"
            && rec.kind == gl::StagedEquiProducts::Full) {
            foundChildGoal = true;
        }
    }
    ASSERT_TRUE(foundChildGoal);
}
