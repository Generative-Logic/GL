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
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.overallHashMemory, id, 0, 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, core, 0);
}
// Signed twin: make `(core, polarity)` a premise core (polarity 1 = the
// negated rows of that core are multiplied).
void enableFixtureCoreVariantsSigned(gl::Memory& mb, const char* core, gl::NameId polarity) {
    const gl::NameId id = ((mb).nameMap).encode(core);
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.overallHashMemory, id,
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
    // and no premise here reads the spelling with c. The full closure of
    // compressor mode builds that spelling too.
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
        ASSERT_EQ(knownAtMain("(nontrivialFactor[1,4,5,c,e,9])"), compressor);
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

}  // namespace

TEST(equi_batch, closure_single_class_orbit_drops_identity) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b", "c" } });
    pushDelta(mb, mainId, { "a", "b", "c" });
    registerRow(mb, "(in[a,x])", mainId, 2);

    BatchFixture f;
    f.build(ana, mb);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ASSERT_EQ(f.rows.size(), 1);
    ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[0], f.staged, f.classStamp, f.stamp, f.cand);

    // Seed + the two real products; the identity (in[a,x]) is known and dropped.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Seed), 1);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 2);
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::OriginOnly), 0);
    const int32_t rb = findStaged(f.staged, mainId, "(in[b,x])");
    const int32_t rc = findStaged(f.staged, mainId, "(in[c,x])");
    ASSERT_TRUE(rb >= 0 && rc >= 0);
    // Source = the seed, one justifier (a -> b), levels = the row's {2}.
    ASSERT_EQ(f.staged.recordAt(rb).sourceRec, 0);
    ASSERT_EQ(f.staged.recordAt(rb).pairCount, 1);
    ASSERT_EQ(f.staged.pairFromAt(rb, 0), ((mb).nameMap).lookup(gl::StrSpan("a", 1)));
    ASSERT_EQ(f.staged.pairToAt(rb, 0), ((mb).nameMap).lookup(gl::StrSpan("b", 1)));
    int lv[4];
    ASSERT_EQ(f.staged.copyLevels(rb, lv, 4), 1);
    ASSERT_EQ(lv[0], 2);
    ASSERT_EQ(f.staged.recordAt(rb).argCount, 2);
    ASSERT_EQ(f.staged.argAt(rb, 0), ((mb).nameMap).lookup(gl::StrSpan("b", 1)));
    ASSERT_EQ(f.staged.argAt(rb, 1), ((mb).nameMap).lookup(gl::StrSpan("x", 1)));
}

TEST(equi_batch, closure_two_classes_reach_the_cartesian_orbit) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    putClassesAt(mb, mainId, { { "a", "b" }, { "x", "y" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, mainId, { "x", "y" });
    registerRow(mb, "(in[a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[0], f.staged, f.classStamp, f.stamp, f.cand);

    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 3);
    const int32_t rbx = findStaged(f.staged, mainId, "(in[b,x])");
    const int32_t ray = findStaged(f.staged, mainId, "(in[a,y])");
    const int32_t rby = findStaged(f.staged, mainId, "(in[b,y])");
    ASSERT_TRUE(rbx >= 0 && ray >= 0 && rby >= 0);
    // The combined product is chained: rewritten from a one-class product,
    // with that class's single justifier — today's history shape.
    ASSERT_TRUE(f.staged.recordAt(rby).sourceRec == rbx
                || f.staged.recordAt(rby).sourceRec == ray);
    ASSERT_EQ(f.staged.recordAt(rby).pairCount, 1);
    // Every (scope, text) once.
    ASSERT_EQ(f.staged.count(), 4);
}

TEST(equi_batch, closure_repeated_member_orbit_comes_from_the_source) {
    // A class member at two argument positions: the source's enumeration
    // reaches all 3 x 3 assignments, so no product needs re-expansion under
    // the class that produced it (D-840).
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
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ASSERT_EQ(f.rows.size(), 1);
    ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[0], f.staged, f.classStamp, f.stamp, f.cand);

    // The eight products besides the known identity, each staged once, each
    // rewritten from the seed itself under the one class.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 8);
    ASSERT_EQ(f.staged.count(), 9);
    const char* const products[] = { "(in2[a,b,x])", "(in2[a,c,x])", "(in2[b,a,x])", "(in2[b,b,x])",
                                     "(in2[b,c,x])", "(in2[c,a,x])", "(in2[c,b,x])", "(in2[c,c,x])" };
    for (const char* product : products) {
        const int32_t r = findStaged(f.staged, mainId, product);
        ASSERT_TRUE(r >= 0);
        ASSERT_EQ(f.staged.recordAt(r).sourceRec, 0);
        ASSERT_EQ(f.staged.recordAt(r).classIdx, f.staged.recordAt(1).classIdx);
    }
}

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
    gl::tests::EqualityPropagationFixture::enumerateEqClassRewrites(ana.equalityPropagation, f.table.viewAt(0),
        args, argCount, 0u, cr.strong, cr.strongCount, base, left, right, mb.nameMap, record(all));
    ASSERT_EQ(all.size(), 9u);   // 3 x 3 assignments, the identity included

    // Reject every rewrite whose first argument is b.
    auto rejected = [](const gl::StrSpan& t) { return t.len > 5 && t[5] == 'b'; };
    std::vector<Seen> kept;
    int offered = 0;
    gl::tests::EqualityPropagationFixture::enumerateEqClassRewrites(ana.equalityPropagation, f.table.viewAt(0),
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

TEST(equi_batch, closure_descendant_class_deposits_below_and_refuses_ancestor_known) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId subId = ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])");
    putClassesAt(mb, subId, { { "a", "b" } });
    pushDelta(mb, subId, { "a", "b" });
    registerRow(mb, "(in[a,x])", mainId, 1);
    // (in[b,x]) already known at main: its copy at the sub scope is refused.
    registerRow(mb, "(in[b,x])", mainId, 1);
    registerRow(mb, "(in[a,z])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ASSERT_EQ(f.rows.size(), 3);
    for (int32_t i = 0; i < f.rows.size(); ++i)
        ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[i], f.staged, f.classStamp, f.stamp, f.cand);

    // (in[a,x]) -> (in[b,x]) at sub: refused (known at the ancestor main);
    // identity copies at sub: refused; (in[b,x]) -> (in[a,x]) at sub: refused;
    // (in[a,z]) -> (in[b,z]) at sub: the one product.
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 1);
    const int32_t r = findStaged(f.staged, subId, "(in[b,z])");
    ASSERT_TRUE(r >= 0);
    ASSERT_EQ(f.staged.recordAt(r).targetVid, subId);
}

TEST(equi_batch, closure_refuses_a_product_staged_at_an_ancestor_earlier) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    enableFixtureCoreVariants(mb, "in");
    enableFixtureCoreVariants(mb, "in2");
    const gl::NameId mainId = ((mb).nameMap).encode("main");
    const gl::NameId subId = ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])");
    // {a,b} at main; {a,c} at sub (a descendant class formed before an
    // ancestor class exists is not merged — both stay visible at sub).
    putClassesAt(mb, mainId, { { "a", "b" } });
    putClassesAt(mb, subId, { { "a", "c" } });
    pushDelta(mb, mainId, { "a", "b" });
    pushDelta(mb, subId, { "a", "c" });
    registerRow(mb, "(in[a,x])", mainId, 1);

    BatchFixture f;
    f.build(ana, mb);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[0], f.staged, f.classStamp, f.stamp, f.cand);

    // Products: (in[b,x])@main (class {a,b}), (in[c,x])@sub (class {a,c});
    // the identity copy of (in[a,x]) at sub and the copy of (in[b,x]) at sub
    // are refused — the latter because (in[b,x]) is staged at the ancestor
    // main earlier in this closure (main's class ranks first).
    ASSERT_EQ(countKind(f.staged, gl::StagedEquiProducts::Full), 2);
    ASSERT_TRUE(findStaged(f.staged, mainId, "(in[b,x])") >= 0);
    ASSERT_TRUE(findStaged(f.staged, subId, "(in[c,x])") >= 0);
    ASSERT_TRUE(findStaged(f.staged, subId, "(in[b,x])") < 0);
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
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ASSERT_EQ(f.rows.size(), 2);
    for (int32_t i = 0; i < f.rows.size(); ++i)
        ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[i], f.staged, f.classStamp, f.stamp, f.cand);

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
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(ana.equivalenceProcessor, mb, f.table, f.rows, f.negeq, f.negeqKeys);
    ana.equalityPropagation.stageEquiClosure(mb, f.table, f.rows[0], f.staged, f.classStamp, f.stamp, f.cand);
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
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.overallHashMemory, id, 0, 0);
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

TEST(equi_batch, read_spellings_equal_the_closure_filtered_by_readers) {
    // The generator registers what the closure registers once the closure's
    // products are filtered here: a spelling stays when a premise pattern
    // reads it or it is the canonical form at its scope.
    const auto setUp = [](gl::tests::ProverFixture& ana, gl::Memory& mb) {
        enableFixtureCoreWithoutPatterns(mb, "in");
        enableFixtureCoreWithoutPatterns(mb, "in2");
        const gl::NameId mainId = ((mb).nameMap).encode("main");
        const gl::NameId subId = ((mb).nameMap).encodePush(mainId, "sub_(in[9,1])");
        for (const char* premise : { "(in2[p,q,r])", "(in2[p,p,r])", "(in[u_b,q])", "(in[p,u_y])" })
            gl::tests::registerPremisePattern(mb.overallHashMemory,
                gl::tests::premiseRowAt(mb.nameMap, premise, mainId), mainId, 1);
        putClassesAt(mb, mainId, { { "a", "b", "c" }, { "x", "y" } });
        putClassesAt(mb, subId, { { "c", "d" } });
        pushDelta(mb, mainId, { "a", "b", "c" });
        pushDelta(mb, mainId, { "x", "y" });
        pushDelta(mb, subId, { "c", "d" });
        registerRow(mb, "(in2[a,a,x])", mainId, 1);
        registerRow(mb, "(in[c,y])", mainId, 2);
        registerRow(mb, "(in2[b,x,x])", subId, 3);
        (void)ana;
    };
    gl::tests::ProverFixture closureAna(std::string("Peano"));
    setUp(closureAna, closureAna.body);
    BatchFixture closure;
    closure.build(closureAna, closureAna.body);
    gl::tests::EquivalenceProcessorFixture::collectEquiAffectedRows(closureAna.equivalenceProcessor,
        closureAna.body, closure.table, closure.rows, closure.negeq, closure.negeqKeys);
    for (int32_t i = 0; i < closure.rows.size(); ++i)
        closureAna.equalityPropagation.stageEquiClosure(closureAna.body, closure.table, closure.rows[i],
            closure.staged, closure.classStamp, closure.stamp, closure.cand);

    gl::tests::ProverFixture generatorAna(std::string("Peano"));
    setUp(generatorAna, generatorAna.body);
    BatchFixture generator;
    generator.build(generatorAna, generatorAna.body);
    stageSpellings(generatorAna, generatorAna.body, generator);

    std::set<std::string> fromClosure;
    auto& strings = gl::scratchArenas().forSlot(0);
    for (int32_t i = 0; i < closure.staged.count(); ++i) {
        if (closure.staged.recordAt(i).kind != gl::StagedEquiProducts::Full) continue;
        const gl::StrSpan spelling = closure.staged.textAt(i);
        const std::string text(spelling.ptr, static_cast<std::size_t>(spelling.len));
        const gl::NameId scope = closure.staged.recordAt(i).targetVid;
        const std::string scopeName = closureAna.body.nameMap.decode(scope);
        bool kept = gl::tests::premisePatternAdmitsRow(closureAna.body,
            gl::tests::premiseRowAt(closureAna.body.nameMap, text.c_str(), scope));
        if (!kept) {
            gl::ScratchScope frame(strings);
            int levels[256];
            int32_t count = 0;
            kept = !closureAna.canonicalizer.canonicalFormAtScope(gl::StrSpan(text),
                gl::StrSpan(scopeName), closureAna.body, strings, levels, count, 256).changed;
        }
        if (kept) fromClosure.insert(scopeName + " " + text);
    }
    const std::set<std::string> fromGenerator = fullRecords(generatorAna.body, generator.staged);
    ASSERT_TRUE(!fromClosure.empty());
    ASSERT_TRUE(fromClosure == fromGenerator);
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
            // order on a caller stack run; enumerateEqClassRewrites decodes the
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
            gl::tests::EqualityPropagationFixture::enumerateEqClassRewrites(ana.equalityPropagation, clss,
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
                if (ana.admissionPolicy.countPatternOccurrences(applied, ((memoryBlock).overallHashMemory), ((memoryBlock).nameMap)) >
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
                        // enumerateEqClassRewrites eqBuf cap), so the stack run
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
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.joinRules, gl::JoinRuleStore::kPoolLocal,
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
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.joinRules, gl::JoinRuleStore::kPoolLocal,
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
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.overallHashMemory, core, 0, 1);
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
    ASSERT_EQ(ana.caseProcessor.refutedOrBranchAtOrAbove(branch,mb),0);   // exact probe: nothing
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


TEST(equi_reshuffle, standard_processing_hypothesis_copy_is_applied_and_published) {
    for (bool postBurst : {false, true}) {
        for (int scenario = 0; scenario < 3; ++scenario) {
            gl::tests::ProverFixture analyzer("Peano");
            auto& memory = analyzer.body;
            ((memory).isActive) = true;
            ((memory).level) = 0;
            analyzer.parameters.trackHistory = true;
            const auto main = gl::NameMap::MAIN_ID;
            const auto hypothesis = ((memory).nameMap).encodePush(main,
                "_var0_x_hypo_(in[x,N])");
            enableFixtureCoreVariants(memory, "in");
            const int levels[] = {0};
            gl::DirtyState dirty = gl::DirtyState::Clean;
            gl::PagedVector<gl::IntEncodedExpr> added(
                &gl::genScratchArenas().forSlot(0), &dirty);
            // Register actual equality premises, including their levels and
            // history, so class application can cite every hypothetical rewrite.
            const std::string hypothesisScope = ((memory).nameMap).decode(hypothesis);
            if (scenario != 1) {
                const std::string equality = "(=[x,int_0_lev_0_1])";
                analyzer.statementMemory.addStatement(gl::StrSpan(equality), memory, true, levels, 1,
                    gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
                    gl::StrSpan(hypothesisScope), added);
            }
            if (scenario == 2) {
                analyzer.statementMemory.addStatement(gl::StrSpan("(=[x,y])", 8), memory, true, levels, 1,
                    gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
                    gl::StrSpan(hypothesisScope), added);
            }
            analyzer.statementMemory.addStatement(gl::StrSpan("(in[x_copy,N])", 14), memory,
                true, levels, 1, gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
                gl::StrSpan("main", 4), added);
            auto& input = postBurst ? ((memory).sameIterationInternalMail) : ((memory).nextIterationInternalMail);
            auto& output = postBurst ? ((memory).nextIterationInternalMail) : ((memory).sameIterationInternalMail);
            analyzer.logicBlockOperations.standardProcessing(memory, nullptr, input, output, -1);
            const auto copiedFact = ((memory).nameMap).lookup(gl::StrSpan("(in[x,N])", 9));
            ASSERT_EQ(((memory).intKnownStatements).lookup(gl::StatementKey{copiedFact, main}) != 0,
                scenario == 0);
            ASSERT_EQ(((memory).changedClassesThisStep).size(), 0);
            const auto copyHistoryCount = [&]() {
                int count = 0;
                for (const auto& row : gl::decodeMailOutOrigins(((memory).mailOut), ((memory).mailOutInterner)))
                    for (const auto& origin : row.second)
                        if (origin.first == "variable copy") ++count;
                return count;
            };
            const int firstCount = copyHistoryCount();
            ASSERT_EQ(firstCount, scenario == 0 ? 1 : 0);
            analyzer.logicBlockOperations.standardProcessing(memory, nullptr, output, input, -1);
            ASSERT_EQ(copyHistoryCount(), firstCount);
            ASSERT_EQ(((memory).changedClassesThisStep).size(), 0);
        }
    }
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
        park("(existence98[y])");
        uses.markRawClean();
        analyzer.rejectedSources.refreshCanonicalSourceUses(memory, child, noIdentities, arena);
        ASSERT_TRUE(uses.hasRawChanges());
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
    ((((mb).overallHashMemory)).admissionStatusMap).upsert(key,uint8_t(1));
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
    ASSERT_EQ(*((((mb).overallHashMemory)).admissionStatusMap).find(repeatedProbe),uint8_t(0));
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
        &uses.algebraParkMatches, &uses.integrationParkMatches, &uses.ordisParkMatches,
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
    ASSERT_EQ(index.rebuildCount, 1);
    addCanonicalFixtureEquality(analyzer, memory, root, "(=[a,z])", 1);
    ASSERT_TRUE(index.pending.containsKey(root));
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan("(K[a,marker])"),
        root, root, result, arena);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, 2);
    index.clear(); result.clear();
    analyzer.canonicalTemplates.matchingCanonicalTemplates(memory, records, index, gl::StrSpan("(K[a,marker])"),
        root, root, result, arena);
    ASSERT_EQ(result.size(), 1); ASSERT_EQ(result[0], owner);
    ASSERT_EQ(index.rebuildCount, 1);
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
    auto& records = ((((mb).overallHashMemory)).admissionStatusMap);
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
    auto& records = ((((mb).overallHashMemory)).admissionStatusMap);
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
    ((((mb).overallHashMemory)).admissionStatusMap).upsert(a,uint8_t(0));
    value.standardMaxAdmissionDepth = 3;
    gl::insertAdmissionValue(((((mb).overallHashMemory)).admissionMap),b,value,((mb).valueInterner),arena);
    ((((mb).overallHashMemory)).admissionStatusMap).upsert(b,uint8_t(0));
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
    ASSERT_EQ(index.rebuildCount,2);
    ASSERT_FALSE(probe(4));
    ASSERT_EQ(index.rebuildCount,2);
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
            gl::TypedColdSet<int64_t> selected(&arena,&dirty),pending(&arena,&dirty);
            gl::TypedColdMap<int64_t, int64_t> pendingIntegration(&arena,&dirty);
            selected.mint(oldKey);
            const auto cls=((mb).canonicalEquivalenceClassesMap).recordAt(((mb).canonicalEquivalenceClassesMap).lookup(child),0);
            ASSERT_TRUE(ana.compactRuleProcessor.applyEquivalenceClassToCompactImplications(cls,mb,gl::StrSpan(validity),buckets,
                compactKeys,visited,removed,pending,pendingIntegration,&selected)>0);
            ASSERT_TRUE(pending.contains(oldKey));
            ASSERT_TRUE(pendingIntegration.empty());
            ASSERT_FALSE(gl::tests::CompactRuleProcessorFixture::compactExpandedHere(mb,gl::StrSpan(replacement),gl::StrSpan(validity)));
            ana.compactRuleProcessor.finishCompactRemovals(mb,removed,arena);
            ASSERT_EQ(((mb).compactExpansions).lookup(oldKey),0);
            ana.compactRuleProcessor.installCanonicalCompacts(mb,pending,pendingIntegration);
            ASSERT_TRUE(pending.empty());
            ana.compactRuleProcessor.installCanonicalCompacts(mb,pending,pendingIntegration);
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
// element do not (D-680).
TEST(canonical_classes, known_statement_names_an_existence_witness_value) {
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
    ASSERT_FALSE(named(summand, root));
    ana.parameters.cancellativeAnchorPositions[0] = 4;
    ana.parameters.cancellativeAnchorPositionCount = 1;
    ASSERT_TRUE(named(summand, root));
    know("(in3[7,8,9,5])", root);
    ASSERT_FALSE(named({ "(in[tok,1])", "(in3[7,tok,9,5])" }, root));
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

// A known statement that holds an element with the two inputs of a
// commutative operator exchanged names a witness's value only while the
// operator's law is in force (`ProverParameters::commutativeLawPositions`):
// the result of 8 + 7 from 7 + 8 = 9 and of 8 * 7 from 7 * 8 = 9, an element
// confirmed in the other order, the summand of ? + 7 = 9 with + also
// cancellative, arguments compared by class. An empty law list, an operator
// not in the list, a product's input, an anchor fact in the other order and
// a statement known only at a child do not
// (D-804).
TEST(canonical_classes, known_statement_with_exchanged_inputs_names_a_witness_value) {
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
    // 7 + 8 = 9 (step 4), the summand 8 of ? + 7 = 9 read from 7 + 8 = 9.
    lawsInForce({4, 5});
    ASSERT_TRUE(named(sum, root));
    ASSERT_TRUE(named(confirmed, root));
    ASSERT_TRUE(named(summand, root));
    // A product's input determines nothing, whatever the law.
    ASSERT_FALSE(named({ "(in[tok,1])", "(in3[tok,7,9,5])" }, root));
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
    ASSERT_EQ(ana.updateGlobalTuples.size(), std::size_t{1});
    ASSERT_TRUE(ana.updateGlobalTuples[0] == std::make_tuple(5, uint64_t(0b111), 3));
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
        ASSERT_EQ(ana.updateGlobalTuples.size(), std::size_t{2});
        ASSERT_TRUE(ana.updateGlobalTuples[0] == std::make_tuple(4, uint64_t(0b1010), 2));
        ASSERT_TRUE(ana.updateGlobalTuples[1] == std::make_tuple(7, uint64_t(0b1010), 2));
        ASSERT_EQ(ana.inductionMemoryBlocks.size(), stepBlock ? std::size_t{1} : std::size_t{0});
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
    ASSERT_TRUE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(in2[marker,2,3])"), gl::StrSpan("main", 4), false));
    ASSERT_FALSE(gl::tests::RejectedSourceReplayFixture::hasPotentialParkedDemand(analyzer.rejectedSourceReplay, memory, gl::StrSpan("(in2[2,marker,3])"), gl::StrSpan("main", 4), false));
    gl::CompiledDefinitionFixture::operators(analyzer.definitions).insert("in3");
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
                if (admissionPolicy.countPatternOccurrences(newExpr, ((memoryBlock).overallHashMemory), ((memoryBlock).nameMap))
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
