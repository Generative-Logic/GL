/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the resumable request gates — `resetRequestGateState`,
///        `foldExprIntoRequestGates` and `requestGateStateAccepts`, the core
///        `requestGatesPass` folds one premise at a time.
///
/// @details
/// The oracle is `requestGatesPass` over the whole candidate. The verdict must
/// match on every input: the gates decide whether a binding of the join may
/// fire, so a disagreement changes which rules fire.
///
/// Three tests of the gates, and one of the request generator's counters:
///
/// 1. A deterministic corpus of premises covering hypotheses, anchors, several
///    validity scopes and iteration arguments; every candidate is folded as
///    prefix-plus-one and compared with the whole-candidate verdict. The test
///    also asserts both outcomes occur, so a gate that accepted everything
///    could not pass silently.
/// 2. Named gate cases, one per branch: secondary cap, hypothesis-key length
///    cap, hypothesis scope agreement and the main-scope anchor exemption; the
///    key length does not gate.
/// 3. The `_orint_` widening branch of the verdict, both the accepting shape
///    (one shared `_orint_` scope) and the two refusing ones (mixed scopes, and
///    a single scope that is not an `_orint_` branch).
///
/// Six tests of the value count of the secondary gate
/// (`HashRequestGenerator::secondaryValueOf`), on blocks whose classes come
/// through the production deposit door: an alias of a named value is not
/// counted (the uniqueness-row case), three witness values are refused, two
/// witness names of one class count once, an alias of an integration or a
/// forced name is not counted, a class counts only where it is visible, and a
/// product of recursion is not counted, as a name or as a representative.
///
/// Seven tests of the named values (`LbMemory::namedValueIds`,
/// `IntegrationProcessor::recordNamedValue`), on the FTA fixture with the
/// synthetic compound operators `zzval` (output uniquely definable) and
/// `zzfun` (output not uniquely definable): a value that a statement of a
/// compound operator at `main` names is not counted; the recorder's matrix of
/// statements that name nothing; inputs compared by their representative at
/// `main`; a class rewrite keeps the value named under its new canonical name;
/// a statement mailed from an ancestor names its value; a derived row below
/// `main` names nothing; the shared per-name test (`gl::unknownValueOf`) of
/// the gate, the witness-cap counter and the recorder, in both of its modes.
///
/// Five tests of the read values (`IntegrationProcessor::recordNamedValue` on
/// `(in2[i,x,F])`, D-1039): the value of a function
/// that a known row holds at a single-valued slot, read at a plain index, is
/// not counted; the recorder's matrix of `in2` statements that name nothing,
/// one per condition, with the shared function test
/// (`AdmissionMemory::functionKnownAtOrAbove`) checked for each function; the
/// function must be one the block was given (a fixed or a forced name as its
/// class representative at `main`, no integration name, no class of an anchor
/// argument); a row the class rewrite commits records its value; and the
/// witness-cap counter does not count a read value.
///
/// Six tests of the one count of unknowns for every reader of the cap
/// (`AdmissionPolicy::countPatternOccurrences`,
/// D-1040): the counter counts the occurrences of
/// unknowns at the expression's scope (aliases, repetitions, unminted names,
/// products of recursion); it does not count a named value, by its name or
/// through an alias; classes and named values count where they are visible;
/// and three readers through their production paths: the statement door
/// registers a statement whose four witness names hold three named values,
/// the class rewrite commits such a product, and the admission admits such a
/// constituent.
///
/// The corpus comes from a fixed-seed linear congruential sequence, so the
/// tests are byte-reproducible across hosts and runs.

#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include <thread>
#include "hash_request_generator_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "hash_rule_installer_fixture.hpp"
#include "premise_pattern_fixture.hpp"

#include "../memory.hpp"
#include "../prover.hpp"

#include <cstdint>

namespace {

    // Deterministic 32-bit source. No <random>, no clock seed. Returns the
    // HIGH bits: a linear congruential generator's low bits have a period of a
    // few values, so drawing small ranges from them collapses the corpus — the
    // first version of this file did exactly that and produced 600 candidates
    // that every gate accepted.
    uint32_t nextGateRandom(uint32_t& s) {
        s = s * 1664525u + 1013904223u;
        return s >> 16;
    }

    // A gate-relevant premise. Only isHypo, isAnchor, validityId, arity,
    // argIteration and argFullId reach the gates.
    gl::IntEncodedExpr gateExpr(gl::NameId validityId, int32_t isHypo,
                                int32_t isAnchor, int32_t arity,
                                const gl::NameId* secondaryIds) {
        gl::IntEncodedExpr e{};
        e.nameId = 7;
        e.validityId = validityId;
        e.isHypo = isHypo;
        e.isAnchor = isAnchor;
        e.arity = arity;
        for (int32_t a = 0; a < arity; ++a) {
            e.argIteration[a] = 0;          // > -1 makes the argument a secondary
            e.argFullId[a] = secondaryIds[a];
            e.argId[a] = secondaryIds[a];
        }
        return e;
    }

    // Whole-candidate verdict vs prefix-fold + one appended premise + verdict,
    // which is exactly what the grow search does per position.
    bool gatesMatchOnSplit(gl::tests::ProverFixture& ea, const gl::Memory& m,
                           const gl::IntEncodedExpr* const* exprs,
                           gl::NameId count, gl::NameId mainValidityId,
                           bool& verdictOut) {
        const bool oracle =
            gl::tests::HashRequestGeneratorFixture::requestGatesPass(ea.requestGenerator, exprs, count, m, mainValidityId);

        gl::RequestGateState st;
        gl::tests::HashRequestGeneratorFixture::resetRequestGateState(st);

        bool folded = true;
        for (gl::NameId k = 0; k + 1 < count && folded; ++k)
            folded = gl::tests::HashRequestGeneratorFixture::foldExprIntoRequestGates(
                *exprs[k], st, m, mainValidityId);
        if (folded)
            folded = gl::tests::HashRequestGeneratorFixture::foldExprIntoRequestGates(
                *exprs[count - 1], st, m, mainValidityId);

        const bool split = folded
            && gl::tests::HashRequestGeneratorFixture::requestGateStateAccepts(ea.requestGenerator, st, exprs, count, m, mainValidityId);

        verdictOut = oracle;
        return split == oracle;
    }

    // A block for the value count of the secondary gate. Its classes come
    // through the production deposit door (`StatementMemory::addStatement`:
    // an equality founds or joins a class, the complete views and their
    // recorded representatives are rebuilt by the class refresh), and a
    // deposit at a scope initializes that scope's view as in a run. Premises
    // are encoded by the span encoder in the block's own name map, so their
    // argument ids are the class members' ids. The secondary cap is 2. The
    // anchor is Peano unless a test names another one.
    struct ValueGateBlock {
        gl::tests::ProverFixture ea;
        gl::Memory& mb = ea.body;
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out{ &gl::genScratchArenas().forSlot(0), &dirty };

        explicit ValueGateBlock(const char* anchor = "Peano") : ea(std::string(anchor)) {
            ea.parameters.trackHistory = false;
            ea.parameters.maxLenHypoKey = 4;
            ea.parameters.maxNumberSecondaryVariables = 2;
            ea.parameters.maxNumberSecondaryVariablesOrint = 2;
            ASSERT_EQ(mb.nameMap.encode("main"), gl::NameMap::MAIN_ID);
        }

        gl::NameId push(gl::NameId parent, const std::string& payload) {
            return mb.nameMap.encodePush(parent, gl::StrSpan(payload));
        }

        void deposit(const std::string& text, gl::NameId scope) {
            const std::string scopeName = mb.nameMap.decode(scope);
            const int levels[1] = { 0 };
            ea.statementMemory.addStatement(gl::StrSpan(text), mb, true, levels, 1,
                gl::TransientOrigin{}, gl::StrSpan(scopeName), out);
        }

        gl::IntEncodedExpr premise(const std::string& text, gl::NameId scope) {
            const std::string scopeName = mb.nameMap.decode(scope);
            gl::IntEncodedExpr e = gl::encodeExpression(gl::StrSpan(text), gl::StrSpan(scopeName), mb.nameMap);
            ASSERT_EQ(e.isHypo, 0);
            ASSERT_EQ(e.isAnchor, 0);
            return e;
        }

        gl::NameId id(const std::string& name) const {
            const gl::NameId v = mb.nameMap.lookup(gl::StrSpan(name));
            ASSERT_NE(v, 0);
            return v;
        }

        // The normal representative recorded for a name at a scope, 0 when
        // the scope's view records none.
        gl::NameId recorded(const std::string& name, gl::NameId scope) const {
            const int64_t* record = mb.lbMemory.canonicalMemberRepresentatives.find(
                gl::packStatementKey(id(name), scope));
            return record == nullptr ? 0 : gl::canonicalRecordNormal(*record);
        }

        // The gate verdict over the premises; the folded verdict must agree.
        bool passes(std::initializer_list<const gl::IntEncodedExpr*> premises) {
            const gl::IntEncodedExpr* exprs[8];
            gl::NameId count = 0;
            for (const gl::IntEncodedExpr* p : premises) exprs[count++] = p;
            bool verdict = false;
            ASSERT_TRUE(gatesMatchOnSplit(ea, mb, exprs, count, gl::NameMap::MAIN_ID, verdict));
            return verdict;
        }

        gl::NameId valueOf(const gl::IntEncodedExpr& e, gl::NameId a) const {
            return gl::tests::HashRequestGeneratorFixture::secondaryValueOf(e, a, mb);
        }

        // The synthetic compound operators of the named-value tests: `zzval`
        // (as `placeVal`; inputs at slots 0 to 2, output at slot 3, uniquely
        // definable) and `zzfun` (the same shape, output not uniquely
        // definable).
        void addCompoundOperators() {
            gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzval");
            gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzfun", false);
            ea.supportingRuleCompiler.compileDisintegrationPackages();
        }

        // Whether a name is a named value of the block; a name the block never
        // interned is none.
        bool named(const std::string& name) const {
            const gl::NameId v = mb.nameMap.lookup(gl::StrSpan(name));
            return v != 0 && mb.lbMemory.namedValueIds.contains(v);
        }

        // The recorder on a statement encoded at a scope (not registered).
        void record(const std::string& text, gl::NameId scope) {
            const std::string scopeName = mb.nameMap.decode(scope);
            const gl::IntEncodedExpr statement =
                gl::encodeExpression(gl::StrSpan(text), gl::StrSpan(scopeName), mb.nameMap);
            ea.integrationProcessor.recordNamedValue(mb, statement);
        }

        // Whether a statement is known at a scope.
        bool known(const std::string& text, gl::NameId scope) const {
            const std::string scopeName = mb.nameMap.decode(scope);
            return gl::lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap,
                gl::StrSpan(text), gl::StrSpan(scopeName)) != 0;
        }

        // The witness-cap count of an expression at a scope (the occurrences
        // of unknowns, `AdmissionPolicy::countPatternOccurrences`); asserts
        // that the count mints nothing.
        int count(const std::string& text, gl::NameId scope) {
            const int32_t names = mb.nameMap.nameCount();
            const int occurrences = ea.admissionPolicy.countPatternOccurrences(gl::StrSpan(text), mb, scope);
            ASSERT_EQ(mb.nameMap.nameCount(), names);
            return occurrences;
        }

        // The three named values of the statement-door and rewrite tests:
        // `it_0_lev_3_9`, `it_0_lev_3_11` and `it_0_lev_3_13` are the values of
        // `zzval` at plain names, deposited at `main` through the door.
        void depositThreeNamedValues() {
            const gl::NameId mainId = gl::NameMap::MAIN_ID;
            deposit("(zzval[1,9,4,it_0_lev_3_9])", mainId);
            deposit("(zzval[1,13,4,it_0_lev_3_11])", mainId);
            deposit("(zzval[1,10,4,it_0_lev_3_13])", mainId);
            ASSERT_TRUE(named("it_0_lev_3_9"));
            ASSERT_TRUE(named("it_0_lev_3_11"));
            ASSERT_TRUE(named("it_0_lev_3_13"));
        }
    };

}  // namespace

// A corpus that reaches every gate: the folded verdict must equal the
// whole-candidate verdict on all of it, and both verdicts must actually occur.
TEST(request_gates, fold_split_matches_whole_candidate_verdict) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.maxLenHypoKey = 2;
    ea.parameters.maxNumberSecondaryVariables = 2;
    ea.parameters.maxNumberSecondaryVariablesOrint = 2;

    gl::Memory m;
    const gl::NameId mainVid = gl::NameMap::MAIN_ID;
    const gl::NameId hypoA = ((m).nameMap).encodePush(mainVid, "hypo_a");
    const gl::NameId hypoB = ((m).nameMap).encodePush(mainVid, "hypo_b");
    const gl::NameId scopes[3] = { mainVid, hypoA, hypoB };

    uint32_t seed = 424242u;
    gl::IntEncodedExpr pool[48];
    for (int p = 0; p < 48; ++p) {
        const int32_t arity = static_cast<int32_t>(nextGateRandom(seed) % 4u);
        gl::NameId args[4];
        for (int32_t a = 0; a < arity; ++a)
            args[a] = static_cast<gl::NameId>(300u + nextGateRandom(seed) % 4u);
        // Each draw is sequenced into its own local: argument evaluation order
        // is unspecified in C++, and this corpus must be identical on every
        // compiler.
        const gl::NameId vid = scopes[nextGateRandom(seed) % 3u];
        const int32_t isHypo = static_cast<int32_t>(nextGateRandom(seed) % 2u);
        const int32_t isAnchor = static_cast<int32_t>(nextGateRandom(seed) % 2u);
        pool[p] = gateExpr(vid, isHypo, isAnchor, arity, args);
    }

    int accepted = 0;
    int refused = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const gl::NameId count = static_cast<gl::NameId>(
            1u + nextGateRandom(seed) % 5u);
        const gl::IntEncodedExpr* ptrs[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        for (gl::NameId k = 0; k < count; ++k)
            ptrs[k] = &pool[nextGateRandom(seed) % 48u];

        bool verdict = false;
        ASSERT_TRUE(gatesMatchOnSplit(ea, m, ptrs, count, mainVid, verdict));
        if (verdict) ++accepted; else ++refused;
    }
    // Neither side may be empty, or the agreement above would be vacuous.
    ASSERT_TRUE(accepted > 0);
    ASSERT_TRUE(refused > 0);
}

// One named case per gate branch, so a regression names itself.
TEST(request_gates, named_gate_branches) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.maxLenHypoKey = 2;
    ea.parameters.maxNumberSecondaryVariables = 2;
    ea.parameters.maxNumberSecondaryVariablesOrint = 2;

    gl::Memory m;
    const gl::NameId mainVid = gl::NameMap::MAIN_ID;
    const gl::NameId hypoA = ((m).nameMap).encodePush(mainVid, "hypo_a");
    const gl::NameId hypoB = ((m).nameMap).encodePush(mainVid, "hypo_b");

    const gl::NameId twoArgs[2] = { 501, 502 };
    const gl::NameId thirdArg[1] = { 503 };
    const gl::NameId noArgs[1] = { 0 };

    bool verdict = false;

    // Two distinct secondaries: exactly at the cap, accepted.
    const gl::IntEncodedExpr plain = gateExpr(mainVid, 0, 0, 2, twoArgs);
    const gl::IntEncodedExpr* atCap[1] = { &plain };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, atCap, 1, mainVid, verdict));
    ASSERT_TRUE(verdict);

    // A third distinct secondary crosses the cap, and no widening applies.
    const gl::IntEncodedExpr third = gateExpr(mainVid, 0, 0, 1, thirdArg);
    const gl::IntEncodedExpr* overCap[2] = { &plain, &third };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, overCap, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // The SAME secondary in both premises still counts once — the dedup must
    // survive the fold split.
    const gl::IntEncodedExpr* repeated[2] = { &plain, &plain };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, repeated, 2, mainVid, verdict));
    ASSERT_TRUE(verdict);

    // Two hypotheses at one scope: accepted at the hypothesis-key length cap.
    const gl::IntEncodedExpr hypo1 = gateExpr(hypoA, 1, 0, 0, noArgs);
    const gl::IntEncodedExpr* hypoPair[2] = { &hypo1, &hypo1 };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, hypoPair, 2, mainVid, verdict));
    ASSERT_TRUE(verdict);

    // Two hypotheses at different scopes: refused by the fold itself.
    const gl::IntEncodedExpr hypo2 = gateExpr(hypoB, 1, 0, 0, noArgs);
    const gl::IntEncodedExpr* clash[2] = { &hypo1, &hypo2 };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, clash, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // A non-hypothesis premise at a third scope alongside a hypothesis:
    // refused by the scope agreement, whichever side the hypothesis is on.
    const gl::IntEncodedExpr otherScope = gateExpr(hypoB, 0, 0, 0, noArgs);
    const gl::IntEncodedExpr* strayScope[2] = { &hypo1, &otherScope };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, strayScope, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);
    const gl::IntEncodedExpr* strayScopeFirst[2] = { &otherScope, &hypo1 };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, strayScopeFirst, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // A main-scope anchor rides along with a hypothesis scope.
    const gl::IntEncodedExpr anchor = gateExpr(mainVid, 0, 1, 0, noArgs);
    const gl::IntEncodedExpr* withAnchor[2] = { &hypo1, &anchor };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, withAnchor, 2, mainVid, verdict));
    ASSERT_TRUE(verdict);

    // A main-scope NON-anchor does not — the exemption is anchors only.
    const gl::IntEncodedExpr mainPlain = gateExpr(mainVid, 0, 0, 0, noArgs);
    const gl::IntEncodedExpr* withPlain[2] = { &hypo1, &mainPlain };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, withPlain, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // Three hypothesis premises exceed maxLenHypoKey.
    const gl::IntEncodedExpr* hypoTriple[3] = { &hypo1, &hypo1, &hypo1 };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, hypoTriple, 3, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // The premise count does not gate: four premises pass, as do three.
    const gl::IntEncodedExpr* four[4] = { &anchor, &anchor, &anchor, &anchor };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, four, 4, mainVid, verdict));
    ASSERT_TRUE(verdict);
    const gl::IntEncodedExpr* three[3] = { &anchor, &anchor, &anchor };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, three, 3, mainVid, verdict));
    ASSERT_TRUE(verdict);
}

// The scoped widening: a wider secondary budget, but only when every premise
// sits at one shared scope AND that scope is an _orint_ branch.
TEST(request_gates, orint_widening_branch) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.maxLenHypoKey = 4;
    ea.parameters.maxNumberSecondaryVariables = 2;
    ea.parameters.maxNumberSecondaryVariablesOrint = 4;

    gl::Memory m;
    const gl::NameId mainVid = gl::NameMap::MAIN_ID;
    const gl::NameId orintVid = ((m).nameMap).encodePush(mainVid, "_orint_1");
    const gl::NameId plainVid = ((m).nameMap).encodePush(mainVid, "branch_1");

    const gl::NameId argsA[2] = { 601, 602 };
    const gl::NameId argsB[2] = { 603, 604 };

    bool verdict = false;

    // Four distinct secondaries, both premises in one _orint_ scope: over the
    // standard cap, under the widened one, accepted.
    const gl::IntEncodedExpr orintA = gateExpr(orintVid, 0, 0, 2, argsA);
    const gl::IntEncodedExpr orintB = gateExpr(orintVid, 0, 0, 2, argsB);
    const gl::IntEncodedExpr* shared[2] = { &orintA, &orintB };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, shared, 2, mainVid, verdict));
    ASSERT_TRUE(verdict);

    // Same four secondaries, but the premises straddle two scopes: refused.
    const gl::IntEncodedExpr mainB = gateExpr(mainVid, 0, 0, 2, argsB);
    const gl::IntEncodedExpr* mixed[2] = { &orintA, &mainB };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, mixed, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);

    // One shared scope, but not an _orint_ branch: refused.
    const gl::IntEncodedExpr plainA = gateExpr(plainVid, 0, 0, 2, argsA);
    const gl::IntEncodedExpr plainB = gateExpr(plainVid, 0, 0, 2, argsB);
    const gl::IntEncodedExpr* notOrint[2] = { &plainA, &plainB };
    ASSERT_TRUE(gatesMatchOnSplit(ea, m, notOrint, 2, mainVid, verdict));
    ASSERT_FALSE(verdict);
}

TEST(request_gates, component_counters_preserve_reset_and_thread_boundaries) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    gl::LogicBlockIdentity identity(analyzer.parameters, analyzer.anchorInfo);
    ASSERT_FALSE(identity.isAnchorLb(analyzer.body));
    ASSERT_FALSE(identity.relaysAbsorbedHistory(analyzer.body));
    gl::HashRequestGenerator generator(analyzer.parameters);
    gl::HashRuleEvaluator evaluator(analyzer.parameters, analyzer.definitions,
        analyzer.admissionPolicy, identity, analyzer.ifScopeIdentity, analyzer.bracketOpeningProcessor);
    using Generator = gl::HashRequestGenerator;
    using Fixture = gl::tests::HashRequestGeneratorFixture;
    Fixture::setGrowthMatchCount(17);
    ASSERT_EQ(Generator::growthMatchCount(), 17);
    Generator::resetGrowthMatchCount();
    ASSERT_EQ(Generator::growthMatchCount(), 0);
    Fixture::setGrowthMatchCount(23);
    bool workerFresh = false;
    std::thread worker([&]() {
        workerFresh = Generator::growthMatchCount() == 0;
        Fixture::setGrowthMatchCount(41);
    });
    worker.join();
    ASSERT_TRUE(workerFresh);
    ASSERT_EQ(Generator::growthMatchCount(), 23);
    Generator::resetGrowthMatchCount();
}

// Test 1, the uniqueness-row case (D-1037): a binding
// with two ordinary witness names of two values and an alias of a named
// value. The alias it_0_lev_2_1 is in the class of 9 at main, so the class
// representative 9 names its value and the alias is no unknown: two values,
// the binding passes cap 2. Before the class exists the alias is a third
// unknown and the same binding is refused.
TEST(request_gates, an_alias_of_a_named_value_is_not_counted) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr row = b.premise("(sequence[1,4,2,it_0_lev_2_1,11])", mainId);
    const gl::IntEncodedExpr placeA = b.premise("(placeVal[1,9,15,11,it_0_lev_3_9])", mainId);
    const gl::IntEncodedExpr placeB = b.premise("(placeVal[1,9,15,11,it_0_lev_4_41])", mainId);

    ASSERT_EQ(b.valueOf(row, 3), b.id("it_0_lev_2_1"));
    ASSERT_FALSE(b.passes({ &row, &placeA, &placeB }));

    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", mainId), b.id("9"));
    ASSERT_EQ(b.valueOf(row, 3), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(placeA, 4), b.id("it_0_lev_3_9"));
    ASSERT_EQ(b.valueOf(placeB, 4), b.id("it_0_lev_4_41"));
    // An argument that is no ordinary witness stays out of the count.
    ASSERT_EQ(b.valueOf(row, 4), static_cast<gl::NameId>(0));
    ASSERT_TRUE(b.passes({ &row, &placeA, &placeB }));
}

// Test 2: three ordinary witness names of three different values stay three
// unknowns and are refused with cap 2, whatever classes other names form;
// two of them pass.
TEST(request_gates, three_witness_values_are_refused) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr first = b.premise("(placeVal[1,9,15,11,it_0_lev_3_9])", mainId);
    const gl::IntEncodedExpr second = b.premise("(placeVal[1,13,15,11,it_0_lev_3_11])", mainId);
    const gl::IntEncodedExpr third = b.premise("(termSeq[1,10,it_0_lev_4_142])", mainId);
    b.deposit("(=[a,b])", mainId);
    ASSERT_EQ(b.recorded("b", mainId), b.id("a"));
    ASSERT_FALSE(b.passes({ &first, &second, &third }));
    ASSERT_TRUE(b.passes({ &first, &second }));
}

// Test 3: two ordinary witness names of one class count once — their value
// is the class representative, the first of the two names. With two further
// witness values that is three values, refused; with one further value it is
// two, passed.
TEST(request_gates, two_witness_names_of_one_class_count_once) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr placeA = b.premise("(placeVal[1,9,15,11,it_0_lev_3_9])", mainId);
    const gl::IntEncodedExpr placeB = b.premise("(placeVal[1,9,15,11,it_0_lev_4_41])", mainId);
    const gl::IntEncodedExpr twoMore = b.premise("(in[it_0_lev_3_11,it_0_lev_4_43])", mainId);
    const gl::IntEncodedExpr oneMore = b.premise("(in[it_0_lev_3_11,13])", mainId);

    ASSERT_FALSE(b.passes({ &placeA, &placeB, &oneMore }));
    b.deposit("(=[it_0_lev_3_9,it_0_lev_4_41])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_41", mainId), b.id("it_0_lev_3_9"));
    ASSERT_EQ(b.valueOf(placeB, 4), b.id("it_0_lev_3_9"));
    ASSERT_EQ(b.valueOf(placeA, 4), b.id("it_0_lev_3_9"));
    ASSERT_FALSE(b.passes({ &placeA, &placeB, &twoMore }));
    ASSERT_TRUE(b.passes({ &placeA, &placeB, &oneMore }));
}

// Test 4: an alias whose class representative is an integration name or a
// forced name is no unknown; the same binding counted four names before the
// classes and counts two values after.
TEST(request_gates, an_alias_of_an_integration_or_forced_name_is_not_counted) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr aliases = b.premise("(in[it_0_lev_4_7,it_0_lev_4_8])", mainId);
    const gl::IntEncodedExpr witnesses = b.premise("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId);

    ASSERT_FALSE(b.passes({ &aliases, &witnesses }));
    b.deposit("(=[int_0_lev_4_125,it_0_lev_4_7])", mainId);
    b.deposit("(=[force_lev_1_0,it_0_lev_4_8])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_7", mainId), b.id("int_0_lev_4_125"));
    ASSERT_EQ(b.recorded("it_0_lev_4_8", mainId), b.id("force_lev_1_0"));
    ASSERT_EQ(b.valueOf(aliases, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(aliases, 1), static_cast<gl::NameId>(0));
    ASSERT_TRUE(b.passes({ &aliases, &witnesses }));
}

// Test 5: a class counts for a premise only when it is visible at the
// premise's scope (the scope or an ancestor). A class only at branch_1 does
// not exempt the alias in a premise at the sibling branch_2 nor at main
// above it; at branch_1 itself it does. Once the class is at main it exempts
// the alias at main, at branch_2 (initialized before the class: rebuilt by
// the refresh) and at branch_3 below branch_2 (initialized after it).
TEST(request_gates, a_class_counts_only_where_it_is_visible) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch1 = b.push(mainId, "branch_1");
    const gl::NameId branch2 = b.push(mainId, "branch_2");
    b.deposit("(in[p,q])", branch2);
    ASSERT_NE(b.mb.canonicalEquivalenceClassesMap.lookup(branch2), 0);

    const auto binding = [&](gl::NameId scope, gl::IntEncodedExpr* out3) {
        out3[0] = b.premise("(sequence[1,4,2,it_0_lev_2_1,11])", scope);
        out3[1] = b.premise("(placeVal[1,9,15,11,it_0_lev_3_9])", scope);
        out3[2] = b.premise("(placeVal[1,9,15,11,it_0_lev_4_41])", scope);
    };
    gl::IntEncodedExpr atMain[3], atBranch1[3], atBranch2[3];
    binding(mainId, atMain);
    binding(branch1, atBranch1);
    binding(branch2, atBranch2);

    b.deposit("(=[9,it_0_lev_2_1])", branch1);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch1), b.id("9"));
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch2), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.recorded("it_0_lev_2_1", mainId), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(atBranch2[0], 3), b.id("it_0_lev_2_1"));
    ASSERT_FALSE(b.passes({ &atBranch2[0], &atBranch2[1], &atBranch2[2] }));
    ASSERT_FALSE(b.passes({ &atMain[0], &atMain[1], &atMain[2] }));
    ASSERT_TRUE(b.passes({ &atBranch1[0], &atBranch1[1], &atBranch1[2] }));

    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", mainId), b.id("9"));
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch2), b.id("9"));
    ASSERT_TRUE(b.passes({ &atMain[0], &atMain[1], &atMain[2] }));
    ASSERT_TRUE(b.passes({ &atBranch2[0], &atBranch2[1], &atBranch2[2] }));

    const gl::NameId branch3 = b.push(branch2, "branch_3");
    b.deposit("(in[p,r])", branch3);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch3), b.id("9"));
    gl::IntEncodedExpr atBranch3[3];
    binding(branch3, atBranch3);
    ASSERT_EQ(b.valueOf(atBranch3[0], 3), static_cast<gl::NameId>(0));
    ASSERT_TRUE(b.passes({ &atBranch3[0], &atBranch3[1], &atBranch3[2] }));
}

// Test 6: a product of recursion is not counted, as before, neither as a
// name nor as the class representative of an alias.
TEST(request_gates, a_product_of_recursion_is_not_counted) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr placeA = b.premise("(placeVal[1,9,15,11,it_0_lev_3_9])", mainId);
    const gl::IntEncodedExpr placeB = b.premise("(placeVal[1,9,15,11,it_0_lev_4_41])", mainId);
    const gl::IntEncodedExpr others = b.premise("(in[it_0_lev_3_11,it_0_lev_4_43])", mainId);

    ASSERT_FALSE(b.passes({ &placeA, &others }));
    b.mb.overallHashMemory.productsOfRecursionIds.mint(b.id("it_0_lev_3_9"));
    ASSERT_EQ(b.valueOf(placeA, 4), static_cast<gl::NameId>(0));
    ASSERT_TRUE(b.passes({ &placeA, &others }));

    ASSERT_FALSE(b.passes({ &placeB, &others }));
    b.deposit("(=[it_0_lev_3_9,it_0_lev_4_41])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_41", mainId), b.id("it_0_lev_3_9"));
    ASSERT_EQ(b.valueOf(placeB, 4), static_cast<gl::NameId>(0));
    ASSERT_TRUE(b.passes({ &placeB, &others }));
}

// Named values (D-1038), test 1: a
// positive statement of a compound operator at `main` whose other arguments
// are plain names records its output witness. A binding with that witness and
// two further witness values counts three values without the statement,
// refused with cap 2, and two with it, passed.
TEST(request_gates, a_named_compound_value_is_not_counted) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::IntEncodedExpr binding = b.premise("(in[it_0_lev_3_9,it_0_lev_3_11])", mainId);
    const gl::IntEncodedExpr more = b.premise("(in[it_0_lev_4_43,13])", mainId);

    ASSERT_EQ(b.valueOf(binding, 0), b.id("it_0_lev_3_9"));
    ASSERT_FALSE(b.passes({ &binding, &more }));

    b.deposit("(zzval[1,9,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_9])", mainId));
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_EQ(b.mb.lbMemory.namedValueIds.count(), 1);
    ASSERT_EQ(b.valueOf(binding, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(binding, 1), b.id("it_0_lev_3_11"));
    ASSERT_TRUE(b.passes({ &binding, &more }));
}

// Named values, test 2: the recorder's matrix. Its positive case and every
// statement that names nothing: a scope below `main` (through the statement
// door and by the recorder), a negated statement, an atomic operator, an
// output that is not uniquely definable, another argument that is an ordinary
// witness, another argument that is a named witness (one application, no
// chains), and an output that is no witness.
TEST(request_gates, named_value_recorder_matrix) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch = b.push(mainId, "branch_1");
    const ce::CoreExpressionConfig* in3 = b.ea.definitions.coreConfig(gl::StrSpan("in3", 3));
    ASSERT_TRUE(in3 != nullptr && in3->outputIndices.size() == 1);

    b.record("(zzval[1,9,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));

    b.deposit("(zzval[1,9,4,it_0_lev_3_20])", branch);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_20])", branch));
    b.record("(zzval[1,9,4,it_0_lev_3_20])", branch);
    b.record("!(zzval[1,9,4,it_0_lev_3_21])", mainId);
    b.record("(in3[a,b,it_0_lev_3_22,+])", mainId);
    b.record("(zzfun[1,9,4,it_0_lev_3_23])", mainId);
    b.record("(zzval[1,it_0_lev_3_5,4,it_0_lev_3_24])", mainId);
    b.record("(zzval[1,it_0_lev_3_9,4,it_0_lev_3_25])", mainId);
    b.record("(zzval[1,9,4,12])", mainId);
    for (const char* name : { "it_0_lev_3_20", "it_0_lev_3_21", "it_0_lev_3_22",
                              "it_0_lev_3_23", "it_0_lev_3_5", "it_0_lev_3_24",
                              "it_0_lev_3_25", "12" }) {
        ASSERT_FALSE(b.named(name));
    }
    ASSERT_EQ(b.mb.lbMemory.namedValueIds.count(), 1);
}

// Read values (D-1039), test 1: a statement
// `(in2[i,x,F])` at `main` whose index is a plain name, whose function a row
// known at `main` holds at a single-valued slot (`sequence`, zero-based slot
// 4) and whose value is an ordinary witness records the value through the
// statement door. A binding with that witness and two further witness values
// counts three values without the statement, refused with cap 2, and two with
// it, passed.
TEST(request_gates, a_read_function_value_is_not_counted) {
    ValueGateBlock b("FTA");
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    b.ea.definitions.recordSingleValuedSlot("sequence", 4);
    b.ea.definitions.syncStaticImage();
    b.deposit("(sequence[1,4,2,10,13])", mainId);
    ASSERT_TRUE(b.known("(sequence[1,4,2,10,13])", mainId));
    const gl::IntEncodedExpr binding = b.premise("(in[it_0_lev_3_9,it_0_lev_3_11])", mainId);
    const gl::IntEncodedExpr more = b.premise("(in[it_0_lev_4_43,13])", mainId);

    ASSERT_EQ(b.valueOf(binding, 0), b.id("it_0_lev_3_9"));
    ASSERT_FALSE(b.passes({ &binding, &more }));

    const int32_t namedBefore = b.mb.lbMemory.namedValueIds.count();
    b.deposit("(in2[9,it_0_lev_3_9,13])", mainId);
    ASSERT_TRUE(b.known("(in2[9,it_0_lev_3_9,13])", mainId));
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_EQ(b.mb.lbMemory.namedValueIds.count(), namedBefore + 1);
    ASSERT_EQ(b.valueOf(binding, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(binding, 1), b.id("it_0_lev_3_11"));
    ASSERT_TRUE(b.passes({ &binding, &more }));
}

// Read values, test 2: the recorder's matrix for `(in2[i,x,F])`. Its positive
// case and one statement per condition that names nothing: negated; below
// `main` (through the statement door and by the recorder); a value that is no
// ordinary witness; an index that is an ordinary witness; a function that is
// an ordinary witness; a function that is an argument of the anchor; and a
// function that no row known at `main` holds at a single-valued slot (no slot
// marked yet, an unmarked slot, a row known only below `main`, no row at all).
// The functions of the witness case and of the anchor case are functions at
// `main`, so each case fails on its own condition. A statement that arrives
// before the row that makes its function one records nothing, also once the
// row is known.
TEST(request_gates, read_value_recorder_matrix) {
    ValueGateBlock b("FTA");
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch = b.push(mainId, "branch_1");
    const auto isFunction = [&](const char* name, gl::NameId scope) {
        const std::string function(name);
        return b.ea.admissionMemory.functionKnownAtOrAbove(mb, gl::StrSpan(function), scope);
    };
    for (const char* row : { "(sequence[1,4,2,10,13])", "(sequence[1,4,2,10,it_0_lev_3_7])",
                             "(sequence[1,4,2,10,3])", "(inSequence[1,9,14])" }) {
        b.deposit(row, mainId);
        ASSERT_TRUE(b.known(row, mainId));
    }
    b.deposit("(sequence[1,4,2,10,15])", branch);
    ASSERT_TRUE(b.known("(sequence[1,4,2,10,15])", branch));

    // No slot is marked yet: no name is a function.
    ASSERT_FALSE(isFunction("13", mainId));
    b.record("(in2[9,it_0_lev_3_8,13])", mainId);
    ASSERT_FALSE(b.named("it_0_lev_3_8"));

    b.ea.definitions.recordSingleValuedSlot("sequence", 4);
    b.ea.definitions.syncStaticImage();
    mb.setExprKey("(" + b.ea.anchorInfo.name + "[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(isFunction("13", mainId));
    ASSERT_TRUE(isFunction("it_0_lev_3_7", mainId));
    ASSERT_TRUE(isFunction("3", mainId));
    ASSERT_FALSE(isFunction("14", mainId));
    ASSERT_FALSE(isFunction("15", mainId));
    ASSERT_TRUE(isFunction("15", branch));
    ASSERT_FALSE(isFunction("16", mainId));

    const int32_t namedBefore = mb.lbMemory.namedValueIds.count();
    b.record("(in2[9,it_0_lev_3_9,13])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));

    b.record("!(in2[9,it_0_lev_3_21,13])", mainId);
    b.deposit("(in2[9,it_0_lev_3_20,13])", branch);
    ASSERT_TRUE(b.known("(in2[9,it_0_lev_3_20,13])", branch));
    b.record("(in2[9,it_0_lev_3_20,13])", branch);
    b.record("(in2[9,12,13])", mainId);
    b.record("(in2[it_0_lev_3_5,it_0_lev_3_22,13])", mainId);
    b.record("(in2[9,it_0_lev_3_23,it_0_lev_3_7])", mainId);
    b.record("(in2[9,it_0_lev_3_24,3])", mainId);
    b.record("(in2[9,it_0_lev_3_25,14])", mainId);
    b.record("(in2[9,it_0_lev_3_26,15])", mainId);
    b.record("(in2[9,it_0_lev_3_27,16])", mainId);
    b.deposit("(sequence[1,4,2,10,16])", mainId);
    ASSERT_TRUE(isFunction("16", mainId));
    for (const char* name : { "it_0_lev_3_8", "it_0_lev_3_20", "it_0_lev_3_21", "12",
                              "it_0_lev_3_5", "it_0_lev_3_22", "it_0_lev_3_23",
                              "it_0_lev_3_24", "it_0_lev_3_25", "it_0_lev_3_26",
                              "it_0_lev_3_27" }) {
        ASSERT_FALSE(b.named(name));
    }
    ASSERT_EQ(mb.lbMemory.namedValueIds.count(), namedBefore + 1);
}

// Read values, test 3: the function must be one the block was given, decided
// by its class representative at `main`. Every function below is held at the
// marked slot of a row known at `main`. A forced name records the value, and
// so do a fixed name and a witness whose class representative is the fixed
// name the row holds. An integration name does not record it, nor does a
// witness or a fixed name in the class of an anchor argument (the
// representative is the anchor argument).
TEST(request_gates, a_read_value_needs_a_given_function) {
    ValueGateBlock b("FTA");
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    b.ea.definitions.recordSingleValuedSlot("sequence", 4);
    b.ea.definitions.syncStaticImage();
    for (const char* row : { "(sequence[1,4,2,10,int_0_lev_4_5])", "(sequence[1,4,2,10,force_lev_3_1])",
                             "(sequence[1,4,2,10,3])", "(sequence[1,4,2,10,17])" }) {
        b.deposit(row, mainId);
        ASSERT_TRUE(b.known(row, mainId));
    }
    for (const char* equality : { "(=[it_0_lev_3_40,3])", "(=[19,3])",
                                  "(=[it_0_lev_3_42,17])", "(=[18,17])" }) {
        b.deposit(equality, mainId);
    }
    ASSERT_EQ(b.recorded("it_0_lev_3_40", mainId), b.id("3"));
    ASSERT_EQ(b.recorded("19", mainId), b.id("3"));
    ASSERT_EQ(b.recorded("it_0_lev_3_42", mainId), b.id("17"));
    ASSERT_EQ(b.recorded("18", mainId), b.id("17"));
    mb.setExprKey("(" + b.ea.anchorInfo.name + "[1,2,3,4,5,6,7,8])");
    for (const char* function : { "int_0_lev_4_5", "force_lev_3_1", "it_0_lev_3_40", "19",
                                  "it_0_lev_3_42", "18" }) {
        const std::string name(function);
        ASSERT_TRUE(b.ea.admissionMemory.functionKnownAtOrAbove(mb, gl::StrSpan(name), mainId));
    }

    const int32_t namedBefore = mb.lbMemory.namedValueIds.count();
    b.record("(in2[9,it_0_lev_3_43,int_0_lev_4_5])", mainId);
    ASSERT_FALSE(b.named("it_0_lev_3_43"));
    b.record("(in2[9,it_0_lev_3_44,force_lev_3_1])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_44"));
    b.record("(in2[9,it_0_lev_3_45,it_0_lev_3_40])", mainId);
    ASSERT_FALSE(b.named("it_0_lev_3_45"));
    b.record("(in2[9,it_0_lev_3_46,19])", mainId);
    ASSERT_FALSE(b.named("it_0_lev_3_46"));
    b.record("(in2[9,it_0_lev_3_47,18])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_47"));
    b.record("(in2[9,it_0_lev_3_48,it_0_lev_3_42])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_48"));
    ASSERT_EQ(mb.lbMemory.namedValueIds.count(), namedBefore + 3);
}

// Read values, test 4: a statement whose index is an ordinary witness records
// nothing when it becomes known; once an equality at `main` makes a fixed name
// the index's representative, the class rewrite commits the canonical form
// through `WatchProcessor::commitDerivedLocalRow`, and that row records the
// value.
TEST(request_gates, a_rewritten_read_value_is_recorded) {
    ValueGateBlock b("FTA");
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    b.ea.definitions.recordSingleValuedSlot("sequence", 4);
    b.ea.definitions.syncStaticImage();
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb,
        mb.nameMap.encode("in2"), 0, 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, "in2", 0);
    mb.isActive = true;
    mb.level = 0;

    b.deposit("(sequence[1,4,2,10,13])", mainId);
    b.deposit("(in2[it_0_lev_3_50,it_0_lev_3_51,13])", mainId);
    ASSERT_TRUE(b.known("(in2[it_0_lev_3_50,it_0_lev_3_51,13])", mainId));
    ASSERT_FALSE(b.named("it_0_lev_3_51"));

    b.deposit("(=[9,it_0_lev_3_50])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_3_50", mainId), b.id("9"));
    ASSERT_FALSE(b.known("(in2[9,it_0_lev_3_51,13])", mainId));
    ASSERT_FALSE(b.named("it_0_lev_3_51"));

    b.ea.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(b.known("(in2[9,it_0_lev_3_51,13])", mainId));
    ASSERT_TRUE(b.named("it_0_lev_3_51"));
}

// Named values, test 3: the inputs are compared by their class representative
// at `main`, the gate's own per-name test. An alias of a plain name qualifies,
// an alias of a witness does not, and a product of recursion qualifies.
TEST(request_gates, named_value_inputs_compare_by_representative) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;

    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", mainId), b.id("9"));
    b.record("(zzval[1,it_0_lev_2_1,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));

    b.deposit("(=[it_0_lev_3_5,it_0_lev_4_7])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_7", mainId), b.id("it_0_lev_3_5"));
    b.record("(zzval[1,it_0_lev_4_7,4,it_0_lev_3_30])", mainId);
    ASSERT_FALSE(b.named("it_0_lev_3_30"));

    b.mb.overallHashMemory.productsOfRecursionIds.mint(b.mb.nameMap.encode("it_0_lev_3_31"));
    b.record("(zzval[1,it_0_lev_3_31,4,it_0_lev_3_32])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_32"));
    ASSERT_EQ(b.mb.lbMemory.namedValueIds.count(), 2);
}

// Named values, test 4: after an equality at `main` merges the recorded
// witness with another witness whose name becomes the canonical one, the
// class rewrite commits the statement's canonical form through
// `WatchProcessor::commitDerivedLocalRow`, which records the new canonical
// output name; a binding spelled with either name does not count the value.
TEST(request_gates, a_rewritten_named_value_stays_named) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb,
        mb.nameMap.encode("zzval"), 0, 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, "zzval", 0);
    mb.isActive = true;
    mb.level = 0;

    b.deposit("(zzval[1,9,4,it_0_lev_4_41])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_4_41"));
    const gl::IntEncodedExpr byOld = b.premise("(in[it_0_lev_4_41,it_0_lev_3_11])", mainId);
    const gl::IntEncodedExpr byNew = b.premise("(in[it_0_lev_3_9,it_0_lev_3_11])", mainId);
    ASSERT_EQ(b.valueOf(byOld, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(byNew, 0), b.id("it_0_lev_3_9"));

    b.deposit("(=[it_0_lev_3_9,it_0_lev_4_41])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_41", mainId), b.id("it_0_lev_3_9"));
    ASSERT_FALSE(b.named("it_0_lev_3_9"));
    ASSERT_FALSE(b.known("(zzval[1,9,4,it_0_lev_3_9])", mainId));

    b.ea.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_9])", mainId));
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_TRUE(b.named("it_0_lev_4_41"));
    ASSERT_EQ(b.valueOf(byOld, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(byNew, 0), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.valueOf(byNew, 1), b.id("it_0_lev_3_11"));
}

// Named values, test 5: a statement mailed from an ancestor (the statement
// door's mail route, status 3) that becomes known at `main` as a row of the
// sender's knowledge names its value like a local one.
TEST(request_gates, a_mailed_named_value_is_recorded) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const int levels[1] = { 0 };
    b.ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(zzval[1,9,4,it_0_lev_3_9])"), b.mb,
        0, 3, levels, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_9])", mainId));
    ASSERT_FALSE(b.mb.intLocalEncodedStatementsSet.contains(
        gl::packStatementKey(b.id("(zzval[1,9,4,it_0_lev_3_9])"), mainId)));
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
}

// Named values, test 6: a row that `WatchProcessor::commitDerivedLocalRow`
// commits below `main` names nothing; the same row committed at `main` names
// its value.
TEST(request_gates, a_derived_row_names_its_value_only_at_main) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch = b.push(mainId, "branch_1");
    const int levels[1] = { 0 };
    b.ea.watchProcessor.commitDerivedLocalRow(b.mb, gl::StrSpan("(zzval[1,9,4,it_0_lev_3_9])"),
        branch, levels, 1);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_9])", branch));
    ASSERT_FALSE(b.named("it_0_lev_3_9"));
    b.ea.watchProcessor.commitDerivedLocalRow(b.mb, gl::StrSpan("(zzval[1,9,4,it_0_lev_3_9])"),
        mainId, levels, 1);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
}

// Named values, test 7: the per-name test every reader shares
// (`gl::unknownValueOf`, D-1040). No ordinary witness, a
// product of recursion and an alias of a plain name are no unknowns; an
// ordinary witness is its own value, an alias of a witness the witness, in
// both modes. A named witness, by its own name or through an alias whose
// representative it is, is still an unknown when the named values are not
// read (the recorder) and is none when they are not counted (the gate and the
// witness-cap counter).
TEST(request_gates, unknown_value_of_is_the_shared_per_name_test) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const auto unknownAs = [&](const char* name, gl::NamedValues mode) {
        const gl::NameId id = mb.nameMap.encode(name);
        const int32_t iteration = gl::argumentIterationOf(gl::StrSpan(name)).iteration;
        return gl::unknownValueOf(id, iteration, mainId, mb, mode);
    };
    const auto unknown = [&](const char* name) {
        const gl::NameId read = unknownAs(name, gl::NamedValues::NotRead);
        // Without named values both modes give one answer.
        if (mb.lbMemory.namedValueIds.empty())
            ASSERT_EQ(unknownAs(name, gl::NamedValues::NotCounted), read);
        return read;
    };
    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    b.deposit("(=[it_0_lev_3_5,it_0_lev_4_7])", mainId);
    mb.overallHashMemory.productsOfRecursionIds.mint(mb.nameMap.encode("it_0_lev_3_31"));
    ASSERT_EQ(unknown("9"), static_cast<gl::NameId>(0));
    ASSERT_EQ(unknown("int_0_lev_4_125"), static_cast<gl::NameId>(0));
    ASSERT_EQ(unknown("it_0_lev_3_31"), static_cast<gl::NameId>(0));
    ASSERT_EQ(unknown("it_0_lev_2_1"), static_cast<gl::NameId>(0));
    ASSERT_EQ(unknown("it_0_lev_3_9"), b.id("it_0_lev_3_9"));
    ASSERT_EQ(unknown("it_0_lev_4_7"), b.id("it_0_lev_3_5"));

    b.record("(zzval[1,9,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_EQ(unknownAs("it_0_lev_3_9", gl::NamedValues::NotRead), b.id("it_0_lev_3_9"));
    ASSERT_EQ(unknownAs("it_0_lev_3_9", gl::NamedValues::NotCounted), static_cast<gl::NameId>(0));
    const gl::IntEncodedExpr premise = b.premise("(in[it_0_lev_3_9,13])", mainId);
    ASSERT_EQ(b.valueOf(premise, 0), static_cast<gl::NameId>(0));

    // The named representative of an alias: the alias is an unknown only for
    // the recorder.
    b.record("(zzval[1,13,4,it_0_lev_3_5])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_5"));
    ASSERT_EQ(unknownAs("it_0_lev_4_7", gl::NamedValues::NotRead), b.id("it_0_lev_3_5"));
    ASSERT_EQ(unknownAs("it_0_lev_4_7", gl::NamedValues::NotCounted), static_cast<gl::NameId>(0));
    // A name that is no unknown stays none in both modes.
    ASSERT_EQ(unknownAs("it_0_lev_2_1", gl::NamedValues::NotCounted), static_cast<gl::NameId>(0));
}

// One count of unknowns for every reader of the cap
// (D-1040), test 1: the witness-cap counter
// (`AdmissionPolicy::countPatternOccurrences`) reads the classes at the scope
// of the tested expression. An alias of a plain name is no unknown; an alias
// of a witness is one; the counter counts occurrences, so one unknown twice,
// under one name or under two names of its class, counts twice; a name the
// block never minted counts; a name whose representative is a product of
// recursion does not. The count mints nothing.
TEST(request_gates, the_cap_counter_counts_unknown_occurrences) {
    ValueGateBlock b;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,it_0_lev_4_7])", mainId), 2);

    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    b.deposit("(=[it_0_lev_3_5,it_0_lev_4_7])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", mainId), b.id("9"));
    ASSERT_EQ(b.recorded("it_0_lev_4_7", mainId), b.id("it_0_lev_3_5"));
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_4_7,13])", mainId), 1);
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,it_0_lev_4_7])", mainId), 1);
    ASSERT_EQ(b.count("(in[it_0_lev_4_7,it_0_lev_4_7])", mainId), 2);
    ASSERT_EQ(b.count("(in[it_0_lev_4_7,it_0_lev_3_5])", mainId), 2);

    ASSERT_EQ(b.mb.nameMap.lookup(gl::StrSpan("it_0_lev_9_99")), static_cast<gl::NameId>(0));
    ASSERT_EQ(b.count("(in[it_0_lev_9_99,it_0_lev_2_1])", mainId), 1);
    ASSERT_EQ(b.mb.nameMap.lookup(gl::StrSpan("it_0_lev_9_99")), static_cast<gl::NameId>(0));

    b.mb.overallHashMemory.productsOfRecursionIds.mint(b.id("it_0_lev_3_5"));
    ASSERT_EQ(b.count("(in[it_0_lev_4_7,it_0_lev_3_5])", mainId), 0);
}

// Test 2: a named value is not counted by the witness-cap counter, by its own
// name and by another name of its class whose representative it is; an
// ordinary witness beside it still counts.
TEST(request_gates, the_cap_counter_does_not_count_a_named_value) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId), 2);

    b.deposit("(zzval[1,9,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,13])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId), 1);

    b.deposit("(=[it_0_lev_3_9,it_0_lev_4_41])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_41", mainId), b.id("it_0_lev_3_9"));
    ASSERT_FALSE(b.named("it_0_lev_4_41"));
    ASSERT_EQ(b.count("(in[it_0_lev_4_41,13])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_4_41,it_0_lev_4_43])", mainId), 1);
}

// Test 2b: a read value (D-1039) is not counted by
// the witness-cap counter either; an ordinary witness beside it still counts.
TEST(request_gates, the_cap_counter_does_not_count_a_read_value) {
    ValueGateBlock b("FTA");
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    b.ea.definitions.recordSingleValuedSlot("sequence", 4);
    b.ea.definitions.syncStaticImage();
    b.deposit("(sequence[1,4,2,10,13])", mainId);
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId), 2);

    b.deposit("(in2[9,it_0_lev_3_9,13])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,13])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_4_41])", mainId), 1);
}

// Test 3: scope. A class counts where it is visible: a class only at branch_1
// exempts its alias at branch_1, not at the sibling branch_2 nor at `main`;
// once the class is at `main` it exempts the alias at branch_2 below it. A
// named value is recorded at `main` only and exempts its name at every scope,
// also at a scope below `main` whose view was never initialized; a value of
// the same operator known only at a branch names nothing.
TEST(request_gates, the_cap_counter_reads_classes_and_named_values_where_visible) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch1 = b.push(mainId, "branch_1");
    const gl::NameId branch2 = b.push(mainId, "branch_2");
    b.deposit("(zzval[1,9,4,it_0_lev_3_40])", branch2);
    ASSERT_TRUE(b.known("(zzval[1,9,4,it_0_lev_3_40])", branch2));
    ASSERT_FALSE(b.named("it_0_lev_3_40"));
    ASSERT_EQ(b.count("(in[it_0_lev_3_40,13])", branch2), 1);

    b.deposit("(=[9,it_0_lev_2_1])", branch1);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch1), b.id("9"));
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", branch1), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", branch2), 1);
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", mainId), 1);

    b.deposit("(=[9,it_0_lev_2_1])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_2_1", branch2), b.id("9"));
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", mainId), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_2_1,13])", branch2), 0);

    b.deposit("(zzval[1,13,4,it_0_lev_3_9])", mainId);
    ASSERT_TRUE(b.named("it_0_lev_3_9"));
    const gl::NameId branch3 = b.push(branch2, "branch_3");
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,13])", branch3), 0);
    ASSERT_EQ(b.count("(in[it_0_lev_3_9,it_0_lev_3_40])", branch1), 1);
}

// Test 4, through the production door (`StatementMemory::addStatement`): a
// statement at `main` with four ordinary witness names was filtered by the
// cap of 2; once three of them are named values it has one unknown and is
// registered as a known statement. A statement with three unknowns beside one
// named value stays filtered.
TEST(request_gates, the_statement_door_counts_unknowns) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const std::string fourNames = "(zzfun[it_0_lev_3_9,it_0_lev_3_11,it_0_lev_3_13,it_0_lev_4_41])";
    b.deposit(fourNames, mainId);
    ASSERT_FALSE(b.known(fourNames, mainId));

    b.depositThreeNamedValues();
    ASSERT_EQ(b.count(fourNames, mainId), 1);
    b.deposit(fourNames, mainId);
    ASSERT_TRUE(b.known(fourNames, mainId));

    const std::string threeUnknowns = "(zzfun[it_0_lev_3_9,it_0_lev_4_43,it_0_lev_4_45,it_0_lev_4_47])";
    ASSERT_EQ(b.count(threeUnknowns, mainId), 3);
    b.deposit(threeUnknowns, mainId);
    ASSERT_FALSE(b.known(threeUnknowns, mainId));
}

// Test 5, the class rewrite's products (`EquivalenceProcessor::applyEquiClasses`,
// the product filter of `EqualityPropagation::stageReadSpellings`): the known
// row with three named values and one witness is rewritten under a new class
// of that witness at `main`; the canonical product holds four ordinary witness
// names, of which one is an unknown, and is committed as a known statement.
TEST(request_gates, the_class_rewrite_counts_unknowns_of_its_products) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    gl::Memory& mb = b.mb;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb,
        mb.nameMap.encode("zzfun"), 0, 0);
    gl::refreshUsedAsPremise(mb);
    gl::tests::admitEverySpellingOfCore(mb, "zzfun", 0);
    mb.isActive = true;
    mb.level = 0;

    b.depositThreeNamedValues();
    const std::string row = "(zzfun[it_0_lev_3_9,it_0_lev_3_11,it_0_lev_3_13,it_0_lev_4_50])";
    b.deposit(row, mainId);
    ASSERT_TRUE(b.known(row, mainId));

    b.deposit("(=[it_0_lev_3_7,it_0_lev_4_50])", mainId);
    ASSERT_EQ(b.recorded("it_0_lev_4_50", mainId), b.id("it_0_lev_3_7"));
    const std::string product = "(zzfun[it_0_lev_3_9,it_0_lev_3_11,it_0_lev_3_13,it_0_lev_3_7])";
    ASSERT_FALSE(b.known(product, mainId));
    ASSERT_EQ(b.count(product, mainId), 1);

    b.ea.equivalenceProcessor.applyEquiClasses(mb);
    ASSERT_TRUE(b.known(product, mainId));
}

// Test 6, the admission (`AdmissionMemory::isAdmitted`, a probe without
// caller metrics, so the admission counts the constituent itself at its
// comparison scope): a constituent with four ordinary witness names exceeds
// the cap of 2 until three of them are named values; then it has one unknown
// and the demand at `main` admits it.
TEST(request_gates, the_admission_counts_unknowns_of_its_constituent) {
    ValueGateBlock b("FTA");
    b.addCompoundOperators();
    gl::Memory& mb = b.mb;
    const std::string marked = "(zzfun[it_0_lev_3_9,it_0_lev_3_11,marker,it_0_lev_3_13])";
    const std::string constituent = "(zzfun[it_0_lev_3_9,it_0_lev_3_11,it_0_lev_4_41,it_0_lev_3_13])";
    const std::string witness = "it_0_lev_4_41";
    const int64_t markedKey = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, marked,
        std::string("main"));
    gl::AdmissionMapValue demand;
    demand.key = { mb.valueInterner.encode(std::string("(in3[a,b,c,4])")) };
    demand.standardMaxAdmissionDepth = 30;
    demand.standardMaxSecondaryNumber = 1;
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, markedKey, demand, mb.valueInterner,
        gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1));
    const auto admitted = [&]() {
        return b.ea.admissionMemory.isAdmittedIncludingAncestors(mb, gl::StrSpan(constituent),
            gl::StrSpan(witness), gl::StrSpan(marked), gl::StrSpan("main", 4), nullptr, false);
    };

    ASSERT_EQ(b.count(constituent, gl::NameMap::MAIN_ID), 4);
    ASSERT_FALSE(admitted());
    b.depositThreeNamedValues();
    ASSERT_EQ(b.count(constituent, gl::NameMap::MAIN_ID), 1);
    ASSERT_TRUE(admitted());
}
