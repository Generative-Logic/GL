/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// The join engine's Phase 2: the block rows, the seed tables, reading a rule
// record, the shared firing gates and record half of the evaluator, and the
// check that the join fires, on a test block, the records the hash request
// search fires there.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "join_mode_guard.hpp"
#include "prover_fixture.hpp"
#include "premise_pattern_fixture.hpp"

#include "../inference/join_firing.hpp"
#include "../inference/join_rules.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../inference/burst_stop_line.hpp"
#include "../infra/join_mode.hpp"
#include "../logical_block/demand_built_rules.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "bracket_lemma_registry_fixture.hpp"
#include "../memory_infra/steward.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    // Register one statement at main as the deposit door would for what the
    // join reads: the statement registry, the known statements and the
    // chosen lists.
    gl::IntEncodedExpr addRow(gl::Memory& m, const char* text, bool local, bool fresh, bool mail,
                              int32_t maxIteration = -1) {
        gl::IntEncodedExpr e = gl::encodeExpression(sp(text), sp("main"), m.nameMap);
        e.maxIteration = maxIteration;
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                    gl::StatementFlags{ true, false });
        if (local) m.intLocalEncodedStatements.push_back(e);
        if (fresh) m.intLocalEncodedStatementsDelta.push_back(e);
        if (mail) m.intExternalStatements.push_back(e);
        return e;
    }

    // Install one implication, given by its premise chain, head and fixed
    // names (its u_ arguments without the prefix), into the block's
    // all-rules memory with the local and the new-local memory as further
    // targets, as the local door does.
    void installLocal(gl::tests::ProverFixture& ea, const std::string& impl,
                      const std::vector<std::string>& chain, const std::string& head,
                      const std::vector<std::string>& fixed) {
        gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t chainRunN = static_cast<int32_t>(chain.size());
        for (int32_t i = 0; i < chainRunN; ++i) chainRun[i] = gl::StrSpan(chain[static_cast<std::size_t>(i)]);
        gl::StrSpan fixedRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t fixedRunN = static_cast<int32_t>(fixed.size());
        for (int32_t i = 0; i < fixedRunN; ++i) fixedRun[i] = gl::StrSpan(fixed[static_cast<std::size_t>(i)]);
        const int lv[1] = { 0 };
        ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, gl::StrSpan(head), fixedRun, fixedRunN,
            ea.body,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal,
            lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11), true,
            gl::StrSpan(impl), sp("main"), gl::RuleIndexOp{},
            false, false);
    }

    // Install one implication from its text, decomposed as the door does.
    void installLocal(gl::tests::ProverFixture& ea, const std::string& impl) {
        gl::ScratchArena& kvArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope kvScope(kvArena);
        gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t chainRunN = 0;
        gl::StrSpan headSpan;
        gl::StrSpan remKeyRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        int32_t remKeyRunN = 0;
        ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(impl), kvArena,
            chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
        const int lv[1] = { 0 };
        ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
            ea.body,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal,
            lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11), true,
            gl::StrSpan(impl), sp("main"), gl::RuleIndexOp{},
            false, false);
    }

    using gl::tests::JoinModeOn;

    // The records of a sealed page set as "kind text@scope" strings.
    std::set<std::string> recordKeys(gl::SealedPageSet& pages) {
        std::set<std::string> keys;
        pages.forEachRecord<gl::FiringRecord>([&keys](const gl::FiringRecord& r) {
            const gl::StrSpan text(r.rplExpr2);
            const gl::StrSpan scope(r.validityName);
            const char* kind = r.isOrdis2Demand ? "D " : (r.isMarker ? "M " : "H ");
            keys.insert(std::string(kind) + std::string(text.ptr, static_cast<std::size_t>(text.len))
                + "@" + std::string(scope.ptr, static_cast<std::size_t>(scope.len)));
        });
        return keys;
    }

    // The index of the block row whose source is a statement index.
    int32_t rowOfSource(const gl::JoinBlockRows& rows, int32_t source) {
        for (int32_t r = 0; r < rows.count; ++r)
            if (rows.rows[r].source == source) return r;
        return -1;
    }

    // The incubators' setting of the join (two variables may take one value,
    // `x = x` by reflexivity, canonical rows, no request limits), for a test
    // of that setting on a block of a batch whose fixture loads the
    // restricted setting.
    void incubatorJoinSetting(gl::tests::ProverFixture& ea) {
        ea.parameters.join_distinct_binding = false;
        ea.parameters.join_reflexivity = true;
        ea.parameters.join_canonical_rows = true;
        ea.parameters.join_request_limits = false;
    }

} // namespace

// The block rows are the known used statements within the iteration cap,
// sorted, with the lists each statement is in; a seed table copies the rows
// of its lists in order, each pointing at its block row.
TEST(join_firing, rows_and_seed_tables) {
    gl::tests::ProverFixture ea("Peano");
    incubatorJoinSetting(ea);
    gl::Memory& m = ea.body;
    using J = gl::JoinFiring;
    addRow(m, "(in2[b,a,c])", true, false, false);                       // statement 0
    addRow(m, "(in2[a,b,c])", true, true, false);                        // statement 1
    addRow(m, "(in2[x,y,z])", false, false, true);                       // statement 2
    m.intEncodedStatements.push_back(
        gl::encodeExpression(sp("(in2[u,v,w])"), sp("main"), m.nameMap));  // statement 3, not known
    addRow(m, "(in2[p,q,r])", true, false, false,
           ea.parameters.maxIterationNumberVariable + 1);                // statement 4, over the cap
    addRow(m, "(p[a,b])", true, false, false);                           // statement 5, unused core
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(m.nameMap.lookup(sp("in2")), 0));

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const J join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinBlockRows rows;
    join.buildRows(m, genArena, rows);
    ASSERT_EQ(rows.count, 3);
    for (int32_t r = 1; r < rows.count; ++r)
        ASSERT_TRUE(gl::JoinRowTable::rowLess(rows.rows[r - 1], rows.rows[r]));
    ASSERT_EQ(rowOfSource(rows, 3), -1);
    ASSERT_EQ(rowOfSource(rows, 4), -1);
    ASSERT_EQ(rowOfSource(rows, 5), -1);
    ASSERT_EQ(rows.flags[rowOfSource(rows, 0)], J::kRowLocal);
    ASSERT_EQ(rows.flags[rowOfSource(rows, 1)], J::kRowLocal | J::kRowNewLocal);
    ASSERT_EQ(rows.flags[rowOfSource(rows, 2)], J::kRowMail);
    const int32_t first = rowOfSource(rows, 1);
    ASSERT_EQ(rows.rows[first].arg[0], m.intEncodedStatements[1].argFullId[0]);

    int32_t count = 0;
    const gl::JoinRow* local = J::seedRows(rows, J::kRowLocal, genArena, count);
    ASSERT_EQ(count, 2);
    ASSERT_TRUE(local[0].source < local[1].source);
    ASSERT_TRUE(gl::JoinRowTable::sameContent(local[0], rows.rows[local[0].source]));
    const gl::JoinRow* fresh = J::seedRows(rows, J::kRowNewLocal | J::kRowMail, genArena, count);
    ASSERT_EQ(count, 2);
    ASSERT_TRUE(fresh != nullptr);
    ASSERT_TRUE(J::seedRows(rows, 0x40, genArena, count) == nullptr);
    ASSERT_EQ(count, 0);
    genArena.popTo(mark);
}

// The join reads `x = x` by reflexivity: a stored row of that shape (the
// witness of a `!(=[x,x])`, D-866) is no join row,
// while an equality of two names and a negated equality are.
TEST(join_firing, rows_leave_out_a_reflexive_equality) {
    gl::tests::ProverFixture ea("Peano");
    incubatorJoinSetting(ea);
    gl::Memory& m = ea.body;
    addRow(m, "(=[a,a])", false, false, false);                          // statement 0
    addRow(m, "(=[a,b])", true, false, false);                           // statement 1
    addRow(m, "!(=[a,a])", true, false, false);                          // statement 2

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinBlockRows rows;
    join.buildRows(m, genArena, rows);
    ASSERT_EQ(rows.count, 2);
    ASSERT_EQ(rowOfSource(rows, 0), -1);
    ASSERT_TRUE(rowOfSource(rows, 1) >= 0);
    ASSERT_TRUE(rowOfSource(rows, 2) >= 0);
    genArena.popTo(mark);
}

// A block's own record is read as it is; a theorem store's record is read in
// the block's names, and a record whose predicate the block does not hold
// cannot match.
TEST(join_firing, read_rule_translates_store_names) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::ProverFixture storeFixture("Peano");
    gl::NameMap& blockNames = ea.body.nameMap;
    gl::NameMap& storeNames = storeFixture.body.nameMap;
    const gl::NameId storeP = storeNames.encode(sp("zzjoinp"));
    const gl::NameId storeQ = storeNames.encode(sp("zzjoinq"));
    const gl::NameId storeK = storeNames.encode(sp("zzjoink"));
    blockNames.encode(sp("zzjoinfiller"));
    const gl::NameId blockP = blockNames.encode(sp("zzjoinp"));
    const gl::NameId blockK = blockNames.encode(sp("zzjoink"));
    ASSERT_TRUE(blockP != storeP || blockK != storeK);

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    gl::JoinAtom atom{};
    atom.nameId = storeP;
    atom.arity = 2;
    atom.variable[0] = 0;
    atom.variable[1] = -1;
    atom.fixedId[1] = storeK;
    const char blob[3] = { 'x', 'y', 'z' };
    const int32_t known = store.append(&atom, 1, 1, blob, 3, 1, gl::NameMap::MAIN_ID,
                                       gl::JoinRuleStore::kPoolAll, 1);
    atom.nameId = storeQ;
    const int32_t unknown = store.append(&atom, 1, 1, blob, 3, 2, gl::NameMap::MAIN_ID,
                                         gl::JoinRuleStore::kPoolAll, 2);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::JoinRuleView view;
    ASSERT_TRUE(gl::JoinFiring::readRule(store, store.rules[known], ea.body, nullptr,
                                         ea.body.ruleInterner, genArena, view));
    ASSERT_EQ(view.premises[0].nameId, storeP);
    ASSERT_FALSE(view.fromStore);
    ASSERT_EQ(view.dataLength, 3);
    ASSERT_TRUE(std::memcmp(view.data, blob, 3) == 0);

    ASSERT_TRUE(gl::JoinFiring::readRule(store, store.rules[known], ea.body, &storeNames,
                                         storeFixture.body.ruleInterner, genArena, view));
    ASSERT_TRUE(view.fromStore);
    ASSERT_EQ(view.premises[0].nameId, blockP);
    ASSERT_EQ(view.premises[0].fixedId[1], blockK);
    ASSERT_EQ(view.premises[0].variable[0], 0);
    ASSERT_FALSE(gl::JoinFiring::readRule(store, store.rules[unknown], ea.body, &storeNames,
                                          storeFixture.body.ruleInterner, genArena, view));
    genArena.popTo(mark);
}

// The firing gates of a premise set: the consensus scope, the stamp one past
// the largest iteration, and no firing under a closed scope; the sealed
// premises follow the origin order and cite a repeated premise twice.
TEST(join_firing, firing_premises_gates_and_sealing) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[b,a,c])", true, true, false, 3);
    const gl::IntEncodedExpr e2 = addRow(m, "(in2[a,b,c])", true, true, false, 1);
    const gl::IntEncodedExpr* premises[3] = { &e1, &e2, &e1 };

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::FiringPremises fp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 3, genArena, fp));
    ASSERT_EQ(fp.count, 3);
    ASSERT_EQ(fp.consensusValidityId, gl::NameMap::MAIN_ID);
    ASSERT_EQ(fp.iteration, 4);
    ASSERT_TRUE(fp.pure);
    ASSERT_FALSE(fp.premisesSealed);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    gl::HashRuleEvaluator::sealFiringPremises(m, fp, pages);
    ASSERT_TRUE(fp.premisesSealed);
    ASSERT_EQ(fp.sealedCount, 3);
    const gl::StrSpan s0(fp.sealed[0].original);
    const gl::StrSpan s1(fp.sealed[1].original);
    const gl::StrSpan s2(fp.sealed[2].original);
    ASSERT_TRUE(gl::equalSpans(s0, sp("(in2[a,b,c])")));
    ASSERT_TRUE(gl::equalSpans(s1, sp("(in2[b,a,c])")));
    ASSERT_TRUE(gl::equalSpans(s2, sp("(in2[b,a,c])")));
    genArena.popTo(mark);

    // A closed consensus scope fires nothing and allocates nothing.
    m.intValidityNamesToFilter.mint(gl::NameMap::MAIN_ID);
    const gl::ArenaOffset before = genArena.cursor();
    gl::FiringPremises closed;
    ASSERT_FALSE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 2, genArena, closed));
    ASSERT_EQ(genArena.cursor(), before);
    pages.seal();
    pages.freePages();
}

// A premise that holds by reflexivity stands as the equality of its name at
// main without a statement: it adds no iteration, no level and no scope, and
// its sealed text is the equality of the name with itself
// (D-864).
TEST(join_firing, a_reflexive_premise_is_sealed_as_the_equality_of_its_name) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[b,a,c])", true, true, false, 3);
    const gl::NameId equality = m.nameMap.encode(sp("="));
    const gl::NameId value = m.nameMap.lookup(sp("a"));
    ASSERT_TRUE(value != 0);
    gl::IntEncodedExpr reflexive;
    gl::JoinFiring::reflexivePremise(equality, value, reflexive);
    ASSERT_EQ(reflexive.nameId, equality);
    ASSERT_EQ(reflexive.originalId, 0);
    ASSERT_EQ(reflexive.validityId, gl::NameMap::MAIN_ID);
    ASSERT_EQ(reflexive.arity, 2);
    ASSERT_EQ(reflexive.negation, 0);
    ASSERT_EQ(reflexive.maxIteration, -1);
    ASSERT_EQ(reflexive.argFullId[0], value);
    ASSERT_EQ(reflexive.argFullId[1], value);
    const gl::IntEncodedExpr* premises[2] = { &e1, &reflexive };

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::FiringPremises fp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 2, genArena, fp));
    ASSERT_EQ(fp.consensusValidityId, gl::NameMap::MAIN_ID);
    ASSERT_EQ(fp.iteration, 4);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    gl::HashRuleEvaluator::sealFiringPremises(m, fp, pages);
    ASSERT_EQ(fp.sealedCount, 2);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp.sealed[0].original), sp("(=[a,a])")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp.sealed[0].validityName), sp("main")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp.sealed[1].original), sp("(in2[b,a,c])")));
    ASSERT_EQ(m.nameMap.lookup(sp("(=[a,a])")), 0);
    genArena.popTo(mark);
    pages.seal();
    pages.freePages();
}

// A rule whose equality premise takes one name on both sides fires without a
// statement of that equality, and its record cites the equality at main.
TEST(join_firing, an_equality_premise_holds_by_reflexivity_in_the_join) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                 { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
    addRow(m, "(in3[d,e,e,4])", true, true, false);
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    gl::tests::admitEveryStatementShape(m);
    ASSERT_EQ(m.nameMap.lookup(sp("(=[e,e])")), 0);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();
    const std::set<std::string> keys = recordKeys(pages);
    ASSERT_TRUE(keys.count("H (=[d,e])@main") == 1);
    // b and c are different names: no reflexivity, no head.
    ASSERT_TRUE(keys.count("H (=[a,c])@main") == 0);
    bool citesReflexivity = false;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(=[d,e])"))) return;
        for (int32_t i = 0; i < static_cast<int32_t>(r.originDeps.size()); ++i)
            citesReflexivity = citesReflexivity
                || (gl::equalSpans(gl::StrSpan(r.originDeps[i].original), sp("(=[e,e])"))
                    && gl::equalSpans(gl::StrSpan(r.originDeps[i].validityName), sp("main")));
    });
    ASSERT_TRUE(citesReflexivity);
    pages.freePages();
}

// The record half of a firing writes the head instantiated through the
// variables' names, at the consensus scope, with its origin and stamp.
TEST(join_firing, fire_rule_record_writes_the_head) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", true, true, false, 2);
    const gl::IntEncodedExpr* premises[1] = { &e1 };
    const int32_t valueId = m.ruleInterner.encode(sp("(=[1,2])"));
    const int32_t ruleId = m.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_c])(=[1,2]))"));

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    int32_t blobLength = 0;
    const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView lmv(blob, blobLength);
    gl::FiringPremises fp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp));
    gl::StrReplacement pairs[2];
    pairs[0].key = sp("1");
    pairs[0].value = sp("a");
    pairs[1].key = sp("2");
    pairs[1].value = sp("b");

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages);
    pages.seal();
    int32_t heads = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        ASSERT_FALSE(r.isMarker);
        ASSERT_FALSE(r.isOrdis2Demand);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(=[a,b])")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.validityName), sp("main")));
        ASSERT_EQ(r.iteration, 3);
        ASSERT_EQ(r.originDeps.size(), 2);
        ++heads;
    });
    ASSERT_EQ(heads, 1);
    pages.freePages();
    genArena.popTo(mark);
}

// In an incubator block that disintegrates, a firing without a local premise
// does not disintegrate its head (D-29), unless the rule is one of the
// block's own.
TEST(join_firing, a_local_rule_disintegrates_its_head_without_a_local_premise) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ea.parameters.incubator_mode);
    ASSERT_FALSE(ea.parameters.ban_disintegration);
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    m.setExprKey("(in2[a,b,c])");
    // A row that is not one of the block's local statements.
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", false, false, true, 2);
    const gl::IntEncodedExpr* premises[1] = { &e1 };
    const int32_t valueId = m.ruleInterner.encode(sp("(=[1,2])"));
    const int32_t ruleId = m.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_c])(=[1,2]))"));

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    int32_t blobLength = 0;
    const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView lmv(blob, blobLength);
    gl::StrReplacement pairs[2];
    pairs[0].key = sp("1");
    pairs[0].value = sp("a");
    pairs[1].key = sp("2");
    pairs[1].value = sp("b");

    for (const bool localRule : { false, true }) {
        gl::FiringPremises fp;
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp));
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages, localRule);
        pages.seal();
        int32_t heads = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(=[a,b])")));
            ASSERT_EQ(r.doNotDisintegrate, !localRule);
            ++heads;
        });
        ASSERT_EQ(heads, 1);
        pages.freePages();
    }
    genArena.popTo(mark);
}

namespace {

    // A positive head template of one of the fixture's compiled numbered
    // existences: its first two arguments the variables 1 and 2, any further
    // argument a fixed name. Empty when the fixture compiles no such
    // existence.
    std::string existenceHeadTemplate(gl::tests::ProverFixture& ea) {
        for (const auto& entry : ea.definitions.entries()) {
            const std::string& name = entry.first;
            if (entry.second.category != "existence" || name.rfind("existence", 0) != 0) continue;
            const std::string& signature = entry.second.signature;
            const std::size_t open = signature.find('[');
            if (open == std::string::npos) continue;
            const std::size_t close = signature.find(']', open);
            if (close == std::string::npos || close == open + 1) continue;
            const int arity = 1 + static_cast<int>(std::count(signature.begin() + static_cast<std::ptrdiff_t>(open),
                signature.begin() + static_cast<std::ptrdiff_t>(close), ','));
            if (arity < 2) continue;
            std::string head = "(" + name + "[1,2";
            for (int i = 2; i < arity; ++i) head += ",f" + std::to_string(i);
            return head + "])";
        }
        return std::string();
    }

    // A negated head template of one of the fixture's compiled implications:
    // its first two arguments the variables 1 and 2, any further argument a
    // fixed name. Empty when the fixture compiles no such implication.
    std::string negatedImplicationHeadTemplate(gl::tests::ProverFixture& ea) {
        for (const auto& entry : ea.definitions.entries()) {
            const std::string& name = entry.first;
            if (entry.second.category != "implication") continue;
            const std::string& signature = entry.second.signature;
            const std::size_t open = signature.find('[');
            if (open == std::string::npos) continue;
            const std::size_t close = signature.find(']', open);
            if (close == std::string::npos || close == open + 1) continue;
            const int arity = 1 + static_cast<int>(std::count(signature.begin() + static_cast<std::ptrdiff_t>(open),
                signature.begin() + static_cast<std::ptrdiff_t>(close), ','));
            if (arity < 2) continue;
            std::string head = "!(" + name + "[1,2";
            for (int i = 2; i < arity; ++i) head += ",f" + std::to_string(i);
            return head + "])";
        }
        return std::string();
    }

    // One firing of a rule with the premise `(in2[1,2,u_c])` and the head
    // template @p headTemplate on the mail row `(in2[a,b,c])` of the
    // fixture's block, recorded and then applied: whether the record carries
    // the forced existence and whether the head's signal in the internal
    // mail is forced. The block's internal mail is cleared afterwards.
    struct ForcedFiring {
        int32_t records = 0;
        bool forceExistence = false;
        bool doNotDisintegrate = false;
        bool forcedSignal = false;
    };
    ForcedFiring fireAndApply(gl::tests::ProverFixture& ea, const gl::IntEncodedExpr& row,
                              const std::string& headTemplate, const std::string& head, bool localRule) {
        gl::Memory& m = ea.body;
        const gl::IntEncodedExpr* premises[1] = { &row };
        const int32_t valueId = m.ruleInterner.encode(gl::StrSpan(headTemplate));
        const std::string ruleText = "(>[1,2](in2[1,2,u_c])" + headTemplate + ")";
        const int32_t ruleId = m.ruleInterner.encode(gl::StrSpan(ruleText));
        gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = genArena.cursor();
        int32_t blobLength = 0;
        const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
            ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
            false, true, false, false, blobLength);
        const gl::LmvBlobView lmv(blob, blobLength);
        gl::StrReplacement pairs[2];
        pairs[0].key = sp("1");
        pairs[0].value = sp("a");
        pairs[1].key = sp("2");
        pairs[1].value = sp("b");
        gl::FiringPremises fp;
        ForcedFiring out;
        if (!ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp)) {
            genArena.popTo(mark);
            return out;
        }
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages, localRule);
        pages.seal();
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            ++out.records;
            out.forceExistence = r.forceExistence;
            out.doNotDisintegrate = r.doNotDisintegrate;
        });
        gl::SealedPageSet* parts[1] = { &pages };
        ea.ruleEvaluator.applyFiringRecords(m, parts, 1);
        bool dnd = false;
        bool aod = false;
        int32_t iteration = -1;
        bool rh = false;
        bool orSource = false;
        int32_t depth = -1;
        const gl::NameId headId = m.nameMap.lookup(gl::StrSpan(head));
        if (headId != 0)
            m.sameIterationInternalMail.getDisintegrationSignal(gl::packInt32Pair(headId, gl::NameMap::MAIN_ID),
                dnd, aod, iteration, &rh, &orSource, &depth, &out.forcedSignal);
        m.sameIterationInternalMail.clear();
        pages.freePages();
        genArena.popTo(mark);
        return out;
    }

} // namespace

// In an incubator batch that disintegrates, a block primed for contradiction
// opens a positive existence its own rule fired: the record carries the
// forced existence, the head disintegrates, and after the drain its signal in
// the internal mail is forced
// (D-917).
TEST(join_firing, a_primed_blocks_own_rule_forces_its_existence_head) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ea.parameters.incubator_mode);
    ASSERT_FALSE(ea.parameters.ban_disintegration);
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    m.setExprKey("__contradiction__(in2[a,b,c])");
    m.primedForContradiction = true;
    const std::string headTemplate = existenceHeadTemplate(ea);
    ASSERT_FALSE(headTemplate.empty());
    std::string head = headTemplate;
    head.replace(head.find("[1,2"), 4, "[a,b");
    // A row that is not one of the block's local statements.
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", false, false, true, 2);
    const ForcedFiring fired = fireAndApply(ea, e1, headTemplate, head, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_TRUE(fired.forceExistence);
    ASSERT_FALSE(fired.doNotDisintegrate);
    ASSERT_TRUE(fired.forcedSignal);
}

// The forced existence needs all of its conditions: a block that is not
// primed for contradiction, a rule that is not the block's own, a head that
// is no existence and a batch that is no incubator force nothing
// (D-917).
TEST(join_firing, an_existence_head_is_forced_only_in_a_primed_blocks_own_incubator_firing) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ea.parameters.incubator_mode);
    ASSERT_FALSE(ea.parameters.ban_disintegration);
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    m.setExprKey("__contradiction__(in2[a,b,c])");
    const std::string headTemplate = existenceHeadTemplate(ea);
    ASSERT_FALSE(headTemplate.empty());
    std::string head = headTemplate;
    head.replace(head.find("[1,2"), 4, "[a,b");
    const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", false, false, true, 2);

    // Not primed for contradiction.
    m.primedForContradiction = false;
    ForcedFiring fired = fireAndApply(ea, e1, headTemplate, head, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // Not the block's own rule.
    m.primedForContradiction = true;
    fired = fireAndApply(ea, e1, headTemplate, head, false);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // A head that is no existence.
    fired = fireAndApply(ea, e1, "(=[1,2])", "(=[a,b])", true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // A batch that is no incubator.
    ea.parameters.incubator_mode = false;
    fired = fireAndApply(ea, e1, headTemplate, head, true);
    ea.parameters.incubator_mode = true;
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);
}

// In an incubator batch whose disintegration is banned, a block primed for
// contradiction still forces a negated compiled implication fired by its own
// rule (D-946), while positive
// existences stay unforced (D-917) and anchor blocks, non-primed blocks,
// mailed rules, positive implications, and non-incubator batches force nothing.
TEST(join_firing, a_primed_blocks_own_rule_forces_its_negated_implication_head_even_when_banned) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ea.parameters.incubator_mode);
    ea.parameters.ban_disintegration = true;
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    m.setExprKey("__contradiction__!(prime[a,b])");
    m.primedForContradiction = true;

    const std::string negImpTemplate = negatedImplicationHeadTemplate(ea);
    ASSERT_FALSE(negImpTemplate.empty());
    std::string negImpHead = negImpTemplate;
    negImpHead.replace(negImpHead.find("[1,2"), 4, "[a,b");

    const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", false, false, true, 2);
    ForcedFiring fired = fireAndApply(ea, e1, negImpTemplate, negImpHead, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_TRUE(fired.forceExistence);
    ASSERT_FALSE(fired.doNotDisintegrate);
    ASSERT_TRUE(fired.forcedSignal);

    // Positive existence stays unforced when ban_disintegration is true (D-917).
    const std::string exTemplate = existenceHeadTemplate(ea);
    ASSERT_FALSE(exTemplate.empty());
    std::string exHead = exTemplate;
    exHead.replace(exHead.find("[1,2"), 4, "[a,b");
    fired = fireAndApply(ea, e1, exTemplate, exHead, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // Not primed for contradiction.
    m.primedForContradiction = false;
    fired = fireAndApply(ea, e1, negImpTemplate, negImpHead, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);
    m.primedForContradiction = true;

    // Not the block's own rule.
    fired = fireAndApply(ea, e1, negImpTemplate, negImpHead, false);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // Positive implication head.
    const std::string posImpTemplate = negImpTemplate.substr(1);
    const std::string posImpHead = negImpHead.substr(1);
    fired = fireAndApply(ea, e1, posImpTemplate, posImpHead, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);

    // Anchor block.
    m.setExprKey("(" + ea.anchorInfo.name + "[1,2])");
    fired = fireAndApply(ea, e1, negImpTemplate, negImpHead, true);
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);
    m.setExprKey("__contradiction__!(prime[a,b])");

    // Not an incubator batch.
    ea.parameters.incubator_mode = false;
    fired = fireAndApply(ea, e1, negImpTemplate, negImpHead, true);
    ea.parameters.incubator_mode = true;
    ASSERT_EQ(fired.records, 1);
    ASSERT_FALSE(fired.forceExistence);
    ASSERT_FALSE(fired.forcedSignal);
}

// A block's own rule stays its own whatever batch of the burst fires the
// binding: on a new local row the binding fires in the batch of all rules,
// and a block primed for contradiction still forces the existence head. A
// rule the block received by mail fires on the same row and forces nothing
// (D-917).
TEST(join_firing, an_own_rule_forces_its_existence_whatever_pool_fires_the_binding) {
    for (const bool own : { true, false }) {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ASSERT_TRUE(ea.parameters.incubator_mode);
        ASSERT_FALSE(ea.parameters.ban_disintegration);
        JoinModeOn joinOn;
        gl::Memory& m = ea.body;
        m.setExprKey("__contradiction__(in2[a,b,c])");
        m.primedForContradiction = true;
        const std::string headTemplate = existenceHeadTemplate(ea);
        ASSERT_FALSE(headTemplate.empty());
        // A new local row: the batch of all rules is the first whose novelty
        // condition the binding meets.
        const gl::IntEncodedExpr fresh = addRow(m, "(in2[a,b,c])", true, true, false, 2);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(fresh.nameId, 0));
        const gl::IntEncodedExpr premise = gl::encodeExpression(sp("(in2[1,2,u_c])"), sp("main"), m.nameMap);
        const int32_t head = m.ruleInterner.encode(gl::StrSpan(headTemplate));
        const std::string source = "(>[1,2](in2[1,2,u_c])" + headTemplate + ")";
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(source));
        using Store = gl::JoinRuleStore;
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        gl::appendJoinRule(m.joinRules, &premise, 1, head, false, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication, false, true,
            false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
            own ? (Store::kPoolAll | Store::kPoolLocal | Store::kPoolNewLocal)
                : (Store::kPoolAll | Store::kPoolMailed),
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        int32_t heads = 0;
        bool forced = false;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker || r.isOrdis2Demand) return;
            ++heads;
            forced = r.forceExistence;
        });
        pages.freePages();
        ASSERT_EQ(heads, 1);
        ASSERT_EQ(forced, own);
    }
}

// An open equality goal whose two sides one class holds reads the scope of
// that class and the levels of the pair; a goal no class settles reads 0.
TEST(join_firing, class_scope_of_equality_goal_reads_the_class_that_holds_both_sides) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    // One class at main: {a, b, c}, every pair at level 2.
    gl::EquivalenceClass cls;
    const std::set<std::string> members = { "a", "b", "c" };
    cls.setMembersFromNames(members, m.nameMap);
    for (const auto x : cls.memberIds)
        for (const auto y : cls.memberIds)
            if (x < y) cls.intEqualityLevelsMap[gl::packEqPairKey(x, y)] = { 2 };
    m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    ASSERT_TRUE(m.equivalenceClassesMap.lookup(gl::NameMap::MAIN_ID) != 0);
    const gl::NameId scope = m.nameMap.encodePush(gl::NameMap::MAIN_ID,
        sp("(q[a])_subproof_(implication1[a])"));
    ASSERT_EQ(m.nameMap.ancLen(scope), 2);
    ASSERT_EQ(m.nameMap.ancAt(scope, 0), gl::NameMap::MAIN_ID);
    ASSERT_EQ(m.nameMap.ancAt(scope, 1), scope);
    const gl::NameId goal = m.nameMap.encode(sp("(=[a,b])"));
    (void)m.nameMap.encode(sp("d"));
    const gl::NameId otherGoal = m.nameMap.encode(sp("(=[a,d])"));
    const gl::NameId sameName = m.nameMap.encode(sp("(=[a,a])"));
    const gl::NameId negated = m.nameMap.encode(sp("!(=[a,b])"));
    const gl::NameId membership = m.nameMap.encode(sp("(in[a,b])"));

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = arena.cursor();
    int pair[64];
    int32_t pairN = 0;
    // The class at main holds a and b: a goal below main closes from main.
    ASSERT_EQ(ea.goalProcessor.classScopeOfEqualityGoal(m, gl::StatementKey{ goal, scope }, arena, pair, pairN),
        gl::NameMap::MAIN_ID);
    ASSERT_EQ(pairN, 1);
    ASSERT_EQ(pair[0], 2);
    // No class holds d; x = x, a negated equality and another predicate have no class to close from.
    for (const gl::NameId other : { otherGoal, sameName, negated, membership }) {
        pairN = 7;
        ASSERT_EQ(ea.goalProcessor.classScopeOfEqualityGoal(m, gl::StatementKey{ other, scope }, arena, pair, pairN),
            static_cast<gl::NameId>(0));
        ASSERT_EQ(pairN, 0);
    }
    arena.popTo(mark);
}

// The join fires, on a test block where every statement is new, every record
// the hash request search fires there (every rule of the all-rules memory
// over all statements): (=[a,b]) and (=[a,c]). It finds more, since two
// variables may take one name: (=[d,e]).
TEST(join_firing, every_hash_firing_is_a_join_firing) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                 { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    addRow(m, "(=[b,c])", true, true, false);
    addRow(m, "(in3[d,e,e,4])", true, true, false);
    addRow(m, "(=[e,e])", true, true, false);
    addRow(m, "(in3[f,g,h,5])", true, true, false);
    gl::tests::admitEveryStatementShape(m);

    gl::SealedPageSet joinPages;
    joinPages.bind(&gl::staticMemory());
    std::atomic<int64_t> joinLine{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, joinPages, joinLine);
    gl::genScratchArenas().forSlot(0).releaseAll();
    joinPages.seal();
    const std::set<std::string> joinKeys = recordKeys(joinPages);
    joinPages.freePages();
    const std::set<std::string> hashFirings = { "H (=[a,b])@main", "H (=[a,c])@main" };
    for (const std::string& key : hashFirings) ASSERT_TRUE(joinKeys.count(key) == 1);
    // Free binding: the in3 premise's second and third variables take one
    // name, which the hash request key never matches.
    ASSERT_TRUE(joinKeys.count("H (=[d,e])@main") == 1);
    ASSERT_TRUE(joinKeys == std::set<std::string>(
        { "H (=[a,b])@main", "H (=[a,c])@main", "H (=[d,e])@main" }));
    ASSERT_EQ(joinLine.load(), gl::kNoDoomLine);
}

namespace {

    // The head records of a sealed page set whose text is @p head.
    int32_t headRecords(gl::SealedPageSet& pages, const char* head) {
        int32_t count = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker || r.isOrdis2Demand) return;
            if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp(head))) ++count;
        });
        return count;
    }

} // namespace

// A seeded batch finds a binding once: a rule whose two premises take the
// same row fires once in each of the four pools (the premise before the seed
// premise may not take a seed row), and its record cites that row twice.
TEST(join_firing, each_seeded_pool_visits_a_binding_once_and_cites_a_reused_row_twice) {
    using Store = gl::JoinRuleStore;
    for (int32_t pool : { Store::kPoolMailed, Store::kPoolAll, Store::kPoolLocal, Store::kPoolNewLocal }) {
        gl::tests::ProverFixture ea("Peano");
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        const char* fact = "(in2[a,b,s])";
        const gl::IntEncodedExpr row = addRow(m, fact, true, true, true);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(row.nameId, 0));
        const gl::IntEncodedExpr input = gl::encodeExpression(sp("(in2[1,2,u_s])"), sp("main"), m.nameMap);
        const gl::IntEncodedExpr premises[2] = { input, input };
        const int32_t head = m.ruleInterner.encode(sp("(in[1,u_N])"));
        const int32_t original = m.ruleInterner.encode(
            sp("(>[1,2](in2[1,2,u_s])(>[](in2[1,2,u_s])(in[1,u_N])))"));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        gl::appendJoinRule(m.joinRules, premises, 2, head, false, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::none, false, true,
            false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena, pool,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        bool reusedRowCitedTwice = false;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker || r.isOrdis2Demand) return;
            if (!gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(in[a,N])"))) return;
            reusedRowCitedTwice = r.originDeps.size() == 3
                && gl::equalSpans(gl::StrSpan(r.originDeps[1].original), sp(fact))
                && gl::equalSpans(gl::StrSpan(r.originDeps[2].original), sp(fact));
        });
        const int32_t records = headRecords(pages, "(in[a,N])");
        pages.freePages();
        ASSERT_EQ(records, 1);
        ASSERT_TRUE(reusedRowCitedTwice);
    }
}

// A binding whose only seed row stands for a later premise is found once,
// whichever of its rows are seeds: the earlier premise takes a row outside
// the seed set or no row at all.
TEST(join_firing, a_later_premise_can_own_the_only_seed_of_a_binding) {
    for (int mask : { 1, 2, 3 }) {
        gl::tests::ProverFixture ea("Peano");
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        const gl::IntEncodedExpr first = addRow(m, "(in2[a,b,f])", true, (mask & 1) != 0, false);
        addRow(m, "(in2[b,c,g])", true, (mask & 2) != 0, false);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(first.nameId, 0));
        const gl::IntEncodedExpr premises[2] = {
            gl::encodeExpression(sp("(in2[1,2,u_f])"), sp("main"), m.nameMap),
            gl::encodeExpression(sp("(in2[2,3,u_g])"), sp("main"), m.nameMap) };
        const int32_t original = m.ruleInterner.encode(
            sp("(>[1,2](in2[1,2,u_f])(>[3](in2[2,3,u_g])(in2[1,3,u_h])))"));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        gl::appendJoinRule(m.joinRules, premises, 2, m.ruleInterner.encode(sp("(in2[1,3,u_h])")), false,
            nullptr, 0, nullptr, 0, original, gl::NameMap::MAIN_ID, nullptr, 0,
            gl::RuleJustification::none, false, true, false, false,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena, gl::JoinRuleStore::kPoolAll,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const int32_t records = headRecords(pages, "(in2[a,c,h])");
        pages.freePages();
        ASSERT_EQ(records, 1);
    }
}

// A rule in several pools fires each binding once, in the first pool of the
// burst whose novelty condition the binding meets
// (D-873). Two rules of one shape, each in the
// all, local and new local pools: the row that is local, new and mailed meets
// three pools and the old row only the new local one, so each rule fires
// each row once (eight records without the pool visits).
TEST(join_firing, a_rule_in_several_pools_fires_each_binding_once) {
    gl::tests::ProverFixture ea("Peano");
    incubatorJoinSetting(ea);
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr fresh = addRow(m, "(in2[a,b,s])", true, true, true);
    addRow(m, "(in2[c,d,s])", false, false, false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(fresh.nameId, 0));
    const gl::IntEncodedExpr premise = gl::encodeExpression(sp("(in2[1,2,u_s])"), sp("main"), m.nameMap);
    const int32_t head1 = m.ruleInterner.encode(sp("(in[1,u_N])"));
    const int32_t head2 = m.ruleInterner.encode(sp("(in[2,u_N])"));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    using Store = gl::JoinRuleStore;
    const std::string one = "(>[1,2](in2[1,2,u_s])(in[1,u_N]))";
    const std::string two = "(>[7,8](in2[7,8,u_s])(in[8,u_N]))";
    for (const auto& [source, head] : { std::pair<std::string, int32_t>{ one, head1 },
                                        std::pair<std::string, int32_t>{ two, head2 } }) {
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(source));
        gl::appendJoinRule(m.joinRules, &premise, 1, head, false, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::none, false, true,
            false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
            Store::kPoolAll | Store::kPoolLocal | Store::kPoolNewLocal,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));
    }

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();
    std::multiset<std::pair<std::string, std::string>> proofs;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (r.isMarker || r.isOrdis2Demand) return;
        proofs.emplace(gl::StrSpan(r.rplExpr2).toStdString(), gl::StrSpan(r.originDeps[0].original).toStdString());
    });
    pages.freePages();
    ASSERT_EQ(proofs.size(), static_cast<std::size_t>(4));
    for (const char* fired : { "(in[a,N])", "(in[c,N])" })
        ASSERT_EQ(proofs.count({ std::string(fired), one }), static_cast<std::size_t>(1));
    for (const char* fired : { "(in[b,N])", "(in[d,N])" })
        ASSERT_EQ(proofs.count({ std::string(fired), two }), static_cast<std::size_t>(1));
}

// The head records of one block burst share their citations
// (D-874): two rules firing on one row cite that
// row's sealed text and scope at one address, and the scope `main` and the
// tag `implication` are sealed once; each rule cites its own text, sealed
// once while the rule is joined.
TEST(join_firing, records_of_one_burst_share_their_citations) {
    gl::tests::ProverFixture ea("Peano");
    incubatorJoinSetting(ea);
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr fact = addRow(m, "(in2[a,b,s])", true, true, true);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(fact.nameId, 0));
    const gl::IntEncodedExpr premise = gl::encodeExpression(sp("(in2[1,2,u_s])"), sp("main"), m.nameMap);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    using Store = gl::JoinRuleStore;
    const std::string first = "(>[1,2](in2[1,2,u_s])(in[1,u_N]))";
    const std::string second = "(>[1,2](in2[1,2,u_s])(in[2,u_N]))";
    for (const auto& [source, head] : { std::pair<std::string, const char*>{ first, "(in[1,u_N])" },
                                        std::pair<std::string, const char*>{ second, "(in[2,u_N])" } }) {
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(source));
        gl::appendJoinRule(m.joinRules, &premise, 1, m.ruleInterner.encode(sp(head)), false, nullptr, 0,
            nullptr, 0, original, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::none, false, true,
            false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena, Store::kPoolNewLocal,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));
    }

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();
    std::vector<const gl::FiringRecord*> heads;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!r.isMarker && !r.isOrdis2Demand) heads.push_back(&r);
    });
    ASSERT_EQ(heads.size(), static_cast<std::size_t>(2));
    const gl::FiringRecord& a = *heads[0];
    const gl::FiringRecord& b = *heads[1];
    ASSERT_EQ(a.originDeps.size(), 2);
    ASSERT_EQ(b.originDeps.size(), 2);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(a.originDeps[1].original), sp("(in2[a,b,s])")));
    ASSERT_TRUE(a.originDeps[1].original.data() == b.originDeps[1].original.data());
    ASSERT_TRUE(a.originDeps[1].validityName.data() == b.originDeps[1].validityName.data());
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(a.validityName), sp("main")));
    ASSERT_TRUE(a.validityName.data() == b.validityName.data());
    ASSERT_TRUE(a.originTag.data() == b.originTag.data());
    ASSERT_TRUE(a.originDeps[0].original.data() != b.originDeps[0].original.data());
    std::set<std::string> rules{ gl::StrSpan(a.originDeps[0].original).toStdString(),
                                 gl::StrSpan(b.originDeps[0].original).toStdString() };
    ASSERT_TRUE(rules == std::set<std::string>({ first, second }));
    pages.freePages();
}

// A hash firing keeps its own copies: a premise set without the join's
// cache seals every citation per record (D-874).
TEST(join_firing, a_premise_set_without_the_cache_seals_its_own_citations) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr fact = addRow(m, "(in2[a,b,s])", true, true, true);
    const gl::IntEncodedExpr* premises[1] = { &fact };
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const char* copies[2] = { nullptr, nullptr };
    for (int k = 0; k < 2; ++k) {
        gl::FiringPremises fp;
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp));
        ASSERT_TRUE(fp.citations == nullptr);
        gl::HashRuleEvaluator::sealFiringPremises(m, fp, pages);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp.sealed[0].original), sp("(in2[a,b,s])")));
        copies[k] = fp.sealed[0].original.data();
    }
    ASSERT_TRUE(copies[0] != copies[1]);
    genArena.popTo(mark);
    pages.seal();
    pages.freePages();
}

// A head template is read as an atom over the rule's variables: a decimal
// from 1 to the variable count is that variable, every other token a fixed
// name of the block (one u_ prefix removed).
TEST(join_firing, read_head_atom_reads_variables_and_fixed_names) {
    gl::tests::ProverFixture ea("Peano");
    gl::NameMap& names = ea.body.nameMap;
    const gl::NameId in3 = names.encode(sp("in3"));
    const gl::NameId plus = names.encode(sp("+"));
    const gl::NameId equality = names.encode(sp("="));
    gl::JoinAtom head;
    ASSERT_TRUE(gl::JoinFiring::readHeadAtom(sp("(in3[1,2,3,u_+])"), names, 3, head));
    ASSERT_EQ(head.nameId, in3);
    ASSERT_EQ(head.negation, 0);
    ASSERT_EQ(head.arity, 4);
    ASSERT_EQ(head.variable[0], 0);
    ASSERT_EQ(head.variable[1], 1);
    ASSERT_EQ(head.variable[2], 2);
    ASSERT_EQ(head.variable[3], -1);
    ASSERT_EQ(head.fixedId[3], plus);
    ASSERT_TRUE(gl::JoinFiring::readHeadAtom(sp("!(=[2,1])"), names, 2, head));
    ASSERT_EQ(head.nameId, equality);
    ASSERT_EQ(head.negation, 1);
    ASSERT_EQ(head.variable[0], 1);
    ASSERT_EQ(head.variable[1], 0);
    // A decimal beyond the variables is a fixed name; the block does not
    // hold this one, so no row of it has the head's content.
    ASSERT_EQ(names.lookup(sp("977")), 0);
    ASSERT_FALSE(gl::JoinFiring::readHeadAtom(sp("(=[1,977])"), names, 2, head));
    ASSERT_FALSE(gl::JoinFiring::readHeadAtom(sp("(zzjoinunknown[1,2])"), names, 2, head));
    ASSERT_FALSE(gl::JoinFiring::readHeadAtom(sp("(=[1,u_u_+])"), names, 1, head));
    ASSERT_FALSE(gl::JoinFiring::readHeadAtom(sp("(&(=[1,2])(=[2,1]))"), names, 2, head));
}

// A join that skips known heads records no binding whose head the block
// knows at main, whether the head is a row of the block or a statement the
// join does not read as a row; a new head is recorded. Without the rule
// every binding is recorded.
TEST(join_firing, a_known_head_is_not_recorded_when_the_join_skips_known_heads) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    addRow(m, "(=[a,b])", false, false, false);                        // a row of the block
    addRow(m, "(in3[d,e,f,4])", true, true, false);
    addRow(m, "(=[d,e])", false, false, false,
           ea.parameters.maxIterationNumberVariable + 1);              // known, beyond the rows' cap
    addRow(m, "(in3[g,h,i,4])", true, true, false);
    gl::tests::admitEveryStatementShape(m);

    const auto fire = [&]() {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        return keys;
    };
    ea.parameters.join_skip_known_heads = false;
    const std::set<std::string> all = fire();
    ASSERT_TRUE(all.count("H (=[a,b])@main") == 1);
    ASSERT_TRUE(all.count("H (=[d,e])@main") == 1);
    ASSERT_TRUE(all.count("H (=[g,h])@main") == 1);

    ea.parameters.join_skip_known_heads = true;
    const std::set<std::string> fresh = fire();
    ASSERT_TRUE(fresh.count("H (=[a,b])@main") == 0);
    ASSERT_TRUE(fresh.count("H (=[d,e])@main") == 0);
    ASSERT_TRUE(fresh.count("H (=[g,h])@main") == 1);
}

// The join of a main batch drops a binding whose head the block knows at the
// head's scope; a new head is recorded. Without the setting the known head
// leaves its record.
TEST(join_firing, a_known_head_is_dropped_when_the_join_drops_known_heads) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    addRow(m, "(=[a,b])", false, false, false);
    addRow(m, "(in3[g,h,i,4])", true, true, false);
    gl::tests::admitEveryStatementShape(m);

    const auto fire = [&]() {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        return keys;
    };
    ea.parameters.join_skip_known_heads = false;
    ea.parameters.join_drop_known_heads = false;
    const std::set<std::string> all = fire();
    ASSERT_TRUE(all.count("H (=[a,b])@main") == 1);
    ASSERT_TRUE(all.count("H (=[g,h])@main") == 1);

    ea.parameters.join_drop_known_heads = true;
    const std::set<std::string> fresh = fire();
    ASSERT_TRUE(fresh.count("H (=[a,b])@main") == 0);
    ASSERT_TRUE(fresh.count("H (=[g,h])@main") == 1);

    // A known head that ends the block's burst is kept: the block's sole goal.
    m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.lookup(std::string("(=[a,b])")),
                                                   gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_EQ(m.intToBeProved.count(), 1);
    const std::set<std::string> goal = fire();
    ASSERT_TRUE(goal.count("H (=[a,b])@main") == 1);
}

// The known heads the drop keeps: an induction-hypothesis head, a gated OR
// copy's firing, the block's sole goal at main and a head whose negation is
// known at main in a primed or recursion block. Every other known head is
// dropped, an application of the anchor among them.
TEST(join_firing, known_head_kept_names_the_heads_the_drop_keeps) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.compressor_mode = false;
    gl::ScratchArena& scratch = gl::scratchArenas().forSlot(0);
    const auto sp = [](const std::string& s) { return gl::StrSpan(s.data(), static_cast<int32_t>(s.size())); };
    const std::string head = "(in[2,1])";
    const std::string rule = "(>[1,2](in[1,2])(in[2,1]))";
    const std::string branch = "main_boundary_ordis_(or0[2,1])_((in[2,1]))";
    {
        gl::Memory mb;
        const gl::NameId headId = mb.nameMap.encode(head);
        const gl::NameId branchId = mb.nameMap.encode(branch);
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
        ASSERT_TRUE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, true, sp(rule), scratch));
        const std::string anchorHead = "(" + ea.anchorInfo.name + "[1,2])";
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(anchorHead), 0, gl::NameMap::MAIN_ID, false, sp(rule), scratch));

        // The sole goal at main; neither a second goal nor a branch scope keeps the head.
        mb.intToBeProved.assignSet(gl::packStatementKey(headId, gl::NameMap::MAIN_ID), nullptr, 0);
        ASSERT_TRUE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, branchId, false, sp(rule), scratch));
        mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(in[1,2])"), gl::NameMap::MAIN_ID),
                                   nullptr, 0);
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
    }
    {
        // The negation known at main: kept in a primed or recursion block only, and at main only.
        gl::Memory mb;
        const gl::NameId headId = mb.nameMap.encode(head);
        const gl::NameId branchId = mb.nameMap.encode(branch);
        mb.intKnownStatements.insert(gl::StatementKey{ mb.nameMap.encode("!(in[2,1])"), gl::NameMap::MAIN_ID },
                                     gl::StatementFlags{ true, false });
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
        mb.primedForContradiction = true;
        ASSERT_TRUE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, branchId, false, sp(rule), scratch));
        mb.primedForContradiction = false;
        mb.isPartOfRecursion = true;
        ASSERT_TRUE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
    }
    {
        // A gated OR copy's firing is kept at every scope.
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::Memory mb;
        const gl::NameId headId = mb.nameMap.encode(head);
        const std::string copy = "(>[1,2](in[1,2])(gate[1])(in[2,1]))";
        const std::string gate = "(gate[1])";
        const std::string carrier = "(implication9[])";
        ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(sp(copy), sp(rule), sp(gate), sp(carrier)));
        ASSERT_TRUE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(copy), scratch));
        ASSERT_FALSE(ea.ruleEvaluator.knownHeadKept(mb, sp(head), headId, gl::NameMap::MAIN_ID, false, sp(rule), scratch));
        gl::tests::GatedOrCopyRegistryFixture::clear();
    }
}

namespace {

    // A block's statements and the statements of its internal mail (where a
    // finalize deposits its heads) as sorted "text@scope" strings.
    std::vector<std::string> statementTexts(const gl::Memory& m) {
        std::vector<std::string> texts;
        const int32_t n = m.intEncodedStatementsCount();
        for (int32_t i = 0; i < n; ++i) {
            const gl::IntEncodedExpr& e = m.intEncodedStatements[i];
            texts.push_back(m.nameMap.decode(e.originalId) + "@" + m.nameMap.decode(e.validityId));
        }
        const gl::Mail mail = gl::makeHeapMail(m.sameIterationInternalMail, m.nameMap, m.originInterner);
        for (const auto& st : mail.statements)
            texts.push_back("mail " + st.first.original + "@" + st.first.validityName);
        std::sort(texts.begin(), texts.end());
        return texts;
    }

    // One rule and the two rows it fires on, as the firing tests set them up.
    void installOneFiringRule(gl::tests::ProverFixture& ea) {
        installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                     { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
        addRow(ea.body, "(in3[a,b,c,4])", true, true, false);
        addRow(ea.body, "(=[b,c])", true, true, false);
        gl::tests::admitEveryStatementShape(ea.body);
    }

} // namespace

// runJoinBlock fires a block and applies its records under one claim: the
// block ends as after the executor's two steps, performElem2 into a page set
// and performElemPhase2 on it. A block that phase 1 discharged fires nothing.
TEST(join_firing, run_join_block_equals_fire_then_finalize) {
    std::vector<std::string> stepwise;
    std::size_t before = 0;
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        before = statementTexts(ea.body).size();
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        ea.phase2Executor.performElem2(ea.body, 0u, 1, gl::SplitStumpRef{}, pages, line);
        pages.seal();
        gl::SealedPageSet* parts[1] = { &pages };
        ea.phase2Executor.performElemPhase2(ea.body, parts, 1, line.load());
        pages.freePages();
        stepwise = statementTexts(ea.body);
    }
    ASSERT_TRUE(stepwise.size() > before);
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        int64_t fire = -1, finalize = -1;
        ea.phase2Executor.runJoinBlock(ea.body, 0u,
            gl::DemandBuiltRuleRegistry::instance().count(), fire, finalize);
        ASSERT_TRUE(fire >= 0 && finalize >= 0);
        ASSERT_TRUE(statementTexts(ea.body) == stepwise);
        ASSERT_EQ(gl::WorkerContext::demandBuiltReadLimit(), -1);
        ASSERT_FALSE(gl::WorkerContext::inPhase2Finalize());
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        ea.body.isActive = false;
        const std::vector<std::string> asInstalled = statementTexts(ea.body);
        int64_t fire = -1, finalize = -1;
        ea.phase2Executor.runJoinBlock(ea.body, 0u,
            gl::DemandBuiltRuleRegistry::instance().count(), fire, finalize);
        ASSERT_TRUE(statementTexts(ea.body) == asInstalled);
    }
    // runJoinBlock binds its thread to the slot, as a worker's; the test
    // thread takes back its own identity for the tests that follow it.
    gl::WorkerContext::setCoreId(-1);
}

// executeFusedBurst runs phase 1 of the block, then its phase 2 and phase 3
// back to back: the block ends as after the three phases called in order, the
// block is released, and the phase-2 totals advance by one burst. The block
// holds one rule and no rows, so the three phases run on a block the doors
// built (the firing itself is run_join_block_equals_fire_then_finalize).
TEST(join_firing, execute_fused_burst_equals_the_three_phases_in_order) {
    const auto prepare = [](gl::tests::ProverFixture& ea) {
        ea.body.isActive = true;
        ea.body.level = 0;
        installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                     { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
    };
    std::vector<std::string> phased;
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        prepare(ea);
        ea.performElemPhase1(ea.body, 0u);
        int64_t fire = 0, finalize = 0;
        ea.phase2Executor.runJoinBlock(ea.body, 0u,
            gl::DemandBuiltRuleRegistry::instance().count(), fire, finalize);
        ea.performElemPhase3(ea.body, 0u);
        phased = statementTexts(ea.body);
        // Phase 3 nominates shared bytes; the barrier drops the nominations.
        gl::batchByteCandidates().releaseAll();
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        prepare(ea);
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        const uint64_t burstsBefore = ea.phase2MeasuredIterations;
        std::vector<gl::Memory*> active{ &ea.body };
        double phase1 = -1.0, phase2 = -1.0, phase3 = -1.0;
        std::chrono::steady_clock::time_point tailStarted{};
#if RT_MEASUREMENT
        std::vector<int64_t> ph1(1, 0), ph2(1, 0), fin(1, 0), ph3(1, 0), work(1, 0);
#endif
        ea.executeFusedBurst(active, 1u, phase1, phase2, phase3, tailStarted
#if RT_MEASUREMENT
            , ph1, ph2, fin, ph3, work
#endif
        );
        ASSERT_TRUE(statementTexts(ea.body) == phased);
        ASSERT_TRUE(phase1 >= 0.0 && phase2 >= 0.0 && phase3 >= 0.0);
        ASSERT_EQ(ea.phase2MeasuredIterations, burstsBefore + 1);
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        ASSERT_TRUE(tailStarted != std::chrono::steady_clock::time_point{});
#if RT_MEASUREMENT
        ASSERT_TRUE(ph1[0] > 0 && ph3[0] > 0);
#endif
        gl::batchByteCandidates().releaseAll();
    }
}

namespace {
    // The restricted setting of the join, as a batch whose phases 1 and 3
    // stay a hash batch's runs it.
    void restrictedJoinSetting(gl::tests::ProverFixture& ea) {
        ea.parameters.join_distinct_binding = true;
        ea.parameters.join_reflexivity = false;
        ea.parameters.join_canonical_rows = false;
        ea.parameters.join_request_limits = true;
        ea.parameters.join_skip_known_heads = false;
    }
} // namespace

// The restricted join (distinct values, x = x from its row, rows as stored,
// the request gates) fires exactly the records the hash request search fires
// on one block, (=[a,b]) and (=[a,c]): the binding that gives two variables
// one name and the binding that gives a variable a fixed name are gone.
TEST(join_firing, the_restricted_join_fires_exactly_the_hash_firings) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    restrictedJoinSetting(ea);
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                 { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    addRow(m, "(=[b,c])", true, true, false);
    addRow(m, "(in3[d,e,e,4])", true, true, false);
    addRow(m, "(=[e,e])", true, true, false);
    addRow(m, "(in3[f,g,h,5])", true, true, false);
    addRow(m, "(in3[4,i,j,4])", true, true, false);
    gl::tests::admitEveryStatementShape(m);
    gl::SealedPageSet joinPages;
    joinPages.bind(&gl::staticMemory());
    std::atomic<int64_t> joinLine{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, joinPages, joinLine);
    gl::genScratchArenas().forSlot(0).releaseAll();
    joinPages.seal();
    const std::set<std::string> joinKeys = recordKeys(joinPages);
    joinPages.freePages();
    ASSERT_TRUE(joinKeys == std::set<std::string>({ "H (=[a,b])@main", "H (=[a,c])@main" }));
    ASSERT_EQ(joinLine.load(), gl::kNoDoomLine);
}

// Without reflexivity the join reads `x = x` from its row, and under the
// request limits a block's rows end at the hash engine's request window.
TEST(join_firing, rows_keep_a_reflexive_equality_and_end_at_the_request_window) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    addRow(m, "(=[a,a])", false, false, false);                          // statement 0
    addRow(m, "(=[a,b])", true, false, false);                           // statement 1
    addRow(m, "!(=[a,a])", true, false, false);                          // statement 2
    ea.parameters.join_reflexivity = false;
    ea.parameters.join_canonical_rows = false;
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinBlockRows rows;
    join.buildRows(m, genArena, rows);
    ASSERT_EQ(rows.count, 3);
    ASSERT_TRUE(rowOfSource(rows, 0) >= 0);
    ea.parameters.join_request_limits = true;
    ea.parameters.maxNumberFilteredStatements = 2;
    gl::JoinBlockRows window;
    join.buildRows(m, genArena, window);
    ASSERT_EQ(window.count, 2);
    ASSERT_TRUE(rowOfSource(window, 0) >= 0);
    ASSERT_TRUE(rowOfSource(window, 1) >= 0);
    ASSERT_EQ(rowOfSource(window, 2), -1);
    genArena.popTo(mark);
}

// Under the request limits a binding whose rows hold more distinct secondary
// variables than the cap is not fired; without the limits it is.
TEST(join_firing, request_limits_refuse_a_binding_over_the_secondary_variable_cap) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    restrictedJoinSetting(ea);
    ea.parameters.maxNumberSecondaryVariables = 1;
    ea.parameters.maxNumberSecondaryVariablesOrint = 1;
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    // One row whose first two arguments are secondary variables.
    gl::IntEncodedExpr e = gl::encodeExpression(sp("(in3[a,b,c,4])"), sp("main"), m.nameMap);
    e.maxIteration = -1;
    e.argIteration[0] = 0;
    e.argIteration[1] = 0;
    m.intEncodedStatements.push_back(e);
    m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                gl::StatementFlags{ true, false });
    m.intLocalEncodedStatements.push_back(e);
    m.intLocalEncodedStatementsDelta.push_back(e);
    gl::tests::admitEveryStatementShape(m);
    const auto fire = [&]() {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        return keys;
    };
    ASSERT_TRUE(fire().count("H (=[a,b])@main") == 0);
    ea.parameters.join_request_limits = false;
    ASSERT_TRUE(fire().count("H (=[a,b])@main") == 1);
}

// In a batch whose phases 1 and 3 are a hash batch's, performElem2 fires the
// block by the restricted join when the phase 2 matcher is the join: the
// hash request batches do not run, and the block ends as after the hash
// search's records.
TEST(join_firing, perform_elem2_of_a_hash_batch_fires_by_the_restricted_join) {
    gl::tests::ProverFixture ea("Peano");
    JoinModeOn joinOn;
    restrictedJoinSetting(ea);
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))");
    addRow(m, "(in3[a,b,c,4])", true, true, false);
    addRow(m, "(in3[d,e,e,4])", true, true, false);
    gl::tests::admitEveryStatementShape(m);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    ea.phase2Executor.performElem2(m, 0u, 1, gl::SplitStumpRef{}, pages, line);
    pages.seal();
    const std::set<std::string> keys = recordKeys(pages);
    pages.freePages();
    ASSERT_TRUE(keys.count("H (=[a,b])@main") == 1);
    // Two variables never take one name: no head from the row with e twice.
    ASSERT_TRUE(keys.count("H (=[d,e])@main") == 0);
    ASSERT_EQ(line.load(), gl::kNoDoomLine);
}

// Under the request limits a binding is not bound by the block's own longest
// key: a rule with more premises than every rule the block's doors installed
// (a theorem of the store) fires.
TEST(join_firing, request_limits_do_not_bound_a_binding_by_the_blocks_key_length) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    restrictedJoinSetting(ea);
    gl::Memory& m = ea.body;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_k])(=[1,2]))");
    // Every rule the block's doors installed has one premise.
    int32_t installed = 0;
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        if (!m.joinRules.inPool(r, gl::JoinRuleStore::kPoolAll)) continue;
        ASSERT_EQ(static_cast<int32_t>(r.premiseCount), 1);
        ++installed;
    }
    ASSERT_TRUE(installed > 0);
    const gl::IntEncodedExpr first = addRow(m, "(in3[a,b,c,k])", true, true, false);
    const gl::IntEncodedExpr second = addRow(m, "(in3[b,a,d,k])", true, true, false);
    gl::tests::admitEveryStatementShape(m);
    const gl::IntEncodedExpr premises[2] = {
        gl::encodeExpression(sp("(in3[1,2,3,u_k])"), sp("main"), m.nameMap),
        gl::encodeExpression(sp("(in3[2,1,4,u_k])"), sp("main"), m.nameMap) };
    const int32_t original = m.ruleInterner.encode(
        sp("(>[1,2,3](in3[1,2,3,u_k])(>[4](in3[2,1,4,u_k])(=[3,4])))"));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    using Store = gl::JoinRuleStore;
    gl::appendJoinRule(m.joinRules, premises, 2, m.ruleInterner.encode(sp("(=[3,4])")), false,
        nullptr, 0, nullptr, 0, original, gl::NameMap::MAIN_ID, nullptr, 0,
        gl::RuleJustification::none, false, true, false, false,
        gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
        Store::kPoolAll | Store::kPoolLocal | Store::kPoolNewLocal,
        gl::packRuleOwner(original, gl::NameMap::MAIN_ID));

    const gl::IntEncodedExpr* rows[2] = { &first, &second };
    ASSERT_TRUE(ea.requestGenerator.requestGatesPass(rows, 2, m, gl::NameMap::MAIN_ID));

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();
    const std::set<std::string> keys = recordKeys(pages);
    pages.freePages();
    ASSERT_TRUE(keys.count("H (=[c,d])@main") == 1);
}

namespace {
    // The rows of installChunksOfFirings: six chunks and four steps.
    const int32_t kChunkRows = static_cast<int32_t>(6 * gl::JoinFiring::kJoinChunkSteps + 4);

    // One one-premise rule and the rows it fires on, one step of the block's
    // numbered work each: chunks 0 to 6.
    void installChunksOfFirings(gl::tests::ProverFixture& ea) {
        installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(in[1,u_N]))");
        for (int32_t i = 0; i < kChunkRows; ++i) {
            const std::string n = std::to_string(i);
            const std::string row = "(in3[a" + n + ",b" + n + ",c" + n + ",4])";
            addRow(ea.body, row.c_str(), true, true, false);
        }
        gl::tests::admitEveryStatementShape(ea.body);
    }
} // namespace

// A split block gets one part per kSplitWorkPerPart of its work, at most one
// per core, and stays whole below two parts' work.
TEST(join_firing, split_parts_follow_the_blocks_work_up_to_the_core_count) {
    const int64_t unit = gl::JoinFiring::kSplitWorkPerPart;
    ASSERT_EQ(gl::JoinFiring::splitParts(0, 32), 1);
    ASSERT_EQ(gl::JoinFiring::splitParts(2 * unit - 1, 32), 1);
    ASSERT_EQ(gl::JoinFiring::splitParts(2 * unit, 32), 2);
    ASSERT_EQ(gl::JoinFiring::splitParts(gl::JoinFiring::kSplitMinimumWork, 32), 4);
    ASSERT_EQ(gl::JoinFiring::splitParts(31 * unit + 5, 32), 31);
    ASSERT_EQ(gl::JoinFiring::splitParts(1000 * unit, 32), 32);
    ASSERT_EQ(gl::JoinFiring::splitParts(1000 * unit, 1), 1);
}

// A part's join work enters the growth count the split policy reads.
TEST(join_firing, a_parts_join_work_enters_the_growth_count) {
    gl::HashRequestGenerator::resetGrowthMatchCount();
    gl::HashRequestGenerator::addGrowthMatchCount(5);
    gl::HashRequestGenerator::addGrowthMatchCount(7);
    ASSERT_EQ(gl::HashRequestGenerator::growthMatchCount(), static_cast<int64_t>(12));
    gl::HashRequestGenerator::resetGrowthMatchCount();
    ASSERT_EQ(gl::HashRequestGenerator::growthMatchCount(), static_cast<int64_t>(0));
}

// A block fired as two parts on two threads: the parts claim chunks of the
// block's numbered work from one counter and together fire exactly the
// records of the block fired as one part. Every record carries its chunk, a
// part's chunks ascend, and the parts' work figures sum to the unsplit
// block's.
TEST(join_firing, the_parts_of_a_split_block_fire_the_unsplit_blocks_records) {
    const auto keysOf = [](gl::SealedPageSet& pages, std::multiset<std::string>& keys, int32_t& lastChunk,
                           bool& ascending) {
        int32_t previous = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            keys.insert(gl::StrSpan(r.rplExpr2).toStdString() + (r.isMarker ? "|M" : "|H"));
            ascending = ascending && r.joinChunk >= previous;
            previous = r.joinChunk;
            if (r.joinChunk > lastChunk) lastChunk = r.joinChunk;
        });
    };
    std::multiset<std::string> whole;
    int64_t wholeWork = 0;
    int32_t wholeLast = 0;
    {
        gl::tests::ProverFixture ea("Peano");
        JoinModeOn joinOn;
        restrictedJoinSetting(ea);
        installChunksOfFirings(ea);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        wholeWork = join.fireBlock(ea.body, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        bool ascending = true;
        keysOf(pages, whole, wholeLast, ascending);
        pages.freePages();
        ASSERT_TRUE(ascending);
        ASSERT_EQ(line.load(), gl::kNoDoomLine);
    }
    ASSERT_TRUE(whole.count("(in[a0,N])|H") == 1);
    ASSERT_TRUE(whole.count("(in[a" + std::to_string(kChunkRows - 1) + ",N])|H") == 1);
    ASSERT_TRUE(wholeWork >= kChunkRows);
    ASSERT_EQ(wholeLast, 6);
    {
        gl::tests::ProverFixture ea("Peano");
        JoinModeOn joinOn;
        restrictedJoinSetting(ea);
        installChunksOfFirings(ea);
        gl::SealedPageSet pages[2];
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        std::atomic<int64_t> claims{ 0 };
        int64_t work[2] = { 0, 0 };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        std::thread threads[2];
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].bind(&gl::staticMemory());
            threads[k] = std::thread([&, k]() {
                work[k] = join.fireBlock(ea.body, static_cast<unsigned>(k), pages[k], line, &claims, k);
                gl::genScratchArenas().forSlot(static_cast<unsigned>(k)).releaseAll();
            });
        }
        for (std::thread& t : threads) t.join();
        std::multiset<std::string> parts;
        bool ascending = true;
        int32_t last = 0;
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].seal();
            keysOf(pages[k], parts, last, ascending);
            pages[k].freePages();
        }
        ASSERT_TRUE(ascending);
        ASSERT_TRUE(parts == whole);
        ASSERT_EQ(last, wholeLast);
        ASSERT_EQ(work[0] + work[1], wholeWork);
        ASSERT_EQ(line.load(), gl::kNoDoomLine);
    }
}

// The finalize of a block the join stopped early applies the records up to
// the stop line's chunk, from every part, and leaves the later ones out: with
// the line at the last chunk the block ends as without a line, with the line
// at chunk 0 it holds fewer statements, and more than before the burst.
TEST(join_firing, the_finalize_applies_the_records_up_to_the_stop_lines_chunk) {
    const auto statementsAfter = [](int64_t stopLine, std::size_t& before) {
        gl::tests::ProverFixture ea("Peano");
        JoinModeOn joinOn;
        restrictedJoinSetting(ea);
        installChunksOfFirings(ea);
        before = statementTexts(ea.body).size();
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        ea.phase2Executor.performElem2(ea.body, 0u, 1, gl::SplitStumpRef{}, pages, line);
        pages.seal();
        gl::SealedPageSet* parts[1] = { &pages };
        ea.phase2Executor.performElemPhase2(ea.body, parts, 1, stopLine);
        pages.freePages();
        return statementTexts(ea.body);
    };
    std::size_t before = 0;
    const std::vector<std::string> all = statementsAfter(gl::kNoDoomLine, before);
    const std::vector<std::string> lastChunk = statementsAfter(gl::packDoomLine(6, 0), before);
    const std::vector<std::string> firstChunk = statementsAfter(gl::packDoomLine(0, 0), before);
    ASSERT_TRUE(all.size() > before);
    ASSERT_TRUE(lastChunk == all);
    ASSERT_TRUE(firstChunk.size() > before);
    ASSERT_TRUE(firstChunk.size() < all.size());
}

// A block's rows get a further sort order for each argument position from 1
// to kJoinBlockOrderPositions that at least kJoinOrderMinimumRows rows reach
// (arity greater than the position). Preparation gives each order its index
// memory and leaves it unsorted; read through a table, it is the shared
// builder's order.
TEST(join_firing, block_rows_get_an_order_per_position_enough_rows_reach) {
    using J = gl::JoinFiring;
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    // The order count of a block of `count` rows of one arity and
    // `moreCount` rows of another.
    const auto orderCountOf = [&](int32_t count, int32_t arity, int32_t moreCount, int32_t moreArity) {
        std::vector<gl::JoinRow> rows;
        const auto add = [&rows](int32_t n, int32_t rowArity) {
            for (int32_t i = 0; i < n; ++i) {
                gl::JoinRow r;
                r.nameId = 10 + rowArity;
                r.arity = rowArity;
                for (int32_t k = 0; k < rowArity; ++k) r.arg[k] = 1 + (i * (k + 3)) % 17;
                r.source = static_cast<int32_t>(rows.size());
                rows.push_back(r);
            }
        };
        add(count, arity);
        add(moreCount, moreArity);
        std::sort(rows.begin(), rows.end(), gl::JoinRowTable::rowLess);
        gl::JoinBlockRows block;
        block.rows = rows.data();
        block.count = static_cast<int32_t>(rows.size());
        J::prepareOrders(block, genArena);
        if (block.orderCount == 0) ASSERT_TRUE(block.orders == nullptr);
        for (int32_t o = 0; o < block.orderCount; ++o) {
            ASSERT_EQ(block.orders[o].position, o + 1);
            ASSERT_TRUE(block.orders[o].index != nullptr);
            ASSERT_FALSE(block.orders[o].built);
        }
        // Read through a table, the order of position 1 is sorted as the
        // shared builder sorts it.
        if (block.orderCount > 0) {
            gl::JoinRowTable table;
            table.rows = block.rows;
            table.rowCount = block.count;
            table.orders = block.orders;
            table.orderCount = block.orderCount;
            // The last row has the largest arity, which reaches position 1.
            const gl::JoinRow& last = block.rows[block.count - 1];
            gl::JoinAtom atom{};
            atom.nameId = last.nameId;
            atom.arity = last.arity;
            for (int32_t k = 0; k < atom.arity; ++k) atom.variable[k] = k;
            atom.variable[1] = -1;
            atom.fixedId[1] = last.arg[1];
            gl::NameId binding[gl::ExecutionParameters::MAX_ARITY] = {};
            table.bestCandidates(atom, binding);
            ASSERT_TRUE(block.orders[0].built);
            std::vector<int32_t> expected(rows.size());
            gl::buildJoinRowOrder(block.rows, block.count, 1, expected.data());
            for (int32_t r = 0; r < block.count; ++r)
                ASSERT_EQ(block.orders[0].index[r], expected[static_cast<std::size_t>(r)]);
        }
        return block.orderCount;
    };
    const int32_t least = J::kJoinOrderMinimumRows;
    ASSERT_EQ(orderCountOf(0, 4, 0, 4), 0);
    ASSERT_EQ(orderCountOf(least - 1, 4, 0, 4), 0);          // one row short of the gate
    ASSERT_EQ(orderCountOf(least, 4, 0, 4), 3);              // positions 1 to 3
    ASSERT_EQ(orderCountOf(20, 1, least + 8, 2), 1);         // arity 1 reaches no later position
    ASSERT_EQ(orderCountOf(least + 8, 3, least - 1, 9), 2);  // position 3: 31 rows only
    ASSERT_EQ(orderCountOf(least + 8, 9, 0, 9), J::kJoinBlockOrderPositions);
    genArena.popTo(mark);
}

// A rule whose second premise knows only a later argument once the first is
// matched: over a block with enough rows for further sort orders, the join
// records the head of every binding and no other head.
TEST(join_firing, a_premise_that_knows_a_later_argument_fires_every_binding_through_the_orders) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    using J = gl::JoinFiring;
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(>[4,5](in3[4,3,5,u_4])(=[1,4])))");
    // Row i is in3[f<i>, m<i mod 8>, m<(i + 3) mod 8>, 4]. Row j continues
    // row i when its second argument is row i's third: j mod 8 = (i + 3) mod 8.
    constexpr int32_t kRows = 40;
    for (int32_t i = 0; i < kRows; ++i) {
        const std::string text = "(in3[f" + std::to_string(i) + ",m" + std::to_string(i % 8) + ",m"
            + std::to_string((i + 3) % 8) + ",4])";
        addRow(m, text.c_str(), true, true, false);
    }
    gl::tests::admitEveryStatementShape(m);
    std::set<std::string> expected;
    for (int32_t i = 0; i < kRows; ++i)
        for (int32_t j = 0; j < kRows; ++j)
            if (j % 8 == (i + 3) % 8)
                expected.insert("H (=[f" + std::to_string(i) + ",f" + std::to_string(j) + "])@main");
    ASSERT_EQ(static_cast<int32_t>(expected.size()), 200);

    // Every row reaches positions 1 to 3: three further orders, prepared
    // and not yet sorted. The second premise's own range (every in3 row) is
    // above the block table's skip range, so the join reads an order.
    ASSERT_TRUE(kRows > J::kJoinOrderSkipRange);
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    {
        const gl::ArenaOffset mark = genArena.cursor();
        const J join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinBlockRows rows;
        join.buildRows(m, genArena, rows);
        ASSERT_EQ(rows.count, kRows);
        J::prepareOrders(rows, genArena);
        ASSERT_EQ(rows.orderCount, 3);
        for (int32_t o = 0; o < rows.orderCount; ++o) ASSERT_FALSE(rows.orders[o].built);
        genArena.popTo(mark);
    }

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    J join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    genArena.releaseAll();
    pages.seal();
    std::set<std::string> heads;
    for (const std::string& key : recordKeys(pages))
        if (key.compare(0, 2, "H ") == 0) heads.insert(key);
    pages.freePages();
    ASSERT_EQ(heads.size(), expected.size());
    ASSERT_TRUE(heads == expected);
}

TEST(join_firing, worker_context_burst_start_demand_built_count_round_trips) {
    ASSERT_EQ(gl::WorkerContext::burstStartDemandBuiltCount(), -1);
    gl::WorkerContext::setBurstStartDemandBuiltCount(17);
    ASSERT_EQ(gl::WorkerContext::burstStartDemandBuiltCount(), 17);
    gl::WorkerContext::setBurstStartDemandBuiltCount(-1);
    ASSERT_EQ(gl::WorkerContext::burstStartDemandBuiltCount(), -1);
}

TEST(join_firing, run_unsplit_phase2_matches_perform_elem2_and_preserves_caller_claim) {
    std::vector<std::string> stepwise;
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        ea.phase2Executor.performElem2(ea.body, 0u, 1, gl::SplitStumpRef{}, pages, line);
        pages.seal();
        gl::SealedPageSet* parts[1] = { &pages };
        ea.phase2Executor.performElemPhase2(ea.body, parts, 1, line.load());
        pages.freePages();
        stepwise = statementTexts(ea.body);
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        ea.steward->claimAndLoadForWork(ea.body, /*phase=*/1, gl::lbdeload::kDeloadDirectory);
        int64_t fire = -1, finalize = -1, work = -1;
        bool doomed = true;
        ea.phase2Executor.runUnsplitPhase2(ea.body, 0u, -1, fire, finalize, work, doomed,
                                           /*manageClaim=*/false);
        ASSERT_TRUE(fire >= 0 && finalize >= 0 && work > 0);
        ASSERT_FALSE(doomed);
        ASSERT_TRUE(statementTexts(ea.body) == stepwise);
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::WorkerOwned));
        ea.body.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        installOneFiringRule(ea);
        ea.body.isActive = false;
        const std::vector<std::string> asInstalled = statementTexts(ea.body);
        int64_t fire = -1, finalize = -1, work = -1;
        bool doomed = true;
        ea.phase2Executor.runUnsplitPhase2(ea.body, 0u, -1, fire, finalize, work, doomed,
                                           /*manageClaim=*/true);
        ASSERT_EQ(work, static_cast<int64_t>(0));
        ASSERT_FALSE(doomed);
        ASSERT_TRUE(statementTexts(ea.body) == asInstalled);
    }
    gl::WorkerContext::setCoreId(-1);
}

TEST(join_firing, run_single_block_burst_matches_three_phases_under_one_claim) {
    const auto prepare = [](gl::tests::ProverFixture& ea) {
        ea.body.isActive = true;
        ea.body.level = 0;
        installLocal(ea, "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))",
                     { "(in3[1,2,3,u_4])", "(=[2,3])" }, "(=[1,3])", { "4" });
    };
    std::vector<std::string> phased;
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        prepare(ea);
        ea.performElemPhase1(ea.body, 0u);
        int64_t fire = 0, finalize = 0;
        ea.phase2Executor.runJoinBlock(ea.body, 0u,
            gl::DemandBuiltRuleRegistry::instance().count(), fire, finalize);
        ea.performElemPhase3(ea.body, 0u);
        phased = statementTexts(ea.body);
        gl::batchByteCandidates().releaseAll();
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        JoinModeOn joinOn;
        prepare(ea);
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        int64_t p1 = -1, fire = -1, fin = -1, p3 = -1, work = -1;
        bool doomed = true;
        ea.runSingleBlockBurst(ea.body, 0u, p1, fire, fin, p3, work, doomed);
        ASSERT_TRUE(p1 >= 0 && fire >= 0 && fin >= 0 && p3 >= 0 && work >= 0);
        ASSERT_FALSE(doomed);
        ASSERT_TRUE(statementTexts(ea.body) == phased);
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        gl::batchByteCandidates().releaseAll();
    }
    gl::WorkerContext::setCoreId(-1);
}

TEST(join_firing, execute_fused_burst_runs_split_and_unsplit_blocks_across_workers) {
    const auto setupBlock = [](gl::tests::ProverFixture& ea, gl::Memory& mb) {
        mb.isActive = true;
        mb.level = 0;
        mb.nameMap.encode("main");
        ea.mailLog.registerLb(&mb, {});
        const std::string impl = "(>[1,2,3](in3[1,2,3,u_4])(=[2,3])(=[1,3]))";
        const std::vector<std::string> chain{ "(in3[1,2,3,u_4])", "(=[2,3])" };
        const std::string head = "(=[1,3])";
        const std::vector<std::string> fixed{ "4" };
        gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t chainRunN = static_cast<int32_t>(chain.size());
        for (int32_t i = 0; i < chainRunN; ++i) chainRun[i] = gl::StrSpan(chain[static_cast<std::size_t>(i)]);
        gl::StrSpan fixedRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t fixedRunN = static_cast<int32_t>(fixed.size());
        for (int32_t i = 0; i < fixedRunN; ++i) fixedRun[i] = gl::StrSpan(fixed[static_cast<std::size_t>(i)]);
        const int lv[1] = { 0 };
        ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, gl::StrSpan(head), fixedRun, fixedRunN,
            mb,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal,
            lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11), true,
            gl::StrSpan(impl), sp("main"), gl::RuleIndexOp{},
            false, false);
        const auto addRowWithLevel = [](gl::Memory& m, const char* text) {
            const gl::IntEncodedExpr e = addRow(m, text, true, true, false);
            const int lv[1] = { 0 };
            m.intStatementLevelsMap.assignSet(gl::packStatementKey(e.originalId, e.validityId), lv, 1);
        };
        addRowWithLevel(mb, "(in3[a,b,c,4])");
        addRowWithLevel(mb, "(=[b,c])");
        gl::tests::admitEveryStatementShape(mb);
    };

    std::vector<std::string> expected;
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        setupBlock(ea, ea.body);
        ea.performElemPhase1(ea.body, 0u);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        ea.phase2Executor.performElem2(ea.body, 0u, 1, gl::SplitStumpRef{}, pages, line);
        pages.seal();
        gl::SealedPageSet* parts[1] = { &pages };
        ea.phase2Executor.performElemPhase2(ea.body, parts, 1, line.load());
        pages.freePages();
        ea.performElemPhase3(ea.body, 0u);
        expected = statementTexts(ea.body);
        gl::batchByteCandidates().releaseAll();
    }

    // Empty active vector edge case: zero times, advances iteration counter.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        const uint64_t before = ea.phase2MeasuredIterations;
        std::vector<gl::Memory*> empty;
        double p1 = -1.0, p2 = -1.0, p3 = -1.0;
        std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
        std::vector<int64_t> a, b, c, d, e;
#endif
        ea.executeFusedBurst(empty, 1u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
            , a, b, c, d, e
#endif
        );
        ASSERT_EQ(ea.phase2MeasuredIterations, before + 1);
        ASSERT_EQ(p1, 0.0);
        ASSERT_EQ(p2, 0.0);
        ASSERT_EQ(p3, 0.0);
    }

    // Multi-worker run mixing a split straggler (`numberOfParts = 4`) and an
    // unsplit sibling across 4 workers.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.logicalCores = 4;
        ea.parameters.lb_split = true;
        ea.parameters.disable_lb_split = false;
        ea.parameters.join_block_split = true;
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        gl::Memory second;
        setupBlock(ea, ea.body);
        setupBlock(ea, second);
        ea.body.numberOfParts = 4;
        second.numberOfParts = 1;
        std::vector<gl::Memory*> active{ &ea.body, &second };
        const uint64_t before = ea.phase2MeasuredIterations;
        double p1 = -1.0, p2 = -1.0, p3 = -1.0;
        std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
        std::vector<int64_t> a(2, 0), b(2, 0), c(2, 0), d(2, 0), e(2, 0);
#endif
        ea.executeFusedBurst(active, 4u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
            , a, b, c, d, e
#endif
        );
        ASSERT_EQ(ea.phase2MeasuredIterations, before + 1);
        ASSERT_TRUE(p1 >= 0.0 && p2 >= 0.0 && p3 >= 0.0);
        ASSERT_TRUE(p2Start != std::chrono::steady_clock::time_point{});
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        ASSERT_EQ(second.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        ASSERT_TRUE(statementTexts(ea.body) == expected);
        ASSERT_TRUE(statementTexts(second) == expected);
        gl::batchByteCandidates().releaseAll();
    }

    // Single-worker edge case with split straggler (`workers = 1`).
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.logicalCores = 1;
        ea.parameters.lb_split = true;
        ea.parameters.disable_lb_split = false;
        ea.parameters.join_block_split = true;
        ea.steward = std::make_unique<gl::MemorySteward>(false);
        setupBlock(ea, ea.body);
        ea.body.numberOfParts = 2;
        std::vector<gl::Memory*> active{ &ea.body };
        double p1 = -1.0, p2 = -1.0, p3 = -1.0;
        std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
        std::vector<int64_t> a(1, 0), b(1, 0), c(1, 0), d(1, 0), e(1, 0);
#endif
        ea.executeFusedBurst(active, 1u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
            , a, b, c, d, e
#endif
        );
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        ASSERT_TRUE(statementTexts(ea.body) == expected);
        gl::batchByteCandidates().releaseAll();
    }
    gl::WorkerContext::setCoreId(-1);
}

TEST(join_firing, execute_fused_burst_phase1_deactivation_and_bounded_spin) {
    JoinModeOn joinOn;
    // Case A: Split straggler closes its last goal during Phase 1 (Step A) with
    // empty `unsplitList` across 4 workers under a live steward.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.logicalCores = 4;
        ea.parameters.lb_split = true;
        ea.parameters.disable_lb_split = false;
        ea.parameters.join_block_split = true;
        ea.steward = std::make_unique<gl::MemorySteward>();

        gl::Memory* splitChild = ea.lbStore.create<gl::Memory>();
        splitChild->parentMemory = &ea.body;
        splitChild->setExprKey("(fused_phase1_discharge_split_test)");
        splitChild->isActive = true;
        splitChild->level = 1;
        splitChild->numberOfParts = 4;
        splitChild->nameMap.encode("main");
        const int lv0[1] = { 0 };
        const gl::IntEncodedExpr neg = addRow(*splitChild, "!(in3[1,2,3,4])", true, false, false);
        splitChild->intStatementLevelsMap.assignSet(
            gl::packStatementKey(neg.originalId, neg.validityId), lv0, 1);

        // Deliver `(in3[1,2,3,4])` via mailLog from parent -> splitChild so
        // performElemPhase1 absorbs it and dischargeContradiction flips
        // `mainContradiction = true; isActive = false` inside Step A.
        ea.mailLog.registerLb(&ea.body, {});
        ea.mailLog.registerLb(splitChild, { &ea.body });
        ea.body.insertMailOutStatement(sp("(in3[1,2,3,4])"), sp("main"), lv0, 1);
        ea.body.addMailOutOrigin(
            gl::ExpressionWithValidity("(in3[1,2,3,4])", "main"),
            std::make_pair("theorem", std::vector<gl::ExpressionWithValidity>{}),
            8);
        ea.mailLog.commit(&ea.body, ea.body.mailOut);
        ea.body.clearMailOut();

        std::vector<gl::Memory*> active{ splitChild };
        double p1 = -1.0, p2 = -1.0, p3 = -1.0;
        std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
        std::vector<int64_t> a(1, 0), b(1, 0), c(1, 0), d(1, 0), e(1, 0);
#endif
        ea.executeFusedBurst(active, 4u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
            , a, b, c, d, e
#endif
        );
        ASSERT_TRUE(splitChild->mainContradiction);
        ASSERT_FALSE(splitChild->isActive);
        ASSERT_EQ(splitChild->numberOfParts, static_cast<gl::NameId>(1));
        ASSERT_EQ(splitChild->stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));

        ea.steward->quiesce();
        ea.steward.reset();
        ea.pendingSubtreeDeactivations.clear();
        ea.lbStore.destroy(splitChild);
        ea.mailLog.clear();
        gl::batchByteCandidates().releaseAll();
    }

    // Case B: Active split straggler (`numberOfParts = 4`) + 0 unsplit siblings
    // under a real MemorySteward exercises Step B spinning without cursor OOB.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.logicalCores = 4;
        ea.parameters.lb_split = true;
        ea.parameters.disable_lb_split = false;
        ea.parameters.join_block_split = true;
        ea.steward = std::make_unique<gl::MemorySteward>();

        ea.body.isActive = true;
        ea.body.level = 0;
        ea.body.numberOfParts = 4;
        ea.body.nameMap.encode("main");
        ea.mailLog.registerLb(&ea.body, {});
        const gl::IntEncodedExpr e = addRow(ea.body, "(=[a,b])", true, true, false);
        const int lv0[1] = { 0 };
        ea.body.intStatementLevelsMap.assignSet(
            gl::packStatementKey(e.originalId, e.validityId), lv0, 1);

        std::vector<gl::Memory*> active{ &ea.body };
        double p1 = -1.0, p2 = -1.0, p3 = -1.0;
        std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
        std::vector<int64_t> a(1, 0), b(1, 0), c(1, 0), d(1, 0), e2(1, 0);
#endif
        ea.executeFusedBurst(active, 4u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
            , a, b, c, d, e2
#endif
        );
        ASSERT_EQ(ea.body.stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));

        ea.steward->quiesce();
        ea.steward.reset();
        ea.mailLog.clear();
        gl::batchByteCandidates().releaseAll();
    }
    gl::WorkerContext::setCoreId(-1);
}

TEST(join_firing, join_chunk_dedup_collapses_within_chunk_and_matches_split_unsplit) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    // Two premises match (=[b,c]) and (in3[a,b,c,4]), firing identical head (=[a,c]) and marker.
    // Firing through JoinFiring twice in one chunk collapses duplicate heads/markers/demands.
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const gl::IntEncodedExpr e1 = addRow(m, "(in3[a,b,c,4])", true, true, false, 1);
    const gl::IntEncodedExpr e2 = addRow(m, "(in3[a,d,e,4])", true, true, false, 2);
    const int lv0[1] = { 0 };
    const int lv1[1] = { 1 };
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e1.originalId, e1.validityId), lv1, 1);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e2.originalId, e2.validityId), lv0, 1);

    const int32_t headValId = m.ruleInterner.encode(sp("(=[1,2])"));
    const int32_t headRuleId = m.ruleInterner.encode(sp("(>[1,2](in3[1,2,u_c,u_4])(=[1,2]))"));
    int32_t blobLength = 0;
    const char* headBlob = gl::serializeLmvIdsBlob(genArena, headValId, false, nullptr, 0, nullptr, 0,
        headRuleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView headLmv(headBlob, blobLength);

    const int32_t demandValId = m.ruleInterner.encode(sp("(in[1,1])"));
    const int32_t demandRuleId = m.ruleInterner.encode(sp("(>[1](in3[1,u_b,u_c,u_4])(in[1,1]))"));
    int32_t dLen = 0;
    const char* dBlob = gl::serializeLmvIdsBlob(genArena, demandValId, false, nullptr, 0, nullptr, 0,
        demandRuleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, false, false, true, dLen);
    const gl::LmvBlobView demandLmv(dBlob, dLen);

    const int32_t markerValId = m.ruleInterner.encode(sp("(=[1,marker])"));
    const int32_t markerRuleId = m.ruleInterner.encode(sp("(>[1,2](in3[1,2,u_c,u_4])(=[1,marker]))"));
    int32_t mKeys[2] = { m.ruleInterner.encode(sp("(in[1,u_c])")), m.ruleInterner.encode(sp("(in[2,u_d])")) };
    int32_t mLen = 0;
    const char* mBlob = gl::serializeLmvIdsBlob(genArena, markerValId, true, mKeys, 2, nullptr, 0,
        markerRuleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, false, false, false, mLen);
    const gl::LmvBlobView markerLmv(mBlob, mLen);

    gl::StrReplacement pairs[2];
    pairs[0].key = sp("1"); pairs[0].value = sp("a");
    pairs[1].key = sp("2"); pairs[1].value = sp("b");

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    {
        gl::JoinChunkDedup chunkDedup(&genArena);

        // First head firing at level {1}, iteration 2 (chunk 0).
        {
            const gl::IntEncodedExpr* prem[1] = { &e1 };
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            ea.ruleEvaluator.fireRuleRecord(m, fp, headLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
        }
        // Identical repeat in same chunk (chunk 0) -> dropped before appending!
        {
            const gl::IntEncodedExpr* prem[1] = { &e1 };
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            ea.ruleEvaluator.fireRuleRecord(m, fp, headLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
        }
        // Lower level {0} in same chunk (chunk 0) -> kept as improvement!
        {
            const gl::IntEncodedExpr* prem[1] = { &e2 };
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            ea.ruleEvaluator.fireRuleRecord(m, fp, headLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
        }
        // Demand and multi-key marker across chunks: monotonic dedup collapses both within and across chunks!
        {
            const gl::IntEncodedExpr* prem[1] = { &e1 };
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            ea.ruleEvaluator.fireRuleRecord(m, fp, demandLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
            ea.ruleEvaluator.fireRuleRecord(m, fp, demandLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
            ea.ruleEvaluator.fireRuleRecord(m, fp, markerLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
            ea.ruleEvaluator.fireRuleRecord(m, fp, markerLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
            fp.joinChunk = 1;
            ea.ruleEvaluator.fireRuleRecord(m, fp, demandLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
            ea.ruleEvaluator.fireRuleRecord(m, fp, markerLmv, m.ruleInterner, false, pairs, 2, 0u, pages);
        }
    }

    pages.seal();
    int32_t headCount = 0;
    int32_t upgradedLevel = -999;
    int32_t demandCount = 0;
    int32_t markerCount = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (r.isOrdis2Demand) ++demandCount;
        else if (r.isMarker) {
            ++markerCount;
            ASSERT_EQ(r.admv.key.size(), 2);
            ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.admv.key[0]), sp("(in[a,c])")));
            ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.admv.key[1]), sp("(in[b,d])")));
        }
        else {
            ++headCount;
            ASSERT_EQ(r.levels.size(), 1);
            upgradedLevel = r.levels[0];
        }
    });
    ASSERT_EQ(headCount, 1);
    ASSERT_EQ(upgradedLevel, 0);
    ASSERT_EQ(demandCount, 1);
    ASSERT_EQ(markerCount, 1);
    pages.freePages();
    genArena.popTo(mark);
}

TEST(join_firing, fire_rule_record_gated_or_copy_rewrites_deposit_scope_and_dedups) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& m = ea.body;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId branchId = m.nameMap.encodePush(mainId, sp("ordis_(or2[x,y])_((=[x,y]))"));
    const std::string branchName = m.nameMap.decode(branchId);

    const std::string copyRule = "(>[1,2](in[u_c,u_d])!(in[2,1])(in[1,2]))";
    const std::string origRule = "(>[1,2](in[u_c,u_d])(or2[(in[1,2]),(in[2,1])]))";
    const std::string gateTmpl = "!(in[u_2,u_1])";
    const std::string carrier = "(implication99[])";
    ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(
        gl::StrSpan(copyRule), gl::StrSpan(origRule), gl::StrSpan(gateTmpl), gl::StrSpan(carrier)));

    const gl::IntEncodedExpr pMain = addRow(m, "(in[c,d])", true, true, false);
    gl::IntEncodedExpr pBranch = gl::encodeExpression(sp("!(in[b,a])"), gl::StrSpan(branchName), m.nameMap);
    m.intEncodedStatements.push_back(pBranch);
    m.intKnownStatements.insert(gl::StatementKey{ pBranch.originalId, pBranch.validityId },
                                gl::StatementFlags{ true, false });
    const gl::IntEncodedExpr carrierExpr = addRow(m, carrier.c_str(), false, false, false);
    const int lv0[1] = { 0 };
    const int lv2[1] = { 2 };
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(pMain.originalId, pMain.validityId), lv0, 1);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(pBranch.originalId, pBranch.validityId), lv2, 1);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(carrierExpr.originalId, carrierExpr.validityId), lv0, 1);

    const int32_t valueId = m.ruleInterner.encode(sp("(in[1,2])"));
    const int32_t copyRuleId = m.ruleInterner.encode(gl::StrSpan(copyRule));
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    int32_t blobLength = 0;
    const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
        copyRuleId, mainId, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView lmv(blob, blobLength);

    const gl::IntEncodedExpr* prems[2] = { &pMain, &pBranch };
    gl::FiringPremises fp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prems, 2, genArena, fp));
    gl::StrReplacement pairs[2];
    pairs[0].key = sp("1"); pairs[0].value = sp("a");
    pairs[1].key = sp("2"); pairs[1].value = sp("b");

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    {
        gl::JoinChunkDedup chunkDedup(&genArena);
        fp.chunkDedup = &chunkDedup;
        fp.joinChunk = 0;

        // First call uses uncached gated lookup (fp.gatedEntry == -2).
        ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages);
        // Second call uses cached JoinFiring gatedEntry and collapses as duplicate in chunk 0.
        fp.gatedEntry = gl::GatedOrCopyRegistry::instance().find(gl::StrSpan(copyRule));
        ASSERT_GE(fp.gatedEntry, 0);
        ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages);
    }
    pages.seal();

    int32_t count = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        ++count;
        ASSERT_TRUE(r.gatedChecked);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.validityName), sp("main")));
        ASSERT_EQ(r.levels.size(), 1);
        ASSERT_EQ(r.levels[0], 0);
        ASSERT_EQ(r.originDeps.size(), 2);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.originDeps[0].original), gl::StrSpan(origRule)));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.originDeps[1].original), sp("(in[c,d])")));
    });
    ASSERT_EQ(count, 1);

    // Interleaved plain -> gated -> plain and gated -> plain in the same chunk must NOT share
    // `headKeys`/`headEntries`, so gated OR copy at level {0} never suppresses a plain upgrade
    // from {2} to {1} and never mutates the plain record's flags.
    {
        const gl::IntEncodedExpr pPlain2 = addRow(m, "(in[p2,q2])", true, true, false);
        const gl::IntEncodedExpr pPlain1 = addRow(m, "(in[p1,q1])", true, true, false);
        const int lv1[1] = { 1 };
        m.intStatementLevelsMap.assignSet(gl::packStatementKey(pPlain2.originalId, pPlain2.validityId), lv2, 1);
        m.intStatementLevelsMap.assignSet(gl::packStatementKey(pPlain1.originalId, pPlain1.validityId), lv1, 1);
        const int32_t plainRuleId = m.ruleInterner.encode(sp("(>[1,2](in[u_p,u_q])(in[1,2]))"));
        int32_t plainLen = 0;
        const char* plainBlob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
            plainRuleId, mainId, nullptr, 0, gl::RuleJustification::implication,
            false, false, false, false, plainLen);
        const gl::LmvBlobView plainLmv(plainBlob, plainLen);

        gl::SealedPageSet mixPages;
        mixPages.bind(&gl::staticMemory());
        {
            gl::JoinChunkDedup mixDedup(&genArena);
            const gl::IntEncodedExpr* premP2[1] = { &pPlain2 };
            const gl::IntEncodedExpr* premP1[1] = { &pPlain1 };
            gl::FiringPremises fpP2, fpP1, fpG;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premP2, 1, genArena, fpP2));
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premP1, 1, genArena, fpP1));
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prems, 2, genArena, fpG));
            fpP2.chunkDedup = &mixDedup; fpP2.joinChunk = 0;
            fpP1.chunkDedup = &mixDedup; fpP1.joinChunk = 0;
            fpG.chunkDedup = &mixDedup; fpG.joinChunk = 0;
            fpG.gatedEntry = gl::GatedOrCopyRegistry::instance().find(gl::StrSpan(copyRule));

            // Chunk 0: plain {2}, gated {0}, plain {1} -> 1 gated {0} + 1 plain upgraded to {1}.
            ea.ruleEvaluator.fireRuleRecord(m, fpP2, plainLmv, m.ruleInterner, false, pairs, 2, 0u, mixPages);
            ea.ruleEvaluator.fireRuleRecord(m, fpG, lmv, m.ruleInterner, false, pairs, 2, 0u, mixPages);
            ea.ruleEvaluator.fireRuleRecord(m, fpP1, plainLmv, m.ruleInterner, false, pairs, 2, 0u, mixPages);
            // Chunk 1: gated {0} resets per chunk -> kept; plain {2} dominated by chunk 0's {1} -> dropped!
            fpG.joinChunk = 1; fpP2.joinChunk = 1;
            ea.ruleEvaluator.fireRuleRecord(m, fpG, lmv, m.ruleInterner, false, pairs, 2, 0u, mixPages);
            ea.ruleEvaluator.fireRuleRecord(m, fpP2, plainLmv, m.ruleInterner, false, pairs, 2, 0u, mixPages);
        }
        mixPages.seal();
        int32_t c0Gated = 0, c0Plain = 0, c1Gated = 0, c1Plain = 0;
        mixPages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            const bool isGated = r.originDeps.size() > 0
                && gl::equalSpans(gl::StrSpan(r.originDeps[0].original), gl::StrSpan(origRule));
            if (r.joinChunk == 0 && isGated) { ++c0Gated; ASSERT_EQ(r.levels[0], 0); }
            else if (r.joinChunk == 0 && !isGated) {
                ++c0Plain;
                ASSERT_EQ(r.levels.size(), 1);
                ASSERT_EQ(r.levels[0], 1);
                ASSERT_TRUE(r.doNotDisintegrate);
            } else if (r.joinChunk == 1 && isGated) { ++c1Gated; ASSERT_EQ(r.levels[0], 0); }
            else if (r.joinChunk == 1 && !isGated) { ++c1Plain; ASSERT_EQ(r.levels[0], 2); }
        });
        ASSERT_EQ(c0Gated, 1);
        ASSERT_EQ(c0Plain, 1);
        ASSERT_EQ(c1Gated, 1);
        ASSERT_EQ(c1Plain, 0);
        mixPages.freePages();
    }

    pages.freePages();
    gl::tests::GatedOrCopyRegistryFixture::clear();
    genArena.popTo(mark);
}

TEST(join_firing, prepared_block_dynamic_helper_matches_fire_block_and_premint_dirty_flag) {
    JoinModeOn joinOn;
    gl::tests::ProverFixture ea("Peano");
    restrictedJoinSetting(ea);
    installChunksOfFirings(ea);

    // Whole unsplit baseline via fireBlock.
    std::multiset<std::string> baselineKeys;
    int64_t baselineWork = 0;
    {
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        baselineWork = join.fireBlock(ea.body, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            baselineKeys.insert(gl::StrSpan(r.rplExpr2).toStdString() + (r.isMarker ? "|M" : "|H"));
        });
        pages.freePages();
    }

    // Dynamic helping via prepareBlock + prebuildOrders + onChunkAdvance at chunk 1.
    {
        gl::ScratchArena& ownerGen = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset prepMark = ownerGen.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prepared;
        join.prepareBlock(ea.body, ownerGen, prepared);

        struct HelperState {
            gl::JoinFiring* join = nullptr;
            const gl::Memory* body = nullptr;
            gl::JoinPreparedBlock* prepared = nullptr;
            std::atomic<int64_t>* claims = nullptr;
            std::atomic<int64_t>* doom = nullptr;
            gl::SealedPageSet helperPages;
            int64_t helperWork = 0;
            std::atomic<int> advanceCalls{ 0 };
            std::thread helper;
        };
        std::atomic<int64_t> claims{ 0 };
        std::atomic<int64_t> doom{ gl::kNoDoomLine };
        HelperState state{ &join, &ea.body, &prepared, &claims, &doom };
        const auto onAdvance = [](void* raw) {
            HelperState& st = *static_cast<HelperState*>(raw);
            if (st.advanceCalls.fetch_add(1, std::memory_order_acq_rel) == 0) {
                gl::JoinFiring::prebuildOrders(*st.prepared);
                st.helperPages.bind(&gl::staticMemory());
                st.helper = std::thread([&st]() {
                    gl::WorkerContext::setCoreId(1);
                    st.helperWork = st.join->firePreparedBlock(
                        *st.body, *st.prepared, 1u, st.helperPages, *st.doom, st.claims, 1);
                    st.helperPages.seal();
                    gl::genScratchArenas().forSlot(1).releaseAll();
                    gl::WorkerContext::setCoreId(-1);
                });
            }
        };

        gl::SealedPageSet ownerPages;
        ownerPages.bind(&gl::staticMemory());
        gl::WorkerContext::setCoreId(0);
        const int64_t ownerWork = join.firePreparedBlock(
            ea.body, prepared, 0u, ownerPages, doom, &claims, 0, onAdvance, &state);
        ownerPages.seal();
        if (state.helper.joinable()) state.helper.join();
        ownerGen.popTo(prepMark);
        gl::genScratchArenas().forSlot(0).releaseAll();
        gl::WorkerContext::setCoreId(-1);

        ASSERT_EQ(state.advanceCalls.load(), 1);
        ASSERT_EQ(ownerWork + state.helperWork, baselineWork);
        std::multiset<std::string> combined;
        ownerPages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            combined.insert(gl::StrSpan(r.rplExpr2).toStdString() + (r.isMarker ? "|M" : "|H"));
        });
        ownerPages.freePages();
        if (state.helperWork > 0 || state.advanceCalls.load() > 0) {
            state.helperPages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
                combined.insert(gl::StrSpan(r.rplExpr2).toStdString() + (r.isMarker ? "|M" : "|H"));
            });
            state.helperPages.freePages();
        }
        ASSERT_TRUE(combined == baselineKeys);
    }

    // preMintReducedOrs dirty guard idempotence and re-trigger on fresh OR mint.
    {
        ea.orRuleCompiler.preMintReducedOrs();
        const std::size_t entriesBefore = ea.definitions.entries().size();
        ea.orRuleCompiler.preMintReducedOrs();
        ASSERT_EQ(ea.definitions.entries().size(), entriesBefore);

        bool minted = false;
        const std::string fresh = ea.orRuleCompiler.findOrMintOrOperator(
            { "(in[u_1,u_2])", "(in[u_2,u_3])", "(in[u_3,u_1])" }, 3, &minted);
        ASSERT_TRUE(minted);
        ea.orRuleCompiler.preMintReducedOrs();
        ASSERT_EQ(ea.definitions.compiledEntity(gl::StrSpan(fresh))->implications.size(),
                  static_cast<std::size_t>(gl::OrRuleCompiler::expectedOrImplicationCount(3)));
    }
}

TEST(join_firing, no_history_plain_head_omits_origin_deps_and_keeps_deposits) {
    JoinModeOn joinOn;
    struct ScopedHistoryMode {
        bool prev = gl::history_mode::enabled();
        ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
    } restoreHistory;

    const auto runCase = [](bool trackHistory, bool recursionHead, bool compressorMode,
                            std::size_t& originDepsOut, std::string& tagOut,
                            bool& stmtKnownOut, bool& sigPresentOut, bool& impliedOut) {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.trackHistory = trackHistory;
        ea.parameters.compressor_mode = compressorMode;
        gl::history_mode::setEnabled(trackHistory);
        gl::Memory& m = ea.body;
        m.setExprKey("(in2[a,b,c])");
        const gl::IntEncodedExpr e1 = addRow(m, "(in2[a,b,c])", true, true, false, 2);
        const gl::IntEncodedExpr* premises[1] = { &e1 };
        const int32_t valueId = m.ruleInterner.encode(sp("(=[1,2])"));
        const int32_t ruleId = m.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_c])(=[1,2]))"));
        if (recursionHead) m.recursionAuxyImplId = ruleId;

        gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = genArena.cursor();
        int32_t blobLength = 0;
        const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
            ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
            false, true, false, false, blobLength);
        const gl::LmvBlobView lmv(blob, blobLength);
        gl::FiringPremises fp;
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp,
                                                            /*eagerLevels=*/false));
        gl::StrReplacement pairs[2];
        pairs[0].key = sp("1");
        pairs[0].value = sp("a");
        pairs[1].key = sp("2");
        pairs[1].value = sp("b");

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 2, 0u, pages, true);
        pages.seal();

        int32_t recCount = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            ++recCount;
            originDepsOut = r.originDeps.size();
            tagOut = gl::StrSpan(r.originTag).toStdString();
        });
        ASSERT_EQ(recCount, 1);

        gl::SealedPageSet* const parts[1] = { &pages };
        ea.ruleEvaluator.applyFiringRecords(m, parts, 1);
        const gl::NameId headId = m.nameMap.encode(sp("(=[a,b])"));
        stmtKnownOut = m.sameIterationInternalMail.statements_.count() == 1;
        const int64_t ok = gl::packOriginKey(headId, gl::NameMap::MAIN_ID);
        sigPresentOut = m.sameIterationInternalMail.disintegrationSignals_.lookup(ok) != 0;
        bool dnd = false, aod = false;
        int32_t it = -1;
        m.sameIterationInternalMail.getDisintegrationSignal(
            ok, dnd, aod, it, nullptr, nullptr, nullptr, nullptr, &impliedOut);
        pages.freePages();
        genArena.popTo(mark);
    };

    std::size_t depsNoHist = 99, depsWithHist = 0, depsRec = 0, depsComp = 99;
    std::string tagNoHist, tagWithHist, tagRec, tagComp;
    bool knownNoHist = false, knownWithHist = false, knownRec = false, knownComp = false;
    bool sigNoHist = false, sigWithHist = false, sigRec = false, sigComp = false;
    bool impNoHist = false, impWithHist = false, impRec = false, impComp = false;

    runCase(false, false, false, depsNoHist, tagNoHist, knownNoHist, sigNoHist, impNoHist);
    runCase(true, false, false, depsWithHist, tagWithHist, knownWithHist, sigWithHist, impWithHist);
    runCase(false, true, false, depsRec, tagRec, knownRec, sigRec, impRec);
    runCase(false, false, true, depsComp, tagComp, knownComp, sigComp, impComp);

    ASSERT_EQ(depsNoHist, std::size_t{ 0 });
    ASSERT_EQ(depsComp, std::size_t{ 0 });
    ASSERT_EQ(tagNoHist, "implication");
    ASSERT_EQ(depsWithHist, std::size_t{ 2 });
    ASSERT_EQ(depsRec, std::size_t{ 2 });
    ASSERT_TRUE(knownNoHist && knownWithHist && knownRec && knownComp);
    // Plain heads deposit signals at MAIN_ID; recursion heads deposit in an _if_ child scope.
    ASSERT_TRUE(sigNoHist && sigWithHist && sigComp && !sigRec);
    ASSERT_TRUE(impNoHist && impWithHist && impComp);
}

TEST(join_firing, lazy_ensure_firing_levels_matches_eager_and_defers_for_skipped_heads) {
    JoinModeOn joinOn;
    gl::tests::ProverFixture ea("Peano");
    struct ScopedHistoryMode {
        bool prev = gl::history_mode::enabled();
        ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
    } restoreHistory;
    ea.parameters.trackHistory = false;
    gl::history_mode::setEnabled(false);

    gl::Memory& m = ea.body;
    const gl::IntEncodedExpr e0 = addRow(m, "(in[a,z])", true, true, false, 1);
    const gl::IntEncodedExpr e1 = addRow(m, "(in[b,z])", true, true, false, 1);
    const gl::IntEncodedExpr e2 = addRow(m, "(in[c,z])", true, true, false, 1);
    const gl::IntEncodedExpr e3 = addRow(m, "(in[d,z])", true, true, false, 1);
    const int lvNeg1[2] = { -1, 5 };
    const int lvPair[2] = { 2, 5 };
    const int lvSolo[2] = { -1, 1 };
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e0.originalId, e0.validityId), lvNeg1, 1);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e1.originalId, e1.validityId), lvPair, 2);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e2.originalId, e2.validityId), lvSolo, 2);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e3.originalId, e3.validityId), lvNeg1, 2);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const auto verifyUnion = [&](const gl::IntEncodedExpr* const* prems, int32_t count,
                                 const std::vector<int>& expected) {
        gl::FiringPremises eager;
        gl::FiringPremises lazy;
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prems, count, genArena, eager, true));
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prems, count, genArena, lazy, false));
        ASSERT_TRUE(eager.levelsReady);
        ASSERT_FALSE(lazy.levelsReady);
        gl::HashRuleEvaluator::ensureFiringLevels(m, genArena, lazy);
        ASSERT_TRUE(lazy.levelsReady);
        ASSERT_EQ(eager.combinedCount, static_cast<int32_t>(expected.size()));
        ASSERT_EQ(lazy.combinedCount, eager.combinedCount);
        for (int32_t i = 0; i < lazy.combinedCount; ++i) {
            ASSERT_EQ(eager.combinedLevels[i], expected[static_cast<std::size_t>(i)]);
            ASSERT_EQ(lazy.combinedLevels[i], expected[static_cast<std::size_t>(i)]);
        }
    };

    const gl::IntEncodedExpr* p0[1] = { &e0 };
    const gl::IntEncodedExpr* p1[1] = { &e2 };
    const gl::IntEncodedExpr* p2[2] = { &e2, &e3 };
    const gl::IntEncodedExpr* p4[4] = { &e0, &e1, &e2, &e3 };
    verifyUnion(p0, 1, {});
    verifyUnion(p1, 1, { 1 });
    verifyUnion(p2, 2, { 1, 5 });
    verifyUnion(p4, 4, { 1, 2, 5 });

    // fireRuleRecord leaves levelsReady == false when skipKnownHead rejects a known head.
    const int32_t knownHeadValId = m.ruleInterner.encode(sp("(in[1,z])"));
    const int32_t ruleId = m.ruleInterner.encode(sp("(>[1](in[1,z])(in[1,z]))"));
    int32_t blobLength = 0;
    const char* headBlob = gl::serializeLmvIdsBlob(genArena, knownHeadValId, false, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView headLmv(headBlob, blobLength);
    gl::StrReplacement pairs[1] = { { sp("1"), sp("b") } };
    gl::FiringPremises skippedFp;
    skippedFp.skipKnownHead = true;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, p4, 4, genArena, skippedFp, false));
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    ea.ruleEvaluator.fireRuleRecord(m, skippedFp, headLmv, m.ruleInterner, false, pairs, 1, 0u, pages, true);
    ASSERT_FALSE(skippedFp.levelsReady);

    // Same for markers: markers do not compute combinedLevels.
    const int32_t markerValId = m.ruleInterner.encode(sp("(in[marker,1])"));
    int32_t mBlobLen = 0;
    const char* markerBlob = gl::serializeLmvIdsBlob(genArena, markerValId, true, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, false, false, false, mBlobLen);
    const gl::LmvBlobView markerLmv(markerBlob, mBlobLen);
    gl::FiringPremises markerFp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, p4, 4, genArena, markerFp, false));
    ea.ruleEvaluator.fireRuleRecord(m, markerFp, markerLmv, m.ruleInterner, false, pairs, 1, 0u, pages, true);
    ASSERT_FALSE(markerFp.levelsReady);

    // A surviving head triggers lazy ensureFiringLevels on demand.
    gl::StrReplacement freshPairs[1] = { { sp("1"), sp("fresh_elem") } };
    gl::FiringPremises liveFp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, p4, 4, genArena, liveFp, false));
    ea.ruleEvaluator.fireRuleRecord(m, liveFp, headLmv, m.ruleInterner, false, freshPairs, 1, 0u, pages, true);
    ASSERT_TRUE(liveFp.levelsReady);
    pages.seal();
    int32_t count = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!r.isMarker) {
            ++count;
            ASSERT_EQ(r.levels.size(), 3);
            ASSERT_EQ(r.levels[0], 1);
            ASSERT_EQ(r.levels[1], 2);
            ASSERT_EQ(r.levels[2], 5);
        }
    });
    ASSERT_EQ(count, 1);
    pages.freePages();
    genArena.popTo(mark);
}

TEST(join_firing, prebuilt_flat_head_matches_template_substitution_and_u_fallback) {
    JoinModeOn joinOn;
    gl::tests::ProverFixture ea("Peano");
    struct ScopedHistoryMode {
        bool prev = gl::history_mode::enabled();
        ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
    } restoreHistory;
    ea.parameters.trackHistory = false;
    gl::history_mode::setEnabled(false);

    // Binding 1: clean names -> prebuiltHead path runs in BlockJoin::complete.
    // Binding 2: variable value contains "u_" -> fallback to replaceKeysScratch + replaceUSubstringsScratch.
    gl::Memory& m = ea.body;
    addRow(m, "(in3[a,b,c,p])", true, true, false);
    addRow(m, "(in3[u_a,b,c,p])", true, true, false);
    installLocal(ea, "(>[1,2,3](in3[1,2,3,u_p])(in3[2,1,3,u_p]))",
                 { "(in3[1,2,3,u_p])" }, "(in3[2,1,3,u_p])", { "p" });
    gl::tests::admitEveryStatementShape(m);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, line);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();

    const std::set<std::string> keys = recordKeys(pages);
    ASSERT_TRUE(keys.count("H (in3[b,a,c,p])@main") == 1);
    // For "(in3[u_a,b,c,p])", swapped "(in3[b,u_a,c,p])" loses "u_" -> "(in3[b,a,c,p])";
    // verify no corrupted "(in3[b,u_a,c,p])" appeared.
    ASSERT_TRUE(keys.count("H (in3[b,u_a,c,p])@main") == 0);
    pages.freePages();
}

TEST(join_firing, prepared_block_row_pred_marks_and_store_name_cache_match_semantics) {
    JoinModeOn joinOn;
    gl::tests::ProverFixture ea("Peano");
    struct ScopedHistoryMode {
        bool prev = gl::history_mode::enabled();
        ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
    } restoreHistory;
    ea.parameters.trackHistory = false;
    gl::history_mode::setEnabled(false);

    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    std::string addCommRule =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))";
    ea.structuralCompiler.precompileStructuralOperators(addCommRule);
    const std::string addComm = ea.structuralCompiler.compileImplicationToCompact(addCommRule);
    ea.definitions.syncStaticImage();
    store.install(ea.body, gl::StrSpan(addComm));
    std::string mulCommRule =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,5])(in3[8,7,9,5])))";
    ea.structuralCompiler.precompileStructuralOperators(mulCommRule);
    const std::string mulComm = ea.structuralCompiler.compileImplicationToCompact(mulCommRule);
    ea.definitions.syncStaticImage();
    store.install(ea.body, gl::StrSpan(mulComm));

    gl::Memory* block = ea.lbStore.create<gl::Memory>(&gl::lbMemory());
    block->setExprKey("StoreCacheTest");
    block->theoremStore = &store;
    block->theoremStoreStream = &ea.body;
    block->theoremStoreCursorBefore = 0;
    block->theoremStoreCursor = 1;
    block->nameMap.encode("zzfiller1");
    block->nameMap.encode("zzfiller2");

    // Block holds AnchorPeano + positive in3 (using operation "p") -> addComm fires, mulComm ("m" not minted / no extra fixed match) skipped cleanly.
    addRow(*block, "(AnchorPeano[N,z,s,p,m_unused,i])", true, true, false);
    addRow(*block, "(in3[a,b,c,p])", true, true, false);
    gl::refreshUsedAsPremise(*block);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinPreparedBlock prepared;
    join.prepareBlock(*block, genArena, prepared);

    ASSERT_TRUE(prepared.rowPredMarks != nullptr);
    const gl::NameId in3Id = block->nameMap.lookup(sp("in3"));
    ASSERT_TRUE(in3Id > 0 && in3Id < prepared.rowPredMarkCount);
    ASSERT_EQ(prepared.rowPredMarks[in3Id] & uint8_t{ 0x05 }, uint8_t{ 0x05 });
    ASSERT_EQ(prepared.rowPredMarks[in3Id] & uint8_t{ 0x02 }, uint8_t{ 0x00 });

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    join.firePreparedBlock(*block, prepared, 0u, pages, line);
    pages.seal();

    const std::set<std::string> keys = recordKeys(pages);
    ASSERT_TRUE(keys.count("H (in3[b,a,c,p])@main") == 1);
    pages.freePages();
    genArena.popTo(mark);
    gl::genScratchArenas().forSlot(0).releaseAll();
    ea.lbStore.destroy(block);
    store.clear();
}


namespace {

    // A rule with nine premises, none of them an anchor: a chain of nine
    // successor facts over the fixed name c implies a sum over the fixed name
    // d. Nested as a theorem is written, so the install decomposes it.
    const char* const kNinePremiseRule =
        "(>[1,2,3,4,5,6,7,8,9,10](in2[1,2,u_c])(>[](in2[2,3,u_c])(>[](in2[3,4,u_c])"
        "(>[](in2[4,5,u_c])(>[](in2[5,6,u_c])(>[](in2[6,7,u_c])(>[](in2[7,8,u_c])"
        "(>[](in2[8,9,u_c])(>[](in2[9,10,u_c])(in3[1,2,10,u_d]))))))))))";

    // The nine facts that match the rule's premises.
    std::vector<std::string> ninePremiseFacts() {
        std::vector<std::string> facts;
        for (int k = 1; k <= 9; ++k)
            facts.push_back("(in2[a" + std::to_string(k) + ",a" + std::to_string(k + 1) + ",c])");
        return facts;
    }

    // Install the nine-premise rule into the fixture's block, add its nine
    // facts as new local statements and fire the block through the join;
    // the records land in @p pages, sealed.
    void fireNinePremiseRule(gl::tests::ProverFixture& ea, gl::SealedPageSet& pages) {
        gl::Memory& m = ea.body;
        installLocal(ea, kNinePremiseRule);
        for (const std::string& fact : ninePremiseFacts()) addRow(m, fact.c_str(), true, true, false);
        gl::tests::admitEveryStatementShape(m);
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
    }

} // namespace

// A rule with nine premises (no anchor premise), within the storage cap of a
// rule, is installed with its head record, which holds all nine premises,
// and fires through the join once its nine premises are known.
TEST(join_firing, a_rule_with_nine_premises_gets_its_head_record_and_fires) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    ASSERT_TRUE(9 <= gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
    gl::SealedPageSet pages;
    fireNinePremiseRule(ea, pages);

    int32_t headRecords = 0;
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        m.joinRules.copyData(r, bytes.data());
        const gl::LmvBlobView view(bytes.data(), r.dataLength);
        if (view.isMarker() || view.ordis2Demand()) continue;
        ++headRecords;
        ASSERT_EQ(r.premiseCount, 9);
        ASSERT_EQ(r.variableCount, 10);
        ASSERT_TRUE(m.joinRules.inPool(r, gl::JoinRuleStore::kPoolAll));
    }
    ASSERT_EQ(headRecords, 1);

    const std::set<std::string> keys = recordKeys(pages);
    ASSERT_TRUE(keys.count("H (in3[a1,a2,a10,d])@main") == 1);
    pages.freePages();
}

// With history on, the firing of the nine-premise rule writes its history
// line with every dependency: the rule, then its nine premises.
TEST(join_firing, a_nine_premise_firing_writes_its_history_line_with_all_premises) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    ASSERT_TRUE(ea.parameters.trackHistory);
    gl::history_mode::setEnabled(true);
    gl::SealedPageSet pages;
    fireNinePremiseRule(ea, pages);
    int32_t records = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(in3[a1,a2,a10,d])"))) return;
        ++records;
        ASSERT_EQ(r.originDeps.size(), static_cast<int32_t>(10));
    });
    ASSERT_EQ(records, 1);

    gl::SealedPageSet* const parts[1] = { &pages };
    ea.ruleEvaluator.applyFiringRecords(m, parts, 1);
    const std::vector<std::string> facts = ninePremiseFacts();
    int32_t lines = 0;
    for (const auto& row : gl::decodeInternalMailOrigins(m.sameIterationInternalMail, m.originInterner)) {
        if (row.first.original != "(in3[a1,a2,a10,d])" || row.first.validityName != "main") continue;
        for (const auto& line : row.second) {
            if (line.first != "implication") continue;
            ++lines;
            ASSERT_EQ(line.second.size(), static_cast<std::size_t>(10));
            ASSERT_TRUE(line.second[0].original.rfind("(>[", 0) == 0);
            std::set<std::string> cited;
            for (std::size_t k = 1; k < line.second.size(); ++k) {
                ASSERT_EQ(line.second[k].validityName, "main");
                cited.insert(line.second[k].original);
            }
            ASSERT_TRUE(cited == std::set<std::string>(facts.begin(), facts.end()));
        }
    }
    ASSERT_EQ(lines, 1);
    m.sameIterationInternalMail.clear();
    pages.freePages();
}

namespace {

    // One rule of a block's join rule store from its premise texts and its
    // head template. A variable is a decimal, numbered from 1 in the order
    // of its first appearance in the premises, as the head template names
    // it; a fixed name carries `u_`.
    void addUnitTestRule(gl::Memory& m, std::initializer_list<const char*> premises, const char* head) {
        gl::IntEncodedExpr encoded[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t count = 0;
        std::string text;
        for (const char* premise : premises) {
            encoded[count++] = gl::encodeExpression(sp(premise), sp("main"), m.nameMap);
            text += std::string("(>[]") + premise;
        }
        text += head;
        text += std::string(static_cast<std::size_t>(count), ')');
        const int32_t headId = m.ruleInterner.encode(sp(head));
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(text));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        using Store = gl::JoinRuleStore;
        gl::appendJoinRule(m.joinRules, encoded, count, headId, false, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::none, false, true,
            false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
            Store::kPoolAll | Store::kPoolLocal | Store::kPoolNewLocal,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));
    }

    // One local row of the unit-fact tests, its core used as a premise; the
    // statement's index.
    int32_t addUnitTestRow(gl::Memory& m, const char* text) {
        const gl::IntEncodedExpr e = addRow(m, text, true, true, false);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(e.nameId, 0));
        return m.intEncodedStatements.size() - 1;
    }

    // The statement indexes of the block of the unit-fact tests.
    struct UnitBlock {
        int32_t anchor = 0;
        int32_t typing = 0;
        int32_t zeroRight = 0;
        int32_t zeroLeft = 0;
        int32_t product = 0;
        int32_t neutral = 0;
        int32_t sum = 0;
        int32_t sumAtZero = 0;
    };

    // The block of the unit-fact tests: the anchor, typings, six facts and
    // four rules.
    UnitBlock buildUnitBlock(gl::tests::ProverFixture& ea) {
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        UnitBlock rows;
        rows.anchor = addUnitTestRow(m, "(AnchorPeano[N,i0,s,+,*,i1])");
        rows.typing = addUnitTestRow(m, "(in[a,N])");
        addUnitTestRow(m, "(in[b,N])");
        rows.zeroRight = addUnitTestRow(m, "(in3[a,i0,i0,*])");
        rows.zeroLeft = addUnitTestRow(m, "(in3[i0,a,i0,*])");
        rows.product = addUnitTestRow(m, "(in3[a,b,c,*])");
        rows.neutral = addUnitTestRow(m, "(in3[b,i0,b,+])");
        rows.sum = addUnitTestRow(m, "(in3[d,c,e,+])");
        rows.sumAtZero = addUnitTestRow(m, "(in3[d,i0,f,+])");
        // x * 0 = 0 as an anchor states it: z = 0, x in N, z in N give x * 0 = z.
        addUnitTestRule(m, { "(=[1,u_i0])", "(in[2,u_N])", "(in[1,u_N])" }, "(in3[2,u_i0,1,u_*])");
        // x + 0 = x.
        addUnitTestRule(m, { "(in[1,u_N])" }, "(in3[1,u_i0,1,u_+])");
        // The inputs of the product exchanged.
        addUnitTestRule(m, { "(in3[1,2,3,u_*])" }, "(in3[2,1,3,u_*])");
        // A rule with two informative premises.
        addUnitTestRule(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" }, "(in2[1,5,u_s])");
        // The same two premises behind a typing, and a typing with one unit fact.
        addUnitTestRule(m, { "(in[1,u_N])", "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" }, "(in2[5,1,u_s])");
        addUnitTestRule(m, { "(in[1,u_N])", "(in3[1,u_i0,u_i0,u_*])" }, "(in2[1,u_i0,u_s])");
        // The block's own knowledge: a rule that names an object of the block
        // in its head, and one that names an object in a premise.
        addUnitTestRule(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" }, "(in2[1,5,u_c])");
        addUnitTestRule(m, { "(in3[1,u_i0,u_i0,u_*])", "(in3[u_b,u_i0,2,u_+])" }, "(in2[1,1,u_s])");
        return rows;
    }

    // A join atom from a predicate and its arguments: an argument from 0 on
    // is a variable, an argument below 0 the fixed name of the negated id.
    gl::JoinAtom unitTestAtom(gl::NameId name, std::initializer_list<int32_t> arguments, int32_t negation = 0) {
        gl::JoinAtom atom{};
        atom.nameId = name;
        atom.negation = negation;
        atom.arity = static_cast<int32_t>(arguments.size());
        int32_t k = 0;
        for (const int32_t argument : arguments) {
            if (argument < 0) {
                atom.variable[k] = -1;
                atom.fixedId[k] = -argument;
            } else {
                atom.variable[k] = argument;
            }
            ++k;
        }
        return atom;
    }

    // A frame with one anchor row `100[11,12,13]` (the set, zero, an
    // operator), `in` as 50 and `=` as 51.
    gl::JoinUnitFrame unitTestFrame() {
        gl::JoinUnitFrame frame;
        frame.membership = 50;
        frame.equality = 51;
        gl::JoinRow anchor{};
        anchor.nameId = 100;
        anchor.arity = 3;
        for (int32_t a = 0; a < 3; ++a) {
            anchor.arg[a] = 11 + a;
            frame.anchorArgs[a] = 11 + a;
            frame.anchorNames[a] = 11 + a;
        }
        frame.anchorRows[0] = anchor;
        frame.anchorRowCount = 1;
        frame.anchorArgCount = 3;
        return frame;
    }

} // namespace

// A rule at the storage cap compiles into its head record and fires with its
// history: 64 successor premises over the fixed name c imply a sum over d,
// and the firing's history line holds the rule and all 64 premises, 65
// dependencies, the cap of one history line
// (D-1107). Each premise binds its new variable,
// and the short premises keep the rule's text inside one 2,048-byte page of
// the interners.
TEST(join_firing, a_sixty_four_premise_firing_writes_its_history_line_with_all_premises) {
    constexpr int32_t kPremises = gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    ASSERT_EQ(gl::ExecutionParameters::kMaxOriginDeps, kPremises + 1);
    std::string rule = "(>[1,2](in2[1,2,u_c])";
    for (int32_t k = 2; k <= kPremises; ++k)
        rule += "(>[" + std::to_string(k + 1) + "](in2[" + std::to_string(k) + "," + std::to_string(k + 1) + ",u_c])";
    rule += "(in3[1,2," + std::to_string(kPremises + 1) + ",u_d])" + std::string(kPremises, ')');
    ASSERT_TRUE(rule.size() < 2048u);
    std::vector<std::string> facts;
    for (int32_t k = 1; k <= kPremises; ++k)
        facts.push_back("(in2[a" + std::to_string(k) + ",a" + std::to_string(k + 1) + ",c])");
    const std::string head = "(in3[a1,a2,a" + std::to_string(kPremises + 1) + ",d])";

    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    JoinModeOn joinOn;
    struct ScopedHistoryMode {
        bool prev = gl::history_mode::enabled();
        ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
    } restoreHistory;
    gl::history_mode::setEnabled(true);
    gl::Memory& m = ea.body;
    installLocal(ea, rule);
    int32_t headRecords = 0;
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        m.joinRules.copyData(r, bytes.data());
        const gl::LmvBlobView view(bytes.data(), r.dataLength);
        if (view.isMarker() || view.ordis2Demand()) continue;
        ++headRecords;
        ASSERT_EQ(r.premiseCount, kPremises);
        ASSERT_EQ(r.variableCount, kPremises + 1);
    }
    ASSERT_EQ(headRecords, 1);

    for (const std::string& fact : facts) addRow(m, fact.c_str(), true, true, false);
    gl::tests::admitEveryStatementShape(m);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> doomLine{ gl::kNoDoomLine };
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    join.fireBlock(m, 0u, pages, doomLine);
    gl::genScratchArenas().forSlot(0).releaseAll();
    pages.seal();
    int32_t records = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!gl::equalSpans(gl::StrSpan(r.rplExpr2), gl::StrSpan(head))) return;
        ++records;
        ASSERT_EQ(r.originDeps.size(), static_cast<int32_t>(kPremises + 1));
    });
    ASSERT_EQ(records, 1);

    gl::SealedPageSet* const parts[1] = { &pages };
    ea.ruleEvaluator.applyFiringRecords(m, parts, 1);
    int32_t lines = 0;
    for (const auto& row : gl::decodeInternalMailOrigins(m.sameIterationInternalMail, m.originInterner)) {
        if (row.first.original != head || row.first.validityName != "main") continue;
        for (const auto& line : row.second) {
            if (line.first != "implication") continue;
            ++lines;
            ASSERT_EQ(line.second.size(), static_cast<std::size_t>(kPremises + 1));
            std::set<std::string> cited;
            for (std::size_t k = 1; k < line.second.size(); ++k) cited.insert(line.second[k].original);
            ASSERT_TRUE(cited == std::set<std::string>(facts.begin(), facts.end()));
        }
    }
    ASSERT_EQ(lines, 1);
    m.sameIterationInternalMail.clear();
    pages.freePages();
}

namespace {

    gl::IntEncodedExpr addScopedRow(gl::Memory& m, const char* text, const char* scope,
                                    bool local, bool fresh, bool mail,
                                    int32_t maxIteration = -1, int32_t itArgIdx = -1,
                                    int16_t itVal = -1) {
        gl::IntEncodedExpr e = gl::encodeExpression(sp(text), sp(scope), m.nameMap);
        e.maxIteration = maxIteration;
        if (itArgIdx >= 0 && itArgIdx < e.arity) e.argIteration[itArgIdx] = itVal;
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                    gl::StatementFlags{ true, false });
        if (local) m.intLocalEncodedStatements.push_back(e);
        if (fresh) m.intLocalEncodedStatementsDelta.push_back(e);
        if (mail) m.intExternalStatements.push_back(e);
        return e;
    }

} // namespace

// When intEncodedStatements exceeds the request window, main-scope rows take
// priority over speculative sub-scopes while preserving statement order inside
// each tier.
TEST(join_firing, rows_prioritize_main_scope_under_request_window) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    addScopedRow(m, "(=[a,b])", "main_boundary_hypo_a", true, false, false);  // statement 0
    addScopedRow(m, "(=[a,c])", "main_boundary_hypo_a", true, false, false);  // statement 1
    addScopedRow(m, "(=[b,c])", "main", true, false, false);                  // statement 2
    addScopedRow(m, "(=[c,d])", "main", true, false, false);                  // statement 3
    ea.parameters.join_reflexivity = false;
    ea.parameters.join_canonical_rows = false;
    ea.parameters.join_request_limits = true;

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);

    ea.parameters.maxNumberFilteredStatements = 2;
    gl::JoinBlockRows mainOnly;
    join.buildRows(m, genArena, mainOnly);
    ASSERT_EQ(mainOnly.count, 2);
    ASSERT_EQ(rowOfSource(mainOnly, 0), -1);
    ASSERT_EQ(rowOfSource(mainOnly, 1), -1);
    ASSERT_TRUE(rowOfSource(mainOnly, 2) >= 0);
    ASSERT_TRUE(rowOfSource(mainOnly, 3) >= 0);

    ea.parameters.maxNumberFilteredStatements = 3;
    gl::JoinBlockRows mainPlusOne;
    join.buildRows(m, genArena, mainPlusOne);
    ASSERT_EQ(mainPlusOne.count, 3);
    ASSERT_TRUE(rowOfSource(mainPlusOne, 0) >= 0);
    ASSERT_EQ(rowOfSource(mainPlusOne, 1), -1);
    ASSERT_TRUE(rowOfSource(mainPlusOne, 2) >= 0);
    ASSERT_TRUE(rowOfSource(mainPlusOne, 3) >= 0);

    ea.parameters.maxNumberFilteredStatements = 4;
    gl::JoinBlockRows allRows;
    join.buildRows(m, genArena, allRows);
    ASSERT_EQ(allRows.count, 4);
    genArena.popTo(mark);
}

// A unit law is a rule over the anchor, typings and equalities that fix a
// variable to an anchor argument; a rule with one further positive premise
// carries a unit law over. A rule that names another object of the block,
// a head that is a typing, an equality or negated, a head variable without
// a typing, a law without a variable and a rule with two further premises
// are not read.
TEST(join_firing, a_unit_law_is_a_rule_over_the_anchor_typings_and_fixed_constants) {
    const gl::JoinUnitFrame frame = unitTestFrame();
    gl::JoinUnitRule rule;
    {
        ASSERT_EQ(frame.anchorArgIndex(12), 1);
        ASSERT_EQ(frame.anchorArgIndex(99), -1);
        ASSERT_TRUE(frame.isAnchorPredicate(100));
        ASSERT_FALSE(frame.isAnchorPredicate(60));
        // The anchor binds 0, 1, 2; x (3) is typed: P(x, zero, zero, operator).
        const gl::JoinAtom premises[2] = { unitTestAtom(100, { 0, 1, 2 }), unitTestAtom(50, { 3, 0 }) };
        ASSERT_TRUE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 3, 1, 1, 2 }), frame, rule));
        ASSERT_EQ(rule.informative, 0);
        ASSERT_EQ(rule.head.variable[0], 3);
        ASSERT_EQ(rule.head.variable[1], -1);
        ASSERT_EQ(rule.head.fixedId[1], 12);
        ASSERT_EQ(rule.head.fixedId[2], 12);
        ASSERT_EQ(rule.head.fixedId[3], 13);
        // The same head over a name that is no anchor argument is no law.
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 3, -99, 1, 2 }), frame, rule));
        // Nor is a negated head, a typing, an equality, or a head whose variable has no typing.
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 3, 1, 1, 2 }, 1), frame, rule));
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(50, { 3, 0 }), frame, rule));
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(51, { 3, 1 }), frame, rule));
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 4, 1, 1, 2 }), frame, rule));
        // A law without a variable states a fact of the constants.
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 1, 1, 1, 2 }), frame, rule));
    }
    {
        // z = zero, x in N, z in N give P(x, zero, z, operator): z is zero.
        const gl::JoinAtom premises[3] = { unitTestAtom(51, { 0, -12 }), unitTestAtom(50, { 1, -11 }),
                                           unitTestAtom(50, { 0, -11 }) };
        ASSERT_TRUE(gl::JoinFiring::readUnitRule(premises, 3, unitTestAtom(60, { 1, -12, 0, -13 }), frame, rule));
        ASSERT_EQ(rule.informative, 0);
        ASSERT_EQ(rule.head.variable[0], 1);
        ASSERT_EQ(rule.head.variable[2], -1);
        ASSERT_EQ(rule.head.fixedId[2], 12);
    }
    {
        // One further premise: P(x, y, z, operator) gives P(y, x, z, operator).
        const gl::JoinAtom premises[2] = { unitTestAtom(100, { 0, 1, 2 }), unitTestAtom(60, { 3, 4, 5, 2 }) };
        ASSERT_TRUE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(60, { 4, 3, 5, 2 }), frame, rule));
        ASSERT_EQ(rule.informative, 1);
        ASSERT_EQ(rule.premise.variable[0], 3);
        ASSERT_EQ(rule.premise.fixedId[3], 13);
        ASSERT_EQ(rule.head.variable[0], 4);
        // A negated further premise carries nothing over.
        const gl::JoinAtom negated[2] = { unitTestAtom(100, { 0, 1, 2 }), unitTestAtom(60, { 3, 4, 5, 2 }, 1) };
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(negated, 2, unitTestAtom(60, { 4, 3, 5, 2 }), frame, rule));
    }
    {
        // Two further premises.
        const gl::JoinAtom premises[2] = { unitTestAtom(60, { 0, 1, 2, -13 }), unitTestAtom(61, { 2, 3 }) };
        ASSERT_FALSE(gl::JoinFiring::readUnitRule(premises, 2, unitTestAtom(62, { 0, 3 }), frame, rule));
    }
}

// A rule with one informative premise gives a pattern from a pattern when
// its premise holds for every instance of the pattern.
TEST(join_firing, a_one_premise_rule_carries_a_unit_pattern_over) {
    gl::JoinAtom pattern = unitTestAtom(60, { 7, -12, -12, -13 });
    gl::JoinFiring::canonicalUnitPattern(pattern);
    ASSERT_EQ(pattern.variable[0], 0);
    gl::JoinUnitRule exchange;
    exchange.informative = 1;
    exchange.premise = unitTestAtom(60, { 3, 4, 5, -13 });
    exchange.head = unitTestAtom(60, { 4, 3, 5, -13 });
    gl::JoinAtom out;
    ASSERT_TRUE(gl::JoinFiring::unitPatternOfRule(pattern, exchange, out));
    ASSERT_EQ(out.variable[0], -1);
    ASSERT_EQ(out.fixedId[0], 12);
    ASSERT_EQ(out.variable[1], 0);
    ASSERT_EQ(out.fixedId[2], 12);
    // A fixed name of the premise the pattern does not have: no instance.
    exchange.premise = unitTestAtom(60, { 3, 4, 5, -11 });
    ASSERT_FALSE(gl::JoinFiring::unitPatternOfRule(pattern, exchange, out));
    // A premise that repeats a variable holds only where the pattern repeats its argument.
    gl::JoinUnitRule diagonal;
    diagonal.informative = 1;
    diagonal.premise = unitTestAtom(61, { 0, 0 });
    diagonal.head = unitTestAtom(62, { 0, 1 });
    gl::JoinAtom twoVariables = unitTestAtom(61, { 0, 1 });
    ASSERT_FALSE(gl::JoinFiring::unitPatternOfRule(twoVariables, diagonal, out));
    gl::JoinAtom oneVariable = unitTestAtom(61, { 0, 0 });
    ASSERT_TRUE(gl::JoinFiring::unitPatternOfRule(oneVariable, diagonal, out));
    // The head's own typed variable is a second variable of the result.
    ASSERT_EQ(out.nameId, 62);
    ASSERT_EQ(out.variable[0], 0);
    ASSERT_EQ(out.variable[1], 1);
}

// A row is a unit fact when its names fit a pattern: the pattern's fixed
// names, and one name for one variable.
TEST(join_firing, a_row_is_a_unit_fact_when_it_is_an_instance_of_a_pattern) {
    gl::JoinAtom pattern = unitTestAtom(60, { 0, -12, 0, -13 });
    const gl::NameId fixed[4] = { 0, 12, 0, 13 };
    const gl::NameId instance[4] = { 7, 12, 7, 13 };
    const gl::NameId otherConstant[4] = { 7, 14, 7, 13 };
    const gl::NameId twoNames[4] = { 7, 12, 8, 13 };
    ASSERT_TRUE(gl::JoinFiring::rowIsUnitFact(pattern, instance, fixed));
    ASSERT_FALSE(gl::JoinFiring::rowIsUnitFact(pattern, otherConstant, fixed));
    ASSERT_FALSE(gl::JoinFiring::rowIsUnitFact(pattern, twoNames, fixed));
}

// The rows of a block: the anchor and the typings are frame rows; the
// instances of x * 0 = 0 (a law with an equality that fixes a variable),
// of 0 * x = 0 (carried over by the exchange rule) and of x + 0 = x are
// unit facts; a product and a sum of other names are neither. With the
// switch off nothing is flagged.
TEST(join_firing, unit_rows_are_the_instances_of_the_blocks_unit_laws) {
    gl::tests::ProverFixture ea("Peano");
    const UnitBlock block = buildUnitBlock(ea);
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    const int frame = gl::JoinFiring::kRowFrame;
    const int unit = gl::JoinFiring::kRowUnit;
    for (const bool on : { true, false }) {
        ea.parameters.unit_facts_alone_fire_nothing = on;
        const gl::ArenaOffset mark = arena.cursor();
        gl::JoinPreparedBlock prepared;
        join.prepareBlock(m, arena, prepared);
        const auto marks = [&](int32_t source) {
            return prepared.rows.flags[rowOfSource(prepared.rows, source)] & (frame | unit);
        };
        ASSERT_EQ(prepared.rows.unitRows, on);
        ASSERT_EQ(marks(block.anchor), on ? frame : 0);
        ASSERT_EQ(marks(block.typing), on ? frame : 0);
        ASSERT_EQ(marks(block.zeroRight), on ? unit : 0);
        ASSERT_EQ(marks(block.zeroLeft), on ? unit : 0);
        ASSERT_EQ(marks(block.neutral), on ? unit : 0);
        ASSERT_EQ(marks(block.product), 0);
        ASSERT_EQ(marks(block.sum), 0);
        ASSERT_EQ(marks(block.sumAtZero), 0);
        arena.popTo(mark);
    }
}

// A binding whose two informative premises are both unit facts is not
// fired; a unit fact with another fact fires, and so do two other facts.
// With the switch off every binding fires.
TEST(join_firing, unit_facts_alone_fire_nothing) {
    for (const bool on : { true, false }) {
        gl::tests::ProverFixture ea("Peano");
        buildUnitBlock(ea);
        ea.parameters.unit_facts_alone_fire_nothing = on;
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(ea.body, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        const std::size_t one = 1;
        ASSERT_EQ(keys.count("H (in2[a,f,s])@main"), one);
        ASSERT_EQ(keys.count("H (in2[a,e,s])@main"), one);
        ASSERT_EQ(keys.count("H (in2[a,b,s])@main"), on ? std::size_t{ 0 } : one);
        ASSERT_EQ(keys.count("H (in2[i0,b,s])@main"), on ? std::size_t{ 0 } : one);
        // A typing is no informative premise: behind it the two unit facts
        // still fire nothing, and one unit fact fires.
        ASSERT_EQ(keys.count("H (in2[b,a,s])@main"), on ? std::size_t{ 0 } : one);
        ASSERT_EQ(keys.count("H (in2[f,a,s])@main"), one);
        ASSERT_EQ(keys.count("H (in2[a,i0,s])@main"), one);
        // A rule that names an object of the block fires on the same unit
        // facts: in its head (c), or in a premise (b).
        ASSERT_EQ(keys.count("H (in2[a,b,c])@main"), one);
        ASSERT_EQ(keys.count("H (in2[i0,b,c])@main"), one);
        ASSERT_EQ(keys.count("H (in2[a,a,s])@main"), one);
    }
}

// A rule names no object but the anchor's when every fixed name of its
// premises is an anchor argument and every fixed name of its head that the
// block holds is one; the head is read as text, a flat atom or not.
TEST(join_firing, a_rule_names_anchor_arguments_only) {
    gl::tests::ProverFixture ea("Peano");
    gl::NameMap& names = ea.body.nameMap;
    const gl::NameId zero = names.encode(sp("i0"));
    const gl::NameId successor = names.encode(sp("s"));
    const gl::NameId object = names.encode(sp("b"));
    const gl::NameId anchorArgs[] = { names.encode(sp("N")), zero, successor };
    gl::JoinAtom premises[2];
    premises[0] = unitTestAtom(60, { 0, -zero, -zero });
    premises[1] = unitTestAtom(61, { 1, -zero, 1 });
    const auto anchorOnly = [&](const char* head) {
        return gl::JoinFiring::ruleNamesAnchorOnly(premises, 2, sp(head), names, anchorArgs, 3);
    };
    ASSERT_TRUE(anchorOnly("(in2[1,2,u_s])"));
    // An object of the block in the head, at the first position too and
    // under a repeated prefix; a name the block does not hold is none.
    ASSERT_FALSE(anchorOnly("(in2[1,2,u_b])"));
    ASSERT_FALSE(anchorOnly("(in2[u_b,1,u_s])"));
    ASSERT_FALSE(anchorOnly("(in2[1,2,u_u_b])"));
    ASSERT_TRUE(anchorOnly("(in2[u_i0,1,u_s])"));
    ASSERT_TRUE(anchorOnly("(in2[1,2,u_notheld])"));
    // A head that is no flat atom is read the same way.
    ASSERT_TRUE(anchorOnly("!(>[3](in[3,u_N])!(in2[1,3,u_s]))"));
    ASSERT_FALSE(anchorOnly("!(>[3](in[3,u_N])!(in2[1,3,u_b]))"));
    // An object of the block in a premise.
    premises[1] = unitTestAtom(61, { -object, -zero, 1 });
    ASSERT_FALSE(anchorOnly("(in2[1,2,u_s])"));
}

// A binding of a head rule or non-goal marker stands on unit facts alone when
// its informative rows are two or more and all are unit facts. One unit fact,
// a row that is no unit fact, and an `ordis2Demand`/`goalDemand`/`goalBacktrack`
// record do not.
TEST(join_firing, unit_facts_alone_are_two_unit_rows_under_a_head_rule) {
    using J = gl::JoinFiring;
    uint8_t flags[4] = { static_cast<uint8_t>(J::kRowFrame), static_cast<uint8_t>(J::kRowUnit),
                         static_cast<uint8_t>(J::kRowUnit | J::kRowLocal), static_cast<uint8_t>(J::kRowLocal) };
    gl::JoinBlockRows rows;
    rows.flags = flags;
    rows.count = 4;
    rows.unitRows = true;
    gl::JoinRuleView rule;
    rule.premiseCount = 3;
    rule.premises[0] = unitTestAtom(50, { 0, -11 });
    rule.premises[1] = unitTestAtom(60, { 0, -12 });
    rule.premises[2] = unitTestAtom(60, { 1, -12 });
    rule.headRule = true;
    const int32_t twoUnits[3] = { 0, 1, 2 };
    const int32_t oneUnitOneReflexive[3] = { 0, 1, gl::kJoinReflexiveRow };
    const int32_t oneUnitOneFrame[3] = { 0, 1, 0 };
    const int32_t unitAndOther[3] = { 0, 1, 3 };
    ASSERT_TRUE(J::unitFactsAlone(rule, twoUnits, rows));
    ASSERT_FALSE(J::unitFactsAlone(rule, oneUnitOneReflexive, rows));
    ASSERT_FALSE(J::unitFactsAlone(rule, oneUnitOneFrame, rows));
    ASSERT_FALSE(J::unitFactsAlone(rule, unitAndOther, rows));
    // A non-goal admission marker is refused on two unit facts too, but fires
    // when at least one informative premise is not a unit fact.
    rule.headRule = false;
    rule.markerRule = true;
    ASSERT_TRUE(J::unitFactsAlone(rule, twoUnits, rows));
    ASSERT_FALSE(J::unitFactsAlone(rule, oneUnitOneFrame, rows));
    ASSERT_FALSE(J::unitFactsAlone(rule, unitAndOther, rows));
    // An `ordis2Demand`, `goalDemand`, or `goalBacktrack` record is never refused.
    rule.markerRule = false;
    ASSERT_FALSE(J::unitFactsAlone(rule, twoUnits, rows));
}

// End-to-end join gate for markers on unit facts: an anchor-only admission
// marker (`RuleJustification::none`) is refused when all >= 2 informative
// premises are unit facts and still fires when one premise is non-unit; a
// `goalDemand` marker, an `ordis2Demand` record, and a block-local marker
// naming a non-anchor object (`u_c`) still fire on two unit facts.
TEST(join_firing, unit_facts_alone_refuse_anchor_only_markers_but_keep_goal_demands) {
    const auto addMarkerOrDemand = [](gl::Memory& m, std::initializer_list<const char*> premises,
                                      const char* head, bool isMarker, bool isOrdis2Demand,
                                      gl::RuleJustification justification) {
        gl::IntEncodedExpr encoded[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t count = 0;
        std::string text;
        for (const char* premise : premises) {
            encoded[count++] = gl::encodeExpression(sp(premise), sp("main"), m.nameMap);
            text += std::string("(>[]") + premise;
        }
        text += head;
        text += std::string(static_cast<std::size_t>(count), ')');
        const int32_t headId = m.ruleInterner.encode(sp(head));
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(text));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        using Store = gl::JoinRuleStore;
        gl::appendJoinRule(m.joinRules, encoded, count, headId, isMarker, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, justification, false, true,
            false, isOrdis2Demand, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
            Store::kPoolAll | Store::kPoolLocal | Store::kPoolNewLocal,
            gl::packRuleOwner(original, gl::NameMap::MAIN_ID));
    };

    for (const bool on : { true, false }) {
        gl::tests::ProverFixture ea("Peano");
        buildUnitBlock(ea);
        ea.parameters.unit_facts_alone_fire_nothing = on;
        gl::Memory& m = ea.body;
        // Anchor-only admission marker (`none` justification) on two informative premises.
        addMarkerOrDemand(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" },
            "(in3[1,marker,5,u_+])", /*isMarker=*/true, /*isOrdis2Demand=*/false,
            gl::RuleJustification::none);
        // `goalDemand` marker with the same premises (exempt).
        addMarkerOrDemand(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" },
            "(in3[marker,1,5,u_+])", /*isMarker=*/true, /*isOrdis2Demand=*/false,
            gl::RuleJustification::goalDemand);
        // `ordis2Demand` record with the same premises (exempt).
        addMarkerOrDemand(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" },
            "(in2[1,5,u_i1])", /*isMarker=*/false, /*isOrdis2Demand=*/true,
            gl::RuleJustification::none);
        // Block-local marker naming non-anchor object `u_c` in its head (exempt).
        addMarkerOrDemand(m, { "(in3[1,2,3,u_*])", "(in3[4,3,5,u_+])" },
            "(in3[1,marker,5,u_c])", /*isMarker=*/true, /*isOrdis2Demand=*/false,
            gl::RuleJustification::none);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.fireBlock(m, 0u, pages, line);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();

        const std::size_t one = 1;
        // Anchor-only marker: blocked on (zeroRight, neutral) -> (a, b), fires on (zeroRight, sumAtZero) -> (a, f).
        ASSERT_EQ(keys.count("M (in3[a,marker,b,+])@main"), on ? std::size_t{ 0 } : one);
        ASSERT_EQ(keys.count("M (in3[a,marker,f,+])@main"), one);
        // `goalDemand`, `ordis2Demand`, and block-local `u_c` marker all fire even on two unit facts.
        ASSERT_EQ(keys.count("M (in3[marker,a,b,+])@main"), one);
        ASSERT_EQ(keys.count("D (in2[a,b,i1])@main"), one);
        ASSERT_EQ(keys.count("M (in3[a,marker,b,c])@main"), one);
    }
}

// A theorem of the store is a unit law of the block when the block has its
// anchor row: the anchor premise's variables take that row's arguments. A
// store side that fires no theorem gives no law.
TEST(join_firing, unit_laws_are_also_read_from_the_theorem_store) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::ProverFixture storeFixture("Peano");
    incubatorJoinSetting(ea);
    gl::Memory& m = ea.body;
    // The block's ids differ from the store's for the same names.
    m.nameMap.encode(sp("zzunitfillerone"));
    m.nameMap.encode(sp("zzunitfillertwo"));
    ASSERT_TRUE(m.nameMap.encode(sp("AnchorPeano")) != storeFixture.body.nameMap.encode(sp("AnchorPeano")));
    addUnitTestRow(m, "(AnchorPeano[N,i0,s,+,*,i1])");
    addUnitTestRow(m, "(in[a,N])");
    const int32_t neutral = addUnitTestRow(m, "(in3[a,i0,a,+])");
    const int32_t other = addUnitTestRow(m, "(in3[a,i0,b,+])");
    // "x in N gives x + 0 = x" under its anchor premise, in the store's names.
    addUnitTestRule(storeFixture.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(in3[7,2,7,4])");
    gl::StoreSide side;
    side.pool = gl::JoinRuleStore::kPoolAll;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = arena.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    const int unit = gl::JoinFiring::kRowUnit;
    gl::JoinBlockRows rows;
    join.buildRows(m, arena, rows);
    join.markUnitRows(m, &storeFixture.body, side, arena, rows);
    ASSERT_TRUE(rows.unitRows);
    // The anchor row's arguments are kept for the firing gate.
    ASSERT_EQ(rows.unitAnchorArgCount, 6);
    ASSERT_EQ(rows.unitAnchorArgs[0], m.nameMap.lookup(sp("N")));
    ASSERT_EQ(rows.unitAnchorArgs[1], m.nameMap.lookup(sp("i0")));
    ASSERT_EQ(rows.flags[rowOfSource(rows, neutral)] & unit, unit);
    ASSERT_EQ(rows.flags[rowOfSource(rows, other)] & unit, 0);
    gl::JoinBlockRows again;
    join.buildRows(m, arena, again);
    join.markUnitRows(m, &storeFixture.body, gl::StoreSide{}, arena, again);
    ASSERT_FALSE(again.unitRows);
    arena.popTo(mark);
}

// A row below `main` is read like a row at `main`: with the anchor's zero
// it is a unit fact, with other names it is none.
TEST(join_firing, a_row_below_main_is_a_unit_fact_like_a_row_at_main) {
    gl::tests::ProverFixture ea("Peano");
    buildUnitBlock(ea);
    gl::Memory& m = ea.body;
    const auto rowAt = [&](const char* text, const char* scope) {
        gl::IntEncodedExpr e = gl::encodeExpression(sp(text), sp(scope), m.nameMap);
        e.maxIteration = -1;
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId }, gl::StatementFlags{ true, false });
        m.intLocalEncodedStatements.push_back(e);
        return m.intEncodedStatements.size() - 1;
    };
    const int32_t zeroBelow = rowAt("(in3[c,i0,i0,*])", "main_boundary_case");
    const int32_t otherBelow = rowAt("(in3[c,d,e,*])", "main_boundary_case");
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = arena.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinPreparedBlock prepared;
    join.prepareBlock(m, arena, prepared);
    const int unit = gl::JoinFiring::kRowUnit;
    ASSERT_EQ(prepared.rows.flags[rowOfSource(prepared.rows, zeroBelow)] & unit, unit);
    ASSERT_EQ(prepared.rows.flags[rowOfSource(prepared.rows, otherBelow)] & unit, 0);
    arena.popTo(mark);
}

TEST(join_firing, registry_count_and_generation_starts_track_pool_resets) {
    gl::tests::GatedOrCopyRegistryFixture::clear();
    auto& reg = gl::GatedOrCopyRegistry::instance();
    ASSERT_EQ(reg.count(), 0);
    ASSERT_TRUE(reg.add(sp("(>[1](in[1,u_A])(in[1,u_B]))"),
                        sp("(>[1](in[1,u_A])(in[1,u_B]))"),
                        sp("(in[1,u_A])"), sp("(implication0[])")));
    ASSERT_EQ(reg.count(), 1);
    gl::tests::GatedOrCopyRegistryFixture::clear();

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    ASSERT_EQ(store.deltaGenerationStart, 0);
    ASSERT_EQ(store.workingGenerationStart, 0);

    gl::JoinAtom atom{};
    atom.nameId = 1;
    atom.arity = 1;
    const char blob[1] = { 1 };
    const int32_t r0 = store.append(&atom, 1, 1, blob, 1, 1, gl::NameMap::MAIN_ID,
                                    gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolNewLocal, 1);
    ASSERT_EQ(r0, 0);
    store.resetPool(gl::JoinRuleStore::kPoolNewLocal);
    ASSERT_EQ(store.deltaGenerationStart, 1);
    const int32_t r1 = store.append(&atom, 1, 1, blob, 1, 2, gl::NameMap::MAIN_ID,
                                    gl::JoinRuleStore::kPoolMailed, 2);
    ASSERT_EQ(r1, 1);
    store.resetPool(gl::JoinRuleStore::kPoolMailed);
    ASSERT_EQ(store.workingGenerationStart, 2);
    store.clear();
    ASSERT_EQ(store.deltaGenerationStart, 0);
    ASSERT_EQ(store.workingGenerationStart, 0);
    store.release();
    ASSERT_EQ(store.deltaGenerationStart, 0);
    ASSERT_EQ(store.workingGenerationStart, 0);
}

TEST(join_firing, sync_rule_index_meta_caches_heads_and_refreshes_registries) {
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const gl::tests::BracketLemmaRegistryGuard bracketGuard;
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();

    const gl::IntEncodedExpr p1 = gl::encodeExpression(sp("(in[x,A])"), sp("main"), m.nameMap);
    const int lv[1] = { 0 };
    const int32_t implGated = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(in[1,u_B]))"));
    const int32_t headKnown = m.ruleInterner.encode(sp("(in[1,u_B])"));
    const int32_t headUnknown = m.ruleInterner.encode(sp("(in[1,u_NeverMinted])"));
    const int32_t headCompound = m.ruleInterner.encode(sp("(>(in[1,u_B])(in[1,u_C]))"));
    const int32_t implBt = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(in[1,u_Bt]))"));

    m.nameMap.encode(sp("B"));
    const int32_t idxHeadKnown = gl::appendJoinRule(
        m.joinRules, &p1, 1, headKnown, false, nullptr, 0, nullptr, 0,
        implGated, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
        false, true, false, false, 10, genArena, gl::JoinRuleStore::kPoolAll, 10);
    const int32_t idxHeadUnknown = gl::appendJoinRule(
        m.joinRules, &p1, 1, headUnknown, false, nullptr, 0, nullptr, 0,
        implGated, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
        false, true, false, false, 11, genArena, gl::JoinRuleStore::kPoolAll, 11);
    const int32_t idxHeadCompound = gl::appendJoinRule(
        m.joinRules, &p1, 1, headCompound, false, nullptr, 0, nullptr, 0,
        implGated, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
        false, true, false, false, 12, genArena, gl::JoinRuleStore::kPoolAll, 12);
    const int32_t idxBt = gl::appendJoinRule(
        m.joinRules, &p1, 1, headKnown, false, nullptr, 0, nullptr, 0,
        implBt, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::goalBacktrack,
        false, false, false, true, 13, genArena, gl::JoinRuleStore::kPoolAll, 13);
    const int32_t idxMarkerGoal = gl::appendJoinRule(
        m.joinRules, &p1, 1, headKnown, true, nullptr, 0, nullptr, 0,
        implBt, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::goalDemand,
        false, false, false, false, 14, genArena, gl::JoinRuleStore::kPoolAll, 14);
    const int32_t idxDemandNormal = gl::appendJoinRule(
        m.joinRules, &p1, 1, headKnown, false, nullptr, 0, nullptr, 0,
        implBt, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::none,
        false, false, false, true, 15, genArena, gl::JoinRuleStore::kPoolAll, 15);
    genArena.popTo(mark);

    gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
    ASSERT_TRUE(m.lbMemory.ownJoinRuleIndex.hasMetaFor(m.joinRules));
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaCount(), m.joinRules.rules.size());

    const gl::JoinRuleStaticMeta& m0 = m.lbMemory.ownJoinRuleIndex.metaAt(idxHeadKnown);
    ASSERT_EQ(m0.isHeadRule, 1);
    ASSERT_EQ(m0.requiresPure, 0);
    ASSERT_EQ(m0.headParsed, 1);
    ASSERT_EQ(m0.gatedEntry, -1);
    ASSERT_EQ(m0.isBracketRule, 0);
    ASSERT_EQ(m0.headAtom.fixedId[1], m.nameMap.lookup(sp("B")));

    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxHeadUnknown).headParsed, 2);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxHeadCompound).headParsed, 0);

    const gl::JoinRuleStaticMeta& mBt = m.lbMemory.ownJoinRuleIndex.metaAt(idxBt);
    ASSERT_EQ(mBt.isHeadRule, 0);
    ASSERT_EQ(mBt.isGoalBacktrack, 1);
    ASSERT_EQ(mBt.requiresPure, 0);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxMarkerGoal).requiresPure, 0);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxDemandNormal).requiresPure, 1);

    // Late registry additions refresh existing head-rule metadata entries on re-sync.
    ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(
        sp("(>[1](in[1,u_A])(in[1,u_B]))"),
        sp("(>[1](in[1,u_A])(in[1,u_B]))"),
        sp("(in[1,u_A])"), sp("(implication0[])")));
    gl::BracketLemma lemma{};
    const gl::StrSpan brText = sp("(>[1](in[1,u_A])(in[1,u_B]))");
    lemma.textLength = brText.len;
    std::memcpy(lemma.text, brText.ptr, static_cast<std::size_t>(brText.len));
    ASSERT_TRUE(gl::BracketLemmaRegistry::instance().add(lemma));

    gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.indexedGatedCount(), gl::GatedOrCopyRegistry::instance().count());
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.indexedBracketCount(), gl::BracketLemmaRegistry::instance().count());
    ASSERT_GE(m.lbMemory.ownJoinRuleIndex.metaAt(idxHeadKnown).gatedEntry, 0);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxHeadKnown).isBracketRule, 1);
    ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(idxBt).gatedEntry, -1);

    m.lbMemory.ownJoinRuleIndex.markRawDirty();
    ASSERT_TRUE(m.lbMemory.ownJoinRuleIndex.hasRawChanges());

    // Direct check of TheoremStore::syncJoinRuleIndexes().
    int burst = 0;
    gl::TheoremStore tstore(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    std::string storeRuleText =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in[7,8])(in[8,7])))";
    ea.structuralCompiler.precompileStructuralOperators(storeRuleText);
    const std::string compact = ea.structuralCompiler.compileImplicationToCompact(storeRuleText);
    ea.definitions.syncStaticImage();
    tstore.install(m, gl::StrSpan(compact));
    tstore.syncJoinRuleIndexes();
    bool sawSyncedStore = false;
    tstore.forEachStoreBlock([&](const gl::Memory& sb) {
        ASSERT_TRUE(sb.lbMemory.ownJoinRuleIndex.hasMetaFor(sb.joinRules));
        sawSyncedStore = true;
    });
    ASSERT_TRUE(sawSyncedStore);
    tstore.clear();
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

TEST(join_firing, pred_slice_arg0_exact_tables_and_indexed_orders_match_binary_search) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    addRow(m, "(p0[])", true, false, false);
    for (int i = 0; i < 40; ++i) {
        const std::string stmt = "(r2[x" + std::to_string(i % 5) + ",y" + std::to_string(i % 8) + "])";
        addRow(m, stmt.c_str(), true, (i % 3 == 0), false);
    }
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(m.nameMap.lookup(sp("p0")), 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(m.nameMap.lookup(sp("r2")), 0));
    gl::tests::admitEveryStatementShape(m);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinPreparedBlock prepared;
    join.prepareBlock(m, genArena, prepared);

    ASSERT_TRUE(prepared.predSlices.slots != nullptr);
    ASSERT_TRUE(prepared.arg0Index.slots != nullptr);
    ASSERT_TRUE(prepared.exactRowIndex.slots != nullptr);
    ASSERT_GE(prepared.rows.orderCount, 1);
    ASSERT_TRUE(prepared.rows.orders[0].argSlots != nullptr);

    gl::JoinFiring::prebuildOrders(prepared);
    ASSERT_TRUE(prepared.ordersPrebuilt);
    for (int32_t o = 0; o < prepared.rows.orderCount; ++o) {
        ASSERT_TRUE(prepared.rows.orders[o].built);
    }

    gl::JoinRowTable indexed;
    indexed.rows = prepared.rows.rows;
    indexed.rowCount = prepared.rows.count;
    indexed.orders = prepared.rows.orders;
    indexed.orderCount = prepared.rows.orderCount;
    indexed.orderSkipRange = 1;
    indexed.predSlices = &prepared.predSlices;
    indexed.arg0Index = &prepared.arg0Index;

    gl::JoinRowTable plain;
    plain.rows = prepared.rows.rows;
    plain.rowCount = prepared.rows.count;
    plain.orders = prepared.rows.orders;
    plain.orderCount = prepared.rows.orderCount;
    plain.orderSkipRange = 1;

    gl::JoinAtom q2{};
    q2.nameId = m.nameMap.lookup(sp("r2"));
    q2.arity = 2;
    q2.variable[0] = 0;
    q2.variable[1] = -1;
    q2.fixedId[1] = m.nameMap.lookup(sp("y3"));
    gl::NameId binding[2] = { 0, 0 };
    const gl::JoinCandidates idxCands = indexed.bestCandidates(q2, binding);
    const gl::JoinCandidates refCands = plain.bestCandidates(q2, binding);
    ASSERT_EQ(idxCands.size(), refCands.size());
    for (int32_t i = 0; i < idxCands.size(); ++i) {
        ASSERT_EQ(idxCands.row(idxCands.first + i), refCands.row(refCands.first + i));
    }

    gl::JoinRow exactHit{};
    exactHit.nameId = q2.nameId;
    exactHit.arity = 2;
    exactHit.arg[0] = m.nameMap.lookup(sp("x2"));
    exactHit.arg[1] = m.nameMap.lookup(sp("y2"));
    const auto hitRange = prepared.exactRowIndex.find(exactHit);
    ASSERT_TRUE(hitRange.first < hitRange.second);
    exactHit.arg[1] = m.nameMap.lookup(sp("missing_tok"));
    const auto missRange = prepared.exactRowIndex.find(exactHit);
    ASSERT_EQ(missRange.first, missRange.second);
    genArena.popTo(mark);
}

TEST(join_firing, descend_candidate_cache_matches_uncached_including_reflexive) {
    gl::Memory m;
    const gl::NameId eqId = m.nameMap.encode(sp("="));
    const gl::NameId pId = m.nameMap.encode(sp("p"));
    const gl::NameId aId = m.nameMap.encode(sp("a"));
    const gl::NameId bId = m.nameMap.encode(sp("b"));
    const gl::NameId cId = m.nameMap.encode(sp("c"));

    std::vector<gl::JoinRow> rows(3);
    rows[0] = gl::JoinRow{ pId, 0, 2, { aId, bId }, 0 };
    rows[1] = gl::JoinRow{ pId, 0, 2, { bId, cId }, 1 };
    rows[2] = gl::JoinRow{ pId, 0, 2, { cId, aId }, 2 };
    std::sort(rows.begin(), rows.end(), gl::JoinRowTable::rowLess);

    gl::JoinAtom premises[3]{};
    premises[0].nameId = pId; premises[0].arity = 2; premises[0].variable[0] = 0; premises[0].variable[1] = 1;
    premises[1].nameId = eqId; premises[1].arity = 2; premises[1].variable[0] = 1; premises[1].variable[1] = 2;
    premises[2].nameId = pId; premises[2].arity = 2; premises[2].variable[0] = 2; premises[2].variable[1] = 3;

    auto collect = [&](const gl::JoinRowTable& tbl) {
        std::vector<std::string> out;
        struct Visitor {
            std::vector<std::string>& out;
            bool accept(int32_t, int32_t, int32_t) const { return true; }
            bool complete(const gl::NameId* binding, const int32_t* rowOf) const {
                out.push_back(std::to_string(binding[0]) + "," + std::to_string(binding[1]) + ","
                    + std::to_string(binding[2]) + "," + std::to_string(binding[3])
                    + "|" + std::to_string(rowOf[1]));
                return true;
            }
        } vis{ out };
        bool matched[3]{};
        gl::NameId binding[4]{};
        int32_t rowOf[3]{};
        gl::joinDescend(tbl, premises, 3, 0, matched, binding, rowOf, vis);
        return out;
    };

    gl::JoinRowTable cachedTbl;
    cachedTbl.rows = rows.data();
    cachedTbl.rowCount = static_cast<int32_t>(rows.size());
    cachedTbl.reflexiveNameId = eqId;

    gl::JoinRowTable tailEmpty;
    gl::JoinRowTable uncachedTbl = cachedTbl;
    uncachedTbl.next = &tailEmpty;

    ASSERT_TRUE(collect(cachedTbl) == collect(uncachedTbl));
    ASSERT_EQ(collect(cachedTbl).size(), static_cast<std::size_t>(3));
}

TEST(join_firing, depth_state_and_scope_table_handle_non_associative_if_and_request_limits) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    ea.parameters.join_request_limits = true;
    ea.parameters.maxLenHypoKey = 2;
    ea.parameters.maxNumberSecondaryVariables = 1;
    ea.parameters.maxNumberSecondaryVariablesOrint = 2;

    const char* const contraScope = "main_boundary_contradiction_!(q[a])";
    const char* const if1Scope = "main_boundary_contradiction_!(q[a])_boundary_if_(A[])";
    const char* const if2Scope = "main_boundary_contradiction_!(q[a])_boundary_if_(B[])";
    const char* const ifOrintScope = "main_boundary_contradiction_!(q[a])_boundary_if_(_orint_x)";
    const char* const hypo1Scope = "main_boundary_var0_a_hypo_(H1[])";
    const char* const hypo2Scope = "main_boundary_var0_a_hypo_(H2[])";
    const char* const orintScope = "main_boundary_orint_(or0[1,2])_((in[1,2]))";

    addScopedRow(m, "(p1[a])", if1Scope, true, true, false);
    addScopedRow(m, "(p2[b])", if2Scope, true, true, false);
    addScopedRow(m, "(p3[c])", contraScope, true, true, false);
    addScopedRow(m, "(AnchorPeano[N,z,s,p,m,i])", "main", true, true, false);
    addScopedRow(m, "(h1[a])", hypo1Scope, true, true, false);
    addScopedRow(m, "(h2[b])", hypo2Scope, true, true, false);
    addScopedRow(m, "(o1[it_0_lev_1_0,it_0_lev_1_1])", ifOrintScope, true, true, false);
    addScopedRow(m, "(o5[it_0_lev_1_0,it_0_lev_1_1,it_0_lev_1_2,it_0_lev_1_3,it_0_lev_1_4])",
                 orintScope, true, true, false);

    // 3-premise rule matching (p1[1]), (p2[2]), (p3[3]) -> (goalHit[1,2,3]) exercises non-associative
    // (_if_1, _if_2, contra) vs (contra, _if_1, _if_2): must join at contraScope, NEVER pruned early.
    const std::string nonAssocRule =
        "(>[1,2,3](p1[1])(>[](p2[2])(>[](p3[3])(goalHit[1,2,3]))))";
    installLocal(ea, nonAssocRule);
    // 1-premise rule staying in _orint_ succeeds under maxSecOrint == 2.
    installLocal(ea, "(>[1,2](o1[1,2])(okOrint[1]))");
    // 2-premise rule at _orint_ vs contraScope checks _orint_ widening dropback (maxSec == 1 rejects 2).
    installLocal(ea, "(>[1,2,3](o1[1,2])(>[](p3[3])(badWiden[1])))");
    // 5-witness row (secCount == 0xFF overflow) must fail maxSecOrint == 2 cleanly.
    installLocal(ea, "(>[1,2,3,4,5](o5[1,2,3,4,5])(badOverflow[1]))");
    // Rule bridging two different _hypo_ scopes must produce 0 records.
    installLocal(ea, "(>[1,2](h1[1])(>[](h2[2])(badHypo[1])))");
    // Anchor at main + hypo1 must succeed.
    installLocal(ea, "(>[1,2,3,4,5,6,7](AnchorPeano[1,2,3,4,5,6])(>[](h1[7])(okHypo[7])))");
    gl::tests::admitEveryStatementShape(m);
    gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinPreparedBlock prepared;
    join.prepareBlock(m, genArena, prepared);
    ASSERT_FALSE(prepared.scopeTable.overflow);
    ASSERT_TRUE(prepared.scopeTable.hasAnyIfScope);
    ASSERT_EQ(prepared.scopeTable.findIdx(m.nameMap.lookup(sp("not_a_scope"))), -1);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    join.firePreparedBlock(m, prepared, 0u, pages, line);
    pages.seal();

    const std::set<std::string> keys = recordKeys(pages);
    ASSERT_TRUE(keys.count("H (goalHit[a,b,c])@main_boundary_contradiction_!(q[a])") == 1);
    ASSERT_TRUE(keys.count("H (okOrint[it_0_lev_1_0])@main_boundary_contradiction_!(q[a])_boundary_if_(_orint_x)") == 1);
    ASSERT_TRUE(keys.count("H (badWiden[it_0_lev_1_0])@main_boundary_contradiction_!(q[a])") == 0);
    ASSERT_TRUE(keys.count("H (badOverflow[it_0_lev_1_0])@main_boundary_orint_(or0[1,2])_((in[1,2]))") == 0);
    ASSERT_TRUE(keys.count("H (okHypo[a])@main_boundary_var0_a_hypo_(H1[])") == 1);
    pages.freePages();
    genArena.popTo(mark);
}

TEST(join_firing, populate_verified_premises_and_drop_known_head_fast_path) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    ea.parameters.join_drop_known_heads = true;
    ea.parameters.compressor_mode = false;
    ea.parameters.join_skip_known_heads = false;
    gl::Memory& m = ea.body;

    addRow(m, "(in[a,b])", true, true, false);
    addRow(m, "(=[a,b])", true, true, false);  // already known non-goal at main -> dropped
    addRow(m, "(in[c,d])", true, true, false);
    addRow(m, "(=[c,d])", true, true, false);
    addRow(m, "!(=[c,d])", true, false, false); // keeps contradiction at main when primed
    m.primedForContradiction = true;
    installLocal(ea, "(>[1,2](in[1,2])(=[1,2]))");
    gl::tests::admitEveryStatementShape(m);

    // Direct test of populateVerifiedFiringPremises vs prepareFiringPremises.
    {
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        const gl::IntEncodedExpr* prems[1] = { &m.intEncodedStatements[0] };
        gl::FiringPremises fpRef, fpFast;
        ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prems, 1, ga, fpRef, false));
        gl::HashRuleEvaluator::populateVerifiedFiringPremises(
            m, prems, 1, gl::NameMap::MAIN_ID, true, -1, fpFast);
        ASSERT_EQ(fpFast.count, fpRef.count);
        ASSERT_EQ(fpFast.consensusValidityId, fpRef.consensusValidityId);
        ASSERT_TRUE(gl::equalSpans(fpFast.validityView, fpRef.validityView));
        ASSERT_EQ(fpFast.pure, fpRef.pure);
        ASSERT_EQ(fpFast.iteration, fpRef.iteration);
        ASSERT_EQ(fpFast.levelsReady, fpRef.levelsReady);
        ga.popTo(mark);
    }

    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    auto runFire = [&](bool withIndexMeta) {
        if (withIndexMeta) {
            gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        } else {
            m.lbMemory.ownJoinRuleIndex.clear();
        }
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        const std::set<std::string> res = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        return res;
    };

    const std::set<std::string> unindexedRes = runFire(false);
    const std::set<std::string> indexedRes = runFire(true);
    ASSERT_TRUE(unindexedRes == indexedRes);
    ASSERT_TRUE(indexedRes.count("H (=[a,b])@main") == 0);
    ASSERT_TRUE(indexedRes.count("H (=[c,d])@main") == 1);
}

TEST(join_firing, scope_overflow_closed_filters_goal_backtrack_and_registry_shrink_edges) {
    // 1. Registry-shrink refresh in syncRuleIndexMeta (2 -> 1 entries clears stale positive index).
    {
        gl::tests::GatedOrCopyRegistryFixture::clear();
        const gl::tests::BracketLemmaRegistryGuard bracketGuard;
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();

        const gl::IntEncodedExpr p1 = gl::encodeExpression(sp("(in[x,A])"), sp("main"), m.nameMap);
        const int lv[1] = { 0 };
        const int32_t impl1 = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(in[1,u_B]))"));
        const int32_t impl2 = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(in[1,u_C]))"));
        const int32_t head1 = m.ruleInterner.encode(sp("(in[1,u_B])"));
        const int32_t head2 = m.ruleInterner.encode(sp("(in[1,u_C])"));

        ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(
            sp("(>[1](in[1,u_A])(in[1,u_B]))"), sp("(>[1](in[1,u_A])(in[1,u_B]))"),
            sp("(in[1,u_A])"), sp("(implication0[])")));
        ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(
            sp("(>[1](in[1,u_A])(in[1,u_C]))"), sp("(>[1](in[1,u_A])(in[1,u_C]))"),
            sp("(in[1,u_A])"), sp("(implication0[])")));
        gl::BracketLemma lemma1{};
        const gl::StrSpan l1Text = sp("(>[1](in[1,u_A])(in[1,u_B]))");
        lemma1.textLength = l1Text.len;
        std::memcpy(lemma1.text, l1Text.ptr, static_cast<std::size_t>(l1Text.len));
        ASSERT_TRUE(gl::BracketLemmaRegistry::instance().add(lemma1));

        gl::BracketLemma lemma2{};
        const gl::StrSpan l2Text = sp("(>[1](in[1,u_A])(in[1,u_C]))");
        lemma2.textLength = l2Text.len;
        std::memcpy(lemma2.text, l2Text.ptr, static_cast<std::size_t>(l2Text.len));
        ASSERT_TRUE(gl::BracketLemmaRegistry::instance().add(lemma2));

        const int32_t r1 = gl::appendJoinRule(
            m.joinRules, &p1, 1, head1, false, nullptr, 0, nullptr, 0,
            impl1, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 10, ga, gl::JoinRuleStore::kPoolAll, 10);
        const int32_t r2 = gl::appendJoinRule(
            m.joinRules, &p1, 1, head2, false, nullptr, 0, nullptr, 0,
            impl2, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 11, ga, gl::JoinRuleStore::kPoolAll, 11);
        ga.popTo(mark);

        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_GE(m.lbMemory.ownJoinRuleIndex.metaAt(r1).gatedEntry, 0);
        ASSERT_GE(m.lbMemory.ownJoinRuleIndex.metaAt(r2).gatedEntry, 0);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(r1).isBracketRule, 1);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(r2).isBracketRule, 1);

        // Shrink both registries from 2 entries to 1 entry (different rule).
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::tests::BracketLemmaRegistryFixture::clear();
        ASSERT_TRUE(gl::GatedOrCopyRegistry::instance().add(
            sp("(>[1](in[1,u_A])(in[1,u_B]))"), sp("(>[1](in[1,u_A])(in[1,u_B]))"),
            sp("(in[1,u_A])"), sp("(implication0[])")));
        ASSERT_TRUE(gl::BracketLemmaRegistry::instance().add(lemma1));

        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_GE(m.lbMemory.ownJoinRuleIndex.metaAt(r1).gatedEntry, 0);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(r2).gatedEntry, -1);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(r1).isBracketRule, 1);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(r2).isBracketRule, 0);
        gl::tests::GatedOrCopyRegistryFixture::clear();
    }

    // 2. Closed scope filtering (`initRuleDepthState` & `foldRowIntoDepthState`) + `isGoalBacktrack` + unchangeable `u_` precision.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_drop_known_heads = true;
        ea.parameters.join_skip_known_heads = false;
        gl::Memory& m = ea.body;
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();

        const char* const openSub = "main_boundary_(implication1[a])";
        const char* const deeperSub = "main_boundary_(implication1[a])_boundary_(implication2[b])";
        const char* const closedSub = "main_boundary_(implication99[z])";
        const gl::NameId openSubId = m.nameMap.encode(sp(openSub));
        const gl::NameId closedSubId = m.nameMap.encode(sp(closedSub));
        m.intValidityNamesToFilter.mint(closedSubId);

        addScopedRow(m, "(in[x,A])", deeperSub, true, true, false);
        addScopedRow(m, "(in[y,A])", "main", true, true, false);
        addScopedRow(m, "(in[z,A])", closedSub, true, true, false);
        addScopedRow(m, "(p2[u_x])", "main", true, true, false);

        const int lv[1] = { 0 };
        const gl::IntEncodedExpr pIn = gl::encodeExpression(sp("(in[1,u_A])"), sp("main"), m.nameMap);
        const int32_t implBt = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(btOut[1]))"));
        const int32_t headBt = m.ruleInterner.encode(sp("(btOut[1])"));
        gl::appendJoinRule(m.joinRules, &pIn, 1, headBt, false, nullptr, 0, nullptr, 0,
            implBt, openSubId, lv, 1, gl::RuleJustification::goalBacktrack,
            false, false, false, true, 20, ga,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal, 20);

        const int32_t implClosed = m.ruleInterner.encode(sp("(>[1](in[1,u_A])(closedRuleOut[1]))"));
        const int32_t headClosed = m.ruleInterner.encode(sp("(closedRuleOut[1])"));
        gl::appendJoinRule(m.joinRules, &pIn, 1, headClosed, false, nullptr, 0, nullptr, 0,
            implClosed, closedSubId, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 21, ga,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal, 21);

        installLocal(ea, "(>[1](p2[1])(outU[1]))");
        ga.popTo(mark);

        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(pIn.nameId, 0));
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_FALSE(prep.scopeTable.overflow);
        ASSERT_FALSE(prep.anyRowArgHasEmbeddedU);
        bool sawUnchangeable = false;
        for (int32_t r = 0; r < prep.rows.count; ++r) {
            if (prep.rowMeta[r].hasUnchangeableArg != 0) sawUnchangeable = true;
        }
        ASSERT_TRUE(sawUnchangeable);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);

        // `y` at main joins `openSub` (`goalBacktrack` scope matches `lmvVid`), `x` at `deeperSub` is pruned, `z` at `closedSub` is pruned.
        ASSERT_TRUE(keys.count("D (btOut[y])@main_boundary_(implication1[a])") == 1);
        ASSERT_TRUE(keys.count("D (btOut[x])@main_boundary_(implication1[a])_boundary_(implication2[b])") == 0);
        ASSERT_TRUE(keys.count("D (btOut[z])@main_boundary_(implication1[a])") == 0);
        // Closed rule emits nothing; `"u_"` row strips `"u_"` via fallback template path.
        ASSERT_TRUE(keys.count("H (closedRuleOut[y])@main_boundary_(implication99[z])") == 0);
        ASSERT_TRUE(keys.count("H (outU[x])@main") == 1);
    }

    // 3. `JoinScopeTable::overflow` (> 128 distinct scopes) falls back cleanly to `prepareFiringPremises`.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        gl::Memory& m = ea.body;
        for (int s = 0; s < gl::JoinScopeTable::kMaxFastScopes + 5; ++s) {
            const std::string scope = "main_boundary_(implication" + std::to_string(s) + "[a])";
            const std::string stmt = "(in[k" + std::to_string(s) + ",A])";
            addScopedRow(m, stmt.c_str(), scope.c_str(), true, true, false);
        }
        installLocal(ea, "(>[1](in[1,u_A])(in[1,u_B]))");
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_TRUE(prep.scopeTable.overflow);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        ASSERT_EQ(keys.size(), static_cast<std::size_t>(gl::JoinScopeTable::kMaxFastScopes + 5));
        ASSERT_TRUE(keys.count("H (in[k0,B])@main_boundary_(implication0[a])") == 1);
    }
}

TEST(join_firing, own_join_rule_index_pred_bloom_tracks_all_premises_and_clears) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = ga.cursor();
    const gl::IntEncodedExpr prem[3] = {
        gl::encodeExpression(sp("(in[1,A])"), sp("main"), m.nameMap),
        gl::encodeExpression(sp("!(in[1,B])"), sp("main"), m.nameMap),
        gl::encodeExpression(sp("(eq2[1,C])"), sp("main"), m.nameMap)
    };
    const gl::NameId pIn = m.nameMap.lookup(sp("in"));
    const gl::NameId pEq2 = m.nameMap.lookup(sp("eq2"));
    ASSERT_NE(pIn, 0);
    ASSERT_NE(pEq2, 0);
    ASSERT_EQ(prem[1].nameId, pIn);
    ASSERT_NE(prem[1].negation, 0);

    const gl::NameId mainId = m.nameMap.lookup(sp("main"));
    const int lv[1] = { 0 };
    const int32_t impl = m.ruleInterner.encode(sp("(>[1](&(in[1,A])(!(in[1,B]))(eq2[1,C]))(out[1]))"));
    const int32_t head = m.ruleInterner.encode(sp("(out[1])"));
    const int32_t ri = gl::appendJoinRule(m.joinRules, prem, 3, head, false, nullptr, 0, nullptr, 0,
        impl, mainId, lv, 1, gl::RuleJustification::implication,
        false, true, false, false, 1, ga,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal, 1);
    ga.popTo(mark);

    gl::OwnJoinRuleIndex& idx = m.lbMemory.ownJoinRuleIndex;
    idx.sync(m.joinRules);
    ASSERT_TRUE(idx.isSyncedWith(m.joinRules));
    const uint64_t expected = gl::OwnJoinRuleIndex::predBloomBit(pIn, 0)
        | gl::OwnJoinRuleIndex::predBloomBit(pIn, 1)
        | gl::OwnJoinRuleIndex::predBloomBit(pEq2, 0);
    ASSERT_EQ(idx.predBloomAt(ri), expected);
    const uint64_t partialPresent = gl::OwnJoinRuleIndex::predBloomBit(pIn, 0)
        | gl::OwnJoinRuleIndex::predBloomBit(pIn, 1);
    const uint64_t missingBit = gl::OwnJoinRuleIndex::predBloomBit(pEq2, 0);
    if ((partialPresent & missingBit) == 0) {
        ASSERT_NE(idx.predBloomAt(ri) & ~partialPresent, uint64_t{ 0 });
    }
    ASSERT_EQ(idx.predBloomAt(ri) & ~expected, uint64_t{ 0 });

    idx.clear();
    ASSERT_FALSE(idx.isSyncedWith(m.joinRules));
    m.joinRules.clear();
    idx.sync(m.joinRules);
    ASSERT_TRUE(idx.isSyncedWith(m.joinRules));
}

TEST(join_core, join_descend_specializations_match_general_across_arities_and_tables) {
    struct RecVisitor {
        std::set<std::string> hits;
        bool accept(int32_t, int32_t, int32_t) noexcept { return true; }
        bool complete(const gl::NameId* binding, const int32_t* rowOf) {
            hits.insert(std::to_string(binding[0]) + ":" + std::to_string(binding[1])
                + ":" + std::to_string(rowOf[0]));
            return true;
        }
    };

    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const gl::NameId pA = m.nameMap.encode(sp("pA"));
    const gl::NameId pB = m.nameMap.encode(sp("pB"));
    const gl::NameId pC = m.nameMap.encode(sp("pC"));
    const gl::NameId x = m.nameMap.encode(sp("x"));
    const gl::NameId y = m.nameMap.encode(sp("y"));
    const gl::NameId z = m.nameMap.encode(sp("z"));
    const gl::NameId eqId = m.nameMap.encode(sp("="));

    auto makeRow = [&](gl::NameId pred, gl::NameId a0, gl::NameId a1, int32_t src) {
        gl::JoinRow r{};
        r.nameId = pred;
        r.arity = 2;
        r.arg[0] = a0;
        r.arg[1] = a1;
        r.source = src;
        return r;
    };
    const gl::JoinRow part0Rows[4] = {
        makeRow(pA, x, y, 0),
        makeRow(pA, y, z, 1),
        makeRow(pB, y, z, 2),
        makeRow(pC, z, x, 3)
    };
    const gl::JoinRow part1Rows[1] = { makeRow(pC, x, x, 0) };

    gl::JoinRowTable t0{};
    t0.rows = part0Rows;
    t0.rowCount = 4;
    t0.reflexiveNameId = eqId;

    gl::JoinAtom prems[3]{};
    prems[0].nameId = pA; prems[0].arity = 2; prems[0].variable[0] = 0; prems[0].variable[1] = 1;
    prems[1].nameId = pB; prems[1].arity = 2; prems[1].variable[0] = 1; prems[1].variable[1] = 2;
    prems[2].nameId = pC; prems[2].arity = 2; prems[2].variable[0] = 2; prems[2].variable[1] = 0;

    // 1. Test `joinBuildPremiseVarMasks` + `joinDescendSingleTable` vs `joinDescendGeneral`.
    uint64_t masks[3]{};
    bool highs[3]{};
    gl::joinBuildPremiseVarMasks(prems, 3, masks, highs);
    ASSERT_EQ(masks[0], uint64_t{ 3 });
    ASSERT_EQ(masks[1], uint64_t{ 6 });
    ASSERT_EQ(masks[2], uint64_t{ 5 });
    ASSERT_FALSE(highs[0]);

    bool matched[3] = {};
    gl::NameId binding[4] = {};
    int32_t rowOf[3] = {};
    RecVisitor vSingle, vGeneral;
    ASSERT_TRUE(gl::joinDescendSingleTable(t0, prems, 3, 0, matched, binding, rowOf, vSingle, nullptr,
                                           masks, highs));
    ASSERT_TRUE(gl::joinDescendGeneral(t0, prems, 3, 0, matched, binding, rowOf, vGeneral));
    ASSERT_EQ(vSingle.hits, vGeneral.hits);
    ASSERT_EQ(vSingle.hits.size(), std::size_t{ 1 });

    // 2. Test `joinDescendLastPremise` (1-premise unseeded and 2-premise post-seed).
    gl::JoinAtom reflPrem{};
    reflPrem.nameId = eqId;
    reflPrem.arity = 2;
    reflPrem.variable[0] = -1;
    reflPrem.fixedId[0] = x;
    reflPrem.variable[1] = 0;
    bool m1[1] = { false };
    gl::NameId b1[4] = {};
    int32_t r1[1] = {};
    RecVisitor vLast;
    ASSERT_TRUE(gl::joinDescendLastPremise(t0, &reflPrem, 1, 0, m1, b1, r1, vLast));
    ASSERT_EQ(vLast.hits.size(), std::size_t{ 1 });
    ASSERT_EQ(b1[0], 0);
    ASSERT_FALSE(m1[0]);

    // 3. Test chained tables via `joinDescend` dispatching `joinDescendGeneral` and `joinDescendLastPremise`.
    gl::JoinRowTable t1{};
    t1.rows = part1Rows;
    t1.rowCount = 1;
    t1.base = 4;
    t0.next = &t1;
    RecVisitor vChain;
    bool mChain[2] = { true, false };
    gl::NameId bChain[4] = { x, 0, 0, 0 };
    int32_t rChain[2] = { 0, -1 };
    gl::JoinAtom chainPrems[2] = { prems[0], prems[2] };
    chainPrems[1].variable[0] = 0;
    chainPrems[1].variable[1] = 0;
    ASSERT_TRUE(gl::joinDescend(t0, chainPrems, 2, 1, mChain, bChain, rChain, vChain));
    ASSERT_EQ(vChain.hits.size(), std::size_t{ 1 });

    // 4. Test high-variable (`v >= 64`) tracking in `joinBuildPremiseVarMasks` & `joinDescendSingleTable`.
    t0.next = nullptr;
    gl::JoinAtom highPrems[3] = { prems[0], prems[1], prems[2] };
    highPrems[1].variable[1] = 65;
    highPrems[2].variable[0] = 65;
    uint64_t highMasks[3]{};
    bool highFlags[3]{};
    gl::joinBuildPremiseVarMasks(highPrems, 3, highMasks, highFlags);
    ASSERT_FALSE(highFlags[0]);
    ASSERT_TRUE(highFlags[1]);
    ASSERT_TRUE(highFlags[2]);
    ASSERT_EQ(highMasks[1], uint64_t{ 2 });
    ASSERT_EQ(highMasks[2], uint64_t{ 1 });

    bool mHigh[3] = {};
    gl::NameId bHigh[70] = {};
    int32_t rHigh[3] = {};
    RecVisitor vHighSingle, vHighGeneral;
    ASSERT_TRUE(gl::joinDescendSingleTable(t0, highPrems, 3, 0, mHigh, bHigh, rHigh, vHighSingle,
                                           nullptr, highMasks, highFlags));
    ASSERT_TRUE(gl::joinDescendGeneral(t0, highPrems, 3, 0, mHigh, bHigh, rHigh, vHighGeneral));
    ASSERT_EQ(vHighSingle.hits, vHighGeneral.hits);
    ASSERT_EQ(vHighSingle.hits.size(), std::size_t{ 1 });
}

TEST(join_firing, unchangeable_u_row_precision_and_early_known_head_drop) {
    auto runOnce = [](gl::tests::ProverFixture& ea, gl::JoinPreparedBlock& prepOut) {
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.prepareBlock(ea.body, ga, prepOut);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(ea.body, prepOut, 0u, pages, line);
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        return keys;
    };

    // 1. `(p[u_x])` sets `hasUnchangeableArg` on that row, does NOT poison `anyRowArgHasEmbeddedU`,
    //    and does NOT cause `(p[x])` to be falsely dropped as already known while `(knownRow[x])` IS dropped.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_skip_known_heads = true;
        ea.parameters.join_drop_known_heads = true;
        gl::Memory& m = ea.body;
        addScopedRow(m, "(p[u_x])", "main", true, true, false);
        addScopedRow(m, "(trigger[x])", "main", true, true, false);
        addScopedRow(m, "(knownRow[x])", "main", true, true, false);
        installLocal(ea, "(>[1](trigger[1])(p[1]))");
        installLocal(ea, "(>[1](trigger[1])(knownRow[1]))");
        // Non-row known statement in `intKnownStatements` (pred not used as premise, no row built).
        const gl::NameId nonRowId = m.nameMap.encode(sp("(nonRowOut[x])"));
        const gl::NameId mainId = m.nameMap.lookup(sp("main"));
        m.intKnownStatements.insert(gl::StatementKey{ nonRowId, mainId }, gl::StatementFlags{ true, false });
        installLocal(ea, "(>[1](trigger[1])(nonRowOut[1]))");
        // Unknown flat head reuses `prebuiltHeadIdKnown` cleanly.
        installLocal(ea, "(>[1](trigger[1])(freshFlat[1]))");

        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::JoinPreparedBlock prep;
        const std::set<std::string> keys = runOnce(ea, prep);
        ASSERT_FALSE(prep.anyRowArgHasEmbeddedU);
        ASSERT_TRUE(keys.count("H (p[x])@main") == 1);
        ASSERT_TRUE(keys.count("H (freshFlat[x])@main") == 1);
        ASSERT_TRUE(keys.count("H (knownRow[x])@main") == 0);
        ASSERT_TRUE(keys.count("H (nonRowOut[x])@main") == 0);
    }

    // 2. Embedded `"u_"` inside an argument sets `anyRowArgHasEmbeddedU` and falls back to `u_`-stripping.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        gl::Memory& m = ea.body;
        addScopedRow(m, "(trigger[u_u_zero])", "main", true, true, false);
        installLocal(ea, "(>[1](trigger[1])(outEmbedded[1]))");
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::JoinPreparedBlock prep;
        const std::set<std::string> keys = runOnce(ea, prep);
        ASSERT_TRUE(prep.anyRowArgHasEmbeddedU);
        ASSERT_TRUE(keys.count("H (outEmbedded[zero])@main") == 1);
    }
}

TEST(join_firing, pre_copy_store_pred_bloom_and_reflexivity_filter) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    ea.parameters.join_distinct_binding = false;
    ea.parameters.join_reflexivity = true;
    gl::Memory& m = ea.body;

    addScopedRow(m, "(pA[x])", "main", true, true, false);
    installLocal(ea, "(>[1](pA[1])(>[](pMiss[1])(badOut[1])))",
                 { "(pA[1])", "(pMiss[1])" }, "(badOut[1])", {});
    installLocal(ea, "(>[1](pA[1])(>[](=[1,1])(eqOut[1])))",
                 { "(pA[1])", "(=[1,1])" }, "(eqOut[1])", {});
    {
        gl::ScratchArena& ruleArena = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset ruleMark = ruleArena.cursor();
        const gl::IntEncodedExpr negPrems[2] = {
            gl::encodeExpression(sp("(pA[1])"), sp("main"), m.nameMap),
            gl::encodeExpression(sp("!(=[1,1])"), sp("main"), m.nameMap)
        };
        ASSERT_NE(negPrems[1].negation, 0);
        const int lv[1] = { 0 };
        const int32_t negImpl = m.ruleInterner.encode(sp("(>[1](&(pA[1])(!(=[1,1])))(negEqOut[1]))"));
        const int32_t negHead = m.ruleInterner.encode(sp("(negEqOut[1])"));
        gl::appendJoinRule(m.joinRules, negPrems, 2, negHead, false, nullptr, 0, nullptr, 0,
            negImpl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 77, ruleArena,
            gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal, 77);
        ruleArena.popTo(ruleMark);
    }
    gl::tests::admitEveryStatementShape(m);
    gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

    gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = ga.cursor();
    gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
    gl::JoinPreparedBlock prep;
    join.prepareBlock(m, ga, prep);

    const gl::NameId eqId = m.nameMap.lookup(sp("="));
    ASSERT_NE(eqId, 0);
    ASSERT_NE(prep.ownPresentBloom & gl::OwnJoinRuleIndex::predBloomBit(eqId, 0), uint64_t{ 0 });
    ASSERT_NE(prep.rowPredMarks[eqId] & uint8_t{ 0x01 }, 0);
    ASSERT_EQ(prep.rowPredMarks[eqId] & uint8_t{ 0x02 }, 0);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    join.firePreparedBlock(m, prep, 0u, pages, line);
    pages.seal();
    const std::set<std::string> keys = recordKeys(pages);
    pages.freePages();
    ga.popTo(mark);
    ASSERT_TRUE(keys.count("H (badOut[x])@main") == 0);
    ASSERT_TRUE(keys.count("H (negEqOut[x])@main") == 0);
    ASSERT_TRUE(keys.count("H (eqOut[x])@main") == 1);
}

TEST(join_firing, seed_arg0_index_and_all_seeded_cutoff_match_split_parts) {
    const auto collectRun = [](gl::tests::ProverFixture& ea, bool split, int64_t& totalWork,
                               gl::JoinPreparedBlock& prepOut) {
        gl::SealedPageSet pages[2];
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        std::atomic<int64_t> claims{ 0 };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        join.prepareBlock(ea.body, ga, prepOut);
        if (split) gl::JoinFiring::prebuildOrders(prepOut);
        totalWork = 0;
        if (!split) {
            pages[0].bind(&gl::staticMemory());
            totalWork = join.firePreparedBlock(ea.body, prepOut, 0u, pages[0], line);
            pages[0].seal();
            std::set<std::string> out = recordKeys(pages[0]);
            pages[0].freePages();
            ga.popTo(mark);
            return out;
        }
        int64_t w[2] = { 0, 0 };
        std::thread threads[2];
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].bind(&gl::staticMemory());
            threads[k] = std::thread([&, k]() {
                w[k] = join.firePreparedBlock(ea.body, prepOut, static_cast<unsigned>(k),
                                              pages[k], line, &claims, k);
            });
        }
        for (std::thread& t : threads) t.join();
        totalWork = w[0] + w[1];
        std::set<std::string> out;
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].seal();
            const std::set<std::string> part = recordKeys(pages[k]);
            out.insert(part.begin(), part.end());
            pages[k].freePages();
        }
        ga.popTo(mark);
        return out;
    };

    // Every premise row is in localSeed (`all-seeded` cutoff at premise 0).
    // Include > kJoinChunkSteps rows so split parts walk multiple chunks.
    const auto setupAllSeeded = [](gl::tests::ProverFixture& ea) {
        gl::Memory& m = ea.body;
        addRow(m, "(anc[N,z,p])", true, false, false);
        for (int32_t i = 0; i < 40; ++i) {
            const std::string id = std::to_string(i);
            addRow(m, ("(op[p,x" + id + ",y" + id + "])").c_str(), true, false, false);
            addRow(m, ("(op[q,x" + id + ",w" + id + "])").c_str(), true, false, false);
            addRow(m, ("(tag[x" + id + ",z])").c_str(), true, false, false);
        }
        installLocal(ea, "(>[1,2,3,4,5](anc[1,2,3])(>[](op[3,4,5])(>[](tag[4,2])(hit[4,5]))))",
                     { "(anc[1,2,3])", "(op[3,4,5])", "(tag[4,2])" }, "(hit[4,5])", {});
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        // Move rule into kPoolMailed only (localSeed join fires it once per binding).
        m.joinRules.resetPool(gl::JoinRuleStore::kPoolAll);
        m.joinRules.resetPool(gl::JoinRuleStore::kPoolLocal);
        m.joinRules.resetPool(gl::JoinRuleStore::kPoolNewLocal);
        gl::ScratchArena& ra = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset rm = ra.cursor();
        const gl::IntEncodedExpr prems[3] = {
            gl::encodeExpression(sp("(anc[1,2,3])"), sp("main"), m.nameMap),
            gl::encodeExpression(sp("(op[3,4,5])"), sp("main"), m.nameMap),
            gl::encodeExpression(sp("(tag[4,2])"), sp("main"), m.nameMap),
        };
        const int lv[1] = { 0 };
        const int32_t impl = m.ruleInterner.encode(sp("(>[1,2,3,4,5](&(anc[1,2,3])(op[3,4,5])(tag[4,2]))(hit[4,5]))"));
        const int32_t head = m.ruleInterner.encode(sp("(hit[4,5])"));
        gl::appendJoinRule(m.joinRules, prems, 3, head, false, nullptr, 0, nullptr, 0,
            impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 88, ra, gl::JoinRuleStore::kPoolMailed, 88);
        ra.popTo(rm);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
    };

    int64_t wholeWork = 0;
    int64_t splitWork = 0;
    std::set<std::string> wholeKeys;
    std::set<std::string> splitKeys;
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_distinct_binding = true;
        ea.parameters.join_reflexivity = false;
        setupAllSeeded(ea);
        gl::JoinPreparedBlock prep;
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        join.prepareBlock(ea.body, ga, prep);
        ASSERT_TRUE(prep.localSeed.arg0Index.slots != nullptr);
        ASSERT_TRUE(prep.localSeed.predSlices.slots != nullptr);
        ga.popTo(mark);
        wholeKeys = collectRun(ea, false, wholeWork, prep);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_distinct_binding = true;
        ea.parameters.join_reflexivity = false;
        setupAllSeeded(ea);
        gl::JoinPreparedBlock prep;
        splitKeys = collectRun(ea, true, splitWork, prep);
    }
    ASSERT_TRUE(wholeKeys == splitKeys);
    ASSERT_EQ(splitWork, wholeWork);
    ASSERT_EQ(static_cast<int32_t>(wholeKeys.size()), 40);
    ASSERT_TRUE(wholeKeys.count("H (hit[x0,y0])@main") == 1);
    ASSERT_TRUE(wholeKeys.count("H (hit[x39,y39])@main") == 1);
}

TEST(join_firing, non_seed_singleton_prebind_distinct_and_free_join_parity) {
    // Non-seed anchor (`anc[N,z,p]`) + derived non-seed singleton (`cfg[p,k]`),
    // plus wrong-op seed rows (`op[q,...]`) and matching seed rows (`op[p,...]`).
    const auto buildFixture = [](gl::tests::ProverFixture& ea, bool distinctMode, bool unsatRule,
                                 bool dupSingleton) {
        gl::Memory& m = ea.body;
        ea.parameters.join_distinct_binding = distinctMode;
        ea.parameters.join_reflexivity = !distinctMode;
        // Non-seed rows (local=false, fresh=false, mail=false).
        addRow(m, "(anc[N,z,p])", false, false, false);
        addRow(m, "(cfg[p,k])", false, false, false);
        if (dupSingleton) {
            addRow(m, "(cfg2[p,k])", false, false, false);
        }
        // Seed rows (local=true, fresh=true).
        for (int32_t i = 0; i < 40; ++i) {
            const std::string id = std::to_string(i);
            addRow(m, ("(op[p,x" + id + ",k])").c_str(), true, true, false);
            addRow(m, ("(op[q,x" + id + ",k])").c_str(), true, true, false);
        }
        gl::tests::admitEveryStatementShape(m);
        gl::ScratchArena& ra = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset rm = ra.cursor();
        const int lv[1] = { 0 };
        if (unsatRule) {
            const gl::IntEncodedExpr prems[3] = {
                gl::encodeExpression(sp("(anc[1,2,3])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(cfg[3,4])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(op[4,5,6])"), sp("main"), m.nameMap), // arg0=k has no op rows
            };
            const int32_t impl = m.ruleInterner.encode(sp("(>[1,2,3,4,5,6](&(anc[1,2,3])(cfg[3,4])(op[4,5,6]))(bad[5]))"));
            const int32_t head = m.ruleInterner.encode(sp("(bad[5])"));
            gl::appendJoinRule(m.joinRules, prems, 3, head, false, nullptr, 0, nullptr, 0,
                impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
                false, true, false, false, 91, ra, gl::JoinRuleStore::kPoolAll, 91);
        } else if (dupSingleton) {
            const gl::IntEncodedExpr prems[4] = {
                gl::encodeExpression(sp("(anc[1,2,3])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(cfg[3,4])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(cfg2[3,5])"), sp("main"), m.nameMap), // forces v4=k, v5=k
                gl::encodeExpression(sp("(op[3,6,4])"), sp("main"), m.nameMap),
            };
            const int32_t impl = m.ruleInterner.encode(sp("(>[1,2,3,4,5,6](&(anc[1,2,3])(cfg[3,4])(cfg2[3,5])(op[3,6,4]))(dup[6]))"));
            const int32_t head = m.ruleInterner.encode(sp("(dup[6])"));
            gl::appendJoinRule(m.joinRules, prems, 4, head, false, nullptr, 0, nullptr, 0,
                impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
                false, true, false, false, 92, ra, gl::JoinRuleStore::kPoolAll, 92);
        } else {
            const gl::IntEncodedExpr prems[3] = {
                gl::encodeExpression(sp("(anc[1,2,3])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(cfg[3,4])"), sp("main"), m.nameMap),
                gl::encodeExpression(sp("(op[3,5,4])"), sp("main"), m.nameMap),
            };
            const int32_t impl = m.ruleInterner.encode(sp("(>[1,2,3,4,5](&(anc[1,2,3])(cfg[3,4])(op[3,5,4]))(ok[5,4]))"));
            const int32_t head = m.ruleInterner.encode(sp("(ok[5,4])"));
            gl::appendJoinRule(m.joinRules, prems, 3, head, false, nullptr, 0, nullptr, 0,
                impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
                false, true, false, false, 93, ra, gl::JoinRuleStore::kPoolAll, 93);
        }
        ra.popTo(rm);
        gl::refreshUsedAsPremise(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
    };

    const auto runBlock = [](gl::tests::ProverFixture& ea, bool split, int64_t& workOut) {
        gl::SealedPageSet pages[2];
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        std::atomic<int64_t> claims{ 0 };
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinPreparedBlock prep;
        join.prepareBlock(ea.body, ga, prep);
        ASSERT_GE(prep.rows.count, 82);
        if (!split) {
            pages[0].bind(&gl::staticMemory());
            workOut = join.firePreparedBlock(ea.body, prep, 0u, pages[0], line);
            pages[0].seal();
            std::set<std::string> out = recordKeys(pages[0]);
            pages[0].freePages();
            ga.popTo(mark);
            return out;
        }
        gl::JoinFiring::prebuildOrders(prep);
        int64_t w[2] = { 0, 0 };
        std::thread threads[2];
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].bind(&gl::staticMemory());
            threads[k] = std::thread([&, k]() {
                w[k] = join.firePreparedBlock(ea.body, prep, static_cast<unsigned>(k),
                                              pages[k], line, &claims, k);
            });
        }
        for (std::thread& t : threads) t.join();
        workOut = w[0] + w[1];
        std::set<std::string> out;
        for (int32_t k = 0; k < 2; ++k) {
            pages[k].seal();
            const std::set<std::string> part = recordKeys(pages[k]);
            out.insert(part.begin(), part.end());
            pages[k].freePages();
        }
        ga.popTo(mark);
        return out;
    };

    // 1. Pre-bound chain matches only op[p,...] seeds, identical whole vs split.
    int64_t wWhole = 0, wSplit = 0;
    std::set<std::string> kWhole, kSplit;
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        buildFixture(ea, true, false, false);
        kWhole = runBlock(ea, false, wWhole);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        buildFixture(ea, true, false, false);
        kSplit = runBlock(ea, true, wSplit);
    }
    ASSERT_TRUE(kWhole == kSplit);
    ASSERT_EQ(wSplit, wWhole);
    ASSERT_EQ(static_cast<int32_t>(kWhole.size()), 40);
    ASSERT_TRUE(kWhole.count("H (ok[x0,k])@main") == 1);

    // 2. Unsatisfiable rule after non-seed singleton pre-bind fires nothing.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        buildFixture(ea, true, true, false);
        int64_t w = 0;
        const std::set<std::string> out = runBlock(ea, false, w);
        ASSERT_TRUE(out.empty());
    }

    // 3. Duplicate singleton value (v4=k, v5=k) is rejected in distinct mode, accepted in free join.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        buildFixture(ea, true, false, true);
        int64_t w = 0;
        ASSERT_TRUE(runBlock(ea, false, w).empty());
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        buildFixture(ea, false, false, true);
        int64_t w = 0;
        const std::set<std::string> out = runBlock(ea, false, w);
        ASSERT_EQ(static_cast<int32_t>(out.size()), 40);
        ASSERT_TRUE(out.count("H (dup[x0])@main") == 1);
    }
}

TEST(join_firing, own_join_rule_index_bitset_sync_growth_kill_and_parity) {
    // 1. Key packing round-trip, empty-store sync, multi-word append, kill refresh, clear(), and stride doubling (64 -> 128).
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        gl::OwnJoinRuleIndex& idx = m.lbMemory.ownJoinRuleIndex;
        const gl::NameId pA = m.nameMap.encode(sp("bsA"));
        const gl::NameId pB = m.nameMap.encode(sp("bsB"));
        const gl::NameId pEq = m.nameMap.encode(sp("="));
        const int64_t packed = gl::OwnJoinRuleIndex::packPredNegArity(pA, 1, 3);
        ASSERT_EQ(gl::OwnJoinRuleIndex::unpackBitsetPred(packed), pA);
        ASSERT_EQ(gl::OwnJoinRuleIndex::unpackBitsetNeg(packed), 1);
        ASSERT_EQ(gl::OwnJoinRuleIndex::unpackBitsetArity(packed), 3);

        // Empty store sync.
        gl::JoinFiring::syncRuleIndexMeta(idx, m.joinRules, m.nameMap, m.ruleInterner, true);
        ASSERT_TRUE(idx.hasBitsetsFor(m.joinRules));
        ASSERT_EQ(idx.bitsetWordCount(), 0);
        ASSERT_EQ(idx.bitsetRowCount(), 0);
        ASSERT_EQ(idx.findBitsetRow(pA, 0, 1), -1);

        // Append 70 rules (word 0 + word 1): rule 0 is a killed kPoolAll rule, rule 1 is requiresPure marker, rule 69 is in word 1.
        gl::ScratchArena& ra = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset rm = ra.cursor();
        const int lv[1] = { 0 };
        const int32_t impl0 = m.ruleInterner.encode(sp("(>[1](bsA[1])(bsOut[1]))"));
        const int32_t head0 = m.ruleInterner.encode(sp("(bsOut[1])"));
        const gl::IntEncodedExpr premA1 = gl::encodeExpression(sp("(bsA[1])"), sp("main"), m.nameMap);
        const gl::IntEncodedExpr premB2 = gl::encodeExpression(sp("(bsB[1,2])"), sp("main"), m.nameMap);
        const gl::IntEncodedExpr premEq = gl::encodeExpression(sp("(=[1,2])"), sp("main"), m.nameMap);
        for (int32_t i = 0; i < 70; ++i) {
            const bool isPureMarker = (i == 1);
            const gl::IntEncodedExpr& prem = (i == 69) ? premB2 : ((i == 2) ? premEq : premA1);
            const int32_t pools = (i == 69)
                ? (gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolMailed)
                : gl::JoinRuleStore::kPoolAll;
            gl::appendJoinRule(m.joinRules, &prem, 1, head0, isPureMarker, nullptr, 0, nullptr, 0,
                impl0, gl::NameMap::MAIN_ID, lv, 1,
                isPureMarker ? gl::RuleJustification::integration : gl::RuleJustification::implication,
                false, true, false, false, 1000 + i, ra, pools, 1000 + i);
        }
        ra.popTo(rm);

        gl::JoinFiring::syncRuleIndexMeta(idx, m.joinRules, m.nameMap, m.ruleInterner, true);
        ASSERT_TRUE(idx.hasBitsetsFor(m.joinRules));
        ASSERT_EQ(idx.bitsetWordCount(), 2);
        ASSERT_EQ(idx.bitsetWordStride(), 64);
        ASSERT_EQ(idx.bitsetRowCount(), 3);
        const int32_t rowA = idx.findBitsetRow(pA, 0, 1);
        const int32_t rowB = idx.findBitsetRow(pB, 0, 2);
        const int32_t rowEq = idx.findBitsetRow(pEq, 0, 2);
        ASSERT_GE(rowA, 0);
        ASSERT_GE(rowB, 0);
        ASSERT_GE(rowEq, 0);
        ASSERT_EQ(idx.bitsetRowKey(rowA), gl::OwnJoinRuleIndex::packPredNegArity(pA, 0, 1));
        ASSERT_NE(idx.bitsetWordAt(rowA, 0) & uint64_t{ 1 }, uint64_t{ 0 });
        ASSERT_NE(idx.bitsetWordAt(rowB, 1) & (uint64_t{ 1 } << (69 - 64)), uint64_t{ 0 });
        ASSERT_NE(idx.requiresPureWord(0) & (uint64_t{ 1 } << 1), uint64_t{ 0 });
        ASSERT_EQ(idx.requiresPureWord(0) & uint64_t{ 1 }, uint64_t{ 0 });
        ASSERT_NE(idx.poolAllWord(0) & uint64_t{ 1 }, uint64_t{ 0 });

        // Kill rule 0: existingStateChangeEpoch invalidates hasBitsetsFor until re-synced.
        const int64_t owner0 = 1000;
        ASSERT_GE(m.joinRules.kill(owner0, gl::JoinRuleStore::kPoolAll), 1);
        ASSERT_FALSE(idx.hasBitsetsFor(m.joinRules));
        gl::JoinFiring::syncRuleIndexMeta(idx, m.joinRules, m.nameMap, m.ruleInterner, true);
        ASSERT_TRUE(idx.hasBitsetsFor(m.joinRules));
        ASSERT_EQ(idx.poolAllWord(0) & uint64_t{ 1 }, uint64_t{ 0 });

        // Stride doubling (64 -> 128 words) across 4097 rules.
        gl::JoinRuleStore bigStore(&m.lbMemory.manager, &m.lbMemory.dirty);
        gl::OwnJoinRuleIndex bigIdx(&m.lbMemory.manager);
        const gl::ArenaOffset bm = ra.cursor();
        const int32_t bigHead = m.ruleInterner.encode(sp("(bsOut[1])"));
        const int32_t bigImpl = m.ruleInterner.encode(sp("(>[1](bsA[1])(bsOut[1]))"));
        const int32_t bigRec = gl::appendJoinRule(bigStore, &premA1, 1, bigHead, false, nullptr, 0,
            nullptr, 0, bigImpl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 1, ra, gl::JoinRuleStore::kPoolAll, 1);
        ASSERT_EQ(bigRec, 0);
        const gl::JoinRuleRecord tmpl = bigStore.rules[0];
        gl::JoinAtom tmplAtom = bigStore.atoms[tmpl.firstAtom];
        const gl::ArenaOffset dm = ra.cursor();
        char* tmplData = reinterpret_cast<char*>(ra.resolve(ra.alloc(tmpl.dataLength, 1)));
        bigStore.copyData(tmpl, tmplData);
        for (int32_t i = 1; i < 4097; ++i) {
            bigStore.append(&tmplAtom, 1, tmpl.variableCount, tmplData, tmpl.dataLength,
                tmpl.owner, tmpl.validityId, gl::JoinRuleStore::kPoolAll, tmpl.ruleOwner);
        }
        ra.popTo(dm);
        ra.popTo(bm);
        gl::JoinFiring::syncRuleIndexMeta(bigIdx, bigStore, m.nameMap, m.ruleInterner, true);
        ASSERT_TRUE(bigIdx.hasBitsetsFor(bigStore));
        ASSERT_EQ(bigIdx.bitsetWordCount(), 65);
        ASSERT_EQ(bigIdx.bitsetWordStride(), 128);
        const int32_t bigRowA = bigIdx.findBitsetRow(pA, 0, 1);
        ASSERT_GE(bigRowA, 0);
        ASSERT_EQ(bigIdx.bitsetWordAt(bigRowA, 64), uint64_t{ 1 });
        ASSERT_EQ(bigIdx.poolAllWord(64), uint64_t{ 1 });

        bigIdx.clear();
        ASSERT_FALSE(bigIdx.hasBitsetsFor(bigStore));
        ASSERT_TRUE(bigIdx.hasRawChanges());
        ASSERT_EQ(bigIdx.liveBytes(), 0);
        bigStore.clear();
    }

    // 2. Firing parity: bitset-enabled store vs non-bitset fallback across kPoolAll, kPoolMailed,
    //    missing-arity pruning, and join_reflexivity `=`.
    const auto runStoreParity = [](bool enableBitsets, bool reflexiveMode) -> std::set<std::string> {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.join_reflexivity = reflexiveMode;
        ea.parameters.join_distinct_binding = !reflexiveMode;
        struct ScopedHistoryMode {
            bool prev = gl::history_mode::enabled();
            ~ScopedHistoryMode() { gl::history_mode::setEnabled(prev); }
        } restoreHistory;
        ea.parameters.trackHistory = false;
        gl::history_mode::setEnabled(false);

        int burst = 0;
        gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
        const auto installRule = [&](std::string text) {
            ea.structuralCompiler.precompileStructuralOperators(text);
            const std::string compact = ea.structuralCompiler.compileImplicationToCompact(text);
            ea.definitions.syncStaticImage();
            store.install(ea.body, gl::StrSpan(compact));
        };
        installRule("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))");
        installRule("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](&(in[7,1])(=[7,8]))(in[8,1])))");
        installRule("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9,10](in4_missing[7,8,9,10])(in[7,1])))");
        if (enableBitsets) {
            store.syncJoinRuleIndexes();
            bool verified = false;
            store.forEachStoreBlock([&](const gl::Memory& sb) {
                ASSERT_TRUE(sb.lbMemory.ownJoinRuleIndex.hasBitsetsFor(sb.joinRules));
                verified = true;
            });
            ASSERT_TRUE(verified);
        }

        gl::Memory* block = ea.lbStore.create<gl::Memory>(&gl::lbMemory());
        block->setExprKey("BitsetParity");
        block->theoremStore = &store;
        block->theoremStoreStream = &ea.body;
        block->theoremStoreCursorBefore = 0;
        block->theoremStoreCursor = 1;
        block->nameMap.encode(sp("zzbitset_offset_1"));
        block->nameMap.encode(sp("zzbitset_offset_2"));
        addRow(*block, "(AnchorPeano[N,z,s,p,m,i])", true, true, false);
        addRow(*block, "(in3[a,b,c,p])", true, true, false);
        addRow(*block, "(in[a,N])", true, true, false);
        gl::refreshUsedAsPremise(*block);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(*block, ga, prep);
        if (enableBitsets) {
            ASSERT_TRUE(prep.storeEligiblePresent != nullptr);
            ASSERT_TRUE(prep.storeRowPredMarks == nullptr);
            ASSERT_TRUE(prep.storeCumMarks == nullptr);
            ASSERT_TRUE(prep.storeWindowMarks == nullptr);
        } else {
            ASSERT_TRUE(prep.storeEligiblePresent == nullptr);
            ASSERT_TRUE(prep.storeRowPredMarks != nullptr);
        }

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(*block, prep, 0u, pages, line);
        pages.seal();
        std::set<std::string> out = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        gl::genScratchArenas().forSlot(0).releaseAll();
        ea.lbStore.destroy(block);
        store.clear();
        return out;
    };

    const std::set<std::string> bitsetFree = runStoreParity(true, true);
    const std::set<std::string> legacyFree = runStoreParity(false, true);
    ASSERT_TRUE(bitsetFree == legacyFree);
    ASSERT_TRUE(bitsetFree.count("H (in3[b,a,c,p])@main") == 1);

    const std::set<std::string> bitsetDist = runStoreParity(true, false);
    const std::set<std::string> legacyDist = runStoreParity(false, false);
    ASSERT_TRUE(bitsetDist == legacyDist);
    ASSERT_TRUE(bitsetDist.count("H (in3[b,a,c,p])@main") == 1);
}

TEST(join_firing, own_join_rule_index_unit_candidates_and_mark_unit_rows_parity) {
    // 1. Static candidate filtering: headParsed==1, headParsed==2, negated head/prem, frame head, >=2 informative, non-main.
    {
        gl::tests::ProverFixture ea("Peano");
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        m.nameMap.encode(sp("AnchorPeano"));
        m.nameMap.encode(sp("in"));
        m.nameMap.encode(sp("="));
        m.nameMap.encode(sp("in3"));
        m.nameMap.encode(sp("goodHead"));
        const gl::NameId childScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child_unit"));

        gl::ScratchArena& ra = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset rm = ra.cursor();
        const int lv[1] = { 0 };
        const auto addRule = [&](std::initializer_list<const char*> prems, const char* head, gl::NameId scope) -> int32_t {
            gl::IntEncodedExpr buf[8];
            int32_t pn = 0;
            for (const char* p : prems) buf[pn++] = gl::encodeExpression(sp(p), sp("main"), m.nameMap);
            const int32_t hId = m.ruleInterner.encode(sp(head));
            const int32_t impl = m.ruleInterner.encode(sp(head));
            return gl::appendJoinRule(m.joinRules, buf, pn, hId, false, nullptr, 0, nullptr, 0,
                impl, scope, lv, 1, gl::RuleJustification::implication,
                false, true, false, false, m.joinRules.rules.size() + 1, ra, gl::JoinRuleStore::kPoolAll,
                m.joinRules.rules.size() + 1);
        };

        const int32_t rGood1 = addRule({ "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(in3[7,2,7,4])", gl::NameMap::MAIN_ID);
        const int32_t rGood2 = addRule({ "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(unmintedUnitHead[7])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])" }, "!(goodHead[1])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])" }, "(=[1,2])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])" }, "(in[1,2])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])", "!(in[7,1])" }, "(goodHead[7])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,4])", "(in3[9,8,7,5])" }, "(goodHead[7])", gl::NameMap::MAIN_ID);
        addRule({ "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(goodHead[7])", childScope);
        ra.popTo(rm);

        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(rGood1).headParsed, 1);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(rGood2).headParsed, 2);
        const auto& cands = m.lbMemory.ownJoinRuleIndex.unitCandidateRules();
        ASSERT_EQ(cands.size(), 2);
        ASSERT_EQ(cands[0], rGood1);
        ASSERT_EQ(cands[1], rGood2);
    }

    // 2. markUnitRows fast path (headParsed==1 zero-copy + headParsed==2) and empty-store skip parity.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::ProverFixture storeSynced("Peano");
        gl::tests::ProverFixture storeRaw("Peano");
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        m.nameMap.encode(sp("zzunitoffset"));
        addUnitTestRow(m, "(AnchorPeano[N,i0,s,+,*,i1])");
        addUnitTestRow(m, "(in[a,N])");
        const int32_t neutral = addUnitTestRow(m, "(in3[a,i0,a,+])");
        const int32_t unminted = addUnitTestRow(m, "(unmintedUnitHead[a])");
        const int32_t other = addUnitTestRow(m, "(in3[a,i0,b,+])");

        addUnitTestRule(storeSynced.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(in3[7,2,7,4])");
        addUnitTestRule(storeSynced.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(unmintedUnitHead[7])");
        gl::JoinFiring::syncRuleIndexMeta(storeSynced.body.lbMemory.ownJoinRuleIndex,
            storeSynced.body.joinRules, storeSynced.body.nameMap, storeSynced.body.ruleInterner);

        addUnitTestRule(storeRaw.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(in3[7,2,7,4])");
        addUnitTestRule(storeRaw.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "(unmintedUnitHead[7])");

        gl::StoreSide side;
        side.pool = gl::JoinRuleStore::kPoolAll;
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = arena.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        const int unit = gl::JoinFiring::kRowUnit;

        gl::JoinBlockRows rowsFast, rowsRaw;
        join.buildRows(m, arena, rowsFast);
        join.markUnitRows(m, &storeSynced.body, side, arena, rowsFast);
        join.buildRows(m, arena, rowsRaw);
        join.markUnitRows(m, &storeRaw.body, side, arena, rowsRaw);
        ASSERT_TRUE(rowsFast.unitRows);
        ASSERT_EQ(rowsFast.flags[rowOfSource(rowsFast, neutral)] & unit, unit);
        ASSERT_EQ(rowsFast.flags[rowOfSource(rowsFast, unminted)] & unit, unit);
        ASSERT_EQ(rowsFast.flags[rowOfSource(rowsFast, other)] & unit, 0);
        for (int32_t r = 0; r < rowsFast.count; ++r) {
            ASSERT_EQ(rowsFast.flags[r], rowsRaw.flags[r]);
        }

        // Empty-unit-candidate store skips store entirely without marking unit rows.
        gl::tests::ProverFixture emptyStore("Peano");
        addUnitTestRule(emptyStore.body, { "(AnchorPeano[1,2,3,4,5,6])", "(in[7,1])" }, "!(in[7,1])");
        gl::JoinFiring::syncRuleIndexMeta(emptyStore.body.lbMemory.ownJoinRuleIndex,
            emptyStore.body.joinRules, emptyStore.body.nameMap, emptyStore.body.ruleInterner);
        ASSERT_TRUE(emptyStore.body.lbMemory.ownJoinRuleIndex.unitCandidateRules().empty());
        gl::JoinBlockRows rowsEmpty;
        join.buildRows(m, arena, rowsEmpty);
        join.markUnitRows(m, &emptyStore.body, side, arena, rowsEmpty);
        ASSERT_FALSE(rowsEmpty.unitRows);
        arena.popTo(mark);
    }

    // 3. Non-"Anchor" anchor predicate falls back to full scan and marks unit rows identically.
    {
        gl::tests::ProverFixture ea("Peano");
        incubatorJoinSetting(ea);
        gl::Memory& m = ea.body;
        const int32_t ancIdx = addUnitTestRow(m, "(ancCustom[N,i0,s,+,*,i1])");
        gl::IntEncodedExpr ancRow = m.intEncodedStatements[ancIdx];
        ancRow.isAnchor = 1;
        m.intEncodedStatements.setAt(ancIdx, ancRow);
        addUnitTestRow(m, "(in[a,N])");
        const int32_t neutral = addUnitTestRow(m, "(in3[a,i0,a,+])");
        addUnitTestRule(m, { "(ancCustom[1,2,3,4,5,6])", "(in[7,1])" }, "(in3[7,2,7,4])");
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = arena.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinBlockRows rows;
        join.buildRows(m, arena, rows);
        join.markUnitRows(m, nullptr, gl::StoreSide{}, arena, rows);
        ASSERT_TRUE(rows.unitRows);
        ASSERT_EQ(rows.flags[rowOfSource(rows, neutral)] & gl::JoinFiring::kRowUnit, gl::JoinFiring::kRowUnit);
        arena.popTo(mark);
    }
}

TEST(join_firing, build_rows_fast_collect_caches_and_join_rule_seed_viability) {
    // 1. buildRows dense usedCoreMarks, frozen cache, non-main canonical caches, FlagSlot bits, and pre-marked Anchor*/=.
    {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.join_canonical_rows = true;
        ea.parameters.compressor_mode = false;
        gl::Memory& m = ea.body;

        const gl::NameId frozenParent = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("or_frozen_exp23"));
        const gl::NameId frozenChild = m.nameMap.encodePush(frozenParent, sp("sub_frozen_exp23"));
        const gl::NameId emptyScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("noclass_exp23"));
        const gl::NameId classScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("hasclass_exp23"));
        m.frozenOrBranches.mint(frozenParent);

        const std::string frozenScopeStr = m.nameMap.decode(frozenChild);
        const std::string emptyScopeStr = m.nameMap.decode(emptyScope);
        const std::string classScopeStr = m.nameMap.decode(classScope);

        const auto addScopedRow = [&](const char* text, const std::string& scope,
                                      bool local, bool fresh, bool mail) -> int32_t {
            gl::IntEncodedExpr e = gl::encodeExpression(sp(text), gl::StrSpan(scope), m.nameMap);
            e.maxIteration = -1;
            m.intEncodedStatements.push_back(e);
            m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                        gl::StatementFlags{ true, false });
            if (local) m.intLocalEncodedStatements.push_back(e);
            if (fresh) m.intLocalEncodedStatementsDelta.push_back(e);
            if (mail) m.intExternalStatements.push_back(e);
            return m.intEncodedStatements.size() - 1;
        };

        const int32_t idxAnc = addScopedRow("(AnchorPeano[N,i0,s,+,*,i1])", "main", true, false, false);
        const int32_t idxEq = addScopedRow("(=[a,b])", "main", false, true, false);
        addScopedRow("(usedP[a])", frozenScopeStr, true, false, false);
        addScopedRow("(usedP[b])", frozenScopeStr, true, false, false); // hits frozenCache
        addScopedRow("(unusedP[a])", "main", true, false, false);
        const int32_t idxEmpty1 = addScopedRow("(usedP[a])", emptyScopeStr, false, false, true);
        const int32_t idxEmpty2 = addScopedRow("(usedP[b])", emptyScopeStr, false, true, true); // hits noClassScopeCache
        const int32_t idxClass1 = addScopedRow("(usedP[canonAlpha])", classScopeStr, true, false, false);
        const int32_t idxClass2 = addScopedRow("(usedP2[canonAlpha])", classScopeStr, true, false, false); // hits nonMainCanonChecked

        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(m.nameMap.lookup(sp("usedP")), 0));
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(m.nameMap.lookup(sp("usedP2")), 0));
        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "canonAlpha", "canonZeta" }, m.nameMap);
        m.assignClassesById(classScope, { cls });

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);

        // Anchor, =, emptyScope (2), classScope (2) = 6 kept; frozen (2) and unused (1) dropped.
        ASSERT_EQ(prep.rows.count, 6);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxAnc)], gl::JoinFiring::kRowLocal);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxEq)], gl::JoinFiring::kRowNewLocal);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxEmpty1)], gl::JoinFiring::kRowMail);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxEmpty2)],
                  gl::JoinFiring::kRowNewLocal | gl::JoinFiring::kRowMail);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxClass1)], gl::JoinFiring::kRowLocal);
        ASSERT_EQ(prep.rows.flags[rowOfSource(prep.rows, idxClass2)], gl::JoinFiring::kRowLocal);

        const gl::NameId eqId = m.nameMap.lookup(sp("="));
        const gl::NameId ancId = m.nameMap.lookup(sp("AnchorPeano"));
        ASSERT_EQ(prep.rowPredMarks[eqId] & uint8_t{ 0x0C }, uint8_t{ 0x0C });
        ASSERT_EQ(prep.rowPredMarks[ancId] & uint8_t{ 0x0C }, uint8_t{ 0x0C });
        ga.popTo(mark);
    }

    // 2. joinRule early exit when seed matches predicate slice but fails fixed arg[0] or arity.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        addRow(m, "(seedP[wrongArg,x])", true, true, false);
        gl::tests::admitEveryStatementShape(m);
        gl::ScratchArena& ra = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset rm = ra.cursor();
        const int lv[1] = { 0 };
        const gl::IntEncodedExpr pArg0 = gl::encodeExpression(sp("(seedP[u_fixedNeed,1])"), sp("main"), m.nameMap);
        const gl::IntEncodedExpr pArity = gl::encodeExpression(sp("(seedP[1,2,3])"), sp("main"), m.nameMap);
        const int32_t head = m.ruleInterner.encode(sp("(neverOut[1])"));
        const int32_t impl = m.ruleInterner.encode(sp("(neverOut[1])"));
        gl::appendJoinRule(m.joinRules, &pArg0, 1, head, false, nullptr, 0, nullptr, 0,
            impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 701, ra, gl::JoinRuleStore::kPoolAll, 701);
        gl::appendJoinRule(m.joinRules, &pArity, 1, head, false, nullptr, 0, nullptr, 0,
            impl, gl::NameMap::MAIN_ID, lv, 1, gl::RuleJustification::implication,
            false, true, false, false, 702, ra, gl::JoinRuleStore::kPoolAll, 702);
        ra.popTo(rm);
        gl::refreshUsedAsPremise(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        const int64_t work = join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        ASSERT_EQ(work, 0);
        ASSERT_TRUE(recordKeys(pages).empty());
        pages.freePages();
        ga.popTo(mark);
    }
}

TEST(join_firing, cluster6b_scratch_translation_lmv_and_head_helpers) {
    // 1. `nextHashTableCapacity` boundary progression.
    ASSERT_EQ(gl::JoinFiring::nextHashTableCapacity(0), 16);
    ASSERT_EQ(gl::JoinFiring::nextHashTableCapacity(8), 16);
    ASSERT_EQ(gl::JoinFiring::nextHashTableCapacity(9), 32);
    ASSERT_EQ(gl::JoinFiring::nextHashTableCapacity(16), 32);
    ASSERT_EQ(gl::JoinFiring::nextHashTableCapacity(17), 64);

    // 2. `allocScratchArray`, `allocZeroedScratchArray`, and `allocStoreToBlockCache`.
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset baseMark = ga.cursor();
    int32_t* raw = gl::JoinFiring::allocScratchArray<int32_t>(ga, 4);
    for (int32_t i = 0; i < 4; ++i) raw[i] = 42;
    ga.popTo(baseMark);
    uint8_t* zeroed = gl::JoinFiring::allocZeroedScratchArray<uint8_t>(ga, 16);
    for (int32_t i = 0; i < 16; ++i) ASSERT_EQ(zeroed[i], 0);
    gl::Memory storeMemory;
    gl::NameMap& storeNames = storeMemory.nameMap;
    const gl::NameId sPred = storeNames.encode(sp("pShared"));
    const gl::NameId sFixed = storeNames.encode(sp("cKnown"));
    const gl::NameId sMiss = storeNames.encode(sp("cMissing"));
    const gl::NameId bPred = m.nameMap.encode(sp("pShared"));
    const gl::NameId bFixed = m.nameMap.encode(sp("cKnown"));
    int32_t cacheCount = 0;
    int32_t* cache = gl::JoinFiring::allocStoreToBlockCache(storeNames, ga, cacheCount);
    ASSERT_EQ(cacheCount, storeNames.nameCount() + 1);
    for (int32_t i = 0; i < cacheCount; ++i) ASSERT_EQ(cache[i], -1);

    // 3. `resolveCachedStoreName` and `translateJoinAtomToBlock`.
    ASSERT_EQ(gl::JoinFiring::resolveCachedStoreName(sPred, storeNames, m.nameMap, cache, cacheCount), bPred);
    ASSERT_EQ(cache[sPred], bPred);
    ASSERT_EQ(gl::JoinFiring::resolveCachedStoreName(sMiss, storeNames, m.nameMap, cache, cacheCount), 0);
    ASSERT_EQ(cache[sMiss], 0);
    gl::JoinAtom storeAtom{};
    storeAtom.nameId = sPred;
    storeAtom.arity = 2;
    storeAtom.variable[0] = 0;
    storeAtom.variable[1] = -1;
    storeAtom.fixedId[1] = sFixed;
    ASSERT_TRUE(gl::JoinFiring::translateJoinAtomToBlock(storeAtom, &storeNames, m.nameMap, cache, cacheCount));
    ASSERT_EQ(storeAtom.nameId, bPred);
    ASSERT_EQ(storeAtom.variable[0], 0);
    ASSERT_EQ(storeAtom.fixedId[1], bFixed);
    gl::JoinAtom missPredAtom = storeAtom;
    missPredAtom.nameId = sMiss;
    ASSERT_FALSE(gl::JoinFiring::translateJoinAtomToBlock(missPredAtom, &storeNames, m.nameMap, cache, cacheCount));
    gl::JoinAtom missFixedAtom{};
    missFixedAtom.nameId = sPred;
    missFixedAtom.arity = 1;
    missFixedAtom.variable[0] = -1;
    missFixedAtom.fixedId[0] = sMiss;
    ASSERT_FALSE(gl::JoinFiring::translateJoinAtomToBlock(missFixedAtom, &storeNames, m.nameMap, cache, cacheCount));
    gl::JoinAtom ownAtom{};
    ownAtom.nameId = bPred;
    ownAtom.arity = 1;
    ownAtom.variable[0] = -1;
    ownAtom.fixedId[0] = bFixed;
    ASSERT_TRUE(gl::JoinFiring::translateJoinAtomToBlock(ownAtom, nullptr, m.nameMap, nullptr, 0));
    ownAtom.fixedId[0] = 0;
    ASSERT_FALSE(gl::JoinFiring::translateJoinAtomToBlock(ownAtom, nullptr, m.nameMap, nullptr, 0));
    ownAtom.fixedId[0] = bFixed;
    ownAtom.nameId = 0;
    ASSERT_FALSE(gl::JoinFiring::translateJoinAtomToBlock(ownAtom, nullptr, m.nameMap, nullptr, 0));

    // 4. `classifyHeadAtom` returns `0` (non-flat / bad `u_`), `1` (resolved), and `2` (missing name resets `out`).
    gl::JoinAtom headOut{};
    headOut.nameId = 999;
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(&(=[1,2])(=[2,1]))"), m.nameMap, 2, headOut), 0);
    ASSERT_EQ(headOut.nameId, 0);
    headOut.nameId = 999;
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(pShared[u_u_c])"), m.nameMap, 1, headOut), 0);
    ASSERT_EQ(headOut.nameId, 0);
    headOut.nameId = 999;
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(pShared[u_])"), m.nameMap, 1, headOut), 0);
    ASSERT_EQ(headOut.nameId, 0);
    headOut.nameId = 999;
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(pNeverSeen[u_u_c])"), m.nameMap, 1, headOut), 0);
    ASSERT_EQ(headOut.nameId, 0);
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("!(pShared[1,u_cKnown])"), m.nameMap, 1, headOut), 1);
    ASSERT_EQ(headOut.nameId, bPred);
    ASSERT_EQ(headOut.negation, 1);
    ASSERT_EQ(headOut.variable[0], 0);
    ASSERT_EQ(headOut.variable[1], -1);
    ASSERT_EQ(headOut.fixedId[1], bFixed);
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(pNeverSeen[1])"), m.nameMap, 1, headOut), 2);
    ASSERT_EQ(headOut.nameId, 0);
    headOut.nameId = 999;
    ASSERT_EQ(gl::JoinFiring::classifyHeadAtom(sp("(pShared[u_cNeverSeen])"), m.nameMap, 1, headOut), 2);
    ASSERT_EQ(headOut.nameId, 0);

    // 5. `classifyJoinRuleLmv` across head, markers, and `ordis2Demand` justifications.
    auto classifyLmv = [&](bool isMarker, bool ordis2Demand, gl::RuleJustification justification) {
        const gl::ArenaOffset blobMark = ga.cursor();
        int32_t blobLength = 0;
        const char* blob = gl::serializeLmvIdsBlob(ga, 0, isMarker, nullptr, 0, nullptr, 0, 0,
                                                   gl::NameMap::MAIN_ID, nullptr, 0, justification,
                                                   false, false, false, ordis2Demand, blobLength);
        const gl::JoinRuleLmvFlags flags = gl::JoinFiring::classifyJoinRuleLmv(gl::LmvBlobView(blob, blobLength));
        ga.popTo(blobMark);
        return flags;
    };
    const gl::JoinRuleLmvFlags headFlags = classifyLmv(false, false, gl::RuleJustification::implication);
    ASSERT_TRUE(headFlags.isHeadRule && !headFlags.isNonGoalMarker && !headFlags.isGoalBacktrack && !headFlags.requiresPure);
    const gl::JoinRuleLmvFlags goalMarkerFlags = classifyLmv(true, false, gl::RuleJustification::goalDemand);
    ASSERT_TRUE(!goalMarkerFlags.isHeadRule && !goalMarkerFlags.isNonGoalMarker && !goalMarkerFlags.requiresPure);
    const gl::JoinRuleLmvFlags nonGoalMarkerFlags = classifyLmv(true, false, gl::RuleJustification::implication);
    ASSERT_TRUE(!nonGoalMarkerFlags.isHeadRule && nonGoalMarkerFlags.isNonGoalMarker && nonGoalMarkerFlags.requiresPure);
    const gl::JoinRuleLmvFlags goalBacktrackMarkerFlags = classifyLmv(true, false, gl::RuleJustification::goalBacktrack);
    ASSERT_TRUE(!goalBacktrackMarkerFlags.isHeadRule && !goalBacktrackMarkerFlags.isNonGoalMarker
                && !goalBacktrackMarkerFlags.isGoalBacktrack && goalBacktrackMarkerFlags.requiresPure);
    const gl::JoinRuleLmvFlags btFlags = classifyLmv(false, true, gl::RuleJustification::goalBacktrack);
    ASSERT_TRUE(!btFlags.isHeadRule && !btFlags.isNonGoalMarker && btFlags.isGoalBacktrack && !btFlags.requiresPure);
    const gl::JoinRuleLmvFlags goalDemandOrdisFlags = classifyLmv(false, true, gl::RuleJustification::goalDemand);
    ASSERT_TRUE(!goalDemandOrdisFlags.isHeadRule && !goalDemandOrdisFlags.isNonGoalMarker
                && !goalDemandOrdisFlags.isGoalBacktrack && !goalDemandOrdisFlags.requiresPure);
    const gl::JoinRuleLmvFlags intFlags = classifyLmv(false, true, gl::RuleJustification::integration);
    ASSERT_TRUE(!intFlags.isHeadRule && !intFlags.isGoalBacktrack && !intFlags.requiresPure);
    const gl::JoinRuleLmvFlags plainOrdisFlags = classifyLmv(false, true, gl::RuleJustification::none);
    ASSERT_TRUE(!plainOrdisFlags.isHeadRule && !plainOrdisFlags.isGoalBacktrack && plainOrdisFlags.requiresPure);

    // 6. `markPredicatePresence`, `noteAtomVariableLimit`, `findPredicateSliceEnd`, `findSameContentEnd`.
    uint8_t marks[8]{};
    uint64_t bloom = 0;
    gl::JoinFiring::markPredicatePresence(3, 0, marks, 8, bloom);
    ASSERT_EQ(marks[3], uint8_t{ 0x01 });
    ASSERT_NE(bloom & gl::OwnJoinRuleIndex::predBloomBit(3, 0), uint64_t{ 0 });
    gl::JoinFiring::markPredicatePresence(3, 1, marks, 8, bloom);
    ASSERT_EQ(marks[3], uint8_t{ 0x03 });
    ASSERT_NE(bloom & gl::OwnJoinRuleIndex::predBloomBit(3, 1), uint64_t{ 0 });

    int32_t variableLimit = 0;
    gl::JoinFiring::noteAtomVariableLimit(storeAtom, variableLimit);
    ASSERT_EQ(variableLimit, 1);
    gl::JoinAtom highVarAtom{};
    highVarAtom.arity = 2;
    highVarAtom.variable[0] = 4;
    highVarAtom.variable[1] = 2;
    gl::JoinFiring::noteAtomVariableLimit(highVarAtom, variableLimit);
    ASSERT_EQ(variableLimit, 5);

    gl::JoinRow runRows[4]{};
    runRows[0].nameId = 10; runRows[0].arity = 2; runRows[0].arg[0] = 1; runRows[0].arg[1] = 2; runRows[0].source = 0;
    runRows[1].nameId = 10; runRows[1].arity = 2; runRows[1].arg[0] = 1; runRows[1].arg[1] = 2; runRows[1].source = 1;
    runRows[2].nameId = 10; runRows[2].arity = 2; runRows[2].arg[0] = 1; runRows[2].arg[1] = 3; runRows[2].source = 2;
    runRows[3].nameId = 10; runRows[3].negation = 1; runRows[3].arity = 2; runRows[3].arg[0] = 1; runRows[3].arg[1] = 3;
    ASSERT_EQ(gl::JoinFiring::findPredicateSliceEnd(runRows, 4, 0), 3);
    ASSERT_EQ(gl::JoinFiring::findPredicateSliceEnd(runRows, 4, 3), 4);
    ASSERT_EQ(gl::JoinFiring::findSameContentEnd(runRows, 4, 0), 2);
    ASSERT_EQ(gl::JoinFiring::findSameContentEnd(runRows, 4, 2), 3);

    // 7. `mainKnownHeadMustBeKept` covers sole goal, multi-goal, primed contradiction, and recursion.
    const std::string posHeadText = "(pShared[cKnown])";
    const std::string negHeadText = "!(pShared[cKnown])";
    const gl::NameId posHeadId = m.nameMap.encode(gl::StrSpan(posHeadText));
    const gl::NameId otherGoalId = m.nameMap.encode(sp("(pOther[cKnown])"));
    ASSERT_FALSE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    m.intToBeProved.assignSet(gl::packStatementKey(posHeadId, gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_TRUE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    m.intToBeProved.assignSet(gl::packStatementKey(otherGoalId, gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_FALSE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    m.primedForContradiction = true;
    ASSERT_FALSE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    const gl::NameId negHeadId = m.nameMap.encode(gl::StrSpan(negHeadText));
    m.intKnownStatements.insert(gl::StatementKey{ negHeadId, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
    ASSERT_TRUE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    ASSERT_TRUE(gl::JoinFiring::mainKnownHeadMustBeKept(m, 0, gl::StrSpan(posHeadText), 0u));
    m.primedForContradiction = false;
    m.isPartOfRecursion = true;
    ASSERT_TRUE(gl::JoinFiring::mainKnownHeadMustBeKept(m, posHeadId, gl::StrSpan{}, 0u));
    ga.popTo(baseMark);
}

TEST(hash_rule_evaluator, cluster6c_scope_level_reflexive_origin_and_deactivation_helpers) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchArena& sArena = gl::workerStringScratch();
    const gl::ArenaOffset gMark = gArena.cursor();
    const gl::ArenaOffset sMark = sArena.cursor();

    // 1. `allocArenaArray` zero and non-zero aligned allocation.
    ASSERT_TRUE(gl::HashRuleEvaluator::allocArenaArray<int>(gArena, 0) == nullptr);
    int* arr = gl::HashRuleEvaluator::allocArenaArray<int>(gArena, 3);
    ASSERT_TRUE(arr != nullptr);
    arr[0] = 7; arr[1] = 11; arr[2] = 13;
    ASSERT_EQ(arr[0] + arr[1] + arr[2], 31);

    // 2. `isScopeFiltered`.
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branchA = m.nameMap.encodePush(mainId, sp("branchA6c"));
    const gl::NameId childA = m.nameMap.encodePush(branchA, sp("child6c"));
    const gl::NameId branchB = m.nameMap.encodePush(mainId, sp("branchB6c"));
    ASSERT_FALSE(gl::HashRuleEvaluator::isScopeFiltered(m, childA));
    m.intValidityNamesToFilter.mint(branchA);
    ASSERT_TRUE(gl::HashRuleEvaluator::isScopeFiltered(m, childA));
    ASSERT_FALSE(gl::HashRuleEvaluator::isScopeFiltered(m, branchB));

    gl::IntEncodedExpr pSame{}; pSame.validityId = branchA; pSame.isAnchor = false;
    gl::IntEncodedExpr pMainAnchor{}; pMainAnchor.validityId = mainId; pMainAnchor.isAnchor = true;
    const gl::IntEncodedExpr* okPremises[2] = { &pSame, &pMainAnchor };

    // 3. `fillFiringPremises` and `formatReflexiveEqualityScratch`.
    gl::FiringPremises fp;
    fp.combinedCount = 9;
    fp.levelsReady = true;
    fp.premisesSealed = true;
    fp.sealedCount = 4;
    gl::HashRuleEvaluator::fillFiringPremises(fp, okPremises, 2, mainId, sp("main"), true, 4);
    ASSERT_EQ(fp.count, 2);
    ASSERT_EQ(fp.premise[0], &pSame);
    ASSERT_EQ(fp.premise[1], &pMainAnchor);
    ASSERT_EQ(fp.consensusValidityId, mainId);
    ASSERT_TRUE(gl::equalSpans(fp.validityView, sp("main")));
    ASSERT_TRUE(fp.pure);
    ASSERT_EQ(fp.iteration, 5);
    ASSERT_TRUE(fp.combinedLevels == nullptr);
    ASSERT_EQ(fp.combinedCount, 0);
    ASSERT_FALSE(fp.levelsReady);
    ASSERT_FALSE(fp.premisesSealed);
    ASSERT_EQ(fp.sealedCount, 0);

    gl::IntEncodedExpr refl{};
    refl.nameId = m.nameMap.encode(sp("="));
    refl.argFullId[0] = m.nameMap.encode(sp("alpha6c"));
    refl.argFullId[1] = refl.argFullId[0];
    refl.arity = 2;
    refl.negation = 0;
    const gl::StrSpan reflText = gl::HashRuleEvaluator::formatReflexiveEqualityScratch(sArena, m.nameMap, refl);
    ASSERT_TRUE(gl::equalSpans(reflText, sp("(=[alpha6c,alpha6c])")));

    // 4. `headDeactivatesAtMain` across sole-goal, multi-goal, compressor-mode, lazy-lookup,
    //    lazy-scratch, contradiction, and recursion branches.
    const std::string goalStr = "(pGoal6c[c6c])";
    const std::string negGoalStr = "!(pGoal6c[c6c])";
    const gl::NameId goalId = m.nameMap.encode(gl::StrSpan(goalStr));
    const gl::NameId secondGoalId = m.nameMap.encode(sp("(pGoal6cSecond[c6c])"));
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, branchB, &sArena));
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, nullptr));
    m.intToBeProved.assignSet(gl::packStatementKey(goalId, mainId), nullptr, 0);
    ASSERT_TRUE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, true, false));
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, false, false));
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), 0, mainId, &sArena, true, false));
    ASSERT_TRUE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), 0, mainId, &sArena, true, true));
    m.intToBeProved.assignSet(gl::packStatementKey(secondGoalId, mainId), nullptr, 0);
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, true, false));
    m.primedForContradiction = true;
    ASSERT_FALSE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, false, false));
    const gl::NameId negGoalId = m.nameMap.encode(gl::StrSpan(negGoalStr));
    m.intKnownStatements.insert(gl::StatementKey{ negGoalId, mainId }, gl::StatementFlags{ true, false });
    ASSERT_TRUE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, false, false));
    ASSERT_TRUE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, nullptr, false, false));
    m.primedForContradiction = false;
    m.isPartOfRecursion = true;
    ASSERT_TRUE(gl::HashRuleEvaluator::headDeactivatesAtMain(m, gl::StrSpan(goalStr), goalId, mainId, &sArena, false, false));
    m.isPartOfRecursion = false;
    m.primedForContradiction = true;

    // 5. `appendNonNegativeLevels`, `sortAndUniqueLevels`, and `mergeRuleLevels`.
    int mixedLevels[3] = { -1, 2, 5 };
    m.intStatementLevelsMap.assignSet(gl::StatementKey{ goalId, mainId }, mixedLevels, 3);
    int levelBuf[4]{};
    int levelCount = 0;
    gl::HashRuleEvaluator::appendNonNegativeLevels(m, 0, mainId, levelBuf, levelCount, 4);
    gl::HashRuleEvaluator::appendNonNegativeLevels(m, goalId, 0, levelBuf, levelCount, 4);
    gl::HashRuleEvaluator::appendNonNegativeLevels(m, negGoalId, mainId, levelBuf, levelCount, 4);
    ASSERT_EQ(levelCount, 0);
    gl::HashRuleEvaluator::appendNonNegativeLevels(m, goalId, mainId, levelBuf, levelCount, 4);
    ASSERT_EQ(levelCount, 2);
    ASSERT_EQ(levelBuf[0], 2);
    ASSERT_EQ(levelBuf[1], 5);

    ASSERT_EQ(gl::HashRuleEvaluator::sortAndUniqueLevels(nullptr, 0), 0);
    int oneLevel[1] = { 9 };
    ASSERT_EQ(gl::HashRuleEvaluator::sortAndUniqueLevels(oneLevel, 1), 1);
    int twoLevels[2] = { 4, 2 };
    ASSERT_EQ(gl::HashRuleEvaluator::sortAndUniqueLevels(twoLevels, 2), 2);
    ASSERT_EQ(twoLevels[0], 2);
    ASSERT_EQ(twoLevels[1], 4);
    int twoDup[2] = { 3, 3 };
    ASSERT_EQ(gl::HashRuleEvaluator::sortAndUniqueLevels(twoDup, 2), 1);
    int manyLevels[5] = { 5, 1, 3, 1, 2 };
    ASSERT_EQ(gl::HashRuleEvaluator::sortAndUniqueLevels(manyLevels, 5), 4);
    ASSERT_EQ(manyLevels[0], 1);
    ASSERT_EQ(manyLevels[3], 5);

    const int baseLevels[2] = { 2, 4 };
    fp.combinedLevels = baseLevels;
    fp.combinedCount = 2;
    const int32_t valueId = m.ruleInterner.encode(sp("(=[1,u_c6c])"));
    const int32_t ruleId = m.ruleInterner.encode(sp("(>[1](in[1,u_1])(=[1,u_c6c]))"));
    int32_t emptyBlobLen = 0;
    const char* emptyBlob = gl::serializeLmvIdsBlob(gArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, mainId, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, emptyBlobLen);
    const gl::LmvBlobView emptyLmv(emptyBlob, emptyBlobLen);
    const int* mergedPtr = nullptr;
    int mergedCount = 0;
    gl::HashRuleEvaluator::mergeRuleLevels(fp, emptyLmv, gArena, true, mergedPtr, mergedCount);
    ASSERT_EQ(mergedPtr, baseLevels);
    ASSERT_EQ(mergedCount, 2);
    const int extraLevels[3] = { 3, 1, 2 };
    int32_t lvlBlobLen = 0;
    const char* lvlBlob = gl::serializeLmvIdsBlob(gArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, mainId, extraLevels, 3, gl::RuleJustification::implication,
        false, true, false, false, lvlBlobLen);
    const gl::LmvBlobView lvlLmv(lvlBlob, lvlBlobLen);
    gl::HashRuleEvaluator::mergeRuleLevels(fp, lvlLmv, gArena, true, mergedPtr, mergedCount);
    ASSERT_EQ(mergedCount, 4);
    ASSERT_EQ(mergedPtr[0], 1);
    ASSERT_EQ(mergedPtr[1], 2);
    ASSERT_EQ(mergedPtr[2], 3);
    ASSERT_EQ(mergedPtr[3], 4);
    const int negExtraLevels[2] = { -1, 6 };
    int32_t negLvlBlobLen = 0;
    const char* negLvlBlob = gl::serializeLmvIdsBlob(gArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, mainId, negExtraLevels, 2, gl::RuleJustification::implication,
        false, true, false, false, negLvlBlobLen);
    const gl::LmvBlobView negLvlLmv(negLvlBlob, negLvlBlobLen);
    gl::HashRuleEvaluator::mergeRuleLevels(fp, negLvlLmv, gArena, false, mergedPtr, mergedCount);
    ASSERT_EQ(mergedCount, 4);
    ASSERT_EQ(mergedPtr[0], -1);
    ASSERT_EQ(mergedPtr[1], 2);
    ASSERT_EQ(mergedPtr[2], 4);
    ASSERT_EQ(mergedPtr[3], 6);

    // 6. `instantiateTemplateScratch` and `hasSingleNonEqOrigin`.

    gl::StrReplacement pair[1];
    pair[0].key = sp("1");
    pair[0].value = sp("omega");
    const gl::StrSpan inst = gl::HashRuleEvaluator::instantiateTemplateScratch(
        sArena, sp("(p6c[1,u_c])"), pair, 1);
    ASSERT_TRUE(gl::equalSpans(inst, sp("(p6c[omega,c])")));

    ASSERT_FALSE(gl::HashRuleEvaluator::hasSingleNonEqOrigin(m, sp("(=[a,a])"), sp("main")));
    ASSERT_FALSE(gl::HashRuleEvaluator::hasSingleNonEqOrigin(m, gl::StrSpan(goalStr), sp("main")));
    const gl::OriginDep dep{ sp("(r6c[])"), sp("main") };
    gl::addInternalMailOrigin(m.sameIterationInternalMail, m.originInterner,
        gl::StrSpan(goalStr), sp("main"), gl::OriginTag::implication, &dep, 1, 1);
    gl::addInternalMailOrigin(m.sameIterationInternalMail, m.originInterner,
        sp("(=[a,a])"), sp("main"), gl::OriginTag::implication, &dep, 1, 1);
    int64_t goalPk = 0;
    int64_t eqPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(m.originInterner, gl::StrSpan(goalStr), sp("main"), goalPk));
    ASSERT_TRUE(gl::lookupOriginKey(m.originInterner, sp("(=[a,a])"), sp("main"), eqPk));
    m.exprOriginMap.assignRun(goalPk, { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
    m.exprOriginMap.assignRun(eqPk, { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
    ASSERT_TRUE(gl::HashRuleEvaluator::hasSingleNonEqOrigin(m, gl::StrSpan(goalStr), sp("main")));
    ASSERT_FALSE(gl::HashRuleEvaluator::hasSingleNonEqOrigin(m, sp("(=[a,a])"), sp("main")));

    // 7. `sealImplicationTag` and `sealRuleCitation`.
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    gl::JoinCitationCache cache;
    fp.citations = nullptr;
    const gl::SealedString uncachedTag = gl::HashRuleEvaluator::sealImplicationTag(fp, pages);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(uncachedTag), sp("implication")));
    const gl::SealedExpressionWithValidity uncachedCite =
        gl::HashRuleEvaluator::sealRuleCitation(fp, pages, sp("(r1[])"), sp("main"));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(uncachedCite.original), sp("(r1[])")));
    fp.citations = &cache;
    const gl::SealedString cachedTag1 = gl::HashRuleEvaluator::sealImplicationTag(fp, pages);
    const gl::SealedString cachedTag2 = gl::HashRuleEvaluator::sealImplicationTag(fp, pages);
    ASSERT_EQ(cachedTag1.data(), cachedTag2.data());
    const gl::SealedExpressionWithValidity cachedCite1 =
        gl::HashRuleEvaluator::sealRuleCitation(fp, pages, sp("(r2[])"), sp("main"));
    const gl::SealedExpressionWithValidity cachedCite2 =
        gl::HashRuleEvaluator::sealRuleCitation(fp, pages, sp("(ignored[])"), sp("other"));
    ASSERT_EQ(cachedCite1.original.data(), cachedCite2.original.data());
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(cachedCite2.original), sp("(r2[])")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(cachedCite2.validityName), sp("main")));

    // 7b. `populateHeadFiringRecord`, `mintScopedRuleDedupKey`, and `emitInternalHeadSignal`.
    fp.joinChunk = 17;
    gl::FiringRecord headRec;
    gl::HashRuleEvaluator::populateHeadFiringRecord(
        fp, pages, gl::StrSpan(goalStr), sp("main"), gl::SealedSpan<int>(),
        true, false, true, false, true, 5, false, mainId, goalId, headRec);
    ASSERT_FALSE(headRec.isMarker);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(headRec.rplExpr2), gl::StrSpan(goalStr)));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(headRec.validityName), sp("main")));
    ASSERT_EQ(headRec.validityName.data(), cache.mainScope.data());
    ASSERT_EQ(headRec.originTag.data(), cachedTag1.data());
    ASSERT_TRUE(headRec.doNotDisintegrate && !headRec.recursionHead && headRec.allowOrDisintegration);
    ASSERT_TRUE(!headRec.alreadyKnown && headRec.forceExistence && headRec.gatedChecked && !headRec.isBracketHead);
    ASSERT_EQ(headRec.iteration, 5);
    ASSERT_EQ(headRec.joinChunk, 17);
    ASSERT_EQ(headRec.validityId, mainId);
    ASSERT_EQ(headRec.knownHeadId, goalId);

    gl::DirtyState dedupDirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> dedupKeys(&gArena, &dedupDirty);
    ASSERT_TRUE(gl::HashRuleEvaluator::mintScopedRuleDedupKey(sArena, dedupKeys, sp("main"), 12, gl::StrSpan(goalStr)));
    ASSERT_FALSE(gl::HashRuleEvaluator::mintScopedRuleDedupKey(sArena, dedupKeys, sp("main"), 12, gl::StrSpan(goalStr)));
    ASSERT_TRUE(gl::HashRuleEvaluator::mintScopedRuleDedupKey(sArena, dedupKeys, sp("other"), 12, gl::StrSpan(goalStr)));
    ASSERT_TRUE(gl::HashRuleEvaluator::mintScopedRuleDedupKey(sArena, dedupKeys, sp("main"), 13, gl::StrSpan(goalStr)));
    ASSERT_TRUE(gl::HashRuleEvaluator::mintScopedRuleDedupKey(sArena, dedupKeys, sp("main"), 12, sp("(pOther6c[c])")));

    gl::HashRuleEvaluator::emitInternalHeadSignal(m, headRec, gl::StrSpan(goalStr), sp("main"), true);
    bool sigDnd = false, sigAod = false, sigRh = false, sigOr = false, sigForced = false, sigImplied = false;
    int32_t sigIter = -1, sigDepth = -1;
    const int64_t goalOriginKey = gl::packOriginKey(m.nameMap.encode(gl::StrSpan(goalStr)), mainId);
    m.sameIterationInternalMail.getDisintegrationSignal(
        goalOriginKey, sigDnd, sigAod, sigIter, &sigRh, &sigOr, &sigDepth, &sigForced, &sigImplied);
    ASSERT_TRUE(sigForced && sigImplied);

    headRec.originTag = gl::SealedString::copyFrom(pages, "equality1", 9);
    const std::string otherHeadStr = "(pNonImp6c[c])";
    gl::HashRuleEvaluator::emitInternalHeadSignal(m, headRec, gl::StrSpan(otherHeadStr), sp("main"), false);
    const int64_t otherOriginKey = gl::packOriginKey(m.nameMap.encode(gl::StrSpan(otherHeadStr)), mainId);
    m.sameIterationInternalMail.getDisintegrationSignal(
        otherOriginKey, sigDnd, sigAod, sigIter, &sigRh, &sigOr, &sigDepth, &sigForced, &sigImplied);
    ASSERT_TRUE(!sigForced && !sigImplied);

    pages.seal();
    pages.freePages();

    // 8. `resolveBlockRuleId` and `isRuleInductionHypothesis`.
    ASSERT_EQ(gl::HashRuleEvaluator::resolveBlockRuleId(m, ea.parameters, m.ruleInterner, false, ruleId), ruleId);
    gl::Memory storeMemory;
    gl::ValueInterner& storeInterner = storeMemory.ruleInterner;
    const int32_t mintedStoreId = storeInterner.encode(m.ruleInterner.decodeView(ruleId));
    ASSERT_EQ(gl::HashRuleEvaluator::resolveBlockRuleId(m, ea.parameters, storeInterner, true, mintedStoreId), ruleId);
    const int32_t missingStoreId = storeInterner.encode(sp("(>[1](in[1,u_1])(pMissing6c[1]))"));
    const bool savedTrack = ea.parameters.trackHistory;
    const gl::InferenceEngine savedEngine = ea.parameters.inference_engine;
    ea.parameters.trackHistory = false;
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    ASSERT_EQ(gl::HashRuleEvaluator::resolveBlockRuleId(m, ea.parameters, storeInterner, true, missingStoreId), -missingStoreId);
    ea.parameters.trackHistory = savedTrack;
    ea.parameters.inference_engine = savedEngine;

    ASSERT_FALSE(gl::HashRuleEvaluator::isRuleInductionHypothesis(m, m.ruleInterner, false, ruleId));
    m.recursionAuxyImplId = ruleId;
    ASSERT_TRUE(gl::HashRuleEvaluator::isRuleInductionHypothesis(m, m.ruleInterner, false, ruleId));
    ASSERT_FALSE(gl::HashRuleEvaluator::isRuleInductionHypothesis(m, storeInterner, true, missingStoreId));

    sArena.popTo(sMark);
    gArena.popTo(gMark);
}

TEST(join_firing, known_head_chunk_dedup_prebuilt_flags_and_inplace_upgrade) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::IntEncodedExpr e1 = addRow(m, "(in[a,b])", true, true, false, 2);
    const gl::IntEncodedExpr e2 = addRow(m, "(in[c,d])", true, true, false, 1);
    const int lv1[1] = { 1 };
    const int lv0[1] = { 0 };
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e1.originalId, e1.validityId), lv1, 1);
    m.intStatementLevelsMap.assignSet(gl::packStatementKey(e2.originalId, e2.validityId), lv0, 1);

    const int32_t headValId = m.ruleInterner.encode(sp("(out[1])"));
    const int32_t ruleAId = m.ruleInterner.encode(sp("(>[1](in[1,u_b])(out[1]))"));
    const int32_t ruleBId = m.ruleInterner.encode(sp("(>[1](in[1,u_d])(out[1]))"));
    int32_t lenA = 0, lenB = 0;
    const char* blobA = gl::serializeLmvIdsBlob(genArena, headValId, false, nullptr, 0, nullptr, 0,
        ruleAId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, false, false, false, lenA);
    const char* blobB = gl::serializeLmvIdsBlob(genArena, headValId, false, nullptr, 0, nullptr, 0,
        ruleBId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        true, true, false, false, lenB);
    const gl::LmvBlobView lmvA(blobA, lenA);
    const gl::LmvBlobView lmvB(blobB, lenB);

    gl::StrReplacement pairs[1];
    pairs[0].key = sp("1"); pairs[0].value = sp("a");

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    {
        gl::JoinChunkDedup chunkDedup(&genArena);
        const gl::IntEncodedExpr* prem1[1] = { &e1 };
        const gl::IntEncodedExpr* prem2[1] = { &e2 };

        // 1. Unknown plain head in chunk 0: first emit, then flag+iteration upgrade (no new record),
        //    then level+originDeps upgrade in place (still one record).
        {
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem1, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            fp.prebuiltHitValidityId = mainId;
            fp.prebuiltKnownChecked = true;
            fp.prebuiltAlreadyKnown = false;
            ea.ruleEvaluator.fireRuleRecord(m, fp, lmvA, m.ruleInterner, false, pairs, 1, 0u, pages,
                                            false, sp("(out[a])"));
        }
        {
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem1, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            fp.prebuiltHitValidityId = mainId;
            fp.prebuiltKnownChecked = true;
            fp.prebuiltAlreadyKnown = false;
            ea.ruleEvaluator.fireRuleRecord(m, fp, lmvB, m.ruleInterner, false, pairs, 1, 0u, pages,
                                            false, sp("(out[a])"));
        }
        {
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem2, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            fp.prebuiltHitValidityId = mainId;
            fp.prebuiltKnownChecked = true;
            fp.prebuiltAlreadyKnown = false;
            ea.ruleEvaluator.fireRuleRecord(m, fp, lmvB, m.ruleInterner, false, pairs, 1, 0u, pages,
                                            false, sp("(out[a])"));
        }

        // 2. Duplicate alreadyKnown plain heads across chunks 1 and 2 collapse monotonically to one.
        for (int32_t chunk : { 1, 1, 2 }) {
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, prem1, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = chunk;
            fp.prebuiltHitValidityId = mainId;
            fp.prebuiltKnownChecked = true;
            fp.prebuiltAlreadyKnown = true;
            ea.ruleEvaluator.fireRuleRecord(m, fp, lmvA, m.ruleInterner, false, pairs, 1, 0u, pages,
                                            false, sp("(out[a])"));
        }
    }

    pages.seal();
    int32_t unknownCount = 0;
    int32_t knownCount = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (r.alreadyKnown) {
            ++knownCount;
        } else {
            ++unknownCount;
            ASSERT_FALSE(r.doNotDisintegrate);
            ASSERT_TRUE(r.allowOrDisintegration);
            ASSERT_EQ(r.iteration, 2);
            ASSERT_EQ(r.levels.size(), 1);
            ASSERT_EQ(r.levels[0], 0);
            ASSERT_TRUE(r.originDeps.size() >= 1);
            ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.originDeps[0].original),
                                       sp("(>[1](in[1,u_d])(out[1]))")));
        }
    });
    ASSERT_EQ(unknownCount, 1);
    ASSERT_EQ(knownCount, 1);
    pages.freePages();
    genArena.popTo(mark);
}

TEST(join_firing, completed_pools_prune_and_per_head_u_check) {
    // 1. Per-argument `argHasU` lets `exactRowIndex` drop `(knownOut[zero])` even when an unrelated
    //    row carries embedded `"u_"` (`(other[u_u_zero])`).
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_skip_known_heads = true;
        ea.parameters.join_drop_known_heads = true;
        gl::Memory& m = ea.body;
        addScopedRow(m, "(other[u_u_zero])", "main", true, true, false);
        addScopedRow(m, "(trigger[zero])", "main", true, true, false);
        addScopedRow(m, "(knownOut[zero])", "main", true, true, false);
        installLocal(ea, "(>[1](other[1])(otherOut[1]))");
        installLocal(ea, "(>[1](trigger[1])(knownOut[1]))");
        installLocal(ea, "(>[1](trigger[1])(freshOut[1]))");
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_TRUE(prep.anyRowArgHasEmbeddedU);
        const gl::NameId zeroId = m.nameMap.lookup(sp("zero"));
        const gl::NameId uZeroId = m.nameMap.lookup(sp("u_zero"));
        ASSERT_TRUE(zeroId > 0 && zeroId < prep.argHasUCount);
        ASSERT_TRUE(uZeroId > 0 && uZeroId < prep.argHasUCount);
        ASSERT_EQ(prep.argHasU[zeroId], uint8_t{ 1 });
        ASSERT_EQ(prep.argHasU[uZeroId], uint8_t{ 2 });

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        ASSERT_TRUE(keys.count("H (otherOut[zero])@main") == 1);
        ASSERT_TRUE(keys.count("H (freshOut[zero])@main") == 1);
        ASSERT_TRUE(keys.count("H (knownOut[zero])@main") == 0);
    }

    // 2. Multi-pool rule fires each binding once across `kPoolMailed`, `kPoolAll`, and `kPoolLocal`
    //    even with early `completedPoolsPrune` inside `foldRowIntoDepthState`.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        gl::Memory& m = ea.body;
        addScopedRow(m, "(pA[x])", "main", true, false, false);
        addScopedRow(m, "(pB[x])", "main", false, false, true);
        addScopedRow(m, "(pA[y])", "main", true, true, false);
        installLocal(ea, "(>[1](pA[1])(>[](pB[1])(pairOut[1])))",
                     { "(pA[1])", "(pB[1])" }, "(pairOut[1])", {});
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        int32_t pairCount = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (!r.isMarker && !r.isOrdis2Demand
                && gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(pairOut[x])"))) {
                ++pairCount;
            }
        });
        pages.freePages();
        ga.popTo(mark);
        ASSERT_EQ(pairCount, 1);
    }
}

TEST(join_firing, fast_chunk_dedup_single_level_known_drop_and_two_remaining) {
    // 1. Exhaustive verification of `levelMaskLexLess` against `levelsLexLess` over all
    //    64x64 pairs of level subsets in `{0..5}`, top-bit (`1ULL << 63`) boundaries,
    //    `isAnchorBlock`, `populateVerifiedFiringPremises`, and `ensureFiringLevels` overflow (`>= 64`).
    {
        for (uint64_t a = 0; a < 64; ++a) {
            int arrA[6];
            int32_t nA = 0;
            for (int b = 0; b < 6; ++b) if ((a & (uint64_t{ 1 } << b)) != 0) arrA[nA++] = b;
            for (uint64_t b = 0; b < 64; ++b) {
                int arrB[6];
                int32_t nB = 0;
                for (int k = 0; k < 6; ++k) if ((b & (uint64_t{ 1 } << k)) != 0) arrB[nB++] = k;
                ASSERT_EQ(gl::HashRuleEvaluator::levelMaskLexLess(a, b),
                          gl::HashRuleEvaluator::levelsLexLess(arrA, nA, arrB, nB));
            }
        }
        const uint64_t bit62 = uint64_t{ 1 } << 62;
        const uint64_t bit63 = uint64_t{ 1 } << 63;
        ASSERT_TRUE(gl::HashRuleEvaluator::levelMaskLexLess(0ULL, bit63));
        ASSERT_FALSE(gl::HashRuleEvaluator::levelMaskLexLess(bit63, 0ULL));
        ASSERT_FALSE(gl::HashRuleEvaluator::levelMaskLexLess(bit63, bit63));
        ASSERT_TRUE(gl::HashRuleEvaluator::levelMaskLexLess(bit62 | bit63, bit63));
        ASSERT_FALSE(gl::HashRuleEvaluator::levelMaskLexLess(bit63, bit62 | bit63));
        ASSERT_TRUE(gl::HashRuleEvaluator::levelMaskLexLess(bit62, bit62 | bit63));
        ASSERT_FALSE(gl::HashRuleEvaluator::levelMaskLexLess(bit62 | bit63, bit62));

        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        ASSERT_FALSE(ea.ruleEvaluator.isAnchorBlock(m));
        gl::Memory anchorLb;
        anchorLb.setExprKey("(" + ea.anchorInfo.name + "[a])");
        ASSERT_TRUE(ea.ruleEvaluator.isAnchorBlock(anchorLb));

        const gl::IntEncodedExpr e = addScopedRow(m, "(p[a])", "main", true, true, false);
        const gl::NameId mainId = m.nameMap.lookup(sp("main"));
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(e.originalId, mainId), 70);
        const gl::IntEncodedExpr* prem[1] = { &e };
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();

        gl::FiringPremises fpNone;
        gl::HashRuleEvaluator::populateVerifiedFiringPremises(m, prem, 1, mainId, true, -1, fpNone, 0ULL, true);
        ASSERT_TRUE(fpNone.levelsReady);
        ASSERT_TRUE(fpNone.levelMaskReady);
        ASSERT_EQ(fpNone.combinedCount, 0);

        gl::FiringPremises fpMultiMask;
        const uint64_t mask147 = (uint64_t{ 1 } << 1) | (uint64_t{ 1 } << 4) | (uint64_t{ 1 } << 7);
        gl::HashRuleEvaluator::populateVerifiedFiringPremises(m, prem, 1, mainId, true, 2, fpMultiMask, mask147, true);
        ASSERT_FALSE(fpMultiMask.levelsReady);
        ASSERT_TRUE(fpMultiMask.levelMaskReady);
        gl::HashRuleEvaluator::ensureFiringLevels(m, ga, fpMultiMask);
        ASSERT_TRUE(fpMultiMask.levelsReady);
        ASSERT_EQ(fpMultiMask.combinedCount, 3);
        ASSERT_EQ(fpMultiMask.combinedLevels[0], 1);
        ASSERT_EQ(fpMultiMask.combinedLevels[1], 4);
        ASSERT_EQ(fpMultiMask.combinedLevels[2], 7);
        ASSERT_EQ(fpMultiMask.iteration, 3);

        gl::FiringPremises fpOverflow;
        gl::HashRuleEvaluator::populateVerifiedFiringPremises(m, prem, 1, mainId, false, 0, fpOverflow, 0ULL, false);
        ASSERT_FALSE(fpOverflow.levelsReady);
        ASSERT_FALSE(fpOverflow.levelMaskReady);
        gl::HashRuleEvaluator::ensureFiringLevels(m, ga, fpOverflow);
        ASSERT_TRUE(fpOverflow.levelsReady);
        ASSERT_EQ(fpOverflow.combinedCount, 1);
        ASSERT_EQ(fpOverflow.combinedLevels[0], 70);
        ga.popTo(mark);
    }

    // 2. End-to-end 64-byte `FastHeadCacheSlot` + 64-bit `levelMask` multi-level dedup, in-place
    //    upgrade (`iteration`, `dnd`, `aod`), `betterLevels` fallthrough (replacing origin), rule-level
    //    mask union, and ancestor-known drop caching.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_skip_known_heads = false;
        ea.parameters.join_drop_known_heads = true;
        ea.parameters.join_reflexivity = false;
        ea.parameters.join_distinct_binding = false;
        ea.parameters.join_request_limits = false;
        ea.parameters.trackHistory = true;
        ea.parameters.maxIterationNumberVariable = 10;
        gl::Memory& m = ea.body;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        const gl::NameId branchId = m.nameMap.encode(sp("main_boundary_b0"));
        const gl::IntEncodedExpr rSlow = addScopedRow(m, "(srcA[x])", "main", true, true, false, 3);
        const gl::IntEncodedExpr rFast = addScopedRow(m, "(srcB[x])", "main", true, true, false, 1);
        const gl::IntEncodedExpr rBetterLv = addScopedRow(m, "(srcC[x])", "main", true, true, false, 5);
        const gl::IntEncodedExpr rKnownMain = addScopedRow(m, "(ancKnown[x])", "main", false, false, false, 0);
        const gl::IntEncodedExpr rBranch1 = addScopedRow(m, "(br1[x])", "main_boundary_b0", true, true, false, 0);
        const gl::IntEncodedExpr rBranch2 = addScopedRow(m, "(br2[x])", "main_boundary_b0", true, true, false, 0);
        (void)rKnownMain;
        (void)rBranch1;
        (void)rBranch2;
        // Multi-level rows `{2, 4}` for srcA/srcB and `{1, 4}` for srcC (strictly lex-smaller!).
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rSlow.originalId, mainId), 2);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rSlow.originalId, mainId), 4);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rFast.originalId, mainId), 2);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rFast.originalId, mainId), 4);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rBetterLv.originalId, mainId), 1);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rBetterLv.originalId, mainId), 4);

        m.nameMap.encode(sp("target"));
        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        const auto installCustom = [&](const std::string& impl, const std::string& premText,
                                       const std::string& headText, bool disintAllowed, bool prodDisint,
                                       const int* ruleLvs = nullptr, int32_t ruleLvN = 0) {
            const gl::IntEncodedExpr premEnc = gl::encodeExpression(gl::StrSpan(premText), sp("main"), m.nameMap);
            m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(premEnc.nameId, premEnc.negation ? 1 : 0));
            const int32_t valId = m.ruleInterner.encode(gl::StrSpan(headText));
            const int32_t origId = m.ruleInterner.encode(gl::StrSpan(impl));
            const int32_t pools = gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal;
            gl::appendJoinRule(m.joinRules, &premEnc, 1, valId, false, nullptr, 0, nullptr, 0,
                               origId, mainId, ruleLvs, ruleLvN, gl::RuleJustification::implication,
                               prodDisint, disintAllowed, false, false,
                               gl::packInt32Pair(origId, mainId), ga, pools, 0);
        };
        // Rule 0 emits (target[x]) with lv={2,4}, iter=4, dnd=true, aod=false.
        installCustom("(>[1](srcA[1])(target[1]))", "(srcA[1])", "(target[1])", /*disint=*/false, /*prod=*/false);
        // Rule 1 hits `FastHeadCacheSlot` for (target[x]) with same lv={2,4}, better iter=2, dnd=false, aod=true (in-place upgrade).
        installCustom("(>[1](srcB[1])(target[1]))", "(srcB[1])", "(target[1])", /*disint=*/true, /*prod=*/true);
        // Rule 2 hits `FastHeadCacheSlot` with strictly better multi-level lv={1,4} -> falls through to update levels and originDeps.
        installCustom("(>[1](srcC[1])(target[1]))", "(srcC[1])", "(target[1])", /*disint=*/false, /*prod=*/false);
        // Rule 3 has ruleLevelMask bit 5 (lv={2,4,5} > {1,4}) -> dropped directly by `FastHeadCacheSlot`.
        const int ruleLv5[1] = { 5 };
        installCustom("(>[1](srcA[1])(target[1]))#r3", "(srcA[1])", "(target[1])", /*disint=*/false, /*prod=*/false, ruleLv5, 1);
        // Rules 4 & 5 emit (ancKnown[x]) at child scope `main_boundary_b0` -> dropped via `JC_FORMAT_DROP` then cached sentinel.
        installCustom("(>[1](br1[1])(ancKnown[1]))", "(br1[1])", "(ancKnown[1])", /*disint=*/true, /*prod=*/false);
        installCustom("(>[1](br2[1])(ancKnown[1]))", "(br2[1])", "(ancKnown[1])", /*disint=*/true, /*prod=*/false);
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(0).disintegrationAllowed, uint8_t{ 0 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(0).allowOrDisintegration, uint8_t{ 0 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(0).ruleLevelMaskLo, uint32_t{ 0 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(0).ruleLevelOverflow, uint8_t{ 0 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).disintegrationAllowed, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).allowOrDisintegration, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(3).ruleLevelMaskLo, uint32_t{ 1u << 5 });

        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_TRUE(prep.rowMeta != nullptr);
        ASSERT_TRUE(branchId > 0);
        const uint64_t mask24 = (uint64_t{ 1 } << 2) | (uint64_t{ 1 } << 4);
        const uint64_t mask14 = (uint64_t{ 1 } << 1) | (uint64_t{ 1 } << 4);
        bool saw24 = false;
        bool saw14 = false;
        for (int32_t r = 0; r < prep.rows.count; ++r) {
            if (prep.rowMeta[r].levelOverflow == 0 && prep.rowMeta[r].levelMask == mask24) saw24 = true;
            if (prep.rowMeta[r].levelOverflow == 0 && prep.rowMeta[r].levelMask == mask14) saw14 = true;
        }
        ASSERT_TRUE(saw24 && saw14);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();

        int32_t targetCount = 0;
        int32_t ancKnownCount = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker || r.isOrdis2Demand) return;
            if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(target[x])"))) {
                ++targetCount;
                ASSERT_FALSE(r.doNotDisintegrate);
                ASSERT_TRUE(r.allowOrDisintegration);
                ASSERT_EQ(r.iteration, 2);
                ASSERT_EQ(r.levels.size(), 2);
                ASSERT_EQ(r.levels[0], 1);
                ASSERT_EQ(r.levels[1], 4);
                ASSERT_TRUE(r.originDeps.size() >= 1);
                ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.originDeps[0].original),
                                           sp("(>[1](srcC[1])(target[1]))")));
            } else if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(ancKnown[x])"))) {
                ++ancKnownCount;
            }
        });
        ASSERT_EQ(targetCount, 1);
        ASSERT_EQ(ancKnownCount, 0);
        pages.freePages();
        ga.popTo(mark);
    }

    // 2b. `requestLimits && secOverflow != 0` binding rejected by `requestGatesPass` must NOT
    //     mutate a cached `ChunkHeadEntry` / `FiringRecord` in place; plus level `>= 64` overflow
    //     fallback across `prepareBlock`, `syncRuleIndexMeta`, `packLevelMask`, and `fireRuleRecord`.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_skip_known_heads = false;
        ea.parameters.join_drop_known_heads = true;
        ea.parameters.join_reflexivity = false;
        ea.parameters.join_distinct_binding = false;
        ea.parameters.join_request_limits = true;
        ea.parameters.standardMaxSecondaryNumber = 5;
        ea.parameters.inductionMaxSecondaryNumber = 5;
        ea.parameters.maxNumberSecondaryVariables = 5;
        ea.parameters.maxIterationNumberVariable = 10;
        ea.parameters.trackHistory = true;
        gl::Memory& m = ea.body;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        const gl::IntEncodedExpr rBase = addScopedRow(m, "(baseIn[x])", "main", true, true, false, 4);
        const gl::IntEncodedExpr rSec6 = addScopedRow(
            m, "(secSix[x,it_0_lev_1_0,it_0_lev_1_1,it_0_lev_1_2,it_0_lev_1_3,it_0_lev_1_4,it_0_lev_1_5])",
            "main", true, true, false, 0);
        const gl::IntEncodedExpr rLv70 = addScopedRow(m, "(lvHigh[x])", "main", true, true, false, 2);
        const gl::IntEncodedExpr rLv2 = addScopedRow(m, "(lvLow[x])", "main", true, true, false, 3);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rBase.originalId, mainId), 2);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rSec6.originalId, mainId), 2);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rLv70.originalId, mainId), 1);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rLv70.originalId, mainId), 70);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(rLv2.originalId, mainId), 2);
        m.nameMap.encode(sp("guardedOut"));
        m.nameMap.encode(sp("overflowOut"));
        m.nameMap.encode(sp("overflowOut2"));

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        const auto installCustom = [&](const std::string& impl, const std::string& premText,
                                       const std::string& headText, bool disintAllowed, bool prodDisint,
                                       const int* ruleLvs = nullptr, int32_t ruleLvN = 0) {
            const gl::IntEncodedExpr premEnc = gl::encodeExpression(gl::StrSpan(premText), sp("main"), m.nameMap);
            m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(premEnc.nameId, premEnc.negation ? 1 : 0));
            const int32_t valId = m.ruleInterner.encode(gl::StrSpan(headText));
            const int32_t origId = m.ruleInterner.encode(gl::StrSpan(impl));
            const int32_t pools = gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal;
            gl::appendJoinRule(m.joinRules, &premEnc, 1, valId, false, nullptr, 0, nullptr, 0,
                               origId, mainId, ruleLvs, ruleLvN, gl::RuleJustification::implication,
                               prodDisint, disintAllowed, false, false,
                               gl::packInt32Pair(origId, mainId), ga, pools, 0);
        };
        // Rule 0 caches (guardedOut[x]) with iter=5, dnd=true, aod=false.
        installCustom("(>[1](baseIn[1])(guardedOut[1]))", "(baseIn[1])", "(guardedOut[1])", false, false);
        // Rule 1 carries 6 distinct secondary vars (`rowSecCount == 0xFF`, `activeCap == 5`, `secOverflow == 1`)
        // and would upgrade `iter=1, dnd=false, aod=true` if `FastHeadCacheSlot` ran before `requestGatesPass`.
        installCustom("(>[1,2,3,4,5,6,7](secSix[1,2,3,4,5,6,7])(guardedOut[1]))",
                      "(secSix[1,2,3,4,5,6,7])", "(guardedOut[1])", true, true);
        // Rules 2 & 3 test `bestLevelMaskValid` true -> false (`{2}` upgraded by `{1, 70}` via row overflow).
        installCustom("(>[1](lvLow[1])(overflowOut[1]))", "(lvLow[1])", "(overflowOut[1])", false, false);
        installCustom("(>[1](lvHigh[1])(overflowOut[1]))", "(lvHigh[1])", "(overflowOut[1])", true, true);
        // Rules 4 & 5 test rule-level overflow (`ruleLevelOverflow == 1`, level 72) followed by `{2}`.
        const int ruleLv72[1] = { 72 };
        installCustom("(>[1](lvLow[1])(overflowOut2[1]))#r72", "(lvLow[1])", "(overflowOut2[1])", false, false, ruleLv72, 1);
        installCustom("(>[1](lvLow[1])(overflowOut2[1]))#r2", "(lvLow[1])", "(overflowOut2[1])", true, false);
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(4).ruleLevelOverflow, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(5).ruleLevelOverflow, uint8_t{ 0 });

        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        bool sawRowOverflow = false;
        bool sawSecOverflowRow = false;
        for (int32_t r = 0; r < prep.rows.count; ++r) {
            if (prep.rowMeta[r].levelOverflow != 0) sawRowOverflow = true;
            if (prep.rowMeta[r].secCount == uint8_t{ 0xFF }) sawSecOverflowRow = true;
        }
        ASSERT_TRUE(sawRowOverflow);
        ASSERT_TRUE(sawSecOverflowRow);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();

        int32_t guardedCount = 0;
        int32_t overflowCount = 0;
        int32_t overflow2Count = 0;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker || r.isOrdis2Demand) return;
            if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(guardedOut[x])"))) {
                ++guardedCount;
                ASSERT_EQ(r.iteration, 5);
                ASSERT_TRUE(r.doNotDisintegrate);
                ASSERT_FALSE(r.allowOrDisintegration);
            } else if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(overflowOut[x])"))) {
                ++overflowCount;
                ASSERT_EQ(r.levels.size(), 2);
                ASSERT_EQ(r.levels[0], 1);
                ASSERT_EQ(r.levels[1], 70);
                ASSERT_FALSE(r.doNotDisintegrate);
                ASSERT_TRUE(r.allowOrDisintegration);
            } else if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(overflowOut2[x])"))) {
                ++overflow2Count;
                ASSERT_EQ(r.levels.size(), 1);
                ASSERT_EQ(r.levels[0], 2);
                ASSERT_FALSE(r.doNotDisintegrate);
            }
        });
        ASSERT_EQ(guardedCount, 1);
        ASSERT_EQ(overflowCount, 1);
        ASSERT_EQ(overflow2Count, 1);
        pages.freePages();
        ga.popTo(mark);
    }

    // 3. Zero-row reflexive block (`argHasU == nullptr`): `headArgsVerifiedNoU` stays safe without asserting.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_reflexivity = true;
        ea.parameters.join_distinct_binding = false;
        ea.parameters.join_request_limits = false;
        gl::Memory& m = ea.body;
        m.nameMap.encode(sp("="));
        m.nameMap.encode(sp("c0"));
        m.nameMap.encode(sp("refOut"));
        installLocal(ea, "(>[](=[u_c0,u_c0])(refOut[u_c0]))",
                     { "(=[u_c0,u_c0])" }, "(refOut[u_c0])", { "u_c0" });
        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_EQ(prep.rows.count, 0);
        ASSERT_TRUE(prep.argHasU == nullptr);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        std::atomic<int64_t> line{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages, line);
        pages.seal();
        const std::set<std::string> keys = recordKeys(pages);
        pages.freePages();
        ga.popTo(mark);
        ASSERT_EQ(keys.count("H (refOut[c0])@main"), std::size_t(1));
    }

    // 4. Direct unit coverage of `joinDescend` (`done == 0, n == 2`; `done == 1, n == 3`;
    //    reflexivity; `JoinDistinct`; `precomputedMasks`; early-stop), `bestCandidates` `arg0Index`
    //    `prefix == 2` and `prefix >= 3` tail-arg binary searches, `joinDescendSingleTableCap<8>`,
    //    and `joinDescendSingleTableCap<kJoinDescendCacheCap>` (`premiseCount == 9`).
    {
        gl::JoinRow rows[16];
        int32_t rc = 0;
        const auto pushRow = [&](gl::NameId pred, int32_t arity, gl::NameId a0, gl::NameId a1, gl::NameId a2) {
            gl::JoinRow r;
            r.nameId = pred;
            r.negation = 0;
            r.arity = arity;
            r.arg[0] = a0;
            r.arg[1] = a1;
            r.arg[2] = a2;
            r.source = rc;
            rows[rc++] = r;
        };
        // Predicate 10 (arity 3), Predicate 11 (arity 2), Predicate 12 (arity 2), Predicate 13 (arity 1).
        pushRow(10, 3, 1, 2, 3);
        pushRow(10, 3, 1, 2, 4);
        pushRow(10, 3, 1, 3, 4);
        pushRow(11, 2, 2, 3, 0);
        pushRow(11, 2, 3, 4, 0);
        pushRow(11, 2, 2, 2, 0);
        pushRow(12, 2, 3, 5, 0);
        pushRow(12, 2, 4, 5, 0);
        pushRow(13, 1, 5, 0, 0);
        std::sort(rows, rows + rc, gl::JoinRowTable::rowLess);

        // Build real `JoinPredSliceTable` and `JoinArgRangeTable` so `bestCandidates` executes the
        // `arg0Index` `prefix == 2` and `prefix >= 3` (`compareTailArgs`) branches directly.
        gl::JoinPredSliceSlot sliceSlots[16]{};
        const int32_t sliceMask = 15;
        int32_t sliceCount = 0;
        for (int32_t r = 0; r < rc; ) {
            int32_t rEnd = r + 1;
            while (rEnd < rc && rows[rEnd].nameId == rows[r].nameId
                   && rows[rEnd].negation == rows[r].negation && rows[rEnd].arity == rows[r].arity) ++rEnd;
            const uint64_t k = gl::JoinPredSliceTable::packKey(rows[r].nameId, rows[r].negation, rows[r].arity);
            int32_t pos = static_cast<int32_t>(gl::JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(sliceMask));
            while (sliceSlots[pos].key != 0) pos = (pos + 1) & sliceMask;
            sliceSlots[pos] = gl::JoinPredSliceSlot{ k, r, rEnd, sliceCount++ };
            r = rEnd;
        }
        gl::JoinPredSliceTable sliceTable{ sliceSlots, sliceMask, sliceCount };

        gl::JoinArgRangeSlot arg0Slots[32]{};
        const int32_t arg0Mask = 31;
        for (int32_t r = 0; r < rc; ) {
            const gl::JoinPredSliceSlot* sl = sliceTable.find(rows[r].nameId, rows[r].negation, rows[r].arity);
            ASSERT_TRUE(sl != nullptr);
            for (int32_t i = sl->first; i < sl->last; ) {
                int32_t iEnd = i + 1;
                while (iEnd < sl->last && rows[iEnd].arg[0] == rows[i].arg[0]) ++iEnd;
                const uint64_t k = gl::JoinArgRangeTable::packKey(sl->sliceId, rows[i].arg[0]);
                int32_t pos = static_cast<int32_t>(gl::JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(arg0Mask));
                while (arg0Slots[pos].key != 0) pos = (pos + 1) & arg0Mask;
                arg0Slots[pos] = gl::JoinArgRangeSlot{ k, i, iEnd };
                i = iEnd;
            }
            r = sl->last;
        }
        gl::JoinArgRangeTable arg0Table{ arg0Slots, arg0Mask };

        gl::JoinRowTable tbl;
        tbl.rows = rows;
        tbl.rowCount = rc;
        tbl.predSlices = &sliceTable;
        tbl.arg0Index = &arg0Table;

        // Directly verify `bestCandidates` for `prefix == 2` and `prefix == 3` via `arg0Index`.
        {
            gl::JoinAtom p3{};
            p3.nameId = 10; p3.arity = 3;
            p3.variable[0] = 0; p3.variable[1] = 1; p3.variable[2] = 2;
            gl::NameId bind2[4] = { 1, 2, 0, 0 };
            const gl::JoinCandidates c2 = tbl.bestCandidates(p3, bind2);
            ASSERT_EQ(c2.size(), 2);
            gl::NameId bind3[4] = { 1, 2, 4, 0 };
            const gl::JoinCandidates c3 = tbl.bestCandidates(p3, bind3);
            ASSERT_EQ(c3.size(), 1);
            ASSERT_EQ(rows[c3.first].arg[2], 4);
            gl::NameId bindMiss[4] = { 1, 2, 9, 0 };
            ASSERT_EQ(tbl.bestCandidates(p3, bindMiss).size(), 0);
        }

        gl::JoinAtom prems4[4]{};
        // p0: (10[v0, v1, v2])
        prems4[0].nameId = 10; prems4[0].arity = 3;
        prems4[0].variable[0] = 0; prems4[0].variable[1] = 1; prems4[0].variable[2] = 2;
        // p1: (11[v1, v2])
        prems4[1].nameId = 11; prems4[1].arity = 2;
        prems4[1].variable[0] = 1; prems4[1].variable[1] = 2;
        // p2: (12[v2, v3])
        prems4[2].nameId = 12; prems4[2].arity = 2;
        prems4[2].variable[0] = 2; prems4[2].variable[1] = 3;
        // p3: (13[v3])
        prems4[3].nameId = 13; prems4[3].arity = 1;
        prems4[3].variable[0] = 3;

        struct CollectVisitor {
            std::vector<std::vector<int32_t>> hits;
            int32_t premCount = 0;
            int32_t stopAfter = -1;
            bool accept(int32_t, int32_t, int32_t) const { return true; }
            bool complete(const gl::NameId*, const int32_t* rowOf) {
                hits.emplace_back(rowOf, rowOf + premCount);
                return stopAfter < 0 || static_cast<int32_t>(hits.size()) < stopAfter;
            }
        };

        // Direct `joinDescend` with `done == 0, premiseCount == 2`, `precomputedMasks`,
        // `JoinDistinct`, and early stop.
        {
            const uint64_t masks2[2] = { 0x7ULL, 0x6ULL };
            const bool high2[2] = { false, false };
            gl::JoinDistinct distinct{};
            distinct.variableCount = 3;
            distinct.fixedCount = 0;

            CollectVisitor twoFast{ {}, 2, -1 };
            CollectVisitor twoGen{ {}, 2, -1 };
            bool mA[2] = {}, mB[2] = {};
            gl::NameId bA[4] = {}, bB[4] = {};
            int32_t rA[2] = {}, rB[2] = {};
            ASSERT_TRUE(gl::joinDescend(tbl, prems4, 2, 0, mA, bA, rA, twoFast,
                                        &distinct, masks2, high2));
            ASSERT_TRUE(gl::joinDescendGeneral(tbl, prems4, 2, 0, mB, bB, rB, twoGen, &distinct));
            ASSERT_EQ(twoFast.hits.size(), twoGen.hits.size());
            ASSERT_TRUE(twoFast.hits.size() >= std::size_t(2));
            for (std::size_t i = 0; i < twoFast.hits.size(); ++i) ASSERT_TRUE(twoFast.hits[i] == twoGen.hits[i]);
            for (int32_t k = 0; k < 2; ++k) ASSERT_FALSE(mA[k]);
            for (int32_t v = 0; v < 4; ++v) ASSERT_EQ(bA[v], 0);

            // Early-stop (`complete` returns `false` after 1 hit) leaves `matched` and `binding` clean.
            CollectVisitor stopVis{ {}, 2, 1 };
            ASSERT_FALSE(gl::joinDescend(tbl, prems4, 2, 0, mA, bA, rA, stopVis,
                                         &distinct, masks2, high2));
            ASSERT_EQ(stopVis.hits.size(), std::size_t(1));
            for (int32_t k = 0; k < 2; ++k) ASSERT_FALSE(mA[k]);
            for (int32_t v = 0; v < 4; ++v) ASSERT_EQ(bA[v], 0);
        }

        // Direct `joinDescend` with `done == 1, premiseCount == 3` (pre-seeded premise 0)
        // and reflexivity (`reflexiveNameId = 20`).
        {
            gl::JoinAtom refPrems[3]{};
            refPrems[0] = prems4[0];
            refPrems[1].nameId = 20; refPrems[1].arity = 2;
            refPrems[1].variable[0] = 1; refPrems[1].variable[1] = 4;
            refPrems[2] = prems4[2];
            gl::JoinRowTable refTbl = tbl;
            refTbl.reflexiveNameId = 20;
            CollectVisitor fastRef{ {}, 3, -1 };
            CollectVisitor genRef{ {}, 3, -1 };
            bool mA[3] = { true, false, false };
            bool mB[3] = { true, false, false };
            gl::NameId bA[6] = { 1, 2, 3, 0, 0, 0 };
            gl::NameId bB[6] = { 1, 2, 3, 0, 0, 0 };
            int32_t rA[3] = { 0, 0, 0 };
            int32_t rB[3] = { 0, 0, 0 };
            ASSERT_TRUE(gl::joinDescend(refTbl, refPrems, 3, 1, mA, bA, rA, fastRef));
            ASSERT_TRUE(gl::joinDescendGeneral(refTbl, refPrems, 3, 1, mB, bB, rB, genRef));
            ASSERT_EQ(fastRef.hits.size(), genRef.hits.size());
            ASSERT_EQ(fastRef.hits.size(), std::size_t(1));
            ASSERT_EQ(fastRef.hits[0][1], gl::kJoinReflexiveRow);
            ASSERT_FALSE(mA[1]);
            ASSERT_FALSE(mA[2]);
            ASSERT_EQ(bA[3], 0);
            ASSERT_EQ(bA[4], 0);
        }

        // Test `joinDescendSingleTableCap<8>` (`premiseCount` in `{3, 4}`) and
        // `joinDescendSingleTableCap<kJoinDescendCacheCap>` (`premiseCount == 9`) vs `joinDescendGeneral`.
        for (int32_t nPrem : { 3, 4 }) {
            CollectVisitor fastVis{ {}, nPrem, -1 };
            CollectVisitor genVis{ {}, nPrem, -1 };
            bool matchedA[4] = {};
            bool matchedB[4] = {};
            gl::NameId bindA[8] = {};
            gl::NameId bindB[8] = {};
            int32_t rowOfA[4] = {};
            int32_t rowOfB[4] = {};
            ASSERT_TRUE(gl::joinDescend(tbl, prems4, nPrem, 0, matchedA, bindA, rowOfA, fastVis));
            ASSERT_TRUE(gl::joinDescendGeneral(tbl, prems4, nPrem, 0, matchedB, bindB, rowOfB, genVis));
            ASSERT_EQ(fastVis.hits.size(), genVis.hits.size());
            ASSERT_TRUE(fastVis.hits.size() >= std::size_t(2));
            for (std::size_t i = 0; i < fastVis.hits.size(); ++i) {
                ASSERT_TRUE(fastVis.hits[i] == genVis.hits[i]);
            }
            for (int32_t k = 0; k < nPrem; ++k) ASSERT_FALSE(matchedA[k]);
            for (int32_t v = 0; v < 8; ++v) ASSERT_EQ(bindA[v], 0);
        }
        {
            gl::JoinAtom prems9[9]{};
            for (int32_t i = 0; i < 4; ++i) prems9[i] = prems4[i];
            for (int32_t i = 4; i < 9; ++i) prems9[i] = prems4[3];
            CollectVisitor fast9{ {}, 9, -1 };
            CollectVisitor gen9{ {}, 9, -1 };
            bool matchedA[9] = {};
            bool matchedB[9] = {};
            gl::NameId bindA[8] = {};
            gl::NameId bindB[8] = {};
            int32_t rowOfA[9] = {};
            int32_t rowOfB[9] = {};
            ASSERT_TRUE(gl::joinDescend(tbl, prems9, 9, 0, matchedA, bindA, rowOfA, fast9));
            ASSERT_TRUE(gl::joinDescendGeneral(tbl, prems9, 9, 0, matchedB, bindB, rowOfB, gen9));
            ASSERT_EQ(fast9.hits.size(), gen9.hits.size());
            ASSERT_TRUE(fast9.hits.size() >= std::size_t(2));
            for (std::size_t i = 0; i < fast9.hits.size(); ++i) ASSERT_TRUE(fast9.hits[i] == gen9.hits[i]);
            for (int32_t k = 0; k < 9; ++k) ASSERT_FALSE(matchedA[k]);
        }
    }
}

namespace {
    struct ScopedTraitVisitorE12 {
        const int16_t* rowScopes = nullptr;
        const gl::NameId* binding = nullptr;
        int16_t depthScope[8]{};
        int32_t premCount = 0;
        int32_t incompatAcceptCalls = 0;
        std::vector<std::vector<int32_t>> hits;

        uint64_t allowedScopeMaskAt(int32_t curDone) const noexcept {
            const int16_t s = depthScope[curDone];
            return s == 0 ? ((uint64_t{ 1 } << 0) | (uint64_t{ 1 } << 1) | (uint64_t{ 1 } << 2))
                          : ((uint64_t{ 1 } << 0) | (uint64_t{ 1 } << s));
        }
        bool accept(int32_t, int32_t r, int32_t curDone) {
            const int16_t cur = depthScope[curDone];
            const int16_t rs = rowScopes[r];
            if (cur != 0 && rs != 0 && cur != rs) {
                ++incompatAcceptCalls;
                return false;
            }
            depthScope[curDone + 1] = (rs != 0) ? rs : cur;
            return true;
        }
        bool complete(const gl::NameId*, const int32_t* rowOf) {
            hits.emplace_back(rowOf, rowOf + premCount);
            return true;
        }
    };
} // namespace

TEST(join_firing, monotonic_part_dedup_scope_mask_and_demand_marker_fast_paths) {
    // 1. Direct `JoinChunkDedup` monotonic cross-chunk dedup & chunk-safe upgrades (`I-406`):
    //    - Dominated repeat in chunk 1 is dropped.
    //    - Flag-only upgrade in chunk 2 appends a new record in chunk 2 WITHOUT mutating chunk 0's record.
    //    - Level upgrade in chunk 3 appends a new record in chunk 3 carrying accumulated flags & new origin.
    //    - Same-chunk upgrade in chunk 3 mutates chunk 3's record in place.
    //    - `applyFiringRecords` under `lastJoinChunk = 0`, `2`, and `3` observes exact unmutated cutoffs.
    {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.trackHistory = true;
        ea.parameters.join_drop_known_heads = false;
        ea.parameters.join_skip_known_heads = false;
        gl::Memory& m = ea.body;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        const gl::IntEncodedExpr p0 = addScopedRow(m, "(pA[x])", "main", true, true, false, 4);
        const gl::IntEncodedExpr p1 = addScopedRow(m, "(pB[x])", "main", true, true, false, 1);
        const gl::IntEncodedExpr p2 = addScopedRow(m, "(pC[x])", "main", true, true, false, 6);
        const gl::IntEncodedExpr p3 = addScopedRow(m, "(pD[x])", "main", true, true, false, 0);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(p0.originalId, mainId), 3);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(p1.originalId, mainId), 3);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(p2.originalId, mainId), 1);
        m.intStatementLevelsMap.insertSorted(gl::packStatementKey(p3.originalId, mainId), 1);

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());

        const auto makeBlob = [&](const char* impl, const char* head, bool disint, bool prodDisint,
                                  bool isDemand = false, bool isMarker = false,
                                  const char* markerKey = nullptr) -> std::vector<char> {
            const int32_t origId = m.ruleInterner.encode(sp(impl));
            const int32_t valId = m.ruleInterner.encode(sp(head));
            int32_t keyIds[1]{};
            int32_t keyN = 0;
            if (isMarker && markerKey != nullptr) {
                keyIds[0] = m.ruleInterner.encode(sp(markerKey));
                keyN = 1;
            }
            int32_t outLen = 0;
            const char* raw = gl::serializeLmvIdsBlob(
                ga, valId, isMarker, keyIds, keyN, nullptr, 0,
                origId, mainId, nullptr, 0, gl::RuleJustification::implication,
                prodDisint, disint, false, isDemand, outLen);
            return std::vector<char>(raw, raw + outLen);
        };

        const std::vector<char> b0 = makeBlob("(>[1](pA[1])(outH[1]))", "(outH[1])", false, false);
        const std::vector<char> b1 = makeBlob("(>[1](pB[1])(outH[1]))", "(outH[1])", true, true);
        const std::vector<char> b2 = makeBlob("(>[1](pC[1])(outH[1]))", "(outH[1])", false, false);
        const std::vector<char> b3 = makeBlob("(>[1](pD[1])(outH[1]))", "(outH[1])", false, false);
        const std::vector<char> bDem = makeBlob("(>[1](pA[1])(demH[1]))", "(demH[1])", true, false, true, false);
        gl::StrReplacement br[1] = { { sp("1"), sp("x") } };

        gl::JoinChunkDedup dedup(&ga);
        const auto fireOne = [&](const gl::IntEncodedExpr& prem, const std::vector<char>& blob,
                                 int32_t chunk, uint64_t premMask, gl::StrSpan prebuilt = gl::StrSpan()) {
            gl::FiringPremises fp{};
            const gl::IntEncodedExpr* arr[1] = { &prem };
            gl::HashRuleEvaluator::populateVerifiedFiringPremises(
                m, arr, 1, mainId, true, prem.maxIteration, fp, premMask, true);
            fp.joinChunk = chunk;
            fp.chunkDedup = &dedup;
            fp.gatedEntry = -1;
            fp.isBracketRule = false;
            fp.ruleLevelMask = 0;
            fp.ruleLevelMaskReady = true;
            fp.prebuiltHitValidityId = mainId;
            ea.ruleEvaluator.fireRuleRecord(
                m, fp, gl::LmvBlobView(blob.data(), static_cast<int32_t>(blob.size())),
                m.ruleInterner, false, br, 1, 0u, pages, false, prebuilt);
        };

        // Chunk 0: emit (outH[x]) with lv={3}, iter=5, dnd=true, aod=false.
        fireOne(p0, b0, 0, uint64_t{ 1 } << 3);
        // Chunk 1: dominated repeat (same lv={3}, same dnd/aod/iter) -> dropped monotonically.
        fireOne(p0, b0, 1, uint64_t{ 1 } << 3);
        // Chunk 2: flag-only upgrade (same lv={3}, iter=2, dnd=false, aod=true) -> new record in chunk 2!
        fireOne(p1, b1, 2, uint64_t{ 1 } << 3);
        // Chunk 3: better levels lv={1}, iter=7 -> new record in chunk 3 carrying accumulated dnd=false, aod=true, iter=2!
        fireOne(p2, b2, 3, uint64_t{ 1 } << 1);
        // Chunk 3: same-chunk iter upgrade (lv={1}, iter=1) -> mutates chunk 3's record in place!
        fireOne(p3, b3, 3, uint64_t{ 1 } << 1);
        // Demand rule with prebuiltHead: chunk 3 emits once, chunk 4 with same levels dropped, chunk 5 with different levels kept!
        fireOne(p0, bDem, 3, uint64_t{ 1 } << 3, sp("(demH[x])"));
        fireOne(p0, bDem, 4, uint64_t{ 1 } << 3, sp("(demH[x])"));
        fireOne(p2, bDem, 5, uint64_t{ 1 } << 1, sp("(demH[x])"));
        pages.seal();

        int32_t headRecs = 0;
        int32_t demRecs = 0;
        int32_t chunk0Iter = -1;
        bool chunk0Dnd = false;
        bool chunk0Aod = true;
        int32_t chunk2Iter = -1;
        bool chunk2Dnd = true;
        bool chunk2Aod = false;
        int32_t chunk3Iter = -1;
        int32_t chunk3Lv0 = -1;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isOrdis2Demand) {
                ++demRecs;
                ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(demH[x])")));
                return;
            }
            ++headRecs;
            if (r.joinChunk == 0) {
                chunk0Iter = r.iteration;
                chunk0Dnd = r.doNotDisintegrate;
                chunk0Aod = r.allowOrDisintegration;
                ASSERT_EQ(r.levels.size(), 1);
                ASSERT_EQ(r.levels[0], 3);
            } else if (r.joinChunk == 2) {
                chunk2Iter = r.iteration;
                chunk2Dnd = r.doNotDisintegrate;
                chunk2Aod = r.allowOrDisintegration;
                ASSERT_EQ(r.levels.size(), 1);
                ASSERT_EQ(r.levels[0], 3);
            } else if (r.joinChunk == 3) {
                chunk3Iter = r.iteration;
                chunk3Lv0 = r.levels[0];
                ASSERT_FALSE(r.doNotDisintegrate);
                ASSERT_TRUE(r.allowOrDisintegration);
            } else {
                ASSERT_TRUE(false && "unexpected joinChunk record emitted");
            }
        });
        ASSERT_EQ(headRecs, 3); // chunk 0, chunk 2, chunk 3 (chunk 1 dropped, chunk 3 second firing in-place)
        ASSERT_EQ(demRecs, 2);  // chunk 3 ({3}) and chunk 5 ({1}); chunk 4 dropped monotonically
        // Chunk 0 must be completely unmutated by chunks 2 and 3!
        ASSERT_EQ(chunk0Iter, 5);
        ASSERT_TRUE(chunk0Dnd);
        ASSERT_FALSE(chunk0Aod);
        ASSERT_EQ(chunk2Iter, 2);
        ASSERT_FALSE(chunk2Dnd);
        ASSERT_TRUE(chunk2Aod);
        ASSERT_EQ(chunk3Iter, 1);
        ASSERT_EQ(chunk3Lv0, 1);

        // Verify `applyFiringRecords` cutoff at `lastJoinChunk = 0` vs `lastJoinChunk = 3`.
        gl::SealedPageSet* partArr[1] = { &pages };
        {
            gl::tests::ProverFixture chk0("Peano");
            chk0.body.nameMap.encode(sp("main"));
            chk0.ruleEvaluator.applyFiringRecords(chk0.body, partArr, 1, /*lastJoinChunk=*/0);
            const gl::NameId hId = chk0.body.nameMap.lookup(sp("(outH[x])"));
            ASSERT_TRUE(hId != 0);
            const int32_t sigIdx = chk0.body.sameIterationInternalMail.disintegrationSignals_.lookup(
                gl::packOriginKey(hId, gl::NameMap::MAIN_ID));
            ASSERT_TRUE(sigIdx != 0);
            const int64_t packed = chk0.body.sameIterationInternalMail.disintegrationSignals_.valueAt(sigIdx);
            ASSERT_TRUE((packed & 1) != 0);
            ASSERT_FALSE((packed & 2) != 0);
            ASSERT_EQ(gl::ColdMail::unpackIteration(packed), 5);
        }
        {
            gl::tests::ProverFixture chk3("Peano");
            chk3.body.nameMap.encode(sp("main"));
            chk3.ruleEvaluator.applyFiringRecords(chk3.body, partArr, 1, /*lastJoinChunk=*/3);
            const gl::NameId hId = chk3.body.nameMap.lookup(sp("(outH[x])"));
            ASSERT_TRUE(hId != 0);
            const int32_t sigIdx = chk3.body.sameIterationInternalMail.disintegrationSignals_.lookup(
                gl::packOriginKey(hId, gl::NameMap::MAIN_ID));
            ASSERT_TRUE(sigIdx != 0);
            const int64_t packed = chk3.body.sameIterationInternalMail.disintegrationSignals_.valueAt(sigIdx);
            ASSERT_FALSE((packed & 1) != 0);
            ASSERT_TRUE((packed & 2) != 0);
            ASSERT_EQ(gl::ColdMail::unpackIteration(packed), 1);
        }
        pages.freePages();
        ga.popTo(mark);
    }

    // 2. Direct `join_core.hpp` unit coverage: `JoinArgRangeTable::findSlot`, `nonIfScopeMask`
    //    in `JoinPredSliceSlot` / `JoinArgRangeSlot` / `buildJoinRowOrder` / `bestCandidates`,
    //    row-level `rowNonIfIdx` pre-filtering + `joinVisitorAllowedScopeMask` across all four
    //    descent paths, and 2-pass `joinBindAtom` under `JoinDistinct`.
    {
        gl::JoinRow rows[8];
        int16_t rowScopes[8]{};
        int32_t rc = 0;
        const auto addR = [&](gl::NameId pred, int32_t arity, gl::NameId a0, gl::NameId a1, int16_t sc) {
            gl::JoinRow r{};
            r.nameId = pred;
            r.negation = 0;
            r.arity = arity;
            r.arg[0] = a0;
            r.arg[1] = a1;
            r.source = rc;
            rows[rc] = r;
            rowScopes[rc] = sc;
            ++rc;
        };
        // Scope 0 = main, Scope 1 = branch A, Scope 2 = branch B (incompatible with A).
        addR(10, 2, 1, 2, 1); // (10[1,2]) in branch A
        addR(10, 2, 1, 3, 2); // (10[1,3]) in branch B
        addR(11, 2, 2, 4, 1); // (11[2,4]) in branch A
        addR(11, 2, 3, 5, 2); // (11[3,5]) in branch B
        addR(12, 2, 4, 6, 1); // (12[4,6]) in branch A
        addR(12, 2, 5, 6, 2); // (12[5,6]) in branch B
        addR(13, 1, 6, 0, 1); // (13[6]) ONLY in branch A!

        gl::JoinPredSliceSlot sliceSlots[16]{};
        const int32_t sliceMask = 15;
        int32_t sliceCount = 0;
        for (int32_t r = 0; r < rc; ) {
            int32_t rEnd = r + 1;
            while (rEnd < rc && rows[rEnd].nameId == rows[r].nameId
                   && rows[rEnd].negation == rows[r].negation && rows[rEnd].arity == rows[r].arity) ++rEnd;
            uint64_t sm = 0;
            for (int32_t j = r; j < rEnd; ++j) sm |= (uint64_t{ 1 } << rowScopes[j]);
            const uint64_t k = gl::JoinPredSliceTable::packKey(rows[r].nameId, rows[r].negation, rows[r].arity);
            int32_t pos = static_cast<int32_t>(gl::JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(sliceMask));
            while (sliceSlots[pos].key != 0) pos = (pos + 1) & sliceMask;
            sliceSlots[pos] = gl::JoinPredSliceSlot{ k, r, rEnd, sliceCount++, sm };
            r = rEnd;
        }
        gl::JoinPredSliceTable sliceTable{ sliceSlots, sliceMask, sliceCount };

        gl::JoinArgRangeSlot arg0Slots[32]{};
        const int32_t arg0Mask = 31;
        for (int32_t r = 0; r < rc; ) {
            const gl::JoinPredSliceSlot* sl = sliceTable.find(rows[r].nameId, rows[r].negation, rows[r].arity);
            for (int32_t i = sl->first; i < sl->last; ) {
                int32_t iEnd = i + 1;
                while (iEnd < sl->last && rows[iEnd].arg[0] == rows[i].arg[0]) ++iEnd;
                uint64_t sm = 0;
                for (int32_t j = i; j < iEnd; ++j) sm |= (uint64_t{ 1 } << rowScopes[j]);
                const uint64_t k = gl::JoinArgRangeTable::packKey(sl->sliceId, rows[i].arg[0]);
                int32_t pos = static_cast<int32_t>(gl::JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(arg0Mask));
                while (arg0Slots[pos].key != 0) pos = (pos + 1) & arg0Mask;
                arg0Slots[pos] = gl::JoinArgRangeSlot{ k, i, iEnd, sm };
                i = iEnd;
            }
            r = sl->last;
        }
        gl::JoinArgRangeTable arg0Table{ arg0Slots, arg0Mask };

        int32_t ordIdx[8]{};
        gl::JoinArgRangeSlot ordSlots[32]{};
        gl::buildJoinRowOrder(rows, rc, 1, ordIdx, &sliceTable, ordSlots, 31, rowScopes, 3);
        gl::JoinRowOrder order1{ 1, ordIdx, true, ordSlots, 31 };

        gl::JoinRowTable tbl;
        tbl.rows = rows;
        tbl.rowCount = rc;
        tbl.orders = &order1;
        tbl.orderCount = 1;
        tbl.orderSkipRange = 1;
        tbl.predSlices = &sliceTable;
        tbl.arg0Index = &arg0Table;
        tbl.rowNonIfIdx = rowScopes;
        tbl.scopeCount = 3;

        // Direct `findSlot` and `bestCandidates(..., allowedNonIfMask)` positive and negative checks.
        const gl::JoinPredSliceSlot* sl12 = sliceTable.find(12, 0, 2);
        ASSERT_TRUE(sl12 != nullptr);
        ASSERT_EQ(sl12->nonIfScopeMask, (uint64_t{ 1 } << 1) | (uint64_t{ 1 } << 2));
        const gl::JoinArgRangeSlot* a0Hit = arg0Table.findSlot(sl12->sliceId, 4);
        ASSERT_TRUE(a0Hit != nullptr);
        ASSERT_EQ(a0Hit->nonIfScopeMask, uint64_t{ 1 } << 1);
        ASSERT_TRUE(arg0Table.findSlot(sl12->sliceId, 999) == nullptr);
        ASSERT_TRUE(arg0Table.findSlot(sl12->sliceId, 0) == nullptr);
        ASSERT_TRUE(arg0Table.findSlot(sl12->sliceId, -1) == nullptr);
        const gl::JoinArgRangeTable emptyArgTable{};
        ASSERT_TRUE(emptyArgTable.findSlot(0, 4) == nullptr);

        gl::JoinAtom a12{};
        a12.nameId = 12; a12.arity = 2; a12.variable[0] = 0; a12.variable[1] = 1;
        gl::NameId bindOrd[4] = { 0, 6, 0, 0 }; // arg[1] == 6 hits order1 (`nonIfScopeMask == bit1|bit2`).
        ASSERT_EQ(tbl.bestCandidates(a12, bindOrd, uint64_t{ 1 } << 1).size(), 2);
        ASSERT_EQ(tbl.bestCandidates(a12, bindOrd, uint64_t{ 1 } << 0).size(), 0); // scope 0 absent -> pruned!
        gl::JoinAtom a13{};
        a13.nameId = 13; a13.arity = 1; a13.variable[0] = 0;
        gl::NameId bindEmpty[4]{};
        ASSERT_EQ(tbl.bestCandidates(a13, bindEmpty, uint64_t{ 1 } << 2).size(), 0); // pred 13 only in scope 1!
        ASSERT_EQ(tbl.bestCandidates(a13, bindEmpty, uint64_t{ 1 } << 1).size(), 1);

        // Verify `allowedScopeMaskAt` + row-level `rowNonIfIdx` pre-filter across `joinDescend*`
        // (incompatible sibling-scope rows are dropped before `accept`, so `incompatAcceptCalls == 0`).
        struct PlainScopedVisitor {
            const int16_t* rowScopes = nullptr;
            int16_t depthScope[8]{};
            int32_t premCount = 0;
            std::vector<std::vector<int32_t>> hits;
            bool accept(int32_t, int32_t r, int32_t curDone) {
                const int16_t cur = depthScope[curDone];
                const int16_t rs = rowScopes[r];
                if (cur != 0 && rs != 0 && cur != rs) return false;
                depthScope[curDone + 1] = (rs != 0) ? rs : cur;
                return true;
            }
            bool complete(const gl::NameId*, const int32_t* rowOf) {
                hits.emplace_back(rowOf, rowOf + premCount);
                return true;
            }
        };

        gl::JoinAtom p4[4]{};
        p4[0].nameId = 10; p4[0].arity = 2; p4[0].variable[0] = 0; p4[0].variable[1] = 1;
        p4[1].nameId = 11; p4[1].arity = 2; p4[1].variable[0] = 1; p4[1].variable[1] = 2;
        p4[2].nameId = 12; p4[2].arity = 2; p4[2].variable[0] = 2; p4[2].variable[1] = 3;
        p4[3].nameId = 13; p4[3].arity = 1; p4[3].variable[0] = 3;

        for (int32_t nPrem : { 2, 3, 4 }) {
            bool mA[4] = {}, mB[4] = {};
            gl::NameId bA[6] = {}, bB[6] = {};
            int32_t rA[4] = {}, rB[4] = {};
            ScopedTraitVisitorE12 fastV{ rowScopes, bA, {}, nPrem, 0, {} };
            PlainScopedVisitor refV{ rowScopes, {}, nPrem, {} };
            static_assert(gl::JoinVisitorHasScopeMask<ScopedTraitVisitorE12>::value);
            static_assert(!gl::JoinVisitorHasScopeMask<PlainScopedVisitor>::value);
            fastV.depthScope[1] = 1;
            ASSERT_EQ(gl::joinVisitorAllowedScopeMask(fastV, 1), (uint64_t{ 1 } << 0) | (uint64_t{ 1 } << 1));
            ASSERT_EQ(gl::joinVisitorAllowedScopeMask(refV, 1), ~uint64_t{ 0 });
            fastV.depthScope[1] = 0;
            ASSERT_TRUE(gl::joinDescend(tbl, p4, nPrem, 0, mA, bA, rA, fastV));
            ASSERT_TRUE(gl::joinDescendGeneral(tbl, p4, nPrem, 0, mB, bB, rB, refV));
            ASSERT_EQ(fastV.hits.size(), refV.hits.size());
            ASSERT_TRUE(fastV.hits.size() >= std::size_t(1));
            for (std::size_t i = 0; i < fastV.hits.size(); ++i) ASSERT_TRUE(fastV.hits[i] == refV.hits[i]);
            ASSERT_EQ(fastV.incompatAcceptCalls, 0);
            for (int32_t v = 0; v < 6; ++v) ASSERT_EQ(bA[v], 0);
        }
        // `joinDescendLastPremise` with `done == 1`: incompatible scope rows are filtered by `rowNonIfIdx`
        // before `joinBindAtom` and `accept`.
        {
            bool mA[2] = { true, false };
            gl::NameId bA[4] = { 1, 2, 0, 0 };
            int32_t rA[2] = { 0, 0 };
            ScopedTraitVisitorE12 lastV{ rowScopes, bA, { 0, 1 }, 2, 0, {} };
            ASSERT_TRUE(gl::joinDescendLastPremise(tbl, p4, 2, 1, mA, bA, rA, lastV));
            ASSERT_EQ(lastV.hits.size(), std::size_t(1));
            ASSERT_EQ(lastV.incompatAcceptCalls, 0);
            ASSERT_EQ(bA[2], 0);
        }
        // Direct 2-pass `joinBindAtom` under `JoinDistinct`: fixed/bound mismatch rejects cleanly with
        // `boundCount == 0`, repeated unbound variable `p(x, x)` succeeds on equal args and fails on unequal,
        // and distinct collision rolls back prior bound variable.
        {
            const gl::NameId fixedArr[1] = { 99 };
            const gl::JoinDistinct dist{ fixedArr, 1, 4 };
            gl::JoinAtom atom{};
            atom.nameId = 10; atom.arity = 3;
            atom.variable[0] = 0; atom.variable[1] = 1; atom.variable[2] = -1; atom.fixedId[2] = 5;
            gl::JoinRow rowBadFixed{};
            rowBadFixed.nameId = 10; rowBadFixed.arity = 3;
            rowBadFixed.arg[0] = 7; rowBadFixed.arg[1] = 8; rowBadFixed.arg[2] = 6;
            gl::NameId bind[4] = { 0, 8, 0, 0 };
            int32_t bound[4]{};
            int32_t bc = -1;
            ASSERT_FALSE(gl::joinBindAtom(atom, rowBadFixed, bind, bound, bc, &dist));
            ASSERT_EQ(bc, 0);
            ASSERT_EQ(bind[0], 0);
            // Repeated unbound variable `p(x, x)` under `JoinDistinct`:
            gl::JoinAtom repAtom{};
            repAtom.nameId = 10; repAtom.arity = 2;
            repAtom.variable[0] = 2; repAtom.variable[1] = 2;
            gl::JoinRow rowEq{}; rowEq.arity = 2; rowEq.arg[0] = 12; rowEq.arg[1] = 12;
            gl::JoinRow rowNeq{}; rowNeq.arity = 2; rowNeq.arg[0] = 12; rowNeq.arg[1] = 13;
            ASSERT_FALSE(gl::joinBindAtom(repAtom, rowNeq, bind, bound, bc, &dist));
            ASSERT_EQ(bc, 0);
            ASSERT_EQ(bind[2], 0);
            ASSERT_TRUE(gl::joinBindAtom(repAtom, rowEq, bind, bound, bc, &dist));
            ASSERT_EQ(bc, 1);
            ASSERT_EQ(bind[2], 12);
        }
    }

    // 3. End-to-end `JoinFiring` with wide arity-12 heads, multi-chunk split (`partCount == 1` vs `2`),
    //    flat `ordis2Demand` (`exactRowIndex` drop + `tryFormatFlatHead` + `RuleBindingDedupSlot`),
    //    and marker rule `RuleBindingDedupSlot` with unused premise variable.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::tests::JoinModeOn joinOn;
        ea.parameters.join_skip_known_heads = false;
        ea.parameters.join_drop_known_heads = true;
        ea.parameters.join_reflexivity = false;
        ea.parameters.join_distinct_binding = false;
        ea.parameters.join_request_limits = false;
        ea.parameters.maxIterationNumberVariable = 10;
        ea.parameters.trackHistory = true;
        gl::Memory& m = ea.body;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        // Add 40 rows (> kJoinChunkSteps == 32) so chunk 0 and chunk 1 both execute!
        for (int i = 0; i < 40; ++i) {
            const std::string stmt = "(seedP[x,v" + std::to_string(i) + "])";
            const gl::IntEncodedExpr row = addScopedRow(m, stmt.c_str(), "main", true, true, false, i % 3);
            m.intStatementLevelsMap.insertSorted(gl::packStatementKey(row.originalId, mainId), (i < 35) ? 2 : 1);
        }
        const gl::IntEncodedExpr knownDemRow = addScopedRow(m, "(knownDem[x])", "main", false, false, false, 0);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(knownDemRow.nameId, 0));
        m.nameMap.encode(sp("wide12"));
        m.nameMap.encode(sp("missDem"));

        gl::ScratchArena& ga = gl::genScratchArenas().forSlot(0);
        const gl::ArenaOffset mark = ga.cursor();
        const int32_t pools = gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal;
        const gl::IntEncodedExpr premSeed = gl::encodeExpression(sp("(seedP[1,2])"), sp("main"), m.nameMap);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(premSeed.nameId, 0));

        // Rule 0: arity-12 head `(wide12[1,1,1,1,1,1,1,1,1,1,1,1])` firing across chunks 0 & 1!
        {
            const int32_t valId = m.ruleInterner.encode(sp("(wide12[1,1,1,1,1,1,1,1,1,1,1,1])"));
            const int32_t origId = m.ruleInterner.encode(sp("(>[1,2](seedP[1,2])(wide12[1,1,1,1,1,1,1,1,1,1,1,1]))"));
            gl::appendJoinRule(m.joinRules, &premSeed, 1, valId, false, nullptr, 0, nullptr, 0,
                               origId, mainId, nullptr, 0, gl::RuleJustification::implication,
                               false, true, false, false, gl::packInt32Pair(origId, mainId), ga, pools, 0);
        }
        // Rule 1: flat `ordis2Demand` for `(knownDem[1])` -> dropped in O(1) via `exactRowIndex`!
        {
            const int32_t valId = m.ruleInterner.encode(sp("(knownDem[1])"));
            const int32_t origId = m.ruleInterner.encode(sp("(>[1,2](seedP[1,2])(knownDem[1]))#demK"));
            gl::appendJoinRule(m.joinRules, &premSeed, 1, valId, false, nullptr, 0, nullptr, 0,
                               origId, mainId, nullptr, 0, gl::RuleJustification::implication,
                               false, true, false, true, gl::packInt32Pair(origId, mainId), ga, pools, 0);
        }
        // Rule 2: flat `ordis2Demand` for `(missDem[1])` -> formatted via `tryFormatFlatHead`, deduped by `RuleBindingDedupSlot`!
        {
            const int32_t valId = m.ruleInterner.encode(sp("(missDem[1])"));
            const int32_t origId = m.ruleInterner.encode(sp("(>[1,2](seedP[1,2])(missDem[1]))#demM"));
            gl::appendJoinRule(m.joinRules, &premSeed, 1, valId, false, nullptr, 0, nullptr, 0,
                               origId, mainId, nullptr, 0, gl::RuleJustification::implication,
                               false, true, false, true, gl::packInt32Pair(origId, mainId), ga, pools, 0);
        }
        // Rule 3: marker rule referencing only variable `1` (ignoring variable `2`) -> deduped across all 40 bindings!
        {
            const int32_t valId = m.ruleInterner.encode(sp("(in2[1,marker,u_s])"));
            const int32_t origId = m.ruleInterner.encode(sp("(>[1,2](seedP[1,2])(in2[1,marker,u_s]))#mk"));
            const int32_t keyIds[1] = { m.ruleInterner.encode(sp("(in2[1,marker,u_s])")) };
            gl::appendJoinRule(m.joinRules, &premSeed, 1, valId, true, keyIds, 1, nullptr, 0,
                               origId, mainId, nullptr, 0, gl::RuleJustification::implication,
                               false, true, false, false, gl::packInt32Pair(origId, mainId), ga, pools, 0);
        }

        gl::tests::admitEveryStatementShape(m);
        gl::JoinFiring::syncRuleIndexMeta(m.lbMemory.ownJoinRuleIndex, m.joinRules, m.nameMap, m.ruleInterner);
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).isDemandRule, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).headParsed, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).usedVarMaskValid, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(1).usedVarMaskLo, uint32_t{ 1u }); // only var 0 used!
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(2).isDemandRule, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(2).headParsed, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(3).isMarkerRule, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(3).usedVarMaskValid, uint8_t{ 1 });
        ASSERT_EQ(m.lbMemory.ownJoinRuleIndex.metaAt(3).usedVarMaskLo, uint32_t{ 1u }); // only var 0 used!

        // Direct `collectTemplateUsedVars` edge checks via `syncRuleIndexMeta`:
        // (a) marker whose `valueId` has `u_1` literal (must NOT set bit 0) while `keyIds[0]` uses var `2` (bit 1);
        // (b) demand rule referencing variable index `65` (`v == 64 >= 64` -> `usedVarMaskValid == 0`).
        {
            gl::Memory mEdge;
            const gl::NameId edgeMain = mEdge.nameMap.encode(sp("main"));
            const gl::IntEncodedExpr p2 = gl::encodeExpression(sp("(edgeP[1,2])"), sp("main"), mEdge.nameMap);
            const int32_t origE = mEdge.ruleInterner.encode(sp("(>[1,2](edgeP[1,2])(edgeH[1,2]))"));
            const int32_t mkVal = mEdge.ruleInterner.encode(sp("(mkU[u_1,marker])"));
            const int32_t mkKey[1] = { mEdge.ruleInterner.encode(sp("(edgeP[u_1,2])")) };
            gl::appendJoinRule(mEdge.joinRules, &p2, 1, mkVal, true, mkKey, 1, nullptr, 0,
                               origE, edgeMain, nullptr, 0, gl::RuleJustification::implication,
                               false, true, false, false, gl::packInt32Pair(origE, edgeMain), ga, pools, 0);
            // Demand rule with `variableCount = 65` referencing token `65` (`v = 64`, overflows 64-bit mask).
            gl::JoinAtom pHigh{};
            pHigh.nameId = p2.nameId;
            pHigh.arity = 1;
            pHigh.variable[0] = 0;
            const int32_t demHighVal = mEdge.ruleInterner.encode(sp("(hiDem[65])"));
            int32_t highBlobLen = 0;
            const char* highBlob = gl::serializeLmvIdsBlob(
                ga, demHighVal, false, nullptr, 0, nullptr, 0, origE, edgeMain, nullptr, 0,
                gl::RuleJustification::implication, false, true, false, true, highBlobLen);
            mEdge.joinRules.append(&pHigh, 1, 65, highBlob, highBlobLen,
                                   gl::packInt32Pair(origE, edgeMain), edgeMain, pools, 0);
            gl::JoinFiring::syncRuleIndexMeta(mEdge.lbMemory.ownJoinRuleIndex, mEdge.joinRules,
                                              mEdge.nameMap, mEdge.ruleInterner);
            ASSERT_EQ(mEdge.lbMemory.ownJoinRuleIndex.metaAt(0).usedVarMaskValid, uint8_t{ 1 });
            ASSERT_EQ(mEdge.lbMemory.ownJoinRuleIndex.metaAt(0).usedVarMaskLo, uint32_t{ 2u }); // bit 1 only, not u_1!
            ASSERT_EQ(mEdge.lbMemory.ownJoinRuleIndex.metaAt(0).usedVarMaskHi, uint32_t{ 0u });
            ASSERT_EQ(mEdge.lbMemory.ownJoinRuleIndex.metaAt(1).isDemandRule, uint8_t{ 1 });
            ASSERT_EQ(mEdge.lbMemory.ownJoinRuleIndex.metaAt(1).usedVarMaskValid, uint8_t{ 0 });
        }

        gl::JoinFiring join(ea.parameters, ea.ruleEvaluator, ea.canonicalizer, ea.requestGenerator);
        gl::JoinPreparedBlock prep;
        join.prepareBlock(m, ga, prep);
        ASSERT_TRUE(prep.rowNonIfIdx == nullptr);
        ASSERT_EQ(prep.scopeTable.scopeCount, 1);
        ASSERT_EQ(prep.scopeTable.nonIfCompatMask[0], uint64_t{ 1 });

        // Unsplit (`partCount == 1`) run.
        gl::SealedPageSet pages1;
        pages1.bind(&gl::staticMemory());
        std::atomic<int64_t> line1{ gl::kNoDoomLine };
        join.firePreparedBlock(m, prep, 0u, pages1, line1);
        pages1.seal();

        // Count emitted records: wide12 emitted once in chunk 0 ({2}) and upgraded in chunk 1 ({1});
        // knownDem emitted 0 times; missDem emitted twice ({2} and {1}); marker emitted once!
        int32_t wideRecs = 0, knownDemRecs = 0, missDemRecs = 0, mkRecs = 0;
        pages1.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
            if (r.isMarker) { ++mkRecs; return; }
            if (r.isOrdis2Demand) {
                if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(knownDem[x])"))) ++knownDemRecs;
                else if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(missDem[x])"))) ++missDemRecs;
                return;
            }
            if (gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(wide12[x,x,x,x,x,x,x,x,x,x,x,x])"))) ++wideRecs;
        });
        ASSERT_EQ(wideRecs, 2);
        ASSERT_EQ(knownDemRecs, 0);
        ASSERT_EQ(missDemRecs, 2);
        ASSERT_EQ(mkRecs, 1);

        // Split (`partCount == 2`) concurrent run: verify identical `applyFiringRecords` outcome (`I-406`).
        gl::JoinFiring::prebuildOrders(prep);
        gl::SealedPageSet pagesA, pagesB;
        pagesA.bind(&gl::staticMemory());
        pagesB.bind(&gl::staticMemory());
        std::atomic<int64_t> line2{ gl::kNoDoomLine };
        std::atomic<int64_t> claims{ 0 };
        std::thread helper([&]() {
            gl::WorkerContext::setCoreId(1);
            join.firePreparedBlock(m, prep, 1u, pagesB, line2, &claims, 1);
            gl::genScratchArenas().forSlot(1).releaseAll();
            gl::WorkerContext::setCoreId(-1);
        });
        gl::WorkerContext::setCoreId(0);
        join.firePreparedBlock(m, prep, 0u, pagesA, line2, &claims, 0);
        gl::WorkerContext::setCoreId(-1);
        helper.join();
        pagesA.seal();
        pagesB.seal();

        gl::tests::ProverFixture apply1("Peano"), apply2("Peano");
        apply1.body.nameMap.encode(sp("main"));
        apply2.body.nameMap.encode(sp("main"));
        gl::SealedPageSet* p1Arr[1] = { &pages1 };
        gl::SealedPageSet* p2Arr[2] = { &pagesA, &pagesB };
        apply1.ruleEvaluator.applyFiringRecords(apply1.body, p1Arr, 1);
        apply2.ruleEvaluator.applyFiringRecords(apply2.body, p2Arr, 2);
        ASSERT_EQ(apply1.body.sameIterationInternalMail.statements_.count(),
                  apply2.body.sameIterationInternalMail.statements_.count());
        ASSERT_EQ(apply1.body.admissionKeysOrdis2.size(), apply2.body.admissionKeysOrdis2.size());
        ASSERT_EQ(apply1.body.admissionKeysOrdis2.size(), 2);
        ASSERT_EQ(apply1.body.deferredIntegrationPreps.size(), apply2.body.deferredIntegrationPreps.size());
        ASSERT_EQ(apply1.body.deferredIntegrationPreps.size(), 1);
        ASSERT_EQ(apply1.body.admissionKeysAlgebra.size(), apply2.body.admissionKeysAlgebra.size());
        ASSERT_EQ(apply1.body.admissionKeysAlgebra.size(), 1);
        const gl::NameId wId1 = apply1.body.nameMap.lookup(sp("(wide12[x,x,x,x,x,x,x,x,x,x,x,x])"));
        const gl::NameId wId2 = apply2.body.nameMap.lookup(sp("(wide12[x,x,x,x,x,x,x,x,x,x,x,x])"));
        ASSERT_TRUE(wId1 != 0 && wId2 != 0);
        const int64_t p1 = apply1.body.sameIterationInternalMail.disintegrationSignals_.valueAt(
            apply1.body.sameIterationInternalMail.disintegrationSignals_.lookup(gl::packOriginKey(wId1, gl::NameMap::MAIN_ID)));
        const int64_t p2 = apply2.body.sameIterationInternalMail.disintegrationSignals_.valueAt(
            apply2.body.sameIterationInternalMail.disintegrationSignals_.lookup(gl::packOriginKey(wId2, gl::NameMap::MAIN_ID)));
        ASSERT_EQ((p1 & 1) != 0, (p2 & 1) != 0);
        ASSERT_EQ((p1 & 2) != 0, (p2 & 2) != 0);
        ASSERT_EQ(gl::ColdMail::unpackIteration(p1), gl::ColdMail::unpackIteration(p2));

        pages1.freePages();
        pagesA.freePages();
        pagesB.freePages();

        // Multi-scope block (`scopeCount == 3`): `rowNonIfIdx` and incompatible-sibling `nonIfCompatMask` activate.
        addScopedRow(m, "(seedP[x,vA])", "main_boundary_a", true, true, false, 0);
        addScopedRow(m, "(seedP[x,vB])", "main_boundary_b", true, true, false, 0);
        gl::tests::admitEveryStatementShape(m);
        gl::JoinPreparedBlock prepMulti;
        join.prepareBlock(m, ga, prepMulti);
        ASSERT_TRUE(prepMulti.rowNonIfIdx != nullptr);
        ASSERT_EQ(prepMulti.scopeTable.scopeCount, 3);
        const int16_t sA = prepMulti.scopeTable.findIdx(m.nameMap.lookup(sp("main_boundary_a")));
        const int16_t sB = prepMulti.scopeTable.findIdx(m.nameMap.lookup(sp("main_boundary_b")));
        ASSERT_TRUE(sA > 0 && sB > 0 && sA != sB);
        ASSERT_TRUE(((prepMulti.scopeTable.nonIfCompatMask[sA] >> sA) & 1ULL) != 0);
        ASSERT_TRUE(((prepMulti.scopeTable.nonIfCompatMask[sA] >> sB) & 1ULL) == 0);
        ga.popTo(mark);
    }

    // 4. Direct `sealFiringPremises` fast-path checks: single-premise citation hit and
    //    multi-premise ordering with duplicate `originalId` across distinct scopes.
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        const gl::IntEncodedExpr rMain = addScopedRow(m, "(sameTxt[x])", "main", true, true, false, 0);
        const gl::IntEncodedExpr rSub = addScopedRow(m, "(sameTxt[x])", "main_boundary_a", true, true, false, 0);
        const gl::IntEncodedExpr rOther = addScopedRow(m, "(alphaTxt[x])", "main", true, true, false, 0);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        gl::SealedExpressionWithValidity rowCells[3]{};
        int32_t rowOf[3] = { 0, 1, 2 };
        gl::JoinCitationCache cache{};
        cache.rows = rowCells;
        cache.rowOf = rowOf;

        // Seed row 0 via 3-premise sealing (exercises insertion sort + identical `originalId` scope tie-break).
        gl::FiringPremises fp3{};
        fp3.count = 3;
        fp3.premise[0] = &rSub;
        fp3.premise[1] = &rMain;
        fp3.premise[2] = &rOther;
        fp3.citations = &cache;
        gl::HashRuleEvaluator::sealFiringPremises(m, fp3, pages);
        ASSERT_TRUE(fp3.premisesSealed);
        ASSERT_EQ(fp3.sealedCount, 3);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp3.sealed[0].original), sp("(alphaTxt[x])")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp3.sealed[1].original), sp("(sameTxt[x])")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp3.sealed[1].validityName), sp("main")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp3.sealed[2].original), sp("(sameTxt[x])")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp3.sealed[2].validityName), sp("main_boundary_a")));

        // Single-premise cached citation fast path reuses sealed cell directly.
        gl::FiringPremises fp1{};
        fp1.count = 1;
        fp1.premise[0] = &rSub;
        fp1.citations = &cache;
        gl::HashRuleEvaluator::sealFiringPremises(m, fp1, pages);
        ASSERT_TRUE(fp1.premisesSealed);
        ASSERT_EQ(fp1.sealedCount, 1);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(fp1.sealed[0].validityName), sp("main_boundary_a")));
        pages.seal();
        pages.freePages();
    }
}
