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
            false, false, /*multiply=*/true);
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
            false, false, /*multiply=*/true);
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
        false, true, false, false, false, blobLength);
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
            false, false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena, pool,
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
            gl::RuleJustification::none, false, true, false, false, false,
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
    const int32_t head = m.ruleInterner.encode(sp("(in[1,u_N])"));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(0);
    using Store = gl::JoinRuleStore;
    const std::string one = "(>[1,2](in2[1,2,u_s])(in[1,u_N]))";
    const std::string two = "(>[7,8](in2[7,8,u_s])(in[7,u_N]))";
    for (const std::string& source : { one, two }) {
        const int32_t original = m.ruleInterner.encode(gl::StrSpan(source));
        gl::appendJoinRule(m.joinRules, &premise, 1, head, false, nullptr, 0, nullptr, 0, original,
            gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::none, false, true,
            false, false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena,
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
        for (const std::string& source : { one, two })
            ASSERT_EQ(proofs.count({ std::string(fired), source }), static_cast<std::size_t>(1));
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
            false, false, false, gl::packRuleOwner(original, gl::NameMap::MAIN_ID), arena, Store::kPoolNewLocal,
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

// executeJoinBurst runs phase 1 of the block, then its phase 2 and phase 3
// back to back: the block ends as after the three phases called in order, the
// block is released, and the phase-2 totals advance by one burst. The block
// holds one rule and no rows, so the three phases run on a block the doors
// built (the firing itself is run_join_block_equals_fire_then_finalize).
TEST(join_firing, execute_join_burst_equals_the_three_phases_in_order) {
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
        std::vector<int64_t> ph1(1, 0), ph2(1, 0), fin(1, 0), ph3(1, 0);
#endif
        ea.executeJoinBurst(active, 1u, phase1, phase2, phase3, tailStarted
#if RT_MEASUREMENT
            , ph1, ph2, fin, ph3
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
        gl::RuleJustification::none, false, true, false, false, false,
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
