/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// The shared anchor facts of an incubator batch: the chained row tables of
// the join, the fact store's split of the anchor's mail, and the intake that
// delivers to a block the facts its own rows need.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "join_mode_guard.hpp"
#include "prover_fixture.hpp"
#include "canonical_test_helpers.hpp"

#include "../mail_log.hpp"
#include "../inference/join_core.hpp"
#include "../inference/join_firing.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include "../logical_block/shared_fact_intake.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    gl::ExpressionWithValidity atMain(const std::string& expression) {
        return gl::ExpressionWithValidity(expression, "main");
    }

    // One outgoing statement of the anchor at level 0.
    void say(gl::Mail& mail, const std::string& expression) {
        mail.statements.insert(std::make_pair(atMain(expression), std::set<int>{ 0 }));
    }

    // One history line of an expression.
    void because(gl::Mail& mail, const std::string& expression, const std::string& tag,
                 std::initializer_list<const char*> dependencies) {
        std::vector<gl::ExpressionWithValidity> deps;
        for (const char* dependency : dependencies) deps.push_back(atMain(dependency));
        mail.exprOriginMap[atMain(expression)].push_back(gl::OriginLine(tag, deps));
    }

    // A mail log on a private mail pool, as the mail log tests build it.
    struct MailLogFixture {
        gl::GlobalMemoryManager mem;
        gl::LbArena arena;
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::MailLog log;
        MailLogFixture()
            : mem(), arena(&mem), dirty(gl::DirtyState::Clean), log(&arena, &dirty) {
            mem.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18, 1 << 13, gl::PoolKind::Mail });
        }
    };

    // The process's store, emptied before and after a test.
    struct FreshStore {
        gl::SharedFactStore& store;
        FreshStore() : store(gl::sharedFactStore()) {
            store.reset();
            store.setActive(true);
        }
        ~FreshStore() { store.reset(); }
        FreshStore(const FreshStore&) = delete;
        FreshStore& operator=(const FreshStore&) = delete;
    };

    gl::JoinRow row(gl::NameId name, int32_t negation, std::initializer_list<gl::NameId> args, int32_t source) {
        gl::JoinRow r;
        r.nameId = name;
        r.negation = negation;
        r.arity = static_cast<int32_t>(args.size());
        int32_t k = 0;
        for (gl::NameId a : args) r.arg[k++] = a;
        r.source = source;
        return r;
    }

    // Collects the rows of every complete binding.
    struct Collect {
        int32_t premiseCount = 0;
        std::vector<std::vector<int32_t>> rowsOf;
        bool accept(int32_t, int32_t, int32_t) { return true; }
        bool complete(const gl::NameId*, const int32_t* rowOf) {
            rowsOf.emplace_back(rowOf, rowOf + premiseCount);
            return true;
        }
    };

    // Register one statement at main as the deposit door would for what the
    // intake reads.
    gl::IntEncodedExpr addRow(gl::Memory& m, const char* text, bool local) {
        const gl::IntEncodedExpr e = gl::encodeExpression(sp(text), sp("main"), m.nameMap);
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                    gl::StatementFlags{ true, false });
        if (local) m.intLocalEncodedStatements.push_back(e);
        return e;
    }

} // namespace

// A join over a chain reads the rows of every table: each premise takes its
// candidates from both tables, and a row of the second table is reported as
// that table's base plus its index.
TEST(shared_facts, a_join_over_a_chain_of_tables_reads_every_table) {
    constexpr gl::NameId kP = 10, kA = 1, kB = 2, kC = 3;
    std::vector<gl::JoinRow> first = { row(kP, 0, { kA, kB }, 0) };
    std::vector<gl::JoinRow> second = { row(kP, 0, { kB, kC }, 0), row(kP, 0, { kC, kA }, 1) };
    std::sort(second.begin(), second.end(), gl::JoinRowTable::rowLess);
    gl::JoinRowTable tail;
    tail.rows = second.data();
    tail.rowCount = 2;
    tail.base = 1;
    gl::JoinRowTable head;
    head.rows = first.data();
    head.rowCount = 1;
    head.next = &tail;

    // P(x, y), P(y, z)
    gl::JoinAtom premises[2];
    for (int32_t p = 0; p < 2; ++p) {
        premises[p].nameId = kP;
        premises[p].arity = 2;
        premises[p].variable[0] = p;
        premises[p].variable[1] = p + 1;
    }
    const gl::NameId unbound[4] = {};
    const gl::JoinChainCandidates all = gl::joinChainCandidates(head, premises[0], unbound);
    ASSERT_EQ(all.size, 3);
    ASSERT_EQ(all.range[0].size(), 1);
    ASSERT_EQ(all.range[1].size(), 2);
    ASSERT_EQ(all.range[2].size(), 0);

    Collect collect;
    collect.premiseCount = 2;
    gl::NameId binding[4] = {};
    bool matched[2] = {};
    int32_t rowOf[2] = {};
    gl::joinDescend(head, premises, 2, 0, matched, binding, rowOf, collect);
    // (A,B)(B,C), (B,C)(C,A), (C,A)(A,B)
    ASSERT_EQ(collect.rowsOf.size(), static_cast<std::size_t>(3));
    std::set<std::pair<int32_t, int32_t>> pairs;
    for (const std::vector<int32_t>& rows : collect.rowsOf) pairs.insert({ rows[0], rows[1] });
    ASSERT_TRUE(pairs.count({ 0, 1 }) == 1);
    ASSERT_TRUE(pairs.count({ 1, 2 }) == 1);
    ASSERT_TRUE(pairs.count({ 2, 0 }) == 1);
}

// Only `(name[a,...])` and its negation are flat atoms.
TEST(shared_facts, flat_atom_reads_only_flat_atoms) {
    int32_t negation = 0;
    int32_t count = 0;
    gl::StrSpan name;
    gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
    ASSERT_TRUE(gl::SharedFactStore::flatAtom(sp("(in2[a,b,s])"), negation, name, args, count));
    ASSERT_EQ(negation, 0);
    ASSERT_EQ(count, 3);
    ASSERT_TRUE(gl::equalSpans(name, sp("in2")));
    ASSERT_TRUE(gl::equalSpans(args[0], sp("a")));
    ASSERT_TRUE(gl::equalSpans(args[2], sp("s")));
    ASSERT_TRUE(gl::SharedFactStore::flatAtom(sp("!(=[a,b])"), negation, name, args, count));
    ASSERT_EQ(negation, 1);
    ASSERT_EQ(count, 2);
    ASSERT_TRUE(gl::equalSpans(name, sp("=")));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp("(&(in[a,N])(in[b,N]))"), negation, name, args, count));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp("(=[+[a,b],c])"), negation, name, args, count));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp("(p[])"), negation, name, args, count));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp("(p[a,])"), negation, name, args, count));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp("p[a,b]"), negation, name, args, count));
    ASSERT_FALSE(gl::SharedFactStore::flatAtom(sp(""), negation, name, args, count));
}

// The split of one batch: a mailed statement stays with its history, every
// other statement becomes a fact with its row, its text lookup, its postings
// and a blob that holds the statement and the history it rests on, without
// the history of a mailed statement.
TEST(shared_facts, divert_splits_facts_from_mail_and_keeps_their_history) {
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;
    gl::Mail batch;
    say(batch, "(in2[a,b,s])");
    say(batch, "!(in2[b,a,s])");
    say(batch, "(rule7[a])");
    say(batch, "(&(in2[a,b,s])(in2[b,c,s]))");
    because(batch, "(in2[a,b,s])", "implication", { "(rule7[a])", "(base[a])" });
    because(batch, "(in2[a,b,s])", "implication", { "(rule7[a])", "(other[a])" });   // a later derivation
    because(batch, "(base[a])", "expansion", { "(root[a])" });
    because(batch, "(other[a])", "expansion", { "(root[a])" });
    because(batch, "(rule7[a])", "expansion", { "(root[a])" });
    const auto stays = [](const gl::ExpressionWithValidity& key) { return key.original == "(rule7[a])"; };

    const gl::Mail kept = store.divert(batch, gl::MailStatementFlags{}, f.log, stays);
    ASSERT_EQ(kept.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(kept.statements.begin()->first.original == "(rule7[a])");
    ASSERT_EQ(kept.exprOriginMap.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(kept.exprOriginMap.count(atMain("(rule7[a])")) == 1);
    ASSERT_EQ(store.keptStatements, static_cast<int64_t>(1));

    ASSERT_EQ(store.count(), 3);
    ASSERT_EQ(store.sortedCount(), 2);
    for (int32_t r = 1; r < store.sortedCount(); ++r)
        ASSERT_TRUE(gl::JoinRowTable::rowLess(store.sortedRows()[r - 1], store.sortedRows()[r]));
    const int32_t index = store.factOfText(sp("(in2[a,b,s])"));
    ASSERT_TRUE(index >= 0);
    ASSERT_TRUE(store.factOfText(sp("!(in2[b,a,s])")) >= 0);
    ASSERT_TRUE(store.factOfText(sp("(&(in2[a,b,s])(in2[b,c,s]))")) >= 0);
    ASSERT_EQ(store.factOfText(sp("(rule7[a])")), -1);
    ASSERT_EQ(store.factOfText(sp("(never[a])")), -1);

    const gl::SharedFact& fact = store.fact(index);
    ASSERT_EQ(fact.row.arity, 3);
    ASSERT_EQ(fact.row.negation, 0);
    ASSERT_EQ(fact.row.source, index);
    ASSERT_EQ(fact.row.nameId, gl::mailInterner().lookup(sp("in2")));
    ASSERT_EQ(fact.row.arg[0], gl::mailInterner().lookup(sp("a")));
    ASSERT_EQ(store.fact(store.factOfText(sp("(&(in2[a,b,s])(in2[b,c,s]))"))).row.nameId, 0);
    int32_t named = 0;
    const int32_t* list = store.factsNaming(gl::mailInterner().lookup(sp("a")), named);
    ASSERT_EQ(named, 2);
    ASSERT_TRUE(list != nullptr && list[0] < list[1]);
    ASSERT_TRUE(store.factsNaming(gl::mailInterner().lookup(sp("in2")), named) == nullptr);
    ASSERT_EQ(named, 0);

    const gl::Mail blob = f.log.readBlob(fact.blobStart, fact.blobLen);
    ASSERT_EQ(blob.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(blob.statements.begin()->first.original == "(in2[a,b,s])");
    // One derivation of the fact: its first line and the first line of
    // what that line rests on; the later derivation stays with the anchor.
    ASSERT_EQ(blob.exprOriginMap.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(blob.exprOriginMap.count(atMain("(in2[a,b,s])")) == 1);
    ASSERT_EQ(blob.exprOriginMap.at(atMain("(in2[a,b,s])")).size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(blob.exprOriginMap.count(atMain("(base[a])")) == 1);
    ASSERT_TRUE(blob.exprOriginMap.count(atMain("(other[a])")) == 0);

    // A repeated text keeps its first entry; a new one is added.
    gl::Mail again;
    say(again, "(in2[a,b,s])");
    say(again, "(in2[c,d,s])");
    const gl::Mail nothing = store.divert(again, gl::MailStatementFlags{}, f.log, stays);
    ASSERT_TRUE(nothing.statements.empty() && nothing.exprOriginMap.empty());
    ASSERT_EQ(store.count(), 4);
    ASSERT_EQ(store.sortedCount(), 3);

    store.reset();
    ASSERT_EQ(store.count(), 0);
    ASSERT_FALSE(store.active());
    ASSERT_EQ(store.factOfText(sp("(in2[a,b,s])")), -1);
}

// A positive equality stays mail; a negated equality, an atom and a
// conjunction are facts.
TEST(shared_facts, only_rule_carriers_and_positive_equalities_stay_mailed) {
    gl::tests::ProverFixture ea("Peano");
    ASSERT_TRUE(gl::anchorStatementStaysMailed(atMain("(=[a,b])"), ea.definitions));
    ASSERT_FALSE(gl::anchorStatementStaysMailed(atMain("!(=[a,b])"), ea.definitions));
    ASSERT_FALSE(gl::anchorStatementStaysMailed(atMain("(in2[a,b,s])"), ea.definitions));
    ASSERT_FALSE(gl::anchorStatementStaysMailed(atMain("(&(in[a,N])(in[b,N]))"), ea.definitions));
    ASSERT_FALSE(gl::anchorStatementStaysMailed(atMain(""), ea.definitions));
}

// The anchor's commit sends its equality as mail and its atom to the store.
TEST(shared_facts, the_anchor_commit_mails_what_stays_and_stores_the_facts) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& anchor = ea.body;
    MailLogFixture f;
    FreshStore fresh;
    const gl::Memory* reader = reinterpret_cast<const gl::Memory*>(static_cast<std::uintptr_t>(0x200));
    f.log.registerLb(&anchor, {});
    f.log.registerLb(reader, { &anchor });
    const int levels[1] = { 0 };
    anchor.insertMailOutStatement(sp("(in2[a,b,s])"), sp("main"), levels, 1);
    anchor.insertMailOutStatement(sp("(=[a,b])"), sp("main"), levels, 1);
    // Both statements carry a relay flag: the fact's goes into its blob, the
    // equality's into the committed batch.
    anchor.setMailOutStatementFlag(sp("(in2[a,b,s])"), sp("main"),
                                   gl::kMailStatementFlagExternalDisintegrate, 3);
    anchor.setMailOutStatementFlag(sp("(=[a,b])"), sp("main"),
                                   gl::kMailStatementFlagUnconditionalOrdis, -1);

    gl::commitAnchorMailThroughStore(anchor, f.log, ea.definitions);
    anchor.clearMailOut();
    ASSERT_EQ(fresh.store.count(), 1);
    ASSERT_TRUE(fresh.store.factOfText(sp("(in2[a,b,s])")) == 0);
    gl::Mail inbox;
    f.log.pull(reader, inbox);
    ASSERT_EQ(inbox.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(inbox.statements.begin()->first.original == "(=[a,b])");

    // The fact's blob holds the fact's flag and only it.
    const gl::SharedFact& fact = fresh.store.fact(0);
    {
        gl::RoutingColdMail decoded;
        decoded.ensureArena();
        f.log.readBlobInto(fact.blobStart, fact.blobLen, decoded);
        ASSERT_EQ(decoded.statements_.count(), 1);
        ASSERT_EQ(decoded.statementFlags_.count(), 1);
        decoded.clear();
    }
}

// The flag section of a serialized batch is read back as it was written.
TEST(shared_facts, the_flags_of_a_blob_are_written_and_read_back) {
    gl::Mail batch;
    say(batch, "(in2[a,b,s])");
    say(batch, "(in2[b,c,s])");
    because(batch, "(in2[a,b,s])", "implication", { "(base[a])" });
    std::vector<char> blob = gl::Codec<gl::Mail>::serialize(batch);
    ASSERT_TRUE(gl::mailBlobStatementFlags(blob).empty());
    const std::size_t before = blob.size();
    gl::setMailBlobStatementFlags(blob, gl::MailStatementFlags{});
    ASSERT_EQ(blob.size(), before);
    gl::MailStatementFlags flags;
    flags[atMain("(in2[b,c,s])")] = 77;
    gl::setMailBlobStatementFlags(blob, flags);
    ASSERT_EQ(blob.size(), before + 3 * sizeof(int32_t));
    const gl::MailStatementFlags read = gl::mailBlobStatementFlags(blob);
    ASSERT_EQ(read.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(read.count(atMain("(in2[b,c,s])")) == 1);
    ASSERT_EQ(read.at(atMain("(in2[b,c,s])")), 77);
    // The statements and the history still decode.
    const gl::Mail decoded = gl::Codec<gl::Mail>::deserialize(blob.data(), static_cast<int32_t>(blob.size()));
    ASSERT_EQ(decoded.statements.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(decoded.exprOriginMap.size(), static_cast<std::size_t>(1));
}

// A block takes in the fact that completes a binding with one of its local
// rows and the fact that negates one of its statements, and nothing else;
// what it already knows is not delivered again.
TEST(shared_facts, the_intake_delivers_what_the_block_rows_need) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in2[b,c,s])");    // completes in2[a,b,s], in2[b,c,s]
    say(batch, "(in2[d,e,s])");    // joins no local row
    say(batch, "!(p[a,b])");       // negates a known statement
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(store.count(), 3);

    const gl::IntEncodedExpr local = addRow(m, "(in2[a,b,s])", true);
    addRow(m, "(p[a,b])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(local.nameId, 0));
    // in2[x,y,s], in2[y,z,s]: a rule that is not the block's own.
    gl::JoinAtom premises[2];
    for (int32_t p = 0; p < 2; ++p) {
        premises[p].nameId = local.nameId;
        premises[p].arity = 3;
        premises[p].variable[0] = p;
        premises[p].variable[1] = p + 1;
        premises[p].variable[2] = -1;
        premises[p].fixedId[2] = local.argFullId[2];
    }
    const char data[1] = { 'r' };
    m.joinRules.append(premises, 2, 3, data, 1, static_cast<int64_t>(1), gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, static_cast<int64_t>(1));

    m.readsSharedFacts = true;
    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    ASSERT_EQ(intake.run(m, 0u), 2);
    ASSERT_EQ(m.sharedFactsSeen, 3);
    ASSERT_EQ(m.mailIn.statements_.count(), 2);
    ASSERT_EQ(store.intakes.load(), static_cast<int64_t>(2));
    m.mailIn.clear();

    // The block now knows both facts (the absorb's result): nothing is
    // delivered.
    addRow(m, "(in2[b,c,s])", false);
    addRow(m, "!(p[a,b])", false);
    ASSERT_EQ(intake.run(m, 0u), 0);
    ASSERT_TRUE(m.mailIn.empty());
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(2));

    // The block is as that intake saw it. A newer fact no rule of the block
    // can bind is read alone: it is delivered when the block names its
    // negation, and the block's rows are not searched.
    gl::Mail later;
    say(later, "!(in2[a,b,s])");   // negates a statement of the block
    say(later, "!(in2[d,e,s])");   // the block does not name its negation
    store.divert(later, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u, true), 1);
    ASSERT_EQ(m.sharedFactsSeen, 5);
    ASSERT_EQ(store.newFactIntakes.load(), static_cast<int64_t>(1));
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(2));
    m.mailIn.clear();
    addRow(m, "!(in2[a,b,s])", false);

    // A newer fact on a premise of the block's rule needs the whole search:
    // it completes a binding with the block's local row.
    gl::Mail last;
    say(last, "(in2[g,a,s])");     // in2[g,a,s], in2[a,b,s]
    store.divert(last, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u, true), 1);
    ASSERT_EQ(store.newFactIntakes.load(), static_cast<int64_t>(1));
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(3));
    m.mailIn.clear();
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// While no class of the block rewrites a name, an intake joins only what the
// last intake did not read: a binding with a new row is found whatever kind
// the new row is, a new rule is joined on every row, and a fact the store
// took in since is a seed like a new row.
TEST(shared_facts, a_later_intake_joins_only_the_rows_the_last_one_did_not_read) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in2[b,c,s])");
    say(batch, "(in2[c,d,s])");
    say(batch, "(in2[h,i,s])");
    say(batch, "(in2[i,j,s])");
    say(batch, "(in3[b,c,s])");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(store.count(), 5);

    const gl::IntEncodedExpr local = addRow(m, "(in2[a,b,s])", true);
    const gl::IntEncodedExpr other = addRow(m, "(in3[a,b,s])", true);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(local.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(other.nameId, 0));
    // in2[x,y,s], in2[y,z,s], in2[z,w,s]: a rule that is not the block's own.
    const auto chainRule = [&](gl::NameId predicate, gl::NameId fixed, int32_t length, int64_t owner) {
        gl::JoinAtom premises[3];
        for (int32_t p = 0; p < length; ++p) {
            premises[p].nameId = predicate;
            premises[p].arity = 3;
            premises[p].variable[0] = p;
            premises[p].variable[1] = p + 1;
            premises[p].variable[2] = -1;
            premises[p].fixedId[2] = fixed;
        }
        const char data[1] = { 'r' };
        m.joinRules.append(premises, length, length + 1, data, 1, owner, gl::NameMap::MAIN_ID,
                           gl::JoinRuleStore::kPoolAll, owner);
    };
    chainRule(local.nameId, local.argFullId[2], 3, 1);

    m.readsSharedFacts = true;
    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // The first intake searches every row: a,b - b,c - c,d.
    ASSERT_EQ(intake.run(m, 0u), 2);
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(1));
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(0));
    ASSERT_TRUE(m.sharedIntakeRowsKept);
    ASSERT_EQ(m.lbMemory.sharedIntakeRowKeys.size(), 2);
    m.mailIn.clear();

    // The absorb's result: both facts are rows of the block, not local ones.
    // They are new rows, and every binding with them repeats known facts.
    addRow(m, "(in2[b,c,s])", false);
    addRow(m, "(in2[c,d,s])", false);
    ASSERT_EQ(intake.run(m, 0u), 0);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(1));
    ASSERT_EQ(m.lbMemory.sharedIntakeRowKeys.size(), 4);

    // A new local row: g,h - h,i - i,j is found from the new row alone.
    addRow(m, "(in2[g,h,s])", true);
    ASSERT_EQ(intake.run(m, 0u), 2);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(2));
    m.mailIn.clear();
    addRow(m, "(in2[h,i,s])", false);
    addRow(m, "(in2[i,j,s])", false);

    // A new rule is joined on every row, the old ones included:
    // in3[a,b,s], in3[b,c,s] binds the block's old local row.
    chainRule(other.nameId, other.argFullId[2], 2, 2);
    ASSERT_EQ(intake.run(m, 0u), 1);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(3));
    m.mailIn.clear();
    addRow(m, "(in3[b,c,s])", false);

    // No new row, no new rule: nothing is searched and nothing delivered.
    ASSERT_EQ(intake.run(m, 0u), 0);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(4));

    // A newer fact is a seed too: z,a - a,b - b,c is found from the fact,
    // with rows the last intakes had all read.
    gl::Mail later;
    say(later, "(in2[z,a,s])");
    store.divert(later, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u), 1);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(5));
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(6));
    m.mailIn.clear();
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// A table with further sort orders finds the candidates of an atom that
// knows a later argument but not its first by that argument, and a join over
// it finds the bindings a join over the bare table finds.
TEST(shared_facts, a_further_sort_order_narrows_an_atom_by_a_later_argument) {
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;
    gl::Mail batch;
    for (const char* text : { "(in3[a,b,c,p])", "(in3[a,c,d,p])", "(in3[b,b,d,p])", "(in3[d,b,e,p])",
                              "(in3[e,a,e,p])", "(in2[a,b,s])", "(in2[b,c,s])", "!(in3[a,b,d,p])" })
        say(batch, text);
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(store.sortedCount(), 8);
    const gl::ColdStringTable& shared = gl::mailInterner();
    const gl::NameId in3 = shared.lookup(sp("in3"));
    const gl::NameId b = shared.lookup(sp("b"));
    const gl::NameId p = shared.lookup(sp("p"));
    ASSERT_TRUE(in3 != 0 && b != 0 && p != 0);

    gl::JoinRowTable bare;
    bare.rows = store.sortedRows();
    bare.rowCount = store.sortedCount();
    gl::JoinRowTable ordered = bare;
    ordered.orders = store.orders();
    ordered.orderCount = gl::SharedFactStore::kOrderCount;

    // in3[x,b,z,p]: the first argument is unknown, the second is b.
    gl::JoinAtom atom{};
    atom.nameId = in3;
    atom.arity = 4;
    atom.variable[0] = 0;
    atom.variable[1] = -1;
    atom.fixedId[1] = b;
    atom.variable[2] = 1;
    atom.variable[3] = -1;
    atom.fixedId[3] = p;
    gl::NameId binding[gl::ExecutionParameters::MAX_KEY_SLOTS] = {};
    const gl::JoinCandidates wide = bare.bestCandidates(atom, binding);
    ASSERT_TRUE(wide.index == nullptr);
    ASSERT_EQ(wide.size(), 5);            // every positive in3 fact
    const gl::JoinCandidates narrow = ordered.bestCandidates(atom, binding);
    ASSERT_TRUE(narrow.index != nullptr);
    ASSERT_EQ(narrow.size(), 3);          // in3[a,b,c,p], in3[b,b,d,p], in3[d,b,e,p]
    for (int32_t i = narrow.first; i < narrow.last; ++i)
        ASSERT_EQ(ordered.rows[narrow.row(i)].arg[1], b);
    // A known first argument keeps the table's own order when it is as narrow.
    atom.variable[0] = -1;
    atom.fixedId[0] = shared.lookup(sp("a"));
    ASSERT_EQ(ordered.bestCandidates(atom, binding).size(), 1);

    // in3[x,y,z,p], in3[w,y,z,p]: the second premise knows its second and its
    // third argument, not its first, once the first premise is bound; both
    // tables find the same bindings.
    gl::JoinAtom premises[2];
    for (int32_t q = 0; q < 2; ++q) {
        premises[q].nameId = in3;
        premises[q].arity = 4;
        premises[q].variable[3] = -1;
        premises[q].fixedId[3] = p;
    }
    premises[0].variable[0] = 0;
    premises[0].variable[1] = 1;
    premises[0].variable[2] = 2;
    premises[1].variable[0] = 3;
    premises[1].variable[1] = 1;
    premises[1].variable[2] = 2;
    const auto bindingsOf = [&](const gl::JoinRowTable& table) {
        Collect collect;
        collect.premiseCount = 2;
        bool matched[2] = { false, false };
        int32_t rowOf[2] = { 0, 0 };
        gl::NameId values[gl::ExecutionParameters::MAX_KEY_SLOTS] = {};
        gl::joinDescend(table, premises, 2, 0, matched, values, rowOf, collect);
        std::sort(collect.rowsOf.begin(), collect.rowsOf.end());
        return collect.rowsOf;
    };
    const std::vector<std::vector<int32_t>> plain = bindingsOf(bare);
    ASSERT_TRUE(!plain.empty());
    ASSERT_TRUE(plain == bindingsOf(ordered));
}

// The marks of a batch's seed rows name the predicates, with their negation,
// that a seeded join can bind; a rule without a premise on one is skipped.
TEST(shared_facts, seed_predicate_marks_tell_which_rules_a_seeded_batch_can_bind) {
    enum : gl::NameId { kP = 3, kQ = 5, kR = 7, kUnknown = 9 };
    const gl::JoinRow seeds[] = { row(kP, 0, { 1, 2 }, 0), row(kP, 0, { 2, 3 }, 1), row(kQ, 1, { 1 }, 2),
                                  row(kUnknown, 0, { 1 }, 3) };
    // The rule store's names: the seed predicate p is 13 there, q is 15, the
    // last one is unknown to it.
    uint8_t marks[20] = {};
    int32_t translated = 0;
    gl::joinMarkSeedPredicates(seeds, 4, [&](gl::NameId predicate) -> gl::NameId {
        ++translated;
        return predicate == kUnknown ? 0 : predicate + 10;
    }, marks, 20);
    ASSERT_EQ(translated, 3);   // one call per run of a predicate and negation
    ASSERT_TRUE(marks[13] == gl::kJoinSeedPositive);
    ASSERT_TRUE(marks[15] == gl::kJoinSeedNegated);
    for (int32_t i = 0; i < 20; ++i)
        if (i != 13 && i != 15) ASSERT_TRUE(marks[i] == 0);

    gl::JoinAtom positiveP{};
    positiveP.nameId = 13;
    positiveP.arity = 2;
    gl::JoinAtom negatedP = positiveP;
    negatedP.negation = 1;
    gl::JoinAtom positiveQ{};
    positiveQ.nameId = 15;
    positiveQ.arity = 1;
    gl::JoinAtom negatedQ = positiveQ;
    negatedQ.negation = 1;
    gl::JoinAtom other{};
    other.nameId = kR + 10;
    other.arity = 1;
    ASSERT_TRUE(gl::joinPremiseSeeded(positiveP, marks, 20));
    ASSERT_FALSE(gl::joinPremiseSeeded(negatedP, marks, 20));
    ASSERT_FALSE(gl::joinPremiseSeeded(positiveQ, marks, 20));
    ASSERT_TRUE(gl::joinPremiseSeeded(negatedQ, marks, 20));
    ASSERT_FALSE(gl::joinPremiseSeeded(other, marks, 20));

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    const char data[1] = { 'r' };
    const gl::JoinAtom unseeded[2] = { other, positiveQ };
    const gl::JoinAtom seeded[2] = { other, negatedQ };
    const int32_t none = store.append(unseeded, 2, 1, data, 1, 1, gl::NameMap::MAIN_ID,
                                      gl::JoinRuleStore::kPoolAll, 1);
    const int32_t second = store.append(seeded, 2, 1, data, 1, 2, gl::NameMap::MAIN_ID,
                                        gl::JoinRuleStore::kPoolAll, 2);
    ASSERT_FALSE(store.anyPremiseSeeded(store.rules[none], marks, 20));
    ASSERT_TRUE(store.anyPremiseSeeded(store.rules[second], marks, 20));
}

// A block whose classes rewrite a name reads a plain fact naming it in
// canonical form, as a row of its own: the rewritten row seeds the search,
// contradicts the negation among the facts, and a negated equality whose two
// sides the class joins is taken in. An anchor row is read as stated.
TEST(shared_facts, the_intake_reads_a_fact_in_the_canonical_form_of_the_block) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in2[c,d,s])");       // canonical in2[a,d,s]: a row of the block, a seed
    say(batch, "(in2[d,e,s])");       // completes in2[a,d,s], in2[d,e,s]
    say(batch, "(in2[e,g,s])");       // in no binding with a seed row
    say(batch, "!(=[c,a])");          // both sides in one class of the block
    say(batch, "!(=[c,d])");          // sides in different classes
    say(batch, "(q[c])");             // canonical q[a] ...
    say(batch, "!(q[a])");            // ... negated by this fact
    say(batch, "(AnchorZz[c,d])");    // an anchor row: never rewritten
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(store.count(), 8);
    const auto kindOf = [&](const char* text) { return store.fact(store.factOfText(sp(text))).kind; };
    ASSERT_EQ(kindOf("(in2[c,d,s])"), gl::SharedFact::kPlain);
    ASSERT_EQ(kindOf("!(=[c,a])"), gl::SharedFact::kDisequality);
    ASSERT_EQ(kindOf("(AnchorZz[c,d])"), gl::SharedFact::kStated);

    // The block holds a = c in one class with representative a.
    const gl::IntEncodedExpr equality = addRow(m, "(=[a,c])", true);
    {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(std::set<std::string>{ "a", "c" }, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const int32_t length = static_cast<int32_t>(blob.size());
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, blob.data(), &length, 1);
        seedFixtureCanonicalClasses(m);
    }
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    ASSERT_EQ(ea.canonicalizer.representativeAt(m, equality.argFullId[1], gl::NameMap::MAIN_ID, genArena),
              equality.argFullId[0]);

    // in2[x,y,s], in2[y,z,s]: a rule that is not the block's own. The block
    // has no local row of in2; only the rewritten row seeds it.
    const gl::NameId in2 = m.nameMap.encode(sp("in2"));
    const gl::NameId s = m.nameMap.encode(sp("s"));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(in2, 0));
    gl::JoinAtom premises[2];
    for (int32_t p = 0; p < 2; ++p) {
        premises[p].nameId = in2;
        premises[p].arity = 3;
        premises[p].variable[0] = p;
        premises[p].variable[1] = p + 1;
        premises[p].variable[2] = -1;
        premises[p].fixedId[2] = s;
    }
    const char data[1] = { 'r' };
    m.joinRules.append(premises, 2, 3, data, 1, static_cast<int64_t>(1), gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, static_cast<int64_t>(1));

    m.readsSharedFacts = true;
    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // in2[c,d,s], in2[d,e,s], !(=[c,a]), q[c], !(q[a]).
    ASSERT_EQ(intake.run(m, 0u), 5);
    ASSERT_EQ(m.mailIn.statements_.count(), 5);
    m.mailIn.clear();

    // The absorb stored the plain facts in canonical form: nothing is
    // delivered again.
    addRow(m, "(in2[a,d,s])", true);
    addRow(m, "(in2[d,e,s])", false);
    addRow(m, "!(=[c,a])", false);
    addRow(m, "(q[a])", true);
    addRow(m, "!(q[a])", false);
    ASSERT_EQ(intake.run(m, 0u), 0);
    ASSERT_TRUE(m.mailIn.empty());
    gl::genScratchArenas().forSlot(0).releaseAll();
}
