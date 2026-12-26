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
#include "../memory_infra/own_join_rule_index.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace gl::tests {

struct SharedFactIntakeFixture {
    template <class... Args>
    static decltype(auto) packPredNegKey(Args&&... args) {
        return SharedFactIntake::packPredNegKey(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) decodeSharedOrBlockName(Args&&... args) {
        return SharedFactIntake::decodeSharedOrBlockName(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) formatNegatedEqualityScratch(Args&&... args) {
        return SharedFactIntake::formatNegatedEqualityScratch(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) lookupComplementText(Args&&... args) {
        return SharedFactIntake::lookupComplementText(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) knownStatementAtMain(Args&&... args) {
        return SharedFactIntake::knownStatementAtMain(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) isScopeFrozenInBlock(Args&&... args) {
        return SharedFactIntake::isScopeFrozenInBlock(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) isLiveActiveOrSource(Args&&... args) {
        return SharedFactIntake::isLiveActiveOrSource(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) collectUniquePredNegKeys(Args&&... args) {
        return SharedFactIntake::collectUniquePredNegKeys(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) translateAtomFixedArgs(Args&&... args) {
        return SharedFactIntake::translateAtomFixedArgs(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) resolveActiveStoreBlock(Args&&... args) {
        return SharedFactIntake::resolveActiveStoreBlock(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) rowText(Args&&... args) {
        return SharedFactIntake::rowText(std::forward<Args>(args)...);
    }
    template <class... Args>
    static decltype(auto) lookupOrComplementFact(Args&&... args) {
        return SharedFactIntake::lookupOrComplementFact(std::forward<Args>(args)...);
    }
};

} // namespace gl::tests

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

    const gl::Mail blob = f.log.readBlob(fact.blobChunk, fact.blobStart, fact.blobLen);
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
        f.log.readBlobInto(fact.blobChunk, fact.blobStart, fact.blobLen, decoded);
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
    ASSERT_EQ(store.newFactIntakes.load(), static_cast<int64_t>(0));
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(3));
    m.mailIn.clear();
    addRow(m, "!(in2[a,b,s])", false);

    // A newer fact on a premise of the block's rule needs the whole search:
    // it completes a binding with the block's local row.
    gl::Mail last;
    say(last, "(in2[g,a,s])");     // in2[g,a,s], in2[a,b,s]
    store.divert(last, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u, true), 1);
    ASSERT_EQ(store.newFactIntakes.load(), static_cast<int64_t>(0));
    ASSERT_EQ(store.fullIntakes.load(), static_cast<int64_t>(4));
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
    ordered.orderCount = store.orderCount();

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

// Primed incubator contradiction intake delivers opposite-polarity plain facts
// differing at one non-store slot (even if that argument was already interned
// in mailInterner by another block), skips 0-diff/2-diff/known-ineq/non-primed,
// and forces full search in SharedFactIntake::run when a new opposite-polarity plain
// fact arrives after a different-arity or non-kPlain fact of the same predicate.
TEST(shared_facts, primed_incubator_intake_delivers_one_diff_contraposition_facts) {
    gl::tests::ProverFixture ea("IncubatorFTA1");
    ASSERT_TRUE(ea.parameters.incubator_mode);
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    // Pre-intern `preInterned` in mailInterner outside the store's fact table.
    gl::mailInterner().intern(sp("preInterned"));

    gl::Mail batch;
    say(batch, "!(in2[x,c,s])");    // 1-diff opposite of block's (in2[preInterned,c,s])
    say(batch, "!(in2[y,d,s])");    // 2-diff against (in2[preInterned,c,s])
    say(batch, "!(in2[k,c,s])");    // 1-diff, but !(=[preInterned,k]) is already known
    say(batch, "!(in[u,z])");       // 1-diff against (in[u,w]), 1 arg -> 1-diff vs (in[u,w])
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    // Non-primed block takes none of them (no matching rule and no exact negation).
    {
        gl::Memory& m = ea.body;
        m.readsSharedFacts = true;
        m.primedForContradiction = false;
        addRow(m, "(in2[preInterned,c,s])", true);
        addRow(m, "!(=[preInterned,k])", true);
        gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
        ASSERT_EQ(intake.run(m, 0u), 0);
        ASSERT_TRUE(m.mailIn.empty());

        // Priming enables Step 3b: delivers !(in2[x,c,s]) (1-diff, unknown ineq),
        // skipping !(in2[y,d,s]) (2-diff) and !(in2[k,c,s]) (already known ineq).
        m.primedForContradiction = true;
        ASSERT_EQ(intake.run(m, 0u), 1);
        ASSERT_EQ(m.mailIn.statements_.count(), 1);
        ASSERT_TRUE(gl::routingMailInToHeap(m.mailIn).statements.count(
            { atMain("!(in2[x,c,s])"), { 0 } }) == 1);
        m.mailIn.clear();
        addRow(m, "!(in2[x,c,s])", false);

        // Add a non-kPlain / different-arity `in` fact plus a later matching kPlain `!(in[u,z2])`,
        // while block knows `(in[u,w])` (non-anchor); `unchanged=true` must wake full search!
        addRow(m, "(in[u,w])", true);
        // First settle current store count while unchanged=true is clear.
        ASSERT_EQ(intake.run(m, 0u), 1); // picks up !(in[u,z])
        m.mailIn.clear();
        addRow(m, "!(in[u,z])", false);

        gl::Mail nextBatch;
        // "!(in[u,v,z2])" (arity 3) sorts alphabetically before "!(in[u,z2])" (arity 2),
        // exercising lastPlainArity invalidation when unchanged=true.
        say(nextBatch, "!(in[u,v,z2])");
        say(nextBatch, "!(in[u,z2])");
        store.divert(nextBatch, gl::MailStatementFlags{}, f.log,
                     [](const gl::ExpressionWithValidity&) { return false; });

        const int64_t fullBefore = store.fullIntakes.load();
        ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/true), 1);
        ASSERT_EQ(store.fullIntakes.load(), fullBefore + 1);
        ASSERT_TRUE(gl::routingMailInToHeap(m.mailIn).statements.count(
            { atMain("!(in[u,z2])"), { 0 } }) == 1);
    }
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// Active OR-implication sources in `body.orImplications` take in matching
// anchor refuters (exact, mirrored disequality, unchanged=true incremental, and
// equivalence-class rewritten), while retired sources and unrelated facts are
// skipped and `orImplicationMatches` need not be built.
TEST(shared_facts, intake_delivers_active_or_implication_leaf_refuters) {
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;

        gl::Mail batch;
        say(batch, "!(p[a])");
        say(batch, "!(=[c,d])");
        say(batch, "!(w[x])");
        say(batch, "!(z[y])");
        store.divert(batch, gl::MailStatementFlags{}, f.log,
                     [](const gl::ExpressionWithValidity&) { return false; });

        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const gl::NameId or1 = m.nameMap.encode(sp("(or[a,b])"));
        const gl::OrImplicationLeaf leaves1[2] = {
            { m.nameMap.encode(sp("(p[a])")), m.nameMap.encode(sp("!(p[a])")) },
            { m.nameMap.encode(sp("(=[d,c])")), m.nameMap.encode(sp("!(=[d,c])")) }
        };
        ASSERT_TRUE(m.orImplications.insert(
            gl::packStatementKey(or1, mainId), or1, leaves1, 2, nullptr, 0, true));

        const gl::NameId or2 = m.nameMap.encode(sp("(or[x,y])"));
        const gl::OrImplicationLeaf leaves2[2] = {
            { m.nameMap.encode(sp("(w[x])")), m.nameMap.encode(sp("!(w[x])")) },
            { m.nameMap.encode(sp("(z[y])")), m.nameMap.encode(sp("!(z[y])")) }
        };
        const int64_t retiredKey = gl::packStatementKey(or2, mainId);
        ASSERT_TRUE(m.orImplications.insert(retiredKey, or2, leaves2, 2, nullptr, 0, true));
        ASSERT_TRUE(m.orImplications.retire(retiredKey));

        // Register a third active source before its refuters arrive in a later batch.
        const gl::NameId or3 = m.nameMap.encode(sp("(or[b,e])"));
        const gl::OrImplicationLeaf leaves3[2] = {
            { m.nameMap.encode(sp("(q[b])")), m.nameMap.encode(sp("!(q[b])")) },
            { m.nameMap.encode(sp("(=[e,f])")), m.nameMap.encode(sp("!(=[e,f])")) }
        };
        ASSERT_TRUE(m.orImplications.insert(
            gl::packStatementKey(or3, mainId), or3, leaves3, 2, nullptr, 0, true));

        ASSERT_FALSE(m.orImplicationMatches.built);
        m.readsSharedFacts = true;
        gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
        ASSERT_EQ(intake.run(m, 0u), 2);
        {
            const auto mail = gl::routingMailInToHeap(m.mailIn);
            ASSERT_EQ(mail.statements.size(), static_cast<std::size_t>(2));
            ASSERT_TRUE(mail.statements.count({ atMain("!(p[a])"), { 0 } }) == 1);
            ASSERT_TRUE(mail.statements.count({ atMain("!(=[c,d])"), { 0 } }) == 1);
        }
        m.mailIn.clear();
        addRow(m, "!(p[a])", false);
        addRow(m, "!(=[c,d])", false);

        gl::Mail nextBatch;
        say(nextBatch, "!(q[b])");
        say(nextBatch, "!(=[f,e])");
        say(nextBatch, "!(unused[b])");
        store.divert(nextBatch, gl::MailStatementFlags{}, f.log,
                     [](const gl::ExpressionWithValidity&) { return false; });

        const int64_t fullBefore = store.fullIntakes.load();
        ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/true), 2);
        ASSERT_EQ(store.fullIntakes.load(), fullBefore + 1);
        {
            const auto mail = gl::routingMailInToHeap(m.mailIn);
            ASSERT_EQ(mail.statements.size(), static_cast<std::size_t>(2));
            ASSERT_TRUE(mail.statements.count({ atMain("!(q[b])"), { 0 } }) == 1);
            ASSERT_TRUE(mail.statements.count({ atMain("!(=[f,e])"), { 0 } }) == 1);
        }
        m.mailIn.clear();
    }

    store.reset();
    store.setActive(true);
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& m = ea.body;
        gl::Mail batch;
        say(batch, "!(u[c])");
        say(batch, "!(v[a])");
        say(batch, "!(=[c,g])");
        say(batch, "!(=[h,c])");
        say(batch, "!(unrelated[k])");
        store.divert(batch, gl::MailStatementFlags{}, f.log,
                     [](const gl::ExpressionWithValidity&) { return false; });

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

        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const gl::NameId orA = m.nameMap.encode(sp("(or[u,v])"));
        const gl::OrImplicationLeaf leavesA[2] = {
            { m.nameMap.encode(sp("(u[a])")), m.nameMap.encode(sp("!(u[a])")) },
            { m.nameMap.encode(sp("(v[c])")), m.nameMap.encode(sp("!(v[c])")) }
        };
        ASSERT_TRUE(m.orImplications.insert(
            gl::packStatementKey(orA, mainId), orA, leavesA, 2, nullptr, 0, true));

        const gl::NameId orB = m.nameMap.encode(sp("(or[g,h])"));
        const gl::OrImplicationLeaf leavesB[2] = {
            { m.nameMap.encode(sp("(=[a,g])")), m.nameMap.encode(sp("!(=[a,g])")) },
            { m.nameMap.encode(sp("(=[a,h])")), m.nameMap.encode(sp("!(=[a,h])")) }
        };
        ASSERT_TRUE(m.orImplications.insert(
            gl::packStatementKey(orB, mainId), orB, leavesB, 2, nullptr, 0, true));

        m.readsSharedFacts = true;
        gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
        ASSERT_EQ(intake.run(m, 0u), 4);
        const auto mail = gl::routingMailInToHeap(m.mailIn);
        ASSERT_EQ(mail.statements.size(), static_cast<std::size_t>(4));
        ASSERT_TRUE(mail.statements.count({ atMain("!(u[c])"), { 0 } }) == 1);
        ASSERT_TRUE(mail.statements.count({ atMain("!(v[a])"), { 0 } }) == 1);
        ASSERT_TRUE(mail.statements.count({ atMain("!(=[c,g])"), { 0 } }) == 1);
        ASSERT_TRUE(mail.statements.count({ atMain("!(=[h,c])"), { 0 } }) == 1);
    }
    gl::genScratchArenas().forSlot(0).releaseAll();
}

TEST(shared_facts, pretranslated_store_rule_index_and_intake_filters_match_semantics) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in2[a,b,s])");
    say(batch, "(in2[b,c,s])");
    say(batch, "!(in[x,s])");
    say(batch, "(&(in2[p,q,s])(in2[q,r,s]))");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    const gl::NameId shIn2 = gl::mailInterner().lookup(sp("in2"));
    const gl::NameId shIn = gl::mailInterner().lookup(sp("in"));
    ASSERT_TRUE(shIn2 > 0);
    ASSERT_TRUE(shIn > 0);
    ASSERT_TRUE(store.hasFactPredNeg(shIn2, 0));
    ASSERT_FALSE(store.hasFactPredNeg(shIn2, 1));
    ASSERT_TRUE(store.hasFactPredNeg(shIn, 1));
    ASSERT_TRUE(store.hasNonFlatPositiveFacts());
    ASSERT_FALSE(store.hasNonFlatNegatedFacts());

    // Prepare a resident theorem-store stream block by installing one dummy theorem.
    {
        gl::DirtyState d = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &d);
        const int lv[1] = { 0 };
        ea.statementMemory.addStatement(sp("(in[a,b])"), ea.body, false, lv, 1,
            gl::TransientOrigin{}, sp("main"), out);
    }
    ea.theoremStore.beginInstallWindow();
    const gl::Memory* constStreamStore = nullptr;
    {
        std::string thm = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))";
        ea.structuralCompiler.precompileStructuralOperators(thm);
        const std::string compact = ea.structuralCompiler.compileImplicationToCompact(thm);
        ea.definitions.syncStaticImage();
        ea.theoremStore.install(ea.body, gl::StrSpan(compact), gl::StrSpan(thm));
        ea.theoremStore.endInstallWindow();
        constStreamStore = ea.theoremStore.storeBlock(ea.body);
    }
    ASSERT_TRUE(constStreamStore != nullptr);
    gl::Memory& sb = *const_cast<gl::Memory*>(constStreamStore);
    sb.joinRules.clear();
    const char rdata[1] = { 'r' };

    const gl::NameId sbIn2 = sb.nameMap.encode(sp("in2"));
    const gl::NameId sbUnshared = sb.nameMap.encode(sp("unsharedPred"));
    const gl::NameId sbMissing = sb.nameMap.encode(sp("neverFactPred"));
    const gl::NameId sbS = sb.nameMap.encode(sp("s"));

    // Rule 0: (in2[0,1,s]), (neverFactPred[1]) -> shared-only predicates (`hasUnsharedPremise == 1` only if missing)
    // Wait: both sbIn2 and sbMissing: sbMissing is NOT in mailInterner() so put a known non-fact shared pred:
    // Actually use "in" positive (in mailInterner from fact !(in[x,s]), yet positive (in, 0) has no fact!).
    const gl::NameId sbIn = sb.nameMap.encode(sp("in"));
    gl::JoinAtom pIn2{};
    pIn2.nameId = sbIn2; pIn2.arity = 3; pIn2.variable[0] = 0; pIn2.variable[1] = 1;
    pIn2.variable[2] = -1; pIn2.fixedId[2] = sbS;
    gl::JoinAtom pInPos{};
    pInPos.nameId = sbIn; pInPos.arity = 2; pInPos.variable[0] = 1; pInPos.variable[1] = 2;
    gl::JoinAtom r0[2] = { pInPos, pIn2 };
    sb.joinRules.append(r0, 2, 3, rdata, 1, 10, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 10);

    // Rule 1: (unsharedPred[1]), (in2[1,2,s]) -> has unshared predicate, listed in unsharedPredRules.
    gl::JoinAtom pUnshared{};
    pUnshared.nameId = sbUnshared; pUnshared.arity = 1; pUnshared.variable[0] = 0;
    gl::JoinAtom pIn2b{};
    pIn2b.nameId = sbIn2; pIn2b.arity = 3; pIn2b.variable[0] = 0; pIn2b.variable[1] = 1;
    pIn2b.variable[2] = -1; pIn2b.fixedId[2] = sbS;
    gl::JoinAtom r1[2] = { pUnshared, pIn2b };
    sb.joinRules.append(r1, 2, 2, rdata, 1, 11, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 11);

    // Rule 2: zero shared-fact premises -> omitted from indexed rules.
    gl::JoinAtom pMissing{};
    pMissing.nameId = sbMissing; pMissing.arity = 1; pMissing.variable[0] = 0;
    sb.joinRules.append(&pMissing, 1, 1, rdata, 1, 12, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 12);

    // Rule 3: 1-premise shared rule (in2[0,1,s]) -> skipped when rewrittenCount == 0, fires when rewrittenCount > 0.
    sb.joinRules.append(&pIn2, 1, 2, rdata, 1, 13, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 13);

    const uint64_t verBefore = sb.joinRules.mutationVersion;
    store.prepareStoreRuleIndex(sb);
    const gl::SharedStoreRuleIndex* idx = store.findStoreRuleIndex(sb);
    ASSERT_TRUE(idx != nullptr);
    ASSERT_EQ(idx->rulesCount, 3); // r0, r1, r3 (r2 excluded)
    ASSERT_EQ(idx->rules[0].hasUnsharedPremise, static_cast<uint8_t>(0));
    ASSERT_NE(idx->rules[0].nonFactPremiseMask, static_cast<uint64_t>(0));
    ASSERT_EQ(idx->rules[1].hasUnsharedPremise, static_cast<uint8_t>(1));
    ASSERT_EQ(idx->unsharedPredRulesCount, 1);

    // Build reader block wired to theoremStore.
    gl::Memory reader;
    reader.theoremStore = &ea.theoremStore;
    reader.theoremStoreStream = &ea.body;
    reader.theoremStoreCursorBefore = 0;
    reader.theoremStoreCursor = 1;
    reader.readsSharedFacts = true;

    const gl::NameId rIn = reader.nameMap.encode(sp("in"));
    const gl::NameId rUnshared = reader.nameMap.encode(sp("unsharedPred"));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rIn, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rUnshared, 0));

    // Seed only unsharedPred[a] local -> matches Rule 1 -> delivers (in2[a,b,s]), NOT Rule 0 (no (in,0)) and NOT Rule 3.
    addRow(reader, "(unsharedPred[a])", true);
    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 1);
    reader.mailIn.clear();

    // unchanged=true: run sees no new facts and returns 0 using index cleanly.
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/true), 0);

    // Add (in[c,z]) -> Rule 1 is already seen on (unsharedPred[a]), so only Rule 0 fires on
    // the unseen row (in[c,z]) + (in2[b,c,s]) -> delivers 1 newly triggered fact.
    addRow(reader, "(in[c,z])", true);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 1);
    reader.mailIn.clear();

    // Non-flat negation check: !(&(in2[p,q,s])(in2[q,r,s])) -> delivers 1 non-flat fact via Step 3.
    addRow(reader, "!(&(in2[p,q,s])(in2[q,r,s]))", true);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 1);
    reader.mailIn.clear();

    // Kill rule 0 in storeBlock -> mutationVersion bumps and findStoreRuleIndex invalidates.
    ASSERT_EQ(sb.joinRules.kill(10, gl::JoinRuleStore::kPoolAll), 1);
    ASSERT_NE(sb.joinRules.mutationVersion, verBefore);
    ASSERT_TRUE(store.findStoreRuleIndex(sb) == nullptr);
    store.prepareStoreRuleIndex(sb);
    ASSERT_TRUE(store.findStoreRuleIndex(sb) != nullptr);
    // Standalone SharedStoreRuleIndex::clear() resets metadata as well as arena arrays.
    gl::SharedStoreRuleIndex standaloneIdx;
    standaloneIdx.storeBlock = &sb;
    standaloneIdx.ruleCount = 7;
    standaloneIdx.ruleMutationVersion = 9;
    standaloneIdx.mailInternerCount = 11;
    standaloneIdx.factCount = 13;
    standaloneIdx.factRebuildVersion = 17;
    standaloneIdx.rulesCount = 2;
    standaloneIdx.clear();
    ASSERT_TRUE(standaloneIdx.storeBlock == nullptr);
    ASSERT_EQ(standaloneIdx.ruleCount, 0);
    ASSERT_EQ(standaloneIdx.ruleMutationVersion, static_cast<uint64_t>(0));
    ASSERT_EQ(standaloneIdx.mailInternerCount, 0);
    ASSERT_EQ(standaloneIdx.factCount, 0);
    ASSERT_EQ(standaloneIdx.factRebuildVersion, static_cast<uint64_t>(0));
    ASSERT_EQ(standaloneIdx.rulesCount, 0);
    ea.theoremStore.clear();
    gl::genScratchArenas().forSlot(0).releaseAll();
}

TEST(shared_facts, own_join_rule_index_epoch_and_local_rule_intake_fastpaths) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in[a0,s])");
    say(batch, "(in[a1,s])");
    say(batch, "(in2[p,q,s])");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& reader = ea.body;
    reader.theoremStore = nullptr;
    reader.readsSharedFacts = true;
    const gl::NameId rIn = reader.nameMap.encode(sp("in"));
    const gl::NameId rIn2 = reader.nameMap.encode(sp("in2"));
    const gl::NameId rS = reader.nameMap.encode(sp("s"));
    const gl::NameId rQ = reader.nameMap.encode(sp("q"));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rIn, 0));

    // Step 12A epoch invariants on JoinRuleStore: resetting kPoolNewLocal without any
    // new-local-only rule leaves existingStateChangeEpoch unchanged; adding one, then
    // resetting, or killing an existing rule, bumps existingStateChangeEpoch.
    const char rdata[1] = { 'r' };
    gl::JoinAtom localAtom{};
    localAtom.nameId = rIn;
    localAtom.arity = 2;
    localAtom.variable[0] = 0;
    localAtom.variable[1] = -1;
    localAtom.fixedId[1] = rS;
    const uint64_t e0 = reader.joinRules.existingStateChangeEpoch;
    reader.joinRules.append(&localAtom, 1, 1, rdata, 1, 200, gl::NameMap::MAIN_ID,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal, 1);
    reader.joinRules.resetPool(gl::JoinRuleStore::kPoolNewLocal);
    ASSERT_EQ(reader.joinRules.existingStateChangeEpoch, e0);

    gl::JoinAtom nlAtom{};
    nlAtom.nameId = rIn2;
    nlAtom.arity = 3;
    nlAtom.variable[0] = 0;
    nlAtom.variable[1] = -1;
    nlAtom.fixedId[1] = rQ;
    nlAtom.variable[2] = -1;
    nlAtom.fixedId[2] = rS;
    reader.joinRules.append(&nlAtom, 1, 1, rdata, 1, 201, gl::NameMap::MAIN_ID,
        gl::JoinRuleStore::kPoolNewLocal, 2);
    ASSERT_TRUE(reader.joinRules.hasNewLocalOnlyRules);
    reader.joinRules.resetPool(gl::JoinRuleStore::kPoolNewLocal);
    ASSERT_TRUE(reader.joinRules.existingStateChangeEpoch > e0);
    ASSERT_FALSE(reader.joinRules.hasNewLocalOnlyRules);

    reader.lbMemory.ownJoinRuleIndex.sync(reader.joinRules);
    ASSERT_EQ(reader.lbMemory.ownJoinRuleIndex.localRules().size(), 2);
    ASSERT_TRUE(reader.joinRules.alive(reader.joinRules.rules[0]));
    ASSERT_FALSE(reader.joinRules.alive(reader.joinRules.rules[1]));
    ASSERT_TRUE(reader.lbMemory.ownJoinRuleIndex.anyRule(
        gl::OwnJoinRuleIndex::packPredNeg(rIn, 0), [](int32_t ri) { return ri == 0; }));

    // Intake runs local rule 0 (`in[X, s]`) without own rows and delivers both `in[*,s]` facts.
    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 2);
    ASSERT_EQ(reader.sharedOwnRulesSeen, 2);
    ASSERT_EQ(reader.sharedOwnRulesHash, reader.joinRules.existingStateChangeEpoch);
    reader.mailIn.clear();

    // unchanged=true with matching epoch joins older local rules on new facts only -> 0 here.
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/true), 0);

    // Divert 1 more fact so newFactCount * 16 < factTable.rowCount exercises newFactSeeds binary search
    // vs linear scan and only that new fact triggers local rule 0 under unchanged=true.
    gl::Mail more;
    say(more, "(in[a2,s])");
    for (int32_t k = 0; k < 20; ++k) say(more, "(otherPred[a" + std::to_string(k) + "])");
    store.divert(more, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/true), 1);
    reader.mailIn.clear();

    // Clear resets OwnJoinRuleIndex and bumps epoch.
    const uint64_t eBeforeKill = reader.joinRules.existingStateChangeEpoch;
    ASSERT_EQ(reader.joinRules.kill(200, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal), 1);
    ASSERT_TRUE(reader.joinRules.existingStateChangeEpoch > eBeforeKill);
    reader.lbMemory.ownJoinRuleIndex.clear();
    reader.lbMemory.ownJoinRuleIndex.sync(reader.joinRules);
    ASSERT_EQ(reader.lbMemory.ownJoinRuleIndex.localRules().size(), 1);
    ASSERT_FALSE(reader.joinRules.alive(
        reader.joinRules.rules[reader.lbMemory.ownJoinRuleIndex.localRules()[0]]));
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// M13 + L5: JoinRuleStore::clear() bumps clearEpoch so OwnJoinRuleIndex rebuilds even when
// the rule count reaches or exceeds the pre-clear count; also verify local reflexive-equality
// and rewrittenCount > 0 intake fast paths.
TEST(shared_facts, own_join_rule_index_clear_epoch_and_intake_edge_cases) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in[a_raw,s])");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& reader = ea.body;
    reader.readsSharedFacts = true;
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a_canon", "a_raw" }, reader.nameMap);
    reader.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    ea.canonicalizer.initializeCanonicalScope(reader, gl::NameMap::MAIN_ID);

    const gl::NameId rIn = reader.nameMap.encode(sp("in"));
    const gl::NameId rOther = reader.nameMap.encode(sp("otherPred"));
    const gl::NameId rEq = reader.nameMap.encode(sp("="));
    const gl::NameId rS = reader.nameMap.encode(sp("s"));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rIn, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rEq, 0));

    // Rule 0: (=[0,0]) + (in[0,s]) -> isReflEq allows pass without any stored `=` row,
    // and rewrittenCount > 0 delivers `(in[a_canon,s])`.
    const char rdata[1] = { 'r' };
    gl::JoinAtom pEq{};
    pEq.nameId = rEq; pEq.arity = 2; pEq.variable[0] = 0; pEq.variable[1] = 0;
    gl::JoinAtom pIn{};
    pIn.nameId = rIn; pIn.arity = 2; pIn.variable[0] = 0; pIn.variable[1] = -1; pIn.fixedId[1] = rS;
    gl::JoinAtom localRule[2] = { pEq, pIn };
    const uint64_t ce0 = reader.joinRules.clearEpoch;
    reader.joinRules.append(localRule, 2, 1, rdata, 1, 300, gl::NameMap::MAIN_ID,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal, 1);
    reader.lbMemory.ownJoinRuleIndex.sync(reader.joinRules);
    ASSERT_EQ(reader.lbMemory.ownJoinRuleIndex.localRules().size(), 1);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 1);
    reader.mailIn.clear();

    // Clear JoinRuleStore and re-append >= pre-clear rule count under a different predicate.
    reader.joinRules.clear();
    ASSERT_EQ(reader.joinRules.clearEpoch, ce0 + 1);
    gl::JoinAtom pOther{};
    pOther.nameId = rOther; pOther.arity = 1; pOther.variable[0] = 0;
    reader.joinRules.append(&pOther, 1, 1, rdata, 1, 301, gl::NameMap::MAIN_ID,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal, 2);
    reader.joinRules.append(&pOther, 1, 1, rdata, 1, 302, gl::NameMap::MAIN_ID,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal, 3);
    reader.lbMemory.ownJoinRuleIndex.sync(reader.joinRules);
    ASSERT_EQ(reader.lbMemory.ownJoinRuleIndex.localRules().size(), 2);
    ASSERT_FALSE(reader.lbMemory.ownJoinRuleIndex.anyRule(
        gl::OwnJoinRuleIndex::packPredNeg(rIn, 0), [](int32_t) { return true; }));
    ASSERT_TRUE(reader.lbMemory.ownJoinRuleIndex.anyRule(
        gl::OwnJoinRuleIndex::packPredNeg(rOther, 0), [](int32_t) { return true; }));
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// Exp 5: unseenOnly stays active when equivalence-class rewrites are unchanged,
// delivers newly diverted rewritten facts without re-scanning old rows, and falls
// back to a full search when the rewrite table changes.
TEST(shared_facts, unseen_only_tracks_unchanged_rewrites_and_new_rewritten_facts) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch1;
    say(batch1, "(in[b_raw,c])");
    say(batch1, "(in[b2_raw,c2])");
    store.divert(batch1, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& m = ea.body;
    m.readsSharedFacts = true;
    const gl::IntEncodedExpr rowEq1 = addRow(m, "(=[b_canon,b_raw])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowEq1.nameId, 0));
    {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(std::set<std::string>{ "b_canon", "b_raw" }, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const int32_t length = static_cast<int32_t>(blob.size());
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, blob.data(), &length, 1);
        seedFixtureCanonicalClasses(m);
    }

    // Local rule: (in[x, y]) & (p[x, y]) -> needs both; local `(p[a, c])` initially unrelated.
    const gl::IntEncodedExpr rowIn = addRow(m, "(in[b_canon,c])", false);
    const gl::IntEncodedExpr rowP0 = addRow(m, "(p[b_canon,c])", true);
    const gl::IntEncodedExpr rowP1 = addRow(m, "(p[b2_canon,c2])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowIn.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowP0.nameId, 0));
    const char rdata[1] = { 'r' };
    gl::JoinAtom atoms[2]{};
    atoms[0].nameId = rowIn.nameId; atoms[0].arity = 2; atoms[0].variable[0] = 0; atoms[0].variable[1] = 1;
    atoms[1].nameId = rowP0.nameId; atoms[1].arity = 2; atoms[1].variable[0] = 0; atoms[1].variable[1] = 1;
    // Non-local join rule stored in kPoolAll so needLocal = onUnseen applies.
    m.joinRules.append(atoms, 2, 2, rdata, 1, 501, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 1);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // Call 1: whole search (sharedIntakeRowsKept was false). `(in[b_canon,c])` is already
    // a non-local own row, so `rewritten[0]` (`(in[b_canon,c])` from `(in[b_raw,c])`) is NOT
    // skipped (`skipRewritten` only skips local own matches) -> delivered = 0 since unknownToBlock knows it!
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_TRUE(m.lbMemory.sharedIntakeRewritesValid);
    ASSERT_EQ(m.lbMemory.sharedIntakeRewrites.size(), 1);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(0));

    // Add a second equality/class + rule needing two store facts, where rewritten row matches
    // an own NON-local row vs a new local row under the SAME classes.
    const gl::IntEncodedExpr rowQ0 = addRow(m, "(q[b_canon,k])", true);
    (void)rowQ0;
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowQ0.nameId, 0));
    atoms[1].nameId = rowQ0.nameId; atoms[1].arity = 2; atoms[1].variable[0] = 0; atoms[1].variable[1] = 2;
    m.joinRules.append(atoms, 2, 3, rdata, 1, 502, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 2);

    // Call 2 with SAME non-empty rewrites: unseenOnly stays ACTIVE!
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(1));

    // Divert a new store fact `(in[b_raw,z])` whose canonical form `(in[b_canon,z])`
    // joins a local `(r_loc[b_canon,k])` under a non-local rule via newFactSeeds of rewritten rows.
    const gl::IntEncodedExpr rowZ = addRow(m, "(in[b_canon,z])", false);
    (void)rowZ;
    const gl::IntEncodedExpr rowR = addRow(m, "(r[b_canon,u])", true);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowR.nameId, 0));
    gl::JoinAtom atomsR[2]{};
    atomsR[0].nameId = rowIn.nameId; atomsR[0].arity = 2; atomsR[0].variable[0] = 0; atomsR[0].variable[1] = 1;
    atomsR[1].nameId = rowR.nameId; atomsR[1].arity = 2; atomsR[1].variable[0] = 0; atomsR[1].variable[1] = 2;
    m.joinRules.append(atomsR, 2, 3, rdata, 1, 503, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 3);
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(2));

    gl::Mail batch2;
    say(batch2, "(in[b_raw,w_new])");
    store.divert(batch2, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 1);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(3));
    m.mailIn.clear();
    addRow(m, "(in[b_canon,w_new])", false);

    // Expanding classes changes rewrites -> invalidates unseenOnly once and increments wholeForClasses.
    addRow(m, "(=[b2_canon,b2_raw])", false);
    {
        gl::EquivalenceClass cls1, cls2;
        cls1.setMembersFromNames(std::set<std::string>{ "b_canon", "b_raw" }, m.nameMap);
        cls2.setMembersFromNames(std::set<std::string>{ "b2_canon", "b2_raw" }, m.nameMap);
        const std::vector<char> blob1 = gl::serializeEquivalenceClass(cls1);
        const std::vector<char> blob2 = gl::serializeEquivalenceClass(cls2);
        std::vector<char> allBlobs;
        allBlobs.reserve(blob1.size() + blob2.size());
        allBlobs.insert(allBlobs.end(), blob1.begin(), blob1.end());
        allBlobs.insert(allBlobs.end(), blob2.begin(), blob2.end());
        const int32_t lens[2] = { static_cast<int32_t>(blob1.size()), static_cast<int32_t>(blob2.size()) };
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, allBlobs.data(), lens, 2);
        seedFixtureCanonicalClasses(m);
    }
    const gl::IntEncodedExpr rowS = addRow(m, "(s[b2_canon,v])", true);
    (void)rowS;
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(rowS.nameId, 0));
    atomsR[1].nameId = rowS.nameId;
    m.joinRules.append(atomsR, 2, 3, rdata, 1, 504, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 4);
    const int64_t wholeBefore = store.wholeForClasses.load();
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 1); // delivers `(in[b2_raw,c2])`
    ASSERT_EQ(store.wholeForClasses.load(), wholeBefore + 1);
    ASSERT_EQ(m.lbMemory.sharedIntakeRewrites.size(), 2);
    m.mailIn.clear();

    // Next intake with unchanged 2-entry rewrites resumes unseenOnly!
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(store.unseenRowIntakes.load(), static_cast<int64_t>(4));
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// Exp 5: skipFact omits store rows already matching ownTable without losing
// multi-premise bindings; skipRewritten skips rewritten rows covered by local own rows
// while retaining rewritten rows that only match non-local own rows (`needLocal`).
TEST(shared_facts, skip_fact_and_skip_rewritten_preserve_multijoin_and_nonlocal_seeds) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(in[x_known,y1])");   // already known non-local in ownTable
    say(batch, "(in[x_local,y2])");   // already known LOCAL in ownTable
    say(batch, "(in[c_raw,k1])");     // canonicalizes to `(in[c_canon,k1])` (matches non-local own!)
    say(batch, "(in[k1,end1])");      // unknown target fact joined via `(in[c_canon,k1])`
    say(batch, "(in[y1,end2])");      // unknown target fact joined via `(in[x_known,y1])`
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& m = ea.body;
    m.readsSharedFacts = true;
    const gl::IntEncodedExpr eEq = addRow(m, "(=[c_canon,c_raw])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eEq.nameId, 0));
    {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(std::set<std::string>{ "c_canon", "c_raw" }, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const int32_t length = static_cast<int32_t>(blob.size());
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, blob.data(), &length, 1);
        seedFixtureCanonicalClasses(m);
    }

    const gl::IntEncodedExpr eKnown = addRow(m, "(in[x_known,y1])", false);
    const gl::IntEncodedExpr eLocal = addRow(m, "(in[x_local,y2])", true);
    const gl::IntEncodedExpr eCanonNonLocal = addRow(m, "(in[c_canon,k1])", false);
    const gl::IntEncodedExpr eSeedLocal = addRow(m, "(tag[y1])", true);
    (void)eLocal; (void)eCanonNonLocal; (void)eSeedLocal;
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eKnown.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eSeedLocal.nameId, 0));

    // Rule 1: (tag[y]) & (in[x,y]) & (in[y,z]) -> joins local `(tag[y1])` + non-local `(in[x_known,y1])` + unknown `(in[y1,end2])`.
    const char rdata[1] = { 'r' };
    gl::JoinAtom r1[3]{};
    r1[0].nameId = eSeedLocal.nameId; r1[0].arity = 1; r1[0].variable[0] = 1;
    r1[1].nameId = eKnown.nameId; r1[1].arity = 2; r1[1].variable[0] = 0; r1[1].variable[1] = 1;
    r1[2].nameId = eKnown.nameId; r1[2].arity = 2; r1[2].variable[0] = 1; r1[2].variable[1] = 2;
    m.joinRules.append(r1, 3, 3, rdata, 1, 601, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 1);

    // Rule 2: (in[x, y]) & (in[y, w]) -> relies on rewritten `(in[c_raw,k1])` as seed even though `(in[c_canon,k1])` is non-local!
    gl::JoinAtom r2[2]{};
    r2[0].nameId = eKnown.nameId; r2[0].arity = 2; r2[0].variable[0] = 0; r2[0].variable[1] = 1;
    r2[1].nameId = eKnown.nameId; r2[1].arity = 2; r2[1].variable[0] = 1; r2[1].variable[1] = 2;
    m.joinRules.append(r2, 2, 3, rdata, 1, 602, gl::NameMap::MAIN_ID,
                       gl::JoinRuleStore::kPoolAll, 2);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // Delivers `(in[k1,end1])` and `(in[y1,end2])`; known/rewritten-known facts are filtered by unknownToBlock.
    const int32_t delivered = intake.run(m, 0u, /*unchanged=*/false);
    ASSERT_EQ(delivered, 2);
    const gl::Mail heapMail = gl::routingMailInToHeap(m.mailIn);
    ASSERT_EQ(heapMail.statements.count({ atMain("(in[k1,end1])"), { 0 } }), std::size_t(1));
    ASSERT_EQ(heapMail.statements.count({ atMain("(in[y1,end2])"), { 0 } }), std::size_t(1));
    m.mailIn.clear();
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// Exp 9 (DD-EXP9-1 / DD-EXP9-2): onUnseen non-local 2-premise and 3-premise
// own and store rules require bit 1 (local seed or rewritten row) and anySeed.
TEST(shared_facts, on_unseen_bit1_and_any_seed_filter_nonlocal_rules) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch1;
    say(batch1, "(relA[k1,m1])");
    say(batch1, "(relB[m1,n1])");
    say(batch1, "(relC[n1,z1])");
    store.divert(batch1, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    // Setup storeBlock with non-local 2-premise and 3-premise rules.
    ea.theoremStore.beginInstallWindow();
    {
        std::string thm = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in[7,8])(in[8,7])))";
        ea.structuralCompiler.precompileStructuralOperators(thm);
        const std::string compact = ea.structuralCompiler.compileImplicationToCompact(thm);
        ea.definitions.syncStaticImage();
        ea.theoremStore.install(ea.body, gl::StrSpan(compact), gl::StrSpan(thm));
        ea.theoremStore.endInstallWindow();
    }
    gl::Memory* storePtr = const_cast<gl::Memory*>(ea.theoremStore.storeBlock(ea.body));
    ASSERT_TRUE(storePtr != nullptr);
    gl::Memory& sb = *storePtr;
    sb.joinRules.clear();

    const char rdata[1] = { 'r' };
    const gl::NameId sbRelA = sb.nameMap.encode(sp("relA"));
    const gl::NameId sbRelB = sb.nameMap.encode(sp("relB"));
    const gl::NameId sbTag2 = sb.nameMap.encode(sp("tagS2"));
    const gl::NameId sbTag3 = sb.nameMap.encode(sp("tagS3"));

    // Store 2-premise rule: (tagS2[x]) & (relA[x,y])
    gl::JoinAtom sr2[2]{};
    sr2[0].nameId = sbTag2; sr2[0].arity = 1; sr2[0].variable[0] = 0;
    sr2[1].nameId = sbRelA; sr2[1].arity = 2; sr2[1].variable[0] = 0; sr2[1].variable[1] = 1;
    sb.joinRules.append(sr2, 2, 2, rdata, 1, 701, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 1);

    // Store 3-premise rule: (tagS3[x]) & (relA[x,y]) & (relB[y,z])
    gl::JoinAtom sr3[3]{};
    sr3[0].nameId = sbTag3; sr3[0].arity = 1; sr3[0].variable[0] = 0;
    sr3[1].nameId = sbRelA; sr3[1].arity = 2; sr3[1].variable[0] = 0; sr3[1].variable[1] = 1;
    sr3[2].nameId = sbRelB; sr3[2].arity = 2; sr3[2].variable[0] = 1; sr3[2].variable[1] = 2;
    sb.joinRules.append(sr3, 3, 3, rdata, 1, 702, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 2);
    store.prepareStoreRuleIndex(sb);

    gl::Memory reader;
    reader.theoremStore = &ea.theoremStore;
    reader.theoremStoreStream = &ea.body;
    reader.theoremStoreCursorBefore = 0;
    reader.theoremStoreCursor = 1;
    reader.readsSharedFacts = true;

    // Own non-local 2-premise: (tagO2[x]) & (relA[x,y]) and 3-premise: (tagO3[x]) & (relB[x,y]) & (relC[y,z]).
    const gl::IntEncodedExpr eRelA = addRow(reader, "(relA[seed0,seed0])", false);
    const gl::IntEncodedExpr eRelB = addRow(reader, "(relB[seed0,seed0])", false);
    const gl::IntEncodedExpr eRelC = addRow(reader, "(relC[seed0,seed0])", false);
    const gl::IntEncodedExpr eTagO2 = addRow(reader, "(tagO2[k0])", false); // non-local
    const gl::IntEncodedExpr eTagO3 = addRow(reader, "(tagO3[m0])", false); // non-local
    const gl::IntEncodedExpr eTagS2 = addRow(reader, "(tagS2[k0])", false); // non-local
    const gl::IntEncodedExpr eTagS3 = addRow(reader, "(tagS3[k0])", false); // non-local
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eRelA.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eRelB.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eRelC.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eTagO2.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eTagO3.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eTagS2.nameId, 0));
    reader.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eTagS3.nameId, 0));

    gl::JoinAtom own2[2]{};
    own2[0].nameId = eTagO2.nameId; own2[0].arity = 1; own2[0].variable[0] = 0;
    own2[1].nameId = eRelA.nameId;  own2[1].arity = 2; own2[1].variable[0] = 0; own2[1].variable[1] = 1;
    reader.joinRules.append(own2, 2, 2, rdata, 1, 703, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 1);

    gl::JoinAtom own3[3]{};
    own3[0].nameId = eTagO3.nameId; own3[0].arity = 1; own3[0].variable[0] = 0;
    own3[1].nameId = eRelB.nameId;  own3[1].arity = 2; own3[1].variable[0] = 0; own3[1].variable[1] = 1;
    own3[2].nameId = eRelC.nameId;  own3[2].arity = 2; own3[2].variable[0] = 1; own3[2].variable[1] = 2;
    reader.joinRules.append(own3, 3, 3, rdata, 1, 704, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 2);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // Call 1 (no local seeds at all -> anySeed == false): Step 5 storeRules skipped; delivers 0.
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 0);

    // Call 2 (onUnseen=true): add non-local unseen `(tagO2[k_nl])` + `(tagO3[m_nl])` + `(tagS2[k_nl])` + `(tagS3[k_nl])`
    // and matching new shared facts -> still 0 local/rewritten seeds (bit 1 absent) -> delivers 0.
    addRow(reader, "(tagO2[k_nl])", false);
    addRow(reader, "(tagO3[m_nl])", false);
    addRow(reader, "(tagS2[k_nl])", false);
    addRow(reader, "(tagS3[k_nl])", false);
    gl::Mail batch2;
    say(batch2, "(relA[k_nl,m_nl])");
    say(batch2, "(relB[m_nl,n_nl])");
    say(batch2, "(relC[n_nl,z_nl])");
    store.divert(batch2, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    store.prepareStoreRuleIndex(sb);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 0);

    // Call 3 (onUnseen=true): add local `(tagO2[k1])` -> own 2-premise rule gets bit 1 & bit 2.
    addRow(reader, "(tagO2[k1])", true);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 1);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(reader.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(relA[k1,m1])"), { 0 } }), std::size_t(1));
        reader.mailIn.clear();
    }

    // Call 4 (onUnseen=true): add local `(tagO3[m1])` -> own 3-premise rule delivers `(relB[m1,n1])` & `(relC[n1,z1])`.
    addRow(reader, "(tagO3[m1])", true);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 2);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(reader.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(relB[m1,n1])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(relC[n1,z1])"), { 0 } }), std::size_t(1));
        reader.mailIn.clear();
    }

    // Call 5 (onUnseen=true): mark prior facts known, add fresh facts and local seeds `(tagS2[k_s2])` & `(tagS3[k_s])`
    // to verify store 2-premise and 3-premise (`joinDescend`) firing under onUnseen.
    addRow(reader, "(relA[k1,m1])", false);
    addRow(reader, "(relB[m1,n1])", false);
    addRow(reader, "(relC[n1,z1])", false);
    gl::Mail batch3;
    say(batch3, "(relA[k_s2,m_s2])");
    say(batch3, "(relA[k_s,m_s])");
    say(batch3, "(relB[m_s,n_s])");
    store.divert(batch3, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    store.prepareStoreRuleIndex(sb);
    addRow(reader, "(tagS2[k_s2])", true);
    addRow(reader, "(tagS3[k_s])", true);
    ASSERT_EQ(intake.run(reader, 0u, /*unchanged=*/false), 3);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(reader.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(relA[k_s2,m_s2])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(relA[k_s,m_s])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(relB[m_s,n_s])"), { 0 } }), std::size_t(1));
        reader.mailIn.clear();
    }
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// SharedFactIntake::run / joinDescend covers every 2-premise combination across local seed + fact,
// non-local unseen + rewritten, newFact + local seed, newFact + rewritten, and rewritten + reflexive =.
TEST(shared_facts, join_rule2_fast_path_covers_all_seed_and_rewritten_combinations) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch1;
    say(batch1, "(pEdge[b_raw,c1])"); // rewrites to (pEdge[b_canon,c1])
    say(batch1, "(pEdge[b_raw,c2])"); // rewrites to (pEdge[b_canon,c2])
    say(batch1, "(pEdge[c1,d1])");
    store.divert(batch1, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& m = ea.body;
    m.readsSharedFacts = true;
    const gl::IntEncodedExpr eEq = addRow(m, "(=[b_canon,b_raw])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eEq.nameId, 0));
    {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(std::set<std::string>{ "b_canon", "b_raw" }, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const int32_t length = static_cast<int32_t>(blob.size());
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, blob.data(), &length, 1);
        seedFixtureCanonicalClasses(m);
    }

    const gl::IntEncodedExpr eEdge = addRow(m, "(pEdge[b_canon,x_dummy])", false);
    const gl::IntEncodedExpr eMarker = addRow(m, "(pMark[b_canon,c1])", false);
    (void)eMarker;
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eEdge.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eMarker.nameId, 0));

    const char rdata[1] = { 'r' };
    // Rule A: (pEdge[x,y]) & (=[x,z]) -> rewritten + reflexive equality delivers rewritten fact.
    gl::JoinAtom rRefl[2]{};
    rRefl[0].nameId = eEdge.nameId; rRefl[0].arity = 2; rRefl[0].variable[0] = 0; rRefl[0].variable[1] = 1;
    rRefl[1].nameId = eEq.nameId;   rRefl[1].arity = 2; rRefl[1].variable[0] = 0; rRefl[1].variable[1] = 2;
    m.joinRules.append(rRefl, 2, 3, rdata, 1, 801, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 1);

    // Rule B: (pEdge[x,y]) & (pEdge[y,z]) -> rewritten seed + fact & newFact + rewritten.
    gl::JoinAtom rChain[2]{};
    rChain[0].nameId = eEdge.nameId; rChain[0].arity = 2; rChain[0].variable[0] = 0; rChain[0].variable[1] = 1;
    rChain[1].nameId = eEdge.nameId; rChain[1].arity = 2; rChain[1].variable[0] = 1; rChain[1].variable[1] = 2;
    m.joinRules.append(rChain, 2, 3, rdata, 1, 802, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 2);

    // Rule C: (pMark[x,y]) & (pEdge[x,y]) -> non-local unseen + rewritten.
    gl::JoinAtom rMark[2]{};
    rMark[0].nameId = eMarker.nameId; rMark[0].arity = 2; rMark[0].variable[0] = 0; rMark[0].variable[1] = 1;
    rMark[1].nameId = eEdge.nameId;   rMark[1].arity = 2; rMark[1].variable[0] = 0; rMark[1].variable[1] = 1;
    m.joinRules.append(rMark, 2, 2, rdata, 1, 803, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 3);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // Call 1 (!onUnseen): rRefl marks `(pEdge[b_raw,c1])` and `(pEdge[b_raw,c2])`, rChain marks `(pEdge[c1,d1])`.
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 3);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(m.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[b_raw,c1])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[b_raw,c2])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[c1,d1])"), { 0 } }), std::size_t(1));
        m.mailIn.clear();
    }
    addRow(m, "(pEdge[b_canon,c1])", false);
    addRow(m, "(pEdge[b_canon,c2])", false);
    addRow(m, "(pEdge[c1,d1])", false);

    // Call 2 (onUnseen): add new store facts, local seed `(pEdge[c3,d3_loc])`, and non-local unseen `(pMark[b_canon,c4])`.
    gl::Mail batch2;
    say(batch2, "(pEdge[c2,d2])");     // newFact plain joined with existing rewritten `(pEdge[b_raw,c2])`
    say(batch2, "(pEdge[b_raw,c3])");  // newFact rewritten joined with local `(pEdge[c3,d3_loc])` & rRefl
    say(batch2, "(pEdge[b_raw,c4])");  // newFact rewritten joined with non-local unseen `(pMark[b_canon,c4])` & rRefl
    store.divert(batch2, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    addRow(m, "(pEdge[c3,d3_loc])", true);
    addRow(m, "(pMark[b_canon,c4])", false);
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 3);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(m.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[c2,d2])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[b_raw,c3])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(pEdge[b_raw,c4])"), { 0 } }), std::size_t(1));
        m.mailIn.clear();
    }
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// Exp 9 (DD-EXP9-3): sharedNameCache populates on first run, avoids raw dirtying
// when reused on exact epochs, refreshes negative misses on append-only growth,
// and resets on resetMailInterner() or clearDerivedIntakeAndContraCaches().
TEST(shared_facts, shared_name_cache_persists_handles_append_and_invalidates_on_reset) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch1;
    say(batch1, "(relCache[sharedA,sharedB])");
    store.divert(batch1, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& m = ea.body;
    m.readsSharedFacts = true;
    const gl::IntEncodedExpr eRel = addRow(m, "(relCache[sharedA,localOnlyX])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eRel.nameId, 0));
    const gl::NameId localOnlyId = m.nameMap.lookup(sp("localOnlyX"));
    ASSERT_TRUE(localOnlyId > 0);
    ASSERT_TRUE(localOnlyId < m.nameMap.nameCount() + 1);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(m.lbMemory.sharedNameCache.size(), m.nameMap.nameCount() + 1);
    ASSERT_TRUE(m.lbMemory.sharedNameCache[eRel.nameId] > 0);
    ASSERT_EQ(m.lbMemory.sharedNameCache[localOnlyId], -localOnlyId);
    ASSERT_TRUE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());

    // Mark raw clean and re-run with identical epochs -> zero raw dirtying.
    m.lbMemory.markRawDerivedIntakeOrContraClean();
    ASSERT_FALSE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_FALSE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());

    // Grow mailInterner() append-only with a fact naming `localOnlyX` -> cache flips `-localOnlyId` to positive.
    gl::Mail batch2;
    say(batch2, "(relCache[localOnlyX,sharedB])");
    store.divert(batch2, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    const int32_t positiveId = gl::mailInterner().lookup(sp("localOnlyX"));
    ASSERT_TRUE(positiveId > 0);
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(m.lbMemory.sharedNameCache[localOnlyId], positiveId);
    ASSERT_TRUE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());

    // Finding 3: when all cached entries are positive and mailInterner() grows append-only,
    // watermarks advance cleanly to internerExact without setting raw dirty.
    m.lbMemory.markRawDerivedIntakeOrContraClean();
    gl::Mail batch2b;
    say(batch2b, "(relCache[appendOnlyZ,sharedB])");
    store.divert(batch2b, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_FALSE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());
    ASSERT_EQ(m.lbMemory.sharedNameCacheInternerCount, gl::mailInterner().count());
    ASSERT_EQ(m.lbMemory.sharedNameCacheInternerEpoch, gl::mailInterner().insertEpoch());

    // Finding 2: a block with names.nameCount() == 0 reuses its 1-slot cache cleanly without raw dirtying.
    {
        gl::Memory emptyNamesBlock;
        emptyNamesBlock.readsSharedFacts = true;
        ASSERT_EQ(emptyNamesBlock.nameMap.nameCount(), 0);
        ASSERT_EQ(intake.run(emptyNamesBlock, 0u, /*unchanged=*/false), 0);
        ASSERT_EQ(emptyNamesBlock.lbMemory.sharedNameCache.size(), 1);
        ASSERT_TRUE(emptyNamesBlock.lbMemory.hasRawDerivedIntakeOrContraChanges());
        emptyNamesBlock.lbMemory.markRawDerivedIntakeOrContraClean();
        ASSERT_EQ(intake.run(emptyNamesBlock, 0u, /*unchanged=*/false), 0);
        ASSERT_FALSE(emptyNamesBlock.lbMemory.hasRawDerivedIntakeOrContraChanges());
    }

    // clearDerivedIntakeAndContraCaches() empties sharedNameCache and sets raw dirty.
    m.lbMemory.markRawDerivedIntakeOrContraClean();
    m.lbMemory.clearDerivedIntakeAndContraCaches();
    ASSERT_EQ(m.lbMemory.sharedNameCache.size(), 0);
    ASSERT_TRUE(m.lbMemory.hasRawDerivedIntakeOrContraChanges());

    // Repopulate, then resetMailInterner() + rebuild store with shifted IDs -> fullReset updates entries cleanly.
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(m.lbMemory.sharedNameCache[localOnlyId], positiveId);
    store.reset();
    store.setActive(true);
    gl::resetMailInterner();
    gl::Mail batch3;
    say(batch3, "(otherPred[z0])");
    say(batch3, "(relCache[sharedA,localOnlyX])");
    store.divert(batch3, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });
    const int32_t newSharedLocalOnly = gl::mailInterner().lookup(sp("localOnlyX"));
    ASSERT_TRUE(newSharedLocalOnly > 0);
    ASSERT_NE(newSharedLocalOnly, positiveId);
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 0);
    ASSERT_EQ(m.lbMemory.sharedNameCache[localOnlyId], newSharedLocalOnly);
    gl::genScratchArenas().forSlot(0).releaseAll();
}

// SharedFactStore builds O(1) slice/arg0 tables and O(1)-indexed sort orders
// for every argument position reached by a multi-row slice, skipping single-row
// high-arity anchor positions and assigning -1 slice ids to non-flat facts.
TEST(shared_facts, full_arity_o1_indexes_skip_single_row_anchor_and_narrow_high_arity) {
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(bezEq[a,b,c,d,u,v,x7,k0])");
    say(batch, "(bezEq[a,b,c,d,w,z,x7,k1])");
    say(batch, "(bezEq[e,f,g,h,u,y,t8,k2])");
    say(batch, "(prime[p0,p1,p2,p3,p4,q5])");
    say(batch, "(prime[p0,p1,p2,p3,p4,q6])");
    say(batch, "(Anchor21[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21])");
    say(batch, "((andNonFlat[a,b]))");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    ASSERT_EQ(store.count(), 7);
    ASSERT_EQ(store.sortedCount(), 6);
    // Active multi-row positions are 1..7 (from arity-8 bezEq); positions 8..20
    // belong only to the single-row arity-21 Anchor21 slice and must be skipped.
    ASSERT_EQ(store.orderCount(), 7);
    for (int32_t o = 0; o < store.orderCount(); ++o) {
        ASSERT_EQ(store.orders()[o].position, o + 1);
        ASSERT_TRUE(store.orders()[o].built);
        ASSERT_TRUE(store.orders()[o].argSlots != nullptr);
    }

    const gl::ColdStringTable& shared = gl::mailInterner();
    const gl::NameId bezEqId = shared.lookup(sp("bezEq"));
    const gl::NameId primeId = shared.lookup(sp("prime"));
    const gl::NameId aId = shared.lookup(sp("a"));
    const gl::NameId q6Id = shared.lookup(sp("q6"));
    const gl::NameId x7Id = shared.lookup(sp("x7"));
    ASSERT_TRUE(bezEqId > 0 && primeId > 0 && aId > 0 && q6Id > 0 && x7Id > 0);

    const gl::JoinPredSliceSlot* bezSlice = store.predSlices().find(bezEqId, 0, 8);
    const gl::JoinPredSliceSlot* primeSlice = store.predSlices().find(primeId, 0, 6);
    ASSERT_TRUE(bezSlice != nullptr && primeSlice != nullptr);
    ASSERT_EQ(store.sliceRowCount(bezSlice->sliceId), 3);
    ASSERT_EQ(store.sliceRowCount(primeSlice->sliceId), 2);
    ASSERT_EQ(store.predSlices().find(-1, 0, 8), nullptr);

    const std::pair<int32_t, int32_t> arg0Hit = store.arg0Index().find(bezSlice->sliceId, aId);
    ASSERT_EQ(arg0Hit.second - arg0Hit.first, 2);
    ASSERT_EQ(store.arg0Index().find(bezSlice->sliceId, -5), (std::pair<int32_t, int32_t>{ 0, 0 }));

    gl::JoinRowTable table;
    table.rows = store.sortedRows();
    table.rowCount = store.sortedCount();
    table.orders = store.orders();
    table.orderCount = store.orderCount();
    table.predSlices = &store.predSlices();
    table.arg0Index = &store.arg0Index();

    gl::NameId binding[gl::ExecutionParameters::MAX_KEY_SLOTS] = {};
    // Narrow position 5 of arity-6 `prime` (outside the old kOrderCount=3 limit).
    gl::JoinAtom primeAtom{};
    primeAtom.nameId = primeId;
    primeAtom.arity = 6;
    for (int32_t p = 0; p < 5; ++p) primeAtom.variable[p] = p;
    primeAtom.variable[5] = -1;
    primeAtom.fixedId[5] = q6Id;
    const gl::JoinCandidates p5 = table.bestCandidates(primeAtom, binding);
    ASSERT_EQ(p5.size(), 1);
    ASSERT_EQ(table.rows[p5.row(p5.first)].arg[5], q6Id);

    // Narrow position 6 (7th slot) of arity-8 `bezEq`.
    gl::JoinAtom bezAtom{};
    bezAtom.nameId = bezEqId;
    bezAtom.arity = 8;
    for (int32_t p = 0; p < 8; ++p) bezAtom.variable[p] = p;
    bezAtom.variable[6] = -1;
    bezAtom.fixedId[6] = x7Id;
    const gl::JoinCandidates p6 = table.bestCandidates(bezAtom, binding);
    ASSERT_EQ(p6.size(), 2);
    for (int32_t i = p6.first; i < p6.last; ++i) {
        ASSERT_EQ(table.rows[p6.row(i)].arg[6], x7Id);
    }

    const int32_t nonFlatIdx = store.factOfText(sp("((andNonFlat[a,b]))"));
    const int32_t bezFactIdx = store.factOfText(sp("(bezEq[a,b,c,d,u,v,x7,k0])"));
    ASSERT_TRUE(nonFlatIdx >= 0 && bezFactIdx >= 0);
    ASSERT_EQ(store.factSliceId(nonFlatIdx), -1);
    ASSERT_EQ(store.factSliceId(bezFactIdx), bezSlice->sliceId);
    ASSERT_TRUE(store.factSliceIds() != nullptr);
    ASSERT_EQ(store.factSliceIds()[nonFlatIdx], -1);
    ASSERT_EQ(store.factSliceIds()[bezFactIdx], bezSlice->sliceId);
}

// `sliceUnwanted` pruning skips exhausted slices/subtrees cleanly in 2-premise
// and 3+ premise rules (when `rewrittenCount == 0`) while preserving rewritten
// seed witness discovery when an equivalence-class rewritten fact still needs
// an already-wanted shared fact row (`sliceUnwanted == 0`, `wanted[f0] == 0`).
TEST(shared_facts, slice_unwanted_pruning_preserves_multi_premise_and_rewritten_intake) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::JoinModeOn joinOn;
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;

    gl::Mail batch;
    say(batch, "(triA[x1,k1])");    // covered by local own row (skipFact = 1)
    say(batch, "(triB[k1,m1])");    // wanted via 3-premise rule
    say(batch, "(triC[m1,z1])");    // wanted via 3-premise rule
    say(batch, "(triB[k2,m2])");    // missing matching triC -> must not mark wanted
    say(batch, "(pairP[u1,v1])");   // already known via skipFact[pairP]=1, sliceUnwanted==0
    say(batch, "(pairQ[v1,w1])");   // wanted via 2-premise joinDescend (`rewrittenCount == 0`)
    say(batch, "(rewSrc[rawV,k3])"); // rewrites to (rewSrc[canonV,k3]) once class is added
    say(batch, "(wit[k3,w0])");      // pre-wanted via Step 3 (`!(wit[k3,w0])`), sliceUnwanted(wit)==0
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    gl::Memory& m = ea.body;
    m.readsSharedFacts = true;
    addRow(m, "(triA[x1,k1])", true);
    addRow(m, "(triA[x2,k1])", true); // second seed for k1; exercises `sliceUnwanted == 0` pruning
    addRow(m, "(pairP[u1,v1])", true);
    addRow(m, "(pairP[u2,v1])", true); // second seed after `(pairQ[v1,w1])` marks `sliceUnwanted(pairQ)==0`
    addRow(m, "!(wit[k3,w0])", false); // forces `wanted[wit]=1` in Step 3 (`sliceUnwanted(wit)==0`)
    const gl::IntEncodedExpr eEq = addRow(m, "(=[canonV,rawV])", false);
    const gl::IntEncodedExpr eA = addRow(m, "(triA[canonV,k9])", false);
    const gl::IntEncodedExpr eB = addRow(m, "(triB[canonV,k9])", false);
    const gl::IntEncodedExpr eC = addRow(m, "(triC[canonV,k9])", false);
    const gl::IntEncodedExpr eP = addRow(m, "(pairP[canonV,k9])", false);
    const gl::IntEncodedExpr eQ = addRow(m, "(pairQ[canonV,k9])", false);
    const gl::IntEncodedExpr eR = addRow(m, "(rewSrc[canonV,k9])", false);
    const gl::IntEncodedExpr eW = addRow(m, "(wit[k9,w9])", false);
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eEq.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eA.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eB.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eC.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eP.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eQ.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eR.nameId, 0));
    m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eW.nameId, 0));

    const char rdata[1] = { 'r' };
    // 3-premise rule: triA(a,b) & triB(b,c) & triC(c,d)
    gl::JoinAtom rTri[3]{};
    rTri[0].nameId = eA.nameId; rTri[0].arity = 2; rTri[0].variable[0] = 0; rTri[0].variable[1] = 1;
    rTri[1].nameId = eB.nameId; rTri[1].arity = 2; rTri[1].variable[0] = 1; rTri[1].variable[1] = 2;
    rTri[2].nameId = eC.nameId; rTri[2].arity = 2; rTri[2].variable[0] = 2; rTri[2].variable[1] = 3;
    m.joinRules.append(rTri, 3, 4, rdata, 1, 901, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 1);

    // 2-premise rule: pairP(u,v) & pairQ(v,w) -> exercises 2-premise joinDescend with `rewrittenCount == 0`
    gl::JoinAtom rPair[2]{};
    rPair[0].nameId = eP.nameId; rPair[0].arity = 2; rPair[0].variable[0] = 0; rPair[0].variable[1] = 1;
    rPair[1].nameId = eQ.nameId; rPair[1].arity = 2; rPair[1].variable[0] = 1; rPair[1].variable[1] = 2;
    m.joinRules.append(rPair, 2, 3, rdata, 1, 902, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 2);

    // 2-premise rule for rewritten seed test: rewSrc(v,k) & wit(k,w)
    gl::JoinAtom rRew[2]{};
    rRew[0].nameId = eR.nameId; rRew[0].arity = 2; rRew[0].variable[0] = 0; rRew[0].variable[1] = 1;
    rRew[1].nameId = eW.nameId; rRew[1].arity = 2; rRew[1].variable[0] = 1; rRew[1].variable[1] = 2;
    m.joinRules.append(rRew, 2, 3, rdata, 1, 903, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 3);

    gl::SharedFactIntake intake(ea.parameters, ea.canonicalizer, f.log);
    // Call 1 (`rewrittenCount == 0`, `allowSlicePrune == true`): delivers triB[k1,m1],
    // triC[m1,z1], pairQ[v1,w1], and wit[k3,w0] (via Step 3), skipping triB[k2,m2] & rewSrc.
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 4);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(m.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(triB[k1,m1])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(triC[m1,z1])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(pairQ[v1,w1])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(wit[k3,w0])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(triB[k2,m2])"), { 0 } }), std::size_t(0));
        ASSERT_EQ(heapMail.statements.count({ atMain("(rewSrc[rawV,k3])"), { 0 } }), std::size_t(0));
        m.mailIn.clear();
    }
    addRow(m, "(triB[k1,m1])", false);
    addRow(m, "(triC[m1,z1])", false);
    addRow(m, "(pairQ[v1,w1])", false);
    addRow(m, "(wit[k3,w0])", false);

    // Call 2 (`rewrittenCount > 0`): `rRew` delivers `rewSrc[rawV,k3]` via known own `wit[k3,w0]`,
    // while `rRew2` delivers `rewSrc2[rawV,k4]` via `factTable` `wit2[k4,w0]` even though Step 3
    // already marked `wanted[wit2]=1` (`sliceUnwanted(wit2)==0`) because `wanted[f0] == 0`!
    {
        gl::Mail batch2;
        say(batch2, "(rewSrc2[rawV,k4])");
        say(batch2, "(wit2[k4,w0])");
        store.divert(batch2, gl::MailStatementFlags{}, f.log,
                     [](const gl::ExpressionWithValidity&) { return false; });
        addRow(m, "!(wit2[k4,w0])", false);
        const gl::IntEncodedExpr eR2 = addRow(m, "(rewSrc2[canonV,k9])", false);
        const gl::IntEncodedExpr eW2 = addRow(m, "(wit2[k9,w9])", false);
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eR2.nameId, 0));
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(eW2.nameId, 0));
        gl::JoinAtom rRew2[2]{};
        rRew2[0].nameId = eR2.nameId; rRew2[0].arity = 2; rRew2[0].variable[0] = 0; rRew2[0].variable[1] = 1;
        rRew2[1].nameId = eW2.nameId; rRew2[1].arity = 2; rRew2[1].variable[0] = 1; rRew2[1].variable[1] = 2;
        m.joinRules.append(rRew2, 2, 3, rdata, 1, 904, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 4);

        gl::EquivalenceClass cls;
        cls.setMembersFromNames(std::set<std::string>{ "canonV", "rawV" }, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const int32_t length = static_cast<int32_t>(blob.size());
        m.equivalenceClassesMap.inner().assignRun(gl::NameMap::MAIN_ID, blob.data(), &length, 1);
        seedFixtureCanonicalClasses(m);
    }
    ASSERT_EQ(intake.run(m, 0u, /*unchanged=*/false), 3);
    {
        const gl::Mail heapMail = gl::routingMailInToHeap(m.mailIn);
        ASSERT_EQ(heapMail.statements.count({ atMain("(wit2[k4,w0])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(rewSrc[rawV,k3])"), { 0 } }), std::size_t(1));
        ASSERT_EQ(heapMail.statements.count({ atMain("(rewSrc2[rawV,k4])"), { 0 } }), std::size_t(1));
        m.mailIn.clear();
    }
    gl::genScratchArenas().forSlot(0).releaseAll();
}

TEST(shared_facts, static_read_side_csr_slices_orders_and_reset_reclaims_blocks) {
    gl::tests::ProverFixture ea("Peano");
    MailLogFixture f;
    FreshStore fresh;
    gl::SharedFactStore& store = fresh.store;
    ASSERT_EQ(store.readSideBlocksHeld(), int64_t(0));

    gl::Mail batch;
    // Duplicate arg "a" within one fact must appear once; facts ordered ascending.
    say(batch, "(eqPair[a,a])");
    say(batch, "(rel[a,b,c])");
    say(batch, "(rel[a,d,e])");
    say(batch, "(rel[x,b,e])");
    say(batch, "(&(rel[a,b,c])(rel[x,b,e]))");
    store.divert(batch, gl::MailStatementFlags{}, f.log,
                 [](const gl::ExpressionWithValidity&) { return false; });

    ASSERT_EQ(store.count(), 5);
    ASSERT_EQ(store.sortedCount(), 4);
    ASSERT_TRUE(store.readSideBlocksHeld() > 0);
    ASSERT_TRUE(store.hasNonFlatPositiveFacts());
    ASSERT_FALSE(store.hasNonFlatNegatedFacts());

    const gl::NameId idA = gl::mailInterner().lookup(sp("a"));
    const gl::NameId idB = gl::mailInterner().lookup(sp("b"));
    const gl::NameId idRel = gl::mailInterner().lookup(sp("rel"));
    ASSERT_TRUE(idA > 0 && idB > 0 && idRel > 0);

    int32_t aCount = 0;
    const int32_t* aFacts = store.factsNaming(idA, aCount);
    ASSERT_TRUE(aFacts != nullptr);
    ASSERT_EQ(aCount, 3);
    ASSERT_TRUE(aFacts[0] < aFacts[1] && aFacts[1] < aFacts[2]);

    int32_t bCount = 0;
    const int32_t* bFacts = store.factsNaming(idB, bCount);
    ASSERT_TRUE(bFacts != nullptr);
    ASSERT_EQ(bCount, 2);
    ASSERT_TRUE(bFacts[0] < bFacts[1]);

    int32_t missCount = 99;
    ASSERT_TRUE(store.factsNaming(0, missCount) == nullptr);
    ASSERT_EQ(missCount, 0);
    ASSERT_TRUE(store.factsNaming(gl::mailInterner().count() + 10, missCount) == nullptr);
    ASSERT_EQ(missCount, 0);

    const gl::JoinPredSliceSlot* relSlice = store.predSlices().find(idRel, 0, 3);
    ASSERT_TRUE(relSlice != nullptr);
    ASSERT_EQ(store.sliceRowCount(relSlice->sliceId), 3);
    const auto arg0Range = store.arg0Index().find(relSlice->sliceId, idA);
    ASSERT_TRUE(arg0Range.second > arg0Range.first);
    ASSERT_TRUE(store.orderCount() >= 2);
    for (int32_t fi = 0; fi < store.count(); ++fi) {
        if (store.fact(fi).row.nameId == 0) ASSERT_EQ(store.factSliceId(fi), -1);
        else ASSERT_TRUE(store.factSliceId(fi) >= 0);
    }

    // Rule index lifecycle + reset() returns all pool blocks across all 3 arenas.
    gl::Memory sb;
    gl::JoinAtom a0{};
    a0.nameId = sb.nameMap.encode(sp("rel"));
    a0.arity = 3;
    a0.variable[0] = 0; a0.variable[1] = 1; a0.variable[2] = 2;
    const char rdata[1] = { 'x' };
    sb.joinRules.append(&a0, 1, 3, rdata, 1, 42, gl::NameMap::MAIN_ID, gl::JoinRuleStore::kPoolAll, 1);
    store.prepareStoreRuleIndex(sb);
    const gl::SharedStoreRuleIndex* ridx = store.findStoreRuleIndex(sb);
    ASSERT_TRUE(ridx != nullptr);
    ASSERT_EQ(ridx->rulesCount, 1);
    ASSERT_TRUE(ridx->arena.blocksHeld() > 0);

    store.reset();
    ASSERT_EQ(store.count(), 0);
    ASSERT_EQ(store.sortedCount(), 0);
    ASSERT_EQ(store.readSideBlocksHeld(), int64_t(0));
}

// Direct Rule-18 unit tests for Cluster 6A SharedFactIntake helpers covering
// key packing, shared/local decoding, negated-equality formatting, short and
// long complement lookup paths, and main-scope knowledge checks.
TEST(shared_facts, cluster6a_name_format_complement_and_known_helpers) {
    using Fixture = gl::tests::SharedFactIntakeFixture;

    // 1. packPredNegKey preserves signed predicate-major, negation-minor order.
    ASSERT_TRUE(Fixture::packPredNegKey(-3, 0) < Fixture::packPredNegKey(-3, 1));
    ASSERT_TRUE(Fixture::packPredNegKey(-3, 1) < Fixture::packPredNegKey(1, 0));
    ASSERT_TRUE(Fixture::packPredNegKey(5, 0) < Fixture::packPredNegKey(5, 1));
    ASSERT_TRUE(Fixture::packPredNegKey(5, 1) < Fixture::packPredNegKey(6, 0));

    // 2. decodeSharedOrBlockName resolves positive shared ids and negative local ids.
    gl::Memory memory;
    const gl::NameId localId = memory.nameMap.encode(sp("cluster6aLocalName"));
    const gl::NameId sharedId = static_cast<gl::NameId>(gl::mailInterner().intern(sp("cluster6aSharedName")));
    ASSERT_TRUE(gl::equalSpans(
        Fixture::decodeSharedOrBlockName(sharedId, gl::mailInterner(), memory.nameMap),
        sp("cluster6aSharedName")));
    ASSERT_TRUE(gl::equalSpans(
        Fixture::decodeSharedOrBlockName(-localId, gl::mailInterner(), memory.nameMap),
        sp("cluster6aLocalName")));

    // 3. formatNegatedEqualityScratch formats !(=[left,right]) on caller-framed gen scratch.
    gl::ScratchArena& generalArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::ArenaOffset formatMark = generalArena.cursor();
    const gl::StrSpan formatted = Fixture::formatNegatedEqualityScratch(generalArena, sp("alpha"), sp("beta"));
    ASSERT_TRUE(gl::equalSpans(formatted, sp("!(=[alpha,beta])")));
    generalArena.popTo(formatMark);
    ASSERT_EQ(generalArena.cursor(), formatMark);

    // 4. lookupComplementText covers leading '!', stack boundary (len + 1 == 256), and arena (> 256) paths.
    std::string probed;
    const gl::ArenaOffset lookupMark = generalArena.cursor();
    const int32_t negatedHit = Fixture::lookupComplementText(sp("!(p[a])"), generalArena,
        [&](gl::StrSpan span) -> int32_t {
            probed.assign(span.ptr, static_cast<std::size_t>(span.len));
            return 11;
        });
    ASSERT_EQ(negatedHit, 11);
    ASSERT_EQ(probed, std::string("(p[a])"));
    ASSERT_EQ(generalArena.cursor(), lookupMark);

    const std::string stackBoundary(255, 'x');
    const int32_t stackHit = Fixture::lookupComplementText(gl::StrSpan(stackBoundary), generalArena,
        [&](gl::StrSpan span) -> int32_t {
            probed.assign(span.ptr, static_cast<std::size_t>(span.len));
            return 22;
        });
    ASSERT_EQ(stackHit, 22);
    ASSERT_EQ(probed.size(), static_cast<std::size_t>(256));
    ASSERT_EQ(probed[0], '!');
    ASSERT_EQ(generalArena.cursor(), lookupMark);

    const std::string longText(260, 'y');
    const int32_t arenaHit = Fixture::lookupComplementText(gl::StrSpan(longText), generalArena,
        [&](gl::StrSpan span) -> int32_t {
            probed.assign(span.ptr, static_cast<std::size_t>(span.len));
            return 33;
        });
    ASSERT_EQ(arenaHit, 33);
    ASSERT_EQ(probed.size(), static_cast<std::size_t>(261));
    ASSERT_EQ(probed[0], '!');
    ASSERT_EQ(generalArena.cursor(), lookupMark);

    // 5. knownStatementAtMain distinguishes unminted, child-only, and main-known statements.
    ASSERT_FALSE(Fixture::knownStatementAtMain(memory, sp("(neverMinted[a])")));
    const gl::NameId childScope = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("c6a_child"));
    const gl::NameId childOnlyId = memory.nameMap.encode(sp("(childOnly[a])"));
    memory.intKnownStatements.insert(gl::StatementKey{ childOnlyId, childScope }, gl::StatementFlags{ true, false });
    ASSERT_FALSE(Fixture::knownStatementAtMain(memory, sp("(childOnly[a])")));
    addRow(memory, "(mainKnown[a])", true);
    ASSERT_TRUE(Fixture::knownStatementAtMain(memory, sp("(mainKnown[a])")));
}

// Direct Rule-18 unit tests for Cluster 6A SharedFactIntake helpers covering
// frozen-branch checks, live OR-leaf iteration, consecutive (pred, neg) dedup,
// fixed-argument translation, and active theorem-store block resolution.
TEST(shared_facts, cluster6a_frozen_or_predneg_translate_and_store_helpers) {
    using Fixture = gl::tests::SharedFactIntakeFixture;

    gl::Memory memory;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId frozenParent = memory.nameMap.encodePush(mainId, sp("c6a_frozen_parent"));
    const gl::NameId frozenChild = memory.nameMap.encodePush(frozenParent, sp("c6a_frozen_child"));
    const gl::NameId liveScope = memory.nameMap.encodePush(mainId, sp("c6a_live_scope"));
    const gl::NameId ignoredScope = memory.nameMap.encodePush(mainId, sp("c6a_ignored_scope"));

    // 1. isScopeFrozenInBlock handles empty table, scope 0, frozen ancestors, and live siblings.
    ASSERT_FALSE(Fixture::isScopeFrozenInBlock(memory, frozenChild));
    ASSERT_FALSE(Fixture::isScopeFrozenInBlock(memory, 0));
    memory.frozenOrBranches.mint(frozenParent);
    ASSERT_TRUE(Fixture::isScopeFrozenInBlock(memory, frozenParent));
    ASSERT_TRUE(Fixture::isScopeFrozenInBlock(memory, frozenChild));
    ASSERT_FALSE(Fixture::isScopeFrozenInBlock(memory, liveScope));
    ASSERT_FALSE(Fixture::isScopeFrozenInBlock(memory, 0));

    // 2. isLiveActiveOrSource accepts live active sources and skips retired, frozen, and Phase-3-ignored sources.
    gl::DirtyState ignoredDirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gl::workerGenScratch(), &ignoredDirty);
    ignoredRoots.mint(ignoredScope);
    memory.phase3IgnoredOrRoots = &ignoredRoots;

    const auto insertOr = [&](const char* head, const char* comp0, const char* comp1,
                              gl::NameId scope, bool retireIt) {
        const gl::NameId headId = memory.nameMap.encode(sp(head));
        const gl::OrImplicationLeaf leaves[2] = {
            { memory.nameMap.encode(sp("(lit0[a])")), memory.nameMap.encode(sp(comp0)) },
            { memory.nameMap.encode(sp("(lit1[b])")), memory.nameMap.encode(sp(comp1)) }
        };
        const int64_t sourceKey = gl::packStatementKey(headId, scope);
        ASSERT_TRUE(memory.orImplications.insert(sourceKey, headId, leaves, 2, nullptr, 0, true));
        if (retireIt) ASSERT_TRUE(memory.orImplications.retire(sourceKey));
    };
    insertOr("(liveOr[a,b])", "!(liveComp0[a])", "!(liveComp1[b])", liveScope, false);
    insertOr("(retiredOr[a,b])", "!(retired0[a])", "!(retired1[b])", liveScope, true);
    insertOr("(frozenOr[a,b])", "!(frozen0[a])", "!(frozen1[b])", frozenChild, false);
    insertOr("(ignoredOr[a,b])", "!(ignored0[a])", "!(ignored1[b])", ignoredScope, false);

    std::vector<std::string> visited;
    for (int32_t sourceIndex = 1; sourceIndex <= memory.orImplications.sources.count(); ++sourceIndex) {
        gl::OrImplicationSource source{};
        if (!Fixture::isLiveActiveOrSource(memory, sourceIndex, source)) continue;
        for (int32_t leafOffset = 0; leafOffset < source.leafCount; ++leafOffset) {
            const gl::NameId complementId = memory.orImplications.leaves[source.leafStart + leafOffset].complementId;
            visited.push_back(memory.nameMap.decodeView(complementId).toStdString());
        }
    }
    memory.phase3IgnoredOrRoots = nullptr;
    ASSERT_EQ(visited.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(visited[0], std::string("!(liveComp0[a])"));
    ASSERT_EQ(visited[1], std::string("!(liveComp1[b])"));

    // 3. collectUniquePredNegKeys handles empty slices and consecutive duplicates.
    ASSERT_EQ(Fixture::collectUniquePredNegKeys(nullptr, 0, nullptr), 0);
    const gl::JoinRow sortedRows[4] = {
        row(-2, 0, { 1 }, 0),
        row(-2, 0, { 2 }, 1),
        row(-2, 1, { 1 }, 2),
        row(7, 0, { 1 }, 3)
    };
    int64_t uniqueKeys[4] = {};
    ASSERT_EQ(Fixture::collectUniquePredNegKeys(sortedRows, 4, uniqueKeys), 3);
    ASSERT_EQ(uniqueKeys[0], Fixture::packPredNegKey(-2, 0));
    ASSERT_EQ(uniqueKeys[1], Fixture::packPredNegKey(-2, 1));
    ASSERT_EQ(uniqueKeys[2], Fixture::packPredNegKey(7, 0));

    // 4. translateAtomFixedArgs leaves variable slots untouched and rejects zero or unmapped fixed ids.
    gl::JoinAtom goodAtom{};
    goodAtom.arity = 2;
    goodAtom.variable[0] = 0;
    goodAtom.fixedId[0] = 99;
    goodAtom.variable[1] = -1;
    goodAtom.fixedId[1] = 10;
    ASSERT_TRUE(Fixture::translateAtomFixedArgs(goodAtom, [](gl::NameId id) { return id + 5; }));
    ASSERT_EQ(goodAtom.fixedId[0], 99);
    ASSERT_EQ(goodAtom.fixedId[1], 15);

    gl::JoinAtom zeroFixed{};
    zeroFixed.arity = 1;
    zeroFixed.variable[0] = -1;
    zeroFixed.fixedId[0] = 0;
    ASSERT_FALSE(Fixture::translateAtomFixedArgs(zeroFixed, [](gl::NameId id) { return id; }));
    ASSERT_EQ(zeroFixed.fixedId[0], gl::SharedFactStore::kNoName);

    gl::JoinAtom unmappedFixed{};
    unmappedFixed.arity = 1;
    unmappedFixed.variable[0] = -1;
    unmappedFixed.fixedId[0] = 42;
    ASSERT_FALSE(Fixture::translateAtomFixedArgs(unmappedFixed, [](gl::NameId) {
        return gl::SharedFactStore::kNoName;
    }));
    ASSERT_EQ(unmappedFixed.fixedId[0], gl::SharedFactStore::kNoName);

    // 5. resolveActiveStoreBlock returns nullptr without a store or at cursor 0, and returns the store block when active.
    ASSERT_TRUE(Fixture::resolveActiveStoreBlock(memory) == nullptr);
    gl::tests::ProverFixture ea("Peano");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int lv[1] = { 0 };
    ea.statementMemory.addStatement(sp("(in[a,b])"), ea.body, false, lv, 1,
        gl::TransientOrigin{}, sp("main"), out);
    ea.theoremStore.beginInstallWindow();
    std::string thm = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))";
    ea.structuralCompiler.precompileStructuralOperators(thm);
    const std::string compact = ea.structuralCompiler.compileImplicationToCompact(thm);
    ea.definitions.syncStaticImage();
    ea.theoremStore.install(ea.body, gl::StrSpan(compact), gl::StrSpan(thm));
    ea.theoremStore.endInstallWindow();
    const gl::Memory* expectedStore = ea.theoremStore.storeBlock(ea.body);
    ASSERT_TRUE(expectedStore != nullptr);

    gl::Memory reader;
    reader.theoremStore = &ea.theoremStore;
    reader.theoremStoreStream = &ea.body;
    reader.theoremStoreCursorBefore = 0;
    reader.theoremStoreCursor = 0;
    ASSERT_TRUE(Fixture::resolveActiveStoreBlock(reader) == nullptr);
    reader.theoremStoreCursor = 1;
    ASSERT_TRUE(Fixture::resolveActiveStoreBlock(reader) == expectedStore);
    {
        const int savedMode = gl::setTheoremStoreMode(2);
        ASSERT_TRUE(Fixture::resolveActiveStoreBlock(reader) == nullptr);
        gl::setTheoremStoreMode(savedMode);
    }
    ea.theoremStore.clear();

    // 6. rowText formats positive and negated flat atoms across shared and block-local identifiers.
    {
        gl::ScratchArena& genArena = gl::workerGenScratch();
        const gl::ArenaOffset mark = genArena.cursor();
        const gl::NameId shPred = static_cast<gl::NameId>(gl::mailInterner().intern(sp("c6aRowPred")));
        const gl::NameId shArg = static_cast<gl::NameId>(gl::mailInterner().intern(sp("c6aRowShared")));
        const gl::NameId locArg = memory.nameMap.encode(sp("c6aRowLocal"));
        const gl::JoinRow posRow = row(shPred, 0, { shArg, -locArg }, 0);
        const gl::JoinRow negRow = row(shPred, 1, { -locArg, shArg }, 1);
        ASSERT_TRUE(gl::equalSpans(
            Fixture::rowText(posRow, gl::mailInterner(), memory.nameMap, genArena),
            sp("(c6aRowPred[c6aRowShared,c6aRowLocal])")));
        ASSERT_TRUE(gl::equalSpans(
            Fixture::rowText(negRow, gl::mailInterner(), memory.nameMap, genArena),
            sp("!(c6aRowPred[c6aRowLocal,c6aRowShared])")));
        genArena.popTo(mark);
    }

    // 7. lookupOrComplementFact checks direct hits, mirrored negated equalities (with arena rewind),
    //    reflexive negated-equality misses, and non-equality misses.
    {
        MailLogFixture mailFixture;
        FreshStore fresh;
        gl::Mail batch;
        say(batch, "!(p[c6aX])");
        say(batch, "!(=[c6aB,c6aA])");
        const auto keepNone = [](const gl::ExpressionWithValidity&) { return false; };
        (void)fresh.store.divert(batch, gl::MailStatementFlags{}, mailFixture.log, keepNone);
        gl::ScratchArena& genArena = gl::workerGenScratch();
        const gl::ArenaOffset mark = genArena.cursor();
        ASSERT_EQ(Fixture::lookupOrComplementFact(fresh.store, sp("!(p[c6aX])"), genArena),
                  fresh.store.factOfText(sp("!(p[c6aX])")));
        ASSERT_EQ(Fixture::lookupOrComplementFact(fresh.store, sp("!(=[c6aA,c6aB])"), genArena),
                  fresh.store.factOfText(sp("!(=[c6aB,c6aA])")));
        ASSERT_EQ(genArena.cursor(), mark);
        ASSERT_EQ(Fixture::lookupOrComplementFact(fresh.store, sp("!(=[c6aA,c6aA])"), genArena), -1);
        ASSERT_EQ(Fixture::lookupOrComplementFact(fresh.store, sp("!(q[c6aX])"), genArena), -1);
        ASSERT_EQ(genArena.cursor(), mark);
    }
}
