/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// The join engine's rule store: its pools, owner chain and generations, the
// premise numbering of a join record, the rule data it keeps, and the
// records the install doors write beside the hash memories.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "join_mode_guard.hpp"
#include "prover_fixture.hpp"

#include "../inference/join_rules.hpp"
#include "../inference/join_firing.hpp"
#include "../infra/join_mode.hpp"

#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

    using gl::tests::JoinModeOn;

    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    // A one-premise atom over two variables.
    gl::JoinAtom twoVariableAtom(gl::NameId name) {
        gl::JoinAtom a{};
        a.nameId = name;
        a.arity = 2;
        a.variable[0] = 0;
        a.variable[1] = 1;
        return a;
    }

    // The rule data of a record, read through the blob view.
    std::vector<char> dataOf(const gl::JoinRuleStore& store, const gl::JoinRuleRecord& r) {
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        store.copyData(r, bytes.data());
        return bytes;
    }

    // Install one implication into the block's all-rules memory, with the
    // local and the new-local memory as further targets, as the local door
    // does.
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

} // namespace

// Pools, the owner chain, removals per pool, generations and the scope wipe
// of a bare store; a reset that leaves no record empties the columns.
TEST(join_rules, store_pools_owner_chain_and_generations) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    using S = gl::JoinRuleStore;

    const gl::JoinAtom premise = twoVariableAtom(5);
    const char blob[4] = { 'a', 'b', 'c', 'd' };
    const int32_t r0 = store.append(&premise, 1, 2, blob, 4, 11, 3,
                                    S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal, 11);
    const int32_t r1 = store.append(&premise, 1, 2, blob, 4, 22, 7, S::kPoolAll | S::kPoolMailed, 22);
    const int32_t r2 = store.append(&premise, 1, 2, blob, 4, 11, 3, S::kPoolLocal, 11);
    ASSERT_EQ(r0, 0);
    ASSERT_EQ(r2, 2);
    ASSERT_EQ(store.rules[r0].previousOfOwner, -1);
    ASSERT_EQ(store.rules[r2].previousOfOwner, r0);
    ASSERT_TRUE(store.inPool(store.rules[r0], S::kPoolNewLocal));
    ASSERT_TRUE(store.inPool(store.rules[r1], S::kPoolMailed));
    ASSERT_FALSE(store.inPool(store.rules[r1], S::kPoolLocal));

    gl::JoinAtom back{};
    store.copyPremises(store.rules[r1], &back);
    ASSERT_EQ(back.nameId, 5);
    ASSERT_EQ(back.variable[1], 1);
    ASSERT_TRUE(dataOf(store, store.rules[r2]) == std::vector<char>(blob, blob + 4));

    // A removal from one memory clears that memory's bit on its owner's
    // records only; an unknown owner has none.
    ASSERT_EQ(store.kill(11, S::kPoolAll), 1);
    ASSERT_FALSE(store.inPool(store.rules[r0], S::kPoolAll));
    ASSERT_TRUE(store.inPool(store.rules[r0], S::kPoolLocal));
    ASSERT_TRUE(store.inPool(store.rules[r1], S::kPoolAll));
    ASSERT_EQ(store.kill(11, S::kPoolLocal), 2);
    ASSERT_EQ(store.kill(99, S::kPoolAll), 0);

    // A new generation empties the new-local pool; a later install is in it.
    store.resetPool(S::kPoolNewLocal);
    ASSERT_FALSE(store.inPool(store.rules[r0], S::kPoolNewLocal));
    ASSERT_FALSE(store.alive(store.rules[r0]));
    const int32_t r3 = store.append(&premise, 1, 2, blob, 4, 33, 3, S::kPoolAll | S::kPoolNewLocal, 33);
    ASSERT_TRUE(store.inPool(store.rules[r3], S::kPoolNewLocal));

    // The mailed pool empties the same way; the record stays in all rules.
    store.resetPool(S::kPoolMailed);
    ASSERT_FALSE(store.inPool(store.rules[r1], S::kPoolMailed));
    ASSERT_TRUE(store.alive(store.rules[r1]));

    // A closed scope takes its records out of every pool.
    ASSERT_EQ(store.killScopes([](gl::NameId v) { return v == 7; }), 1);
    ASSERT_FALSE(store.alive(store.rules[r1]));
    ASSERT_TRUE(store.alive(store.rules[r3]));

    // Emptying the all-rules pool keeps a record the new-local pool holds.
    store.resetPool(S::kPoolAll);
    ASSERT_FALSE(store.inPool(store.rules[r3], S::kPoolAll));
    ASSERT_TRUE(store.alive(store.rules[r3]));
    ASSERT_EQ(store.rules.size(), 4);

    // Once no pool holds a record, emptying a pool empties the columns.
    store.resetPool(S::kPoolNewLocal);
    ASSERT_FALSE(store.alive(store.rules[r3]));
    store.resetPool(S::kPoolLocal);
    ASSERT_EQ(store.rules.size(), 0);
    ASSERT_EQ(store.atoms.size(), 0);
    ASSERT_EQ(store.data.size(), 0);
    ASSERT_EQ(store.lastOfOwner.count(), 0);
}

// The rules that own a copy, per pool: an append makes its rule owner own the
// copy in the record's pools (none for rule owner 0); the owners of a copy
// come back distinct and ascending; a release drops one rule in one pool and
// counts the others; membership changes (kill, scope wipe) keep ownership;
// emptying a pool ends its ownership, by bit or by generation.
TEST(join_rules, store_copy_rule_ownership_per_pool) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    using S = gl::JoinRuleStore;

    const gl::JoinAtom premise = twoVariableAtom(5);
    const char blob[2] = { 'r', 's' };
    const int64_t copy = gl::packRuleOwner(40, 3);
    const int64_t other = gl::packRuleOwner(41, 3);
    const int64_t ruleA = gl::packRuleOwner(7, 3);
    const int64_t ruleB = gl::packRuleOwner(5, 3);
    // Rule A installs the copy into the all, local and new-local pools (a
    // head and a marker record), rule B into the all-rules and the mailed
    // pool; rule A also installs another copy; a goal-driven record of the
    // copy lists no rule.
    const int32_t aHead = store.append(&premise, 1, 2, blob, 2, copy, 3,
        S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal, ruleA);
    const int32_t aMarker = store.append(&premise, 1, 2, blob, 2, copy, 3, S::kPoolAll, ruleA);
    const int32_t bHead = store.append(&premise, 1, 2, blob, 2, copy, 3,
        S::kPoolAll | S::kPoolMailed, ruleB);
    const int32_t aOther = store.append(&premise, 1, 2, blob, 2, other, 3, S::kPoolAll, ruleA);
    const int32_t none = store.append(&premise, 1, 2, blob, 2, copy, 3, S::kPoolLocal, 0);
    ASSERT_EQ(store.rules[aHead].ruleOwner, ruleA);
    ASSERT_EQ(store.rules[aHead].ownerPools, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
    ASSERT_EQ(store.rules[none].ownerPools, 0);
    ASSERT_TRUE(store.ownedIn(store.rules[aHead], S::kPoolNewLocal));
    ASSERT_FALSE(store.ownedIn(store.rules[aHead], S::kPoolMailed));
    ASSERT_TRUE(store.ownedIn(store.rules[bHead], S::kPoolMailed));
    ASSERT_FALSE(store.ownedIn(store.rules[none], S::kPoolLocal));
    ASSERT_TRUE(store.inPool(store.rules[none], S::kPoolLocal));

    // Distinct and ascending: rule B packs below rule A; rule A's two
    // records of the copy count once.
    int64_t run[4] = {};
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 2);
    ASSERT_EQ(run[0], ruleB);
    ASSERT_EQ(run[1], ruleA);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolLocal, run, 4), 1);
    ASSERT_EQ(run[0], ruleA);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolMailed, run, 4), 1);
    ASSERT_EQ(run[0], ruleB);
    ASSERT_EQ(store.copyRuleOwners(other, S::kPoolAll, run, 4), 1);
    // A copy without a record has no owner.
    ASSERT_EQ(store.copyRuleOwners(gl::packRuleOwner(99, 3), S::kPoolAll, run, 4), 0);

    // Releasing rule A in the all-rules pool clears that bit on both of its
    // records of the copy, leaves rule B, and touches neither another pool
    // nor another copy.
    ASSERT_EQ(store.releaseCopyOwner(copy, ruleA, S::kPoolAll), 1);
    ASSERT_FALSE(store.ownedIn(store.rules[aHead], S::kPoolAll));
    ASSERT_FALSE(store.ownedIn(store.rules[aMarker], S::kPoolAll));
    ASSERT_TRUE(store.ownedIn(store.rules[aHead], S::kPoolLocal));
    ASSERT_TRUE(store.ownedIn(store.rules[aOther], S::kPoolAll));
    ASSERT_TRUE(store.inPool(store.rules[aHead], S::kPoolAll));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 1);
    ASSERT_EQ(run[0], ruleB);
    // A rule that owns nothing more in the pool leaves the count unchanged.
    ASSERT_EQ(store.releaseCopyOwner(copy, ruleA, S::kPoolAll), 1);
    // The last owner's release leaves none; the copy then leaves the pool,
    // which keeps the other pools' ownership.
    ASSERT_EQ(store.releaseCopyOwner(copy, ruleB, S::kPoolAll), 0);
    ASSERT_EQ(store.kill(copy, S::kPoolAll), 3);
    ASSERT_TRUE(store.ownedIn(store.rules[bHead], S::kPoolMailed));
    ASSERT_TRUE(store.ownedIn(store.rules[aHead], S::kPoolLocal));

    // A scope wipe takes the records out of every pool and keeps their
    // ownership (rule A's marker record is in no pool any more).
    ASSERT_EQ(store.killScopes([](gl::NameId v) { return v == 3; }), 4);
    ASSERT_FALSE(store.alive(store.rules[aHead]));
    ASSERT_TRUE(store.ownedIn(store.rules[aHead], S::kPoolLocal));
    ASSERT_TRUE(store.ownedIn(store.rules[aHead], S::kPoolNewLocal));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolLocal, run, 4), 1);

    // A new generation ends the transient pools' ownership; a later record
    // in the new generation is owned.
    store.resetPool(S::kPoolNewLocal);
    store.resetPool(S::kPoolMailed);
    ASSERT_FALSE(store.ownedIn(store.rules[aHead], S::kPoolNewLocal));
    ASSERT_FALSE(store.ownedIn(store.rules[bHead], S::kPoolMailed));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolMailed, run, 4), 0);
    const int32_t bAgain = store.append(&premise, 1, 2, blob, 2, copy, 3,
        S::kPoolAll | S::kPoolMailed, ruleB);
    ASSERT_TRUE(store.ownedIn(store.rules[bAgain], S::kPoolMailed));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolMailed, run, 4), 1);
    ASSERT_EQ(run[0], ruleB);

    // Emptying the local pool clears its ownership bit on every record.
    store.resetPool(S::kPoolLocal);
    ASSERT_FALSE(store.ownedIn(store.rules[aHead], S::kPoolLocal));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolLocal, run, 4), 0);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 1);
    ASSERT_EQ(run[0], ruleB);
}

// An owner-only record carries one rule's ownership of a copy that has no
// head record: no atom, no rule data, no scope and no pool, the install's
// pools as its ownership bits and the current generation of the transient
// pools. It is never alive; the ownership readers, the release, kill, the
// scope wipe and the pool resets treat it as every record; a store whose
// other records left every pool, and whose ownership outside the mailed pool
// was released, empties its columns.
TEST(join_rules, owner_only_record_owns_its_copy_in_no_pool) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    using S = gl::JoinRuleStore;

    const gl::JoinAtom premise = twoVariableAtom(5);
    const char blob[2] = { 'r', 's' };
    const int64_t copy = gl::packRuleOwner(40, 3);
    const int64_t other = gl::packRuleOwner(41, 3);
    const int64_t ruleA = gl::packRuleOwner(7, 3);
    const int64_t ruleB = gl::packRuleOwner(5, 3);
    // Another copy with a head record; then a new generation of both
    // transient pools.
    const int32_t head = store.append(&premise, 1, 2, blob, 2, other, 3, S::kPoolAll | S::kPoolLocal, ruleA);
    store.resetPool(S::kPoolNewLocal);
    store.resetPool(S::kPoolMailed);
    const int32_t atomsBefore = store.atoms.size();
    const int32_t dataBefore = store.data.size();
    // Rule A owns the copy in the pools of a local install, rule B in the
    // pools of a mailed install.
    const int32_t a = store.appendOwnerOnly(copy, ruleA, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
    const int32_t b = store.appendOwnerOnly(copy, ruleB, S::kPoolAll | S::kPoolMailed);
    ASSERT_EQ(store.atoms.size(), atomsBefore);
    ASSERT_EQ(store.data.size(), dataBefore);
    const gl::JoinRuleRecord ra = store.rules[a];
    ASSERT_EQ(ra.owner, copy);
    ASSERT_EQ(ra.ruleOwner, ruleA);
    ASSERT_EQ(ra.premiseCount, 0);
    ASSERT_EQ(ra.variableCount, 0);
    ASSERT_EQ(ra.dataLength, 0);
    ASSERT_EQ(ra.validityId, 0);
    ASSERT_EQ(ra.pools, 0);
    ASSERT_EQ(ra.firstAtom, atomsBefore);
    ASSERT_EQ(ra.dataOffset, dataBefore);
    ASSERT_EQ(ra.ownerPools, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
    ASSERT_EQ(ra.generation, store.deltaGeneration);
    ASSERT_EQ(ra.previousOfOwner, -1);
    ASSERT_EQ(store.rules[b].ownerPools, S::kPoolAll | S::kPoolMailed);
    ASSERT_EQ(store.rules[b].generation, store.workingGeneration);
    ASSERT_EQ(store.rules[b].previousOfOwner, a);

    // In no pool: never alive.
    const int32_t pools[4] = { S::kPoolAll, S::kPoolLocal, S::kPoolNewLocal, S::kPoolMailed };
    for (const int32_t pool : pools) {
        ASSERT_FALSE(store.inPool(store.rules[a], pool));
        ASSERT_FALSE(store.inPool(store.rules[b], pool));
    }
    ASSERT_FALSE(store.alive(store.rules[a]));
    ASSERT_FALSE(store.alive(store.rules[b]));

    // Owned in the pools of its install, the transient pools in their
    // current generation; the owners of the copy come back ascending.
    ASSERT_TRUE(store.ownedIn(store.rules[a], S::kPoolNewLocal));
    ASSERT_FALSE(store.ownedIn(store.rules[a], S::kPoolMailed));
    ASSERT_TRUE(store.ownedIn(store.rules[b], S::kPoolMailed));
    ASSERT_FALSE(store.ownedIn(store.rules[b], S::kPoolLocal));
    int64_t run[4] = {};
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 2);
    ASSERT_EQ(run[0], ruleB);
    ASSERT_EQ(run[1], ruleA);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolLocal, run, 4), 1);
    ASSERT_EQ(run[0], ruleA);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolMailed, run, 4), 1);
    ASSERT_EQ(run[0], ruleB);

    // Membership changes find no bit on it: kill takes nothing, the scope
    // wipe takes the head record only, and the ownership stays.
    ASSERT_EQ(store.kill(copy, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal | S::kPoolMailed), 0);
    ASSERT_TRUE(store.alive(store.rules[head]));
    ASSERT_EQ(store.killScopes([](gl::NameId) { return true; }), 1);
    ASSERT_FALSE(store.alive(store.rules[head]));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 2);

    // The removal's reference count: the first rule's release leaves the
    // other owner, the last release leaves none.
    ASSERT_EQ(store.releaseCopyOwner(copy, ruleA, S::kPoolAll), 1);
    ASSERT_FALSE(store.ownedIn(store.rules[a], S::kPoolAll));
    ASSERT_TRUE(store.ownedIn(store.rules[a], S::kPoolLocal));
    ASSERT_EQ(store.releaseCopyOwner(copy, ruleB, S::kPoolAll), 0);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolAll, run, 4), 0);

    // A new generation ends the transient pools' ownership.
    store.resetPool(S::kPoolNewLocal);
    store.resetPool(S::kPoolMailed);
    ASSERT_FALSE(store.ownedIn(store.rules[a], S::kPoolNewLocal));
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolMailed, run, 4), 0);
    ASSERT_EQ(store.copyRuleOwners(copy, S::kPoolLocal, run, 4), 1);

    // The scope wipe kept the other copy's ownership in the pool of all
    // rules; its removal releases it, since emptying the columns may drop no
    // ownership outside the mailed pool (asserted in resetPool).
    ASSERT_EQ(store.releaseCopyOwner(other, ruleA, S::kPoolAll), 0);

    // No record is in a pool any more: emptying the local pool empties the
    // columns, the owner-only records with them.
    store.resetPool(S::kPoolLocal);
    ASSERT_EQ(store.rules.size(), 0);
    ASSERT_EQ(store.lastOfOwner.count(), 0);
}

// An owner-only record yields no premise core: the block's cores are the
// premise atoms of its other records.
TEST(join_rules, owner_only_record_adds_no_premise_core) {
    gl::Memory m;
    using S = gl::JoinRuleStore;
    const auto cores = [&]() {
        std::vector<int64_t> out;
        gl::forEachPremiseCore(m, [&](gl::NameId core, int32_t polarity) {
            out.push_back(gl::packInt32Pair(core, polarity));
        });
        return out;
    };
    m.joinRules.appendOwnerOnly(gl::packRuleOwner(40, 1), gl::packRuleOwner(7, 1),
        S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
    ASSERT_TRUE(cores().empty());
    const gl::JoinAtom premise = twoVariableAtom(5);
    const char blob[1] = { 'r' };
    m.joinRules.append(&premise, 1, 2, blob, 1, gl::packRuleOwner(41, 1), gl::NameMap::MAIN_ID,
        S::kPoolAll, gl::packRuleOwner(7, 1));
    m.joinRules.appendOwnerOnly(gl::packRuleOwner(42, 1), gl::packRuleOwner(8, 1),
        S::kPoolAll | S::kPoolMailed);
    const std::vector<int64_t> after = cores();
    ASSERT_EQ(after.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(after[0], gl::packInt32Pair(5, 0));
}

// The join atoms number the variables from 0 by first appearance (the head
// template's decimals minus one), name each variable, and keep the u_-free id
// of an unchangeable name.
TEST(join_rules, atoms_number_variables_like_the_head_template) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& body = ea.body;
    const char* texts[3] = { "(in3[x,u_c,y,z])", "(in2[z,x,u_c])", "!(in[y,w])" };
    gl::IntEncodedExpr premises[3];
    for (int32_t i = 0; i < 3; ++i)
        premises[i] = gl::encodeExpression(sp(texts[i]), sp("main"), body.nameMap);

    gl::JoinAtom atoms[3];
    gl::NameId variableNames[gl::ExecutionParameters::MAX_KEY_SLOTS];
    const int32_t variableCount = gl::joinAtomsFromEncoded(premises, 3, atoms, variableNames);

    ASSERT_EQ(variableCount, 4);
    // x, y, z, w are numbered 0..3 by first appearance; u_c is the fixed name c.
    const gl::NameId x = body.nameMap.lookup(sp("x")), y = body.nameMap.lookup(sp("y"));
    const gl::NameId z = body.nameMap.lookup(sp("z")), w = body.nameMap.lookup(sp("w"));
    ASSERT_EQ(variableNames[0], x);
    ASSERT_EQ(variableNames[1], y);
    ASSERT_EQ(variableNames[2], z);
    ASSERT_EQ(variableNames[3], w);
    const gl::NameId c = body.nameMap.lookup(sp("c"));
    const int32_t expected[3][4] = { { 0, -1, 1, 2 }, { 2, 0, -1, -1 }, { 1, 3, -1, -1 } };
    int32_t fixedSeen = 0;
    for (int32_t p = 0; p < 3; ++p) {
        ASSERT_EQ(atoms[p].nameId, premises[p].nameId);
        ASSERT_EQ(atoms[p].negation, premises[p].negation);
        ASSERT_EQ(atoms[p].arity, premises[p].arity);
        for (int32_t a = 0; a < atoms[p].arity; ++a) {
            ASSERT_EQ(atoms[p].variable[a], expected[p][a]);
            if (expected[p][a] == -1) {
                ASSERT_EQ(atoms[p].fixedId[a], c);
                ++fixedSeen;
            } else {
                ASSERT_EQ(variableNames[atoms[p].variable[a]], premises[p].argFullId[a]);
            }
        }
    }
    ASSERT_EQ(fixedSeen, 2);
    ASSERT_EQ(atoms[2].negation, 1);
    // x appears twice and is one variable.
    ASSERT_EQ(atoms[0].variable[0], atoms[1].variable[1]);
}

// appendJoinRule keeps the rule data as the hash engine's rule record blob
// and reclaims its scratch.
TEST(join_rules, append_join_rule_serializes_the_rule_data) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& body = ea.body;
    const gl::IntEncodedExpr premises[2] = {
        gl::encodeExpression(sp("(in2[a,b,u_k])"), sp("main"), body.nameMap),
        gl::encodeExpression(sp("(in[b,u_k])"), sp("main"), body.nameMap) };
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const gl::ArenaOffset before = gArena.cursor();
    const int32_t keyIds[2] = { 41, 42 };
    const int32_t remIds[1] = { 43 };
    const int levels[2] = { 0, 2 };
    const int32_t index = gl::appendJoinRule(store, premises, 2, 77, true, keyIds, 2, remIds, 1,
        78, 9, levels, 2, gl::RuleJustification::goalDemand, true, false, true, false, false,
        1234, gArena, gl::JoinRuleStore::kPoolLocal, 5678);
    ASSERT_EQ(gArena.cursor(), before);
    const gl::JoinRuleRecord& r = store.rules[index];
    ASSERT_EQ(r.owner, 1234);
    ASSERT_EQ(r.ruleOwner, 5678);
    ASSERT_EQ(r.ownerPools, gl::JoinRuleStore::kPoolLocal);
    ASSERT_EQ(r.premiseCount, 2);
    ASSERT_EQ(r.variableCount, 2);
    ASSERT_EQ(r.validityId, 9);
    ASSERT_EQ(r.pools, gl::JoinRuleStore::kPoolLocal);
    const std::vector<char> bytes = dataOf(store, r);
    const gl::LmvBlobView view(bytes.data(), static_cast<int32_t>(bytes.size()));
    ASSERT_EQ(view.valueId(), 77);
    ASSERT_EQ(view.originalImplicationId(), 78);
    ASSERT_EQ(view.validityId(), 9);
    ASSERT_TRUE(view.isMarker());
    ASSERT_TRUE(view.justification() == gl::RuleJustification::goalDemand);
    ASSERT_TRUE(view.productOfDisintegration());
    ASSERT_FALSE(view.disintegrationAllowed());
    ASSERT_TRUE(view.ordisOnly());
    ASSERT_EQ(view.levelCount(), 2);
    ASSERT_EQ(view.keyIdCount(), 2);
    ASSERT_EQ(view.keyIdAt(1), 42);
}

// A local install writes one head record per installed copy, in the three
// pools it writes. A removal from the pool of all rules clears that pool
// only; resetting the other two pools empties them.
TEST(join_rules, install_writes_one_record_per_copy_with_its_pools) {
    gl::tests::ProverFixture ea("Peano");
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    using S = gl::JoinRuleStore;
    const std::string rule = "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))";
    const int32_t before = m.joinRules.rules.size();
    installLocal(ea, rule);

    std::set<int32_t> joinCopies;
    std::set<int64_t> owners;
    const gl::NameId mainId = m.nameMap.lookup(sp("main"));
    const int64_t ruleOwner = gl::packRuleOwner(m.ruleInterner.lookup(gl::StrSpan(rule)), mainId);
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        // Every record of the install, head or marker, names the installed
        // rule as the owner of its copy in each of its pools.
        if (i >= before) {
            ASSERT_EQ(r.ruleOwner, ruleOwner);
            ASSERT_EQ(r.ownerPools, r.pools);
        }
        const std::vector<char> bytes = dataOf(m.joinRules, r);
        const gl::LmvBlobView view(bytes.data(), static_cast<int32_t>(bytes.size()));
        if (view.keyIdCount() != 0 || view.isMarker()) continue;
        ASSERT_EQ(r.pools, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
        ASSERT_EQ(r.validityId, mainId);
        ASSERT_EQ(r.owner, gl::packRuleOwner(view.originalImplicationId(), mainId));
        joinCopies.insert(view.originalImplicationId());
        ASSERT_TRUE(owners.insert(r.owner).second);
    }
    ASSERT_FALSE(joinCopies.empty());

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
    gl::LbArena sets(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &d);
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, gl::JoinRuleStore::kPoolAll,
        gl::StrSpan(rule), sp("main"), visited));
    gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
    int32_t localLeft = 0;
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        ASSERT_FALSE(m.joinRules.inPool(r, S::kPoolAll));
        if (m.joinRules.inPool(r, S::kPoolLocal)) ++localLeft;
        // The removal released the rule's ownership in the all-rules pool
        // only.
        if (i >= before) {
            ASSERT_FALSE(m.joinRules.ownedIn(r, S::kPoolAll));
            ASSERT_EQ(m.joinRules.ownedIn(r, S::kPoolLocal), (r.pools & S::kPoolLocal) != 0);
        }
    }
    ASSERT_TRUE(localLeft >= static_cast<int32_t>(joinCopies.size()));
    for (const int64_t copyOwner : owners) {
        int64_t run[4] = {};
        ASSERT_EQ(m.joinRules.copyRuleOwners(copyOwner, S::kPoolAll, run, 4), 0);
        ASSERT_EQ(m.joinRules.copyRuleOwners(copyOwner, S::kPoolLocal, run, 4), 1);
        ASSERT_EQ(run[0], ruleOwner);
    }

    m.joinRules.resetPool(S::kPoolNewLocal);
    for (int32_t i = 0; i < m.joinRules.rules.size(); ++i)
        ASSERT_FALSE(m.joinRules.inPool(m.joinRules.rules[i], S::kPoolNewLocal));
    m.joinRules.resetPool(S::kPoolLocal);
    ASSERT_EQ(m.joinRules.rules.size(), 0);
}

// A copy with more premises than an install key holds gets an owner-only
// record instead of a head record. With the key bound at 0 neither a copy
// nor a marker variant gets a record with premises, so two rules that
// multiply into one shared copy (heads that differ only in the order of the
// two variables the partition equates) own it through owner-only records
// alone: both own it in the three pools of a local install and neither in the
// mailed pool, no record of the installs is alive or adds a premise core, the
// presence check finds the first rule in the new local pool through its first
// copy, and the shared copy leaves the pool of all rules with its last rule,
// not its first.
TEST(join_rules, copy_above_the_key_bound_keeps_its_owners_on_owner_only_records) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.allow_multiplication = true;
    ea.parameters.sizeAllPermutationsAna = 0;
    gl::Memory& m = ea.body;
    using S = gl::JoinRuleStore;
    const std::string r1 = "(>[1,3,5](=[1,u_2])(>[](=[u_2,3])(in2[1,3,5])))";
    const std::string r2 = "(>[1,3,5](=[1,u_2])(>[](=[u_2,3])(in2[3,1,5])))";
    const std::string shared = "(>[1,5](=[1,u_2])(>[](=[u_2,1])(in2[1,1,5])))";
    const auto coreCount = [&]() {
        int32_t n = 0;
        gl::forEachPremiseCore(m, [&](gl::NameId, int32_t) { ++n; });
        return n;
    };
    const int32_t before = m.joinRules.rules.size();
    const int32_t coresBefore = coreCount();
    installLocal(ea, r1);
    installLocal(ea, r2);

    const gl::NameId mainId = m.nameMap.lookup(sp("main"));
    const int32_t sharedId = m.ruleInterner.lookup(gl::StrSpan(shared));
    ASSERT_TRUE(sharedId != 0);
    const int64_t sharedCopy = gl::packRuleOwner(sharedId, mainId);
    const int64_t owner1 = gl::packRuleOwner(m.ruleInterner.lookup(gl::StrSpan(r1)), mainId);
    const int64_t owner2 = gl::packRuleOwner(m.ruleInterner.lookup(gl::StrSpan(r2)), mainId);
    // Every record of the two installs is an owner-only record of a local
    // install, owned by one of the two rules.
    ASSERT_TRUE(m.joinRules.rules.size() > before);
    for (int32_t i = before; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        ASSERT_EQ(r.premiseCount, 0);
        ASSERT_EQ(r.pools, 0);
        ASSERT_FALSE(m.joinRules.alive(r));
        ASSERT_EQ(r.ownerPools, S::kPoolAll | S::kPoolLocal | S::kPoolNewLocal);
        ASSERT_TRUE(r.ruleOwner == owner1 || r.ruleOwner == owner2);
    }
    ASSERT_EQ(coreCount(), coresBefore);

    // Both rules own the shared copy in the three pools of the install.
    const int64_t lowOwner = owner1 < owner2 ? owner1 : owner2;
    const int64_t highOwner = owner1 < owner2 ? owner2 : owner1;
    int64_t run[4] = {};
    const int32_t localPools[3] = { S::kPoolAll, S::kPoolLocal, S::kPoolNewLocal };
    for (const int32_t pool : localPools) {
        ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, pool, run, 4), 2);
        ASSERT_EQ(run[0], lowOwner);
        ASSERT_EQ(run[1], highOwner);
    }
    ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, S::kPoolMailed, run, 4), 0);

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
    gl::LbArena sets(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &d);
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    // The presence check finds rule 1 in the new local pool: it owns its
    // first copy there through that copy's owner-only record.
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, S::kPoolNewLocal,
        gl::StrSpan(r1), sp("main"), visited, /*onlyIfPresent=*/true));
    gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
    ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, S::kPoolNewLocal, run, 4), 1);
    ASSERT_EQ(run[0], owner2);
    // Rule 1 leaves the pool of all rules: the shared copy stays with rule 2.
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, S::kPoolAll,
        gl::StrSpan(r1), sp("main"), visited));
    gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
    ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, S::kPoolAll, run, 4), 1);
    ASSERT_EQ(run[0], owner2);
    // Rule 2 leaves it too: no rule owns the shared copy there any more; the
    // local pool keeps both owners.
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, S::kPoolAll,
        gl::StrSpan(r2), sp("main"), visited));
    gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
    ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, S::kPoolAll, run, 4), 0);
    ASSERT_EQ(m.joinRules.copyRuleOwners(sharedCopy, S::kPoolLocal, run, 4), 2);
    // A new local pool emptied since the install no longer holds rule 2.
    m.joinRules.resetPool(S::kPoolNewLocal);
    ASSERT_FALSE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, S::kPoolNewLocal,
        gl::StrSpan(r2), sp("main"), visited, /*onlyIfPresent=*/true));
}

// A goal-demand variant is a marker record in each of the three pools it
// writes: one record per pool, each with that pool's bit only.
TEST(join_rules, marker_variants_write_one_record_per_memory) {
    gl::tests::ProverFixture ea("Peano");
    JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    const std::string p1 = "(in3[1,u_4,2,u_5])";
    const std::string p2 = "(in3[2,u_4,3,u_5])";
    const std::string p3 = "(in[1,u_1])";
    const std::string p4 = "(in[2,u_1])";
    const std::string op = "(in2[3,4,u_6])";
    const gl::StrSpan key[5] = { gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3),
                                 gl::StrSpan(p4), gl::StrSpan(op) };
    const char* identity = "(>[1,2,3](in3[1,u_4,2,u_5])(in2[3,marker,u_6]))";
    const int32_t before = m.joinRules.rules.size();
    ea.hashRuleInstaller.installGoalDemandVariant(m, key, 5, sp("4"), sp(identity), sp("main"));
    ASSERT_EQ(m.joinRules.rules.size() - before, 3);
    const int64_t owner = gl::packRuleOwner(m.ruleInterner.lookup(sp(identity)),
                                            m.nameMap.lookup(sp("main")));
    int32_t pools = 0;
    for (int32_t i = before; i < m.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord r = m.joinRules.rules[i];
        ASSERT_EQ(r.owner, owner);
        // The goal-driven implication lists no rule on its copy: no record
        // carries a rule owner or an ownership bit.
        ASSERT_EQ(r.ruleOwner, 0);
        ASSERT_EQ(r.ownerPools, 0);
        ASSERT_EQ(r.premiseCount, 4);
        ASSERT_EQ(r.variableCount, 3);
        ASSERT_TRUE(r.pools == gl::JoinRuleStore::kPoolAll || r.pools == gl::JoinRuleStore::kPoolLocal
            || r.pools == gl::JoinRuleStore::kPoolNewLocal);
        ASSERT_EQ(pools & r.pools, 0);
        pools |= r.pools;
        const std::vector<char> bytes = dataOf(m.joinRules, r);
        const gl::LmvBlobView view(bytes.data(), static_cast<int32_t>(bytes.size()));
        ASSERT_EQ(view.keyIdCount(), 4);
        ASSERT_TRUE(view.isMarker());
        ASSERT_TRUE(view.justification() == gl::RuleJustification::goalDemand);
    }
    ASSERT_EQ(pools, gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal
        | gl::JoinRuleStore::kPoolNewLocal);
}

// The join engine's process switch is off unless a batch turns it on, and
// follows every set.
TEST(join_rules, join_mode_switch_is_off_until_set) {
    ASSERT_FALSE(gl::join_mode::enabled());
    gl::join_mode::setEnabled(true);
    ASSERT_TRUE(gl::join_mode::enabled());
    gl::join_mode::setEnabled(false);
    ASSERT_FALSE(gl::join_mode::enabled());
}

// The install doors write join records in every batch: a local install fills
// the block's join rule store whether or not the batch is a join batch.
TEST(join_rules, install_doors_write_join_records_in_every_batch) {
    {
        gl::tests::ProverFixture ea("Peano");
        ASSERT_FALSE(gl::join_mode::enabled());
        installLocal(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
        ASSERT_TRUE(ea.body.joinRules.rules.size() > 0);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        JoinModeOn joinOn;
        installLocal(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
        ASSERT_TRUE(ea.body.joinRules.rules.size() > 0);
    }
}

// The parameter load sets the join's setting: a batch that is no incubator
// matches by the restricted join, its phases 1 and 3 a hash batch's; an
// incubator batch is a join batch with the incubators' setting. Every batch
// writes join rule records.
TEST(join_rules, the_parameter_load_gives_a_main_batch_the_restricted_join) {
    {
        gl::tests::ProverFixture prover(gl::tests::ProverFixture::AsLoaded{}, "Peano");
        ASSERT_TRUE(prover.parameters.inference_engine == gl::InferenceEngine::hash);
        ASSERT_TRUE(prover.parameters.join_distinct_binding);
        ASSERT_FALSE(prover.parameters.join_reflexivity);
        ASSERT_FALSE(prover.parameters.join_canonical_rows);
        ASSERT_TRUE(prover.parameters.join_request_limits);
        ASSERT_TRUE(prover.parameters.join_block_split);
        ASSERT_TRUE(prover.parameters.join_drop_known_heads == !prover.parameters.compressor_mode);
        ASSERT_FALSE(prover.parameters.join_skip_known_heads);
        ASSERT_FALSE(gl::join_mode::enabled());
    }
    {
        gl::tests::ProverFixture prover(gl::tests::ProverFixture::AsLoaded{}, "IncubatorGauss3");
        ASSERT_TRUE(prover.parameters.inference_engine == gl::InferenceEngine::join);
        ASSERT_FALSE(prover.parameters.join_distinct_binding);
        ASSERT_TRUE(prover.parameters.join_reflexivity);
        ASSERT_TRUE(prover.parameters.join_canonical_rows);
        ASSERT_FALSE(prover.parameters.join_request_limits);
        ASSERT_FALSE(prover.parameters.join_block_split);
        ASSERT_FALSE(prover.parameters.join_drop_known_heads);
        ASSERT_TRUE(gl::join_mode::enabled());
    }
    gl::join_mode::setEnabled(false);
    // A fixture of a batch that is no join batch matches by the restricted
    // join, but splits no block and drops no known head.
    gl::tests::ProverFixture ea("Peano");
    ASSERT_TRUE(ea.parameters.join_distinct_binding);
    ASSERT_FALSE(ea.parameters.join_reflexivity);
    ASSERT_FALSE(ea.parameters.join_block_split);
    ASSERT_FALSE(ea.parameters.join_drop_known_heads);
}

// The owner-only door asserts on a record that names no rule owner, owns its
// copy in no pool, names an unknown pool bit, or is both new local and
// mailed; the join's record reader asserts on an owner-only record; emptying
// a pool asserts when emptying the columns would drop an ownership outside
// the mailed pool (an owner-only record owned in the local pool, the pool of
// all rules emptied). Each
// invalid use is selected by GL_TEST_INVALID_OWNER_ONLY and driven by
// .scripts/tests/test_native_owner_only_records_and_store_classes.py; without
// it the test does nothing.
TEST(join_rules, owner_only_doors_assert_on_invalid_use) {
    const auto mode = gl::tests::testEnvironment("GL_TEST_INVALID_OWNER_ONLY");
    if (!mode) return;
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&g);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::JoinRuleStore store(&arena, &dirty);
    using S = gl::JoinRuleStore;
    const int64_t copy = gl::packRuleOwner(40, 1);
    const int64_t rule = gl::packRuleOwner(7, 1);
    if (*mode == "rule_owner") {
        store.appendOwnerOnly(copy, 0, S::kPoolAll);   // asserts
    } else if (*mode == "no_pool") {
        store.appendOwnerOnly(copy, rule, 0);   // asserts
    } else if (*mode == "unknown_pool") {
        store.appendOwnerOnly(copy, rule, S::kPoolAll | 16);   // asserts
    } else if (*mode == "new_local_and_mailed") {
        store.appendOwnerOnly(copy, rule, S::kPoolNewLocal | S::kPoolMailed);   // asserts
    } else if (*mode == "reset_drops_ownership") {
        store.appendOwnerOnly(copy, rule, S::kPoolAll | S::kPoolLocal);
        store.resetPool(S::kPoolAll);   // asserts: the local ownership would go
    } else {
        ASSERT_TRUE(*mode == "read");
        const int32_t index = store.appendOwnerOnly(copy, rule, S::kPoolAll);
        const gl::JoinRuleRecord record = store.rules[index];
        gl::Memory body;
        gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::JoinRuleView view;
        (void)gl::JoinFiring::readRule(store, record, body, nullptr, body.ruleInterner, genArena, view);   // asserts
    }
    ASSERT_TRUE(false);
}
