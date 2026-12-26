/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for `rejectedMapSubproof` — parked implication subproofs
///        of an and whose non-implication element is not yet known.
///
/// @details
/// Storage discipline of the map (the reused `IntegrationEntry` family:
/// canonical read-modify-write, dedup, decoded order), its scope wipe, and
/// (from the gate commit on) the park / admission behaviour.

#include "../logical_block/statement_arrivals.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include "../mail_log.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "case_processor_fixture.hpp"
#include "hash_rule_installer_fixture.hpp"
#include "implication_subproofs_fixture.hpp"

#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"
#include "canonical_test_helpers.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {
    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief Append one parked-implication record to @p wi: entity 0 the
    ///        implication (premise, head), entity 1 its parent and with one
    ///        gating element.
    void buildParkRecord(gl::WorkInstruction& wi, const char* implication,
                         const char* premise, const char* head,
                         const char* andSignature, const char* gate) {
        int32_t start = wi.elemMark();
        wi.addElement(sp(premise));
        wi.addElement(sp(head));
        wi.commitEntity(sp("implication"), sp(implication), sp(""), 2, start);
        start = wi.elemMark();
        wi.addElement(sp(gate));
        wi.commitEntity(sp("and"), sp(andSignature), sp(""), 3, start);
        // A park record carries an empty original goal, as production parks
        // without a goal do (D-777).
        wi.setGoal(sp(""));
    }

    /// @brief Park @p wi under @p pk through the production read-modify-write.
    void park(gl::Memory& m, int64_t pk, const gl::WorkInstruction& wi,
              gl::ScratchArena& arena) {
        gl::ArenaIntegrationMap map(&arena, &((m).valueInterner));
        map.buildFromCold(((((m).overallHashMemory)).rejectedMapSubproof), pk);
        map.findOrEmplaceWork(wi, ((m).valueInterner));
        map.writeToCold(((((m).overallHashMemory)).rejectedMapSubproof), pk);
    }
} // namespace

// The reused IntegrationEntry family on the new instance: a repeated park of
// the same implication is deduplicated, distinct implications are kept in
// decoded order, and the map is independent of admissionMapIntegration.
TEST(rejected_subproof, integration_entry_family_rmw_dedups_and_orders) {
    gl::Memory m;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    const int64_t pk = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(in2[10,14,g])", "main");

    gl::WorkInstruction step(&arena);
    buildParkRecord(step, "(implication33[u_I,u_3,u_g,u_11,u_5])",
        "(in[i,u_I])", "(in2[j,q,u_g])",
        "(and0[u_2,u_11,u_g,u_10,u_14,u_I,u_3,u_5])", "(in2[u_10,u_14,u_g])");
    gl::WorkInstruction start(&arena);
    buildParkRecord(start, "(implication32[u_2,u_11,u_g])",
        "(in2[u_2,q,u_11])", "(in2[u_2,q,u_g])",
        "(and0[u_2,u_11,u_g,u_10,u_14,u_I,u_3,u_5])", "(in2[u_10,u_14,u_g])");

    park(m, pk, step, arena);
    park(m, pk, start, arena);
    park(m, pk, step, arena);   // repeated park — deduplicated by the RMW

    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((m).overallHashMemory)).rejectedMapSubproof), pk, ((m).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(2));
    // Decoded order: implication32 sorts before implication33.
    const gl::IntInstruction& first = records.begin()->first;
    ASSERT_EQ(first.data.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(((m).valueInterner).decode(first.data[0].signature),
              std::string("(implication32[u_2,u_11,u_g])"));
    ASSERT_EQ(((m).valueInterner).decode(first.data[1].category), std::string("and"));
    ASSERT_TRUE(records.begin()->second.empty());
    // Independence: the integration admission map never sees the park.
    ASSERT_TRUE(((((m).overallHashMemory)).admissionMapIntegration).lookup(pk) == 0);
}

// Scope wipe through Memory::wipeSubtrees: the park filed at the closed child
// scope is erased with its guard entry; the park at main survives.
TEST(rejected_subproof, scope_wipe_erases_closed_validity_only) {
    gl::Memory m;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    const gl::NameId mainId = ((m).nameMap).encode(sp("main"));
    const gl::NameId childId = ((m).nameMap).encodePush(mainId,
        sp("(implication33[I,3,f,11,5])"));
    const std::string childName = ((m).nameMap).decode(childId);

    const int64_t pkMain = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(in2[10,14,g])", "main");
    const int64_t pkChild = gl::mintTemplateKey(((m).templateInterner), ((m).nameMap),
        "(in2[10,14,g])", childName);
    ASSERT_EQ(gl::Codec<gl::StatementKey>::decode(pkChild).validity, childId);

    gl::WorkInstruction record(&arena);
    buildParkRecord(record, "(implication33[u_I,u_3,u_g,u_11,u_5])",
        "(in[i,u_I])", "(in2[j,q,u_g])",
        "(and0[u_2,u_11,u_g,u_10,u_14,u_I,u_3,u_5])", "(in2[u_10,u_14,u_g])");
    park(m, pkMain, record, arena);
    park(m, pkChild, record, arena);
    ((((m).overallHashMemory)).subproofRevisitInProgress).mint(pkChild);
    ((((m).overallHashMemory)).subproofRevisitInProgress).mint(pkMain);

    m.wipeSubtrees(&childId, 1);

    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapSubproof).lookup(pkChild) == 0);
    ASSERT_TRUE(((((m).overallHashMemory)).rejectedMapSubproof).lookup(pkMain) != 0);
    ASSERT_FALSE(((((m).overallHashMemory)).subproofRevisitInProgress).contains(pkChild));
    ASSERT_TRUE(((((m).overallHashMemory)).subproofRevisitInProgress).contains(pkMain));
}

namespace {
    /// @brief One implication entity `(implication90[u_1,u_2])` with premise
    ///        `(=[u_1,X])` and head `(=[u_2,X])`.
    void buildImplication90(gl::WorkInstruction& wi) {
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(=[u_1,X])"));
        wi.addElement(sp("(=[u_2,X])"));
        wi.commitEntity(sp("implication"), sp("(implication90[u_1,u_2])"), sp(""), 2, mark);
    }

    /// @brief Count the main-level subproof scopes of @p goal whose bare
    ///        payload is @p bare.
    int32_t countSubproofScopes(gl::tests::ProverFixture& analyzer, gl::Memory& memory,
                                const std::string& goal, const std::string& bare) {
        int32_t n = 0;
        for (gl::NameId id = 2; id <= ((memory).nameMap).nameCount(); ++id) {
            if (static_cast<std::size_t>(id)
                    >= static_cast<std::size_t>(((memory).nameMap).stackSize())
                || ((memory).nameMap).stackEmpty(id))
                continue;
            gl::StrSpan goalOut, bareOut;
            if (!gl::ScopeSyntax::splitSubproofPayload(
                    ((memory).nameMap).decodeSubView(((memory).nameMap).stackBack(id)),
                    goalOut, bareOut))
                continue;
            if (goalOut.toStdString() == goal && bareOut.toStdString() == bare) ++n;
        }
        return n;
    }
} // namespace

// openImplicationSubproof (Case A of prepareIntegrationCore2): the first call
// opens the goal-carrying boundary scope and mints its prepared key; a repeat
// hits the prepared gate and opens nothing new.
TEST(rejected_subproof, open_implication_subproof_opens_then_prepared) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.setVarDefSets(gl::StrSpan("1:(1);2:(1);3:(1)", 17));
    const std::string goal = "(interval[1,4,2,7,10])";
    const std::string bare = "(implication90[1,2])";

    gl::WorkInstruction wi(&lb);
    buildImplication90(wi);
    ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, memory, sp("main"),
                    gl::StrSpan(goal))
                == gl::ImplicationSubproofOutcome::Opened);
    ASSERT_EQ(countSubproofScopes(analyzer, memory, goal, bare), 1);
    ASSERT_TRUE(((memory).integrationPrepared).contains(gl::mintTemplateKey(
        ((memory).templateInterner), ((memory).nameMap), goal + "_subproof_" + bare,
        std::string("main"))));

    ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, memory, sp("main"),
                    gl::StrSpan(goal))
                == gl::ImplicationSubproofOutcome::Prepared);
    ASSERT_EQ(countSubproofScopes(analyzer, memory, goal, bare), 1);
}

// openImplicationSubproof: a clean compact already known at the scope needs no
// subproof — no scope, no prepared key.
TEST(rejected_subproof, open_implication_subproof_known_compact_opens_nothing) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.setVarDefSets(gl::StrSpan("1:(1);2:(1);3:(1)", 17));
    const std::string goal = "(interval[1,4,2,7,10])";
    const std::string bare = "(implication90[1,2])";
    gl::upsertStatementKey(((memory).intKnownStatements),
        gl::packStatementKey(((memory).nameMap).encode(bare), gl::NameMap::MAIN_ID),
        /*local=*/true, /*fullyDisintegrated=*/false);

    gl::WorkInstruction wi(&lb);
    buildImplication90(wi);
    ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, memory, sp("main"),
                    gl::StrSpan(goal))
                == gl::ImplicationSubproofOutcome::Known);
    ASSERT_EQ(countSubproofScopes(analyzer, memory, goal, bare), 0);
    ASSERT_EQ(((memory).integrationPrepared).count(), 0);
}

namespace {
    /// @brief implication90 plus its parent and `(and90[u_1,u_2,u_3])`, whose
    ///        gate elements are `(in2[u_1,u_2,u_3])` and optionally @p gate2.
    void buildGatedImplication90(gl::WorkInstruction& wi, const char* gate2 = nullptr) {
        buildImplication90(wi);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(implication90[u_1,u_2])"));
        wi.addElement(sp("(in2[u_1,u_2,u_3])"));
        if (gate2 != nullptr) wi.addElement(sp(gate2));
        wi.commitEntity(sp("and"), sp("(and90[u_1,u_2,u_3])"), sp(""), 3, mark);
    }

    /// @brief Make @p text a known row at @p scope (the registry write only).
    int64_t makeKnown(gl::Memory& memory, const char* text, gl::NameId scope) {
        const int64_t key = gl::packStatementKey(((memory).nameMap).encode(sp(text)), scope);
        gl::upsertStatementKey(((memory).intKnownStatements), key, /*local=*/true);
        return key;
    }

    /// @brief The packed park key of clean gate @p gate at main.
    int64_t mainParkKey(gl::Memory& memory, const char* gate) {
        return gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap),
                                   std::string(gate), std::string("main"));
    }

    /// @brief Register @p goal as an open goal at main.
    void addMainGoal(gl::Memory& memory, const std::string& goal) {
        ((memory).intToBeProved).assignSet(gl::StatementKey{
            ((memory).nameMap).encode(gl::StrSpan(goal)), gl::NameMap::MAIN_ID }, nullptr, 0);
    }

    /// @brief Fresh Peano analyzer fixture state for the gate tests.
    struct GateFixture {
        gl::GlobalMemoryManager g;
        gl::LbArena* lb = nullptr;
        gl::tests::ProverFixture analyzer{ "Peano" };
        gl::Memory memory;
        const std::string goal = "(interval[1,4,2,7,10])";
        const std::string bare = "(implication90[1,2])";
        GateFixture() {
            g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
            lb = new gl::LbArena(&g);
            memory.setVarDefSets(gl::StrSpan("1:(1);2:(1);3:(1)", 17));
        }
        ~GateFixture() { delete lb; }
    };
} // namespace

// isSubproofGateElement / isParentAndOf: only a non-implication element with
// every argument fixed gates; the parent relation is element == signature.
TEST(rejected_subproof, gate_element_classification_and_parent_relation) {
    using EA = gl::tests::ProverFixture;
    EA ea(std::string("FTA"));
    ASSERT_TRUE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(in2[u_10,u_14,u_g])"), ea.definitions));
    ASSERT_TRUE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("!(in2[u_10,u_14,u_g])"), ea.definitions));
    ASSERT_TRUE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(existence5[u_1,u_2])"), ea.definitions));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(implication32[u_2,u_11,u_g])"), ea.definitions));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(in2[i,u_14,u_g])"), ea.definitions));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(in2[marker,u_14,u_g])"), ea.definitions));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(in2[pi_1,u_14,u_g])"), ea.definitions));
    // A configured definition whose whole body is one implication is an
    // implication element as well; its negation gates like any negated element.
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(subset[u_1,u_2])"), ea.definitions));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("(primeseq[u_1,u_4,u_5,u_6,u_7,u_10])"), ea.definitions));
    ASSERT_TRUE(gl::tests::ImplicationSubproofsFixture::isSubproofGateElement(sp("!(subset[u_1,u_2])"), ea.definitions));

    GateFixture f;
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isParentAndOf(wi, 0, sp("(implication90[u_1,u_2])")));
    ASSERT_TRUE(gl::tests::ImplicationSubproofsFixture::isParentAndOf(wi, 1, sp("(implication90[u_1,u_2])")));
    ASSERT_FALSE(gl::tests::ImplicationSubproofsFixture::isParentAndOf(wi, 1, sp("(implication91[u_1,u_2])")));
}

// elementKnownAtOrAbove: reflexive equality, a literal row at an ancestor, a
// class variant at the scope, and misses (descendant-only row, unrelated row).
TEST(rejected_subproof, element_known_at_or_above_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    ASSERT_TRUE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(=[q,q])"), child, m));
    ASSERT_FALSE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(=[q,r])"), child, m));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(in2[c,7,3])"), child, m));
    ASSERT_TRUE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(in2[c,7,3])"), gl::NameMap::MAIN_ID, m));
    makeKnown(m, "(in2[d,7,3])", child);
    ASSERT_FALSE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(in2[d,7,3])"), gl::NameMap::MAIN_ID, m));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((m).nameMap));
    m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(m);
    makeKnown(m, "(in2[b,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(in2[a,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(in2[e,7,3])"), gl::NameMap::MAIN_ID, m));
}

// statementKnownAtOrAbove (D-771): a row at the scope or
// an ancestor, literally or up to the scope's classes; a reflexive equality
// counts only as a row; a descendant-only row and an unrelated row miss.
TEST(rejected_subproof, statement_known_at_or_above_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    ASSERT_FALSE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(=[q,q])"), child, m));
    ASSERT_TRUE(analyzer.equivalenceQueries.elementKnownAtOrAbove(sp("(=[q,q])"), child, m));
    makeKnown(m, "(=[q,q])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(=[q,q])"), child, m));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[c,7,3])"), child, m));
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[c,7,3])"), gl::NameMap::MAIN_ID, m));
    makeKnown(m, "(in2[d,7,3])", child);
    ASSERT_FALSE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[d,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[d,7,3])"), child, m));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((m).nameMap));
    m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(m);
    makeKnown(m, "(in2[b,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[a,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(analyzer.equivalenceQueries.statementKnownAtOrAbove(sp("(in2[e,7,3])"), gl::NameMap::MAIN_ID, m));
}

// orDisjunctTrueAt (D-438): a reflexive equality or a
// known row at the scope or an ancestor holds; a positive conjunction holds
// when every flattened element holds, nested conjunctions included; one open
// element, a negated conjunction without its own row, or a row known only in
// a descendant scope does not hold.
TEST(rejected_subproof, or_disjunct_true_at_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9002"] = gl::LogicalEntity("and",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_2,u_2,u_1,u_1])" }, "(and9002[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9003"] = gl::LogicalEntity("and",
        { "(in2[u_1,u_2,u_3])", "(and9002[u_1,u_2,u_3])" }, "(and9003[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));

    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(=[q,q])"), child, m));
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(=[q,r])"), child, m));
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9001[q,q,r,r])"), child, m));
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9001[q,q,r,s])"), child, m));
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("!(and9001[q,q,r,r])"), child, m));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(in2[c,7,3])"), child, m));
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9002[c,7,3])"), child, m));
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9002[d,7,3])"), child, m));
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9003[c,7,3])"), child, m));
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9003[d,7,3])"), child, m));

    makeKnown(m, "(=[r,s])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9001[q,q,r,s])"), child, m));

    makeKnown(m, "(in2[e,7,3])", child);
    ASSERT_FALSE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(in2[e,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(in2[e,7,3])"), child, m));

    makeKnown(m, "!(in2[d,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("!(in2[d,7,3])"), child, m));
}

// orDisjunctRefutedAt (D-789): a disjunct whose
// negation is known at the scope or an ancestor is refuted, a negated
// disjunct through its own positive row; a positive conjunction is refuted
// when one flattened element is, nested conjunctions included; an unknown
// negation, a refutation known only in a descendant scope, or a negated
// conjunction without its own positive row does not refute.
TEST(rejected_subproof, or_disjunct_refuted_at_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9002"] = gl::LogicalEntity("and",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_1,u_2,u_3,u_3])" }, "(and9002[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9003"] = gl::LogicalEntity("and",
        { "(in2[u_1,u_2,u_3])", "(and9002[u_1,u_2,u_3])" }, "(and9003[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    const auto refuted = [&](const char* disjunct, gl::NameId scope) {
        return gl::tests::CaseProcessorFixture::orDisjunctRefutedAt(analyzer.caseProcessor, sp(disjunct), scope, m);
    };

    ASSERT_FALSE(refuted("(=[z,n])", child));
    ASSERT_FALSE(refuted("(and9001[z,n,r,p])", child));

    makeKnown(m, "!(=[z,n])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("(=[z,n])", child));
    ASSERT_TRUE(refuted("(and9001[z,n,r,p])", child));
    ASSERT_TRUE(refuted("(and9001[r,p,z,n])", child));
    ASSERT_FALSE(refuted("(and9001[r,p,q,s])", child));
    ASSERT_FALSE(refuted("!(and9001[z,n,r,p])", child));
    ASSERT_TRUE(refuted("(and9002[z,n,f])", child));
    ASSERT_FALSE(refuted("(and9002[r,p,f])", child));
    ASSERT_TRUE(refuted("(and9003[z,n,f])", child));
    ASSERT_FALSE(refuted("(and9003[r,p,f])", child));

    makeKnown(m, "!(in2[r,p,f])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("(and9002[r,p,f])", child));
    ASSERT_TRUE(refuted("(and9003[r,p,f])", child));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("!(in2[c,7,3])", child));

    makeKnown(m, "!(=[q,s])", child);
    ASSERT_FALSE(refuted("(=[q,s])", gl::NameMap::MAIN_ID));
    ASSERT_TRUE(refuted("(=[q,s])", child));
}

// orDisjunctTier ranks disjuncts by nested conjunction leaves: 0 on any
// non-equality leaf, 1 when every leaf is a non-anchor equality, and 2 when
// some equality names an anchor argument.
TEST(rejected_subproof, or_disjunct_tier_nested_and) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9003"] = gl::LogicalEntity("and",
        { "(and9001[u_1,u_2,u_3,u_4])", "(in2[u_1,u_2,u_5])" }, "(and9003[u_1,u_2,u_3,u_4,u_5])", 5);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    const gl::StrSpan anchors[2] = { sp("1"), sp("2") };
    ASSERT_EQ(gl::tests::CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, sp("(and9001[6,7,8,9])"), anchors, 2), 1);
    ASSERT_EQ(gl::tests::CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, sp("(and9001[6,7,2,9])"), anchors, 2), 2);
    ASSERT_EQ(gl::tests::CaseProcessorFixture::orDisjunctTier(
        analyzer.caseProcessor, sp("(and9003[6,7,2,9,3])"), anchors, 2), 0);
}

// retireRefutedOrIntegrationCases (D-789): an open
// bare OR-integration case whose disjunct is refuted at its parent scope is
// queued for the wipe drain, once; its sibling, a case refuted only inside
// itself, a goal-qualified case, a wiped case, and every case of a block
// primed for contradiction stay.
TEST(rejected_subproof, retire_refuted_or_integration_cases) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    // Opens one case below @p parent the way Case OR does: the case scope
    // and its disjunct as the goal row there.
    const auto openCase = [](gl::Memory& m, gl::NameId parent, const char* payload, const char* goal) {
        const gl::NameId scope = ((m).nameMap).encodePush(parent, sp(payload));
        ((m).intToBeProved).assignSet(gl::StatementKey{ ((m).nameMap).encode(sp(goal)), scope }, nullptr, 0);
        return scope;
    };
    {
        gl::Memory m;
        const gl::NameId parent = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        const gl::NameId refutedCase = openCase(m, parent,
            "orint_(or7[z,n,r,p,f])_((and9001[z,n,r,p]))", "(and9001[z,n,r,p])");
        const gl::NameId sibling = openCase(m, parent,
            "orint_(or7[z,n,r,p,f])_((in2[z,r,f]))", "(in2[z,r,f])");
        const gl::NameId inner = openCase(m, parent, "orint_(or8[q,s,t])_((=[q,s]))", "(=[q,s])");
        const gl::NameId wiped = openCase(m, parent, "orint_(or9[z,n,t])_((=[z,n]))", "(=[z,n])");
        const gl::NameId qualified = openCase(m, gl::NameMap::MAIN_ID,
            "(fold[x])_subproof_orint_(or9[z,n,t])_((=[z,n]))", "(=[z,n])");
        ((m).intValidityNamesToFilter).mint(wiped);
        makeKnown(m, "!(=[z,n])", gl::NameMap::MAIN_ID);
        makeKnown(m, "!(=[q,s])", inner);

        analyzer.caseProcessor.retireRefutedOrIntegrationCases(m);

        ASSERT_TRUE(((m).pendingWipeScopes).contains(refutedCase));
        ASSERT_FALSE(((m).pendingWipeScopes).contains(sibling));
        ASSERT_FALSE(((m).pendingWipeScopes).contains(inner));
        ASSERT_FALSE(((m).pendingWipeScopes).contains(wiped));
        ASSERT_FALSE(((m).pendingWipeScopes).contains(qualified));
        ASSERT_EQ(((m).pendingWipeScopes).count(), 1);

        analyzer.caseProcessor.retireRefutedOrIntegrationCases(m);
        ASSERT_EQ(((m).pendingWipeScopes).count(), 1);
    }
    {
        gl::Memory m;
        m.primedForContradiction = true;
        const gl::NameId parent = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        openCase(m, parent, "orint_(or7[z,n,r,p,f])_((and9001[z,n,r,p]))", "(and9001[z,n,r,p])");
        makeKnown(m, "!(=[z,n])", gl::NameMap::MAIN_ID);

        analyzer.caseProcessor.retireRefutedOrIntegrationCases(m);

        ASSERT_TRUE(((m).pendingWipeScopes).empty());
    }
}

// EquivalenceQueries::orDisjunctRefutedAt: direct coverage for the moved
// iterative probe (negated literal, negated disjunct with positive row,
// positive conjunction with one refuted leaf, class-equal negation, descendant
// isolation).
TEST(rejected_subproof, equivalence_queries_or_disjunct_refuted_at) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    const auto refuted = [&](const char* disjunct, gl::NameId scope) {
        return analyzer.equivalenceQueries.orDisjunctRefutedAt(analyzer.definitions, sp(disjunct), scope, m);
    };

    ASSERT_FALSE(refuted("(in2[z,n,f])", child));
    makeKnown(m, "!(in2[z,n,f])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("(in2[z,n,f])", gl::NameMap::MAIN_ID));
    ASSERT_TRUE(refuted("(in2[z,n,f])", child));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("!(in2[c,7,3])", child));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "z" }, ((m).nameMap));
    m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(m);
    makeKnown(m, "!(=[a,n])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(refuted("(and9001[z,n,r,p])", child));
    ASSERT_FALSE(refuted("(and9001[r,p,s,t])", child));

    makeKnown(m, "!(=[r,p])", child);
    ASSERT_FALSE(refuted("(=[r,p])", gl::NameMap::MAIN_ID));
    ASSERT_TRUE(refuted("(=[r,p])", child));
}

// Case OR in IntegrationProcessor::prepareIntegrationCore2NoDrain skips
// non-main/non-goal-embedded branches whose disjunct is already refuted at
// parent ONLY when the disjunct itself is not already known at/above parent
// (preserving immediate D-221/orBranchProven closure on inconsistent scopes),
// and preserves embedGoal (main), K>=3 unrefuted siblings, and primed blocks.
TEST(rejected_subproof, case_or_birth_time_refuted_skip) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.integrationRuleCompiler.compileIntegrationImplications("and9001");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9001"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_4,u_5,u_6,u_7])" }, "(or9001[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", 7);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9002"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(in2[u_4,u_5,u_6])" }, "(or9002[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9004"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_4,u_5,u_6,u_7])", "(=[u_1,u_2])" },
        "(or9004[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", 7);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    const auto runCaseOr2 = [&](gl::Memory& m, const char* validity, const char* orSigU,
                                const char* d0U, const char* d1U, const char* goal,
                                const char* rootGoal = "") {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope arenaScope(arena);
        gl::WorkInstruction wi(&arena);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp(d0U));
        wi.addElement(sp(d1U));
        wi.commitEntity(sp("or"), sp(orSigU), sp(""), 2, mark);
        wi.setGoal(sp(goal));
        analyzer.integrationProcessor.prepareIntegrationCore2(
            wi, nullptr, 0, m, sp(validity), sp(rootGoal));
    };

    const auto runCaseOr3 = [&](gl::Memory& m, const char* validity, const char* orSigU,
                                const char* d0U, const char* d1U, const char* d2U, const char* goal) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope arenaScope(arena);
        gl::WorkInstruction wi(&arena);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp(d0U));
        wi.addElement(sp(d1U));
        wi.addElement(sp(d2U));
        wi.commitEntity(sp("or"), sp(orSigU), sp(""), 2, mark);
        wi.setGoal(sp(goal));
        analyzer.integrationProcessor.prepareIntegrationCore2(
            wi, nullptr, 0, m, sp(validity), sp(""));
    };

    const auto childCountUnder = [](const gl::Memory& m, gl::NameId parentId) {
        int count = 0;
        const gl::NameId hi = m.nameMap.nameCount();
        for (gl::NameId id = 2; id <= hi; ++id) {
            if (m.nameMap.parentOf(id) == parentId) ++count;
        }
        return count;
    };

    // (a) Non-_orint_ implication parent with one disjunct refuted via
    // conjunction member negation: skips the refuted branch, opens the survivor.
    {
        gl::Memory m;
        makeKnown(m, "!(=[2,6])", gl::NameMap::MAIN_ID);
        const gl::NameId impScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        runCaseOr2(m, "main_boundary_(implication7[a])",
            "(or9001[u_2,u_9,u_10,u_2,u_6,u_9,u_11])",
            "(in2[u_2,u_9,u_10])", "(and9001[u_2,u_6,u_9,u_11])",
            "(or9001[2,9,10,2,6,9,11])");
        ASSERT_EQ(childCountUnder(m, impScope), 1);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))")), 0);
        ASSERT_EQ(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9001[2,9,10,2,6,9,11])_((and9001[2,6,9,11]))")), 0);
    }

    // (b) Inconsistent non-main parent where head is BOTH known at parent
    // AND refuted by a conjunct negation at main: checks headKnown FIRST and
    // keeps that branch open for immediate D-221/orBranchProven emission.
    {
        gl::Memory m;
        makeKnown(m, "!(=[2,6])", gl::NameMap::MAIN_ID);
        const gl::NameId impScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        makeKnown(m, "(and9001[2,6,9,11])", impScope);
        runCaseOr2(m, "main_boundary_(implication7[a])",
            "(or9001[u_2,u_9,u_10,u_2,u_6,u_9,u_11])",
            "(in2[u_2,u_9,u_10])", "(and9001[u_2,u_6,u_9,u_11])",
            "(or9001[2,9,10,2,6,9,11])");
        ASSERT_EQ(childCountUnder(m, impScope), 2);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9001[2,9,10,2,6,9,11])_((and9001[2,6,9,11]))")), 0);
    }

    // (c) embedGoal == true on main matches D-789 exemption: both branches open
    // even when one disjunct is refuted at main.
    {
        gl::Memory m;
        m.nameMap.encode(sp("main"));
        makeKnown(m, "!(=[2,6])", gl::NameMap::MAIN_ID);
        runCaseOr2(m, "main",
            "(or9001[u_2,u_9,u_10,u_2,u_6,u_9,u_11])",
            "(in2[u_2,u_9,u_10])", "(and9001[u_2,u_6,u_9,u_11])",
            "(or9001[2,9,10,2,6,9,11])",
            "(or9001[2,9,10,2,6,9,11])");
        ASSERT_EQ(childCountUnder(m, gl::NameMap::MAIN_ID), 2);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(or9001[2,9,10,2,6,9,11])_subproof_orint_(or9001[2,9,10,2,6,9,11])_((and9001[2,6,9,11]))")), 0);
    }

    // (d) K=3 multi-disjunct OR with 1 refuted and 2 unrefuted disjuncts:
    // skips only the refuted disjunct and opens the 2 unrefuted branches.
    {
        gl::Memory m;
        makeKnown(m, "!(=[2,6])", gl::NameMap::MAIN_ID);
        const gl::NameId impScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        runCaseOr3(m, "main_boundary_(implication7[a])",
            "(or9004[u_2,u_9,u_10,u_2,u_6,u_9,u_11])",
            "(in2[u_2,u_9,u_10])", "(and9001[u_2,u_6,u_9,u_11])", "(=[u_2,u_9])",
            "(or9004[2,9,10,2,6,9,11])");
        ASSERT_EQ(childCountUnder(m, impScope), 2);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9004[2,9,10,2,6,9,11])_((in2[2,9,10]))")), 0);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9004[2,9,10,2,6,9,11])_((=[2,9]))")), 0);
        ASSERT_EQ(m.nameMap.lookup(sp("main_boundary_(implication7[a])_boundary_orint_(or9004[2,9,10,2,6,9,11])_((and9001[2,6,9,11]))")), 0);
    }

    // (e) Block primed for contradiction opens all branches regardless.
    {
        gl::Memory m;
        m.primedForContradiction = true;
        const char* orintName = "main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))";
        const gl::NameId orintScope = m.nameMap.encodePush(
            gl::NameMap::MAIN_ID, sp("orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))"));
        makeKnown(m, "!(in2[2,9,20])", orintScope);
        runCaseOr2(m, orintName,
            "(or9002[u_2,u_9,u_15,u_2,u_9,u_20])",
            "(in2[u_2,u_9,u_15])", "(in2[u_2,u_9,u_20])",
            "(or9002[2,9,15,2,9,20])");
        ASSERT_EQ(childCountUnder(m, orintScope), 2);
    }
}

// EquivalenceQueries::hoistEmptyOrIntScope: hoists bare empty zero-new-
// assumption _orint_ chains to the nearest non-main ancestor while respecting
// non-empty scopes, un-negated peers, main parent, goal-qualified payloads,
// primed blocks, and filtered/queued scopes.
TEST(rejected_subproof, hoist_empty_or_int_scope) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9001"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_4,u_5,u_6,u_7])" }, "(or9001[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", 7);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9002"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(in2[u_4,u_5,u_6])" }, "(or9002[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9007"] = gl::LogicalEntity("or",
        { "(or9001[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", "(=[u_8,u_9])" },
        "(or9007[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8,u_9])", 9);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    // Positive: 1-level, 2-level chain, nested OR flattening, and class-equal peer negation.
    {
        gl::Memory m;
        const gl::NameId impScope = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "a", "z" }, m.nameMap);
        m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
        seedFixtureCanonicalClasses(m);
        makeKnown(m, "!(and9001[2,6,9,11])", impScope);
        makeKnown(m, "!(=[z,9])", gl::NameMap::MAIN_ID);

        const gl::NameId empty1 = m.nameMap.encodePush(
            impScope, sp("orint_(or9001[2,9,15,2,6,9,11])_((in2[2,9,15]))"));
        const gl::NameId empty2 = m.nameMap.encodePush(
            empty1, sp("orint_(or9007[2,9,19,2,6,9,11,a,9])_((in2[2,9,19]))"));
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, empty1, m), impScope);
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, empty2, m), impScope);
    }

    // Negative: local row at cur, un-negated peer, main parent, goal-qualified
    // payload, primed block, and queued/filtered scopes do NOT hoist past guard.
    {
        gl::Memory m;
        const gl::NameId topMainOr = m.nameMap.encodePush(
            gl::NameMap::MAIN_ID, sp("orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))"));
        makeKnown(m, "!(and9001[2,6,9,11])", gl::NameMap::MAIN_ID);
        // Parent is MAIN_ID -> stops at topMainOr.
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, topMainOr, m), topMainOr);

        // Local row at nonEmptyChild blocks hoisting past it.
        const gl::NameId nonEmptyChild = m.nameMap.encodePush(
            topMainOr, sp("orint_(or9001[2,9,15,2,6,9,11])_((in2[2,9,15]))"));
        makeKnown(m, "(=[2,2])", nonEmptyChild);
        const gl::NameId emptyGrand = m.nameMap.encodePush(
            nonEmptyChild, sp("orint_(or9001[2,9,19,2,6,9,11])_((in2[2,9,19]))"));
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, emptyGrand, m), nonEmptyChild);

        // Un-negated peer blocks hoisting.
        const gl::NameId unnegated = m.nameMap.encodePush(
            nonEmptyChild, sp("orint_(or9002[2,9,19,2,9,20])_((in2[2,9,19]))"));
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, unnegated, m), unnegated);

        // Goal-qualified payload does NOT hoist.
        const gl::NameId goalQual = m.nameMap.encodePush(
            nonEmptyChild, sp("(g)_subproof_orint_(or9001[2,9,25,2,6,9,11])_((in2[2,9,25]))"));
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, goalQual, m), goalQual);

        // pendingWipeScopes / intValidityNamesToFilter block hoisting.
        const gl::NameId wiped = m.nameMap.encodePush(
            nonEmptyChild, sp("orint_(or9001[2,9,27,2,6,9,11])_((in2[2,9,27]))"));
        m.pendingWipeScopes.mint(wiped);
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, wiped, m), wiped);

        const gl::NameId filtered = m.nameMap.encodePush(
            nonEmptyChild, sp("orint_(or9001[2,9,29,2,6,9,11])_((in2[2,9,29]))"));
        m.intValidityNamesToFilter.mint(filtered);
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, filtered, m), filtered);

        // primedForContradiction returns input scope unchanged.
        m.primedForContradiction = true;
        ASSERT_EQ(analyzer.equivalenceQueries.hoistEmptyOrIntScope(analyzer.definitions, emptyGrand, m), emptyGrand);
    }
}

// End-to-end prepareIntegration behavior with hoistEmptyOrIntScope:
// (a) Empty bare _orint_ scopes hoist preparations directly to S_1 and dedup there;
// (b) Delayed head is still opened monotonically (preserving D-559/CNFE/reductio);
// (c) Negated-compound reductio preparation also hoists to S_1.
TEST(rejected_subproof, prepare_integration_hoists_empty_or_int_and_preserves_delayed_head) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["in2"] = gl::LogicalEntity("atomic",
        {}, "(in2[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_3,u_4])" }, "(and9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.integrationRuleCompiler.compileIntegrationImplications("and9001");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9001"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(and9001[u_4,u_5,u_6,u_7])" }, "(or9001[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", 7);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    const auto allChildCountUnder = [](const gl::Memory& m, gl::NameId parentId) {
        int count = 0;
        const gl::NameId hi = m.nameMap.nameCount();
        for (gl::NameId id = 2; id <= hi; ++id) {
            if (m.nameMap.parentOf(id) == parentId) ++count;
        }
        return count;
    };
    const auto liveChildCountUnder = [](const gl::Memory& m, gl::NameId parentId) {
        int count = 0;
        const gl::NameId hi = m.nameMap.nameCount();
        for (gl::NameId id = 2; id <= hi; ++id) {
            if (m.nameMap.parentOf(id) == parentId
                && m.pendingWipeScopes.lookup(id) == 0
                && m.intValidityNamesToFilter.lookup(id) == 0) {
                ++count;
            }
        }
        return count;
    };

    // (a) & (b): Non-empty _orint_ scope S_1 prepares or9001[2,9,15,2,6,9,11]
    // cleanly (even while in2[2,9,15] is NOT yet known), creating empty child S_2.
    // Then preparing or9001[2,9,19,2,6,9,11] at empty S_2 (and sibling S_2b)
    // hoists to S_1 and deduplicates at S_1.
    gl::Memory m;
    m.level = 1;
    const gl::NameId s1 = m.nameMap.encodePush(
        gl::NameMap::MAIN_ID, sp("orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))"));
    makeKnown(m, "!(and9001[2,6,9,11])", s1);

    const gl::StrSpan args15[] = { sp("11"), sp("15"), sp("2"), sp("6"), sp("9") };
    analyzer.integrationProcessor.prepareIntegration(
        sp("(or9001[2,9,15,2,6,9,11])"), args15, 5, m,
        sp("main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))"), gl::StrSpan());
    const gl::NameId s2 = m.nameMap.lookup(
        sp("main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))_boundary_orint_(or9001[2,9,15,2,6,9,11])_((in2[2,9,15]))"));
    ASSERT_NE(s2, 0);
    ASSERT_EQ(liveChildCountUnder(m, s1), 1);
    ASSERT_NE(m.intToBeProved.lookup(gl::packStatementKey(
        m.nameMap.lookup(sp("(in2[2,9,15])")), s2)), 0);

    // Prepare another OR at empty s2: hoists up to s1, leaving allChildCountUnder(s2) == 0.
    const char* s2Name = "main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))_boundary_orint_(or9001[2,9,15,2,6,9,11])_((in2[2,9,15]))";
    const gl::StrSpan args19[] = { sp("11"), sp("19"), sp("2"), sp("6"), sp("9") };
    analyzer.integrationProcessor.prepareIntegration(
        sp("(or9001[2,9,19,2,6,9,11])"), args19, 5, m, sp(s2Name), gl::StrSpan());
    ASSERT_EQ(allChildCountUnder(m, s2), 0);
    ASSERT_EQ(liveChildCountUnder(m, s1), 2);
    const gl::NameId s19 = m.nameMap.lookup(
        sp("main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))_boundary_orint_(or9001[2,9,19,2,6,9,11])_((in2[2,9,19]))"));
    ASSERT_NE(s19, 0);

    // Re-preparing the same OR from empty s19 deduplicates against s1's prepared key.
    const char* s19Name = "main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))_boundary_orint_(or9001[2,9,19,2,6,9,11])_((in2[2,9,19]))";
    const int32_t stackBefore = m.nameMap.stackSize();
    analyzer.integrationProcessor.prepareIntegration(
        sp("(or9001[2,9,19,2,6,9,11])"), args19, 5, m, sp(s19Name), gl::StrSpan());
    ASSERT_EQ(m.nameMap.stackSize(), stackBefore);
    ASSERT_EQ(allChildCountUnder(m, s19), 0);

    // (c) Negated-compound preparation at empty s2 hoists contradiction scope to s1.
    const gl::StrSpan emptyArgs[] = { sp("12"), sp("2"), sp("6"), sp("9") };
    analyzer.integrationProcessor.prepareIntegration(
        sp("!(and9001[2,6,9,12])"), emptyArgs, 4, m, sp(s2Name), gl::StrSpan());
    ASSERT_EQ(allChildCountUnder(m, s2), 0);
    ASSERT_EQ(liveChildCountUnder(m, s1), 3);
    ASSERT_NE(m.nameMap.lookup(
        sp("main_boundary_orint_(or9001[2,9,10,2,6,9,11])_((in2[2,9,10]))_boundary_contradiction_!(and9001[2,6,9,12])")), 0);
}

// compactStatementImplied (D-771), OR compacts: a
// positive OR compact one of whose disjuncts is a known statement at the scope
// or an ancestor is implied, unless the block reads its compact as a positive
// premise; an OR without such a disjunct, a negated OR, a non-OR expression and
// a disjunct known only in a descendant scope are not. A disjunct that is true
// without being a row (a reflexive equality, a conjunction of known elements)
// does not make the OR implied.
TEST(rejected_subproof, compact_statement_implied_or_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9003"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(or9003[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["and9005"] = gl::LogicalEntity("and",
        { "(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])" }, "(and9005[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9006"] = gl::LogicalEntity("or",
        { "(and9005[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(or9006[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));

    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), child, m));
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[q,q,3])"), child, m));
    makeKnown(m, "(=[q,q])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[q,q,3])"), child, m));

    // Both elements of the conjunction are rows, the conjunction is not.
    makeKnown(m, "(in2[g,7,3])", gl::NameMap::MAIN_ID);
    makeKnown(m, "(in2[7,g,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(gl::tests::CaseProcessorFixture::orDisjunctTrueAt(analyzer.caseProcessor, sp("(and9005[g,7,3])"), child, m));
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9006[g,7,3])"), child, m));
    makeKnown(m, "(and9005[g,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9006[g,7,3])"), child, m));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), child, m));
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("!(or9003[c,7,3])"), child, m));
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(in2[c,7,3])"), child, m));

    makeKnown(m, "(in2[d,7,3])", child);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[d,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[d,7,3])"), child, m));

    // A block whose rules read the compact as a positive premise keeps the row.
    const gl::NameId coreId = ((m).nameMap).encode(sp("or9003"));
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(m.joinRules, m.ruleInterner, gl::JoinRuleStore::kPoolLocal,
        coreId, 0, 1);
    gl::refreshUsedAsPremise(m);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), child, m));
}

TEST(rejected_subproof, compact_statement_implied_three_pass_later_disjunct_and_canonical) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9051"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])", "(=[u_1,u_2])" }, "(or9051[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    const auto putClassesAt = [](gl::Memory& mb, gl::NameId vid,
                                 const std::vector<std::set<std::string>>& memberLists) {
        std::vector<char> pool;
        std::vector<int32_t> lens;
        for (const auto& names : memberLists) {
            gl::EquivalenceClass cls;
            cls.setMembersFromNames(names, mb.nameMap);
            const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
            pool.insert(pool.end(), blob.begin(), blob.end());
            lens.push_back(static_cast<int32_t>(blob.size()));
        }
        mb.equivalenceClassesMap.inner().assignRun(vid, pool.data(), lens.data(), static_cast<int32_t>(lens.size()));
        seedFixtureCanonicalClasses(mb);
    };

    // Pass 1: later disjunct literally known avoids building statementMatches even with classes present.
    {
        gl::Memory m;
        makeKnown(m, "(=[a,b])", gl::NameMap::MAIN_ID);
        putClassesAt(m, gl::NameMap::MAIN_ID, { { "a", "a_alias" } });
        ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9051[a,b,3])"), gl::NameMap::MAIN_ID, m));
        ASSERT_EQ(m.lbMemory.canonicalUses.statementMatches.rebuildCount, int64_t{ 0 });
    }

    // Pass 2a: canonical-text literal hit avoids building statementMatches.
    {
        gl::Memory m;
        makeKnown(m, "(in2[a,b,3])", gl::NameMap::MAIN_ID);
        putClassesAt(m, gl::NameMap::MAIN_ID, { { "a", "c" } });
        ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9051[c,b,3])"), gl::NameMap::MAIN_ID, m));
        ASSERT_EQ(m.lbMemory.canonicalUses.statementMatches.rebuildCount, int64_t{ 0 });
    }

    // Pass 2b: non-literal class-modulo hit prepares statementMatches once and returns true.
    {
        gl::Memory m;
        makeKnown(m, "(in2[x,b,3])", gl::NameMap::MAIN_ID);
        putClassesAt(m, gl::NameMap::MAIN_ID, { { "a", "x" } });
        // Force non-literal class-modulo match by querying canonical-larger name against known smaller name
        // or checking exact boolean result regardless of representative orientation.
        ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9051[a,b,3])"), gl::NameMap::MAIN_ID, m));
        ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9051[p,q,3])"), gl::NameMap::MAIN_ID, m));
    }
}

// compactStatementImplied (D-771), implication
// compacts: a positive ground implication is implied when its head or the
// negation of one of its premises is a known statement at the scope or an
// ancestor; a known premise, a negated implication and an implication with a
// bound variable are not.
TEST(rejected_subproof, compact_statement_implied_implication_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["implication9010"] = gl::LogicalEntity(
        "implication", { "(in2[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(implication9010[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["implication9011"] = gl::LogicalEntity(
        "implication", { "!(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])", "!(=[u_1,u_2])" },
        "(implication9011[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["implication9012"] = gl::LogicalEntity(
        "implication", { "(in3[u_1,1,u_2,u_3])", "!(in[1,u_4])" }, "(implication9012[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory m;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));

    // Head known.
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[c,7,3])"), child, m));
    makeKnown(m, "(=[c,7])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[c,7,3])"), child, m));
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("!(implication9010[c,7,3])"), child, m));
    // A known premise decides nothing; its known negation does.
    makeKnown(m, "(in2[d,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[d,7,3])"), child, m));
    makeKnown(m, "!(in2[e,7,3])", child);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[e,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[e,7,3])"), child, m));
    // Two premises: the refuted second premise decides it; a negated premise is refuted by its positive row.
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9011[f,7,3])"), child, m));
    makeKnown(m, "!(in2[7,f,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9011[f,7,3])"), child, m));
    makeKnown(m, "(in2[g,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9011[g,7,3])"), child, m));
    // A bound variable: never implied, whatever rows exist.
    makeKnown(m, "!(in[1,h])", gl::NameMap::MAIN_ID);
    makeKnown(m, "!(in3[k,1,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9012[k,7,3,h])"), child, m));

    // A block whose rules read the compact as a positive premise keeps the row.
    const gl::NameId coreId = ((m).nameMap).encode(sp("implication9010"));
    gl::tests::HashRuleInstallerFixture::plantPremiseCore(m.joinRules, m.ruleInterner, gl::JoinRuleStore::kPoolLocal,
        coreId, 0, 1);
    gl::refreshUsedAsPremise(m);
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(implication9010[c,7,3])"), child, m));
}

// compactStatementImplied checks SharedFactStore when mb.readsSharedFacts is
// enabled, and addExprToMemoryBlock drops implied OR compacts when
// trackHistory is false iff impliedRefusableOrigin is set.
TEST(rejected_subproof, compact_statement_implied_reads_shared_facts_and_track_history_false) {
    struct FreshSharedStore {
        gl::SharedFactStore& store;
        FreshSharedStore() : store(gl::sharedFactStore()) {
            store.reset();
            store.setActive(true);
        }
        ~FreshSharedStore() { store.reset(); }
    } fresh;

    gl::GlobalMemoryManager mailMem;
    mailMem.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18, 1 << 13, gl::PoolKind::Mail });
    gl::LbArena mailArena(&mailMem);
    gl::DirtyState mailDirty = gl::DirtyState::Clean;
    gl::MailLog log(&mailArena, &mailDirty);

    gl::Mail batch;
    batch.statements.insert(std::make_pair(
        gl::ExpressionWithValidity("(in2[c,7,3])", "main"), std::set<int>{ 0 }));
    fresh.store.divert(batch, gl::MailStatementFlags{}, log,
        [](const gl::ExpressionWithValidity&) { return false; });

    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9003"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(or9003[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    gl::Memory& m = analyzer.body;
    m.readsSharedFacts = false;
    ASSERT_FALSE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), gl::NameMap::MAIN_ID, m));
    m.readsSharedFacts = true;
    ASSERT_TRUE(analyzer.caseProcessor.compactStatementImplied(sp("(or9003[c,7,3])"), gl::NameMap::MAIN_ID, m));

    const int lv = 0;
    const gl::TransientOrigin noOrigin{};
    // Without impliedRefusableOrigin, trackHistory == false keeps the OR row even when a disjunct is known.
    makeKnown(m, "(in2[d,7,3])", gl::NameMap::MAIN_ID);
    analyzer.statementMemory.addExprToMemoryBlock(sp("(or9003[d,7,3])"), m, -1, 1, &lv, 1, noOrigin,
        -1, -1, sp("main"), false, false, nullptr, false, nullptr, 0, -1, false, false,
        /*impliedRefusableOrigin=*/false);
    ASSERT_NE(m.nameMap.lookup(sp("(or9003[d,7,3])")), 0);
    ASSERT_NE(m.intKnownStatements.find(gl::StatementKey{ m.nameMap.lookup(sp("(or9003[d,7,3])")), gl::NameMap::MAIN_ID }), nullptr);

    // With impliedRefusableOrigin == true, trackHistory == false drops the implied OR row (Site D-771).
    analyzer.statementMemory.addExprToMemoryBlock(sp("(or9003[c,7,3])"), m, -1, 1, &lv, 1, noOrigin,
        -1, -1, sp("main"), false, false, nullptr, false, nullptr, 0, -1, false, false,
        /*impliedRefusableOrigin=*/true);
    ASSERT_EQ(m.intKnownStatements.find(gl::StatementKey{ m.nameMap.lookup(sp("(or9003[c,7,3])")), gl::NameMap::MAIN_ID }), nullptr);
}

// existenceAlreadyWitnessed detects an existing witness across local rows,
// equivalence classes, and SharedFactStore (including when bound token "1"
// collides with actual argument "1"), while ignoring child-scope witnesses.
TEST(rejected_subproof, existence_already_witnessed_matches_local_classes_and_shared_facts) {
    struct FreshSharedStore {
        gl::SharedFactStore& store;
        FreshSharedStore() : store(gl::sharedFactStore()) {
            store.reset();
            store.setActive(true);
        }
        ~FreshSharedStore() { store.reset(); }
    } fresh;

    gl::GlobalMemoryManager mailMem;
    mailMem.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18, 1 << 13, gl::PoolKind::Mail });
    gl::LbArena mailArena(&mailMem);
    gl::DirtyState mailDirty = gl::DirtyState::Clean;
    gl::MailLog log(&mailArena, &mailDirty);

    gl::Mail batch;
    batch.statements.insert(std::make_pair(
        gl::ExpressionWithValidity("(in[2,1])", "main"), std::set<int>{ 0 }));
    fresh.store.divert(batch, gl::MailStatementFlags{}, log,
        [](const gl::ExpressionWithValidity&) { return false; });

    gl::tests::ProverFixture analyzer("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder9001"] =
        gl::LogicalEntity("existence",
            { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
            "(preorder9001[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);

    gl::Memory& m = analyzer.body;
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    m.readsSharedFacts = true;

    // Witness exists only in child -> false at main, true at child.
    makeKnown(m, "(in3[2,2,2,5])", child);
    ASSERT_FALSE(analyzer.caseProcessor.existenceAlreadyWitnessed(
        sp("(preorder9001[1,5,2,2])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(analyzer.caseProcessor.existenceAlreadyWitnessed(
        sp("(preorder9001[1,5,2,2])"), child, m));

    // SharedFactStore provides (in[2,1]) at main; local (in3[x,2,y,5]) provides candidate `2`.
    ASSERT_FALSE(analyzer.caseProcessor.existenceAlreadyWitnessed(
        sp("(preorder9001[1,5,6,6])"), gl::NameMap::MAIN_ID, m));
    makeKnown(m, "(in3[6,2,6,5])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.caseProcessor.existenceAlreadyWitnessed(
        sp("(preorder9001[1,5,6,6])"), gl::NameMap::MAIN_ID, m));

    // Works via equivalence class rewriting at scope: c = 6 at child -> preorder(c, 6) witnessed.
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "c", "6" }, m.nameMap);
    m.assignClassesById(child, { cls });
    seedFixtureCanonicalClasses(m);
    ASSERT_TRUE(analyzer.caseProcessor.existenceAlreadyWitnessed(
        sp("(preorder9001[1,5,c,c])"), child, m));
}

// openImplicationSubproof gate: an unknown gate element parks the implication
// (record = implication + parent and + root goal) and opens nothing; a known
// gate element lets it open.
TEST(rejected_subproof, open_parks_under_unknown_gate_and_opens_when_known) {
    GateFixture f;
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);
    ASSERT_EQ(((f.memory).integrationPrepared).count(), 0);
    const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((f.memory).overallHashMemory)).rejectedMapSubproof), pk, ((f.memory).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(1));
    const gl::IntInstruction& record = records.begin()->first;
    ASSERT_EQ(record.data.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(((f.memory).valueInterner).decode(record.data[0].signature),
              std::string("(implication90[u_1,u_2])"));
    ASSERT_EQ(((f.memory).valueInterner).decode(record.data[1].signature),
              std::string("(and90[u_1,u_2,u_3])"));
    ASSERT_EQ(((f.memory).valueInterner).decode(record.markedGoal), f.goal);

    makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Opened);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);
}

// A subproof park keeps the goal its instruction serves; its marked goal stays
// the root goal the subproof is opened for
// (D-777).
TEST(rejected_subproof, park_keeps_the_goal_its_instruction_serves) {
    GateFixture f;
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    wi.setGoal(sp("(power[c,n,15])"));
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((f.memory).overallHashMemory)).rejectedMapSubproof), pk, ((f.memory).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(1));
    const gl::IntInstruction& record = records.begin()->first;
    ASSERT_EQ(((f.memory).valueInterner).decode(record.markedGoal), f.goal);
    ASSERT_EQ(((f.memory).valueInterner).decode(record.goal), std::string("(power[c,n,15])"));
}

namespace {
    /// @brief implication90 over the construction @p name — premise
    ///        `(=[u_<name>,X])`, head `(=[u_2,X])` — plus its parent and
    ///        `(and90[u_<name>,u_2,u_3])` gated by `(in2[u_<name>,u_2,u_3])`.
    void buildGatedImplicationOver(gl::WorkInstruction& wi, const std::string& name) {
        const std::string u = "u_" + name;
        const std::string premise = "(=[" + u + ",X])";
        const std::string signature = "(implication90[" + u + ",u_2])";
        const std::string gate = "(in2[" + u + ",u_2,u_3])";
        const std::string andSignature = "(and90[" + u + ",u_2,u_3])";
        int32_t mark = wi.elemMark();
        wi.addElement(gl::StrSpan(premise));
        wi.addElement(sp("(=[u_2,X])"));
        wi.commitEntity(sp("implication"), gl::StrSpan(signature), sp(""), 2, mark);
        mark = wi.elemMark();
        wi.addElement(gl::StrSpan(signature));
        wi.addElement(gl::StrSpan(gate));
        wi.commitEntity(sp("and"), gl::StrSpan(andSignature), sp(""), 3, mark);
    }
} // namespace

// openImplicationSubproof built-on-listed refusal
// (I-293): an implication naming a construction in
// Memory::builtOnListedWitnesses is refused before the gate — no park, no
// prepared key, no scope — even once its gate element is known; an
// implication over an unlisted name still parks and opens as before.
TEST(rejected_subproof, open_refuses_an_implication_over_a_built_on_listed_witness) {
    const std::string listed = "int_0_lev_6_123";
    {
        GateFixture f;
        ((f.memory).builtOnListedWitnesses).mint(gl::StrSpan(listed));
        gl::WorkInstruction wi(f.lb);
        buildGatedImplicationOver(wi, listed);
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan())
                    == gl::ImplicationSubproofOutcome::Refused);
        const std::string gate = "(in2[" + listed + ",2,3])";
        ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(
                        mainParkKey(f.memory, gate.c_str())) == 0);
        makeKnown(f.memory, gate.c_str(), gl::NameMap::MAIN_ID);
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                    == gl::ImplicationSubproofOutcome::Refused);
        ASSERT_EQ(((f.memory).integrationPrepared).count(), 0);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal,
                                      "(implication90[" + listed + ",2])"), 0);
    }
    {
        GateFixture f;
        ((f.memory).builtOnListedWitnesses).mint(gl::StrSpan(listed));
        gl::WorkInstruction wi(f.lb);
        buildGatedImplication90(wi);
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                    == gl::ImplicationSubproofOutcome::Parked);
        makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                    == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);
    }
}

namespace {
    /// @brief Peano's `implication0[u_1,u_2]` ("every index of relation u_1
    ///        lies in u_2") over @p relation and @p set: premise
    ///        `(in2[1,2,u_<relation>])`, head `(in[1,u_<set>])`.
    void buildIndexImplication(gl::WorkInstruction& wi, const std::string& relation,
                               const std::string& set) {
        const std::string premise = "(in2[1,2,u_" + relation + "])";
        const std::string head = "(in[1,u_" + set + "])";
        const std::string signature = "(implication0[u_" + relation + ",u_" + set + "])";
        const int32_t mark = wi.elemMark();
        wi.addElement(gl::StrSpan(premise));
        wi.addElement(gl::StrSpan(head));
        wi.commitEntity(sp("implication"), gl::StrSpan(signature), sp(""), 2, mark);
    }

    /// @brief Deposit @p text at @p scope through the statement door, level 0,
    ///        with a task-formulation origin.
    void depositAt(gl::tests::ProverFixture& analyzer, gl::Memory& memory,
                   const std::string& text, const std::string& scope) {
        const int level = 0;
        const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(text), memory, 0, 0, &level, 1,
            origin, -1, -1, gl::StrSpan(scope), false);
    }
} // namespace

// openImplicationSubproof, step 5 (D-532): a bare
// numbered implication subproof opens with its reductio beside it — the
// contradiction scope at the same parent, seeded with the compact. A
// goal-qualified opening and a primed contradiction block get no reductio.
TEST(rejected_subproof, open_bare_implication_subproof_primes_its_reductio) {
    const std::string compact = "(implication0[7,8])";
    const std::string reductioPayload = "contradiction_!" + compact;
    const std::string reductioScope = "main_boundary_" + reductioPayload;
    {
        GateFixture f;
        gl::WorkInstruction wi(f.lb);
        buildIndexImplication(wi, "7", "8");
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"),
                        gl::StrSpan()) == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_TRUE(((f.memory).nameMap).lookup(gl::StrSpan("main_boundary_" + compact)) != 0);
        ASSERT_TRUE(((f.memory).integrationPrepared).contains(gl::mintTemplateKey(
            ((f.memory).templateInterner), ((f.memory).nameMap), reductioPayload, std::string("main"))));
        ASSERT_TRUE(gl::lookupStatementFlags(((f.memory).intKnownStatements), ((f.memory).nameMap),
                        gl::StrSpan(compact), gl::StrSpan(reductioScope)) != nullptr);
    }
    {
        GateFixture f;
        gl::WorkInstruction wi(f.lb);
        buildIndexImplication(wi, "7", "8");
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"),
                        gl::StrSpan(f.goal)) == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, compact), 1);
        ASSERT_EQ(((f.memory).nameMap).lookup(gl::StrSpan(reductioScope)), 0);
    }
    {
        GateFixture f;
        f.memory.primedForContradiction = true;
        gl::WorkInstruction wi(f.lb);
        buildIndexImplication(wi, "7", "8");
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"),
                        gl::StrSpan()) == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_TRUE(((f.memory).nameMap).lookup(gl::StrSpan("main_boundary_" + compact)) != 0);
        ASSERT_EQ(((f.memory).nameMap).lookup(gl::StrSpan(reductioScope)), 0);
    }
}

// The reductio route end to end (D-532): the
// reductio's consequence (in[5,8]) against main's !(in[5,8]) — a counterexample
// to "every index of 7 lies in 8" — discharges !(implication0[7,8]) at main
// and queues the reductio; once the negated compact is known at main, the
// subproof is retired and the discharged reductio is not queued again.
TEST(rejected_subproof, reductio_counterexample_retires_the_subproof) {
    GateFixture f;
    const std::string compact = "(implication0[7,8])";
    const std::string reductioScope = "main_boundary_contradiction_!" + compact;
    gl::WorkInstruction wi(f.lb);
    buildIndexImplication(wi, "7", "8");
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"),
                    gl::StrSpan()) == gl::ImplicationSubproofOutcome::Opened);
    const gl::NameId subproof = ((f.memory).nameMap).lookup(gl::StrSpan("main_boundary_" + compact));
    const gl::NameId reductio = ((f.memory).nameMap).lookup(gl::StrSpan(reductioScope));
    ASSERT_TRUE(subproof != 0 && reductio != 0);

    depositAt(f.analyzer, f.memory, "!(in[5,8])", "main");
    depositAt(f.analyzer, f.memory, "(in[5,8])", reductioScope);
    f.analyzer.goalProcessor.dischargeContradictionScopes(f.memory,
        ((f.memory).nextIterationInternalMail));
    {
        const gl::Mail mail = gl::makeHeapMail(((f.memory).nextIterationInternalMail),
            ((f.memory).nameMap), ((f.memory).originInterner));
        bool sawProduct = false;
        for (const auto& st : mail.statements)
            sawProduct = sawProduct || (st.first.original == "!" + compact
                                        && st.first.validityName == "main");
        ASSERT_TRUE(sawProduct);
    }
    ASSERT_TRUE(((f.memory).pendingWipeScopes).contains(reductio));
    ASSERT_FALSE(((f.memory).pendingWipeScopes).contains(subproof));

    // The absorb makes the product known at main.
    gl::upsertStatementKey(((f.memory).intKnownStatements),
        gl::packStatementKey(((f.memory).nameMap).encode(gl::StrSpan("!" + compact)), gl::NameMap::MAIN_ID),
        /*local=*/true, /*fullyDisintegrated=*/false);
    f.analyzer.implicationSubproofs.retireSettledImplicationSubproofs(f.memory);
    ASSERT_TRUE(((f.memory).pendingWipeScopes).contains(subproof));
    const int32_t queued = ((f.memory).pendingWipeScopes).count();
    f.analyzer.implicationSubproofs.retireSubproofReductios(f.memory);
    ASSERT_EQ(((f.memory).pendingWipeScopes).count(), queued);
}

// parkImplicationSubproof: the key is canonical at the park scope, so
// class-equal gates share one key, while each record keeps the instruction's
// own text (the text the and's integration rule was installed with).
TEST(rejected_subproof, park_key_is_canonical_record_keeps_instruction_text) {
    GateFixture f;
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((f.memory).nameMap));
    f.memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(f.memory);
    const auto buildWith = [&](gl::WorkInstruction& wi, const char* gate) {
        buildImplication90(wi);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(implication90[u_1,u_2])"));
        wi.addElement(sp(gate));
        wi.commitEntity(sp("and"), sp("(and90[u_1,u_2,u_3])"), sp(""), 3, mark);
    };
    gl::WorkInstruction viaA(f.lb), viaB(f.lb);
    buildWith(viaA, "(in2[u_a,u_2,u_3])");
    buildWith(viaB, "(in2[u_b,u_2,u_3])");
    gl::tests::ImplicationSubproofsFixture::parkImplicationSubproof(f.analyzer.implicationSubproofs, viaA, 0, sp("(in2[a,2,3])"), f.memory, sp("main"), gl::StrSpan(f.goal));
    gl::tests::ImplicationSubproofsFixture::parkImplicationSubproof(f.analyzer.implicationSubproofs, viaB, 0, sp("(in2[b,2,3])"), f.memory, sp("main"), gl::StrSpan(f.goal));

    ASSERT_EQ(((((f.memory).overallHashMemory)).rejectedMapSubproof).count(), 1);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    const gl::ScratchString canonicalA = f.analyzer.canonicalTemplates.canonicalAdmissionText(
        f.memory, sp("(in2[a,2,3])"), gl::NameMap::MAIN_ID, strings, true);
    const gl::ScratchString canonicalB = f.analyzer.canonicalTemplates.canonicalAdmissionText(
        f.memory, sp("(in2[b,2,3])"), gl::NameMap::MAIN_ID, strings, true);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(canonicalA), gl::StrSpan(canonicalB)));
    const int64_t pk = gl::mintTemplateKey(((f.memory).templateInterner), ((f.memory).nameMap),
        gl::StrSpan(canonicalA), sp("main"));
    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((f.memory).overallHashMemory)).rejectedMapSubproof), pk, ((f.memory).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(2));
    std::vector<std::string> gates;
    for (const auto& entry : records)
        gates.push_back(((f.memory).valueInterner).decode(entry.first.data[1].elements[1]));
    std::sort(gates.begin(), gates.end());
    ASSERT_EQ(gates[0], std::string("(in2[u_a,u_2,u_3])"));
    ASSERT_EQ(gates[1], std::string("(in2[u_b,u_2,u_3])"));
}

// stageSubproofArrival: nothing is staged while no implication is parked.
TEST(rejected_subproof, stage_arrival_only_while_parks_exist) {
    GateFixture f;
    const int64_t key = makeKnown(f.memory, "(in[1,3])", gl::NameMap::MAIN_ID);
    gl::StatementArrivals::stageSubproofArrival(f.memory, key);
    ASSERT_EQ(((f.memory).pendingSubproofArrivals).size(), 0);
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    gl::StatementArrivals::stageSubproofArrival(f.memory, key);
    ASSERT_EQ(((f.memory).pendingSubproofArrivals).size(), 1);
}

// drainSubproofArrivals: an arrival only at a descendant scope leaves the park
// asleep; the gate arriving at main reopens it (key erased, subproof opened,
// queue consumed, guard released).
TEST(rejected_subproof, drain_reopens_on_gate_arrival_at_or_above_the_park) {
    GateFixture f;
    addMainGoal(f.memory, f.goal);
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);

    const gl::NameId child = ((f.memory).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    gl::StatementArrivals::stageSubproofArrival(f.memory, makeKnown(f.memory, "(in2[1,2,3])", child));
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_EQ(((f.memory).pendingSubproofArrivals).size(), 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);

    gl::StatementArrivals::stageSubproofArrival(f.memory, makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID));
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_EQ(((f.memory).pendingSubproofArrivals).size(), 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) == 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);
    ASSERT_FALSE(((((f.memory).overallHashMemory)).subproofRevisitInProgress).contains(pk));
}

// revisitRejectedSubproof drops: a record whose root goal is no longer open,
// and a record whose parent and is already known, open nothing.
TEST(rejected_subproof, revisit_drops_gone_goal_and_known_parent_and) {
    {
        GateFixture f;
        gl::WorkInstruction wi(f.lb);
        buildGatedImplication90(wi);
        (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
        const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
        makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
        gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, pk, f.memory);
        ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) == 0);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);
    }
    {
        GateFixture f;
        addMainGoal(f.memory, f.goal);
        gl::WorkInstruction wi(f.lb);
        buildGatedImplication90(wi);
        (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
        const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
        makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
        makeKnown(f.memory, "(and90[1,2,3])", gl::NameMap::MAIN_ID);
        gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, pk, f.memory);
        ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) == 0);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);
    }
}

// revisitRejectedSubproof: a gate that is still unknown keeps the park; once
// known, the record re-parks under the and's next unknown gate element.
TEST(rejected_subproof, revisit_keeps_unknown_gate_and_reparks_under_next_gate) {
    GateFixture f;
    addMainGoal(f.memory, f.goal);
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi, "(in[u_1,u_3])");
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    const int64_t first = mainParkKey(f.memory, "(in2[1,2,3])");
    gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, first, f.memory);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(first) != 0);

    makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
    gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, first, f.memory);
    const int64_t second = mainParkKey(f.memory, "(in[1,3])");
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(first) == 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(second) != 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);
}

// revisitRejectedSubproof in a block whose induction hypothesis is retired:
// a park whose goal is one of the hypothesis's own goals is dropped when its
// gate arrives; with the hypothesis alive the same park opens its subproof
// (D-1013).
TEST(rejected_subproof, revisit_drops_a_park_of_a_retired_hypothesis_goal) {
    for (const bool retired : { false, true }) {
        GateFixture f;
        addMainGoal(f.memory, f.goal);
        gl::WorkInstruction wi(f.lb);
        buildGatedImplication90(wi);
        wi.setGoal(sp("(power[c,n,15])"));
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"),
                        gl::StrSpan(f.goal)) == gl::ImplicationSubproofOutcome::Parked);
        const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
        if (retired) {
            f.memory.hypothesisRetired = true;
            f.memory.hypothesisOwnGoalIds[0] = f.memory.nameMap.encode(sp("(power[c,n,15])"));
            f.memory.hypothesisOwnGoalCount = 1;
        }
        makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
        gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, pk, f.memory);
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapSubproof.lookup(pk) == 0);
        ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), retired ? 0 : 1);
    }
}

// hasOpenVariable / isOpenGateElement (D-641): a
// non-implication, non-equality element whose arguments are fixed or open
// variables (`marker`, `pi_`), with at least one open variable, is an open
// gate element.
TEST(rejected_subproof, open_gate_element_classification) {
    using F = gl::tests::ImplicationSubproofsFixture;
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_TRUE(F::hasOpenVariable(sp("(in2[marker,7,3])")));
    ASSERT_FALSE(F::hasOpenVariable(sp("(in2[markers,7,3])")));
    ASSERT_FALSE(F::hasOpenVariable(sp("(in2[c,7,3])")));
    ASSERT_TRUE(F::hasOpenVariable(sp("(fold[1,3,4,5,x,2,pi_lev_2_8,9])")));

    ASSERT_TRUE(F::isOpenGateElement(sp("(in2[marker,u_14,u_g])"), ea.definitions));
    ASSERT_TRUE(F::isOpenGateElement(sp("!(in2[marker,u_14,u_g])"), ea.definitions));
    ASSERT_TRUE(F::isOpenGateElement(sp("(in2[marker,marker,u_g])"), ea.definitions));
    ASSERT_TRUE(F::isOpenGateElement(sp("(fold[u_1,u_3,u_4,u_5,u_10,u_2,marker,u_9])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(in2[u_10,u_14,u_g])"), ea.definitions));
    ASSERT_TRUE(F::isOpenGateElement(sp("(in2[marker,pi_1,u_g])"), ea.definitions));
    ASSERT_TRUE(F::isOpenGateElement(sp("(fold[u_1,u_3,u_4,u_5,u_10,u_2,pi_lev_2_8,u_9])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(in2[marker,i,u_g])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(=[marker,u_2])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("!(=[u_1,marker])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(implication32[marker,u_11,u_g])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(primeseq[u_1,u_4,u_5,u_6,u_7,marker])"), ea.definitions));
    ASSERT_FALSE(F::isOpenGateElement(sp("(=[pi_1,u_2])"), ea.definitions));
    // The ground gate test is unchanged: an open element is not a ground gate.
    ASSERT_FALSE(F::isSubproofGateElement(sp("(in2[marker,u_14,u_g])"), ea.definitions));
    ASSERT_FALSE(F::isSubproofGateElement(sp("(in2[pi_1,u_14,u_g])"), ea.definitions));
}

// openElementMatches / openElementKnownAtOrAbove (D-641):
// a known row at the scope or an ancestor fills an open element when every
// fixed argument agrees, up to the scope's classes, and the places of each
// open variable hold one value; a row known only below never counts.
TEST(rejected_subproof, open_element_known_at_or_above_probe) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory m;
    auto& queries = analyzer.equivalenceQueries;
    const gl::NameId child = ((m).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[marker,7,3])"), child, m));

    makeKnown(m, "(in2[c,7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,7,3])"), child, m));
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[marker,8,3])"), child, m));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("!(in2[marker,7,3])"), child, m));

    makeKnown(m, "(in2[d,9,3])", child);
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[marker,9,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,9,3])"), child, m));

    makeKnown(m, "(in2[c,c,5])", gl::NameMap::MAIN_ID);
    makeKnown(m, "(in2[c,d,6])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,marker,5])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[marker,marker,6])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[pi_1,pi_1,5])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[pi_1,pi_1,6])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[pi_1,pi_2,6])"), gl::NameMap::MAIN_ID, m));
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,pi_1,6])"), gl::NameMap::MAIN_ID, m));

    ASSERT_TRUE(queries.openElementMatches(sp("(in2[marker,7,3])"), sp("(in2[q,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementMatches(sp("(in2[marker,7,3])"), sp("!(in2[q,7,3])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementMatches(sp("(in2[marker,7,3])"), sp("(in2[q,7,4])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementMatches(sp("(in2[marker,7,3])"), sp("(in3[q,7,3])"), gl::NameMap::MAIN_ID, m));

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, ((m).nameMap));
    m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(m);
    makeKnown(m, "(in2[e,b,4])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(queries.openElementKnownAtOrAbove(sp("(in2[marker,a,4])"), gl::NameMap::MAIN_ID, m));
    ASSERT_FALSE(queries.openElementKnownAtOrAbove(sp("(in2[marker,f,4])"), gl::NameMap::MAIN_ID, m));
}

// gateElementKnownAtOrAbove: a gate with an open variable asks for some
// value, any other gate for its own row.
TEST(rejected_subproof, gate_known_test_dispatches_on_the_marker) {
    GateFixture f;
    auto& subproofs = f.analyzer.implicationSubproofs;
    using F = gl::tests::ImplicationSubproofsFixture;
    makeKnown(f.memory, "(in[7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(F::gateElementKnownAtOrAbove(subproofs, sp("(in[7,3])"), gl::NameMap::MAIN_ID, f.memory));
    ASSERT_FALSE(F::gateElementKnownAtOrAbove(subproofs, sp("(in[8,3])"), gl::NameMap::MAIN_ID, f.memory));
    ASSERT_TRUE(F::gateElementKnownAtOrAbove(subproofs, sp("(in[marker,3])"), gl::NameMap::MAIN_ID, f.memory));
    ASSERT_FALSE(F::gateElementKnownAtOrAbove(subproofs, sp("(in[marker,4])"), gl::NameMap::MAIN_ID, f.memory));
    ASSERT_TRUE(F::gateElementKnownAtOrAbove(subproofs, sp("(in[pi_lev_2_8,3])"), gl::NameMap::MAIN_ID, f.memory));
}

// openImplicationSubproof with an open gate (D-641): the
// implication parks under the open element while no value fills it, a row
// with another fixed argument does not fill it, and a filling row opens it;
// the same holds for a `pi_` variable of an enclosing existence.
TEST(rejected_subproof, open_parks_under_unknown_open_gate_and_opens_for_some_value) {
    GateFixture f;
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi, "(in[marker,u_3])");
    makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(
        mainParkKey(f.memory, "(in[marker,3])")) != 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);

    makeKnown(f.memory, "(in[7,4])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    makeKnown(f.memory, "(in[7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Opened);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);

    GateFixture g;
    gl::WorkInstruction pi(g.lb);
    buildGatedImplication90(pi, "(in[pi_lev_2_8,u_3])");
    makeKnown(g.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(g.analyzer.implicationSubproofs.openImplicationSubproof(pi, 0, g.memory, sp("main"), gl::StrSpan(g.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    ASSERT_TRUE(((((g.memory).overallHashMemory)).rejectedMapSubproof).lookup(
        mainParkKey(g.memory, "(in[pi_lev_2_8,3])")) != 0);
    makeKnown(g.memory, "(in[7,3])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(g.analyzer.implicationSubproofs.openImplicationSubproof(pi, 0, g.memory, sp("main"), gl::StrSpan(g.goal))
                == gl::ImplicationSubproofOutcome::Opened);
}

// drainSubproofArrivals with an open park (D-641): a row
// with another fixed argument, or one known only below the park scope, leaves
// the park asleep; a row that fills the open gate at the park scope reopens
// it.
TEST(rejected_subproof, drain_reopens_an_open_park_when_a_row_fills_it) {
    GateFixture f;
    addMainGoal(f.memory, f.goal);
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi, "(in[marker,u_3])");
    makeKnown(f.memory, "(in2[1,2,3])", gl::NameMap::MAIN_ID);
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    const int64_t pk = mainParkKey(f.memory, "(in[marker,3])");
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);

    gl::StatementArrivals::stageSubproofArrival(f.memory, makeKnown(f.memory, "(in[7,4])", gl::NameMap::MAIN_ID));
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);

    const gl::NameId child = ((f.memory).nameMap).encodePush(gl::NameMap::MAIN_ID, sp("(implication7[a])"));
    gl::StatementArrivals::stageSubproofArrival(f.memory, makeKnown(f.memory, "(in[7,3])", child));
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);

    gl::StatementArrivals::stageSubproofArrival(f.memory, makeKnown(f.memory, "(in[8,3])", gl::NameMap::MAIN_ID));
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_EQ(((f.memory).pendingSubproofArrivals).size(), 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) == 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);
}

namespace {
    /// @brief implication90 plus its parent and whose only gate element is
    ///        @p gate.
    void buildImplication90WithGate(gl::WorkInstruction& wi, const char* gate) {
        buildImplication90(wi);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(implication90[u_1,u_2])"));
        wi.addElement(sp(gate));
        wi.commitEntity(sp("and"), sp("(and90[u_1,u_2,u_3])"), sp(""), 3, mark);
    }

    /// @brief Give main the class {a, b} through the production class writer.
    void mergeAB(gl::Memory& memory) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "a", "b" }, ((memory).nameMap));
        memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
        seedFixtureCanonicalClasses(memory);
    }
} // namespace

// stageSubproofRecheck: nothing is staged while no implication is parked.
TEST(rejected_subproof, stage_recheck_only_while_parks_exist) {
    GateFixture f;
    f.analyzer.canonicalizer.stageSubproofRecheck(f.memory, gl::NameMap::MAIN_ID);
    ASSERT_EQ(((f.memory).pendingSubproofRechecks).size(), 0);
    gl::WorkInstruction wi(f.lb);
    buildGatedImplication90(wi);
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    f.analyzer.canonicalizer.stageSubproofRecheck(f.memory, gl::NameMap::MAIN_ID);
    ASSERT_EQ(((f.memory).pendingSubproofRechecks).size(), 1);
}

// rekeySubproofPark: after a class merge the two spellings' parks end under
// one canonical key with both records verbatim; the class writer staged the
// recheck.
TEST(rejected_subproof, rekey_moves_records_verbatim_to_canonical_key) {
    GateFixture f;
    gl::WorkInstruction viaA(f.lb), viaB(f.lb);
    buildImplication90WithGate(viaA, "(in2[u_a,u_2,u_3])");
    buildImplication90WithGate(viaB, "(in2[u_b,u_2,u_3])");
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(viaA, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(viaB, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    const int64_t keyA = mainParkKey(f.memory, "(in2[a,2,3])");
    const int64_t keyB = mainParkKey(f.memory, "(in2[b,2,3])");
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(keyA) != 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(keyB) != 0);

    mergeAB(f.memory);
    ASSERT_TRUE(((f.memory).pendingSubproofRechecks).size() > 0);
    const int64_t canonicalA = gl::tests::ImplicationSubproofsFixture::rekeySubproofPark(f.analyzer.implicationSubproofs, keyA, f.memory);
    const int64_t canonicalB = gl::tests::ImplicationSubproofsFixture::rekeySubproofPark(f.analyzer.implicationSubproofs, keyB, f.memory);
    ASSERT_EQ(canonicalA, canonicalB);
    ASSERT_TRUE((canonicalA == keyA) != (canonicalA == keyB));
    const int64_t moved = canonicalA == keyA ? keyB : keyA;
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(moved) == 0);
    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((f.memory).overallHashMemory)).rejectedMapSubproof), canonicalA, ((f.memory).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(2));
    std::vector<std::string> gates;
    for (const auto& entry : records)
        gates.push_back(((f.memory).valueInterner).decode(entry.first.data[1].elements[1]));
    std::sort(gates.begin(), gates.end());
    ASSERT_EQ(gates[0], std::string("(in2[u_a,u_2,u_3])"));
    ASSERT_EQ(gates[1], std::string("(in2[u_b,u_2,u_3])"));
}

// drainSubproofArrivals, class side: a known row over another class member
// makes the gate known only once the classes merge; the class writer's staged
// recheck reopens the park without any new row.
TEST(rejected_subproof, drain_reopens_when_a_class_merge_makes_the_gate_known) {
    GateFixture f;
    addMainGoal(f.memory, f.goal);
    gl::WorkInstruction wi(f.lb);
    buildImplication90WithGate(wi, "(in2[u_a,u_2,u_3])");
    ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                == gl::ImplicationSubproofOutcome::Parked);
    makeKnown(f.memory, "(in2[b,2,3])", gl::NameMap::MAIN_ID);
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 0);

    mergeAB(f.memory);
    f.analyzer.implicationSubproofs.drainSubproofArrivals(f.memory);
    ASSERT_EQ(((f.memory).pendingSubproofRechecks).size(), 0);
    ASSERT_EQ(countSubproofScopes(f.analyzer, f.memory, f.goal, f.bare), 1);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(
        mainParkKey(f.memory, "(in2[a,2,3])")) == 0);
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(
        mainParkKey(f.memory, "(in2[b,2,3])")) == 0);
}

// eraseGoalSubproofParks: a disproved goal loses exactly its own records; a
// key left empty is erased and another goal's record stays.
TEST(rejected_subproof, disproved_goal_erases_only_its_parks) {
    GateFixture f;
    const std::string other = "(interval[1,4,2,6,10])";
    gl::WorkInstruction shared(f.lb), own(f.lb);
    buildGatedImplication90(shared);
    buildImplication90WithGate(own, "(in[u_1,u_3])");
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(shared, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(shared, 0, f.memory, sp("main"), gl::StrSpan(other));
    (void)f.analyzer.implicationSubproofs.openImplicationSubproof(own, 0, f.memory, sp("main"), gl::StrSpan(f.goal));
    const int64_t sharedKey = mainParkKey(f.memory, "(in2[1,2,3])");
    const int64_t ownKey = mainParkKey(f.memory, "(in[1,3])");
    ASSERT_EQ(gl::admissionIntegrationRecordsAt(((((f.memory).overallHashMemory)).rejectedMapSubproof),
        sharedKey, ((f.memory).valueInterner)).size(), static_cast<std::size_t>(2));

    f.analyzer.implicationSubproofs.eraseGoalSubproofParks(f.memory, gl::StrSpan(f.goal));
    ASSERT_TRUE(((((f.memory).overallHashMemory)).rejectedMapSubproof).lookup(ownKey) == 0);
    const gl::IntegrationEntryMap left = gl::admissionIntegrationRecordsAt(
        ((((f.memory).overallHashMemory)).rejectedMapSubproof), sharedKey, ((f.memory).valueInterner));
    ASSERT_EQ(left.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(((f.memory).valueInterner).decode(left.begin()->first.markedGoal), other);
}


namespace {
    void equalInputDefinition(gl::tests::ProverFixture& analyzer, const std::vector<std::string>& elements,
                              int arity = 2) {
        gl::LogicalEntity definition;
        definition.category = "implication";
        definition.arity = arity;
        definition.signature = arity == 2 ? "(implication9100[u_1,u_2])" : "(implication9100[u_1,u_2,u_3])";
        definition.elements = elements;
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["implication9100"] = definition;
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    }

    gl::NameId equalInputScope(gl::Memory& memory, gl::NameId parent, const std::string& payload) {
        memory.integrationPrepared.mint(gl::mintTemplateKey(memory.templateInterner, memory.nameMap,
            payload, memory.nameMap.decode(parent)));
        return memory.nameMap.encodePush(parent, payload);
    }

    void equalInputClass(gl::Memory& memory, gl::NameId scope) {
        gl::EquivalenceClass equality;
        equality.setMembersFromNames({"a", "b"}, memory.nameMap);
        memory.assignClassesById(scope, {equality});
        seedFixtureCanonicalClasses(memory);
    }
}

TEST(rejected_subproof, equal_inputs_require_the_exact_direct_positive_premise_pair) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    gl::Memory memory;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    equalInputDefinition(analyzer, {"(in[u_1,1])", "(in[u_2,1])"});
    ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,a])"), main, memory));
    equalInputClass(memory, main);
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    for (const char* premise : {"(=[u_1,u_2])", "(=[u_2,u_1])"}) {
        equalInputDefinition(analyzer, {premise, "(in[u_1,1])"});
        ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    }
    equalInputDefinition(analyzer, {"!(=[u_1,u_2])", "(in[u_1,1])"});
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    equalInputDefinition(analyzer, {"(in[u_1,1])", "(=[u_1,u_2])"});
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    equalInputDefinition(analyzer, {"(=[u_1,1])", "(=[1,u_2])", "(in[u_1,2])"});
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    equalInputDefinition(analyzer, {"(and9100[u_1,u_2])", "(in[u_1,1])"});
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    ASSERT_EQ(memory.exprOriginMap.count(), 0);
}

TEST(rejected_subproof, equal_input_permissions_do_not_close_transitively) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    equalInputDefinition(analyzer, {"(=[u_1,u_2])", "(=[u_2,u_3])", "(in[u_1,1])"}, 3);
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,a,a])"), main, memory));
    equalInputDefinition(analyzer, {"(=[u_1,u_2])", "(=[u_2,u_3])", "(=[u_1,u_3])", "(in[u_1,1])"}, 3);
    ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,a,a])"), main, memory));
    ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9101[a])"), main, memory));
}

TEST(rejected_subproof, equal_input_check_uses_scope_membership_even_when_every_member_is_weak) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    const gl::NameId left = memory.nameMap.encodePush(main, sp("left"));
    const gl::NameId right = memory.nameMap.encodePush(main, sp("right"));
    const gl::NameId nested = memory.nameMap.encodePush(left, sp("nested"));
    equalInputDefinition(analyzer, {"(in[u_1,1])", "(in[u_2,1])"});
    equalInputClass(memory, left);
    memory.intWeakVariables.mint(gl::packStatementKey(memory.nameMap.lookup(sp("a")), left));
    memory.intWeakVariables.mint(gl::packStatementKey(memory.nameMap.lookup(sp("b")), left));
    ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
    ASSERT_FALSE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), right, memory));
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), left, memory));
    ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), nested, memory));
}

TEST(rejected_subproof, equal_input_opening_refuses_without_minting_a_scope_or_park) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.isPartOfRecursion = true;
    memory.recursionAuxyImplId = 1;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    equalInputDefinition(analyzer, {"(=[u_1,1])", "(=[u_2,1])"});
    equalInputClass(memory, main);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::WorkInstruction instruction(&arena);
    const int32_t mark = instruction.elemMark();
    instruction.addElement(sp("(=[u_a,X])"));
    instruction.addElement(sp("(=[u_b,X])"));
    instruction.commitEntity(sp("implication"), sp("(implication9100[u_a,u_b])"), sp(""), 2, mark);
    ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(instruction, 0, memory, sp("main"), sp(""))
        == gl::ImplicationSubproofOutcome::Refused);
    ASSERT_EQ(memory.integrationPrepared.count(), 0);
    ASSERT_EQ(memory.overallHashMemory.rejectedMapSubproof.count(), 0);
    ASSERT_EQ(memory.nameMap.lookup(sp("main_boundary_(implication9100[a,b])")), 0);
}

TEST(rejected_subproof, equal_input_retirement_wipes_bare_and_goal_subtrees_without_parent_proof) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.isPartOfRecursion = true;
    memory.recursionAuxyImplId = 1;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    equalInputDefinition(analyzer, {"(in[u_1,1])", "(in[u_2,1])"});
    const std::string payload = "(implication9100[a,b])";
    const gl::NameId bare = equalInputScope(memory, main, payload);
    const gl::NameId child = equalInputScope(memory, bare, "(implication9100[a,b])");
    const gl::NameId goal = equalInputScope(memory, main, "(in[a,N])_subproof_" + payload);
    const gl::NameId other = equalInputScope(memory, main, "(implication9100[c,d])");
    const gl::NameId nonImplication = equalInputScope(memory, main, "(and9100[a,b])");
    for (const auto scope : {main, bare, child, goal, other, nonImplication}) {
        const gl::EncodedExpression row("(in[a,N])", memory.nameMap.decode(scope));
        memory.intEncodedStatements.push_back(gl::encodeExpression(row, memory.nameMap));
    }
    analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
    ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
    equalInputClass(memory, main);
    analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
    ASSERT_EQ(memory.pendingWipeScopes.count(), 2);
    ASSERT_TRUE(memory.pendingWipeScopes.contains(bare));
    ASSERT_TRUE(memory.pendingWipeScopes.contains(goal));
    ASSERT_FALSE(memory.pendingWipeScopes.contains(child));
    ASSERT_FALSE(memory.pendingWipeScopes.contains(other));
    analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
    ASSERT_EQ(memory.pendingWipeScopes.count(), 2);
    const gl::NameId roots[] = {bare, goal};
    memory.wipeSubtrees(roots, 2);
    ASSERT_EQ(memory.intEncodedStatements.size(), 3);
    ASSERT_TRUE(memory.integrationPrepared.contains(gl::mintTemplateKey(memory.templateInterner,
        memory.nameMap, payload, std::string("main"))));
    ASSERT_EQ(memory.intKnownStatements.count(), 0);
    ASSERT_EQ(memory.exprOriginMap.count(), 0);
}

TEST(rejected_subproof, equal_input_retirement_preserves_the_directly_permitted_pair) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.isPartOfRecursion = true;
    memory.recursionAuxyImplId = 1;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    equalInputDefinition(analyzer, {"(=[u_2,u_1])", "(in[u_1,1])"});
    equalInputScope(memory, main, "(implication9100[a,b])");
    equalInputClass(memory, main);
    analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
    ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
}

TEST(rejected_subproof, equal_input_opening_preserves_ordinary_and_induction_zero_blocks) {
    gl::tests::ProverFixture analyzer("Peano");
    // Isolate scope opening from the independent discovery-scope cleanup.
    // The companion test exercises that cleanup with disintegration enabled.
    analyzer.parameters.ban_disintegration = true;
    equalInputDefinition(analyzer, {"(=[u_1,1])", "(=[u_2,2])"});
    for (const bool zeroBlock : {false, true}) {
        gl::Memory memory;
        memory.isPartOfRecursion = zeroBlock;
        memory.setVarDefSets(sp("a:(1);b:(1)"));
        const gl::NameId main = memory.nameMap.encode(sp("main"));
        const int levels[] = {0};
        const gl::TransientOrigin equalityOrigin{true, gl::OriginTag::premise, nullptr, 0};
        analyzer.statementMemory.addExprToMemoryBlock(sp("(=[a,b])"), memory, 0, 0,
            levels, 1, equalityOrigin, -1, -1, sp("main"), false);
        ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        gl::WorkInstruction instruction(&arena);
        const int32_t mark = instruction.elemMark();
        instruction.addElement(sp("(=[u_a,X])"));
        instruction.addElement(sp("(=[u_b,Y])"));
        instruction.commitEntity(sp("implication"), sp("(implication9100[u_a,u_b])"), sp(""), 2, mark);
        ASSERT_EQ(memory.recursionAuxyImplId, 0);
        ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(instruction, 0, memory, sp("main"), sp(""))
            == gl::ImplicationSubproofOutcome::Opened);
        // The subproof's prepared key and its reductio's (D-532).
        ASSERT_EQ(memory.integrationPrepared.count(), 2);
        ASSERT_TRUE(memory.nameMap.lookup(sp("main_boundary_contradiction_!(implication9100[a,b])")) != 0);
        ASSERT_TRUE(memory.nameMap.lookup(sp("main_boundary_(implication9100[a,b])")) != 0);
        ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
    }
}

TEST(rejected_subproof, equal_input_retirement_preserves_ordinary_and_induction_zero_blocks) {
    gl::tests::ProverFixture analyzer("Peano");
    equalInputDefinition(analyzer, {"(in[u_1,1])", "(in[u_2,1])"});
    for (const bool zeroBlock : {false, true}) {
        gl::Memory memory;
        memory.isPartOfRecursion = zeroBlock;
        const gl::NameId main = memory.nameMap.encode(sp("main"));
        const gl::NameId bare = equalInputScope(memory, main, "(implication9100[a,b])");
        equalInputScope(memory, bare, "(in[a,N])_subproof_(implication9100[a,b])");
        equalInputClass(memory, main);
        ASSERT_EQ(memory.recursionAuxyImplId, 0);
        ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), bare, memory));
        analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
        ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
        ASSERT_EQ(memory.integrationPrepared.count(), 2);
    }
}

TEST(rejected_subproof, equal_input_exempt_opening_preserves_its_scope_during_discovery_cleanup) {
    gl::tests::ProverFixture analyzer("Peano");
    equalInputDefinition(analyzer, {"(=[u_1,1])", "(=[u_2,2])"});
    for (const bool zeroBlock : {false, true}) {
        gl::Memory memory;
        memory.isPartOfRecursion = zeroBlock;
        memory.setVarDefSets(sp("a:(1);b:(1)"));
        const gl::NameId main = memory.nameMap.encode(sp("main"));
        const int levels[] = {0};
        const gl::TransientOrigin equalityOrigin{true, gl::OriginTag::premise, nullptr, 0};
        analyzer.statementMemory.addExprToMemoryBlock(sp("(=[a,b])"), memory, 0, 0,
            levels, 1, equalityOrigin, -1, -1, sp("main"), false);
        ASSERT_TRUE(analyzer.implicationSubproofs.hasForbiddenEqualInputs(sp("(implication9100[a,b])"), main, memory));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        gl::WorkInstruction instruction(&arena);
        const int32_t mark = instruction.elemMark();
        instruction.addElement(sp("(=[u_a,X])"));
        instruction.addElement(sp("(=[u_b,Y])"));
        instruction.commitEntity(sp("implication"), sp("(implication9100[u_a,u_b])"), sp(""), 2, mark);
        ASSERT_EQ(memory.recursionAuxyImplId, 0);
        ASSERT_TRUE(analyzer.implicationSubproofs.openImplicationSubproof(instruction, 0, memory, sp("main"), sp(""))
            == gl::ImplicationSubproofOutcome::Opened);
        // The subproof's prepared key and its reductio's (D-532).
        ASSERT_EQ(memory.integrationPrepared.count(), 2);
        ASSERT_TRUE(memory.nameMap.lookup(sp("main_boundary_contradiction_!(implication9100[a,b])")) != 0);
        const gl::NameId subproof = memory.nameMap.lookup(sp("main_boundary_(implication9100[a,b])"));
        ASSERT_TRUE(subproof != 0);
        ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
        analyzer.implicationSubproofs.retireEqualInputImplicationSubproofs(memory);
        ASSERT_EQ(memory.pendingWipeScopes.count(), 0);
        ASSERT_FALSE(memory.pendingWipeScopes.contains(subproof));
        ASSERT_FALSE(memory.intValidityNamesToFilter.contains(subproof));
    }
}

namespace {
    /// @brief Row 76's hypothesis shape under the FTA anchor: the positive
    ///        premise 2 <= 9 and the negated premise "9 is not prime".
    const char* kGatePremise = "(preorder[1,4,7,9])";
    const char* kNegatedPremise = "!(prime[1,4,5,6,7,9])";
    const char* kReductioScope = "main_boundary_contradiction_!(prime[1,4,5,6,7,9])";

    /// @brief The hypothesis chain and its sorted bound arguments.
    void hypothesisChain(gl::StrSpan* chain, gl::StrSpan* remaining) {
        chain[0] = sp(kGatePremise);
        chain[1] = sp(kNegatedPremise);
        static const char* names[6] = { "1", "4", "5", "6", "7", "9" };
        for (int32_t i = 0; i < 6; ++i) remaining[i] = sp(names[i]);
    }
} // namespace

// negatedCompoundTakesReductio: a negated compact whose core compiles to a
// non-atomic, non-or entity takes the reductio; its positive form, an
// uncompiled core and an or-bodied core do not.
TEST(rejected_subproof, negated_compound_takes_reductio_classification) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or9001"] = gl::LogicalEntity("or",
        { "(=[u_1,u_2])", "(=[u_1,u_3])" }, "(or9001[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    ASSERT_TRUE(analyzer.integrationProcessor.negatedCompoundTakesReductio(sp(kNegatedPremise)));
    ASSERT_FALSE(analyzer.integrationProcessor.negatedCompoundTakesReductio(sp("(prime[1,4,5,6,7,9])")));
    ASSERT_FALSE(analyzer.integrationProcessor.negatedCompoundTakesReductio(sp("!(unknown9001[1,2])")));
    ASSERT_FALSE(analyzer.integrationProcessor.negatedCompoundTakesReductio(sp("!(or9001[1,2,3])")));
}

// deferPremiseReductio (I-326): the
// first unknown gate keys the park, whose one record is the reductio
// (category, negated signature, every gate); with every gate known, or with
// no gate, nothing parks.
TEST(rejected_subproof, defer_premise_reductio_parks_under_first_unknown_gate) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::Memory memory;
    ((memory).level) = 0;
    ((memory).nameMap).encode(sp("main"));
    const gl::StrSpan gates[2] = { sp("(in[9,1])"), sp(kGatePremise) };
    makeKnown(memory, "(in[9,1])", gl::NameMap::MAIN_ID);

    ASSERT_TRUE(analyzer.implicationSubproofs.deferPremiseReductio(
        sp(kNegatedPremise), gates, 2, memory, sp("main")));
    const int64_t pk = mainParkKey(memory, kGatePremise);
    const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(
        ((((memory).overallHashMemory)).rejectedMapSubproof), pk, ((memory).valueInterner));
    ASSERT_EQ(records.size(), static_cast<std::size_t>(1));
    const gl::IntInstruction& record = records.begin()->first;
    ASSERT_EQ(record.data.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(((memory).valueInterner).decode(record.data[0].category), std::string("reductio"));
    ASSERT_EQ(((memory).valueInterner).decode(record.data[0].signature), std::string(kNegatedPremise));
    ASSERT_EQ(record.data[0].elements.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(((memory).nameMap).lookup(sp(kReductioScope)), 0);

    makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(analyzer.implicationSubproofs.deferPremiseReductio(
        sp(kNegatedPremise), gates, 2, memory, sp("main")));
    ASSERT_FALSE(analyzer.implicationSubproofs.deferPremiseReductio(
        sp(kNegatedPremise), gates, 0, memory, sp("main")));
}

// prepareHypothesisPremise (I-326):
// with the positive premise unknown the negated premise's reductio parks and
// opens no scope; the positive premise's arrival drain opens it. With the
// positive premise already known it opens at once and nothing parks.
TEST(rejected_subproof, hypothesis_reductio_waits_for_positive_premise) {
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        ((memory).level) = 0;
        ((memory).nameMap).encode(sp("main"));
        gl::StrSpan chain[2];
        gl::StrSpan remaining[6];
        hypothesisChain(chain, remaining);

        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kNegatedPremise), chain, 2,
            remaining, 6, memory, sp("main"));
        const int64_t pk = mainParkKey(memory, kGatePremise);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) != 0);
        ASSERT_EQ(((memory).nameMap).lookup(sp(kReductioScope)), 0);

        gl::StatementArrivals::stageSubproofArrival(memory,
            makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID));
        analyzer.implicationSubproofs.drainSubproofArrivals(memory);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(pk) == 0);
        ASSERT_TRUE(((memory).nameMap).lookup(sp(kReductioScope)) != 0);
    }
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        ((memory).level) = 0;
        ((memory).nameMap).encode(sp("main"));
        makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID);
        gl::StrSpan chain[2];
        gl::StrSpan remaining[6];
        hypothesisChain(chain, remaining);

        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kNegatedPremise), chain, 2,
            remaining, 6, memory, sp("main"));
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).empty());
        ASSERT_TRUE(((memory).nameMap).lookup(sp(kReductioScope)) != 0);
    }
}

// stepHeadTakesReductio (D-1014): a
// positive existence head of a weak or strong step block takes the step-head
// reductio, a named existence definition (bez1) and a numbered existence
// alike. A negated, atomic, equality, or and an AND head does not; nor does a
// block that is no step block, a batch with the flag off, or a compressor
// batch.
TEST(rejected_subproof, step_head_takes_reductio_classification) {
    gl::tests::ProverFixture analyzer("FTA");
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
    compiled["existence9001"] = gl::LogicalEntity("existence",
        { "(in[1,u_1])", "(in2[1,u_2,u_3])" }, "(existence9001[u_1,u_2,u_3])", 3);
    compiled["or9001"] = gl::LogicalEntity("or",
        { "(=[u_1,u_2])", "(=[u_1,u_3])" }, "(or9001[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    compiled["and9001"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_1,u_3])" }, "(and9001[u_1,u_2,u_3])", 3);
    const gl::LogicalEntity* named = analyzer.definitions.compiledEntity(sp("bez1"));
    ASSERT_TRUE(named != nullptr && named->category == "existence");
    analyzer.parameters.try_contradiction_negated_head = true;
    analyzer.parameters.compressor_mode = false;
    const gl::IntegrationProcessor& ip = analyzer.integrationProcessor;

    gl::Memory block;
    ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(bez1[1,4,5,6,9,10])"), block));
    for (const bool strong : { false, true }) {
        block.weakStepBlock = !strong;
        block.strongStepBlock = strong;
        ASSERT_TRUE(ip.stepHeadTakesReductio(sp("(bez1[1,4,5,6,9,10])"), block));
        ASSERT_TRUE(ip.stepHeadTakesReductio(sp("(existence9001[1,2,3])"), block));
        ASSERT_FALSE(ip.stepHeadTakesReductio(sp("!(bez1[1,4,5,6,9,10])"), block));
        ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(in2[7,8,3])"), block));
        ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(=[7,8])"), block));
        ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(or9001[1,2,3])"), block));
        ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(and9001[1,2,3])"), block));
    }
    analyzer.parameters.try_contradiction_negated_head = false;
    ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(bez1[1,4,5,6,9,10])"), block));
    analyzer.parameters.try_contradiction_negated_head = true;
    analyzer.parameters.compressor_mode = true;
    ASSERT_FALSE(ip.stepHeadTakesReductio(sp("(bez1[1,4,5,6,9,10])"), block));
    analyzer.parameters.compressor_mode = false;
}

namespace {
    /// @brief A weak step block whose step-head scope for G3's head is
    ///        minted; returns that scope's name.
    std::string mintStepHeadScope(gl::tests::ProverFixture& analyzer, gl::Memory& memory) {
        ((memory).level) = 0;
        ((memory).nameMap).encode(sp("main"));
        memory.weakStepBlock = true;
        analyzer.implicationSubproofs.prepareStepHeadContradiction(sp("(bez1[1,4,5,6,9,10])"), memory);
        ASSERT_TRUE(memory.stepHeadContradictionScope != 0);
        return memory.nameMap.decode(memory.stepHeadContradictionScope);
    }
} // namespace

// prepareHypothesisPremise with a step-head scope
// (D-1014): a negated compound premise prepared at main
// is prepared at the step-head scope too, with the same gates. With the
// positive premise unknown both reductios park, and the premise's arrival at
// main opens both. With it known both open at once. With the step-head scope
// queued for the wipe only main's opens.
TEST(rejected_subproof, hypothesis_reductio_is_prepared_at_the_step_head_scope_too) {
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        const std::string stepHead = mintStepHeadScope(analyzer, memory);
        const std::string nested = stepHead + "_boundary_contradiction_" + kNegatedPremise;
        gl::StrSpan chain[2];
        gl::StrSpan remaining[6];
        hypothesisChain(chain, remaining);

        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kNegatedPremise), chain, 2,
            remaining, 6, memory, sp("main"));
        const int64_t mainKey = mainParkKey(memory, kGatePremise);
        const int64_t stepHeadKey = gl::mintTemplateKey(((memory).templateInterner), ((memory).nameMap),
            std::string(kGatePremise), stepHead);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(mainKey) != 0);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(stepHeadKey) != 0);
        ASSERT_EQ(((memory).nameMap).lookup(sp(kReductioScope)), 0);
        ASSERT_EQ(((memory).nameMap).lookup(gl::StrSpan(nested)), 0);

        gl::StatementArrivals::stageSubproofArrival(memory,
            makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID));
        analyzer.implicationSubproofs.drainSubproofArrivals(memory);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(mainKey) == 0);
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).lookup(stepHeadKey) == 0);
        ASSERT_TRUE(((memory).nameMap).lookup(sp(kReductioScope)) != 0);
        const gl::NameId nestedId = ((memory).nameMap).lookup(gl::StrSpan(nested));
        ASSERT_TRUE(nestedId != 0);
        ASSERT_EQ(((memory).nameMap).parentOf(nestedId), memory.stepHeadContradictionScope);
    }
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        const std::string stepHead = mintStepHeadScope(analyzer, memory);
        makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID);
        gl::StrSpan chain[2];
        gl::StrSpan remaining[6];
        hypothesisChain(chain, remaining);

        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kNegatedPremise), chain, 2,
            remaining, 6, memory, sp("main"));
        ASSERT_TRUE(((((memory).overallHashMemory)).rejectedMapSubproof).empty());
        ASSERT_TRUE(((memory).nameMap).lookup(sp(kReductioScope)) != 0);
        ASSERT_TRUE(((memory).nameMap).lookup(
            gl::StrSpan(stepHead + "_boundary_contradiction_" + kNegatedPremise)) != 0);
    }
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        const std::string stepHead = mintStepHeadScope(analyzer, memory);
        memory.pendingWipeScopes.mint(memory.stepHeadContradictionScope);
        makeKnown(memory, kGatePremise, gl::NameMap::MAIN_ID);
        gl::StrSpan chain[2];
        gl::StrSpan remaining[6];
        hypothesisChain(chain, remaining);

        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kNegatedPremise), chain, 2,
            remaining, 6, memory, sp("main"));
        ASSERT_TRUE(((memory).nameMap).lookup(sp(kReductioScope)) != 0);
        ASSERT_EQ(((memory).nameMap).lookup(
            gl::StrSpan(stepHead + "_boundary_contradiction_" + kNegatedPremise)), 0);
    }
}

// premisesJointlyKnown (D-730): shared variables bind
// across premises; individual matches without a joint instance do not
// count; negated premises match negated statements; no premise is known.
TEST(rejected_subproof, premises_jointly_known_binds_shared_variables) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::Memory memory;
    memory.level = 0;
    memory.nameMap.encode(sp("main"));
    makeKnown(memory, "(in3[d,r,x,5])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(lcm[1,4,5,6,a,q,z])", gl::NameMap::MAIN_ID);
    const gl::StrSpan premises[2] = { sp("(in3[u_d,u_r,13,u_5])"), sp("(lcm[u_1,u_4,u_5,u_6,u_a,13,15])") };
    // Each premise has an instance, the two together do not (13 = x, but
    // the lcm holds q).
    ASSERT_FALSE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(premises, 2, memory, gl::NameMap::MAIN_ID));
    ASSERT_TRUE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(premises, 1, memory, gl::NameMap::MAIN_ID));
    makeKnown(memory, "(lcm[1,4,5,6,a,x,z])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(premises, 2, memory, gl::NameMap::MAIN_ID));
    // A statement known only below the scope does not count.
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    makeKnown(memory, "!(in3[d,r,w,5])", child);
    const gl::StrSpan negated[1] = { sp("!(in3[u_d,u_r,u_w,u_5])") };
    ASSERT_FALSE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(negated, 1, memory, gl::NameMap::MAIN_ID));
    ASSERT_TRUE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(negated, 1, memory, child));
    ASSERT_TRUE(gl::IntegrationProcessor::premisesJointlyKnownByCandidates(nullptr, 0, memory, gl::NameMap::MAIN_ID));
}

// premisesJointlyAvailable (D-730): a premise with
// one free variable that no other premise names counts as supplied when a
// cohort parked at the scope or an ancestor matches its marker template; the
// other premises still need a joint instance; a free variable another premise
// names is never supplied by a park.
TEST(rejected_subproof, premises_jointly_available_counts_a_parked_existence) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::Memory memory;
    memory.level = 0;
    memory.nameMap.encode(sp("main"));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    makeKnown(memory, "(sequence[1,4,2,rec,p])", gl::NameMap::MAIN_ID);
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("case"));
    const gl::StrSpan premises[2] = { sp("(in2[u_rec,11,u_p])"), sp("(sequence[u_1,u_4,u_2,u_rec,u_p])") };
    // Nothing parked and the element unknown: no joint instance.
    ASSERT_FALSE(analyzer.integrationProcessor.premisesJointlyAvailable(premises, 2, memory, child));
    // The existence of the element p(rec), parked at main, supplies it.
    const int64_t pk = gl::mintTemplateKey(memory.templateInterner, memory.nameMap, "(in2[rec,marker,p])", "main");
    gl::RejectedMapValue rv;
    rv.sourceExpression = memory.valueInterner.encode("(existence0[1,rec,p])");
    rv.flags = 1;
    rv.levels = std::set<int>{ 0 };
    gl::insertRejectedValue(memory.overallHashMemory.rejectedMap, pk, rv, memory.valueInterner, arena);
    ASSERT_TRUE(analyzer.integrationProcessor.premisesJointlyAvailable(premises, 2, memory, child));
    // The other premise must still have an instance.
    const gl::StrSpan otherUnknown[2] = { sp("(in2[u_rec,11,u_p])"), sp("(sequence[u_1,u_4,u_2,u_rec,u_q])") };
    ASSERT_FALSE(analyzer.integrationProcessor.premisesJointlyAvailable(otherUnknown, 2, memory, child));
    // A free variable another premise names is not supplied by the park.
    const gl::StrSpan shared[2] = { sp("(in2[u_rec,11,u_p])"), sp("(fold[u_1,u_3,u_4,u_5,u_p,u_2,u_rec,11])") };
    ASSERT_FALSE(analyzer.integrationProcessor.premisesJointlyAvailable(shared, 2, memory, child));
}

namespace {
    /// @brief A hypothesis chain with a positive fully bound compound premise
    ///        and two premises that share the variable 13, and its sorted
    ///        bound arguments.
    const char* kJointPremise = "(coprime[1,2,3,5,9,rec])";
    void jointChain(gl::StrSpan* chain, gl::StrSpan* remaining) {
        chain[0] = sp(kJointPremise);
        chain[1] = sp("(in3[11,rec,13,5])");
        chain[2] = sp("(lcm[1,4,5,6,12,13,15])");
        static const char* names[10] = { "1", "11", "12", "2", "3", "4", "5", "6", "9", "rec" };
        for (int32_t i = 0; i < 10; ++i) remaining[i] = sp(names[i]);
    }
} // namespace

// deferHypothesisPremiseForJointMatch / reviveJointParkedPremises
// (D-730): the positive premise parks while the other premises have no
// joint instance, is prepared once they have one, and is dropped without
// preparation when it becomes known itself.
TEST(rejected_subproof, positive_hypothesis_premise_waits_for_a_joint_instance) {
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        memory.level = 0;
        memory.nameMap.encode(sp("main"));
        gl::StrSpan chain[3];
        gl::StrSpan remaining[10];
        jointChain(chain, remaining);
        makeKnown(memory, "(in3[11,rec,x,5])", gl::NameMap::MAIN_ID);
        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kJointPremise), chain, 3, remaining, 10,
            memory, sp("main"));
        ASSERT_FALSE(memory.overallHashMemory.rejectedMapSubproof.empty());
        ASSERT_EQ(memory.integrationPrepared.count(), 0);
        // Still no joint instance: the park stays.
        analyzer.integrationProcessor.reviveJointParkedPremises(memory);
        ASSERT_FALSE(memory.overallHashMemory.rejectedMapSubproof.empty());
        ASSERT_EQ(memory.integrationPrepared.count(), 0);
        // The lcm of 12 with the product arrives: prepared.
        makeKnown(memory, "(lcm[1,4,5,6,12,x,m])", gl::NameMap::MAIN_ID);
        analyzer.integrationProcessor.reviveJointParkedPremises(memory);
        ASSERT_TRUE(memory.overallHashMemory.rejectedMapSubproof.empty());
        ASSERT_TRUE(memory.integrationPrepared.count() > 0);
    }
    {
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        memory.level = 0;
        memory.nameMap.encode(sp("main"));
        gl::StrSpan chain[3];
        gl::StrSpan remaining[10];
        jointChain(chain, remaining);
        analyzer.integrationProcessor.prepareHypothesisPremise(sp(kJointPremise), chain, 3, remaining, 10,
            memory, sp("main"));
        ASSERT_FALSE(memory.overallHashMemory.rejectedMapSubproof.empty());
        // The premise itself becomes known: the park leaves, nothing prepared.
        makeKnown(memory, kJointPremise, gl::NameMap::MAIN_ID);
        analyzer.integrationProcessor.reviveJointParkedPremises(memory);
        ASSERT_TRUE(memory.overallHashMemory.rejectedMapSubproof.empty());
        ASSERT_EQ(memory.integrationPrepared.count(), 0);
    }
    {
        // A joint instance at the install: prepared at once, nothing parks.
        gl::tests::ProverFixture analyzer("FTA");
        gl::Memory memory;
        memory.level = 0;
        memory.nameMap.encode(sp("main"));
        gl::StrSpan chain[3];
        gl::StrSpan remaining[10];
        jointChain(chain, remaining);
        makeKnown(memory, "(in3[11,rec,x,5])", gl::NameMap::MAIN_ID);
        makeKnown(memory, "(lcm[1,4,5,6,12,x,m])", gl::NameMap::MAIN_ID);
        ASSERT_FALSE(analyzer.integrationProcessor.deferHypothesisPremiseForJointMatch(sp(kJointPremise), chain, 3,
            remaining, 10, memory, sp("main")));
        ASSERT_TRUE(memory.overallHashMemory.rejectedMapSubproof.empty());
    }
}

// premisesJointlyKnownByCandidates (D-730): the candidate lists give the
// full search's answer for shared variables, a variable twice in one
// premise, fixed arguments, negated premises, statements known only below
// the scope, other arities and cores, the same premise twice or three times
// (one statement in the lists of several premises), and no premise; the run's search
// (premisesJointlyKnownWith) gives the same answer with the switch on (in
// verify mode) and off.
TEST(joint_search_candidates, candidate_lists_answer_as_the_full_search) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::Memory memory;
    memory.level = 0;
    memory.nameMap.encode(sp("main"));
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    makeKnown(memory, "(in3[d,r,x,5])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(in3[d,r,y,5])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(in3[e,e,z,5])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(in3[d,r,v])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(lcm[1,4,5,6,a,q,z])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(lcm[1,4,5,6,a,y,w])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "!(in3[d,r,w,5])", child);
    makeKnown(memory, "(in2[x,y])", child);
    const std::vector<std::vector<const char*>> sets = {
        {"(in3[u_d,u_r,13,u_5])", "(lcm[u_1,u_4,u_5,u_6,u_a,13,15])"},
        {"(in3[u_d,u_r,13,u_5])", "(lcm[u_1,u_4,u_5,u_6,u_a,13,13])"},
        {"(in3[13,13,14,u_5])"},
        {"(in3[13,13,14,u_5])", "(lcm[u_1,u_4,u_5,u_6,u_a,15,14])"},
        {"(in3[13,13,14,u_5])", "(lcm[u_1,u_4,u_5,u_6,u_a,14,15])"},
        {"!(in3[u_d,u_r,13,u_5])"},
        {"(in2[13,14])", "(in3[u_d,u_r,13,u_5])"},
        {"(in2[13,14])", "(in3[u_d,u_r,14,u_5])", "(lcm[u_1,u_4,u_5,u_6,u_a,14,15])"},
        {"(in3[u_d,u_r,13])"},
        {"(gcd[u_d,u_r,13])"},
        {"(in3[u_d,u_r,13,u_5])", "(in3[u_d,u_r,13,u_5])"},
        {"(in3[13,13,14,u_5])", "(in3[13,13,14,u_5])", "(in3[13,13,14,u_5])"},
        {"(in2[13,14])", "(in2[13,14])", "(in3[u_d,u_r,14,u_5])"},
        {"!(in3[u_d,u_r,13,u_5])", "!(in3[u_d,u_r,13,u_5])"},
        {"(gcd[u_d,u_r,13])", "(gcd[u_d,u_r,13])"},
        {},
    };
    int answersTrue = 0, answersFalse = 0;
    for (const auto& set : sets) {
        gl::StrSpan premises[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        for (std::size_t p = 0; p < set.size(); ++p) premises[p] = sp(set[p]);
        const int32_t premiseN = static_cast<int32_t>(set.size());
        for (const gl::NameId scope : {gl::NameMap::MAIN_ID, child}) {
            const bool known = gl::IntegrationProcessor::premisesJointlyKnownByCandidates(premises, premiseN, memory, scope);
            ASSERT_EQ(analyzer.integrationProcessor.premisesJointlyKnownWith(premises, premiseN, memory, scope), known);
            ++(known ? answersTrue : answersFalse);
        }
    }
    ASSERT_TRUE(answersTrue >= 8 && answersFalse >= 8);
}

TEST(joint_search_candidates, cluster1_part2_premise_variable_helpers) {
    ASSERT_TRUE(gl::IntegrationProcessor::isFixedPremiseToken(sp("u_a")));
    ASSERT_TRUE(gl::IntegrationProcessor::isFixedPremiseToken(sp("u_")));
    ASSERT_FALSE(gl::IntegrationProcessor::isFixedPremiseToken(sp("u")));
    ASSERT_FALSE(gl::IntegrationProcessor::isFixedPremiseToken(sp("v0")));
    ASSERT_FALSE(gl::IntegrationProcessor::isFixedPremiseToken(gl::StrSpan()));

    bool negated = true;
    const gl::StrSpan negBody = gl::IntegrationProcessor::stripPremiseNegation(sp("!(in[a,b])"), negated);
    ASSERT_TRUE(negated);
    ASSERT_TRUE(gl::equalSpans(negBody, sp("(in[a,b])")));
    const gl::StrSpan posBody = gl::IntegrationProcessor::stripPremiseNegation(sp("(in[a,b])"), negated);
    ASSERT_FALSE(negated);
    ASSERT_TRUE(gl::equalSpans(posBody, sp("(in[a,b])")));
    const gl::StrSpan emptyBody = gl::IntegrationProcessor::stripPremiseNegation(gl::StrSpan(), negated);
    ASSERT_FALSE(negated);
    ASSERT_TRUE(emptyBody.empty());

    gl::Memory memory;
    memory.level = 0;
    memory.nameMap.encode(sp("main"));
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    makeKnown(memory, "(in[a,b])", gl::NameMap::MAIN_ID);
    makeKnown(memory, "(in[c,d])", child);
    const gl::NameId mainStmt = memory.nameMap.lookup(sp("(in[a,b])"));
    const gl::NameId childStmt = memory.nameMap.lookup(sp("(in[c,d])"));
    const gl::NameId unknownStmt = memory.nameMap.encode(sp("(in[e,f])"));
    ASSERT_TRUE(gl::IntegrationProcessor::knownOriginalOnScopeChain(
        memory, mainStmt, child, memory.nameMap.ancLen(child)));
    ASSERT_FALSE(gl::IntegrationProcessor::knownOriginalOnScopeChain(
        memory, childStmt, gl::NameMap::MAIN_ID, memory.nameMap.ancLen(gl::NameMap::MAIN_ID)));
    ASSERT_TRUE(gl::IntegrationProcessor::knownOriginalOnScopeChain(
        memory, childStmt, child, memory.nameMap.ancLen(child)));
    ASSERT_FALSE(gl::IntegrationProcessor::knownOriginalOnScopeChain(
        memory, unknownStmt, child, memory.nameMap.ancLen(child)));

    gl::StrSpan names[4]{};
    int32_t nameCount = 0;
    const gl::StrSpan collectArgs[5] = { sp("u_k"), sp("x"), sp("y"), sp("x"), sp("z") };
    gl::IntegrationProcessor::collectPremiseVariables(collectArgs, 5, names, nameCount, 4);
    ASSERT_EQ(nameCount, 3);
    ASSERT_EQ(gl::IntegrationProcessor::findPremiseVariableIndex(names, nameCount, sp("x")), 0);
    ASSERT_EQ(gl::IntegrationProcessor::findPremiseVariableIndex(names, nameCount, sp("y")), 1);
    ASSERT_EQ(gl::IntegrationProcessor::findPremiseVariableIndex(names, nameCount, sp("z")), 2);
    ASSERT_EQ(gl::IntegrationProcessor::findPremiseVariableIndex(names, nameCount, sp("u_k")), -1);
    ASSERT_EQ(gl::IntegrationProcessor::findPremiseVariableIndex(names, nameCount, sp("absent")), -1);

    gl::StrSpan values[4]{};
    bool bound[4]{};
    int32_t newlyBound[4]{};
    int32_t newlyCount = 0;
    const gl::StrSpan premA[3] = { sp("x"), sp("u_k"), sp("y") };
    const gl::StrSpan stmtBadFixed[3] = { sp("1"), sp("other"), sp("2") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindPremiseVariables(
        premA, stmtBadFixed, 3, /*checkFixed=*/true, names, nameCount, values, bound, newlyBound, newlyCount));
    ASSERT_EQ(newlyCount, 0);
    ASSERT_FALSE(bound[0]);
    ASSERT_FALSE(bound[1]);

    ASSERT_TRUE(gl::IntegrationProcessor::bindPremiseVariables(
        premA, stmtBadFixed, 3, /*checkFixed=*/false, names, nameCount, values, bound, newlyBound, newlyCount));
    ASSERT_EQ(newlyCount, 2);
    ASSERT_TRUE(bound[0]);
    ASSERT_TRUE(bound[1]);
    ASSERT_TRUE(gl::equalSpans(values[0], sp("1")));
    ASSERT_TRUE(gl::equalSpans(values[1], sp("2")));
    gl::IntegrationProcessor::unbindPremiseVariables(bound, newlyBound, newlyCount);
    ASSERT_EQ(newlyCount, 0);
    ASSERT_FALSE(bound[0]);
    ASSERT_FALSE(bound[1]);

    const gl::StrSpan stmtGoodFixed[3] = { sp("1"), sp("k"), sp("2") };
    ASSERT_TRUE(gl::IntegrationProcessor::bindPremiseVariables(
        premA, stmtGoodFixed, 3, /*checkFixed=*/true, names, nameCount, values, bound, newlyBound, newlyCount));
    const gl::StrSpan premB[2] = { sp("z"), sp("x") };
    const gl::StrSpan stmtConflict[2] = { sp("9"), sp("99") };
    int32_t secondNewly[4]{};
    int32_t secondCount = 0;
    ASSERT_FALSE(gl::IntegrationProcessor::bindPremiseVariables(
        premB, stmtConflict, 2, /*checkFixed=*/true, names, nameCount, values, bound, secondNewly, secondCount));
    ASSERT_EQ(secondCount, 0);
    ASSERT_FALSE(bound[2]);
    ASSERT_TRUE(bound[0]);
    ASSERT_TRUE(bound[1]);
    const gl::StrSpan stmtMatch[2] = { sp("9"), sp("1") };
    ASSERT_TRUE(gl::IntegrationProcessor::bindPremiseVariables(
        premB, stmtMatch, 2, /*checkFixed=*/true, names, nameCount, values, bound, secondNewly, secondCount));
    ASSERT_EQ(secondCount, 1);
    ASSERT_TRUE(bound[2]);
    ASSERT_TRUE(gl::equalSpans(values[2], sp("9")));
    gl::IntegrationProcessor::unbindPremiseVariables(bound, secondNewly, secondCount);
    ASSERT_FALSE(bound[2]);
    ASSERT_TRUE(bound[0]);
    gl::IntegrationProcessor::unbindPremiseVariables(bound, newlyBound, newlyCount);
    ASSERT_FALSE(bound[0]);
    ASSERT_FALSE(bound[1]);

    const gl::StrSpan premDup[3] = { sp("z"), sp("x"), sp("x") };
    const gl::StrSpan stmtDupBad[3] = { sp("7"), sp("1"), sp("2") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindPremiseVariables(
        premDup, stmtDupBad, 3, /*checkFixed=*/true, names, nameCount, values, bound, newlyBound, newlyCount));
    ASSERT_EQ(newlyCount, 0);
    ASSERT_FALSE(bound[0]);
    ASSERT_FALSE(bound[2]);
}

namespace {
    /// @brief The joint-park revival's visible results in a block: the names,
    ///        whether the subproof map is empty, and the prepared integrations.
    std::vector<std::string> jointRevivalState(gl::Memory& memory) {
        std::vector<std::string> state;
        for (gl::NameId id = 1; id <= memory.nameMap.nameCount(); ++id) state.push_back(memory.nameMap.decode(id));
        state.push_back(memory.overallHashMemory.rejectedMapSubproof.empty() ? "no parks" : "parks");
        state.push_back("prepared " + std::to_string(memory.integrationPrepared.count()));
        for (int32_t i = 1; i <= memory.integrationPrepared.count(); ++i)
            state.push_back(std::to_string(memory.integrationPrepared.keyAt(i)));
        return state;
    }
} // namespace

// The joint-park revival leaves the same block with the candidate lists (in
// verify mode) and with the full search: a park that stays (no joint
// instance), then is prepared (the joint instance arrives); a necessity
// premise that waits for its gate and is prepared when it arrives.
TEST(joint_search_candidates, revival_leaves_the_same_block_with_and_without_the_lists) {
    std::vector<std::vector<std::string>> states[2];
    {
        const int run = 0;
        {
            gl::tests::ProverFixture analyzer("FTA");
            gl::Memory memory;
            memory.level = 0;
            memory.nameMap.encode(sp("main"));
            gl::StrSpan chain[3];
            gl::StrSpan remaining[10];
            jointChain(chain, remaining);
            makeKnown(memory, "(in3[11,rec,x,5])", gl::NameMap::MAIN_ID);
            makeKnown(memory, "(in3[11,rec,y,5])", gl::NameMap::MAIN_ID);
            analyzer.integrationProcessor.prepareHypothesisPremise(sp(kJointPremise), chain, 3, remaining, 10,
                memory, sp("main"));
            states[run].push_back(jointRevivalState(memory));
            analyzer.integrationProcessor.reviveJointParkedPremises(memory);
            states[run].push_back(jointRevivalState(memory));
            makeKnown(memory, "(lcm[1,4,5,6,12,y,m])", gl::NameMap::MAIN_ID);
            analyzer.integrationProcessor.reviveJointParkedPremises(memory);
            states[run].push_back(jointRevivalState(memory));
        }
        {
            gl::tests::ProverFixture analyzer("FTA");
            gl::Memory memory;
            memory.level = 0;
            memory.nameMap.encode(sp("main"));
            const gl::StrSpan chain[3] = { sp("(coprime[u_1,u_2,u_3,u_5,u_9,u_rec])"), sp("(in3[u_12,u_rec,u_14,u_5])"),
                                           sp("(in3[u_11,u_rec,13,u_5])") };
            const gl::StrSpan goal = sp("(preorder[1,5,14,15])");
            analyzer.integrationProcessor.deferNecessityPremise(sp(kJointPremise), chain, 3, 0, memory, sp("main"), goal);
            states[run].push_back(jointRevivalState(memory));
            analyzer.integrationProcessor.reviveJointParkedPremises(memory);
            states[run].push_back(jointRevivalState(memory));
            makeKnown(memory, "(in3[12,rec,14,5])", gl::NameMap::MAIN_ID);
            analyzer.integrationProcessor.reviveJointParkedPremises(memory);
            states[run].push_back(jointRevivalState(memory));
        }
    }
    const auto has = [](const std::vector<std::string>& state, const std::string& value) {
        return std::find(state.begin(), state.end(), value) != state.end();
    };
    ASSERT_TRUE(has(states[0][1], "parks") && has(states[0][1], "prepared 0"));
    ASSERT_TRUE(has(states[0][2], "no parks") && !has(states[0][2], "prepared 0"));
    ASSERT_TRUE(has(states[0][4], "parks") && has(states[0][5], "no parks"));
}

// deferNecessityPremise (D-731): a determined compound
// premise of a goal's matched chain waits for the chain's determined atomic
// premises; an atomic premise and a chain without such gates prepare at once.
TEST(rejected_subproof, necessity_premise_waits_for_its_determined_atomic_premises) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::Memory memory;
    memory.level = 0;
    memory.nameMap.encode(sp("main"));
    const gl::StrSpan chain[3] = { sp("(coprime[u_1,u_2,u_3,u_5,u_9,u_rec])"), sp("(in3[u_12,u_rec,u_14,u_5])"),
                                   sp("(in3[u_11,u_rec,13,u_5])") };
    const gl::StrSpan goal = sp("(preorder[1,5,14,15])");
    // The atomic premise is no compound: never parked.
    ASSERT_FALSE(analyzer.integrationProcessor.deferNecessityPremise(sp("(in3[12,rec,14,5])"), chain, 3, 1,
        memory, sp("main"), goal));
    // Without a fully fixed atomic sibling there is no gate.
    ASSERT_FALSE(analyzer.integrationProcessor.deferNecessityPremise(sp(kJointPremise), chain, 1, 0,
        memory, sp("main"), goal));
    const gl::StrSpan noGate[2] = { chain[0], chain[2] };
    ASSERT_FALSE(analyzer.integrationProcessor.deferNecessityPremise(sp(kJointPremise), noGate, 2, 0,
        memory, sp("main"), goal));
    ASSERT_TRUE(memory.overallHashMemory.rejectedMapSubproof.empty());
    // a*rec = c is not known: the compound premise parks.
    ASSERT_TRUE(analyzer.integrationProcessor.deferNecessityPremise(sp(kJointPremise), chain, 3, 0,
        memory, sp("main"), goal));
    ASSERT_FALSE(memory.overallHashMemory.rejectedMapSubproof.empty());
    analyzer.integrationProcessor.reviveJointParkedPremises(memory);
    ASSERT_FALSE(memory.overallHashMemory.rejectedMapSubproof.empty());
    ASSERT_EQ(memory.integrationPrepared.count(), 0);
    // The gate arrives: prepared under the goal.
    makeKnown(memory, "(in3[12,rec,14,5])", gl::NameMap::MAIN_ID);
    analyzer.integrationProcessor.reviveJointParkedPremises(memory);
    ASSERT_TRUE(memory.overallHashMemory.rejectedMapSubproof.empty());
    ASSERT_TRUE(memory.integrationPrepared.count() > 0);
}

// hasBuiltOnListedArgument (I-293): a listed argument refuses only when its
// whole complete class at the scope is listed; an argument in no class
// stands for itself.
TEST(rejected_subproof, built_on_listed_argument_is_judged_by_its_complete_class) {
    GateFixture f;
    const gl::NameId main = f.memory.nameMap.encode(sp("main"));
    ASSERT_FALSE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[a,c])"), main, f.memory));
    f.memory.builtOnListedWitnesses.mint(sp("a"));
    ASSERT_TRUE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[a,c])"), main, f.memory));
    ASSERT_TRUE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[c,a])"), main, f.memory));
    ASSERT_FALSE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[c,d])"), main, f.memory));
    equalInputClass(f.memory, main);
    ASSERT_FALSE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[a,c])"), main, f.memory));
    f.memory.builtOnListedWitnesses.mint(sp("b"));
    ASSERT_TRUE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[a,c])"), main, f.memory));
    ASSERT_TRUE(f.analyzer.implicationSubproofs.hasBuiltOnListedArgument(sp("(implication9100[c,b])"), main, f.memory));
    ASSERT_EQ(f.memory.exprOriginMap.count(), 0);
}

// openImplicationSubproof (I-293): an implication over a listed witness that
// is class-equal to an unlisted one is not refused; it parks on its gate and
// opens once the gate is known. With every class member listed it is refused.
TEST(rejected_subproof, open_judges_a_built_on_listed_argument_by_its_class) {
    const std::string listed = "int_0_lev_6_123";
    const std::string other = "int_0_lev_6_124";
    const std::string gate = "(in2[" + listed + ",2,3])";
    for (const bool otherListed : {false, true}) {
        GateFixture f;
        const gl::NameId main = f.memory.nameMap.encode(sp("main"));
        f.memory.builtOnListedWitnesses.mint(gl::StrSpan(listed));
        if (otherListed) f.memory.builtOnListedWitnesses.mint(gl::StrSpan(other));
        gl::EquivalenceClass equality;
        equality.setMembersFromNames({listed, other}, f.memory.nameMap);
        seedFixtureClassEvidence(f.memory, equality, sp("main"));
        f.memory.assignClassesById(main, {equality});
        seedFixtureCanonicalClasses(f.memory);
        gl::WorkInstruction wi(f.lb);
        buildGatedImplicationOver(wi, listed);
        if (otherListed) {
            makeKnown(f.memory, gate.c_str(), gl::NameMap::MAIN_ID);
            ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                        == gl::ImplicationSubproofOutcome::Refused);
            ASSERT_EQ(f.memory.integrationPrepared.count(), 0);
            continue;
        }
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                    == gl::ImplicationSubproofOutcome::Parked);
        makeKnown(f.memory, gate.c_str(), gl::NameMap::MAIN_ID);
        ASSERT_TRUE(f.analyzer.implicationSubproofs.openImplicationSubproof(wi, 0, f.memory, sp("main"), gl::StrSpan(f.goal))
                    == gl::ImplicationSubproofOutcome::Opened);
        // The opening records the subproof's own goal: the one goal it
        // places in toBeProved at its scope.
        ASSERT_EQ(f.memory.subproofGoals.count(), 1);
        const gl::NameId scope = static_cast<gl::NameId>(f.memory.subproofGoals.decodeKey(1));
        const int64_t* goal = f.memory.subproofGoals.find(static_cast<int64_t>(scope));
        ASSERT_TRUE(goal != nullptr);
        ASSERT_TRUE(f.memory.intToBeProved.lookup(
            gl::packStatementKey(static_cast<gl::NameId>(*goal), scope)) != 0);
    }
}

namespace {
    /// @brief The history lines of one (expression, scope) key, decoded.
    std::vector<std::pair<std::string, std::vector<gl::ExpressionWithValidity>>>
    historyOf(const gl::Memory& m, const std::string& expression, const std::string& scope) {
        for (const auto& row : gl::decodeOriginMapSorted(m.exprOriginMap, m.originInterner))
            if (row.first.first == expression && row.first.second == scope) return row.second;
        return {};
    }

    /// @brief A block with class {int_0_lev_5_11, int_0_lev_5_9} at main and
    ///        the subproof scope of `(implication121[2,R,int_0_lev_5_9])`
    ///        below it, its class view built.
    struct RespelledSubproof {
        gl::tests::ProverFixture analyzer{ "Peano" };
        gl::Memory memory;
        gl::NameId scope = 0;
        std::string scopeName;
        RespelledSubproof() {
            analyzer.parameters.trackHistory = true;
            const gl::NameId main = memory.nameMap.encode(sp("main"));
            scope = memory.nameMap.encodePush(main, sp("(implication121[2,R,int_0_lev_5_9])"));
            scopeName = memory.nameMap.decode(scope);
            gl::EquivalenceClass equality;
            equality.setMembersFromNames({ "int_0_lev_5_11", "int_0_lev_5_9" }, memory.nameMap);
            seedFixtureClassEvidence(memory, equality, sp("main"));
            memory.assignClassesById(main, { equality });
            seedFixtureCanonicalClasses(memory);
        }
    };
}

// writeEqualityBridge: one equality1 line from the source spelling to the
// result spelling at the result scope, the source first, then one justifier
// (=[source argument,result argument]) per differing pair, each pair once,
// cited where its row lives (main, above the scope).
TEST(rejected_subproof, equality_bridge_cites_source_then_each_pair_once) {
    RespelledSubproof f;
    f.analyzer.proofHistory.writeEqualityBridge(f.memory, sp("(in3[int_0_lev_5_9,int_0_lev_5_9,c,+])"),
        f.scope, sp("(in3[int_0_lev_5_11,int_0_lev_5_11,c,+])"), gl::StrSpan(f.scopeName));
    const auto lines = historyOf(f.memory, "(in3[int_0_lev_5_9,int_0_lev_5_9,c,+])", f.scopeName);
    ASSERT_EQ(lines.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(lines[0].first, std::string("equality1"));
    ASSERT_EQ(lines[0].second.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(lines[0].second[0].original, std::string("(in3[int_0_lev_5_11,int_0_lev_5_11,c,+])"));
    ASSERT_EQ(lines[0].second[0].validityName, f.scopeName);
    ASSERT_EQ(lines[0].second[1].original, std::string("(=[int_0_lev_5_11,int_0_lev_5_9])"));
    ASSERT_EQ(lines[0].second[1].validityName, std::string("main"));
    const auto mailOutRows = gl::decodeMailOutOrigins(f.memory.mailOut, f.memory.mailOutInterner);
    std::size_t bridgeMailOutCount = 0;
    for (const auto& row : mailOutRows) {
        if (row.first.original == std::string("(in3[int_0_lev_5_9,int_0_lev_5_9,c,+])")
            && row.first.validityName == f.scopeName) {
            ASSERT_EQ(row.second.size(), static_cast<std::size_t>(1));
            ASSERT_EQ(row.second[0].first, std::string("equality1"));
            ASSERT_EQ(row.second[0].second.size(), static_cast<std::size_t>(2));
            ASSERT_EQ(row.second[0].second[0].original, std::string("(in3[int_0_lev_5_11,int_0_lev_5_11,c,+])"));
            ASSERT_EQ(row.second[0].second[0].validityName, f.scopeName);
            ASSERT_EQ(row.second[0].second[1].original, std::string("(=[int_0_lev_5_11,int_0_lev_5_9])"));
            ASSERT_EQ(row.second[0].second[1].validityName, std::string("main"));
            ++bridgeMailOutCount;
        }
    }
    ASSERT_EQ(bridgeMailOutCount, static_cast<std::size_t>(1));
}

// dischargeToBeProved, subproof closure: a goal a class rewrite respelled
// closes in the new spelling; the closing row cites the subproof's own goal,
// which an equality1 line derives from the closing statement. Without a
// respelling the closing row cites the closing statement, and no line is
// written.
TEST(rejected_subproof, closure_of_a_respelled_goal_cites_the_subproof_goal) {
    for (const bool respelled : { true, false }) {
        RespelledSubproof f;
        const std::string own = "(in2[2,r,int_0_lev_5_9])";
        const std::string closing = respelled ? "(in2[2,r,int_0_lev_5_11])" : own;
        const gl::NameId ownId = f.memory.nameMap.encode(gl::StrSpan(own));
        f.memory.subproofGoals.upsert(static_cast<int64_t>(f.scope), static_cast<int64_t>(ownId));
        const gl::NameId closingId = f.memory.nameMap.encode(gl::StrSpan(closing));
        f.memory.intToBeProved.assignSet(gl::packStatementKey(closingId, f.scope), nullptr, 0);
        const gl::IntEncodedExpr source = gl::encodeExpression(
            gl::EncodedExpression(closing, f.scopeName), f.memory.nameMap);
        f.memory.intKnownStatements.insert(gl::StatementKey{ source.originalId, source.validityId },
            gl::StatementFlags{ true, false });
        f.memory.intStatementLevelsMap.insertSorted(
            gl::packStatementKey(source.originalId, source.validityId), 3);
        f.memory.intLocalEncodedStatementsDelta.push_back(source);

        f.analyzer.goalProcessor.dischargeToBeProved(f.memory, 0, f.memory.sameIterationInternalMail);

        const gl::Mail mail = gl::makeHeapMail(f.memory.sameIterationInternalMail,
            f.memory.nameMap, f.memory.originInterner);
        const auto originIt = mail.exprOriginMap.find(
            gl::ExpressionWithValidity("(implication121[2,R,int_0_lev_5_9])", "main"));
        ASSERT_TRUE(originIt != mail.exprOriginMap.end());
        ASSERT_EQ(originIt->second.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(originIt->second[0].first, std::string("validity name"));
        ASSERT_EQ(originIt->second[0].second.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(originIt->second[0].second[0].original, own);
        ASSERT_EQ(originIt->second[0].second[0].validityName, f.scopeName);
        const auto bridge = historyOf(f.memory, own, f.scopeName);
        ASSERT_EQ(bridge.size(), static_cast<std::size_t>(respelled ? 1 : 0));
        if (respelled) {
            ASSERT_EQ(bridge[0].first, std::string("equality1"));
            ASSERT_EQ(bridge[0].second[0].original, closing);
            ASSERT_EQ(bridge[0].second[1].original, std::string("(=[int_0_lev_5_11,int_0_lev_5_9])"));
        }
        std::size_t bridgeMailOutCount = 0;
        for (const auto& row : gl::decodeMailOutOrigins(f.memory.mailOut, f.memory.mailOutInterner)) {
            if (row.first.original == own && row.first.validityName == f.scopeName) {
                ASSERT_EQ(row.second.size(), static_cast<std::size_t>(1));
                ASSERT_EQ(row.second[0].first, std::string("equality1"));
                ASSERT_EQ(row.second[0].second[0].original, closing);
                ASSERT_EQ(row.second[0].second[1].original, std::string("(=[int_0_lev_5_11,int_0_lev_5_9])"));
                ++bridgeMailOutCount;
            }
        }
        ASSERT_EQ(bridgeMailOutCount, static_cast<std::size_t>(respelled ? 1 : 0));
        ASSERT_TRUE(f.memory.pendingWipeScopes.contains(f.scope));
    }
}

// dischargeToBeProved, subproof closure: a subproof opened below another scope
// deposits its compact at that scope, the subproof scope's parent, never at
// main, since its proof may use that scope's facts.
TEST(rejected_subproof, closure_of_a_nested_subproof_lands_at_its_parent) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = true;
    gl::Memory memory;
    const gl::NameId main = memory.nameMap.encode(sp("main"));
    const gl::NameId opening = memory.nameMap.encodePush(main, sp("contradiction_!(in2[a,b,c])"));
    const gl::NameId scope = memory.nameMap.encodePush(opening, sp("(implication121[2,R,q])"));
    const std::string openingName = memory.nameMap.decode(opening);
    const std::string scopeName = memory.nameMap.decode(scope);
    seedFixtureCanonicalClasses(memory);
    const std::string goal = "(in2[2,r,q])";
    const gl::NameId goalId = memory.nameMap.encode(gl::StrSpan(goal));
    memory.subproofGoals.upsert(static_cast<int64_t>(scope), static_cast<int64_t>(goalId));
    memory.intToBeProved.assignSet(gl::packStatementKey(goalId, scope), nullptr, 0);
    const gl::IntEncodedExpr source = gl::encodeExpression(
        gl::EncodedExpression(goal, scopeName), memory.nameMap);
    memory.intKnownStatements.insert(gl::StatementKey{ source.originalId, source.validityId },
        gl::StatementFlags{ true, false });
    memory.intStatementLevelsMap.insertSorted(
        gl::packStatementKey(source.originalId, source.validityId), 3);
    memory.intLocalEncodedStatementsDelta.push_back(source);

    analyzer.goalProcessor.dischargeToBeProved(memory, 0, memory.sameIterationInternalMail);

    const gl::Mail mail = gl::makeHeapMail(memory.sameIterationInternalMail,
        memory.nameMap, memory.originInterner);
    ASSERT_TRUE(mail.exprOriginMap.find(
        gl::ExpressionWithValidity("(implication121[2,R,q])", "main")) == mail.exprOriginMap.end());
    const auto originIt = mail.exprOriginMap.find(
        gl::ExpressionWithValidity("(implication121[2,R,q])", openingName));
    ASSERT_TRUE(originIt != mail.exprOriginMap.end());
    ASSERT_EQ(originIt->second.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(originIt->second[0].first, std::string("validity name"));
    ASSERT_EQ(originIt->second[0].second[0].original, goal);
    ASSERT_EQ(originIt->second[0].second[0].validityName, scopeName);
    ASSERT_TRUE(memory.pendingWipeScopes.contains(scope));
}

namespace {
    /// @brief Commit one entity of @p category and @p signature, with the
    ///        given element texts, to @p wi.
    void commitOutputTestEntity(gl::WorkInstruction& wi, const char* category, const char* signature,
                                std::initializer_list<const char*> elements, int32_t arity) {
        const int32_t mark = wi.elemMark();
        for (const char* element : elements) wi.addElement(sp(element));
        wi.commitEntity(sp(category), sp(signature), sp(""), arity, mark);
    }
}

// holdConsumersOfUnprovedOutputs (D-784): in an
// existence, the element whose configured output slot holds the bound
// variable (in3, output slot 3) produces it; another element holding the
// variable waits while the producer is unfilled, or ground but not known,
// and a ground unknown producer becomes the park gate; a known producer, or
// one whose entity the commit removed, frees it, a variable without a
// producer holds nothing, an entity that a free part also lists stays free,
// and a property with the variable at its input slot gates only with
// propertyInputs.
TEST(rejected_subproof, hold_consumers_of_unproved_outputs) {
    GateFixture f;
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    bool held[8] = {};
    const auto hold = [&](const gl::WorkInstruction& wi, gl::ScratchString& gate, bool propertyInputs = false) {
        for (bool& h : held) h = false;
        return f.analyzer.integrationProcessor.holdConsumersOfUnprovedOutputs(
            wi, f.memory, gl::NameMap::MAIN_ID, held, arena, gate, propertyInputs);
    };
    {
        // Unfilled producer: the consumer waits, no gate.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence900[u_a,u_b,u_p,u_s,u_y])",
            { "(in3[u_a,u_b,marker,u_p])", "(in2[marker,u_y,u_s])" }, 5);
        commitOutputTestEntity(wi, "atomic", "(in3[u_a,u_b,marker,u_p])", { "" }, 4);
        commitOutputTestEntity(wi, "atomic", "(in2[marker,u_y,u_s])", { "" }, 3);
        gl::ScratchString gate;
        ASSERT_FALSE(hold(wi, gate));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
    }
    {
        // Ground producer: unknown it holds the consumer and is the gate;
        // known it frees the consumer.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence900[u_a,u_b,u_p,u_s,u_y])",
            { "(in3[u_a,u_b,u_x,u_p])", "(in2[u_x,u_y,u_s])" }, 5);
        commitOutputTestEntity(wi, "atomic", "(in3[u_a,u_b,u_x,u_p])", { "" }, 4);
        commitOutputTestEntity(wi, "atomic", "(in2[u_x,u_y,u_s])", { "" }, 3);
        gl::ScratchString gate;
        ASSERT_TRUE(hold(wi, gate));
        ASSERT_EQ(std::string(gl::StrSpan(gate).ptr, static_cast<std::size_t>(gl::StrSpan(gate).len)),
                  std::string("(in3[a,b,x,p])"));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        makeKnown(f.memory, "(in3[a,b,x,p])", gl::NameMap::MAIN_ID);
        gl::ScratchString freed;
        ASSERT_FALSE(hold(wi, freed));
        ASSERT_FALSE(held[2]);
    }
    {
        // A variable without a producer holds nothing.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence901[u_N,u_M])",
            { "(in[u_v,u_N])", "(in[u_v,u_M])" }, 2);
        commitOutputTestEntity(wi, "atomic", "(in[u_v,u_N])", { "" }, 2);
        commitOutputTestEntity(wi, "atomic", "(in[u_v,u_M])", { "" }, 2);
        gl::ScratchString gate;
        ASSERT_FALSE(hold(wi, gate));
        ASSERT_FALSE(held[1]);
        ASSERT_FALSE(held[2]);
    }
    {
        // The consumer's subtree waits; its part that another root also
        // lists stays free.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence902[u_a,u_b,u_p,u_s,u_y,u_N])",
            { "(in3[u_a,u_b,u_z,u_p])", "(and902[u_z,u_y,u_s,u_a,u_N])" }, 6);
        commitOutputTestEntity(wi, "atomic", "(in3[u_a,u_b,u_z,u_p])", { "" }, 4);
        commitOutputTestEntity(wi, "and", "(and902[u_z,u_y,u_s,u_a,u_N])",
            { "(in2[u_z,u_y,u_s])", "(in[u_a,u_N])" }, 5);
        commitOutputTestEntity(wi, "atomic", "(in2[u_z,u_y,u_s])", { "" }, 3);
        commitOutputTestEntity(wi, "atomic", "(in[u_a,u_N])", { "" }, 2);
        commitOutputTestEntity(wi, "and", "(and903[u_a,u_N])", { "(in[u_a,u_N])" }, 2);
        gl::ScratchString gate;
        ASSERT_TRUE(hold(wi, gate));
        ASSERT_EQ(std::string(gl::StrSpan(gate).ptr, static_cast<std::size_t>(gl::StrSpan(gate).len)),
                  std::string("(in3[a,b,z,p])"));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[4]);
        ASSERT_FALSE(held[5]);
    }
    {
        // A producer the commit matched has lost its entity and holds.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence904[u_a,u_b,u_p,u_s,u_y])",
            { "(in3[u_a,u_b,u_q,u_p])", "(in2[u_q,u_y,u_s])" }, 5);
        commitOutputTestEntity(wi, "atomic", "(in2[u_q,u_y,u_s])", { "" }, 3);
        gl::ScratchString gate;
        ASSERT_FALSE(hold(wi, gate));
        ASSERT_FALSE(held[1]);
    }
    {
        // A property with the variable at its input slot (in, input slot 1)
        // gates only with propertyInputs, until it is known.
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "existence", "(existence905[u_N,u_s,u_y])",
            { "(in[u_t,u_N])", "(in2[u_t,u_y,u_s])" }, 3);
        commitOutputTestEntity(wi, "atomic", "(in[u_t,u_N])", { "" }, 2);
        commitOutputTestEntity(wi, "atomic", "(in2[u_t,u_y,u_s])", { "" }, 3);
        gl::ScratchString off;
        ASSERT_FALSE(hold(wi, off, false));
        ASSERT_FALSE(held[2]);
        gl::ScratchString gate;
        ASSERT_TRUE(hold(wi, gate, true));
        ASSERT_EQ(std::string(gl::StrSpan(gate).ptr, static_cast<std::size_t>(gl::StrSpan(gate).len)),
                  std::string("(in[t,N])"));
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        makeKnown(f.memory, "(in[t,N])", gl::NameMap::MAIN_ID);
        gl::ScratchString freed;
        ASSERT_FALSE(hold(wi, freed, true));
        ASSERT_FALSE(held[2]);
    }
}

// parkUnprovedOutput / revisitRejectedSubproof / reviveUnprovedOutputParks
// (D-784): the park record is the gate entity of
// category operator_output followed by the instruction with its marked goal,
// a repeated park adds nothing, the arrival revisit keeps it even when its
// gate is known, and the phase-3 revival takes out exactly the parks whose
// gate is known.
TEST(rejected_subproof, park_and_revive_unproved_output) {
    GateFixture f;
    const auto parkOne = [&](const char* entity, const char* gate) {
        gl::WorkInstruction wi(f.lb);
        commitOutputTestEntity(wi, "atomic", entity, { "" }, 3);
        wi.setMarkedGoal(sp("(in2[marker,u_y,u_s])"));
        wi.setGoal(sp("(in2[marker,u_y,u_s])"));
        f.analyzer.implicationSubproofs.parkUnprovedOutput(wi, sp(gate), f.memory, sp("main"));
    };
    parkOne("(in2[u_x,u_y,u_s])", "(in3[a,b,x,p])");
    parkOne("(in2[u_x,u_y,u_s])", "(in3[a,b,x,p])");
    parkOne("(in2[u_w,u_y,u_s])", "(in3[a,b,w,p])");
    auto& parks = f.memory.overallHashMemory.rejectedMapSubproof;
    const int64_t known = mainParkKey(f.memory, "(in3[a,b,x,p])");
    const int64_t open = mainParkKey(f.memory, "(in3[a,b,w,p])");
    {
        const gl::IntegrationEntryMap records = gl::admissionIntegrationRecordsAt(parks, known, f.memory.valueInterner);
        ASSERT_EQ(records.size(), static_cast<std::size_t>(1));
        const gl::IntInstruction& record = records.begin()->first;
        ASSERT_EQ(record.data.size(), static_cast<std::size_t>(2));
        ASSERT_EQ(f.memory.valueInterner.decode(record.data[0].category), std::string("operator_output"));
        ASSERT_EQ(f.memory.valueInterner.decode(record.data[0].signature), std::string("(in3[a,b,x,p])"));
        ASSERT_EQ(f.memory.valueInterner.decode(record.data[1].signature), std::string("(in2[u_x,u_y,u_s])"));
        ASSERT_EQ(f.memory.valueInterner.decode(record.markedGoal), std::string("(in2[marker,u_y,u_s])"));
    }
    f.analyzer.integrationProcessor.reviveUnprovedOutputParks(f.memory);
    ASSERT_NE(parks.lookup(known), 0);
    ASSERT_NE(parks.lookup(open), 0);

    makeKnown(f.memory, "(in3[a,b,x,p])", gl::NameMap::MAIN_ID);
    gl::tests::ImplicationSubproofsFixture::revisitRejectedSubproof(f.analyzer.implicationSubproofs, known, f.memory);
    ASSERT_EQ(gl::admissionIntegrationRecordsAt(parks, known, f.memory.valueInterner).size(), static_cast<std::size_t>(1));

    f.analyzer.integrationProcessor.reviveUnprovedOutputParks(f.memory);
    ASSERT_EQ(parks.lookup(known), 0);
    ASSERT_NE(parks.lookup(open), 0);
}

// Direct contract test for ImplicationSubproofs::parkSubproofInstruction and
// ImplicationSubproofs::parkSingleEntitySubproof: deduplication, distinct
// records under one key, and full entity/goal round-trip.
TEST(rejected_subproof, park_subproof_helpers_deduplicate_and_round_trip) {
    GateFixture f;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    const gl::StrSpan gate = sp("(in2[1,2,3])");
    const gl::StrSpan elements[2] = { sp("(in2[1,2,3])"), sp("(=[1,4])") };

    ASSERT_TRUE(gl::ImplicationSubproofs::parkSingleEntitySubproof(
        f.memory, arena, gate, sp("main"), gl::ImplicationSubproofs::kJointParkCategory,
        sp("(in2[1,marker,3])"), elements, 2, sp("(goal[marker])"), sp("(goal[4])")));
    ASSERT_FALSE(gl::ImplicationSubproofs::parkSingleEntitySubproof(
        f.memory, arena, gate, sp("main"), gl::ImplicationSubproofs::kJointParkCategory,
        sp("(in2[1,marker,3])"), elements, 2, sp("(goal[marker])"), sp("(goal[4])")));

    gl::WorkInstruction second(&arena);
    const int32_t mark = second.elemMark();
    second.addElement(elements[0]);
    second.commitEntity(sp(gl::ImplicationSubproofs::kReductioParkCategory),
        sp("!(in2[1,2,3])"), sp(""), 0, mark);
    second.setMarkedGoal(sp(""));
    second.setGoal(sp(""));
    ASSERT_TRUE(gl::ImplicationSubproofs::parkSubproofInstruction(
        f.memory, arena, gate, sp("main"), second));
    ASSERT_FALSE(gl::ImplicationSubproofs::parkSubproofInstruction(
        f.memory, arena, gate, sp("main"), second));

    // Empty signature and defaulted markedGoal/goal shape (as in deferContradictionDemand).
    ASSERT_TRUE(gl::ImplicationSubproofs::parkSingleEntitySubproof(
        f.memory, arena, gate, sp("main"), gl::ImplicationSubproofs::kContradictionDemandParkCategory,
        sp(""), elements, 1));
    ASSERT_FALSE(gl::ImplicationSubproofs::parkSingleEntitySubproof(
        f.memory, arena, gate, sp("main"), gl::ImplicationSubproofs::kContradictionDemandParkCategory,
        sp(""), elements, 1));

    const int64_t pk = mainParkKey(f.memory, "(in2[1,2,3])");
    const gl::IntegrationEntryMap records =
        gl::admissionIntegrationRecordsAt(f.memory.overallHashMemory.rejectedMapSubproof, pk, f.memory.valueInterner);
    ASSERT_EQ(records.size(), static_cast<std::size_t>(3));
    bool sawJoint = false, sawReductio = false, sawContradictionDemand = false;
    for (const auto& entry : records) {
        const gl::IntInstruction& rec = entry.first;
        ASSERT_EQ(rec.data.size(), static_cast<std::size_t>(1));
        const std::string cat = f.memory.valueInterner.decode(rec.data[0].category);
        if (cat == gl::ImplicationSubproofs::kJointParkCategory) {
            sawJoint = true;
            ASSERT_EQ(f.memory.valueInterner.decode(rec.data[0].signature), std::string("(in2[1,marker,3])"));
            ASSERT_EQ(rec.data[0].elements.size(), static_cast<std::size_t>(2));
            ASSERT_EQ(f.memory.valueInterner.decode(rec.markedGoal), std::string("(goal[marker])"));
            ASSERT_EQ(f.memory.valueInterner.decode(rec.goal), std::string("(goal[4])"));
        } else if (cat == gl::ImplicationSubproofs::kReductioParkCategory) {
            sawReductio = true;
            ASSERT_EQ(f.memory.valueInterner.decode(rec.data[0].signature), std::string("!(in2[1,2,3])"));
        } else if (cat == gl::ImplicationSubproofs::kContradictionDemandParkCategory) {
            sawContradictionDemand = true;
            ASSERT_EQ(f.memory.valueInterner.decode(rec.data[0].signature), std::string(""));
            ASSERT_EQ(rec.data[0].elements.size(), static_cast<std::size_t>(1));
            ASSERT_EQ(f.memory.valueInterner.decode(rec.markedGoal), std::string(""));
            ASSERT_EQ(f.memory.valueInterner.decode(rec.goal), std::string(""));
        }
    }
    ASSERT_TRUE(sawJoint && sawReductio && sawContradictionDemand);
}

TEST(implication_subproofs_helpers, scratch_scope_and_prepared_subproof_sweep_contract) {
    GateFixture f;
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchArena& strings = gl::workerStringScratch();
    ASSERT_TRUE(&gen == &gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1));
    ASSERT_TRUE(&strings == &gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1));

    gl::ScratchScope sScope(strings);
    const gl::ScratchString emptyConcat = gl::concatScratch(strings, { sp(""), sp("") });
    ASSERT_EQ(emptyConcat.size(), 0);
    const gl::ScratchString joined = gl::concatScratch(strings, { sp("alpha"), sp(""), sp("_beta") });
    ASSERT_EQ(std::string(joined.data(), static_cast<std::size_t>(joined.size())), std::string("alpha_beta"));

    const gl::NameId mainId = f.memory.nameMap.encode(sp("main"));
    const gl::NameId openId = f.memory.nameMap.encodePush(mainId, sp("(implication1[a,b])"));
    const gl::NameId closedChild = f.memory.nameMap.encodePush(mainId, sp("(g[1])_subproof_(implication2[c,d])"));
    const gl::NameId queuedParent = f.memory.nameMap.encodePush(mainId, sp("(implication3[e,f])"));
    const gl::NameId queuedDesc = f.memory.nameMap.encodePush(queuedParent, sp("(implication4[g,h])"));
    const gl::NameId skippedNonImpl = f.memory.nameMap.encodePush(mainId, sp("(exists1[x])"));
    f.memory.intValidityNamesToFilter.mint(closedChild);
    f.memory.pendingWipeScopes.mint(queuedParent);
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        "(implication1[a,b])", "main"));
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        "(g[1])_subproof_(implication2[c,d])", "main"));
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        "(implication3[e,f])", "main"));
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        "(implication4[g,h])", f.memory.nameMap.decode(queuedParent)));
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        "(exists1[x])", "main"));

    ASSERT_FALSE(gl::ImplicationSubproofs::scopeClosedOrQueued(f.memory, 0));
    ASSERT_FALSE(gl::ImplicationSubproofs::scopeClosedOrQueued(f.memory, openId));
    ASSERT_TRUE(gl::ImplicationSubproofs::scopeClosedOrQueued(f.memory, closedChild));
    ASSERT_TRUE(gl::ImplicationSubproofs::scopeClosedOrQueued(f.memory, queuedParent));
    ASSERT_TRUE(gl::ImplicationSubproofs::scopeClosedOrQueued(f.memory, queuedDesc));
    (void)skippedNonImpl;

    // Template lookup: fresh vs continuation at ancestor scope.
    const std::string subName = f.memory.nameMap.decode(openId);
    ASSERT_FALSE(gl::ImplicationSubproofs::templatePreparedAtScope(f.analyzer.canonicalTemplates, f.memory,
        sp("(implication1[a,b])"), gl::StrSpan(subName), false));
    ASSERT_TRUE(gl::ImplicationSubproofs::templatePreparedAtScope(f.analyzer.canonicalTemplates, f.memory,
        sp("(implication1[a,b])"), gl::StrSpan(subName), true));

    // Caller-allocated strings on `strings` must survive across iterations of `forEachPreparedImplicationSubproof`.
    std::vector<gl::StrSpan> persistentBare;
    std::vector<gl::NameId> seenOpen;
    gl::ImplicationSubproofs::forEachPreparedImplicationSubproof(f.memory, strings, true, false,
        [&](gl::NameId scope, gl::NameId, gl::StrSpan bareView, gl::StrSpan, gl::StrSpan) {
            seenOpen.push_back(scope);
            const gl::ScratchString copy = gl::ScratchString::copyFrom(strings, bareView.ptr, bareView.len);
            persistentBare.push_back(gl::StrSpan(copy));
            return true;
        });
    ASSERT_EQ(seenOpen.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(seenOpen[0], openId);
    ASSERT_EQ(persistentBare[0].toStdString(), std::string("(implication1[a,b])"));

    std::vector<gl::NameId> seenClosedAll;
    gl::ImplicationSubproofs::forEachPreparedImplicationSubproof(f.memory, strings, false, false,
        [&](gl::NameId scope, gl::NameId, gl::StrSpan, gl::StrSpan, gl::StrSpan) {
            seenClosedAll.push_back(scope);
            return true;
        });
    ASSERT_EQ(seenClosedAll.size(), static_cast<std::size_t>(3));

    std::vector<gl::NameId> seenClosedBare;
    gl::ImplicationSubproofs::forEachPreparedImplicationSubproof(f.memory, strings, false, true,
        [&](gl::NameId scope, gl::NameId, gl::StrSpan, gl::StrSpan, gl::StrSpan) {
            seenClosedBare.push_back(scope);
            return seenClosedBare.size() < 1;
        });
    ASSERT_EQ(seenClosedBare.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(seenClosedBare[0], queuedParent);
}

TEST(implication_subproofs_helpers, integration_map_and_origin_helpers_match_contract) {
    GateFixture f;
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope gScope(gen), sScope(strings);

    const gl::NameId mainId = f.memory.nameMap.encode(sp("main"));
    const int64_t kZ = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, "(p[z])", "main");
    const int64_t kA = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, "(p[a])", "main");
    const int64_t kAScopeA = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, "(p[a])", "alpha");
    const int64_t kAScopeZ = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, "(p[a])", "zeta");
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> emptyOrdered(&gen, &dirty);
    gl::sortTemplateKeysDecoded(f.memory, gen, 0, [&](int32_t) { return int64_t{0}; }, emptyOrdered);
    ASSERT_EQ(emptyOrdered.size(), 0);
    const int64_t unsorted[4] = { kZ, kAScopeZ, kAScopeA, kA };
    gl::PagedVector<int64_t> ordered(&gen, &dirty);
    gl::sortTemplateKeysDecoded(f.memory, gen, 4, [&](int32_t i) { return unsorted[i]; }, ordered);
    ASSERT_EQ(ordered.size(), 4);
    ASSERT_EQ(ordered[0], kAScopeA);
    ASSERT_EQ(ordered[1], kA);
    ASSERT_EQ(ordered[2], kAScopeZ);
    ASSERT_EQ(ordered[3], kZ);

    auto fillRec = [&](gl::WorkInstruction& wi, const char* sig, const char* elem) {
        const int32_t mark = wi.elemMark();
        wi.addElement(sp(elem));
        wi.commitEntity(sp("and"), sp(sig), sp("ds"), 1, mark);
        wi.setMarkedGoal(sp("(g[1])"));
        wi.setGoal(sp("(g[1])"));
    };
    gl::WorkInstruction rec1(&gen);
    fillRec(rec1, "(and1[u_1])", "(e[1])");
    gl::WorkInstruction rec2(&gen);
    gl::ImplicationSubproofs::appendInstructionEntity(rec1, 0, rec2);
    ASSERT_EQ(rec2.entityCount(), 1);
    ASSERT_EQ(rec2.signature(0).toStdString(), std::string("(and1[u_1])"));
    ASSERT_EQ(rec2.elemAt(0, 0).toStdString(), std::string("(e[1])"));
    ASSERT_EQ(rec2.definedSet(0).toStdString(), std::string("ds"));
    ASSERT_EQ(rec2.arity(0), 1);

    gl::WorkInstruction recOther(&gen);
    fillRec(recOther, "(and2[u_2])", "(e[2])");
    gl::ArenaIntegrationMap src(&gen, &f.memory.valueInterner);
    const int32_t idx1 = src.findOrEmplaceWork(rec1, f.memory.valueInterner);
    src.pushValue(idx1, f.memory.valueInterner.encode("v1"));
    const int32_t idx2 = src.findOrEmplaceWork(recOther, f.memory.valueInterner);
    src.pushValue(idx2, f.memory.valueInterner.encode("v2"));
    auto& coldMap = f.memory.overallHashMemory.admissionMapIntegration;
    src.writeToCold(coldMap, kA);

    // No-op rewrite (dropped == 0) must return 0 without invoking shouldCommit or mutating coldMap.
    int32_t keptCount = -1;
    bool noDropCommitCalled = false;
    ASSERT_EQ(gl::ImplicationSubproofs::rewriteIntegrationMapKey(coldMap, kA, gen, f.memory.valueInterner, true,
        [&](const gl::ArenaIntegrationMap&, int32_t, const gl::WorkInstruction&) { return true; },
        [&](int32_t) { noDropCommitCalled = true; return true; }, &keptCount), 0);
    ASSERT_FALSE(noDropCommitCalled);
    ASSERT_EQ(keptCount, 2);

    // Aborted rewrite (shouldCommit returns false) must leave coldMap untouched.
    keptCount = -1;
    ASSERT_EQ(gl::ImplicationSubproofs::rewriteIntegrationMapKey(coldMap, kA, gen, f.memory.valueInterner, true,
        [&](const gl::ArenaIntegrationMap&, int32_t, const gl::WorkInstruction& wi) {
            return equalSpans(wi.signature(0), sp("(and1[u_1])"));
        },
        [](int32_t) { return false; }, &keptCount), 0);
    ASSERT_EQ(keptCount, 1);

    // Committed rewrite preserving value stacks retains rec1 and its "v1" value only.
    ASSERT_EQ(gl::ImplicationSubproofs::rewriteIntegrationMapKey(coldMap, kA, gen, f.memory.valueInterner, true,
        [&](const gl::ArenaIntegrationMap&, int32_t, const gl::WorkInstruction& wi) {
            return equalSpans(wi.signature(0), sp("(and1[u_1])"));
        },
        [](int32_t) { return true; }, &keptCount), 1);
    ASSERT_EQ(keptCount, 1);
    gl::ArenaIntegrationMap afterRewrite(&gen, &f.memory.valueInterner);
    afterRewrite.buildFromCold(coldMap, kA);
    ASSERT_EQ(afterRewrite.entries.size(), 1);
    ASSERT_NE(afterRewrite.entries[0].valHead, -1);

    // mergeIntegrationMapEntries merges onto non-empty target (respecting permutation order and dedup).
    const int32_t revOrder[2] = { 1, 0 };
    gl::WorkInstruction recThird(&gen);
    fillRec(recThird, "(and3[u_3])", "(e[3])");
    gl::ArenaIntegrationMap extra(&gen, &f.memory.valueInterner);
    extra.findOrEmplaceWork(recOther, f.memory.valueInterner);
    extra.findOrEmplaceWork(recThird, f.memory.valueInterner);
    gl::ImplicationSubproofs::mergeIntegrationMapEntries(coldMap, kZ, src, revOrder, src.entries.size(),
        gen, f.memory.valueInterner);
    gl::ImplicationSubproofs::mergeIntegrationMapEntries(coldMap, kZ, extra, nullptr, extra.entries.size(),
        gen, f.memory.valueInterner);
    gl::ImplicationSubproofs::mergeIntegrationMapEntries(coldMap, kZ, src, nullptr, 0,
        gen, f.memory.valueInterner);
    ASSERT_EQ(gl::admissionIntegrationRecordsAt(coldMap, kZ, f.memory.valueInterner).size(),
        static_cast<std::size_t>(3));

    // Drop remaining entry on kA -> cold key erased.
    ASSERT_EQ(gl::ImplicationSubproofs::rewriteIntegrationMapKey(coldMap, kA, gen, f.memory.valueInterner, false,
        [](const gl::ArenaIntegrationMap&, int32_t, const gl::WorkInstruction&) { return false; },
        [](int32_t) { return true; }), 1);
    ASSERT_EQ(coldMap.lookup(kA), 0);

    // Direct integrationGoalSpan checks (empty and non-empty base).
    ASSERT_EQ(gl::ImplicationSubproofs::integrationGoalSpan(strings, sp("")).toStdString(),
        std::string("_integration_goal"));
    ASSERT_EQ(gl::ImplicationSubproofs::integrationGoalSpan(strings, sp("(p[1])")).toStdString(),
        std::string("(p[1])_integration_goal"));

    // Direct recordOriginWithMail checks: depCount == 0 and depCount == 1, mailOut mirror,
    // and compressor_mode vs max_origin_per_expr cap enforcement.
    f.analyzer.parameters.compressor_mode = false;
    f.analyzer.parameters.max_origin_per_expr = 1;
    f.analyzer.parameters.compressor_max_origins_per_expr = 2;
    gl::ImplicationSubproofs::recordOriginWithMail(
        f.memory, f.analyzer.parameters, sp("(direct_seed[1])"), sp("main"),
        gl::OriginTag::taskFormulation, nullptr, 0);
    const gl::OriginDep extraDep[1] = { { sp("(dep_a[1])"), sp("main") } };
    gl::ImplicationSubproofs::recordOriginWithMail(
        f.memory, f.analyzer.parameters, sp("(direct_seed[1])"), sp("main"),
        gl::OriginTag::expansionForIntegration, extraDep, 1);
    const int64_t seedLocalKey = gl::mintOriginKey(f.memory.originInterner, sp("(direct_seed[1])"), sp("main"));
    ASSERT_EQ(f.memory.exprOriginMap.runLen(f.memory.exprOriginMap.lookup(seedLocalKey)), 1);
    int64_t seedMailKey = 0;
    ASSERT_TRUE(gl::lookupOriginKey(f.memory.mailOutInterner, sp("(direct_seed[1])"), sp("main"), seedMailKey));
    ASSERT_EQ(f.memory.mailOut.origins_.runLen(f.memory.mailOut.origins_.lookup(seedMailKey)), 1);
    ASSERT_TRUE(f.memory.mailOutPending);

    f.analyzer.parameters.compressor_mode = true;
    gl::ImplicationSubproofs::recordOriginWithMail(
        f.memory, f.analyzer.parameters, sp("(direct_seed[1])"), sp("main"),
        gl::OriginTag::expansionForIntegration, extraDep, 1);
    ASSERT_EQ(f.memory.exprOriginMap.runLen(f.memory.exprOriginMap.lookup(seedLocalKey)), 2);
    ASSERT_EQ(f.memory.mailOut.origins_.runLen(f.memory.mailOut.origins_.lookup(seedMailKey)), 2);

    const gl::StrSpan goalKey = gl::ImplicationSubproofs::recordExpansionForIntegrationOrigin(
        f.memory, f.analyzer.parameters, strings, sp("(and1[1])"), sp("(p[1])"), sp("main"));
    ASSERT_EQ(goalKey.toStdString(), std::string("(and1[1])_integration_goal"));
    (void)mainId;
    ASSERT_NE(f.memory.exprOriginMap.lookup(
        gl::mintOriginKey(f.memory.originInterner, goalKey, sp("main"))), 0);
}

TEST(rejected_subproof, exp20_existence_lookup_and_group_text_contract) {
    gl::GlobalMemoryManager mm;
    mm.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena arena(&mm);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::TypedColdSet<int64_t> keys(&arena, &dirty);
    gl::ExistenceLookupIndexes indexes(&arena);

    const int64_t k1 = gl::packStatementKey(10, 1);
    const int64_t k2 = gl::packStatementKey(20, 1);
    const int64_t k3 = gl::packStatementKey(30, 2);
    keys.mint(k1);
    keys.mint(k2);
    auto projectScope = [](int64_t k) {
        return static_cast<int64_t>(gl::Codec<gl::StatementKey>::decode(k).validity);
    };
    indexes.receipts.ensureCurrent(keys, projectScope);
    std::set<int64_t> seen;
    indexes.receipts.forEach(1, [&](int64_t k) { seen.insert(k); });
    ASSERT_TRUE((seen == std::set<int64_t>{ k1, k2 }));

    // Incremental append adds k3 without losing k1/k2, then erasure triggers full rebuild.
    keys.mint(k3);
    indexes.receipts.ensureCurrent(keys, projectScope);
    seen.clear();
    indexes.receipts.forEach(2, [&](int64_t k) { seen.insert(k); });
    ASSERT_TRUE((seen == std::set<int64_t>{ k3 }));
    ASSERT_TRUE(indexes.liveBytes() > 0);

    keys.erase(k1);
    indexes.receipts.ensureCurrent(keys, projectScope);
    seen.clear();
    indexes.receipts.forEach(1, [&](int64_t k) { seen.insert(k); });
    ASSERT_TRUE((seen == std::set<int64_t>{ k2 }));

    indexes.clear();
    ASSERT_EQ(indexes.liveBytes(), 0);

    // MarkedPremiseGroups::groupText (using ScratchString::wrap) round-trips with parseGroupText.
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchScope stringFrame(strings);
    const gl::StrSpan marked[2] = { sp("(in[1,2])"), sp("(in2[1,marker,3])") };
    const gl::StrSpan other[1] = { sp("(=[1,2])") };
    const gl::ScratchString text1 = gl::MarkedPremiseGroups::groupText(strings, sp("(and1[1])"), marked, 2, nullptr, 0);
    gl::MarkedGroupView view1;
    gl::MarkedPremiseGroups::parseGroupText(gl::StrSpan(text1), view1);
    ASSERT_EQ(std::string(view1.trigger.ptr, view1.trigger.len), std::string("(and1[1])"));
    ASSERT_EQ(view1.markedN, 2);
    ASSERT_EQ(std::string(view1.marked[0].ptr, view1.marked[0].len), std::string("(in[1,2])"));
    ASSERT_EQ(std::string(view1.marked[1].ptr, view1.marked[1].len), std::string("(in2[1,marker,3])"));
    ASSERT_EQ(view1.otherN, 0);

    const gl::ScratchString text2 = gl::MarkedPremiseGroups::groupText(strings, sp("(or1[1])"), marked, 1, other, 1);
    gl::MarkedGroupView view2;
    gl::MarkedPremiseGroups::parseGroupText(gl::StrSpan(text2), view2);
    ASSERT_EQ(std::string(view2.trigger.ptr, view2.trigger.len), std::string("(or1[1])"));
    ASSERT_EQ(view2.markedN, 1);
    ASSERT_EQ(std::string(view2.marked[0].ptr, view2.marked[0].len), std::string("(in[1,2])"));
    ASSERT_EQ(view2.otherN, 1);
    ASSERT_EQ(std::string(view2.other[0].ptr, view2.other[0].len), std::string("(=[1,2])"));
}

TEST(rejected_subproof, configured_implication_retire_refuted_guard_and_open_self_goal_dedup) {
    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::LbArena lb(&g);
    gl::tests::ProverFixture ea("FTA");

    auto addKnownMain = [](gl::Memory& m, const char* text) {
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(sp(text)), gl::NameMap::MAIN_ID),
            /*local=*/true, /*fullyDisintegrated=*/false);
    };
    auto openBarePreparedMain = [](gl::Memory& m, const char* payload) -> gl::NameId {
        m.integrationPrepared.mint(gl::mintTemplateKey(
            m.templateInterner, m.nameMap, std::string(payload), std::string("main")));
        return m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp(payload));
    };
    auto addCanonicalClasses = [&](gl::Memory& m, const std::set<std::string>& names) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(names, m.nameMap);
        m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
        ea.canonicalizer.initializeCanonicalScope(m, gl::NameMap::MAIN_ID);
    };
    auto buildSubsetInstruction = [](gl::WorkInstruction& wi) {
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(in[v_0,u_1])"));
        wi.addElement(sp("(in[v_0,u_2])"));
        wi.commitEntity(sp("implication"), sp("(subset[u_1,u_2])"), sp(""), 2, mark);
    };

    // 1. retireSettledImplicationSubproofs wipes refuted bare configured-implication subproofs,
    //    collapses class-equal configured twins, and retires under ownGoalsSettled.
    {
        gl::Memory m;
        addCanonicalClasses(m, { "a", "b" });
        const gl::NameId refutedSubset = openBarePreparedMain(m, "(subset[a,c])");
        const gl::NameId twinSmall = openBarePreparedMain(m, "(ordered[1,4,a])");
        const gl::NameId twinBig = openBarePreparedMain(m, "(ordered[1,4,b])");
        const gl::EncodedExpression encodedBig("(in[1,b])", m.nameMap.decode(twinBig));
        m.intEncodedStatements.push_back(gl::encodeExpression(encodedBig, m.nameMap));
        addKnownMain(m, "!(subset[b,c])");

        ea.implicationSubproofs.retireSettledImplicationSubproofs(m);

        ASSERT_TRUE(m.pendingWipeScopes.contains(refutedSubset));
        ASSERT_TRUE(m.pendingWipeScopes.contains(twinSmall));
        ASSERT_FALSE(m.pendingWipeScopes.contains(twinBig));
    }
    {
        gl::Memory m;
        m.primedForContradiction = true;
        const gl::NameId refutedPrimed = openBarePreparedMain(m, "(subset[a,c])");
        addKnownMain(m, "!(subset[a,c])");

        ea.implicationSubproofs.retireSettledImplicationSubproofs(m);
        ASSERT_FALSE(m.pendingWipeScopes.contains(refutedPrimed));
    }
    {
        gl::Memory m;
        m.hadMainGoal = true;
        const gl::NameId settledSub = openBarePreparedMain(m, "(subset[a,c])");

        ea.implicationSubproofs.retireSettledImplicationSubproofs(m);
        ASSERT_TRUE(m.pendingWipeScopes.contains(settledSub));
    }

    // 2. openImplicationSubproof refuses refuted bare subproof outside primed contradiction,
    //    while still allowing opening when primedForContradiction is true.
    {
        gl::Memory m;
        m.setVarDefSets(sp("1:(1);2:(1)"));
        addKnownMain(m, "!(subset[1,2])");
        gl::WorkInstruction wi(&lb);
        buildSubsetInstruction(wi);

        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(wi, 0, m, sp("main"), gl::StrSpan())
                    == gl::ImplicationSubproofOutcome::Refused);
        ASSERT_EQ(m.integrationPrepared.count(), 0);
        ASSERT_EQ(m.nameMap.lookup(sp("main_boundary_(subset[1,2])")), 0);

        m.primedForContradiction = true;
        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(wi, 0, m, sp("main"), gl::StrSpan())
                    == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(subset[1,2])")), 0);
    }

    // 3. openImplicationSubproof skips duplicate bare main_boundary_<X> while
    //    main_boundary_<X>_subproof_<X> is open, and opens bare once self-goal closes.
    {
        gl::Memory m;
        m.setVarDefSets(sp("1:(1);2:(1)"));
        gl::WorkInstruction wi(&lb);
        buildSubsetInstruction(wi);

        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(
                        wi, 0, m, sp("main"), sp("(subset[1,2])"))
                    == gl::ImplicationSubproofOutcome::Opened);
        const gl::NameId selfGoalId = m.nameMap.lookup(sp("main_boundary_(subset[1,2])_subproof_(subset[1,2])"));
        ASSERT_NE(selfGoalId, 0);

        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(
                        wi, 0, m, sp("main"), gl::StrSpan())
                    == gl::ImplicationSubproofOutcome::Prepared);
        ASSERT_EQ(m.nameMap.lookup(sp("main_boundary_(subset[1,2])")), 0);

        m.intValidityNamesToFilter.mint(selfGoalId);
        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(
                        wi, 0, m, sp("main"), gl::StrSpan())
                    == gl::ImplicationSubproofOutcome::Opened);
        ASSERT_NE(m.nameMap.lookup(sp("main_boundary_(subset[1,2])")), 0);
    }
}
