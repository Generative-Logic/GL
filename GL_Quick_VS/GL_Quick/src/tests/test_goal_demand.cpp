/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// Unit tests for the goal-driven operator demand
// (D-574): the two integration install
// kinds, the near-miss slot gate and its admission pass, the rule search on
// the shape of FTA2 row 8, the marked-head install, and the drain's routing
// of a near-miss record to the rule search; the goal shots of a flat rule
// (D-892): the shot slot gate, the marked-output predicate,
// the shot pass, the marked rule search and the drain's trigger.
#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"

#include "../prover.hpp"

#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief Install one implication into the block's overall hash memory
    ///        exactly as the door does.
    void install(gl::tests::ProverFixture& ea, const std::string& impl) {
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
            ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(impl), sp("main"));
    }

    /// @brief One marked-head implication the rule search reported.
    struct Variant {
        std::vector<std::string> key;
        std::string marked;
        std::string identity;
    };

    /// @brief Run the rule search for @p expression at @p validity and
    ///        collect what it reports.
    std::vector<Variant> search(gl::tests::ProverFixture& ea, const char* expression,
                                const char* validity) {
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(strings);
        std::vector<Variant> out;
        ea.integrationProcessor.forEachGoalDemandVariant(ea.body, sp(expression), sp(validity),
            strings, gen,
            [&](const gl::StrSpan* key, int32_t keyN, gl::StrSpan marked, gl::StrSpan identity) {
                Variant v;
                for (int32_t i = 0; i < keyN; ++i) v.key.push_back(key[i].toStdString());
                v.marked = marked.toStdString();
                v.identity = identity.toStdString();
                out.push_back(v);
            });
        return out;
    }

    /// @brief The rule data blobs of the join records in one pool of a
    ///        block's store, in record order (read through
    ///        `gl::LmvBlobView`).
    std::vector<std::vector<char>> poolRuleData(const gl::JoinRuleStore& store, int32_t pool) {
        std::vector<std::vector<char>> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, pool)) continue;
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            out.push_back(data);
        }
        return out;
    }

    /// @brief The goal-driven marker records (`isMarker`, justification
    ///        `goalDemand`) of one instance, by decoded value.
    std::vector<std::string> goalMarkers(gl::Memory& m, int32_t pool) {
        std::vector<std::string> values;
        for (const std::vector<char>& data : poolRuleData(m.joinRules, pool)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (!lmv.isMarker() || lmv.justification() != gl::RuleJustification::goalDemand) continue;
            values.push_back(m.ruleInterner.decode(lmv.valueId()));
        }
        return values;
    }

    /// @brief FTA2 row 8: an ordered sequence extended by an element no
    ///        smaller than its last entry stays ordered.
    const char* const kRowEight =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](sequence[1,4,2,9,11])(>[12](in2[9,12,11])(>[](ordered[1,4,11])"
        "(>[13](preorder[1,4,13,12])(>[14](appendToSequence[10,13,11,14])(ordered[1,4,14]))))))))";

    /// @brief The Peano fixture's synthetic compound `zzcomp` (a non-atomic
    ///        entity the near-miss gate accepts).
    void addCompound(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcomp"] =
            gl::LogicalEntity("existence",
                { "(in[w1,u_1])", "(in2[u_2,w1,u_3])" },
                "(zzcomp[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    }

    /// @brief The FTA fixture's synthetic shapes of row 1.6: the compound
    ///        operators `zzval` (as `placeVal`) and `zzop` (as `mac`) with
    ///        their output at slot 3, uniquely definable; `zzfun`, an
    ///        operator whose output is not; and the relation `zzcomp` (as
    ///        `adderEq`, no operator).
    void addShotShapes(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzval");
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzop");
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzfun", false);
        addCompound(ea);
    }

    /// @brief Rung 1.4b's shape: with r the predecessor of k (`in2[9,10,3]`),
    ///        p the value at r (`zzval[1,9,4,11]`), d and w the values of the
    ///        functions 4 and 5 at k, `zzop[p,d,w,e]` gives the value e at k.
    const char* const kShotRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](zzval[1,9,4,11])(>[12](in2[10,12,4])(>[13](in2[10,13,5])"
        "(>[14](zzop[11,12,13,14])(zzval[1,10,4,14])))))))";

    /// @brief The marker values of the shot variants (stamped `goalDemand`,
    ///        not ordis2 demands) in one instance, distinct.
    std::set<std::string> shotMarkers(gl::Memory& m, int32_t pool) {
        std::set<std::string> values;
        for (const std::vector<char>& data : poolRuleData(m.joinRules, pool)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.isMarker() && lmv.justification() == gl::RuleJustification::goalDemand && !lmv.ordis2Demand())
                values.insert(m.ruleInterner.decode(lmv.valueId()));
        }
        return values;
    }

} // namespace

// Integration and IntegrationFlat share the integration route; the local and
// external kinds do not.
TEST(goal_demand, install_kinds_split_into_two_integration_kinds) {
    ASSERT_TRUE(gl::isIntegrationInstallKind(gl::RuleInstallKind::Integration));
    ASSERT_TRUE(gl::isIntegrationInstallKind(gl::RuleInstallKind::IntegrationFlat));
    ASSERT_FALSE(gl::isIntegrationInstallKind(gl::RuleInstallKind::Local));
    ASSERT_FALSE(gl::isIntegrationInstallKind(gl::RuleInstallKind::External));
}

// The shared subset test: an argument is fixed by another non-anchor premise
// or by an anchor slot (D-287); at least one argument must come from a
// substantive premise.
TEST(goal_demand, slot_arguments_bound_by_others_matrix) {
    gl::tests::ProverFixture ea("Peano");
    const std::string anchor = "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])";
    const std::string b1 = "(in3[u_1,u_4,u_10,u_5])";
    const std::string b2 = "(in3[u_12,u_9,u_11,u_5])";
    const std::string b3 = "(in2[u_10,u_12,u_5])";
    const auto bound = [&](const std::string& slot) {
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(slot) };
        return ea.admissionPolicy.slotArgumentsBoundByOthers(key, 5, 4);
    };
    ASSERT_TRUE(bound("(zzcomp[u_1,u_4,u_10,u_12])"));
    // u_6 is an anchor slot: ground by construction.
    ASSERT_TRUE(bound("(zzcomp[u_1,u_4,u_10,u_6])"));
    // Anchor slots alone: no substantive binder.
    ASSERT_FALSE(bound("(zzcomp[u_2,u_3,u_6,u_2])"));
    // u_77 is named nowhere else.
    ASSERT_FALSE(bound("(zzcomp[u_1,u_4,u_10,u_77])"));
}

// The near-miss gate: a positive compound premise, never the anchor or an
// atomic premise, every argument fixed, and at least four other non-anchor
// premises beside it.
TEST(goal_demand, near_miss_slot_gate_matrix) {
    gl::tests::ProverFixture ea("Peano");
    addCompound(ea);
    const std::string anchor = "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])";
    const std::string b1 = "(in3[u_1,u_4,u_10,u_5])";
    const std::string b2 = "(in3[u_12,u_9,u_11,u_5])";
    const std::string b3 = "(in2[u_10,u_12,u_5])";
    const std::string b4 = "(in2[u_9,u_13,u_5])";
    const std::string slot = "(zzcomp[u_1,u_4,u_10,u_12])";
    {   // Four others: qualifies; the anchor and an atomic premise never do.
        const gl::StrSpan key[6] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(b4), gl::StrSpan(slot) };
        ASSERT_TRUE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 5));
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 0));
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 1));
    }
    {   // Three others: below the floor.
        const gl::StrSpan key[5] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(slot) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 5, 4));
    }
    {   // A negated compound is no missing premise to demand.
        const std::string negated = "!(zzcomp[u_1,u_4,u_10,u_12])";
        const gl::StrSpan key[6] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(b4), gl::StrSpan(negated) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 5));
    }
    {   // An argument no other premise fixes.
        const std::string open = "(zzcomp[u_1,u_4,u_10,u_77])";
        const gl::StrSpan key[6] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(b4), gl::StrSpan(open) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 5));
    }
}

// The near-miss pass on the shape of I4's flat rule: with the flag, the
// qualifying slots `sequence` and `ordered` install demand variants stamped
// `goalDemand`; without it, none. `primeseq` and `fold` hold arguments only
// the head names, so they stay out.
TEST(goal_demand, near_miss_pass_installs_goal_demand_variants) {
    const std::vector<std::string> keyText = {
        "(in[pi_1,u_1])",
        "(sequence[u_1,u_4,u_2,pi_1,pi_2])",
        "(primeseq[u_1,u_4,u_5,u_6,u_7,pi_2])",
        "(ordered[u_1,u_4,pi_2])",
        "(fold[u_1,u_3,u_4,u_5,pi_2,u_2,pi_1,u_9])" };
    const auto demandHeads = [&](bool goalNearMiss) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.minLenLongKey = 100;
        gl::Memory m;
        std::vector<std::string> heads;
        if (m.nameMap.encode("main") != gl::NameMap::MAIN_ID) return heads;
        gl::StrSpan key[5];
        for (int32_t i = 0; i < 5; ++i) key[i] = gl::StrSpan(keyText[static_cast<std::size_t>(i)]);
        ea.admissionMarkers.makeNormalizedKeysForAdmission(key, 5, m.joinRules, gl::JoinRuleStore::kPoolAll, m.nameMap,
            m.ruleInterner, sp("(hasPrimeFactorization[u_1,u_3,u_4,u_5,u_2,u_6,u_7,u_9])"),
            /*minNumOperatorsKey=*/100, sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0, nullptr,
            gl::RuleIndexOp{}, nullptr, /*integrationJustified=*/true, goalNearMiss);
        for (const std::vector<char>& data : poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalDemand) continue;
            heads.push_back(gl::extractExpressionSpan(
                gl::StrSpan(m.ruleInterner.decode(lmv.valueId()))).toStdString()
                + (lmv.ordis2Demand() ? "" : "!kind"));
        }
        return heads;
    };
    const std::vector<std::string> on = demandHeads(true);
    ASSERT_FALSE(on.empty());
    bool sawSequence = false;
    bool sawOrdered = false;
    for (const std::string& h : on) {
        ASSERT_TRUE(h == "sequence" || h == "ordered");
        sawSequence = sawSequence || h == "sequence";
        sawOrdered = sawOrdered || h == "ordered";
    }
    ASSERT_TRUE(sawSequence);
    ASSERT_TRUE(sawOrdered);
    ASSERT_TRUE(demandHeads(false).empty());
}

// The rule search on FTA2 row 8 for the missing `(ordered[1,4,G])`: the head
// binds 1, 4 and G; each `in2` premise's output is open and its other
// arguments are fixed by four positive premises without that output, so both
// are reported; `appendToSequence` is not, since the head fixes its output.
TEST(goal_demand, rule_search_binds_row_eight_and_reports_its_open_operators) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    install(ea, kRowEight);
    const std::vector<Variant> found = search(ea, "(ordered[1,4,G])", "main");
    ASSERT_EQ(found.size(), static_cast<std::size_t>(2));

    const std::string anchor = "(AnchorFTA[u_1,2,3,u_4,5,6,7,8])";
    ASSERT_EQ(found[0].marked, std::string("10"));
    ASSERT_TRUE((found[0].key == std::vector<std::string>{ anchor,
        "(sequence[u_1,u_4,2,9,11])", "(in2[9,12,11])", "(ordered[u_1,u_4,11])",
        "(preorder[u_1,u_4,13,12])", "(in2[9,10,3])" }));
    ASSERT_EQ(found[0].identity, std::string(
        "(>[2,3,5,6,7,8](AnchorFTA[u_1,2,3,u_4,5,6,7,8])(>[9,11](sequence[u_1,u_4,2,9,11])"
        "(>[12](in2[9,12,11])(>[](ordered[u_1,u_4,11])(>[13](preorder[u_1,u_4,13,12])"
        "(in2[9,marker,3]))))))"));

    ASSERT_EQ(found[1].marked, std::string("12"));
    ASSERT_TRUE((found[1].key == std::vector<std::string>{ anchor,
        "(in2[9,10,3])", "(sequence[u_1,u_4,2,9,11])", "(ordered[u_1,u_4,11])",
        "(appendToSequence[10,13,11,u_G])", "(in2[9,12,11])" }));
    ASSERT_EQ(found[1].identity, std::string(
        "(>[2,3,5,6,7,8](AnchorFTA[u_1,2,3,u_4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](sequence[u_1,u_4,2,9,11])(>[](ordered[u_1,u_4,11])"
        "(>[13](appendToSequence[10,13,11,u_G])(in2[9,marker,11]))))))"));

    // A head of the other sign, or another operator, is no candidate.
    ASSERT_TRUE(search(ea, "!(ordered[1,4,G])", "main").empty());
    ASSERT_TRUE(search(ea, "(primeseq[1,4,5,6,7,G])", "main").empty());
}

// The rule search reports nothing for rules that miss its conditions: three
// positive premises beside the operator premise, an operator output the head
// fixes, and no operator premise at all.
TEST(goal_demand, rule_search_skips_rules_outside_its_conditions) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    // Three present premises beside each in2 premise.
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](sequence[1,4,2,9,11])(>[12](in2[9,12,11])"
        "(>[13,14](appendToSequence[10,13,11,14])(ordered[1,4,14]))))))");
    // The one operator premise outputs the head's argument.
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,11](sequence[1,4,2,9,11])"
        "(>[](ordered[1,4,11])(>[](in[9,1])(>[13](preorder[1,4,13,9])"
        "(>[14](appendToSequence[9,13,11,14])(ordered[1,4,14])))))))");
    // No operator premise.
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,11](sequence[1,4,2,9,11])"
        "(>[](ordered[1,4,11])(>[](in[9,1])(>[10,12](sequence[1,4,2,10,12])"
        "(>[](in[10,1])(ordered[1,4,12])))))))");
    ASSERT_TRUE(search(ea, "(ordered[1,4,G])", "main").empty());
}

// The marked-head install writes one goal-driven marker family into each of
// the three integration instances, owned by the identity at its scope.
TEST(goal_demand, install_writes_the_marker_into_the_three_instances) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    const std::string p1 = "(in3[1,u_4,2,u_5])";
    const std::string p2 = "(in3[2,u_4,3,u_5])";
    const std::string p3 = "(in[1,u_1])";
    const std::string p4 = "(in[2,u_1])";
    const std::string op = "(in2[3,4,u_6])";
    const gl::StrSpan key[5] = { gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3),
                                 gl::StrSpan(p4), gl::StrSpan(op) };
    const char* identity = "(>[1,2,3](in3[1,u_4,2,u_5])(in2[3,marker,u_6]))";
    ea.hashRuleInstaller.installGoalDemandVariant(m, key, 5, sp("4"), sp(identity), sp("main"));
    const int32_t pools[3] = {
        gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal, gl::JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) {
        const std::vector<std::string> markers = goalMarkers(m, pool);
        ASSERT_FALSE(markers.empty());
        for (const std::string& v : markers) {
            ASSERT_TRUE(v.rfind("(in2[", 0) == 0);
            ASSERT_TRUE(v.find("marker") != std::string::npos);
        }
        for (const std::vector<char>& data : poolRuleData(m.joinRules, pool)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalDemand) continue;
            ASSERT_EQ(lmv.originalImplicationId(), m.ruleInterner.encode(identity));
            ASSERT_EQ(lmv.validityId(), gl::NameMap::MAIN_ID);
            ASSERT_FALSE(lmv.ordis2Demand());
        }
    }
}

// The drain hands a near-miss record to the rule search instead of the
// OR-demand map; the search installs row 8's two marked-head implications
// once, and a repeated near-miss installs nothing more.
TEST(goal_demand, drain_routes_a_near_miss_and_installs_each_implication_once) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    gl::Memory& m = ea.body;
    install(ea, kRowEight);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto sealed = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
    };
    gl::Ordis2DemandRecord rec;
    rec.expression = sealed("(ordered[1,4,G])");
    rec.validityName = sealed("main");
    rec.sourceImplId = m.ruleInterner.encode("(>[]flatRule(=[9,9]))");
    rec.goalNearMiss = true;

    const auto markerCounts = [&]() {
        return std::vector<std::size_t>{ goalMarkers(m, gl::JoinRuleStore::kPoolAll).size(),
            goalMarkers(m, gl::JoinRuleStore::kPoolLocal).size(),
            goalMarkers(m, gl::JoinRuleStore::kPoolNewLocal).size() };
    };
    ASSERT_TRUE((markerCounts() == std::vector<std::size_t>{ 0, 0, 0 }));

    m.admissionKeysOrdis2.push_back(rec);
    ea.admissionMemory.drainAdmissionKeysOrdis2(m);
    m.admissionKeysOrdis2.clear();
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 2);
    const std::vector<std::size_t> afterFirst = markerCounts();
    for (std::size_t c : afterFirst) ASSERT_TRUE(c > 0);
    // Both marked heads are in2 with the marker in the output slot.
    for (const std::string& v : goalMarkers(m, gl::JoinRuleStore::kPoolAll)) {
        ASSERT_TRUE(v.rfind("(in2[", 0) == 0);
        ASSERT_TRUE(v.find(",marker,") != std::string::npos);
    }
    // No OR demand: the expression has no entry in the OR-demand map.
    int64_t pk = 0;
    ASSERT_FALSE(gl::lookupTemplateKey(m.templateInterner, m.nameMap,
        std::string("(ordered[1,4,G])"), std::string("main"), pk)
        && m.overallHashMemory.admissionMapOrdis2.lookup(pk) != 0);

    m.admissionKeysOrdis2.push_back(rec);
    ea.admissionMemory.drainAdmissionKeysOrdis2(m);
    m.admissionKeysOrdis2.clear();
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 2);
    ASSERT_TRUE(markerCounts() == afterFirst);

    pages.seal();
    pages.freePages();
}

// The near-miss server installs each marked-head implication once per scope;
// under ban_disintegration (the compressor) it serves nothing.
TEST(goal_demand, serve_installs_each_implication_once) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    gl::Memory& m = ea.body;
    install(ea, kRowEight);
    ea.parameters.ban_disintegration = true;
    ea.integrationProcessor.serveGoalNearMiss(m, sp("(ordered[1,4,G])"), sp("main"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
    ASSERT_TRUE(goalMarkers(m, gl::JoinRuleStore::kPoolAll).empty());

    ea.parameters.ban_disintegration = false;
    ea.integrationProcessor.serveGoalNearMiss(m, sp("(ordered[1,4,G])"), sp("main"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 2);
    const std::size_t overall = goalMarkers(m, gl::JoinRuleStore::kPoolAll).size();
    ASSERT_TRUE(overall > 0);
    ea.integrationProcessor.serveGoalNearMiss(m, sp("(ordered[1,4,G])"), sp("main"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 2);
    ASSERT_EQ(goalMarkers(m, gl::JoinRuleStore::kPoolAll).size(), overall);
    // Another missing expression: the implication naming its argument is
    // new; the one for the successor's output names no argument of it and
    // is already installed.
    ea.integrationProcessor.serveGoalNearMiss(m, sp("(ordered[1,4,H])"), sp("main"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 3);
}

// A root goal's flat variant rides its carrier as IntegrationFlat, which the
// carrier reports and its removal reads back; a plain integration install
// keeps the Integration kind.
TEST(goal_demand, flat_install_kind_rides_the_carrier) {
    for (const gl::RuleInstallKind kind :
         { gl::RuleInstallKind::Integration, gl::RuleInstallKind::IntegrationFlat }) {
        gl::tests::ProverFixture analyzer("FTA");
        const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
        ASSERT_TRUE(bez1 != nullptr);
        const std::vector<std::string> args = ce::getArgs(bez1->signature);
        std::vector<gl::StrSpan> owners;
        for (const std::string& token : args) owners.emplace_back(token);
        gl::Memory memory;
        const gl::StrSpan mainScope("main", 4);
        gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
            gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(),
            static_cast<int32_t>(owners.size()));
        const std::string clean =
            gl::DefinitionExpansion::removeUPrefixFromArguments(gl::StrSpan(compact).toStdString());
        const std::string cited = "(cited)_integration_goal";
        const gl::OriginDep deps[1] = { { gl::StrSpan(cited), mainScope } };
        gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t premiseN = 0;
        gl::StrSpan head;
        ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact),
            mainScope, gl::StrSpan("(served[x])", 11), gl::OriginTag::reformulationForIntegrationFlattened,
            deps, 1, arena, premises,
            gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head, kind));
        const gl::CompactRuleProcessor::CarrierKinds kinds =
            gl::CompactRuleProcessor::carrierKinds(memory, gl::StrSpan(clean), mainScope);
        ASSERT_TRUE(kinds.integration && !kinds.statement);
        ASSERT_EQ(kinds.integrationFlat, kind == gl::RuleInstallKind::IntegrationFlat);
        const int64_t carrierKey = gl::packStatementKey(memory.nameMap.lookup(gl::StrSpan(clean)),
            memory.nameMap.lookup(mainScope));
        const int32_t carrierId = memory.compactExpansions.lookup(carrierKey);
        ASSERT_TRUE(carrierId != 0);
        ASSERT_TRUE(memory.compactExpansions.recordAt(carrierId, 0).kind == kind);
        {
            gl::ScratchArena& sets = gl::genScratchArenas().forSlot(0);
            gl::DirtyState dirty = gl::DirtyState::Clean;
            gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &dirty);
            gl::ColdHashSet<gl::PodKeyStore<int64_t>> removed(&sets, &dirty);
            gl::tests::CompactRuleProcessorFixture::removeCompactExpansion(analyzer.compactRuleProcessor,
                memory, carrierKey, visited, removed);
            gl::CompactRuleProcessor::finishCompactRemovals(memory, removed, sets);
        }
        ASSERT_EQ(memory.compactExpansions.lookup(carrierKey), 0);
    }
}

// The goal-shot slot gate: a positive compound operator premise whose only
// open argument is its uniquely definable output; an open input, a fixed
// output, an output that is not uniquely definable, a relation, an atomic
// operator, a negated premise and the anchor are no shots
// (D-892).
TEST(goal_demand, goal_shot_slot_gate_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const std::string anchor = "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
    const std::string link = "(in2[u_9,pi_1,u_3])";
    const auto qualifies = [&](const std::string& slot) {
        const gl::StrSpan key[3] = { gl::StrSpan(anchor), gl::StrSpan(link), gl::StrSpan(slot) };
        return ea.admissionPolicy.goalShotSlotQualifies(key, 3, 2);
    };
    ASSERT_TRUE(qualifies("(zzop[u_1,u_9,u_4,pi_2])"));
    ASSERT_TRUE(qualifies("(zzval[u_1,u_9,u_4,pi_1])"));
    ASSERT_FALSE(qualifies("(zzop[u_1,pi_1,u_4,pi_2])"));
    ASSERT_FALSE(qualifies("(zzop[u_1,u_9,u_4,u_5])"));
    ASSERT_FALSE(qualifies("(zzfun[u_1,u_9,u_4,pi_2])"));
    ASSERT_FALSE(qualifies("(zzcomp[u_1,u_9,u_4,pi_2])"));
    ASSERT_FALSE(qualifies("(in2[u_9,pi_2,u_3])"));
    ASSERT_FALSE(qualifies("!(zzop[u_1,u_9,u_4,pi_2])"));
    const gl::StrSpan key[3] = { gl::StrSpan(anchor), gl::StrSpan(link), gl::StrSpan(link) };
    ASSERT_FALSE(ea.admissionPolicy.goalShotSlotQualifies(key, 3, 0));
}

// A compound operator with `marker` at its output and nowhere else: the form
// a fired shot takes and the marked goal of a compound operator's integration
// (D-892,
// D-886).
TEST(goal_demand, marks_compound_output_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto marks = [&](const char* expression) {
        return ea.admissionPolicy.marksCompoundOutput(sp(expression));
    };
    ASSERT_TRUE(marks("(zzop[1,2,3,marker])"));
    ASSERT_TRUE(marks("(zzval[u_1,u_2,u_3,marker])"));
    ASSERT_FALSE(marks("(zzop[1,marker,3,4])"));
    ASSERT_FALSE(marks("(zzop[marker,2,3,marker])"));
    ASSERT_FALSE(marks("(zzop[1,2,3,4])"));
    ASSERT_FALSE(marks("(zzop[1,2,3,marker1])"));
    ASSERT_FALSE(marks("!(zzop[1,2,3,marker])"));
    ASSERT_FALSE(marks("(zzcomp[1,2,3,marker])"));
    ASSERT_FALSE(marks("(in2[1,marker,3])"));
    ASSERT_FALSE(marks("(AnchorFTA[1,2,3,4,5,6,7,marker])"));
}

// The shot pass on the shape of row 1.6's flat rule: each shot premise
// installs a goal-demand marker variant with `marker` at its output, keyed by
// the four `in2` premises (the relation naming the shots' outputs stays out);
// with three present premises, or without the flat-rule flag, none
// (D-892).
TEST(goal_demand, goal_shot_pass_installs_marked_variants) {
    const auto shots = [&](bool flat, bool fourLinks) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ea.parameters.minLenLongKey = 100;
        gl::Memory m;
        std::set<std::string> values;
        if (m.nameMap.encode("main") != gl::NameMap::MAIN_ID) return values;
        std::vector<std::string> keyText = {
            "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])", "(in2[u_2,pi_3,u_6])",
            "(zzop[u_1,u_9,u_4,pi_5])", "(zzop[u_1,u_9,u_7,pi_6])", "(zzcomp[pi_5,pi_6,pi_3,pi_2])" };
        if (fourLinks) keyText.insert(keyText.begin() + 3, "(in2[pi_1,pi_4,u_6])");
        std::vector<gl::StrSpan> key;
        for (const std::string& k : keyText) key.emplace_back(k);
        ea.admissionMarkers.makeNormalizedKeysForAdmission(key.data(), static_cast<int32_t>(key.size()),
            m.joinRules, gl::JoinRuleStore::kPoolAll, m.nameMap, m.ruleInterner, sp("(zzgoal[u_1,u_3,u_4])"),
            /*minNumOperatorsKey=*/100, sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0, nullptr,
            gl::RuleIndexOp{}, nullptr, /*integrationJustified=*/true, flat);
        return shotMarkers(m, gl::JoinRuleStore::kPoolAll);
    };
    const std::set<std::string> found = shots(true, true);
    ASSERT_EQ(found.size(), static_cast<std::size_t>(2));
    for (const std::string& value : found) {
        ASSERT_EQ(gl::extractExpressionSpan(gl::StrSpan(value)).toStdString(), std::string("zzop"));
        const std::vector<std::string> args = ce::getArgs(value);
        ASSERT_EQ(args.size(), static_cast<std::size_t>(4));
        ASSERT_EQ(args[3], std::string("marker"));
    }
    ASSERT_TRUE(shots(true, false).empty());
    ASSERT_TRUE(shots(false, true).empty());
}

// The marked rule search on rung 1.4b's shape: the head binds 1, k and 4 and
// leaves its output open; the one operator premise carrying the open value,
// `zzop[p,d,w,e]`, is reported with its four present premises. The ground
// search finds no operator premise with four present premises; a head that
// repeats its output variable, and an operator premise with three present
// premises, report nothing (D-892).
TEST(goal_demand, marked_rule_search_demands_the_operator_carrying_the_value) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    addShotShapes(ea);
    install(ea, kShotRule);
    // The head repeats its output variable.
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](zzval[1,9,4,11])(>[12](in2[10,12,4])(>[13](in2[10,13,5])"
        "(>[14](zzop[11,12,13,14])(zzval[14,10,4,14])))))))");
    // Three present premises beside the operator premise.
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](zzval[1,9,4,11])(>[12](in2[10,12,4])"
        "(>[14](zzop[11,12,5,14])(zzval[2,10,4,14]))))))");
    const std::vector<Variant> found = search(ea, "(zzval[1,K,4,marker])", "main");
    ASSERT_EQ(found.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(found[0].marked, std::string("14"));
    ASSERT_TRUE((found[0].key == std::vector<std::string>{ "(AnchorFTA[u_1,2,3,u_4,5,6,7,8])",
        "(in2[9,u_K,3])", "(zzval[u_1,9,u_4,11])", "(in2[u_K,12,u_4])", "(in2[u_K,13,5])",
        "(zzop[11,12,13,14])" }));
    ASSERT_TRUE(found[0].identity.find("(zzop[11,12,13,marker])") != std::string::npos);
    ASSERT_TRUE(search(ea, "(zzval[1,K,4,E])", "main").empty());
}

// The drain starts the marked rule search for a fired shot of a goal's
// integration rule (the copy's owner serves a goal) and installs the variant
// once; the firing of a copy no integration rule owns, as a goal-demand
// variant's own firing is, starts none (D-892).
TEST(goal_demand, drain_serves_a_fired_goal_shot) {
    for (const bool owned : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.allow_multiplication = false;
        ea.parameters.trackHistory = true;
        addShotShapes(ea);
        install(ea, kShotRule);
        gl::Memory& m = ea.body;
        int32_t copy = m.ruleInterner.encode(std::string("(unownedCopy)"));
        if (owned) {
            const gl::LogicalEntity* bez1 = ea.definitions.compiledEntity(gl::StrSpan("bez1", 4));
            ASSERT_TRUE(bez1 != nullptr);
            const std::vector<std::string> args = ce::getArgs(bez1->signature);
            std::vector<gl::StrSpan> owners;
            for (const std::string& token : args) owners.emplace_back(token);
            gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            gl::ScratchScope frame(arena);
            const gl::ScratchString compact = ea.integrationBuilder.fillIntegrationCompactScratch(arena,
                gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(),
                static_cast<int32_t>(owners.size()));
            gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t premiseN = 0;
            gl::StrSpan head;
            const std::size_t before = poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll).size();
            ASSERT_TRUE(ea.compactRuleProcessor.installIntegrationCompact(m, gl::StrSpan(compact), sp("main"),
                sp("(served[x])"), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
                gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
            const std::vector<std::vector<char>> after = poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll);
            ASSERT_TRUE(after.size() > before);
            copy = gl::LmvBlobView(after[before].data(), static_cast<int32_t>(after[before].size()))
                .originalImplicationId();
            ASSERT_TRUE(gl::IntegrationProcessor::integrationRuleGoalOf(m, copy, sp("main")) != 0);
        }
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(zzval[1,K,4,marker])"),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), owned ? 1 : 0);
        ASSERT_EQ(m.lbMemory.goalShots.count(), owned ? 1 : 0);
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), owned ? 1 : 0);
        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    }
}

// A fired shot whose search found no rule is recorded; a drain with unchanged
// rules reruns nothing, and once a rule concluding the shot's operator is
// installed, the next drain reruns the search and installs the variant, once
// (D-892).
TEST(goal_demand, fired_shot_reruns_when_a_rule_arrives) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::LogicalEntity* bez1 = ea.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    const std::vector<std::string> args = ce::getArgs(bez1->signature);
    std::vector<gl::StrSpan> owners;
    for (const std::string& token : args) owners.emplace_back(token);
    int32_t copy = 0;
    {
        gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        const gl::ScratchString compact = ea.integrationBuilder.fillIntegrationCompactScratch(arena,
            gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
        gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t premiseN = 0;
        gl::StrSpan head;
        const std::size_t before = poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll).size();
        ASSERT_TRUE(ea.compactRuleProcessor.installIntegrationCompact(m, gl::StrSpan(compact), sp("main"),
            sp("(served[x])"), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
            gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
        const std::vector<std::vector<char>> after = poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll);
        ASSERT_TRUE(after.size() > before);
        copy = gl::LmvBlobView(after[before].data(), static_cast<int32_t>(after[before].size()))
            .originalImplicationId();
    }
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto sealed = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
    };
    const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
    m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(zzval[1,K,4,marker])"),
        gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    m.deferredIntegrationPreps.clear();
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
    const int64_t stamp = m.goalShotRulesStamp;
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_EQ(m.goalShotRulesStamp, stamp);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
    install(ea, kShotRule);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_TRUE(m.goalShotRulesStamp != stamp);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
    pages.seal();
    pages.freePages();
}

// A shot is recorded once per expression and scope, and the record leaves with
// its scope (D-892).
TEST(goal_demand, goal_shot_record_leaves_with_its_scope) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const std::string childScope = memory.nameMap.decodeView(child).toStdString();
    ea.admissionMemory.recordGoalShot(memory, sp("(zzval[1,K,4,marker])"), sp("main"));
    ea.admissionMemory.recordGoalShot(memory, sp("(zzval[1,K,4,marker])"), gl::StrSpan(childScope));
    ea.admissionMemory.recordGoalShot(memory, sp("(zzval[1,K,4,marker])"), sp("main"));
    ASSERT_EQ(memory.lbMemory.goalShots.count(), 2);
    memory.wipeSubtrees(&child, 1);
    ASSERT_EQ(memory.lbMemory.goalShots.count(), 1);
    const int32_t expression = memory.valueInterner.lookup(sp("(zzval[1,K,4,marker])"));
    ASSERT_TRUE(memory.lbMemory.goalShots.lookup(
        gl::packInt32Pair(expression, static_cast<int32_t>(gl::NameMap::MAIN_ID))) != 0);
}

namespace {

    /// @brief Rung 1.4a's shape: the values d and w of the functions 9 and 5
    ///        at the index 2 and their product t give the value of `zzval`
    ///        at that index: every premise is a function value at arguments
    ///        the head or an earlier premise fixes.
    const char* const kComputingRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
        "(>[11](in2[2,11,5])(>[12](in3[10,11,12,4])(zzval[1,2,9,12])))))";

    /// @brief The gen-tier scratch arena of the tests' slot.
    gl::ScratchArena& genArenaOfTests() {
        return gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    }

    /// @brief Commit one part of @p category and @p signature with the given
    ///        element texts to @p wi.
    void commitPart(gl::WorkInstruction& wi, const char* category, const std::string& signature,
                    const std::vector<std::string>& elements, int32_t arity) {
        const int32_t mark = wi.elemMark();
        for (const std::string& element : elements) wi.addElement(gl::StrSpan(element));
        wi.commitEntity(sp(category), gl::StrSpan(signature), sp(""), arity, mark);
    }

    /// @brief An instruction shaped like a goal with one compound operator:
    ///        the root existence lists `zzval` with its output @p value open
    ///        and a consumer of that value; `zzval`'s part lists the two
    ///        parts of its definition with the inner witness @p inner.
    void buildCompoundInstruction(gl::WorkInstruction& wi, const std::string& value,
                                  const std::string& inner) {
        const std::string compound = "(zzval[u_1,u_2,u_F," + value + "])";
        const std::string consumer = "(in2[" + value + ",u_q,u_F])";
        const std::string innerValue = "(in2[u_2," + inner + ",u_F])";
        const std::string innerProduct = "(in3[" + inner + ",u_2," + value + ",u_4])";
        commitPart(wi, "existence", "(existence950[u_1,u_2,u_F,u_q])", { compound, consumer }, 4);
        commitPart(wi, "existence", compound, { innerValue, innerProduct }, 4);
        commitPart(wi, "atomic", innerValue, { "" }, 3);
        commitPart(wi, "atomic", innerProduct, { "" }, 4);
        commitPart(wi, "atomic", consumer, { "" }, 3);
        wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
        wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    }

    /// @brief File @p wi under @p key at `main` in the block's integration
    ///        demands, as `prepareIntegrationCore2` does; returns the key.
    int64_t fileUnder(gl::Memory& m, gl::WorkInstruction& wi, const char* key) {
        gl::ScratchArena& arena = genArenaOfTests();
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, sp(key), sp("main"));
        gl::ScratchScope runScope(arena);
        int32_t runLen = 0;
        const int32_t* run = gl::ArenaIntegrationMap::flattenRun(wi, m.valueInterner, arena, runLen);
        gl::ArenaIntegrationMap::fileInstruction(m.overallHashMemory.admissionMapIntegration, pk, run, runLen,
            m.valueInterner, arena);
        return pk;
    }

    /// @brief The number of instructions filed under @p pk.
    int32_t filedCount(gl::Memory& m, int64_t pk) {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
        entries.buildFromCold(m.overallHashMemory.admissionMapIntegration, pk);
        return entries.entries.size();
    }

} // namespace

// ruleComputesCompound (D-893): a compound operator
// with only its uniquely definable output open is computed by a visible rule
// whose head binds it and whose premises are function values at determined
// arguments, one after the other. Rung 1.4b's shape (its first premise asks
// for the predecessor of the index), a head that repeats its output variable,
// a rule with a premise that evaluates nothing, and a signature of another
// shape give false.
TEST(computed_compound, rule_computes_matrix) {
    const char* const shot = "(zzval[u_1,u_2,u_F,pi_1])";
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
        install(ea, kShotRule);
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
        install(ea, kComputingRule);
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
        // The output marked instead of open: the stored copy under the
        // compound's own key.
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,marker])"),
            gl::NameMap::MAIN_ID));
        // Other shapes: a second open argument, a ground compound, an
        // operator whose output is not uniquely definable, a relation.
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,pi_2,u_F,pi_1])"),
            gl::NameMap::MAIN_ID));
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,u_v])"),
            gl::NameMap::MAIN_ID));
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzfun[u_1,u_2,u_F,pi_1])"),
            gl::NameMap::MAIN_ID));
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(in[u_a,u_N])"),
            gl::NameMap::MAIN_ID));
    }
    {
        // The head repeats its output variable.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
            "(>[11](in2[2,11,5])(>[12](in3[10,11,12,4])(zzval[12,2,9,12])))))");
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
    }
    {
        // A premise that evaluates nothing: a typing of the computed value.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
            "(>[](in[10,1])(>[11](in2[2,11,5])(>[12](in3[10,11,12,4])(zzval[1,2,9,12]))))))");
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
    }
}

// holdDefinitionsOfComputedCompounds (D-893): with a
// computing rule visible the two parts of the compound's definition are
// held, the compound, the root and the root's other element stay free, and a
// definition part that a free part also lists stays free; without the rule
// nothing is held.
TEST(computed_compound, hold_marks_the_parts_of_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    bool held[8] = {};
    {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "pi_1", "pi_2");
        ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body,
            gl::NameMap::MAIN_ID, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    install(ea, kComputingRule);
    {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "pi_1", "pi_2");
        ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body,
            gl::NameMap::MAIN_ID, held));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[4]);
    }
    {
        // A free part also lists the first definition part.
        for (bool& h : held) h = false;
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "pi_1", "pi_2");
        commitPart(wi, "and", "(and950[u_2,u_F])", { "(in2[u_2,pi_2,u_F])" }, 2);
        ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body,
            gl::NameMap::MAIN_ID, held));
        ASSERT_FALSE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[5]);
    }
}

// retireInstructionsInsideComputedCompounds (D-893):
// an instruction filed under a key inside the compound's definition before
// the computing rule arrived leaves when the rule is visible; the
// instruction under the compound's own key stays; an instruction of another
// goal under the same inner key stays with its consumed value; nothing is
// checked again while the rules are unchanged.
TEST(computed_compound, retire_removes_the_instructions_filed_inside_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    const char* const innerKey = "(in2[u_2,marker,u_F])";
    int64_t innerPk = 0;
    int64_t ownPk = 0;
    {
        gl::WorkInstruction inner(&arena);
        buildCompoundInstruction(inner, "pi_1", "marker");
        innerPk = fileUnder(m, inner, innerKey);
        gl::WorkInstruction own(&arena);
        buildCompoundInstruction(own, "marker", "pi_2");
        ownPk = fileUnder(m, own, "(zzval[u_1,u_2,u_F,marker])");
        // Another goal's instruction under the inner key, with one value.
        gl::WorkInstruction other(&arena);
        commitPart(other, "existence", "(existence951[u_2,u_F])", { innerKey }, 2);
        commitPart(other, "atomic", innerKey, { "" }, 3);
        other.setMarkedGoal(sp("(zzother[u_2,u_F])"));
        other.setGoal(sp("(zzother[u_2,u_F])"));
        fileUnder(m, other, innerKey);
        gl::ArenaIntegrationMap current(&arena, &m.valueInterner);
        current.buildFromCold(m.overallHashMemory.admissionMapIntegration, innerPk);
        const int32_t entry = current.findOrEmplaceWork(other, m.valueInterner);
        current.insertValue(entry, m.valueInterner.encode(sp("seven")));
        current.writeToCold(m.overallHashMemory.admissionMapIntegration, innerPk);
    }
    ASSERT_EQ(filedCount(m, innerPk), 2);
    ASSERT_EQ(filedCount(m, ownPk), 1);
    // No computing rule: nothing leaves.
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_EQ(filedCount(m, innerPk), 2);
    install(ea, kComputingRule);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_EQ(filedCount(m, innerPk), 1);
    ASSERT_EQ(filedCount(m, ownPk), 1);
    {
        gl::ArenaIntegrationMap kept(&arena, &m.valueInterner);
        kept.buildFromCold(m.overallHashMemory.admissionMapIntegration, innerPk);
        const std::vector<int32_t> values = kept.valuesAt(0);
        ASSERT_EQ(values.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(m.valueInterner.decodeView(values[0]).toStdString(), std::string("seven"));
        gl::WorkInstruction survivor(&arena);
        kept.loadInstructionInto(0, survivor, m.valueInterner);
        ASSERT_EQ(survivor.goal().toStdString(), std::string("(zzother[u_2,u_F])"));
    }
    // The rules are unchanged: the stamp ends the call.
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
}

// premisesComputeVariable (D-893): bound premises
// compute a variable when each, the anchor aside, is an atomic function value
// at determined arguments in some order and the variable is determined at the
// end; a compound operator premise, a premise asking for a predecessor, a
// typing, a negated premise or an undetermined variable give false.
TEST(computed_compound, premises_compute_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto computes = [&](const std::vector<std::string>& texts, const char* variable) {
        std::vector<gl::StrSpan> premises;
        for (const std::string& text : texts) premises.emplace_back(text);
        return ea.integrationProcessor.premisesComputeVariable(premises.data(),
            static_cast<int32_t>(premises.size()), sp(variable));
    };
    const std::string anchor = "(AnchorFTA[u_1,u_2,3,4,5,6,7,8])";
    ASSERT_TRUE(computes({ anchor, "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(in3[10,11,12,4])" }, "12"));
    // The order of the premises does not matter.
    ASSERT_TRUE(computes({ "(in3[10,11,12,4])", anchor, "(in2[u_2,11,5])", "(in2[u_2,10,u_F])" }, "12"));
    // A compound operator premise evaluates nothing: its value has to be
    // constructed (ENT2's lemma "powSeq, fold give power" has this shape).
    ASSERT_FALSE(computes({ anchor, "(in2[u_2,10,u_F])", "(zzop[u_1,10,u_F,12])" }, "12"));
    ASSERT_FALSE(computes({ anchor, "(zzop[u_1,u_2,u_F,10])", "(in3[10,u_2,12,4])" }, "12"));
    // The variable asked for is not determined.
    ASSERT_FALSE(computes({ anchor, "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(in3[10,11,12,4])" }, "13"));
    // A premise that asks for the predecessor of a fixed index evaluates nothing.
    ASSERT_FALSE(computes({ anchor, "(in2[9,u_K,3])", "(in2[u_K,10,u_F])", "(in3[9,10,12,4])" }, "12"));
    // A typing and a negated premise evaluate nothing.
    ASSERT_FALSE(computes({ anchor, "(in2[u_2,10,u_F])", "(in[10,u_1])", "(in3[10,u_2,12,4])" }, "12"));
    ASSERT_FALSE(computes({ anchor, "(in2[u_2,10,u_F])", "!(in2[u_2,11,5])", "(in3[10,u_2,12,4])" }, "12"));
    // An operator whose output is not uniquely definable evaluates nothing.
    ASSERT_FALSE(computes({ anchor, "(in2[u_2,10,u_F])", "(zzfun[u_1,10,u_F,12])" }, "12"));
    // No premise: only a determined name is computed.
    ASSERT_TRUE(computes({ anchor }, "4"));
    ASSERT_FALSE(computes({ anchor }, "12"));
}

// The marked rule search takes a rule that computes the shot's value below
// the four-premise floor (D-894): rung 1.4a's shape gives
// the demand of the product with its two present premises; the ground search
// keeps the floor.
TEST(goal_demand, marked_rule_search_takes_a_computing_rule_below_the_floor) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    addShotShapes(ea);
    install(ea, kComputingRule);
    const std::vector<Variant> found = search(ea, "(zzval[1,2,F,marker])", "main");
    ASSERT_EQ(found.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(found[0].marked, std::string("12"));
    ASSERT_TRUE((found[0].key == std::vector<std::string>{ "(AnchorFTA[u_1,u_2,3,4,5,6,7,8])",
        "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(in3[10,11,12,4])" }));
    ASSERT_TRUE(found[0].identity.find("(in3[10,11,marker,4])") != std::string::npos);
    ASSERT_TRUE(search(ea, "(zzval[1,2,F,E])", "main").empty());
}

// A rule whose premises are compound values computes nothing
// (D-893): with only such a rule visible the compound
// keeps its definition route, so no part is held and no instruction retired.
TEST(computed_compound, a_rule_over_compound_values_does_not_close_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
                "(>[12](zzop[1,10,9,12])(zzval[1,2,9,12]))))");
    ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
    // The same head over atomic values computes it.
    install(ea, kComputingRule);
    ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
}
