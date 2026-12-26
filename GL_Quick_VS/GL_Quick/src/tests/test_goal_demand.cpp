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
// the shot pass, the marked rule search and the drain's trigger; a shot keyed
// below the floor by function values the goal computes
// (D-1050); no construction for a marked compound
// premise whose value a known statement names
// (D-1041); the definition of a
// named compound closed, its earlier instructions retired
// (D-1044) and the subproofs only they
// needed wiped (D-1049); the definition of a
// compound that only describes its open output closed below an open-output
// compound (D-1046); a goal that states the
// value of a function at an index asks for that value
// (D-1052).
#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "join_mode_guard.hpp"
#include "premise_pattern_fixture.hpp"
#include "../logical_block/theorem_store.hpp"

#include "../inference/burst_stop_line.hpp"
#include "../prover.hpp"
#include "../logical_block/phase3_rule_scan_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <iterator>
#include <fstream>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief Install one implication into the block's overall hash memory
    ///        at the given scope, matching the door's rule install path.
    void install(gl::tests::ProverFixture& ea, const std::string& impl,
                 gl::StrSpan scope = sp("main")) {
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
            false, gl::StrSpan(impl), scope);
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
    ///        their output at slot 3, uniquely definable, each defined by two
    ///        function values (a recipe); `zzhidden`, the same operator shape
    ///        whose definition types a hidden object (no recipe); `zzfun`, an
    ///        operator whose output is not uniquely definable; and the
    ///        relation `zzcomp` (as `adderEq`, no operator).
    void addShotShapes(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzval");
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzop");
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzhidden");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhidden"] =
            gl::LogicalEntity("existence", { "(in[w1,u_1])", "(in2[w1,u_4,u_3])" }, "(zzhidden[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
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

    /// @brief Run the admission build of a goal's flat rule (the flat-rule
    ///        flag on) over @p keyText on the FTA fixture's shot shapes and
    ///        collect its goal-shot marker variants (stamped `goalDemand`,
    ///        not ordis2 demands), distinct: each as its marked value and the
    ///        operator names of its key elements, sorted and joined by
    ///        commas.
    std::set<std::pair<std::string, std::string>> shotVariants(const std::vector<std::string>& keyText) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ea.parameters.minLenLongKey = 100;
        gl::Memory m;
        ASSERT_TRUE(m.nameMap.encode("main") == gl::NameMap::MAIN_ID);
        std::vector<gl::StrSpan> key;
        for (const std::string& k : keyText) key.emplace_back(k);
        ea.admissionMarkers.makeNormalizedKeysForAdmission(key.data(), static_cast<int32_t>(key.size()),
            m.joinRules, gl::JoinRuleStore::kPoolAll, m.nameMap, m.ruleInterner, sp("(zzgoal[u_1,u_3,u_4])"),
            /*minNumOperatorsKey=*/100, sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0,
            gl::RuleIndexOp{}, nullptr, /*integrationJustified=*/true, /*goalNearMiss=*/true);
        std::set<std::pair<std::string, std::string>> variants;
        for (const std::vector<char>& data : poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (!lmv.isMarker() || lmv.justification() != gl::RuleJustification::goalDemand
                || lmv.ordis2Demand()) continue;
            std::vector<std::string> names;
            for (int32_t k = 0; k < lmv.keyIdCount(); ++k)
                names.push_back(gl::extractExpressionSpan(
                    gl::StrSpan(m.ruleInterner.decode(lmv.keyIdAt(k)))).toStdString());
            std::sort(names.begin(), names.end());
            std::string cores;
            for (const std::string& name : names) cores += (cores.empty() ? "" : ",") + name;
            variants.insert({ m.ruleInterner.decode(lmv.valueId()), cores });
        }
        return variants;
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
// (substantive), by an anchor slot (D-287), or as a `u_`-prefixed fixed name of
// the installing block (D-1225); at least one argument must
// come from a substantive premise.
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
    // u_77 is named nowhere else: a fixed name, ground by construction.
    ASSERT_TRUE(bound("(zzcomp[u_1,u_4,u_10,u_77])"));
    // A bare variable that no other premise names stays unbound.
    ASSERT_FALSE(bound("(zzcomp[u_1,u_4,u_10,77])"));
    // Fixed names alone: no substantive binder.
    ASSERT_FALSE(bound("(zzcomp[u_77,u_78,u_79,u_80])"));
    // Anchor slots and a fixed name together: no substantive binder either.
    ASSERT_FALSE(bound("(zzcomp[u_2,u_3,u_6,u_77])"));
}

// The near-miss gate: a positive compound premise, never the anchor or an
// atomic premise, every argument fixed by another premise or as a `u_` fixed
// name (at least one by a premise beside the anchor), and at least four other
// non-anchor premises beside it.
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
    {   // A fixed name no other premise names is ground by construction.
        const std::string open = "(zzcomp[u_1,u_4,u_10,u_77])";
        const gl::StrSpan key[6] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                     gl::StrSpan(b3), gl::StrSpan(b4), gl::StrSpan(open) };
        ASSERT_TRUE(ea.admissionPolicy.goalNearMissSlotQualifies(key, 6, 5));
        // A bare variable no other premise names is not.
        const std::string bare = "(zzcomp[u_1,u_4,u_10,77])";
        const gl::StrSpan bareKey6[6] = { gl::StrSpan(anchor), gl::StrSpan(b1), gl::StrSpan(b2),
                                          gl::StrSpan(b3), gl::StrSpan(b4), gl::StrSpan(bare) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(bareKey6, 6, 5));
    }
    {   // Anchorless flat-rule premise run: the fixed name u_77 qualifies when
        // another premise substantively binds u_10; a bare variable no other
        // premise names is rejected, and so is a slot of fixed names alone
        // (no substantive binder).
        const std::string openU = "(zzcomp[u_1,u_4,u_10,u_77])";
        const gl::StrSpan flatKey[5] = { gl::StrSpan(b1), gl::StrSpan(b2), gl::StrSpan(b3),
                                         gl::StrSpan(b4), gl::StrSpan(openU) };
        ASSERT_TRUE(ea.admissionPolicy.goalNearMissSlotQualifies(flatKey, 5, 4));

        const std::string bareVarSlot = "(zzcomp[u_1,u_4,u_10,77])";
        const gl::StrSpan bareKey[5] = { gl::StrSpan(b1), gl::StrSpan(b2), gl::StrSpan(b3),
                                         gl::StrSpan(b4), gl::StrSpan(bareVarSlot) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(bareKey, 5, 4));

        const std::string fixedOnlySlot = "(zzcomp[u_2,u_3,u_6,u_77])";
        const gl::StrSpan fixedOnlyKey[5] = { gl::StrSpan(b1), gl::StrSpan(b2), gl::StrSpan(b3),
                                              gl::StrSpan(b4), gl::StrSpan(fixedOnlySlot) };
        ASSERT_FALSE(ea.admissionPolicy.goalNearMissSlotQualifies(fixedOnlyKey, 5, 4));
    }
}

// Classification of named positive implication premises vs negated forms,
// anchors, atomics, existences/conjunctions, and numbered `implication<N>` helpers.
TEST(goal_demand, named_positive_implication_core_classification) {
    gl::tests::ProverFixture ea("FTA");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["implication99"] =
        gl::LogicalEntity("implication", { "(in[w1,u_1])" }, "(implication99[u_1])", 1);
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    ASSERT_TRUE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(primeseq[1,4,5,6,7,P])")));
    ASSERT_TRUE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(ordered[1,4,P])")));

    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("!(ordered[1,4,P])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(AnchorFTA[1,2,3,4,5,6,7,8])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(in[a,1])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(sequence[1,4,2,a,P])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(fold[1,3,4,5,P,2,a,b])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("(implication99[1])")));
    ASSERT_FALSE(ea.admissionPolicy.isNamedPositiveImplicationCore(sp("")));
}

// Matrix for simultaneous multi-implication goal near-miss qualification:
// two or more named positive implication premises may be omitted together when
// >= 3 constructive non-anchor core premises (including >= 1 positive compound)
// bind every argument of the candidate that is not a `u_` fixed name.
TEST(goal_demand, goal_multi_implication_near_miss_slot_qualifies_matrix) {
    gl::tests::ProverFixture ea("FTA");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["implication99"] =
        gl::LogicalEntity("implication", { "(in[w1,u_1])" }, "(implication99[u_1])", 1);
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    const std::string pIn = "(in[pi_1,u_1])";
    const std::string pSeq = "(sequence[u_1,u_4,u_2,pi_1,pi_2])";
    const std::string pPrimeSeq = "(primeseq[u_1,u_4,u_5,u_6,u_7,pi_2])";
    const std::string pOrdered = "(ordered[u_1,u_4,pi_2])";
    const std::string pFold = "(fold[u_1,u_3,u_4,u_5,pi_2,u_2,pi_1,u_9])";

    {   // I4's 5-premise flat rule: primeseq (u_6 and u_7 are fixed names that no
        // core premise names) and ordered qualify; non-implication premises never qualify.
        const gl::StrSpan key[5] = { gl::StrSpan(pIn), gl::StrSpan(pSeq), gl::StrSpan(pPrimeSeq),
                                     gl::StrSpan(pOrdered), gl::StrSpan(pFold) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 0));
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 1));
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 4));

        ASSERT_TRUE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 2));
        ASSERT_TRUE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 3));
    }
    {   // Only one named implication: impCount < 2 -> rejected.
        const std::string pIn2 = "(in[u_9,u_1])";
        const gl::StrSpan key[5] = { gl::StrSpan(pIn), gl::StrSpan(pSeq), gl::StrSpan(pOrdered),
                                     gl::StrSpan(pFold), gl::StrSpan(pIn2) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 2));
    }
    {   // Numbered implication<N> does not count as a second named implication.
        const std::string pNumImp = "(implication99[u_1])";
        const gl::StrSpan key[5] = { gl::StrSpan(pIn), gl::StrSpan(pSeq), gl::StrSpan(pOrdered),
                                     gl::StrSpan(pFold), gl::StrSpan(pNumImp) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 2));
    }
    {   // Constructive core < 3 non-anchor premises (anchor + 2 constructive + 2 named implication) -> rejected.
        const std::string anc = "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
        const std::string pEmpty = "(empty[pi_2])";
        const gl::StrSpan key[5] = { gl::StrSpan(anc), gl::StrSpan(pSeq), gl::StrSpan(pOrdered),
                                     gl::StrSpan(pEmpty), gl::StrSpan(pFold) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 2));
    }
    {   // Constructive core with zero positive compound premises (3 atomic premises + 2 named implication) -> rejected.
        const std::string a1 = "(in[pi_1,u_1])";
        const std::string a2 = "(in2[pi_1,pi_2,u_4])";
        const std::string a3 = "(in[pi_2,u_1])";
        const gl::StrSpan key[5] = { gl::StrSpan(a1), gl::StrSpan(a2), gl::StrSpan(a3),
                                     gl::StrSpan(pPrimeSeq), gl::StrSpan(pOrdered) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 3));
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 4));
    }
    {   // Argument pi_3 shared only between two omitted implications (not bound by constructive core) -> rejected.
        const std::string pEmptyOpen = "(empty[pi_3])";
        const std::string pSubOpen = "(subset[pi_3,u_1])";
        const gl::StrSpan key[5] = { gl::StrSpan(pIn), gl::StrSpan(pSeq), gl::StrSpan(pFold),
                                     gl::StrSpan(pEmptyOpen), gl::StrSpan(pSubOpen) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 3));
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 5, 4));
    }
    {   // Total non-anchor premises below kGoalDemandMinPresentPremises + 1 -> rejected.
        const gl::StrSpan key[4] = { gl::StrSpan(pIn), gl::StrSpan(pSeq),
                                     gl::StrSpan(pPrimeSeq), gl::StrSpan(pOrdered) };
        ASSERT_FALSE(ea.admissionPolicy.goalMultiImplicationNearMissSlotQualifies(key, 4, 2));
    }
}

// The near-miss pass on the shape of I4's flat rule: with the flag, both the
// four single-omission demand variants (`premiseCount == 4`: `sequence`,
// `primeseq`, `ordered`, `fold`) AND the two simultaneous multi-implication
// omission variants (`premiseCount == 3`, subkey `{in, sequence, fold}`:
// `primeseq` and `ordered`) install stamped `goalDemand`; atomic `in` stays
// out, `u_6`/`u_7` stay verbatim in `primeseq`, and without the flag none install.
TEST(goal_demand, near_miss_pass_installs_goal_demand_variants) {
    const std::vector<std::string> keyText = {
        "(in[pi_1,u_1])",
        "(sequence[u_1,u_4,u_2,pi_1,pi_2])",
        "(primeseq[u_1,u_4,u_5,u_6,u_7,pi_2])",
        "(ordered[u_1,u_4,pi_2])",
        "(fold[u_1,u_3,u_4,u_5,pi_2,u_2,pi_1,u_9])" };
    struct VariantRec {
        std::string head;
        std::string value;
        int16_t premiseCount;
        bool ordis2Kind;
    };
    const auto collectGoalDemands = [&](bool goalNearMiss) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.minLenLongKey = 100;
        gl::Memory m;
        std::vector<VariantRec> out;
        if (m.nameMap.encode("main") != gl::NameMap::MAIN_ID) return out;
        gl::StrSpan key[5];
        for (int32_t i = 0; i < 5; ++i) key[i] = gl::StrSpan(keyText[static_cast<std::size_t>(i)]);
        ea.admissionMarkers.makeNormalizedKeysForAdmission(key, 5, m.joinRules, gl::JoinRuleStore::kPoolAll, m.nameMap,
            m.ruleInterner, sp("(hasPrimeFactorization[u_1,u_3,u_4,u_5,u_2,u_6,u_7,u_9])"),
            /*minNumOperatorsKey=*/100, sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0,
            gl::RuleIndexOp{}, nullptr, /*integrationJustified=*/true, goalNearMiss);
        for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
            const gl::JoinRuleRecord r = m.joinRules.rules[i];
            if (!m.joinRules.inPool(r, gl::JoinRuleStore::kPoolAll)) continue;
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            m.joinRules.copyData(r, data.data());
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalDemand) continue;
            const std::string decodedValue = m.ruleInterner.decode(lmv.valueId());
            const std::string head = gl::extractExpressionSpan(gl::StrSpan(decodedValue)).toStdString();
            out.push_back(VariantRec{ head, decodedValue, r.premiseCount, lmv.ordis2Demand() });
        }
        return out;
    };
    const std::vector<VariantRec> on = collectGoalDemands(true);
    ASSERT_EQ(on.size(), static_cast<std::size_t>(6));
    std::set<std::string> singleHeads;
    std::set<std::string> multiHeads;
    std::string singlePrimeseqValue;
    std::string multiPrimeseqValue;
    for (const VariantRec& rec : on) {
        ASSERT_TRUE(rec.ordis2Kind);
        ASSERT_TRUE(rec.premiseCount == 4 || rec.premiseCount == 3);
        if (rec.premiseCount == 4) {
            singleHeads.insert(rec.head);
            if (rec.head == "primeseq") singlePrimeseqValue = rec.value;
        } else {
            multiHeads.insert(rec.head);
            if (rec.head == "primeseq") multiPrimeseqValue = rec.value;
        }
    }
    ASSERT_EQ(singleHeads, (std::set<std::string>{ "sequence", "primeseq", "ordered", "fold" }));
    ASSERT_EQ(multiHeads, (std::set<std::string>{ "primeseq", "ordered" }));
    ASSERT_EQ(singlePrimeseqValue, std::string("(primeseq[u_1,u_4,u_5,u_6,u_7,1])"));
    ASSERT_EQ(multiPrimeseqValue, std::string("(primeseq[u_1,u_4,u_5,u_6,u_7,1])"));
    ASSERT_TRUE(collectGoalDemands(false).empty());
}

// The rule search on FTA2 row 8 for the missing `(ordered[1,4,G])`: the head
// binds 1, 4 and G; each `in2` premise's output is open and its other
// arguments are fixed by four positive premises without that output, so both
// are reported; `appendToSequence` is not, since the head fixes its output.
TEST(goal_demand, rule_search_binds_row_eight_and_reports_its_open_operators) {
    gl::tests::ProverFixture ea("FTA");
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

// The shape core of a value a compound operator fixes: a positive compound
// operator whose one output slot is uniquely definable, whatever its
// arguments; an output that is not uniquely definable, a relation, an atomic
// operator, a negated expression and the anchor answer nothing
// (D-1038).
TEST(goal_demand, unique_output_compound_operator_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto shape = [&](const char* expression, int expectedOutput) {
        gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
        int32_t argsN = 0;
        int outIdx = -1;
        const gl::StaticCoreConfig* cfg =
            ea.admissionPolicy.uniqueOutputCompoundOperator(sp(expression), args, argsN, outIdx);
        if (cfg == nullptr) return expectedOutput < 0;
        return outIdx == expectedOutput && argsN == 4;
    };
    ASSERT_TRUE(shape("(zzval[1,9,4,it_0_lev_3_9])", 3));
    ASSERT_TRUE(shape("(zzop[u_1,u_9,u_4,pi_2])", 3));
    ASSERT_TRUE(shape("(zzval[1,2,3,marker])", 3));
    ASSERT_TRUE(shape("(zzfun[1,9,4,it_0_lev_3_9])", -1));
    ASSERT_TRUE(shape("(zzcomp[1,9,4,it_0_lev_3_9])", -1));
    ASSERT_TRUE(shape("(in2[1,it_0_lev_3_9,3])", -1));
    ASSERT_TRUE(shape("!(zzval[1,9,4,it_0_lev_3_9])", -1));
    ASSERT_TRUE(shape("(AnchorFTA[1,2,3,4,5,6,7,8])", -1));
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
// the four `in2` premises (the relation naming the shots' outputs stays out).
// With three links the key is below the floor, but every link is a function
// value at arguments the goal fixes, so both shots install as well
// (D-1050); without the flat-rule flag none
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
            /*minNumOperatorsKey=*/100, sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0,
            gl::RuleIndexOp{}, nullptr, /*integrationJustified=*/true, flat);
        return shotMarkers(m, gl::JoinRuleStore::kPoolAll);
    };
    for (const bool fourLinks : { true, false }) {
        const std::set<std::string> found = shots(true, fourLinks);
        ASSERT_EQ(found.size(), static_cast<std::size_t>(2));
        for (const std::string& value : found) {
            ASSERT_EQ(gl::extractExpressionSpan(gl::StrSpan(value)).toStdString(), std::string("zzop"));
            const std::vector<std::string> args = ce::getArgs(value);
            ASSERT_EQ(args.size(), static_cast<std::size_t>(4));
            ASSERT_EQ(args[3], std::string("marker"));
        }
    }
    ASSERT_TRUE(shots(false, true).empty());
    ASSERT_TRUE(shots(false, false).empty());
}

// The shot pass on the shape of row 2.2's flat rule: the anchor, two shots
// with fixed arguments (`zzval` as `placeVal`), the successor of k
// (`in2[k,m,s]`), the weight at it (`in2[m,w,W]`) and a relation naming both
// shots' outputs. The key, the anchor and the two `in2`, has two present
// premises, below the floor, but each is a function value at arguments the
// goal fixes: both shots install their marker variant keyed by it
// (D-1050).
TEST(goal_demand, goal_shot_installs_below_the_floor_when_function_values_key_it) {
    const std::set<std::pair<std::string, std::string>> found = shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_5])", "(zzval[u_1,u_9,u_7,pi_6])",
        "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])",
        "(zzcomp[pi_5,pi_6,pi_2,u_8])" });
    ASSERT_EQ(found.size(), static_cast<std::size_t>(2));
    std::set<std::string> shotSets;
    for (const std::pair<std::string, std::string>& variant : found) {
        ASSERT_EQ(gl::extractExpressionSpan(gl::StrSpan(variant.first)).toStdString(), std::string("zzval"));
        const std::vector<std::string> args = ce::getArgs(variant.first);
        ASSERT_EQ(args.size(), static_cast<std::size_t>(4));
        ASSERT_EQ(args[3], std::string("marker"));
        shotSets.insert(args[2]);
        ASSERT_EQ(variant.second, std::string("AnchorFTA,in2,in2"));
    }
    ASSERT_TRUE((shotSets == std::set<std::string>{ "u_4", "u_7" }));
}

// Below the floor a shot installs only when its key is computed from the
// goal (D-1050): (a) a typing of an open variable
// is not, and nothing installs; (b) three present premises, one a compound
// operator whose definition is a recipe, are, and the shot installs; the
// same key with a compound whose definition is no recipe is not; (c) an
// empty key, the anchor alone, since every other premise is a shot or names
// a shot's output, is not.
TEST(goal_demand, goal_shot_below_the_floor_needs_a_computed_key) {
    ASSERT_TRUE(shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in[pi_1,u_1])", "(zzval[u_1,u_9,u_4,pi_5])",
        "(zzcomp[pi_5,pi_1,u_2,u_3])" }).empty());
    const std::set<std::pair<std::string, std::string>> recipeKeyed = shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])", "(zzop[u_1,pi_1,pi_2,pi_3])",
        "(zzval[u_1,u_9,u_4,pi_5])", "(zzcomp[pi_5,pi_3,pi_2,u_8])" });
    ASSERT_EQ(recipeKeyed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(ce::getArgs(recipeKeyed.begin()->first),
        (std::vector<std::string>{ "u_1", "u_9", "u_4", "marker" }));
    ASSERT_EQ(recipeKeyed.begin()->second, std::string("AnchorFTA,in2,in2,zzop"));
    ASSERT_TRUE(shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])", "(zzhidden[u_1,pi_1,pi_2,pi_3])",
        "(zzval[u_1,u_9,u_4,pi_5])", "(zzcomp[pi_5,pi_3,pi_2,u_8])" }).empty());
    ASSERT_TRUE(shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_5])", "(zzval[u_1,u_9,u_7,pi_6])",
        "(zzcomp[pi_5,pi_6,u_2,u_3])" }).empty());
}

namespace {

    /// @brief Row 2.17a's flat rule on the fixture's shapes: val(A) = x and
    ///        val(B) = y (`zzval`, today's shots), A(n) = a, B(n) = b,
    ///        s(n) = m, W(m) = w (`in2`), mac(x,b,w,e) and mac(y,a,w,f)
    ///        (`zzop`) and e < f (the relation `zzcomp`).
    const std::vector<std::string> kRow217a = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_1])", "(zzval[u_1,u_9,u_7,pi_2])",
        "(in2[u_9,pi_3,u_4])", "(in2[u_9,pi_4,u_7])", "(in2[u_9,pi_5,u_3])", "(in2[pi_5,pi_6,u_5])",
        "(zzop[pi_1,pi_4,pi_6,pi_7])", "(zzop[pi_2,pi_3,pi_6,pi_8])",
        "(zzcomp[pi_7,pi_8,u_2,u_6])" };

    /// @brief The chained levels `AdmissionPolicy::chainedGoalShotLevels`
    ///        gives @p keyText on the fixture's shot shapes, one per premise
    ///        (0 for a premise that is no chained shot), and the outputs of
    ///        the chained shots, joined by commas in premise order.
    std::pair<std::vector<int32_t>, std::string> chainedLevels(const std::vector<std::string>& keyText) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        std::vector<gl::StrSpan> key;
        for (const std::string& k : keyText) key.emplace_back(k);
        int32_t level[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        int32_t depth[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        gl::StrSpan output[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        const int32_t shots = ea.admissionPolicy.chainedGoalShotLevels(key.data(),
            static_cast<int32_t>(key.size()), level, depth, output);
        std::pair<std::vector<int32_t>, std::string> result;
        int32_t counted = 0;
        for (std::size_t i = 0; i < key.size(); ++i) {
            result.first.push_back(level[i]);
            if (level[i] == 0) continue;
            ++counted;
            result.second += (result.second.empty() ? "" : ",") + output[i].toStdString();
        }
        if (counted != shots) result.first.clear();
        return result;
    }

    /// @brief The goal-shot variants of @p keyText with the given marked
    ///        operator, as (marked value, sorted key operator names).
    std::set<std::pair<std::string, std::string>> variantsOf(
            const std::set<std::pair<std::string, std::string>>& variants, const char* op) {
        std::set<std::pair<std::string, std::string>> out;
        for (const std::pair<std::string, std::string>& v : variants)
            if (gl::extractExpressionSpan(gl::StrSpan(v.first)).toStdString() == op) out.insert(v);
        return out;
    }

} // namespace

// The chained levels: in row 2.17a's shape the two `zzop` are chained shots of
// level 1 (inputs from today's `zzval` shots and from `in2` values, w through
// the chain s(n) = m, W(m) = w); today's shots, the function values and the
// relation are none. A `zzop` fed by a level-1 `zzop` has level 2; one input
// that only a typing names, or a chain of function values broken by a typing,
// gives no shot; a candidate whose inputs are all `u_` names is today's shot,
// never a chained one; a cycle of candidates with no definer outside stays
// without a level (D-1113).
TEST(goal_demand, chained_goal_shot_levels_matrix) {
    const auto row = chainedLevels(kRow217a);
    ASSERT_TRUE((row.first == std::vector<int32_t>{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 0 }));
    ASSERT_EQ(row.second, std::string("pi_7,pi_8"));

    std::vector<std::string> threeLevels = kRow217a;
    threeLevels.push_back("(zzop[pi_7,pi_3,pi_6,pi_9])");
    threeLevels.push_back("(zzop[pi_9,pi_8,pi_6,pi_10])");
    const auto chain = chainedLevels(threeLevels);
    ASSERT_TRUE((chain.first == std::vector<int32_t>{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 2, 3 }));
    ASSERT_EQ(chain.second, std::string("pi_7,pi_8,pi_9,pi_10"));

    // w named by a typing only: m = s(n) is replaced by `in[pi_5,u_1]`.
    std::vector<std::string> brokenChain = kRow217a;
    brokenChain[5] = "(in[pi_5,u_1])";
    const auto broken = chainedLevels(brokenChain);
    ASSERT_TRUE((broken.first == std::vector<int32_t>(brokenChain.size(), 0)));

    // An input only a typing names.
    const auto named = chainedLevels({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])", "(zzval[u_1,u_9,u_4,pi_1])",
        "(in[pi_9,u_1])", "(zzop[pi_1,pi_9,u_5,pi_7])" });
    ASSERT_TRUE((named.first == std::vector<int32_t>{ 0, 0, 0, 0 }));

    // A cycle: each `zzop` takes the other's output.
    const auto cycle = chainedLevels({
        "(zzop[u_1,pi_2,u_5,pi_1])", "(zzop[u_1,pi_1,u_5,pi_2])" });
    ASSERT_TRUE((cycle.first == std::vector<int32_t>{ 0, 0 }));

    // A candidate with `u_` inputs only is today's shot; a fixed output, an
    // output that is not uniquely definable and a negated premise are no
    // candidates.
    const auto other = chainedLevels({
        "(zzval[u_1,u_9,u_4,pi_1])", "(zzop[u_1,u_9,u_4,u_5])", "(zzfun[pi_1,u_9,u_4,pi_2])",
        "!(zzop[pi_1,u_9,u_4,pi_3])" });
    ASSERT_TRUE((other.first == std::vector<int32_t>{ 0, 0, 0, 0 }));
}

// (a) Row 2.17a's shape: today's two `zzval` shots keep today's key (the four
// `in2` and the relation, which names no shot output of today); the two
// `zzop` are chained shots of level 1, each keyed by the four `in2` and the
// two `zzval`, the relation in neither key
// (D-1113).
TEST(goal_demand, chained_shots_of_the_row_217a_shape) {
    const std::set<std::pair<std::string, std::string>> found = shotVariants(kRow217a);
    ASSERT_EQ(found.size(), static_cast<std::size_t>(4));
    const std::set<std::pair<std::string, std::string>> today = variantsOf(found, "zzval");
    ASSERT_TRUE((today == std::set<std::pair<std::string, std::string>>{
        { "(zzval[u_1,u_9,u_4,marker])", "AnchorFTA,in2,in2,in2,in2,zzcomp" },
        { "(zzval[u_1,u_9,u_7,marker])", "AnchorFTA,in2,in2,in2,in2,zzcomp" } }));
    const std::set<std::pair<std::string, std::string>> chained = variantsOf(found, "zzop");
    ASSERT_EQ(chained.size(), static_cast<std::size_t>(2));
    for (const std::pair<std::string, std::string>& variant : chained) {
        ASSERT_EQ(variant.second, std::string("AnchorFTA,in2,in2,in2,in2,zzval,zzval"));
        const std::vector<std::string> args = ce::getArgs(variant.first);
        ASSERT_EQ(args.size(), static_cast<std::size_t>(4));
        ASSERT_EQ(args[3], std::string("marker"));
        for (int32_t a = 0; a < 3; ++a) {
            ASSERT_FALSE(args[static_cast<std::size_t>(a)].rfind("pi_", 0) == 0);
            ASSERT_FALSE(args[static_cast<std::size_t>(a)].rfind("u_", 0) == 0);
        }
    }
}

// (b) A rule whose compound operator premises are all today's shots gives
// exactly today's shots and keys and no chained shot: the shapes of rows 1.6
// and 2.2 and of the computed-key exception (D-1050) as their own tests hold
// them, and here row 2.17a's rule without its two `mac`
// (D-1113).
TEST(goal_demand, rules_with_only_todays_shots_are_unchanged) {
    const std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_1])", "(zzval[u_1,u_9,u_7,pi_2])",
        "(in2[u_9,pi_3,u_4])", "(in2[u_9,pi_4,u_7])", "(in2[u_9,pi_5,u_3])", "(in2[pi_5,pi_6,u_5])",
        "(zzcomp[pi_1,pi_2,pi_3,pi_6])", "(zzcomp[pi_4,pi_6,u_2,u_6])" };
    const auto levels = chainedLevels(rule);
    ASSERT_TRUE((levels.first == std::vector<int32_t>(rule.size(), 0)));
    ASSERT_TRUE((shotVariants(rule) == std::set<std::pair<std::string, std::string>>{
        { "(zzval[u_1,u_9,u_4,marker])", "AnchorFTA,in2,in2,in2,in2,zzcomp" },
        { "(zzval[u_1,u_9,u_7,marker])", "AnchorFTA,in2,in2,in2,in2,zzcomp" } }));
    ASSERT_EQ(shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_5])", "(zzval[u_1,u_9,u_7,pi_6])",
        "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])",
        "(zzcomp[pi_5,pi_6,pi_2,u_8])" }).size(), static_cast<std::size_t>(2));
}

// (c) A candidate whose input is only named (a typing), not defined, is no
// shot: nothing of it is installed, and today's shot keeps today's key, which
// holds the candidate as an ordinary premise
// (D-1113).
TEST(goal_demand, a_candidate_with_a_named_input_is_no_shot) {
    const std::set<std::pair<std::string, std::string>> found = shotVariants({
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_1])",
        "(in2[u_9,pi_3,u_4])", "(in2[u_9,pi_5,u_3])", "(in2[pi_5,pi_6,u_5])", "(in2[u_9,pi_4,u_7])",
        "(in[pi_9,u_1])", "(zzop[pi_3,pi_9,pi_6,pi_7])", "(zzcomp[pi_7,pi_1,u_2,u_6])" });
    ASSERT_TRUE((found == std::set<std::pair<std::string, std::string>>{
        { "(zzval[u_1,u_9,u_4,marker])", "AnchorFTA,in,in2,in2,in2,in2,zzop" } }));
}

// (d) A chained shot whose key has fewer than four premises other than the
// anchor installs nothing, even when its key is computed from the goal (the
// exception of D-1050 holds for today's shots only); today's shot, keyed by one
// function value, installs under that exception
// (D-1113).
TEST(goal_demand, a_chained_shot_below_the_floor_installs_nothing) {
    const std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_1])", "(in2[u_9,pi_3,u_4])",
        "(zzop[pi_1,pi_3,u_5,pi_7])", "(zzcomp[pi_7,pi_1,u_2,u_6])" };
    const auto levels = chainedLevels(rule);
    ASSERT_TRUE((levels.first == std::vector<int32_t>{ 0, 0, 0, 1, 0 }));
    ASSERT_TRUE((shotVariants(rule) == std::set<std::pair<std::string, std::string>>{
        { "(zzval[u_1,u_9,u_4,marker])", "AnchorFTA,in2" } }));
}

// (e) Two chained levels: a `zzop` that takes the output of a level-1 `zzop`
// has level 2. The level-1 keys leave out every premise that names a chained
// output (both levels); the level-2 key holds the two level-1 `zzop` and
// leaves out the relation on its own output
// (D-1113).
TEST(goal_demand, chained_shots_of_two_levels_have_their_level_keys) {
    std::vector<std::string> rule = kRow217a;
    rule.back() = "(zzop[pi_7,pi_3,pi_6,pi_9])";
    rule.push_back("(zzcomp[pi_9,pi_8,u_2,u_6])");
    const auto levels = chainedLevels(rule);
    ASSERT_TRUE((levels.first == std::vector<int32_t>{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 0 }));
    const std::set<std::pair<std::string, std::string>> chained = variantsOf(shotVariants(rule), "zzop");
    ASSERT_EQ(chained.size(), static_cast<std::size_t>(3));
    std::multiset<std::string> keys;
    for (const std::pair<std::string, std::string>& variant : chained) keys.insert(variant.second);
    ASSERT_TRUE((keys == std::multiset<std::string>{
        "AnchorFTA,in2,in2,in2,in2,zzval,zzval", "AnchorFTA,in2,in2,in2,in2,zzval,zzval",
        "AnchorFTA,in2,in2,in2,in2,zzop,zzop,zzval,zzval" }));
}

// (f) An input defined through a chain of two atomic function values: w =
// W(m) with m = s(n). The `zzop` that takes w is a chained shot of level 1 and
// its key holds both links; with m only typed it is no shot
// (D-1113).
TEST(goal_demand, an_input_defined_through_two_function_values) {
    const std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(zzval[u_1,u_9,u_4,pi_1])", "(in2[u_9,pi_5,u_3])", "(in2[pi_5,pi_6,u_5])",
        "(in2[u_9,pi_3,u_4])", "(in2[u_9,pi_4,u_7])",
        "(zzop[pi_1,u_2,pi_6,pi_7])", "(zzcomp[pi_7,pi_3,pi_4,u_6])" };
    const auto levels = chainedLevels(rule);
    ASSERT_TRUE((levels.first == std::vector<int32_t>{ 0, 0, 0, 0, 0, 0, 1, 0 }));
    const std::set<std::pair<std::string, std::string>> chained = variantsOf(shotVariants(rule), "zzop");
    ASSERT_EQ(chained.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(chained.begin()->second, std::string("AnchorFTA,in2,in2,in2,in2,zzval"));
    std::vector<std::string> typed = rule;
    typed[2] = "(in[pi_5,u_1])";
    ASSERT_TRUE((chainedLevels(typed).first == std::vector<int32_t>(typed.size(), 0)));
    ASSERT_TRUE(variantsOf(shotVariants(typed), "zzop").empty());
}

namespace {

    /// @brief Three function values over the goal's names, each defining a
    ///        rule variable of its own at depth 0: premises that let a key
    ///        reach the floor of four.
    const std::vector<std::string> kFiller = {
        "(in2[u_9,pi_4,u_3])", "(in2[pi_4,pi_5,u_8])", "(in2[u_9,pi_6,u_2])" };

    /// @brief The sorted key names of the goal-shot variants of @p keyText
    ///        with the marked operator @p op.
    std::multiset<std::string> keysOf(const std::vector<std::string>& keyText, const char* op) {
        std::multiset<std::string> keys;
        for (const std::pair<std::string, std::string>& v : variantsOf(shotVariants(keyText), op))
            keys.insert(v.second);
        return keys;
    }

} // namespace

// The key by effective depth (D-1113), on the
// reviewer's shape: x = A(n) and v = C(n) (`in2`), x = zzop(v, ...) (chained,
// level 1, a second definer of x) and e = zzop(x, ...) (chained, level 1: x
// has its shallow definer A(n)). The second shot keeps A(n) in its key (x has
// effective depth 0) and leaves out the first shot (a chained shot of its
// level); the first shot leaves out A(n) and the second shot, which name its
// own output. Both install, with their own keys, and no assert fires.
TEST(goal_demand, a_shared_output_keeps_its_shallow_definer_in_the_key) {
    std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in2[u_9,pi_1,u_4])", "(in2[u_9,pi_2,u_7])",
        "(zzop[pi_2,u_5,u_6,pi_1])", "(zzop[pi_1,u_5,u_6,pi_3])" };
    rule.insert(rule.end(), kFiller.begin(), kFiller.end());
    ASSERT_TRUE((chainedLevels(rule).first == std::vector<int32_t>{ 0, 0, 0, 1, 1, 0, 0, 0 }));
    ASSERT_TRUE((keysOf(rule, "zzop") == std::multiset<std::string>{
        "AnchorFTA,in2,in2,in2,in2", "AnchorFTA,in2,in2,in2,in2,in2" }));
}

// A shot whose key names none of its inputs installs nothing
// (D-1113): the input y of zzop(u_1, y, u_3) = e is
// defined only by 2 + e = y, which names the shot's own output e (e has the
// shallower definer A(n)); both leave the key, and the shot, a chained shot of
// level 1, installs nothing although its key holds four premises.
TEST(goal_demand, a_shot_whose_key_names_no_input_installs_nothing) {
    std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in2[u_9,pi_1,u_4])", "(in3[u_2,pi_1,pi_2,u_4])", "(zzop[u_1,pi_2,u_3,pi_1])",
        "(in2[u_9,pi_7,u_7])" };
    rule.insert(rule.end(), kFiller.begin(), kFiller.end());
    ASSERT_TRUE((chainedLevels(rule).first == std::vector<int32_t>{ 0, 0, 0, 1, 0, 0, 0, 0 }));
    ASSERT_TRUE(keysOf(rule, "zzop").empty());
}

// A candidate whose output also stands at one of its inputs is no candidate
// (D-1113): the fired premise would carry `marker`
// twice. zzop(x, u_5, x) = x with x = A(n) gets no level and installs nothing.
TEST(goal_demand, a_candidate_whose_output_is_an_input_is_no_shot) {
    std::vector<std::string> rule = {
        "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
        "(in2[u_9,pi_1,u_4])", "(zzop[pi_1,u_5,pi_1,pi_1])" };
    rule.insert(rule.end(), kFiller.begin(), kFiller.end());
    ASSERT_TRUE((chainedLevels(rule).first == std::vector<int32_t>(rule.size(), 0)));
    ASSERT_TRUE(keysOf(rule, "zzop").empty());
}

// (g) A fired chained shot hands on its marked premise with the fired values
// of its inputs and `marker` at its output, under a main batch's restricted
// join and under the incubators' join: the join fires the two `zzop`
// variants of row 2.17a's shape on the block's rows into marker records
// mac(x,b,w,marker) and mac(y,a,w,marker) with the arguments x, b, w (and y,
// a, w), and applying the records stages them as integration preparations, the
// form `marksCompoundOutput` accepts (D-1113).
TEST(goal_demand, a_fired_chained_shot_carries_its_input_values) {
  for (const bool mainBatch : { true, false }) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    // A main batch's restricted join (`prover_initialization.cpp`: distinct
    // values, no reflexivity, no canonical rows, the request gates) and the
    // incubators' join.
    ea.parameters.join_distinct_binding = mainBatch;
    ea.parameters.join_reflexivity = !mainBatch;
    ea.parameters.join_canonical_rows = !mainBatch;
    ea.parameters.join_request_limits = mainBatch;
    gl::tests::JoinModeOn joinOn;
    gl::Memory& m = ea.body;
    std::vector<gl::StrSpan> key;
    for (const std::string& k : kRow217a) key.emplace_back(k);
    ea.admissionMarkers.makeNormalizedKeysForAdmission(key.data(), static_cast<int32_t>(key.size()),
        m.joinRules,
        gl::JoinRuleStore::kPoolAll | gl::JoinRuleStore::kPoolLocal | gl::JoinRuleStore::kPoolNewLocal,
        m.nameMap, m.ruleInterner, sp("(zzgoal[u_1,u_3,u_4])"), /*minNumOperatorsKey=*/100,
        sp("(>[]flatRule(=[9,9]))"), sp("main"), /*ruleOwner=*/0, gl::RuleIndexOp{}, nullptr,
        /*integrationJustified=*/true, /*goalNearMiss=*/true);
    for (const char* row : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(zzval[1,9,4,x])", "(zzval[1,9,7,y])",
            "(in2[9,a,4])", "(in2[9,b,7])", "(in2[9,m,3])", "(in2[m,w,5])" }) {
        const gl::IntEncodedExpr e = gl::encodeExpression(sp(row), sp("main"), m.nameMap);
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                    gl::StatementFlags{ true, false });
        m.intLocalEncodedStatements.push_back(e);
        m.intLocalEncodedStatementsDelta.push_back(e);
        // The join reads a row only when its core is used as a premise.
        m.lbMemory.usedAsPremiseCorePairs.mint(gl::packInt32Pair(e.nameId, 0));
    }
    gl::tests::admitEveryStatementShape(m);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    std::atomic<int64_t> line{ gl::kNoDoomLine };
    ea.phase2Executor.performElem2(m, 0u, 1, gl::SplitStumpRef{}, pages, line);
    pages.seal();
    // The join's marker records: the marked premise and its arguments other
    // than `marker`, sorted.
    std::set<std::string> fired;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!r.isMarker || r.isOrdis2Demand) return;
        std::string text = r.rplExpr2.toStdString() + " args";
        for (int32_t i = 0; i < r.markerArgsSorted.size(); ++i) text += " " + r.markerArgsSorted[i].toStdString();
        fired.insert(text);
    });
    // The staging the marker records feed: the integration preparations the
    // drain serves.
    gl::SealedPageSet* parts[1] = { &pages };
    ea.ruleEvaluator.applyFiringRecords(m, parts, 1);
    std::set<std::string> staged;
    for (const gl::DeferredIntegrationPrep& rec : m.deferredIntegrationPreps)
        staged.insert(gl::StrSpan(rec.expression).toStdString());
    m.deferredIntegrationPreps.clear();
    m.admissionKeysAlgebra.clear();
    m.admissionKeysOrdis2.clear();
    m.catchPermissionRecords.clear();
    pages.freePages();
    ASSERT_EQ(fired.count("(zzop[x,b,w,marker]) args b w x"), static_cast<std::size_t>(1));
    ASSERT_EQ(fired.count("(zzop[y,a,w,marker]) args a w y"), static_cast<std::size_t>(1));
    ASSERT_EQ(staged.count("(zzop[x,b,w,marker])"), static_cast<std::size_t>(1));
    ASSERT_EQ(staged.count("(zzop[y,a,w,marker])"), static_cast<std::size_t>(1));
    ASSERT_TRUE(ea.admissionPolicy.marksCompoundOutput(sp("(zzop[x,b,w,marker])")));
    ASSERT_TRUE(ea.admissionPolicy.marksCompoundOutput(sp("(zzop[y,a,w,marker])")));
  }
}

// The marked rule search on rung 1.4b's shape: the head binds 1, k and 4 and
// leaves its output open; the one operator premise carrying the open value,
// `zzop[p,d,w,e]`, is reported with its four present premises. The ground
// search finds no operator premise with four present premises; a head that
// repeats its output variable, and an operator premise with three present
// premises, report nothing (D-892).
TEST(goal_demand, marked_rule_search_demands_the_operator_carrying_the_value) {
    gl::tests::ProverFixture ea("FTA");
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

    /// @brief The shape of the gate lemma Hb0 of HWD row 2.5a (`notGate[i0,
    ///        i1,a,c]` gives a < 2) in a block: the compound operator `zzop`
    ///        (as `notGate`, its output c at slot 3) gives the relation
    ///        `preorder[N,+,a,i2]`; the anchor's names are fixed.
    const char* const kGateLemma = "(>[9,10](zzop[u_2,u_6,9,10])(preorder[u_1,u_4,9,u_7]))";

    /// @brief The rule of `notWord` in its block: A(i) = a and B(i) = b give
    ///        the gate of a and b; the words A and B are fixed names.
    const char* const kWordRule = "(>[1,2](in2[1,2,u_10])(>[3](in2[1,3,u_11])(zzop[u_2,u_6,2,3])))";

    /// @brief The goal of row 2.5a's subproof in the fixture's names: the
    ///        value a1 of A at the index is below the bound 7.
    const char* const kBitGoal = "(preorder[1,4,a1,7])";

    /// @brief What the rule read of one goal gives: its shots and its atomic
    ///        function value questions, each in order.
    struct RuleQuestions {
        std::vector<std::string> shots;
        std::vector<std::string> questions;
    };

    /// @brief Run the rule read of @p goal at @p validity and collect the
    ///        shots and the value questions it gives, in order; the value
    ///        path is walked when @p askValues is true.
    RuleQuestions ruleQuestions(gl::tests::ProverFixture& ea, const char* goal, const char* validity,
                                bool askValues = true) {
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(strings);
        const gl::NameId scope = ea.body.nameMap.lookup(sp(validity));
        RuleQuestions out;
        ea.integrationProcessor.forEachGoalRuleShot(ea.body, sp(goal), scope, strings, gen, askValues,
            [&](gl::StrSpan shot) { out.shots.push_back(shot.toStdString()); },
            [&](gl::StrSpan question) { out.questions.push_back(question.toStdString()); });
        return out;
    }

    /// @brief Run the rule read of @p goal at @p validity for shots only (the
    ///        read of a goal that states no function value) and collect the
    ///        shots it gives, in order.
    std::vector<std::string> ruleShots(gl::tests::ProverFixture& ea, const char* goal, const char* validity) {
        return ruleQuestions(ea, goal, validity, /*askValues=*/false).shots;
    }

    /// @brief Register @p goal at @p scope in the block's goal registry.
    void addGoal(gl::Memory& m, const char* goal, gl::NameId scope) {
        m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode(sp(goal)), scope), nullptr, 0);
    }

    /// @brief Whether the block recorded @p shot at `main`.
    bool shotRecordedAtMain(gl::Memory& m, const char* shot) {
        const int32_t expression = m.valueInterner.lookup(sp(shot));
        return expression != 0 && m.lbMemory.goalShots.lookup(
            gl::packInt32Pair(expression, static_cast<int32_t>(gl::NameMap::MAIN_ID))) != 0;
    }

} // namespace

// Row 2.5a's chain on the fixture's shapes (D-1051):
// the goal a1 < 7 binds the head of the gate lemma, whose one compound
// premise has only its output open, so the rule gives the shot
// `zzop[2,6,a1,marker]`. The marked rule search then takes the two-premise
// rule of `notWord` below the four-premise floor: its carrying premise B(i) =
// b is an atomic function value and its present premise A(i) = a names the
// variable the head fixed to a1. `askRulesOfGoals` records the shot at the
// goal's scope and serves it once; a second ask adds nothing.
TEST(goal_demand, goal_asks_the_rule_that_concludes_it) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, kGateLemma);
    install(ea, kWordRule);
    const std::vector<std::string> shots = ruleShots(ea, kBitGoal, "main");
    ASSERT_EQ(shots.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(shots[0], std::string("(zzop[2,6,a1,marker])"));
    const std::vector<Variant> found = search(ea, "(zzop[2,6,a1,marker])", "main");
    ASSERT_EQ(found.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(found[0].marked, std::string("3"));
    ASSERT_TRUE((found[0].key == std::vector<std::string>{ "(in2[1,u_a1,u_10])", "(in2[1,3,u_11])" }));
    ASSERT_TRUE(found[0].identity.find("(in2[1,marker,u_11])") != std::string::npos);
    addGoal(m, kBitGoal, gl::NameMap::MAIN_ID);
    ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    ASSERT_TRUE(shotRecordedAtMain(m, "(zzop[2,6,a1,marker])"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
    ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
}

// A rule gives no shot when a premise other than the shot keeps an open
// argument other than the shot's output, when a second compound premise has
// an open output of its own, when its compound premise has a second open
// argument, or when its head does not bind the goal
// (D-1051). A premise that names nothing open but the
// shot's output (a typing of the value, a function value at it, a negated
// premise on it) does not block the shot. A rule with two premises of the
// shot's shape gives no shot, also when they share one output variable. A
// negated goal and a goal with a nested expression ask no rule.
TEST(goal_demand, goal_rule_read_skips_rules_outside_its_conditions) {
    const auto shotsOf = [](const char* rule) {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        install(ea, rule);
        return ruleShots(ea, kBitGoal, "main");
    };
    // A second premise keeps the open argument 11.
    ASSERT_TRUE(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[11](in2[9,11,u_3])(preorder[u_1,u_4,9,u_7])))").empty());
    // A second premise names nothing open but the shot's output: a function
    // value at it, a typing of it.
    ASSERT_EQ(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[](in2[u_5,10,u_3])(preorder[u_1,u_4,9,u_7])))").size(),
        static_cast<std::size_t>(1));
    {
        const std::vector<std::string> typed =
            shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[](in[10,u_1])(preorder[u_1,u_4,9,u_7])))");
        ASSERT_EQ(typed.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(typed[0], std::string("(zzop[2,6,a1,marker])"));
    }
    // A second premise names the shot's output and one more open variable.
    ASSERT_TRUE(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[11](in2[11,10,u_3])(preorder[u_1,u_4,9,u_7])))").empty());
    // Two compound premises with open outputs of their own.
    ASSERT_TRUE(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[11](zzval[u_2,u_6,9,11])(preorder[u_1,u_4,9,u_7])))")
        .empty());
    // Two compound premises that share one output variable.
    ASSERT_TRUE(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[](zzval[u_2,u_6,9,10])(preorder[u_1,u_4,9,u_7])))")
        .empty());
    // A negated premise that names only the shot's output and `u_` names.
    ASSERT_EQ(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(>[]!(in[10,u_1])(preorder[u_1,u_4,9,u_7])))").size(),
        static_cast<std::size_t>(1));
    // The compound premise has a second open argument.
    ASSERT_TRUE(shotsOf("(>[9,10,11](zzop[u_2,11,9,10])(preorder[u_1,u_4,9,u_7]))").empty());
    // The head's fixed name u_8 does not bind the goal's 7.
    ASSERT_TRUE(shotsOf("(>[9,10](zzop[u_2,u_6,9,10])(preorder[u_1,u_4,9,u_8]))").empty());
    // The gate lemma itself gives its shot (the control of the four cases).
    ASSERT_EQ(shotsOf(kGateLemma).size(), static_cast<std::size_t>(1));

    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, kGateLemma);
    install(ea, kWordRule);
    addGoal(m, "!(preorder[1,4,a1,7])", gl::NameMap::MAIN_ID);
    addGoal(m, "(>[x](preorder[1,4,x,7])(preorder[1,4,a1,7]))", gl::NameMap::MAIN_ID);
    ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 0);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
}

// A theorem-store rule keeps its anchor premise's variables (the gate lemma
// as the store holds it): the rule read binds them to the block's anchor
// element slot by slot, so the shot is written in the block's names; a block
// with no anchor element in its chain gets no shot from such a rule
// (D-1051).
TEST(goal_demand, goal_rule_read_binds_the_anchor_to_the_block_anchor) {
    const char* const anchoredLemma =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](zzop[2,6,9,10])(preorder[1,4,9,7])))";
    {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        gl::Memory root;
        gl::Memory anchor;
        anchor.parentMemory = &root;
        anchor.setExprKey("(AnchorFTA[N,z,s,p,m,o,t,d])");
        ea.body.parentMemory = &anchor;
        install(ea, anchoredLemma);
        const std::vector<std::string> shots = ruleShots(ea, "(preorder[N,p,a1,t])", "main");
        // A goal whose fixed names differ from the block's anchor binds nothing.
        const std::vector<std::string> foreign = ruleShots(ea, "(preorder[N,q,a1,t])", "main");
        ea.body.parentMemory = nullptr;
        ASSERT_EQ(shots.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(shots[0], std::string("(zzop[z,o,a1,marker])"));
        ASSERT_TRUE(foreign.empty());
    }
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    install(ea, anchoredLemma);
    ASSERT_TRUE(ruleShots(ea, "(preorder[1,4,a1,7])", "main").empty());
}

// The second floor exception of the marked rule search
// (AdmissionPolicy::presentPremisesNameShotValues,
// D-1051): taken when the carrying premise is a
// function value that is read off (atomic, or a compound whose definition is
// a recipe) and every present premise, the anchor aside, names a variable the
// head fixed; refused when a present premise names none (a `u_` name the rule
// already had does not count), when no present premise is positive, and when
// the carrying premise is a compound whose definition is no recipe. A premise
// naming the open value is not present. The search hands only a positive
// operator premise with one output slot as the carrying premise (asserted),
// so a relation never reaches the predicate.
TEST(goal_demand, present_premises_name_shot_values_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto names = [&](const std::vector<std::string>& texts, int32_t carrying) {
        std::vector<gl::StrSpan> premises;
        for (const std::string& text : texts) premises.emplace_back(text);
        const gl::StrSpan headBound[1] = { sp("2") };
        return ea.admissionPolicy.presentPremisesNameShotValues(premises.data(),
            static_cast<int32_t>(premises.size()), carrying, headBound, 1);
    };
    const std::string anchor = "(AnchorFTA[1,u_2,3,4,5,u_6,7,8])";
    ASSERT_TRUE(names({ "(in2[1,2,u_10])", "(in2[1,3,u_11])" }, 1));
    ASSERT_TRUE(names({ anchor, "(in2[1,2,u_10])", "(in2[1,3,u_11])" }, 2));
    ASSERT_TRUE(names({ "(in2[1,2,u_10])", "(in2[1,3,u_11])", "!(=[3,u_12])" }, 1));
    // A present premise that names no variable the head fixed.
    ASSERT_FALSE(names({ "(in2[1,2,u_10])", "(in2[1,3,u_11])", "(in2[1,4,u_12])" }, 1));
    ASSERT_FALSE(names({ "(in2[1,2,u_10])", "(in2[1,3,u_11])", "!(=[1,u_12])" }, 1));
    // A `u_` name the rule already had is not a variable the head fixed.
    ASSERT_FALSE(names({ "(in2[1,u_2,u_10])", "(in2[1,3,u_11])" }, 1));
    // No positive present premise beside the anchor.
    ASSERT_FALSE(names({ anchor, "(in2[1,3,u_11])" }, 1));
    ASSERT_FALSE(names({ "!(=[2,u_12])", "(in2[2,3,u_11])" }, 1));
    // The carrying premise is a compound operator: taken when its definition
    // is a recipe, refused when it is none.
    ASSERT_TRUE(names({ "(in2[1,2,u_10])", "(zzval[u_1,1,u_11,3])" }, 1));
    ASSERT_FALSE(names({ "(in2[1,2,u_10])", "(zzhidden[u_1,1,u_11,3])" }, 1));
}

// An anchor constant is no value of the shot (D-1051):
// a theorem-store rule keeps its anchor variables, so the head binding fixes
// i0 (variable 2) to the shot's names. A present premise that names only
// that anchor constant does not let the rule below the floor; the same rule
// with a present premise that names the shot's input a (variable 10) is
// taken. Neither present premise computes the value (a relation), so the
// first floor exception (D-894) answers no in both.
TEST(goal_demand, marked_rule_search_does_not_count_anchor_constants_as_shot_values) {
    const auto variantsOf = [](const char* rule) {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        install(ea, rule);
        return search(ea, "(zzop[2,6,a1,marker])", "main");
    };
    ASSERT_TRUE(variantsOf("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,2,9])"
        "(>[11](in2[9,11,5])(zzop[2,6,10,11]))))").empty());
    const std::vector<Variant> taken = variantsOf("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](preorder[1,4,10,9])(>[11](in2[9,11,5])(zzop[2,6,10,11]))))");
    ASSERT_EQ(taken.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(taken[0].marked, std::string("11"));
    ASSERT_TRUE(taken[0].identity.find("(in2[9,marker,5])") != std::string::npos);
}

// A block that phase 1 discharged (`isActive` false at the drain) asks no
// rules, so the drain does no further work there (D-816,
// D-1051): with the gate lemma, the word rule and a
// new goal, the stamp moves but no shot is recorded and no variant
// installed.
TEST(goal_demand, a_discharged_block_asks_no_rules) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, kGateLemma);
    install(ea, kWordRule);
    addGoal(m, kBitGoal, gl::NameMap::MAIN_ID);
    m.isActive = false;
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_TRUE(m.goalShotRulesStamp >= 0);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 0);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
    m.isActive = true;
}

// The marked rule search applies the second floor exception only as stated
// (D-1051): with a present premise that names no
// variable the head fixed, and with a compound whose definition is no recipe
// carrying the value, a two-premise rule reports nothing; a compound whose
// definition is a recipe carrying it is a function value that is read off
// (D-1045), and the rule is reported.
TEST(goal_demand, marked_rule_search_refuses_weakly_keyed_rules_below_the_floor) {
    const auto variantsOf = [](const char* rule) {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        install(ea, rule);
        return search(ea, "(zzop[2,6,a1,marker])", "main");
    };
    ASSERT_EQ(variantsOf(kWordRule).size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(variantsOf("(>[1,2,3](in2[1,u_9,u_10])(>[](in2[1,3,u_11])(zzop[u_2,u_6,2,3])))").empty());
    ASSERT_EQ(variantsOf("(>[1,2](in2[1,2,u_10])(>[3](zzval[u_1,1,u_11,3])(zzop[u_2,u_6,2,3])))").size(),
        static_cast<std::size_t>(1));
    ASSERT_TRUE(variantsOf("(>[1,2](in2[1,2,u_10])(>[3](zzhidden[u_1,1,u_11,3])(zzop[u_2,u_6,2,3])))").empty());
}

// The rerun gate passes when a goal is added and the rules are unchanged
// (D-1051): a drain with no new goal and no new rule
// keeps the stamp; once the goal arrives the next drain asks the gate lemma,
// records the shot and installs the demand of the word rule, once.
TEST(goal_demand, a_new_goal_passes_the_rerun_gate) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, kGateLemma);
    install(ea, kWordRule);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    const int64_t stamp = m.goalShotRulesStamp;
    ASSERT_TRUE(stamp >= 0);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_EQ(m.goalShotRulesStamp, stamp);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 0);
    addGoal(m, kBitGoal, gl::NameMap::MAIN_ID);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_TRUE(m.goalShotRulesStamp != stamp);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    ASSERT_TRUE(shotRecordedAtMain(m, "(zzop[2,6,a1,marker])"));
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 1);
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
// compute a variable when each, the anchor aside, is a function value at
// determined arguments in some order and the variable is determined at the
// end; a premise asking for a predecessor, a typing, a negated premise or an
// undetermined variable give false.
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
    // A compound operator premise whose definition is a recipe of function
    // values evaluates.
    ASSERT_TRUE(computes({ anchor, "(in2[u_2,10,u_F])", "(zzop[u_1,10,u_F,12])" }, "12"));
    ASSERT_TRUE(computes({ anchor, "(zzop[u_1,u_2,u_F,10])", "(in3[10,u_2,12,4])" }, "12"));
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

// AdmissionPolicy::premisesEvaluate, the one walk of the computing-rule test
// (D-893, D-894,
// D-1050): asked with a variable it answers as
// premisesComputeVariable; asked with an empty span it answers whether every
// premise, the anchor aside, is a function value at determined arguments in
// some order, as for a goal shot's key. A typing, a negated premise, an output
// already determined and an input no premise determines make it false; the
// anchor alone evaluates vacuously.
TEST(computed_compound, premises_evaluate_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto evaluates = [&](const std::vector<std::string>& texts, const char* variable) {
        std::vector<gl::StrSpan> premises;
        for (const std::string& text : texts) premises.emplace_back(text);
        return ea.admissionPolicy.premisesEvaluate(premises.data(),
            static_cast<int32_t>(premises.size()), sp(variable));
    };
    const auto computes = [&](const std::vector<std::string>& texts, const char* variable) {
        std::vector<gl::StrSpan> premises;
        for (const std::string& text : texts) premises.emplace_back(text);
        return ea.integrationProcessor.premisesComputeVariable(premises.data(),
            static_cast<int32_t>(premises.size()), sp(variable));
    };
    const std::string anchor = "(AnchorFTA[u_1,u_2,3,4,5,6,7,8])";
    const std::vector<std::string> recipe = { anchor, "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(in3[10,11,12,4])" };
    // With a variable: the answer of premisesComputeVariable.
    ASSERT_TRUE(evaluates(recipe, "12"));
    ASSERT_TRUE(computes(recipe, "12"));
    ASSERT_FALSE(evaluates(recipe, "13"));
    ASSERT_FALSE(computes(recipe, "13"));
    // Without a variable: every premise evaluates.
    ASSERT_TRUE(evaluates(recipe, ""));
    // Row 2.2's shot key: the successor of k, then the weight at it, in
    // either order.
    const std::string shotAnchor = "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
    ASSERT_TRUE(evaluates({ shotAnchor, "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])" }, ""));
    ASSERT_TRUE(evaluates({ "(in2[pi_1,pi_2,u_5])", shotAnchor, "(in2[u_9,pi_1,u_3])" }, ""));
    ASSERT_TRUE(evaluates({ shotAnchor, "(in2[u_9,pi_1,u_3])", "(in2[pi_1,pi_2,u_5])" }, "pi_2"));
    ASSERT_FALSE(evaluates({ shotAnchor, "(in2[u_9,pi_1,u_3])" }, "pi_2"));
    // A typing of an open variable evaluates nothing.
    ASSERT_FALSE(evaluates({ shotAnchor, "(in[pi_1,u_1])" }, ""));
    // A compound operator whose definition is a recipe evaluates.
    ASSERT_TRUE(evaluates({ shotAnchor, "(in2[u_9,pi_1,u_3])", "(zzop[u_1,u_9,pi_1,pi_3])" }, ""));
    // A negated premise evaluates nothing.
    ASSERT_FALSE(evaluates({ shotAnchor, "!(in2[u_9,pi_1,u_3])" }, ""));
    // An output the goal already fixes evaluates nothing.
    ASSERT_FALSE(evaluates({ shotAnchor, "(in2[u_9,u_10,u_3])" }, ""));
    // An input no premise determines.
    ASSERT_FALSE(evaluates({ shotAnchor, "(in2[pi_1,pi_2,u_5])" }, ""));
    // The anchor alone evaluates vacuously; a variable must still be determined.
    ASSERT_TRUE(evaluates({ shotAnchor }, ""));
    ASSERT_TRUE(evaluates({ anchor }, "4"));
    ASSERT_FALSE(evaluates({ anchor }, "12"));
}

// The marked rule search takes a rule that computes the shot's value below
// the four-premise floor (D-894): rung 1.4a's shape gives
// the demand of the product with its two present premises; the ground search
// keeps the floor.
TEST(goal_demand, marked_rule_search_takes_a_computing_rule_below_the_floor) {
    gl::tests::ProverFixture ea("FTA");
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

// A rule whose premises are compound values computes the head's value when
// each compound's definition is a recipe of function values (D-893,
// D-1045); the fixture's `zzop` is
// one.
TEST(computed_compound, a_rule_over_recipe_compound_values_closes_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
                "(>[12](zzop[1,10,9,12])(zzval[1,2,9,12]))))");
    ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
    // The same head over atomic values computes it.
    install(ea, kComputingRule);
    ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
}

namespace {

    /// @brief Register the synthetic configured compound operator @p name
    ///        of @p category with the compiled @p elements over its
    ///        parameters `u_1` to `u_<arity>`, its output at @p outputSlot,
    ///        uniquely definable (tests only).
    void addOperatorShape(gl::tests::ProverFixture& ea, const std::string& name, const char* category,
                          const std::vector<std::string>& elements, int32_t arity, int32_t outputSlot) {
        std::string signature = "(" + name + "[";
        std::string configSignature = signature;
        for (int32_t a = 1; a <= arity; ++a) {
            signature += (a > 1 ? "," : "") + std::string("u_") + std::to_string(a);
            configSignature += (a > 1 ? "," : "") + std::to_string(a);
        }
        signature += "])";
        configSignature += "])";
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)[name] =
            gl::LogicalEntity(category, elements, signature, arity);
        ce::CoreExpressionConfig config;
        config.arity = arity;
        config.signature = configSignature;
        config.definition = configSignature;
        for (int32_t a = 0; a < arity; ++a)
            if (a != outputSlot) config.inputIndices.push_back(a);
        config.outputIndices = { outputSlot };
        config.uniquelyDefinableIndices = { outputSlot };
        config.symmetric = false;
        config.typedThroughElements = false;
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)[name] = config;
        gl::CompiledDefinitionFixture::operators(ea.definitions).insert(name);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
    }

    /// @brief Give the numbered entity @p name the configuration entry that
    ///        the compile gives every numbered entity at run time
    ///        (`StructuralCompiler::extendCoreExpressionMap`): its arity and
    ///        signature, no input and no output slot (tests only).
    void addNumberedEntityConfig(gl::tests::ProverFixture& ea, const std::string& name, int32_t arity) {
        std::string signature = "(" + name + "[";
        for (int32_t a = 1; a <= arity; ++a) signature += (a > 1 ? "," : "") + std::to_string(a);
        signature += "])";
        ce::CoreExpressionConfig config;
        config.arity = arity;
        config.signature = signature;
        config.definition = signature;
        config.symmetric = false;
        config.typedThroughElements = false;
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)[name] = config;
        gl::CompiledDefinitionFixture::sync(ea.definitions);
    }

    /// @brief The FTA fixture's recipe shapes: `zzmac` (the compiled shape
    ///        of `mac[+,*,p,d,w,e]`: t = d·w, e = p + t); `zznest` (a function
    ///        value, then a numbered existence whose bound variable has the
    ///        same spelling as the outer one); `zzcell` (the compiled shape of
    ///        `termAt[*,i,W,A,t]`: A(i) = a, then a numbered existence with
    ///        W(i) = w and a·w = t); `zzouter` (`zzmac`, then a function value
    ///        of its result); and the shapes that are no recipe: `zzhid` (a
    ///        typed hidden object), `zzneg` (a negated element), `zzpv` (as
    ///        `placeVal`: a term object `zzterm` whose definition holds a
    ///        typing and an implication) and `zzimp` (an implication). The
    ///        numbered entities (`existence9501`, `existence9502` and
    ///        `zzterm`'s implication `implication9501`) are compiled entities
    ///        with the configuration entry the compile gives them at run
    ///        time, so that a compile step that walks every entity (the
    ///        disintegration packages) finds each element's entity.
    void addRecipeShapes(gl::tests::ProverFixture& ea) {
        addOperatorShape(ea, "zzmac", "existence", { "(in3[u_4,u_5,1,u_2])", "(in3[u_3,1,u_6,u_1])" }, 6, 5);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence9501"] =
            gl::LogicalEntity("existence", { "(in2[u_1,1,u_2])", "(in2[1,u_3,u_2])" },
                "(existence9501[u_1,u_2,u_3])", 3);
        addNumberedEntityConfig(ea, "existence9501", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence9502"] =
            gl::LogicalEntity("existence", { "(in2[u_1,1,u_2])", "(in3[u_3,1,u_4,u_5])" },
                "(existence9502[u_1,u_2,u_3,u_4,u_5])", 5);
        addNumberedEntityConfig(ea, "existence9502", 5);
        addOperatorShape(ea, "zzcell", "existence", { "(in2[u_2,1,u_4])", "(existence9502[u_2,u_3,1,u_5,u_1])" },
            5, 4);
        addOperatorShape(ea, "zznest", "existence", { "(in2[u_1,1,u_2])", "(existence9501[1,u_3,u_4])" }, 4, 3);
        addOperatorShape(ea, "zzouter", "existence", { "(zzmac[u_1,u_2,u_3,u_4,u_5,1])", "(in2[1,u_6,u_2])" },
            6, 5);
        addOperatorShape(ea, "zzhid", "existence", { "(in[1,u_1])", "(in2[1,u_4,u_3])" }, 4, 3);
        addOperatorShape(ea, "zzneg", "existence", { "(in2[u_1,1,u_2])", "!(in2[1,u_4,u_3])" }, 4, 3);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["implication9501"] =
            gl::LogicalEntity("implication", { "(in2[1,2,u_1])", "(in[2,u_2])" }, "(implication9501[u_1,u_2])", 2);
        addNumberedEntityConfig(ea, "implication9501", 2);
        addOperatorShape(ea, "zzterm", "and", { "(in[u_3,u_1])", "(implication9501[u_3,u_2])" }, 3, 2);
        addOperatorShape(ea, "zzpv", "existence", { "(zzterm[u_1,u_2,1])", "(in2[1,u_4,u_3])" }, 4, 3);
        addOperatorShape(ea, "zzimp", "implication", { "(in2[u_1,u_4,u_2])" }, 4, 3);
    }

    /// @brief Rung 1.4b's shape with the successor 3 in its head: r = 9 the
    ///        predecessor of k = 10, p = 11 the value at r of the word 12, d
    ///        and w the values of the word and of the function 5 at k, and
    ///        `zzop[p,d,w,e]` give the value e at k.
    const char* const kStepRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11,12](zzval[3,9,12,11])(>[13](in2[10,13,12])(>[14](in2[10,14,5])"
        "(>[15](zzop[11,13,14,15])(zzval[3,10,12,15])))))))";

    /// @brief Make @p m a step block with the recursion hypothesis
    ///        `(in2[rec,k,s])`.
    void makeStepBlock(gl::Memory& m) {
        m.recursionHypothesisId = m.nameMap.encode(sp("(in2[rec,k,s])"));
    }

} // namespace

// AdmissionPolicy::compoundDefinitionIsRecipe
// (D-1045,
// D-1048): `mac`'s shape
// is a recipe for its output, also with a numbered existence followed inside
// (its bound variable renamed apart; the numbered existence carries its
// run-time configuration entry and is still followed) and with a recipe
// compound inside; termAt's shape, whose second witness lies in a numbered
// existence, is a recipe; a typed hidden object, a negated element, a term
// object whose definition holds a typing and an implication, an implication,
// and `mac` asked for an input are not.
TEST(computed_compound, recipe_definition_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    const auto recipe = [&](const char* premise, int32_t outputSlot) {
        return ea.admissionPolicy.compoundDefinitionIsRecipe(sp(premise), outputSlot, 0);
    };
    ASSERT_TRUE(recipe("(zzmac[u_4,u_5,p,d,w,e])", 5));
    ASSERT_TRUE(recipe("(zznest[u_1,u_2,u_3,e])", 3));
    ASSERT_TRUE(recipe("(zzcell[u_1,u_2,u_3,u_4,t])", 4));
    ASSERT_TRUE(recipe("(zzouter[u_4,u_5,p,d,w,e])", 5));
    ASSERT_TRUE(recipe("(zzop[u_1,u_2,u_3,e])", 3));
    ASSERT_FALSE(recipe("(zzmac[u_4,u_5,p,d,w,e])", 2));
    ASSERT_FALSE(recipe("(zzhid[u_1,u_2,u_3,e])", 3));
    ASSERT_FALSE(recipe("(zzneg[u_1,u_2,u_3,e])", 3));
    ASSERT_FALSE(recipe("(zzpv[u_1,u_2,u_3,e])", 3));
    ASSERT_FALSE(recipe("(zzimp[u_1,u_2,u_3,e])", 3));
    // The depth bound: asked at depth 6 the definition is walked at 7, below
    // the bound of 8; asked at depth 7 it is no recipe.
    ASSERT_TRUE(ea.admissionPolicy.compoundDefinitionIsRecipe(sp("(zzmac[u_4,u_5,p,d,w,e])"), 5, 6));
    ASSERT_FALSE(ea.admissionPolicy.compoundDefinitionIsRecipe(sp("(zzmac[u_4,u_5,p,d,w,e])"), 5, 7));
}

// AdmissionPolicy::functionValueShape (D-1011,
// D-1045): the shape test that
// functionValueIsReadOff and the walk of premisesEvaluate share. An atomic
// function application has the shape and is no compound; a compound operator
// has it whether its definition is a recipe or not (the shape does not read
// the definition); a negated premise, an empty text and the anchor (no output
// slot) do not have it, and the outputs stay untouched.
TEST(computed_compound, function_value_shape_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    int32_t out = -1;
    bool compound = true;
    ASSERT_TRUE(ea.admissionPolicy.functionValueShape(sp("(in2[u_2,10,u_F])"), out, compound));
    ASSERT_EQ(out, 1);
    ASSERT_FALSE(compound);
    out = -1;
    compound = false;
    ASSERT_TRUE(ea.admissionPolicy.functionValueShape(sp("(zzmac[u_4,u_5,p,d,w,e])"), out, compound));
    ASSERT_EQ(out, 5);
    ASSERT_TRUE(compound);
    out = -1;
    compound = false;
    ASSERT_TRUE(ea.admissionPolicy.functionValueShape(sp("(zzhid[u_1,u_2,u_3,e])"), out, compound));
    ASSERT_EQ(out, 3);
    ASSERT_TRUE(compound);
    out = 7;
    compound = false;
    ASSERT_FALSE(ea.admissionPolicy.functionValueShape(sp("!(in2[u_2,10,u_F])"), out, compound));
    ASSERT_FALSE(ea.admissionPolicy.functionValueShape(gl::StrSpan(), out, compound));
    ASSERT_FALSE(ea.admissionPolicy.functionValueShape(sp("(AnchorFTA[u_1,u_2,3,4,5,6,7,8])"), out, compound));
    ASSERT_EQ(out, 7);
    ASSERT_FALSE(compound);
    // functionValueIsReadOff adds the recipe question for a compound.
    int32_t readOut = -1;
    ASSERT_TRUE(ea.admissionPolicy.functionValueIsReadOff(sp("(zzmac[u_4,u_5,p,d,w,e])"), 0, readOut));
    ASSERT_EQ(readOut, 5);
    readOut = -1;
    ASSERT_FALSE(ea.admissionPolicy.functionValueIsReadOff(sp("(zzhid[u_1,u_2,u_3,e])"), 0, readOut));
    ASSERT_EQ(readOut, -1);
}

// The walk of AdmissionPolicy::premisesEvaluate reads a compound premise whose
// definition is a recipe as a function value
// (D-1045): `mac`'s shape at
// determined inputs evaluates; at an undetermined input, with its output
// already determined, or as the `placeVal`-like shape it does not.
TEST(computed_compound, premises_evaluate_a_recipe_compound) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    const auto evaluates = [&](const std::vector<std::string>& texts, const char* variable) {
        std::vector<gl::StrSpan> premises;
        for (const std::string& text : texts) premises.emplace_back(text);
        return ea.admissionPolicy.premisesEvaluate(premises.data(),
            static_cast<int32_t>(premises.size()), sp(variable));
    };
    const std::string anchor = "(AnchorFTA[u_1,u_2,3,4,5,6,7,8])";
    ASSERT_TRUE(evaluates({ anchor, "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(zzmac[4,5,u_P,10,11,12])" }, "12"));
    ASSERT_TRUE(evaluates({ anchor, "(zzmac[4,5,u_P,10,11,12])", "(in2[u_2,11,5])", "(in2[u_2,10,u_F])" }, ""));
    ASSERT_FALSE(evaluates({ anchor, "(in2[u_2,11,5])", "(zzmac[4,5,u_P,10,11,12])" }, "12"));
    ASSERT_FALSE(evaluates({ anchor, "(in2[u_2,10,u_F])", "(in2[u_2,11,5])", "(zzmac[4,5,u_P,10,11,u_E])" }, ""));
    ASSERT_FALSE(evaluates({ anchor, "(in2[u_2,10,u_F])", "(zzpv[u_1,10,u_F,12])" }, "12"));
    ASSERT_TRUE(evaluates({ anchor, "(in2[u_2,10,u_F])", "(zznest[u_1,10,u_F,12])" }, "12"));
}

// ruleComputesCompound over a recipe compound
// (D-1045): rung 1.4a's shape with
// `mac`'s shape for the product computes the value; with the `placeVal`-like
// shape in its place it does not.
TEST(computed_compound, a_rule_over_a_recipe_compound_computes) {
    const char* const shot = "(zzval[u_1,u_2,u_F,pi_1])";
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        addRecipeShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
            "(>[11](in2[2,11,5])(>[12](zzmac[4,5,6,10,11,12])(zzval[1,2,9,12])))))");
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
    }
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
        "(>[12](zzpv[1,10,9,12])(zzval[1,2,9,12]))))");
    ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
}

// A rule whose premise is the value of a compound whose definition is no
// recipe computes nothing (D-893,
// D-1045): with only such a rule
// visible (the `placeVal`-like `zzpv`) no part of the compound's definition
// is held.
TEST(computed_compound, a_rule_over_non_recipe_compound_values_does_not_close_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[2,10,9])"
                "(>[12](zzpv[1,10,9,12])(zzval[1,2,9,12]))))");
    ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    bool held[8] = {};
    gl::WorkInstruction wi(&arena);
    buildCompoundInstruction(wi, "pi_1", "pi_2");
    ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body,
        gl::NameMap::MAIN_ID, held));
    for (const bool h : held) { ASSERT_FALSE(h); }
}

namespace {

    /// @brief File @p wi under @p key at the scope @p scopeName in the
    ///        block's integration demands, as `prepareIntegrationCore2` does;
    ///        returns the packed key.
    int64_t fileUnderAt(gl::Memory& m, gl::WorkInstruction& wi, const char* key, gl::StrSpan scopeName) {
        gl::ScratchArena& arena = genArenaOfTests();
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, sp(key), scopeName);
        gl::ScratchScope runScope(arena);
        int32_t runLen = 0;
        const int32_t* run = gl::ArenaIntegrationMap::flattenRun(wi, m.valueInterner, arena, runLen);
        gl::ArenaIntegrationMap::fileInstruction(m.overallHashMemory.admissionMapIntegration, pk, run, runLen,
            m.valueInterner, arena);
        return pk;
    }

    /// @brief An instruction of the goal `zzgoal` whose compound `zzval`
    ///        (output pi_1) is defined by the compound part @p inner (by
    ///        default `zzop` with output pi_2, of arity @p innerArity) and a
    ///        product: the root, `zzval`, the inner part with its two
    ///        function values, the product and the root's consumer.
    void buildNestedCompoundInstruction(gl::WorkInstruction& wi,
                                        const std::string& inner = "(zzop[u_1,u_2,u_F,pi_2])",
                                        int32_t innerArity = 4) {
        const std::string compound = "(zzval[u_1,u_2,u_F,pi_1])";
        const std::string product = "(in3[pi_2,u_2,pi_1,u_4])";
        const std::string consumer = "(in2[pi_1,u_q,u_F])";
        commitPart(wi, "existence", "(existence953[u_1,u_2,u_F,u_q])", { compound, consumer }, 4);
        commitPart(wi, "existence", compound, { inner, product }, 4);
        commitPart(wi, "existence", inner, { "(in2[u_1,pi_3,u_2])", "(in2[pi_3,pi_2,u_F])" }, innerArity);
        commitPart(wi, "atomic", product, { "" }, 4);
        commitPart(wi, "atomic", consumer, { "" }, 3);
        commitPart(wi, "atomic", "(in2[u_1,pi_3,u_2])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[pi_3,pi_2,u_F])", { "" }, 3);
        wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
        wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    }

} // namespace

// IntegrationProcessor::forEachStoredInstruction
// (D-1045): the walk loads every
// instruction stored under a key whose scope the filter accepts, with its
// goal and the key's scope, skips the other keys, and stops at the first
// visit that returns true.
TEST(computed_compound, stored_instruction_walk_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("walk_child"));
    const std::string childScope = m.nameMap.decodeView(child).toStdString();
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    {
        gl::WorkInstruction first(&arena);
        buildNestedCompoundInstruction(first);
        fileUnderAt(m, first, "(zzval[u_1,u_2,u_F,marker])", sp("main"));
        gl::WorkInstruction second(&arena);
        buildCompoundInstruction(second, "pi_1", "pi_2");
        fileUnderAt(m, second, "(zzval[u_1,u_2,u_F,marker])", gl::StrSpan(childScope));
    }
    const auto& filed = m.overallHashMemory.admissionMapIntegration;
    std::vector<std::pair<gl::NameId, std::string>> seen;
    const auto collect = [&](const gl::WorkInstruction& record, gl::NameId scope) {
        seen.emplace_back(scope, record.goal().toStdString());
        ASSERT_EQ(record.entityCount(), scope == child ? 5 : 7);
        return false;
    };
    ASSERT_FALSE(gl::IntegrationProcessor::forEachStoredInstruction(m, filed, arena,
        [](gl::NameId) { return true; }, collect));
    ASSERT_EQ(seen.size(), static_cast<std::size_t>(2));
    for (const auto& entry : seen) ASSERT_EQ(entry.second, std::string("(zzgoal[u_1,u_2,u_F])"));
    seen.clear();
    ASSERT_FALSE(gl::IntegrationProcessor::forEachStoredInstruction(m, filed, arena,
        [&](gl::NameId scope) { return scope == child; }, collect));
    ASSERT_EQ(seen.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(seen[0].first, child);
    int32_t visits = 0;
    ASSERT_TRUE(gl::IntegrationProcessor::forEachStoredInstruction(m, filed, arena,
        [](gl::NameId) { return true; },
        [&](const gl::WorkInstruction&, gl::NameId) { ++visits; return true; }));
    ASSERT_EQ(visits, 1);
}

namespace {

    /// @brief Know @p statement at @p scope in the block's statement store.
    void knowAt(gl::Memory& m, const std::string& statement, gl::NameId scope) {
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(statement), scope), true, false);
    }

    /// @brief Put one equivalence class of @p names at @p scope and rebuild
    ///        the canonical views, as the class fixtures do.
    void putClassAt(gl::Memory& m, gl::NameId scope, const std::set<std::string>& names) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(names, m.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        const std::vector<int32_t> lengths = { static_cast<int32_t>(blob.size()) };
        m.equivalenceClassesMap.inner().assignRun(scope, blob.data(), lengths.data(), 1);
        seedFixtureCanonicalClasses(m);
    }

    /// @brief The block's prepared integrations: its prepared marked
    ///        templates plus its prepared unmarked templates.
    int32_t preparedCount(gl::Memory& m) {
        return m.integrationPreparedMarker.count() + m.integrationPrepared.count();
    }

    /// @brief Whether the integration of @p marked was prepared at `main`.
    bool preparedAtMain(gl::Memory& m, const std::string& marked) {
        int64_t key = 0;
        return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(marked),
                   gl::StrSpan("main", 4), key)
            && m.integrationPreparedMarker.lookup(key) != 0;
    }

    /// @brief Whether the algebra admission key @p marked is filed at `main`.
    bool algebraDemandAtMain(gl::Memory& m, const std::string& marked) {
        int64_t key = 0;
        return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(marked),
                   gl::StrSpan("main", 4), key)
            && m.overallHashMemory.admissionMap.lookup(key) != 0;
    }

    /// @brief Stage the deferred preparation of `(zzval[1,K,4,marker])` at
    ///        `main`, as a fired marker of a copy that no integration rule
    ///        owns stages it.
    void stageNamedValueMarker(gl::Memory& m, gl::SealedPageSet& pages) {
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const int32_t copy = m.ruleInterner.encode(std::string("(unownedCopy)"));
        const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(zzval[1,K,4,marker])"),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
    }

} // namespace

// ruleComputesCompound over a recipe compound
// (D-1047): a rule whose premise
// reads a function that only the rule fixes (the term sequence G of a local
// rule, `(in2[1,2,u_G])`) computes the compound only where a statement known
// at the scope or an ancestor names that function's value at the bound
// index; such a premise whose index is an earlier premise's output names no
// value. Over a compound whose definition is no recipe the rule computes as
// before, and so does a rule whose fixed names all belong to the compound or
// to the anchor (rung 1.4a's shape, a local rule over the compound's own
// function).
TEST(computed_compound, rule_reading_its_own_function_computes_only_a_named_value) {
    const char* const shot = "(zzval[u_1,u_2,u_F,pi_1])";
    {
        // (a) No value of G at the index 2 is known at main: the rule does
        // not compute zzval, whose definition is a recipe of two function
        // values.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        ASSERT_TRUE(ea.admissionPolicy.compoundDefinitionIsRecipe(sp(shot), 3, 0));
        install(ea, "(>[1,2](in2[1,2,u_G])(zzval[u_1,1,u_F,2]))");
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(m, sp(shot), gl::NameMap::MAIN_ID));
        // A value of G at another index names nothing; a value at the index
        // known only in a descendant scope serves that scope, not main.
        const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("own_function_child"));
        knowAt(m, "(in2[3,v,G])", gl::NameMap::MAIN_ID);
        knowAt(m, "(in2[2,v,G])", child);
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(m, sp(shot), gl::NameMap::MAIN_ID));
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(m, sp(shot), child));
        // (b) The value of G at the index 2 known at main: the rule computes
        // zzval there, as before.
        knowAt(m, "(in2[2,w,G])", gl::NameMap::MAIN_ID);
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(m, sp(shot), gl::NameMap::MAIN_ID));
    }
    {
        // A premise that reads G at an earlier premise's output: no value of
        // G is named at a bound index, whatever values of G are known.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2,3](in2[1,3,u_F])(>[](in2[3,2,u_G])(zzval[u_1,1,u_F,2])))");
        knowAt(m, "(in2[7,8,G])", gl::NameMap::MAIN_ID);
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(m, sp(shot), gl::NameMap::MAIN_ID));
    }
    {
        // (c) The same rule over zzhidden, whose definition types a hidden
        // object (no recipe): the rule computes it with no value of G known,
        // as before.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        const char* const hiddenShot = "(zzhidden[u_1,u_2,u_F,pi_1])";
        ASSERT_FALSE(ea.admissionPolicy.compoundDefinitionIsRecipe(sp(hiddenShot), 3, 0));
        install(ea, "(>[1,2](in2[1,2,u_G])(zzhidden[u_1,1,u_F,2]))");
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(hiddenShot), gl::NameMap::MAIN_ID));
    }
    {
        // (d) Rung 1.4a's shape: every fixed name of its bound premises is an
        // argument of zzval or of the anchor premise, so the rule computes
        // zzval with no statement known.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, kComputingRule);
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
    }
    {
        // A local rule whose fixed function is zzval's own argument F: it
        // computes zzval with no statement known.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2](in2[1,2,u_F])(zzval[u_1,1,u_F,2]))");
        ASSERT_TRUE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp(shot), gl::NameMap::MAIN_ID));
    }
}

namespace {

    /// @brief The three parts of the value of `zzcell` (the shape of
    ///        `termAt[*,i,W,A,t]`) at the index 10 of the words 12 (A) and 11
    ///        (W) under the product 5: A(10) = d, W(10) = w, d * w = v.
    const char* const kCellParts[3] = { "(in2[10,d,12])", "(in2[10,w,11])", "(in3[d,w,v,5])" };

    /// @brief File the install-time demand of a rule whose one premise is
    ///        `zzcell` at those arguments with its output unbound
    ///        (`AdmissionMemory::updateAdmissionMap`, the single-marker
    ///        branch), at `main`.
    void fileCellDemand(gl::tests::ProverFixture& ea, gl::Memory& m) {
        const std::string element = "(zzcell[5,10,11,12,9])";
        const gl::StrSpan chain[1] = { gl::StrSpan(element) };
        const gl::StrSpan fixed[4] = { sp("10"), sp("11"), sp("12"), sp("5") };
        ea.admissionMemory.updateAdmissionMap(m, chain, 1, fixed, 4,
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, 0, sp("main"));
    }

    /// @brief Whether a chain of the block's rules concludes a positive
    ///        statement whose text starts with @p headPrefix.
    bool ruleWithHead(gl::Memory& m, const char* headPrefix) {
        const std::string prefix(headPrefix);
        for (int32_t id = 1; id <= m.overallHashMemory.originals.count(); ++id) {
            gl::StrSpan chain[64];
            const int32_t n = gl::IntegrationProcessor::decodeOriginalChain(m, id, chain, 64);
            if (n > 0 && chain[n - 1].toStdString().rfind(prefix, 0) == 0) return true;
        }
        return false;
    }

    /// @brief Whether @p expression is a prepared unmarked integration
    ///        template at `main` (the entry Case B mints for its root).
    bool groundPreparedAtMain(gl::Memory& m, const std::string& expression) {
        int64_t key = 0;
        return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(expression),
                   gl::StrSpan("main", 4), key)
            && m.integrationPrepared.lookup(key) != 0;
    }

    /// @brief Compile the integration sets of `zzcell` and of its inner
    ///        existence, and the disintegration package of every existence,
    ///        as the compile prepares them, so that Case B can install the
    ///        sets and the dry run of a ground preparation can disintegrate
    ///        the instance.
    void compileCellIntegrationSets(gl::tests::ProverFixture& ea) {
        ea.integrationRuleCompiler.compileIntegrationImplications("existence9502");
        ea.integrationRuleCompiler.compileIntegrationImplications("zzcell");
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    }

} // namespace

// AdmissionPolicy::flattenRecipeDefinition
// (D-1048): `zzcell`, the
// shape of termAt, flattens to its three function values, its inner numbered
// existence followed although it carries a configuration entry, the
// parameters as their `u_` tokens, the output as `o_` and the two bound
// variables renamed apart; an implication's definition does not flatten.
TEST(evaluated_compound, flatten_follows_the_numbered_existence) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    gl::StrSpan leaves[gl::AdmissionPolicy::kRecipeLeafCap];
    int32_t leafN = 0;
    ASSERT_TRUE(ea.admissionPolicy.flattenRecipeDefinition(sp("(zzcell[u_1,u_2,u_3,u_4,t])"), 4, 0, strings,
        leaves, leafN));
    ASSERT_EQ(leafN, 3);
    ASSERT_EQ(leaves[0].toStdString(), std::string("(in2[u_2,v0_1,u_4])"));
    ASSERT_EQ(leaves[1].toStdString(), std::string("(in2[u_2,v1_1,u_3])"));
    ASSERT_EQ(leaves[2].toStdString(), std::string("(in3[v0_1,v1_1,o_,u_1])"));
    ASSERT_FALSE(ea.admissionPolicy.flattenRecipeDefinition(sp("(zzimp[u_1,u_2,u_3,e])"), 3, 0, strings,
        leaves, leafN));
}

// IntegrationProcessor::namedValueOfMarkedPremise
// (D-1048): the value a
// statement known at the scope or an ancestor gives to the marked output, a
// non-local row included, read as its class representative there; nothing
// for a statement at another index or for one known only in a descendant
// scope.
TEST(evaluated_compound, named_value_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_value_child"));
    const std::string childName = m.nameMap.decode(child);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    gl::ScratchString value;
    const auto named = [&](const std::string& scope) {
        return ea.integrationProcessor.namedValueOfMarkedPremise(m, sp("(in2[10,marker,12])"), gl::StrSpan(scope),
            strings, value);
    };
    ASSERT_FALSE(named("main"));
    knowAt(m, "(in2[11,x,12])", root);
    ASSERT_FALSE(named("main"));
    knowAt(m, "(in2[10,d,12])", child);
    ASSERT_FALSE(named("main"));
    ASSERT_TRUE(named(childName));
    ASSERT_EQ(gl::StrSpan(value).toStdString(), std::string("d"));
    gl::upsertStatementKey(m.intKnownStatements,
        gl::packStatementKey(m.nameMap.encode(sp("(in2[10,e,12])")), root), /*local=*/false, false);
    ASSERT_TRUE(named("main"));
    ASSERT_EQ(gl::StrSpan(value).toStdString(), std::string("e"));
    putClassAt(m, root, { "e", "f" });
    ASSERT_TRUE(named("main"));
    const std::string representative = gl::StrSpan(value).toStdString();
    ASSERT_TRUE(representative == "e" || representative == "f");
}

// IntegrationProcessor::evaluateRecipeFromKnownStatements
// (D-1048): `zzcell`, the
// shape of termAt, evaluates from A(10) = d, W(10) = w and d * w = v to
// (zzcell[5,10,11,12,v]). With the product unknown it is not evaluable; with
// the product known only in a child scope it is evaluable there and not at
// main; the product known as a non-local row at main counts.
TEST(evaluated_compound, evaluation_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("evaluation_child"));
    const std::string childName = m.nameMap.decode(child);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    gl::ScratchString ground;
    const auto evaluates = [&](const std::string& scope) {
        return ea.integrationProcessor.evaluateRecipeFromKnownStatements(m, sp("(zzcell[5,10,11,12,marker])"),
            gl::StrSpan(scope), strings, ground);
    };
    knowAt(m, kCellParts[0], root);
    knowAt(m, kCellParts[1], root);
    ASSERT_FALSE(evaluates("main"));
    knowAt(m, kCellParts[2], child);
    ASSERT_FALSE(evaluates("main"));
    ASSERT_TRUE(evaluates(childName));
    ASSERT_EQ(gl::StrSpan(ground).toStdString(), std::string("(zzcell[5,10,11,12,v])"));
    gl::upsertStatementKey(m.intKnownStatements,
        gl::packStatementKey(m.nameMap.encode(sp(kCellParts[2])), root), /*local=*/false, false);
    ASSERT_TRUE(evaluates("main"));
    ASSERT_EQ(gl::StrSpan(ground).toStdString(), std::string("(zzcell[5,10,11,12,v])"));
}

// IntegrationProcessor::prepareEvaluatedCompoundPremise at the install demand
// (D-1048): with the three
// parts of zzcell's value known, the install-time demand of a rule whose
// premise is zzcell with its output unbound files its key and prepares the
// ground instance (zzcell[5,10,11,12,v]): Case B records its root as prepared
// and installs a rule that concludes zzcell.
TEST(evaluated_compound, demand_prepares_the_ground_instance) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    compileCellIntegrationSets(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    m.level = 1;
    for (const char* part : kCellParts) knowAt(m, part, gl::NameMap::MAIN_ID);
    ASSERT_FALSE(ruleWithHead(m, "(zzcell["));
    fileCellDemand(ea, m);
    ASSERT_TRUE(algebraDemandAtMain(m, "(zzcell[5,10,11,12,marker])"));
    ASSERT_TRUE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
    ASSERT_TRUE(ruleWithHead(m, "(zzcell["));
}

// IntegrationProcessor::prepareEvaluatedCompoundPremises, the re-check
// (D-1048): the demand is
// filed before the parts are known, so it prepares nothing; once the
// parts are known, the pass of retireInstructionsInsideComputedCompounds
// prepares the ground instance; a further pass prepares nothing new.
TEST(evaluated_compound, recheck_prepares_when_the_parts_arrive_after_the_demand) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    compileCellIntegrationSets(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    m.level = 1;
    fileCellDemand(ea, m);
    ASSERT_TRUE(algebraDemandAtMain(m, "(zzcell[5,10,11,12,marker])"));
    ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m);
    ASSERT_FALSE(ruleWithHead(m, "(zzcell["));
    for (const char* part : kCellParts) knowAt(m, part, gl::NameMap::MAIN_ID);
    ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m);
    ASSERT_TRUE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
    ASSERT_TRUE(ruleWithHead(m, "(zzcell["));
    const int32_t prepared = m.integrationPrepared.count();
    const int32_t rules = m.overallHashMemory.originals.count();
    ea.integrationProcessor.prepareEvaluatedCompoundPremises(m);
    ASSERT_EQ(m.integrationPrepared.count(), prepared);
    ASSERT_EQ(m.overallHashMemory.originals.count(), rules);
}

// IntegrationProcessor::prepareEvaluatedCompoundPremise prepares nothing
// (D-1048) for a compound
// whose definition is no recipe (`zzhidden`, a typed hidden object), for a
// recipe compound whose value a known statement names, and for a premise of
// another shape.
TEST(evaluated_compound, non_recipe_or_named_premise_prepares_nothing) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    knowAt(m, "(in[x,1])", gl::NameMap::MAIN_ID);
    knowAt(m, "(in2[x,7,F])", gl::NameMap::MAIN_ID);
    const int32_t before = m.integrationPrepared.count() + m.integrationPreparedMarker.count();
    ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(zzhidden[1,2,F,marker])"),
        sp("main"), false));
    knowAt(m, "(zzval[1,2,F,7])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(zzval[1,2,F,marker])"),
        sp("main"), false));
    ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(in2[1,marker,F])"), sp("main"),
        false));
    ASSERT_EQ(m.integrationPrepared.count() + m.integrationPreparedMarker.count(), before);
}

// IntegrationProcessor::prepareEvaluatedCompoundPremise prepares only where
// the demand's decision is `needed`
// (D-1048): with the
// three parts of zzcell's value known, so that its recipe evaluates, a
// premise that is a held part inside a computed compound (a stored
// instruction whose compound zzval a visible rule computes lists zzcell in
// zzval's definition: `insideComputedCompound`) and a premise whose value a
// known statement names (`namedByStatement`) prepare no ground instance,
// neither at the install demand nor at the re-check.
TEST(evaluated_compound, premise_not_needed_prepares_no_ground_instance) {
    using Construction = gl::IntegrationProcessor::MarkedPremiseConstruction;
    const auto setUp = [](gl::tests::ProverFixture& ea) {
        addShotShapes(ea);
        addRecipeShapes(ea);
        compileCellIntegrationSets(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        for (const char* part : kCellParts) knowAt(m, part, gl::NameMap::MAIN_ID);
    };
    const auto decision = [](gl::tests::ProverFixture& ea) {
        return ea.integrationProcessor.markedCompoundPremiseConstruction(ea.body,
            sp("(zzcell[5,10,11,12,marker])"), sp("main"));
    };
    const auto preparesNothing = [](gl::tests::ProverFixture& ea) {
        gl::Memory& m = ea.body;
        fileCellDemand(ea, m);
        ASSERT_TRUE(algebraDemandAtMain(m, "(zzcell[5,10,11,12,marker])"));
        ASSERT_FALSE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
        ASSERT_FALSE(ruleWithHead(m, "(zzcell["));
        ASSERT_EQ(ea.integrationProcessor.prepareEvaluatedCompoundPremises(m), 0);
        ASSERT_FALSE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
        ASSERT_FALSE(ruleWithHead(m, "(zzcell["));
    };
    {
        gl::tests::ProverFixture ea("FTA");
        setUp(ea);
        gl::Memory& m = ea.body;
        install(ea, kComputingRule);
        {
            gl::ScratchArena& arena = genArenaOfTests();
            gl::ScratchScope frame(arena);
            gl::WorkInstruction wi(&arena);
            buildNestedCompoundInstruction(wi, "(zzcell[u_5,u_10,u_11,u_12,pi_2])", 5);
            fileUnderAt(m, wi, "(zzval[u_1,u_2,u_F,marker])", sp("main"));
        }
        {
            gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            gl::ScratchScope frame(strings);
            gl::ScratchString ground;
            ASSERT_TRUE(ea.integrationProcessor.evaluateRecipeFromKnownStatements(m,
                sp("(zzcell[5,10,11,12,marker])"), sp("main"), strings, ground));
        }
        ASSERT_TRUE(decision(ea) == Construction::insideComputedCompound);
        preparesNothing(ea);
    }
    gl::tests::ProverFixture ea("FTA");
    setUp(ea);
    knowAt(ea.body, "(zzcell[5,10,11,12,v])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(decision(ea) == Construction::namedByStatement);
    preparesNothing(ea);
}

// IntegrationProcessor::scopePreparesNoIntegration
// (D-1048): the scope
// tests that prepareIntegration shares. `main`, an ordinary child scope and a
// name the map does not hold (id 0) refuse nothing; an integration trial
// scope, a scope below it and the usefulness scope refuse; in compressor mode
// every scope refuses.
TEST(evaluated_compound, scope_refusal_matrix) {
    gl::tests::ProverFixture ea("FTA");
    gl::NameMap& nm = ea.body.nameMap;
    const gl::NameId main = nm.encode(sp("main"));
    ASSERT_EQ(main, gl::NameMap::MAIN_ID);
    const gl::NameId child = nm.encodePush(main, sp("(implication8[a])"));
    const gl::NameId trial = nm.encodePush(main, sp("integration_int_0_lev_6_119"));
    const gl::NameId belowTrial = nm.encodePush(trial, sp("(implication7[a])"));
    const gl::NameId useful = nm.encode(gl::StrSpan(gl::ScopeSyntax::kUsefulnessScopeName,
        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kUsefulnessScopeName) - 1)));
    const auto refused = [&](gl::NameId scope) {
        return ea.integrationProcessor.scopePreparesNoIntegration(ea.body, scope);
    };
    ASSERT_FALSE(refused(main));
    ASSERT_FALSE(refused(child));
    ASSERT_FALSE(refused(0));
    ASSERT_TRUE(refused(trial));
    ASSERT_TRUE(refused(belowTrial));
    ASSERT_TRUE(refused(useful));
    ea.parameters.compressor_mode = true;
    ASSERT_TRUE(refused(main));
    ASSERT_TRUE(refused(0));
    ea.parameters.compressor_mode = false;
}

// IntegrationProcessor::prepareEvaluatedCompoundPremise at a restricted scope
// (D-1048): with zzcell's
// three parts known at `main`, its premise at an integration trial scope
// below `main` is not evaluated and prepares nothing, whether the caller
// passes the decision or not; the same premise at `main` prepares the ground
// instance.
TEST(evaluated_compound, restricted_scope_is_not_evaluated) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    compileCellIntegrationSets(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    m.level = 1;
    const gl::NameId trial = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("integration_int_0_lev_6_119"));
    const std::string trialName = m.nameMap.decode(trial);
    for (const char* part : kCellParts) knowAt(m, part, gl::NameMap::MAIN_ID);
    const int32_t before = m.integrationPrepared.count() + m.integrationPreparedMarker.count();
    ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(zzcell[5,10,11,12,marker])"),
        gl::StrSpan(trialName), false));
    ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(zzcell[5,10,11,12,marker])"),
        gl::StrSpan(trialName), true));
    ASSERT_EQ(m.integrationPrepared.count() + m.integrationPreparedMarker.count(), before);
    ASSERT_TRUE(ea.integrationProcessor.prepareEvaluatedCompoundPremise(m, sp("(zzcell[5,10,11,12,marker])"),
        sp("main"), false));
    ASSERT_TRUE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
}

// IntegrationProcessor::prepareEvaluatedCompoundPremiseNoDrain (D-1011,
// D-1048): inside the
// caller's active work queue, as the install demand calls it, the inner form
// refuses a restricted scope and prepares the ground instance at `main`; the
// work it defers stays on the caller's queue until the caller drains it.
TEST(evaluated_compound, no_drain_form_shares_the_callers_queue) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    compileCellIntegrationSets(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    m.level = 1;
    const gl::NameId trial = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("integration_int_0_lev_6_119"));
    const std::string trialName = m.nameMap.decode(trial);
    for (const char* part : kCellParts) knowAt(m, part, gl::NameMap::MAIN_ID);
    {
        gl::LogicalBlockWorkQueue queue;
        gl::ActiveWorkQueueGuard guard(queue);
        ASSERT_FALSE(ea.integrationProcessor.prepareEvaluatedCompoundPremiseNoDrain(m,
            sp("(zzcell[5,10,11,12,marker])"), gl::StrSpan(trialName), true));
        ASSERT_TRUE(ea.integrationProcessor.prepareEvaluatedCompoundPremiseNoDrain(m,
            sp("(zzcell[5,10,11,12,marker])"), sp("main"), false));
        ea.integrationProcessor.drainWorkQueue(queue);
        ASSERT_TRUE(queue.empty());
    }
    ASSERT_TRUE(groundPreparedAtMain(m, "(zzcell[5,10,11,12,v])"));
}

// markedCompoundPremiseIsSettled
// (D-1041): a
// compound operator with the marker at its uniquely definable output is
// settled when a statement known at the scope or an ancestor names the value,
// arguments compared by class at the scope. Not settled: no such statement,
// another fixed argument, a statement known only in a descendant scope, an
// expression without a marker, a marker at another slot, a negated premise,
// an output that is not uniquely definable, and a `u_` rule variable among
// the other arguments.
TEST(settled_premise, gate_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("settled_child"));
    const std::string childName = m.nameMap.decodeView(child).toStdString();
    const auto settled = [&](const char* marked, const std::string& scope) {
        return ea.integrationProcessor.markedCompoundPremiseIsSettled(m, sp(marked), gl::StrSpan(scope));
    };
    // No statement names the value yet.
    ASSERT_FALSE(settled("(zzval[1,K,4,marker])", "main"));
    knowAt(m, "(zzval[1,K,4,v])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(settled("(zzval[1,K,4,marker])", "main"));
    // A statement at an ancestor counts.
    ASSERT_TRUE(settled("(zzval[1,K,4,marker])", childName));
    // One fixed argument differs.
    ASSERT_FALSE(settled("(zzval[1,K,5,marker])", "main"));
    // A statement known only in a descendant scope.
    knowAt(m, "(zzval[2,K,4,w])", child);
    ASSERT_FALSE(settled("(zzval[2,K,4,marker])", "main"));
    ASSERT_TRUE(settled("(zzval[2,K,4,marker])", childName));
    // No marker: a ground compound to be proved.
    ASSERT_FALSE(settled("(zzval[1,K,4,v])", "main"));
    // A marker at a slot that is not the output, a negated premise.
    ASSERT_FALSE(settled("(zzval[1,marker,4,v])", "main"));
    ASSERT_FALSE(settled("!(zzval[1,K,4,marker])", "main"));
    // A marker at an output that is not uniquely definable.
    knowAt(m, "(zzfun[1,K,4,v])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(settled("(zzfun[1,K,4,marker])", "main"));
    // A rule variable among the other arguments: the known-version check
    // alone would settle it, the shape test does not.
    knowAt(m, "(zzval[u_1,K,4,v])", gl::NameMap::MAIN_ID);
    const gl::StrSpan ruleVariableRun[3] = { sp("4"), sp("K"), sp("u_1") };
    ASSERT_TRUE(ea.integrationProcessor.knownVersionSettlesMarkedPremise(sp("(zzval[u_1,K,4,marker])"),
        ruleVariableRun, 3, m, sp("main")));
    ASSERT_FALSE(settled("(zzval[u_1,K,4,marker])", "main"));
    // An argument equal to the statement's only through a class of the scope.
    knowAt(m, "(zzval[3,J,4,x])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(settled("(zzval[3,L,4,marker])", "main"));
    putClassAt(m, gl::NameMap::MAIN_ID, { "J", "L" });
    ASSERT_TRUE(settled("(zzval[3,L,4,marker])", "main"));
}

// A fired marker's staged preparation of a compound operator with its output
// marked prepares nothing and files no integration instruction when a
// statement known at the firing scope names the value; without that statement
// it is prepared and files its instructions
// (D-1041,
// D-568).
TEST(settled_premise, drain_prepares_no_integration_for_a_named_value) {
    for (const bool known : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        if (known) knowAt(m, "(zzval[1,K,4,v])", gl::NameMap::MAIN_ID);
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        stageNamedValueMarker(m, pages);
        const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
        const int32_t preparedBefore = preparedCount(m);
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        if (known) {
            ASSERT_FALSE(preparedAtMain(m, "(zzval[1,K,4,marker])"));
            ASSERT_EQ(preparedCount(m), preparedBefore);
            ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
        } else {
            ASSERT_TRUE(preparedAtMain(m, "(zzval[1,K,4,marker])"));
            ASSERT_TRUE(m.overallHashMemory.admissionMapIntegration.count() > filedBefore);
        }
        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    }
}

// The check runs when the staged preparation is executed, not when the marker
// is staged: a statement that names the value after the staging and before
// the drain counts, and nothing is prepared or filed
// (D-1041).
TEST(settled_premise, statement_known_between_staging_and_drain_counts) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    m.level = 1;
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    stageNamedValueMarker(m, pages);
    ASSERT_FALSE(ea.integrationProcessor.markedCompoundPremiseIsSettled(m, sp("(zzval[1,K,4,marker])"),
        sp("main")));
    knowAt(m, "(zzval[1,K,4,v])", gl::NameMap::MAIN_ID);
    const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
    const int32_t preparedBefore = preparedCount(m);
    ea.admissionMemory.drainDeferredIntegrationPreps(m);
    ASSERT_FALSE(preparedAtMain(m, "(zzval[1,K,4,marker])"));
    ASSERT_EQ(preparedCount(m), preparedBefore);
    ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
    m.deferredIntegrationPreps.clear();
    pages.seal();
    pages.freePages();
}

// A rule's install-time premise-completion demand: the premise `zzval` with
// only its output unbound files its admission key in both cases, but its
// integration is prepared only when no statement known at the install scope
// names the value
// (D-1041).
TEST(settled_premise, install_prepares_no_integration_for_a_named_value) {
    for (const bool known : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        if (known) knowAt(m, "(zzval[1,K,4,v])", gl::NameMap::MAIN_ID);
        const std::string element = "(zzval[1,K,4,9])";
        const gl::StrSpan chain[1] = { gl::StrSpan(element) };
        const gl::StrSpan fixed[3] = { sp("1"), sp("4"), sp("K") };
        const int32_t preparedBefore = preparedCount(m);
        const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
        ea.admissionMemory.updateAdmissionMap(m, chain, 1, fixed, 3,
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, 0, sp("main"));
        ASSERT_TRUE(algebraDemandAtMain(m, "(zzval[1,K,4,marker])"));
        if (known) {
            ASSERT_FALSE(preparedAtMain(m, "(zzval[1,K,4,marker])"));
            ASSERT_EQ(preparedCount(m), preparedBefore);
            ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
        } else {
            ASSERT_TRUE(preparedAtMain(m, "(zzval[1,K,4,marker])"));
        }
    }
}

// The derived demand of a recursion-owned chain: the statement
// `zzop[1,2,3,p]` re-keys the chain `zzop[1,2,3,9]`, `zzval[9,K,4,10]`, and
// `zzval[p,K,4,marker]` is filed in both cases, but its integration is
// prepared only when no statement known at the scope names the value
// (D-1041,
// D-413).
TEST(settled_premise, recursion_demand_prepares_no_integration_for_a_named_value) {
    for (const bool known : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        {
            const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap,
                std::string("(zzop[1,2,3,marker])"), std::string("main"));
            gl::AdmissionMapValue value;
            for (const char* element : { "(zzop[1,2,3,9])", "(zzval[9,K,4,10])" })
                value.key.push_back(m.valueInterner.encode(std::string(element)));
            for (const char* arg : { "1", "2", "3", "4", "K" })
                value.remainingArgs.push_back(m.valueInterner.encode(std::string(arg)));
            value.standardMaxAdmissionDepth = 1;
            value.standardMaxSecondaryNumber = 2;
            value.flag = true;
            gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
            gl::insertAdmissionValue(m.overallHashMemory.admissionMap, key, value, m.valueInterner, arena);
        }
        if (known) knowAt(m, "(zzval[p,K,4,v])", gl::NameMap::MAIN_ID);
        ea.admissionMemory.updateAdmissionMapRecursion(sp("(zzop[1,2,3,p])"), m, sp("main"), true);
        ASSERT_TRUE(algebraDemandAtMain(m, "(zzval[p,K,4,marker])"));
        if (known) {
            ASSERT_FALSE(preparedAtMain(m, "(zzval[p,K,4,marker])"));
        } else {
            ASSERT_TRUE(preparedAtMain(m, "(zzval[p,K,4,marker])"));
        }
    }
}

namespace {

    /// @brief The law `zzlaw[N,1,K,4]`: an existence of w with `in[w,N]` and
    ///        `zzval[1,K,4,w]`, so woken under `zzval[1,K,4,marker]` it names
    ///        the value of `zzval` at 1, K, 4.
    const char* const kOfferingLaw = "(zzlaw[N,1,K,4])";

    /// @brief The demand key the law offers its value to.
    const char* const kOfferedKey = "(zzval[1,K,4,marker])";

    /// @brief Compile the law's existence `zzlaw` into the fixture.
    void addOfferingLaw(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzlaw"] =
            gl::LogicalEntity("existence", { "(in[w,u_1])", "(zzval[u_2,u_3,u_4,w])" },
                "(zzlaw[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    }

    /// @brief Park the law under @p key at @p scope, as a disintegration parks
    ///        a source whose witness no key asks for (levels 0 and 2).
    void parkLaw(gl::tests::ProverFixture& ea, gl::Memory& m, const std::string& key, const std::string& scope) {
        const int levels[2] = { 0, 2 };
        ea.rejectedSources.updateRejectedMap(gl::StrSpan(key), sp(kOfferingLaw), 0, 1, levels, 2,
            m.overallHashMemory, m, gl::StrSpan(scope), nullptr, 0, 0);
    }

    /// @brief Whether the law was replayed into @p scope: it rides the
    ///        block's internal mail there.
    bool lawMailedAt(gl::Memory& m, const std::string& scope) {
        for (const auto& row : gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap))
            if (row.first.original == kOfferingLaw && row.first.validityName == scope) return true;
        return false;
    }

    /// @brief The FTA fixture with the shot shapes and the law, its block at
    ///        level 2 with `main` registered, history off: the replay of a
    ///        source parked at the asking scope copies the source's own
    ///        history rows, and the parked law here has none.
    void prepareLawBlock(gl::tests::ProverFixture& ea) {
        ea.parameters.trackHistory = false;
        addShotShapes(ea);
        addOfferingLaw(ea);
        ea.body.level = 2;
        ea.body.nameMap.encode(sp("main"));
    }

    /// @brief One install-time demand of the chain `zzval[1,K,4,9]` with the
    ///        fixed arguments 1, 4, K at `main`.
    void installOfferedDemand(gl::tests::ProverFixture& ea) {
        const std::string element = "(zzval[1,K,4,9])";
        const gl::StrSpan chain[1] = { gl::StrSpan(element) };
        const gl::StrSpan fixed[3] = { sp("1"), sp("4"), sp("K") };
        ea.admissionMemory.updateAdmissionMap(ea.body, chain, 1, fixed, 3,
            ea.parameters.maxIterationNumberVariable, ea.parameters.maxNumberSecondaryVariables, 0, sp("main"));
    }

} // namespace

// markedUniqueCompoundOutput
// (D-1041): a
// compound operator with `marker` at its uniquely definable output and block
// names elsewhere has the shape, and its fixed run is every other argument,
// sorted unique. An output that is not uniquely definable, a `u_` or marker
// argument, a marker at an input, no marker, a negated expression, a relation
// and an atomic expression do not.
TEST(settled_premise, unique_output_shape_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto shape = [&](const char* marked, std::vector<std::string>* run) {
        gl::StrSpan fixed[gl::ExecutionParameters::MAX_ARITY];
        int32_t fixedN = -1;
        const bool holds = ea.integrationProcessor.markedUniqueCompoundOutput(sp(marked), fixed, fixedN);
        if (run != nullptr)
            for (int32_t i = 0; i < fixedN; ++i) run->push_back(fixed[i].toStdString());
        return holds;
    };
    std::vector<std::string> run;
    ASSERT_TRUE(shape("(zzval[K,1,K,marker])", &run));
    ASSERT_TRUE((run == std::vector<std::string>{ "1", "K" }));
    ASSERT_TRUE(shape("(zzop[3,2,1,marker])", nullptr));
    ASSERT_FALSE(shape("(zzfun[1,K,4,marker])", nullptr));
    ASSERT_FALSE(shape("(zzval[u_1,K,4,marker])", nullptr));
    ASSERT_FALSE(shape("(zzval[marker1,K,4,marker])", nullptr));
    ASSERT_FALSE(shape("(zzval[1,marker,4,v])", nullptr));
    ASSERT_FALSE(shape("(zzval[1,K,4,v])", nullptr));
    ASSERT_FALSE(shape("!(zzval[1,K,4,marker])", nullptr));
    ASSERT_FALSE(shape("(zzcomp[1,K,4,marker])", nullptr));
    ASSERT_FALSE(shape("(in2[1,marker,K])", nullptr));
}

// RejectedSourceReplay::sourceParkedUnderKey
// (D-1041): it
// reads what revisitRejected2 reads, the key at the scope and at its strict
// ancestors. No source, a source under a key with another fixed argument and
// a source parked only below the scope give false; a source at the scope or
// at an ancestor gives true. The probe changes no container.
TEST(settled_premise, parked_source_probe_matrix) {
    gl::tests::ProverFixture ea("FTA");
    prepareLawBlock(ea);
    gl::Memory& m = ea.body;
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("probe_child"));
    ea.canonicalizer.initializeCanonicalScope(m, child);
    const std::string childName = m.nameMap.decodeView(child).toStdString();
    const auto probe = [&](const char* key, const std::string& scope) {
        return ea.rejectedSourceReplay.sourceParkedUnderKey(sp(key), m, gl::StrSpan(scope));
    };
    ASSERT_FALSE(probe(kOfferedKey, "main"));
    // Another fixed argument.
    parkLaw(ea, m, "(zzval[1,K,5,marker])", "main");
    ASSERT_FALSE(probe(kOfferedKey, "main"));
    // Parked below the scope only; at the scope itself.
    parkLaw(ea, m, "(zzval[2,K,4,marker])", childName);
    ASSERT_FALSE(probe("(zzval[2,K,4,marker])", "main"));
    ASSERT_TRUE(probe("(zzval[2,K,4,marker])", childName));
    // At the scope, and at an ancestor of the asking scope.
    parkLaw(ea, m, kOfferedKey, "main");
    const int32_t rejected = m.overallHashMemory.rejectedMap.count();
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    const int32_t integrations = m.overallHashMemory.admissionMapIntegration.count();
    const int32_t names = m.nameMap.nameCount();
    const int32_t templates = m.templateInterner.internedCount();
    const std::size_t mail = gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap).size();
    ASSERT_TRUE(probe(kOfferedKey, "main"));
    ASSERT_TRUE(probe(kOfferedKey, childName));
    ASSERT_EQ(m.overallHashMemory.rejectedMap.count(), rejected);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), integrations);
    ASSERT_EQ(m.nameMap.nameCount(), names);
    ASSERT_EQ(m.templateInterner.internedCount(), templates);
    ASSERT_EQ(gl::decodeInternalMailStatements(m.sameIterationInternalMail, m.nameMap).size(), mail);
}

// IntegrationProcessor::markedCompoundPremiseConstruction
// (D-1041): a
// construction is needed until a law is parked under the demand's key, which
// offers the value; a known statement naming the value comes first; a law
// parked under a key whose output is not uniquely definable offers nothing,
// and a ground compound needs its construction.
TEST(settled_premise, construction_matrix) {
    using Construction = gl::IntegrationProcessor::MarkedPremiseConstruction;
    gl::tests::ProverFixture ea("FTA");
    prepareLawBlock(ea);
    gl::Memory& m = ea.body;
    const auto construction = [&](const char* marked) {
        return ea.integrationProcessor.markedCompoundPremiseConstruction(m, sp(marked), sp("main"));
    };
    ASSERT_TRUE(construction(kOfferedKey) == Construction::needed);
    parkLaw(ea, m, kOfferedKey, "main");
    ASSERT_TRUE(construction(kOfferedKey) == Construction::offeredByParkedSource);
    knowAt(m, "(zzval[1,K,4,v])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(construction(kOfferedKey) == Construction::namedByStatement);
    parkLaw(ea, m, "(zzfun[1,K,4,marker])", "main");
    ASSERT_TRUE(construction("(zzfun[1,K,4,marker])") == Construction::needed);
    ASSERT_TRUE(construction("(zzval[1,K,4,v])") == Construction::needed);
}

// The install-time demand of a value that a law parked under the very key
// offers prepares no integration and files no instruction; it files its
// admission key and replays the law in the same call. Without the parked law
// the construction is prepared
// (D-1041).
TEST(settled_premise, install_prepares_no_integration_when_a_parked_law_offers_the_value) {
    for (const bool parked : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        prepareLawBlock(ea);
        gl::Memory& m = ea.body;
        if (parked) parkLaw(ea, m, kOfferedKey, "main");
        const int32_t preparedBefore = preparedCount(m);
        const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
        installOfferedDemand(ea);
        ASSERT_TRUE(algebraDemandAtMain(m, kOfferedKey));
        if (parked) {
            ASSERT_FALSE(preparedAtMain(m, kOfferedKey));
            ASSERT_EQ(preparedCount(m), preparedBefore);
            ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
            ASSERT_TRUE(lawMailedAt(m, "main"));
        } else {
            ASSERT_TRUE(preparedAtMain(m, kOfferedKey));
            ASSERT_FALSE(lawMailedAt(m, "main"));
        }
    }
}

// A law parked under a key that already holds the identical demand value: the
// repeated install adds no value, so before this decision it woke nothing;
// the law now stands in for the construction, so the call prepares nothing
// and still replays it
// (D-1041).
TEST(settled_premise, install_wakes_the_offering_source_without_a_new_demand_value) {
    gl::tests::ProverFixture ea("FTA");
    prepareLawBlock(ea);
    gl::Memory& m = ea.body;
    installOfferedDemand(ea);
    ASSERT_TRUE(preparedAtMain(m, kOfferedKey));
    ASSERT_FALSE(lawMailedAt(m, "main"));
    parkLaw(ea, m, kOfferedKey, "main");
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kOfferedKey), sp("main"), key));
    const int32_t values = m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key));
    const int32_t preparedBefore = preparedCount(m);
    const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
    installOfferedDemand(ea);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), values);
    ASSERT_EQ(preparedCount(m), preparedBefore);
    ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
    ASSERT_TRUE(lawMailedAt(m, "main"));
}

// statementNamesCompound (D-1044): a
// compound operator part with only its uniquely definable output open is
// named when a statement known at the scope or an ancestor has the same
// operator and the same fixed arguments, compared by the scope's classes; the
// known statement's output may be any name. No such statement, a statement
// that differs in one fixed argument, a statement known only in a descendant
// scope, a second open argument, a ground compound, an operator whose output
// is not uniquely definable and a law parked under the compound's key give
// false.
TEST(named_compound, statement_names_matrix) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    addShotShapes(ea);
    addOfferingLaw(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_child"));
    const auto named = [&](const char* signature, gl::NameId scope) {
        return ea.integrationProcessor.statementNamesCompound(m, sp(signature), scope);
    };
    const char* const part = "(zzval[u_1,u_2,u_F,pi_1])";
    ASSERT_FALSE(named(part, root));
    // A law parked under the compound's key names nothing here.
    parkLaw(ea, m, "(zzval[1,2,F,marker])", "main");
    ASSERT_FALSE(named(part, root));
    // Another value of zzval at other fixed arguments.
    knowAt(m, "(zzval[1,3,F,7])", root);
    ASSERT_FALSE(named(part, root));
    // Known only in a descendant scope: it serves that scope, not its parent.
    knowAt(m, "(zzval[1,2,F,7])", child);
    ASSERT_FALSE(named(part, root));
    ASSERT_TRUE(named(part, child));
    // Known at main: main and its descendant, whatever the output's name.
    knowAt(m, "(zzval[1,2,F,8])", root);
    ASSERT_TRUE(named(part, root));
    ASSERT_TRUE(named(part, child));
    // The output marked: the stored copy under the compound's own key.
    ASSERT_TRUE(named("(zzval[u_1,u_2,u_F,marker])", root));
    // An argument equal to the statement's only through a class of the scope.
    const char* const classPart = "(zzval[u_1,u_2,u_G,pi_1])";
    ASSERT_FALSE(named(classPart, root));
    putClassAt(m, root, { "F", "G" });
    ASSERT_TRUE(named(classPart, root));
    ASSERT_TRUE(named(classPart, child));
    // Other shapes: a second open argument, a ground compound, an operator
    // whose output is not uniquely definable.
    ASSERT_FALSE(named("(zzval[u_1,pi_2,u_F,pi_1])", root));
    ASSERT_FALSE(named("(zzval[u_1,u_2,u_F,u_8])", root));
    knowAt(m, "(zzfun[1,2,F,7])", root);
    ASSERT_FALSE(named("(zzfun[u_1,u_2,u_F,pi_1])", root));
}

// holdDefinitionsOfComputedCompounds with a named compound
// (D-1044): with a statement known that
// names zzval's value at its fixed arguments, and no computing rule, the two
// parts of the compound's definition are held and the compound, the root and
// the root's other element stay free; without the statement nothing is held.
TEST(named_compound, hold_marks_the_parts_of_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    bool held[8] = {};
    {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "pi_1", "pi_2");
        ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m,
            gl::NameMap::MAIN_ID, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    knowAt(m, "(zzval[1,2,F,7])", gl::NameMap::MAIN_ID);
    ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(m, sp("(zzval[u_1,u_2,u_F,pi_1])"),
        gl::NameMap::MAIN_ID));
    {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "pi_1", "pi_2");
        ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m,
            gl::NameMap::MAIN_ID, held));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[4]);
    }
}

// retireInstructionsInsideComputedCompounds with a named compound
// (D-1044): an instruction filed under a
// key inside zzval's definition before the naming statement became known
// leaves when it is known, while the rules and the classes are unchanged; the
// instruction under the compound's own key stays, the emptied key is erased,
// and nothing is checked again while the known statements are unchanged.
TEST(named_compound, retire_removes_the_instructions_filed_before_the_statement) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    int64_t innerPk = 0;
    int64_t ownPk = 0;
    {
        gl::WorkInstruction inner(&arena);
        buildCompoundInstruction(inner, "pi_1", "marker");
        innerPk = fileUnder(m, inner, "(in2[u_2,marker,u_F])");
        gl::WorkInstruction own(&arena);
        buildCompoundInstruction(own, "marker", "pi_2");
        ownPk = fileUnder(m, own, "(zzval[u_1,u_2,u_F,marker])");
    }
    ASSERT_EQ(filedCount(m, innerPk), 1);
    ASSERT_EQ(filedCount(m, ownPk), 1);
    // Nothing names the value yet: nothing leaves.
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_EQ(filedCount(m, innerPk), 1);
    const int64_t rulesStamp = m.computedCompoundRulesStamp;
    const int32_t classVersion = m.computedCompoundClassVersion;
    const int64_t knownStamp = m.computedCompoundKnownStamp;
    // The statement arrives; only the known statements changed.
    knowAt(m, "(zzval[1,2,F,7])", gl::NameMap::MAIN_ID);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_EQ(m.computedCompoundRulesStamp, rulesStamp);
    ASSERT_EQ(m.computedCompoundClassVersion, classVersion);
    ASSERT_TRUE(m.computedCompoundKnownStamp != knownStamp);
    ASSERT_EQ(filedCount(m, innerPk), 0);
    ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.lookup(innerPk), 0);
    ASSERT_EQ(filedCount(m, ownPk), 1);
    // Nothing changed since: the stamps end the call.
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_EQ(m.computedCompoundKnownStamp, static_cast<int64_t>(m.intKnownStatements.inner().insertEpoch()));
}

namespace {

    /// @brief The rule part of zzval's definition in the orphan-subproof
    ///        tests: "every T(i) is X(i)·W(i)" of `termSeq`, here the
    ///        implication @p name with the candidate sequence @p inner open
    ///        and two fixed arguments.
    std::string zzRule(const std::string& inner, const std::string& name = "implication16457") {
        return "(" + name + "[" + inner + ",u_2,u_F])";
    }

    /// @brief `buildCompoundInstruction` with an implication part inside
    ///        zzval's definition: the root existence lists `zzval` (output
    ///        @p value) and a consumer; `zzval`'s part lists an inner value
    ///        and the rule `zzRule(inner, rule)`, whose own elements name no
    ///        part.
    void buildCompoundInstructionWithRule(gl::WorkInstruction& wi, const std::string& value,
                                          const std::string& inner,
                                          const std::string& ruleName = "implication16457") {
        const std::string compound = "(zzval[u_1,u_2,u_F," + value + "])";
        const std::string consumer = "(in2[" + value + ",u_q,u_F])";
        const std::string innerValue = "(in2[u_2," + inner + ",u_F])";
        const std::string rule = zzRule(inner, ruleName);
        commitPart(wi, "existence", "(existence950[u_1,u_2,u_F,u_q])", { compound, consumer }, 4);
        commitPart(wi, "existence", compound, { innerValue, rule }, 4);
        commitPart(wi, "atomic", innerValue, { "" }, 3);
        commitPart(wi, "implication", rule, { "(in[" + inner + ",u_F])", "(in3[" + inner + ",u_2,u_F,u_4])" }, 3);
        commitPart(wi, "atomic", consumer, { "" }, 3);
        wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
        wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    }

    /// @brief An instruction of another goal that needs the rule of
    ///        `zzRule` at the fixed candidate @p candidate: an existence
    ///        lists a typing of a marker and the rule; no compound is in it,
    ///        so the hold holds nothing.
    void buildOtherRuleInstruction(gl::WorkInstruction& wi, const std::string& candidate) {
        const std::string rule = zzRule("u_" + candidate);
        commitPart(wi, "existence", "(existence951[u_2,u_F])", { "(in[marker,u_F])", rule }, 2);
        commitPart(wi, "atomic", "(in[marker,u_F])", { "" }, 2);
        commitPart(wi, "implication", rule, { "(in[u_" + candidate + ",u_F])",
            "(in3[u_" + candidate + ",u_2,u_F,u_4])" }, 3);
        wi.setMarkedGoal(sp("(zzother[u_2,u_F])"));
        wi.setGoal(sp("(zzother[u_2,u_F])"));
    }

    /// @brief File @p wi under @p key at @p scope (registered) in the
    ///        block's integration demands, as `prepareIntegrationCore2` does;
    ///        returns the key.
    int64_t fileUnderAt(gl::Memory& m, gl::WorkInstruction& wi, const char* key, const std::string& scope) {
        gl::ScratchArena& arena = genArenaOfTests();
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, sp(key), gl::StrSpan(scope));
        gl::ScratchScope runScope(arena);
        int32_t runLen = 0;
        const int32_t* run = gl::ArenaIntegrationMap::flattenRun(wi, m.valueInterner, arena, runLen);
        gl::ArenaIntegrationMap::fileInstruction(m.overallHashMemory.admissionMapIntegration, pk, run, runLen,
            m.valueInterner, arena);
        return pk;
    }

    /// @brief File the other goal's instruction of `buildOtherRuleInstruction`
    ///        under its marker key at @p scope.
    void fileOtherRuleInstruction(gl::Memory& m, const std::string& candidate, const std::string& scope) {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction other(&arena);
        buildOtherRuleInstruction(other, candidate);
        fileUnderAt(m, other, "(in[marker,u_F])", scope);
    }

    /// @brief Open a bare or goal-driven implication subproof below
    ///        @p parent in the state the subproof visitor reads, as Case A
    ///        of `prepareIntegrationCore2` leaves it: the prepared key
    ///        (payload, parent) and the pushed scope
    ///        `<parent>_boundary_<payload>`.
    gl::NameId openSubproofAt(gl::Memory& m, gl::NameId parent, const std::string& payload) {
        const std::string parentName = m.nameMap.decode(parent);
        m.integrationPrepared.mint(gl::mintTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(payload),
            gl::StrSpan(parentName)));
        return m.nameMap.encodePush(parent, gl::StrSpan(payload));
    }

    /// @brief File the orphan-subproof tests' two instructions at @p scope:
    ///        one under a key inside zzval's definition (its candidate
    ///        sequence is the key's `marker`), and one under zzval's own key,
    ///        both with the rule @p ruleName. Returns the inner key.
    int64_t fileRuleInstructions(gl::Memory& m, const std::string& scope = "main",
                                 const std::string& ruleName = "implication16457") {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction inner(&arena);
        buildCompoundInstructionWithRule(inner, "pi_1", "marker", ruleName);
        const int64_t innerPk = fileUnderAt(m, inner, "(in2[u_2,marker,u_F])", scope);
        gl::WorkInstruction own(&arena);
        buildCompoundInstructionWithRule(own, "marker", "pi_2", ruleName);
        fileUnderAt(m, own, "(zzval[u_1,u_2,u_F,marker])", scope);
        return innerPk;
    }

} // namespace

// payloadIsInstanceOfPart (D-1049): a payload
// is an instance of an implication part when it has the part's name, at every
// u_ argument the stripped name (equal by the scope's classes) and at every
// open variable one value wherever the variable stands. Another name, another
// fixed argument, and two values of one open variable give false.
TEST(named_compound, payload_instance_of_part_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const auto instance = [&](const char* part, const char* payload) {
        return ea.integrationProcessor.payloadIsInstanceOfPart(m, sp(part), sp(payload), root);
    };
    const char* const part = "(implication16457[marker,u_2,u_F])";
    ASSERT_TRUE(instance(part, "(implication16457[c7,2,F])"));
    ASSERT_TRUE(instance(part, "(implication16457[c8,2,F])"));
    // Every argument fixed: the payload is the part without its prefixes.
    ASSERT_TRUE(instance("(implication16457[u_c7,u_2,u_F])", "(implication16457[c7,2,F])"));
    ASSERT_FALSE(instance("(implication16457[u_c7,u_2,u_F])", "(implication16457[c8,2,F])"));
    // Another implication, another fixed argument at either place.
    ASSERT_FALSE(instance(part, "(implication16458[c7,2,F])"));
    ASSERT_FALSE(instance(part, "(implication16457[c7,3,F])"));
    ASSERT_FALSE(instance(part, "(implication16457[c7,2,G])"));
    // An open variable at two places takes one value.
    const char* const twice = "(implication16460[pi_1,pi_1,u_F])";
    ASSERT_TRUE(instance(twice, "(implication16460[c7,c7,F])"));
    ASSERT_FALSE(instance(twice, "(implication16460[c7,c8,F])"));
    // Two open variables are independent.
    ASSERT_TRUE(instance("(implication16460[pi_1,pi_2,u_F])", "(implication16460[c7,c8,F])"));
    // Names equal through a class of the scope.
    putClassAt(m, root, { "F", "G" });
    ASSERT_TRUE(instance(part, "(implication16457[c7,2,G])"));
    putClassAt(m, root, { "c7", "c8" });
    ASSERT_TRUE(instance(twice, "(implication16460[c7,c8,F])"));
}

// retireInstructionsInsideComputedCompounds, the wipe of orphan subproofs
// (D-1049): the retire of the instruction
// filed inside zzval's definition queues the open subproof of a candidate of
// its held rule part, also one whose fixed argument is equal only through a
// class; the subproof of a candidate with another fixed argument, a subproof
// at another scope, a goal-driven subproof and an already wiped one are not
// queued.
TEST(named_compound, retire_queues_the_subproofs_of_its_held_rule_part) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const int64_t innerPk = fileRuleInstructions(m);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_child"));
    putClassAt(m, root, { "F", "G" });
    const gl::NameId candidate = openSubproofAt(m, root, "(implication16457[c7,2,F])");
    const gl::NameId classCandidate = openSubproofAt(m, root, "(implication16457[c8,2,G])");
    const gl::NameId otherFixed = openSubproofAt(m, root, "(implication16457[c9,3,F])");
    const gl::NameId atChild = openSubproofAt(m, child, "(implication16457[c7,2,F])");
    const gl::NameId goalDriven = openSubproofAt(m, root, "(zzgoal[1,2,F])_subproof_(implication16457[c10,2,F])");
    const gl::NameId wiped = openSubproofAt(m, root, "(implication16457[c11,2,F])");
    m.intValidityNamesToFilter.mint(wiped);
    ASSERT_TRUE(m.pendingWipeScopes.empty());
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_EQ(filedCount(m, innerPk), 0);
    ASSERT_TRUE(m.pendingWipeScopes.contains(candidate));
    ASSERT_TRUE(m.pendingWipeScopes.contains(classCandidate));
    ASSERT_FALSE(m.pendingWipeScopes.contains(otherFixed));
    ASSERT_FALSE(m.pendingWipeScopes.contains(atChild));
    ASSERT_FALSE(m.pendingWipeScopes.contains(goalDriven));
    ASSERT_FALSE(m.pendingWipeScopes.contains(wiped));
    ASSERT_EQ(m.pendingWipeScopes.count(), 2);
}

// retireInstructionsInsideComputedCompounds, condition (b) of
// D-1049: an instruction of another goal,
// still filed at the scope, whose rule part is not held and of which the
// subproof's payload is an instance, keeps the subproof open; a subproof of
// another candidate that no kept instruction covers still goes.
TEST(named_compound, retire_keeps_a_subproof_a_kept_instruction_uses) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    fileRuleInstructions(m);
    // Another goal needs the rule at the candidate c7 itself.
    fileOtherRuleInstruction(m, "c7", "main");
    const gl::NameId used = openSubproofAt(m, root, "(implication16457[c7,2,F])");
    const gl::NameId orphan = openSubproofAt(m, root, "(implication16457[c8,2,F])");
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_FALSE(m.pendingWipeScopes.contains(used));
    ASSERT_TRUE(m.pendingWipeScopes.contains(orphan));
}

// retireInstructionsInsideComputedCompounds
// (D-1049): a retire that removes nothing
// queues nothing, also when an open subproof matches a rule part of a filed
// instruction; a call that the stamps end queues nothing either.
TEST(named_compound, retire_that_removes_nothing_queues_nothing) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const int64_t innerPk = fileRuleInstructions(m);
    openSubproofAt(m, root, "(implication16457[c7,2,F])");
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_EQ(filedCount(m, innerPk), 1);
    ASSERT_TRUE(m.pendingWipeScopes.empty());
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_TRUE(m.pendingWipeScopes.empty());
}

// retireInstructionsInsideComputedCompounds
// (D-1049): every removed part keeps the
// scope of its key. The instruction removed at `main` holds another rule; the
// one removed at a child scope holds the rule of the subproofs. The child's
// subproof is queued; the subproof of the same payload at `main` is not.
TEST(named_compound, retire_matches_the_scope_of_each_removed_part) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_child"));
    fileRuleInstructions(m, "main", "implication16458");
    fileRuleInstructions(m, m.nameMap.decode(child));
    const gl::NameId atChild = openSubproofAt(m, child, "(implication16457[c7,2,F])");
    const gl::NameId atMain = openSubproofAt(m, root, "(implication16457[c7,2,F])");
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 2);
    ASSERT_TRUE(m.pendingWipeScopes.contains(atChild));
    ASSERT_FALSE(m.pendingWipeScopes.contains(atMain));
}

// retireInstructionsInsideComputedCompounds, condition (b) of
// D-1049: a request still filed on the scope
// chain of the subproof's parent keeps it, at an ancestor (it continues at
// the parent) and at a descendant (it finds the payload prepared there); a
// request at a sibling scope does not.
TEST(named_compound, retire_keeps_a_subproof_requested_on_its_scope_chain) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_child"));
    const gl::NameId grandchild = m.nameMap.encodePush(child, sp("named_grandchild"));
    const gl::NameId sibling = m.nameMap.encodePush(root, sp("named_sibling"));
    fileRuleInstructions(m, m.nameMap.decode(child));
    fileOtherRuleInstruction(m, "c7", "main");
    fileOtherRuleInstruction(m, "c8", m.nameMap.decode(grandchild));
    fileOtherRuleInstruction(m, "c9", m.nameMap.decode(sibling));
    const gl::NameId keptByAncestor = openSubproofAt(m, child, "(implication16457[c7,2,F])");
    const gl::NameId keptByDescendant = openSubproofAt(m, child, "(implication16457[c8,2,F])");
    const gl::NameId notOnChain = openSubproofAt(m, child, "(implication16457[c9,2,F])");
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_FALSE(m.pendingWipeScopes.contains(keptByAncestor));
    ASSERT_FALSE(m.pendingWipeScopes.contains(keptByDescendant));
    ASSERT_TRUE(m.pendingWipeScopes.contains(notOnChain));
}

// retireInstructionsInsideComputedCompounds, condition (b) of
// D-1049: a parked request keeps the
// subproof it can use. A parked implication (D-406) reopens without a hold;
// an instruction parked for an operator output (D-784) is read without its
// entity 0, as its revival prepares it. A subproof that no park can use goes.
TEST(named_compound, retire_keeps_a_subproof_a_parked_instruction_uses) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    fileRuleInstructions(m);
    {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction implicationPark(&arena);
        const std::string rule = zzRule("u_c7");
        commitPart(implicationPark, "implication", rule, { "(in[u_c7,u_F])", "(in3[u_c7,u_2,u_F,u_4])" }, 3);
        commitPart(implicationPark, "and", "(and951[u_2,u_F,u_c7])", { "(in2[u_10,u_14,u_F])", rule }, 3);
        implicationPark.setMarkedGoal(sp(""));
        implicationPark.setGoal(sp(""));
        ASSERT_TRUE(gl::ImplicationSubproofs::parkSubproofInstruction(m, arena, sp("(in2[10,14,F])"), sp("main"),
            implicationPark));
        gl::WorkInstruction waiting(&arena);
        buildOtherRuleInstruction(waiting, "c8");
        ea.implicationSubproofs.parkUnprovedOutput(waiting, sp("(zzval[1,3,F,9])"), m, sp("main"));
    }
    ASSERT_EQ(m.overallHashMemory.rejectedMapSubproof.count(), 2);
    const gl::NameId keptByImplicationPark = openSubproofAt(m, root, "(implication16457[c7,2,F])");
    const gl::NameId keptByOutputPark = openSubproofAt(m, root, "(implication16457[c8,2,F])");
    const gl::NameId orphan = openSubproofAt(m, root, "(implication16457[c9,2,F])");
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_FALSE(m.pendingWipeScopes.contains(keptByImplicationPark));
    ASSERT_FALSE(m.pendingWipeScopes.contains(keptByOutputPark));
    ASSERT_TRUE(m.pendingWipeScopes.contains(orphan));
}

// retireInstructionsInsideComputedCompounds, a limit of
// D-1049: a goal preparation below `main`
// opens a bare subproof (the goal is embedded at `main` only), so the
// subproof is a candidate like any other and goes when it matches a removed
// part and no request of (b) can use it. The subproof is opened through the
// production door; the block is primed for contradiction only so that the
// opening primes no reductio, which would install the compact the fixture
// does not compile.
TEST(named_compound, retire_queues_a_bare_subproof_a_goal_opened_below_main) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("named_child"));
    const std::string childName = m.nameMap.decode(child);
    fileRuleInstructions(m, childName);
    m.primedForContradiction = true;
    {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction goalPart(&arena);
        commitPart(goalPart, "implication", zzRule("u_c7"), { "(in2[1,u_2,u_c7])", "(in[1,u_F])" }, 3);
        ASSERT_TRUE(ea.implicationSubproofs.openImplicationSubproof(goalPart, 0, m, gl::StrSpan(childName),
            sp("(zzgoal[1,2,F])")) == gl::ImplicationSubproofOutcome::Opened);
    }
    const gl::NameId opened = m.nameMap.lookup(gl::StrSpan(childName + "_boundary_(implication16457[c7,2,F])"));
    ASSERT_TRUE(opened != 0);
    knowAt(m, "(zzval[1,2,F,7])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_TRUE(m.pendingWipeScopes.contains(opened));
}

// fixedIntegrationOutputCompound
// (D-1112): the shape of the fixed-output
// case is a positive compound operator with a uniquely definable output,
// every argument a `u_` name and the output an integration witness name
// (`int_<depth>_lev_<level>_<serial>`); the arguments and the output slot are
// returned. A block variable, a forced name, an algebra name, a test name, a
// malformed integration name and an ordinary name at the output, an open
// output, an open input, a negated part and an operator whose output is not
// uniquely definable are no such shape.
TEST(named_compound, fixed_output_shape_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    const auto shaped = [&](const char* signature) {
        gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
        int32_t argN = 0;
        int outIdx = -1;
        return ea.integrationProcessor.fixedIntegrationOutputCompound(sp(signature), args, argN, outIdx);
    };
    {
        gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
        int32_t argN = 0;
        int outIdx = -1;
        ASSERT_TRUE(ea.integrationProcessor.fixedIntegrationOutputCompound(
            sp("(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])"), args, argN, outIdx));
        ASSERT_EQ(argN, 4);
        ASSERT_EQ(outIdx, 3);
        ASSERT_EQ(args[3].toStdString(), std::string("u_int_1_lev_0_7"));
        ASSERT_EQ(args[0].toStdString(), std::string("u_1"));
    }
    ASSERT_TRUE(shaped("(zzop[u_1,u_2,u_F,u_int_2_lev_1_3])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_7])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_force_lev_0_1])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_it_1_lev_0_2])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_test_level_0_1])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_int_1_lev_0])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,u_x])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,int_1_lev_0_7])"));
    ASSERT_FALSE(shaped("(zzval[u_1,u_2,u_F,pi_1])"));
    ASSERT_FALSE(shaped("(zzval[u_1,pi_2,u_F,u_int_1_lev_0_7])"));
    ASSERT_FALSE(shaped("!(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])"));
    ASSERT_FALSE(shaped("(zzfun[u_1,u_2,u_F,u_int_1_lev_0_7])"));
    ASSERT_FALSE(shaped("(in2[u_1,u_int_1_lev_0_7,u_F])"));
}

// partListsInstructionEntity
// (D-1112): a part lists a part of the
// instruction when one of its elements is the signature of another part. In
// buildCompoundInstruction the root and zzval list parts, the atomic parts
// do not; a part whose only element is its own signature lists none.
TEST(named_compound, part_lists_instruction_entity_matrix) {
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    buildCompoundInstruction(wi, "u_int_1_lev_0_7", "pi_2");
    ASSERT_EQ(wi.entityCount(), 5);
    ASSERT_TRUE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 0));
    ASSERT_TRUE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 1));
    ASSERT_FALSE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 2));
    ASSERT_FALSE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 3));
    ASSERT_FALSE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 4));
    gl::WorkInstruction self(&arena);
    commitPart(self, "existence", "(zzx[u_1,u_2])", { "(zzx[u_1,u_2])", "(in2[u_1,pi_1,u_2])" }, 2);
    ASSERT_FALSE(gl::IntegrationProcessor::partListsInstructionEntity(self, 0));
}

// statementNamesFixedOutputCompound
// (D-1112): a compound operator part with
// a uniquely definable output whose every argument is fixed, the output an
// integration name, is named when a statement known at the scope or an
// ancestor has the same operator and the same other arguments, compared by
// the scope's classes; the statement's output may be any name. (b) No such
// statement, a statement that differs in one input, (c) a statement known
// only in a descendant scope, (g) a block variable or a forced name at the
// output, an open output (the case of statementNamesCompound), a second open
// argument, a negated part and an operator whose output is not uniquely
// definable give false.
TEST(named_compound, fixed_output_statement_names_matrix) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("fixed_child"));
    const auto named = [&](const char* signature, gl::NameId scope) {
        return ea.integrationProcessor.statementNamesFixedOutputCompound(m, sp(signature), scope);
    };
    const char* const part = "(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])";
    ASSERT_FALSE(named(part, root));
    // Another value of zzval at other inputs.
    knowAt(m, "(zzval[1,3,F,7])", root);
    ASSERT_FALSE(named(part, root));
    // Known only in a descendant scope: it serves that scope, not its parent.
    knowAt(m, "(zzval[1,2,F,8])", child);
    ASSERT_FALSE(named(part, root));
    ASSERT_TRUE(named(part, child));
    // Known at main under another name than the part's output: main and its
    // descendant.
    knowAt(m, "(zzval[1,2,F,9])", root);
    ASSERT_TRUE(named(part, root));
    ASSERT_TRUE(named(part, child));
    // An input equal to the statement's only through a class of the scope.
    const char* const classPart = "(zzval[u_1,u_2,u_G,u_int_1_lev_0_7])";
    ASSERT_FALSE(named(classPart, root));
    putClassAt(m, root, { "F", "G" });
    ASSERT_TRUE(named(classPart, root));
    // (g) The value is named at the inputs, but the output is no name the
    // integration minted.
    ASSERT_FALSE(named("(zzval[u_1,u_2,u_F,u_7])", root));
    ASSERT_FALSE(named("(zzval[u_1,u_2,u_F,u_force_lev_0_1])", root));
    // Other shapes.
    ASSERT_FALSE(named("(zzval[u_1,u_2,u_F,pi_1])", root));
    ASSERT_TRUE(ea.integrationProcessor.statementNamesCompound(m, sp("(zzval[u_1,u_2,u_F,pi_1])"), root));
    ASSERT_FALSE(ea.integrationProcessor.statementNamesCompound(m, sp(part), root));
    ASSERT_FALSE(named("(zzval[u_1,pi_2,u_F,u_int_1_lev_0_7])", root));
    ASSERT_FALSE(named("!(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])", root));
    knowAt(m, "(zzfun[1,2,F,7])", root);
    ASSERT_FALSE(named("(zzfun[u_1,u_2,u_F,u_int_1_lev_0_7])", root));
}

// (d) statementNamesFixedOutputCompound builds the marked premise by
// position: the output's name int_1_lev_0_7 also stands at an input slot,
// and only the output slot is spelled `marker`. A replacement of the output's
// text would mark the input as well, and that premise is not settled.
TEST(named_compound, fixed_output_marks_the_output_slot_only) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    knowAt(m, "(zzval[1,int_1_lev_0_7,F,9])", root);
    ASSERT_TRUE(ea.integrationProcessor.statementNamesFixedOutputCompound(m,
        sp("(zzval[u_1,u_int_1_lev_0_7,u_F,u_int_1_lev_0_7])"), root));
    ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseIsSettled(m, sp("(zzval[1,int_1_lev_0_7,F,marker])"),
        sp("main")));
    ASSERT_FALSE(ea.integrationProcessor.markedCompoundPremiseIsSettled(m, sp("(zzval[1,marker,F,marker])"),
        sp("main")));
}

// (a), (b), (c) holdDefinitionsOfComputedCompounds with a named compound whose
// output is a fixed integration name
// (D-1112): without a statement, and with
// one known only in a descendant scope, nothing is held at main; with a
// statement known at main that names zzval's value at its inputs under
// another name, the two parts of the compound's definition are held and the
// compound, the root and the root's other element stay free.
TEST(named_compound, fixed_output_hold_marks_the_parts_of_the_definition) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    const gl::NameId child = m.nameMap.encodePush(root, sp("fixed_child"));
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    const auto holdAt = [&](gl::NameId scope, bool* held) {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, "u_int_1_lev_0_7", "pi_2");
        return ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, scope, held);
    };
    {
        bool held[8] = {};
        ASSERT_FALSE(holdAt(root, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    knowAt(m, "(zzval[1,2,F,8])", child);
    {
        bool held[8] = {};
        ASSERT_FALSE(holdAt(root, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    knowAt(m, "(zzval[1,2,F,9])", root);
    {
        bool held[8] = {};
        ASSERT_TRUE(holdAt(root, held));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[4]);
    }
}

// (f) holdDefinitionsOfComputedCompounds never names the instruction's root
// (D-1112): the root is the ground
// compound zzval with an integration name at its output, and a statement
// known at main names the value at its inputs. statementNamesFixedOutputCompound
// alone would name it, but no other part lists the root: its value is the
// goal to prove, so its definition opens and nothing is held.
TEST(named_compound, fixed_output_never_names_the_instruction_root) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    knowAt(m, "(zzval[1,2,F,9])", root);
    const std::string compound = "(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])";
    const std::string innerValue = "(in2[u_2,pi_2,u_F])";
    const std::string innerProduct = "(in3[pi_2,u_2,u_int_1_lev_0_7,u_4])";
    ASSERT_TRUE(ea.integrationProcessor.statementNamesFixedOutputCompound(m, gl::StrSpan(compound), root));
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    commitPart(wi, "existence", compound, { innerValue, innerProduct }, 4);
    commitPart(wi, "atomic", innerValue, { "" }, 3);
    commitPart(wi, "atomic", innerProduct, { "" }, 4);
    wi.setMarkedGoal(gl::StrSpan(compound));
    wi.setGoal(gl::StrSpan(compound));
    bool held[8] = {};
    ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, root, held));
    for (const bool h : held) { ASSERT_FALSE(h); }
}

// (g) holdDefinitionsOfComputedCompounds with a listed compound whose fixed
// output is no integration name
// (D-1112): a block variable 7 and a
// forced name force_lev_0_1 at zzval's output; a statement known at main
// names the value at the inputs. The part is not named and nothing is held.
TEST(named_compound, fixed_output_hold_ignores_an_output_the_integration_did_not_mint) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    knowAt(m, "(zzval[1,2,F,9])", root);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    for (const char* const output : { "u_7", "u_force_lev_0_1" }) {
        gl::WorkInstruction wi(&arena);
        buildCompoundInstruction(wi, output, "pi_2");
        bool held[8] = {};
        ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, root, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
}

// (h) holdDefinitionsOfComputedCompounds with a listed compound whose
// integration-name output equals the known statement's output by the classes
// of the scope (D-1112): the statement
// zzval[1,2,F,int_1_lev_0_8] is known at main and int_1_lev_0_7 and
// int_1_lev_0_8 are one class there. The lookup reads only the inputs, so
// the part is named as for any other output, and the hold holds the two
// parts of its definition; the compound itself, the root and the consumer
// stay free. Nothing is lost here: by the classes the part is the known
// statement itself.
TEST(named_compound, fixed_output_hold_with_an_output_equal_by_the_classes) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    knowAt(m, "(zzval[1,2,F,int_1_lev_0_8])", root);
    putClassAt(m, root, { "int_1_lev_0_7", "int_1_lev_0_8" });
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    buildCompoundInstruction(wi, "u_int_1_lev_0_7", "pi_2");
    bool held[8] = {};
    ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, root, held));
    ASSERT_FALSE(held[0]);
    ASSERT_FALSE(held[1]);
    ASSERT_TRUE(held[2]);
    ASSERT_TRUE(held[3]);
    ASSERT_FALSE(held[4]);
}

// (i) holdDefinitionsOfComputedCompounds with a listed compound of the shape
// that lists no part itself (D-1112):
// zzval's elements are no parts of the instruction. A statement known at main
// names the value, so statementNamesFixedOutputCompound alone would answer
// true; partListsInstructionEntity is false, the hold does not ask the
// lookup for the part (its answer could change nothing) and nothing is held.
TEST(named_compound, fixed_output_hold_skips_a_part_that_lists_no_part) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    knowAt(m, "(zzval[1,2,F,9])", root);
    const std::string compound = "(zzval[u_1,u_2,u_F,u_int_1_lev_0_7])";
    const std::string consumer = "(in2[u_int_1_lev_0_7,u_q,u_F])";
    ASSERT_TRUE(ea.integrationProcessor.statementNamesFixedOutputCompound(m, gl::StrSpan(compound), root));
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    commitPart(wi, "existence", "(existence950[u_1,u_2,u_F,u_q])", { compound, consumer }, 4);
    commitPart(wi, "existence", compound, { "(in2[u_2,pi_2,u_F])", "(in3[pi_2,u_2,u_int_1_lev_0_7,u_4])" }, 4);
    commitPart(wi, "atomic", consumer, { "" }, 3);
    wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    ASSERT_FALSE(gl::IntegrationProcessor::partListsInstructionEntity(wi, 1));
    bool held[8] = {};
    ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, root, held));
    for (const bool h : held) { ASSERT_FALSE(h); }
}

// (e) retireInstructionsInsideComputedCompounds with a named compound whose
// output is a fixed integration name
// (D-1112, D-1049): an instruction filed
// under a key inside zzval's definition before the naming statement became
// known stays while nothing names the value and leaves when the statement is
// known; the open subproof of a candidate of its held rule part is queued for
// the wipe.
TEST(named_compound, fixed_output_retire_removes_the_instructions_and_queues_their_subproofs) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    ASSERT_EQ(m.nameMap.encode(sp("main")), root);
    int64_t innerPk = 0;
    {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction inner(&arena);
        buildCompoundInstructionWithRule(inner, "u_int_1_lev_0_7", "marker");
        innerPk = fileUnderAt(m, inner, "(in2[u_2,marker,u_F])", "main");
    }
    const gl::NameId candidate = openSubproofAt(m, root, "(implication16457[c7,2,F])");
    ASSERT_EQ(filedCount(m, innerPk), 1);
    // Nothing names the value yet: nothing leaves.
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 0);
    ASSERT_EQ(filedCount(m, innerPk), 1);
    ASSERT_FALSE(m.pendingWipeScopes.contains(candidate));
    // The statement names the value under another name than the part's
    // int_1_lev_0_7.
    knowAt(m, "(zzval[1,2,F,8])", root);
    ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), 1);
    ASSERT_EQ(filedCount(m, innerPk), 0);
    ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.lookup(innerPk), 0);
    ASSERT_TRUE(m.pendingWipeScopes.contains(candidate));
}

TEST(integration_processor_helpers, u_prefix_chain_decode_and_head_bind_contract) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    ea.body.nameMap.encode(sp("main"));
    install(ea, "(>[1,2](in[1,u_A])(zzval[1,2,u_F,3]))");

    const gl::StrSpan uArgs[2] = { sp("u_1"), sp("u_A") };
    const gl::StrSpan mixedArgs[2] = { sp("u_1"), sp("2") };
    ASSERT_TRUE(gl::IntegrationProcessor::allSpansPrefixedWithU(uArgs, 2));
    ASSERT_FALSE(gl::IntegrationProcessor::allSpansPrefixedWithU(mixedArgs, 2));

    gl::StrSpan decoded[8];
    const int32_t decodedN = gl::IntegrationProcessor::decodeOriginalChain(ea.body, 1, decoded, 8);
    ASSERT_EQ(decodedN, 2);
    ASSERT_EQ(decoded[0].toStdString(), std::string("(in[1,u_A])"));
    ASSERT_EQ(decoded[1].toStdString(), std::string("(zzval[1,2,u_F,3])"));

    gl::ScratchArena& strArena = gl::workerStringScratch();
    gl::ScratchScope strScope(strArena);
    gl::StrReplacement bind[gl::ExecutionParameters::MAX_ARITY];
    int32_t bindN = 0;
    gl::StrSpan openVar;

    // Ground bare target binding consistent repeated var & fixed u_ match.
    const gl::StrSpan head1[4] = { sp("X"), sp("X"), sp("u_F"), sp("Z") };
    const gl::StrSpan target1[4] = { sp("1"), sp("1"), sp("F"), sp("9") };
    ASSERT_TRUE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        head1, 4, target1, 4, -1, false, strArena, bind, bindN, openVar));
    ASSERT_EQ(bindN, 2);
    ASSERT_EQ(openVar.len, 0);
    ASSERT_EQ(bind[0].value.toStdString(), std::string("u_1"));

    // Inconsistent repeated variable fails.
    const gl::StrSpan targetBad[4] = { sp("1"), sp("2"), sp("F"), sp("9") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        head1, 4, targetBad, 4, -1, false, strArena, bind, bindN, openVar));

    // Open slot with repeated variable BEFORE and AFTER openSlot fails; unique openVar succeeds.
    const gl::StrSpan headCollisionBefore[3] = { sp("V"), sp("V"), sp("u_A") };
    const gl::StrSpan headCollisionAfter[3] = { sp("u_A"), sp("V"), sp("V") };
    const gl::StrSpan headGoodOpen[3] = { sp("X"), sp("V"), sp("u_A") };
    const gl::StrSpan uTarget[3] = { sp("u_A"), sp("u_B"), sp("u_A") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        headCollisionBefore, 3, uTarget, 3, 1, true, strArena, bind, bindN, openVar));
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        headCollisionAfter, 3, uTarget, 3, 1, true, strArena, bind, bindN, openVar));
    // Fixed u_ mismatch (both bare and u_-prefixed targets), u_ token in openSlot,
    // and targetUPrefixed repeated-variable mismatch must all fail.
    const gl::StrSpan targetWrongFixed[4] = { sp("1"), sp("1"), sp("G"), sp("9") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        head1, 4, targetWrongFixed, 4, -1, false, strArena, bind, bindN, openVar));
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        head1, 4, target1, 4, 2, false, strArena, bind, bindN, openVar));
    const gl::StrSpan uTargetVarMismatch[4] = { sp("u_1"), sp("u_2"), sp("u_F"), sp("u_9") };
    ASSERT_FALSE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        head1, 4, uTargetVarMismatch, 4, -1, true, strArena, bind, bindN, openVar));
    ASSERT_TRUE(gl::IntegrationProcessor::bindRuleHeadToTarget(
        headGoodOpen, 3, uTarget, 3, 1, true, strArena, bind, bindN, openVar));
    ASSERT_EQ(openVar.toStdString(), std::string("V"));
    ASSERT_EQ(bindN, 1);
    ASSERT_EQ(bind[0].value.toStdString(), std::string("u_A"));
}

TEST(integration_processor_helpers, reachability_uniquely_definable_and_joint_park_contract) {
    gl::tests::ProverFixture ea("Peano");
    addShotShapes(ea);
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchScope gScope(genArena);

    gl::WorkInstruction wi(&genArena);
    int32_t m = wi.elemMark();
    wi.addElement(sp("(childA[u_1])"));
    wi.addElement(sp("(childB[u_1])"));
    wi.commitEntity(sp("and"), sp("(root[u_1])"), sp(""), 1, m);
    m = wi.elemMark();
    wi.addElement(sp("(leaf[u_1])"));
    wi.commitEntity(sp("and"), sp("(childA[u_1])"), sp(""), 1, m);
    m = wi.elemMark();
    wi.addElement(sp("(leaf[u_1])"));
    wi.commitEntity(sp("and"), sp("(childB[u_1])"), sp(""), 1, m);
    m = wi.elemMark();
    wi.addElement(sp("(childA[u_1])")); // cycle back to childA (root stays unreferenced)
    wi.commitEntity(sp("existence"), sp("(leaf[u_1])"), sp(""), 1, m);

    ASSERT_EQ(gl::IntegrationProcessor::findEntityBySignature(wi, sp("(childB[u_1])")), 2);
    ASSERT_EQ(gl::IntegrationProcessor::findEntityBySignature(wi, sp("(missing[u_1])")), -1);

    // Stop expansion at childA; childB still reaches leaf!
    bool initHeld[4] = { false, false, false, false };
    bool reached[4] = {};
    gl::IntegrationProcessor::markReachableInstructionEntities(wi, initHeld, reached,
        [&](int32_t p, auto&& reach) {
            if (p == 1) return;
            for (int32_t j = 0; j < wi.elemCount(p); ++j)
                reach(gl::IntegrationProcessor::findEntityBySignature(wi, wi.elemAt(p, j)));
        });
    ASSERT_TRUE(reached[0] && reached[1] && reached[2] && reached[3]);

    // Pre-holding childB stops leaf from being reached when childA also stops;
    // null initiallyHeld treats all entities as unheld.
    initHeld[2] = true;
    std::memset(reached, 0, sizeof(reached));
    gl::IntegrationProcessor::markReachableInstructionEntities(wi, initHeld, reached,
        [&](int32_t p, auto&& reach) {
            if (p == 1) return;
            for (int32_t j = 0; j < wi.elemCount(p); ++j)
                reach(gl::IntegrationProcessor::findEntityBySignature(wi, wi.elemAt(p, j)));
        });
    ASSERT_TRUE(reached[0] && reached[1] && !reached[2] && !reached[3]);
    std::memset(reached, 0, sizeof(reached));
    gl::IntegrationProcessor::markReachableInstructionEntities(wi, nullptr, reached,
        [&](int32_t p, auto&& reach) {
            for (int32_t j = 0; j < wi.elemCount(p); ++j)
                reach(gl::IntegrationProcessor::findEntityBySignature(wi, wi.elemAt(p, j)));
        });
    ASSERT_TRUE(reached[0] && reached[1] && reached[2] && reached[3]);

    // Direct settledByUniquelyDefinableVersion branch coverage (negative & positive paths)
    // plus knownVersionSettlesMarkedPremise and premiseVersionSettlesMarkedGoal.
    const gl::StrSpan fixedArgs[3] = { sp("1"), sp("2"), sp("F") };
    bool walked = false;
    const auto failWalk = [&](gl::StrSpan, gl::NameId, auto&&) { walked = true; return true; };
    ASSERT_FALSE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("!(zzval[1,2,F,77])"), fixedArgs, 3, ea.body, sp("main"), false, failWalk));
    ASSERT_FALSE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("(zzval[1,2,F,1])"), fixedArgs, 3, ea.body, sp("main"), false, failWalk));
    ASSERT_FALSE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("(zzval[1,88,99,77])"), fixedArgs, 3, ea.body, sp("main"), false, failWalk));
    ASSERT_FALSE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("(zzval[77,1,2,F])"), fixedArgs, 3, ea.body, sp("main"), false, failWalk));
    ASSERT_FALSE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("(unconfigured[1,2,F,77])"), fixedArgs, 3, ea.body, sp("main"), false, failWalk));
    ASSERT_FALSE(walked);
    ASSERT_TRUE(ea.integrationProcessor.settledByUniquelyDefinableVersion(
        sp("(zzval[1,2,F,77])"), fixedArgs, 3, ea.body, sp("main"), false,
        [&](gl::StrSpan core, gl::NameId resolvedScope, auto&& matchesCandidate) {
            walked = (core.toStdString() == "zzval" && resolvedScope == mainId);
            return walked && matchesCandidate(sp("(zzval[1,2,F,88])"))
                && !matchesCandidate(sp("(zzval[9,2,F,88])"));
        }));
    ASSERT_TRUE(walked);

    ASSERT_FALSE(ea.integrationProcessor.knownVersionSettlesMarkedPremise(
        sp("(unconfigured[1,2,3])"), fixedArgs, 3, ea.body, sp("unregistered_scope")));
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode(sp("(zzval[1,2,F,99])")), mainId), /*local=*/true);
    ASSERT_TRUE(ea.integrationProcessor.knownVersionSettlesMarkedPremise(
        sp("(zzval[1,2,F,77])"), fixedArgs, 3, ea.body, sp("main")));
    ASSERT_FALSE(ea.integrationProcessor.knownVersionSettlesMarkedPremise(
        sp("(zzval[1,9,F,77])"), fixedArgs, 3, ea.body, sp("main")));
    ea.body.setExprKey("(zzval[1,2,F,99])");
    ASSERT_TRUE(ea.integrationProcessor.premiseVersionSettlesMarkedGoal(
        sp("(zzval[1,2,F,77])"), fixedArgs, 3, ea.body, sp("unregistered_scope")));

    // Exercise u_x + free x token-boundary substitution inside premisesJointlyAvailable.
    const int parkLevel = 1;
    ea.rejectedSources.updateRejectedMapIntegration(sp("(in2[x,marker,3])"), sp("(existence98[x])"),
        0, 2, &parkLevel, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    const gl::StrSpan mixedPremise[1] = { sp("(in2[u_x,x,u_3])") };
    ASSERT_TRUE(ea.integrationProcessor.premisesJointlyAvailable(mixedPremise, 1, ea.body, mainId));
    const gl::StrSpan missingPremise[1] = { sp("(in2[u_1,x,u_9])") };
    ASSERT_FALSE(ea.integrationProcessor.premisesJointlyAvailable(missingPremise, 1, ea.body, mainId));
    const gl::StrSpan gate[1] = { sp("(in2[u_1,2,3])") };
    ea.integrationProcessor.parkJointPremise(ea.body, mainId, sp("main"),
        sp("(zzval[1,2,F,5])"), gate, 1, sp("(zzval[u_1,u_2,u_F,marker])"));
    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzval[1,2,F,5])", "main");
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapSubproof.lookup(parkPk), 0);
}

TEST(goal_demand, visible_head_chain_with_owner_reports_deterministic_owner) {
    gl::tests::ProverFixture ea("FTA");
    ea.body.nameMap.encode(sp("main"));
    const gl::NameId childScope = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));

    // Install two different implications sharing the identical flattened chain under main;
    // the decoded-lex smallest visible owner must win deterministically regardless of insertion order.
    const gl::StrSpan chainRun[1] = { sp("(in[1,u_A])") };
    const gl::StrSpan headSpan = sp("(zzval[1,2,u_F,3])");
    const gl::StrSpan remKey[1] = { sp("u_A") };
    const int lv[1] = { 0 };
    const std::string ownerZ = "(>[2](>[1](in[1,u_A])(zzval[1,2,u_F,3])))";
    const std::string ownerA = "(>[1](in[1,u_A])(zzval[1,2,u_F,3]))";
    for (const std::string& impl : { ownerZ, ownerA }) {
        ea.hashRuleInstaller.addToHashMemory(chainRun, 1, headSpan, remKey, 1,
            ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(impl), sp("main"));
    }
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

    gl::ScratchArena& strArena = gl::workerStringScratch();
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strArena);
    std::vector<std::string> owners;
    ea.integrationProcessor.forEachVisibleHeadChainWithOwner(ea.body, sp("zzval"), childScope,
        strArena, genArena, [&](const gl::StrSpan* elems, int32_t count, gl::StrSpan ownerImplText) {
            if (count == 2 && elems[0].toStdString() == "(in[1,u_A])") {
                owners.push_back(ownerImplText.toStdString());
            }
        });
    ASSERT_EQ(owners.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(owners[0], ownerA);
}

TEST(goal_demand, wake_goal_demanded_parked_or_from_prepared_subgoal_and_ancestor_park) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    // Seed AnchorFTA and in2[9,10,3] at main, plus rule:
    // (AnchorFTA[1..8]) (in2[9,10,3]) (strictOrder[1,4,11,10]) => (preorder[1,4,11,9]).
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    // Parent scope holds an open root goal and parked non-free OR under (strictOrder[1,4,repl_lev_4_0,10]).
    // Child scope holds prepared subgoal (preorder[1,4,repl_lev_4_0,9]).
    const gl::NameId parentScope = ea.body.nameMap.encodePush(mainId, sp("impl7470"));
    const gl::NameId childScope = ea.body.nameMap.encodePush(parentScope, sp("orint_case"));
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(or15[repl_lev_4_0,repl_lev_4_1,13,10,12])"), parentScope),
        nullptr, 0);
    ea.body.integrationPrepared.mint(gl::mintTemplateKey(
        ea.body.templateInterner, ea.body.nameMap, "(preorder[1,4,repl_lev_4_0,9])", "main_boundary_impl7470_boundary_orint_case"));

    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,repl_lev_4_0,10])", "main_boundary_impl7470");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,repl_lev_4_0,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,repl_lev_4_0,1,4])"), parentScope), /*local=*/true);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);

    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    const auto remailed = gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap);
    ASSERT_EQ(remailed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(remailed[0].first.original, std::string("(or25[10,repl_lev_4_0,1,4])"));
    ASSERT_EQ(remailed[0].first.validityName, std::string("main_boundary_impl7470"));
    (void)childScope;
}

/// Registers the typed OR theorem "x, y in N give or25[x,y,N,+]", which
/// makes every instance of `or25` with the anchor's values a free disjunction.
static void registerOr25AsFreeDisjunction() {
    static const char text[] = "(>[10](in[10,1])(>[11](in[11,1])(or25[10,11,1,4])))";
    const auto at = [](const char* piece) {
        const char* p = std::strstr(text, piece);
        assert(p != nullptr && "test pattern missing from free-disjunction text");
        return static_cast<int32_t>(p - text);
    };
    gl::DemandBuiltRule rule;
    rule.kind = gl::DemandBuiltKind::OrHead;
    rule.textLength = static_cast<int32_t>(std::strlen(text));
    std::memcpy(rule.text, text, static_cast<std::size_t>(rule.textLength));
    rule.head = gl::DemandBuiltSlice{ at("(or25["), static_cast<int32_t>(std::strlen("(or25[10,11,1,4])")) };
    rule.boundCount = 2;
    rule.bound[0] = gl::DemandBuiltSlice{ at("[10]") + 1, 2 };
    rule.bound[1] = gl::DemandBuiltSlice{ at("[11]") + 1, 2 };
    const bool added = gl::DemandBuiltRuleRegistry::instance().add(rule);
    assert(added && "the free-disjunction rule of the test registers");
    (void)added;
}

TEST(goal_demand, wake_goal_demanded_parked_or_files_the_demand_under_a_free_disjunction_for_an_open_goal) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    registerOr25AsFreeDisjunction();

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,10])", "main");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);
    ASSERT_TRUE(gl::DemandBuiltRuleRegistry::instance().isFreeDisjunction(sp("(or25[10,78,1,4])"), ea.body));

    // The statement the rule concludes is only a prepared subgoal: the free
    // disjunction stays parked and no demand is filed.
    const int64_t preparedKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(preorder[1,4,78,9])", "main");
    ea.body.integrationPrepared.mint(preparedKey);
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in[77,1])"), mainId), nullptr, 0);
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);

    // The statement is an open goal: the rule that proves it lacks only the
    // disjunct, so its case demand is filed. Because goalRuleDemandedAt holds,
    // revisitRejectedOrdis2 wakes the parked free disjunction into internal
    // mail while leaving the demand stored
    // (D-1224).
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,78,9])"), mainId), nullptr, 0);
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(gl::CaseProcessor::goalRuleDemandedAt(ea.body, sp("(strictOrder[1,4,78,10])"), sp("main"), gArena));
    const auto remailed = gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap);
    ASSERT_EQ(remailed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(remailed[0].first.original, std::string("(or25[10,78,1,4])"));

    // A second pass files nothing new: the key is demanded and no longer parked.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, wake_goal_demanded_parked_or_files_nothing_under_a_free_disjunction_above_the_goal_scope) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    registerOr25AsFreeDisjunction();

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    // The free disjunction is parked at main; the open goal its rule concludes
    // stands in a scope below.
    const gl::NameId childScope = ea.body.nameMap.encodePush(mainId, sp("impl7470"));
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,78,9])"), childScope), nullptr, 0);
    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,10])", "main");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);

    // A demand at main could serve no gated build (goalRuleDemandedAt reads
    // the goals on the demand scope's chain), so none is filed.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Control: the same OR as a derived one is woken from the scope above.
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, wake_goal_demanded_parked_or_wakes_the_derived_or_of_a_key_that_also_holds_a_free_one) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    registerOr25AsFreeDisjunction();

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    // The statement the rule concludes is a prepared subgoal only; the key
    // holds the free or25 and the derived or26.
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in[77,1])"), mainId), nullptr, 0);
    ea.body.integrationPrepared.mint(gl::mintTemplateKey(
        ea.body.templateInterner, ea.body.nameMap, "(preorder[1,4,78,9])", "main"));
    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,10])", "main");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or26[10,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or26[10,78,1,4])"), mainId), /*local=*/true);

    // The key is no key of free disjunctions only: the demand is filed for
    // the prepared subgoal's rule, the derived OR is mailed again and the
    // free one stays parked.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    const auto remailed = gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap);
    ASSERT_EQ(remailed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(remailed[0].first.original, std::string("(or26[10,78,1,4])"));
}

TEST(goal_demand, wake_goal_demanded_parked_or_skips_missing_other_premise) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,78,9])"), mainId),
        nullptr, 0);
    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,10])", "main");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);

    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // (b) ban_disintegration / compressor_mode skip cleanly.
    ea.parameters.ban_disintegration = true;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ea.parameters.ban_disintegration = false;

    ea.parameters.compressor_mode = true;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ea.parameters.compressor_mode = false;

    // (c) Other premise not known (use a fresh rule needing in2[9,77,3]): skipped.
    const int64_t parkPk2 = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,77])", "main");
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk2,
        ea.body.valueInterner.encode("(or25[77,78,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[77,78,1,4])"), mainId), /*local=*/true);
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk2), 0);

    // (d) Already-known disjunct at scope: skipped even when all other premises hold.
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,77,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,78,77])"), ea.body, -1, 3,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk2), 0);
}

TEST(goal_demand, wake_goal_demanded_parked_or_matches_direct_goal_via_equivalence) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    // Other premise in2[9,10,3] is only known up to equality 20 = 9 at main.
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(=[20,9])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[20,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    // Direct goal in intToBeProved (no prepared subgoal needed).
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,repl_lev_4_0,9])"), mainId),
        nullptr, 0);
    const int64_t parkPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,repl_lev_4_0,10])", "main");
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkPk,
        ea.body.valueInterner.encode("(or25[10,repl_lev_4_0,1,4])"), lv, 1,
        ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,repl_lev_4_0,1,4])"), mainId), /*local=*/true);

    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkPk), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkPk), 0);
}

TEST(goal_demand, wake_goal_demanded_parked_or_skips_inactive_and_restricted_scopes) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    const gl::NameId sFilter = ea.body.nameMap.encodePush(mainId, sp("s_filter"));
    const gl::NameId sWipe = ea.body.nameMap.encodePush(mainId, sp("s_wipe"));
    const gl::NameId sFrozen = ea.body.nameMap.encodePush(mainId, sp("s_frozen"));
    const gl::NameId sIgnored = ea.body.nameMap.encodePush(mainId, sp("s_ignored"));
    const gl::NameId sRestricted = ea.body.nameMap.encodePush(mainId, sp("is_useful"));
    const gl::NameId sRestrictedChild = ea.body.nameMap.encodePush(sRestricted, sp("sub"));

    ea.body.intValidityNamesToFilter.mint(sFilter);
    ea.body.pendingWipeScopes.mint(sWipe);
    ea.body.frozenOrBranches.mint(sFrozen);

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope gScope(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);
    ignoredRoots.mint(sIgnored);
    ea.body.phase3IgnoredOrRoots = &ignoredRoots;

    const std::vector<gl::NameId> blockedScopes = {
        sFilter, sWipe, sFrozen, sIgnored, sRestricted, sRestrictedChild
    };
    std::vector<int64_t> parkedKeys;
    for (std::size_t idx = 0; idx < blockedScopes.size(); ++idx) {
        const gl::NameId sc = blockedScopes[idx];
        const std::string scName = ea.body.nameMap.decode(sc);
        const std::string v = std::to_string(70 + idx);
        const std::string goalExpr = "(preorder[1,4," + v + ",9])";
        const std::string premExpr = "(strictOrder[1,4," + v + ",10])";
        const std::string orExpr = "(or25[10," + v + ",1,4])";
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(goalExpr), sc), nullptr, 0);
        const int64_t pk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap, premExpr, scName);
        gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, pk,
            ea.body.valueInterner.encode(orExpr), lv, 1, ea.body.valueInterner, gArena);
        gl::upsertStatementKey(ea.body.intKnownStatements,
            gl::packStatementKey(ea.body.nameMap.encode(orExpr), sc), /*local=*/true);
        parkedKeys.push_back(pk);
    }

    // Live parked key at main paired only with goals inside inactive/restricted scopes must not wake either.
    const int64_t mainPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,70,10])", "main");
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, mainPk,
        ea.body.valueInterner.encode("(or25[10,70,1,4])"), lv, 1, ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,70,1,4])"), mainId), /*local=*/true);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ea.body.phase3IgnoredOrRoots = nullptr;

    ASSERT_FALSE(ea.body.mutatedThisBurst);
    for (int64_t pk : parkedKeys) {
        ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(pk), 0);
        ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(pk), 0);
    }
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(mainPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(mainPk), 0);
}

TEST(goal_demand, wake_goal_demanded_parked_or_sorts_deterministically_and_binds_anchor_vars) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    // Seed two anchors: slot 8 = 99 fails the companion premise check (triggering arena unwind),
    // while slot 8 = 8 matches (in2[9,10,8]) where variable 8 is bound solely by the anchor premise.
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,99])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Install two rules with identical flattened premise/head elements in reverse decoded owner order.
    const std::string ownerLarge = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                   "(>[9,10](in2[9,10,8])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))";
    const std::string ownerSmall = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                   "(>[11](strictOrder[1,4,11,10])(>[9,10](in2[9,10,8])(preorder[1,4,11,9]))))";
    ASSERT_LT(ownerSmall, ownerLarge);
    install(ea, ownerLarge);
    install(ea, ownerSmall);

    // Mint scopes in reverse lexicographic order so z_scope < a_scope numerically while a_scope < z_scope by text.
    const gl::NameId scopeZ = ea.body.nameMap.encodePush(mainId, sp("z_scope"));
    const gl::NameId scopeA = ea.body.nameMap.encodePush(mainId, sp("a_scope"));
    ASSERT_LT(scopeZ, scopeA);
    const std::string scopeZName = ea.body.nameMap.decode(scopeZ);
    const std::string scopeAName = ea.body.nameMap.decode(scopeA);

    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,71,9])"), scopeZ), nullptr, 0);
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,72,9])"), scopeA), nullptr, 0);

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t parkZ = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,71,10])", scopeZName);
    const int64_t parkA = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,72,10])", scopeAName);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkZ,
        ea.body.valueInterner.encode("(or25[10,71,1,4])"), lv, 1, ea.body.valueInterner, gArena);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkA,
        ea.body.valueInterner.encode("(or25[10,72,1,4])"), lv, 1, ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,71,1,4])"), scopeZ), /*local=*/true);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,72,1,4])"), scopeA), /*local=*/true);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);

    const int32_t rowA = ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkA);
    const int32_t rowZ = ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkZ);
    ASSERT_NE(rowA, 0);
    ASSERT_NE(rowZ, 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkA), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkZ), 0);

    // Phase E must pick ownerSmall (decoded-lex smaller than ownerLarge) for both woken keys.
    for (int32_t row : { rowA, rowZ }) {
        ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.runLen(row), 1);
        gl::ScratchScope peekScope(gArena);
        int32_t blen = 0;
        const char* bptr = ea.body.overallHashMemory.admissionMapOrdis2.peekRecordBytes(row, 0, blen, gArena);
        const gl::AdmissionOrdis2ValueBlobView view(bptr, blen);
        ASSERT_EQ(ea.body.ruleInterner.decodeView(view.sourceImplId()).toStdString(), ownerSmall);
    }

    // Decoded-lex emission order on sameIterationInternalMail: a_scope before z_scope (I-84).
    ASSERT_EQ(ea.body.sameIterationInternalMail.statements_.count(), 2);
    const gl::IntMailStatementKey firstKey = ea.body.sameIterationInternalMail.statements_.decodeKey(1);
    const gl::IntMailStatementKey secondKey = ea.body.sameIterationInternalMail.statements_.decodeKey(2);
    ASSERT_EQ(ea.body.nameMap.decode(firstKey.validityId), scopeAName);
    ASSERT_EQ(ea.body.nameMap.decode(firstKey.originalId), std::string("(or25[10,72,1,4])"));
    ASSERT_EQ(ea.body.nameMap.decode(secondKey.validityId), scopeZName);
    ASSERT_EQ(ea.body.nameMap.decode(secondKey.originalId), std::string("(or25[10,71,1,4])"));
}

TEST(goal_demand, wake_goal_demanded_parked_or_skips_self_loop_exact_and_equivalent) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,13,13])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,alias13,alias13])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(=[13,alias13])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10,11](preorder[1,4,9,10])(>[](preorder[1,4,10,11])(preorder[1,4,9,11]))))");

    // Open goal preorder(10,13) at main.
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(preorder[1,4,10,13])"), mainId), nullptr, 0);

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t exactPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(preorder[1,4,10,13])", "main");
    const int64_t equivPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(preorder[1,4,10,alias13])", "main");
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, exactPk,
        ea.body.valueInterner.encode("(or77[1,4,13,10,10,13])"), lv, 1, ea.body.valueInterner, gArena);
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, equivPk,
        ea.body.valueInterner.encode("(or77[1,4,alias13,10,10,alias13])"), lv, 1, ea.body.valueInterner, gArena);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);

    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(exactPk), 0);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(equivPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(exactPk), 0);
    ASSERT_NE(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(equivPk), 0);
}

TEST(goal_demand, goal_rule_demanded_at_skips_self_loop_ground_text) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const std::string groundText = "(preorder[1,4,10,13])";
    const int64_t demandKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        groundText, "main");
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode(groundText), mainId), nullptr, 0);

    // Non-variable head concluding the exact same statement as groundText.
    const int32_t groundRuleId = ea.body.ruleInterner.encode(
        "(>[](preorder[u_1,u_4,u_10,u_13])(preorder[u_1,u_4,u_10,u_13]))");
    gl::insertAdmissionOrdis2IdsBlob(ea.body.overallHashMemory.admissionMapOrdis2, demandKey,
        groundRuleId, lv, 1, ea.body.ruleInterner, gArena);
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(ea.body, gl::StrSpan(groundText), sp("main"), gArena));

    // Variable head rule (transitivity with reflexive companion) whose only matching goal equals groundText.
    ea.body.overallHashMemory.admissionMapOrdis2.eraseBlobIf([demandKey](int64_t k) { return k == demandKey; });
    ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,13,13])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    const int32_t varRuleId = ea.body.ruleInterner.encode(
        "(>[9,10,11](preorder[u_1,u_4,9,10])(>[](preorder[u_1,u_4,10,11])(preorder[u_1,u_4,9,11])))");
    gl::insertAdmissionOrdis2IdsBlob(ea.body.overallHashMemory.admissionMapOrdis2, demandKey,
        varRuleId, lv, 1, ea.body.ruleInterner, gArena);
    ASSERT_FALSE(gl::CaseProcessor::goalRuleDemandedAt(ea.body, gl::StrSpan(groundText), sp("main"), gArena));
}

TEST(goal_demand, wake_goal_demanded_parked_or_skips_negated_parked_keeps_negated_prepared_subgoal) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp("child_scope"));
    const std::string childName = ea.body.nameMap.decode(childId);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t parkMain = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(strictOrder[1,4,78,10])", "main");
    gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkMain,
        ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1, ea.body.valueInterner, gArena);
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);

    // Non-empty intToBeProved enables wakeGoalDemandedParkedOrs; prepared subgoal at childId.
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in[77,1])"), mainId), nullptr, 0);
    ea.body.integrationPrepared.mint(gl::mintTemplateKey(
        ea.body.templateInterner, ea.body.nameMap, "(preorder[1,4,78,9])", childName));

    // Case 1: parked disjunct negated at child goal scope -> NOT woken (Phase D).
    ea.statementMemory.addExprToMemoryBlock(sp("!(strictOrder[1,4,78,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkMain), 0);

    // Case 2: parked disjunct negated at main -> NOT woken (Phase A).
    const gl::NameId negPremId = ea.body.nameMap.lookup(sp("!(strictOrder[1,4,78,10])"));
    ASSERT_NE(negPremId, 0);
    ea.body.intKnownStatements.erase(gl::StatementKey{ negPremId, childId });
    ea.statementMemory.addExprToMemoryBlock(sp("!(strictOrder[1,4,78,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkMain), 0);

    // Case 3: prepared subgoal negated at child goal scope while parked disjunct is unrefuted -> IS woken (Phase B untouched).
    ea.body.intKnownStatements.erase(gl::StatementKey{ negPremId, mainId });
    ea.statementMemory.addExprToMemoryBlock(sp("!(preorder[1,4,78,9])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkMain), 0);
    ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkMain), 0);
}

TEST(goal_demand, wake_goal_demanded_parked_or_builds_held_gated_or_when_unparked) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    ea.body.setExprKey(anchor);

    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,10,12])!(strictOrder[1,4,9,13]))");
    const std::string orFree =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    const std::string gatedRule = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                  "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])"
                                  + orCompact + ")))";
    const std::string freeRule = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                 "(>[9](in[9,1])(>[10](in[10,1])"
                                 + orFree + ")))";
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(anchor), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(implication9[])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[13,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[20,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Register gated OR rule in GatedOrCopyRegistry without yet holding it in lbStateInterner.
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(ea.body, gl::StrSpan(gatedRule), sp("(implication9[])"),
        copies, lengths, gl::kGatedOrDisjunctCap), 2);
    ASSERT_EQ(gl::GatedOrCopyRegistry::instance().ruleCount(), 1);
    ASSERT_EQ(ea.body.lbStateInterner.lookup(gl::StrSpan(gatedRule)), 0);

    // Also register and hold a free disjunction rule in DemandBuiltRuleRegistry.
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(
        ea.body, gl::StrSpan(freeRule), sp("(implication9[])")));
    ea.body.expandedImplications.mint(gl::LbStatePairKey{
        ea.body.lbStateInterner.encode(freeRule),
        ea.body.lbStateInterner.encode("main") });

    const gl::NameId subScope = ea.body.nameMap.encodePush(mainId, sp("subproof_(implication7685[1,4,15,9,2,14])"));
    const std::string subScopeName = ea.body.nameMap.decode(subScope);
    ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,20,15])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subScopeName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,20,9])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subScopeName), false);
    install(ea, "(>[1](preorder[u_1,u_4,u_13,1])(>[](strictOrder[u_1,u_4,1,u_15])"
                "(>[](preorder[u_1,u_4,1,u_9])(in2[1,u_2,u_14]))))");
    ASSERT_TRUE(ea.body.overallHashMemory.rejectedMapOrdis2.empty());

    // Negative 1: open goal is absent (only prepared subgoal) and rule is not held -> nothing filed.
    const int64_t demandPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(preorder[1,4,13,20])", subScopeName);
    ea.body.integrationPrepared.mint(gl::mintTemplateKey(
        ea.body.templateInterner, ea.body.nameMap, "(in2[20,2,14])", subScopeName));
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in[77,1])"), mainId), nullptr, 0);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Negative 2: open goal IS present, but the gated OR rule is NOT held in lbStateInterner -> nothing filed.
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in2[20,2,14])"), subScope), nullptr, 0);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Negative 1 re-checked with the rule held in lbStateInterner + expandedImplications: prepared subgoal alone files nothing.
    ea.body.expandedImplications.mint(gl::LbStatePairKey{
        ea.body.lbStateInterner.encode(gatedRule),
        ea.body.lbStateInterner.encode("main") });
    ea.body.intToBeProved.eraseSet(gl::StatementKey{ ea.body.nameMap.encode("(in2[20,2,14])"), subScope });
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in[77,1])"), mainId), nullptr, 0);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Negative 3: both gatedRule and freeRule are held and the open goal is present,
    // while (in3[10,13,15,4]) is still absent -> neither the unbuildable gated OR rule
    // nor the fully-satisfied held free disjunction files a demand or emits speculative mail.
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(ea.body.nameMap.encode("(in2[20,2,14])"), subScope), nullptr, 0);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
    ASSERT_TRUE(gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap).empty());
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Positive: add (in3[10,13,15,4]) at main and (in3[20,21,15,4]) at subScope with gated OR rule held
    // and rejectedMapOrdis2 empty -> demand filed and gated OR built (never freeRule).
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,13,15,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[20,21,15,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subScopeName), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    const std::string expectedOr = ea.structuralCompiler.compileExpression(
        "!(&!(preorder[1,4,13,20])!(strictOrder[1,4,10,21]))");
    const std::string forbiddenFreeOr = ea.structuralCompiler.compileExpression(
        "!(&!(preorder[1,4,13,20])!(preorder[1,4,20,13]))");
    const auto remailed = gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap);
    bool foundExpected = false;
    bool foundFree = false;
    for (const auto& entry : remailed) {
        if (entry.first.original == expectedOr && entry.first.validityName == subScopeName) {
            foundExpected = true;
        }
        if (entry.first.original == forbiddenFreeOr) {
            foundFree = true;
        }
    }
    ASSERT_TRUE(foundExpected);
    ASSERT_FALSE(foundFree);

    // Idempotence: a second call files nothing new and emits no duplicate mail.
    const std::size_t mailCountBefore = remailed.size();
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(gl::decodeInternalMailStatements(
        ea.body.sameIterationInternalMail, ea.body.nameMap).size(), mailCountBefore);

    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
}

TEST(goal_demand, wake_goal_demanded_parked_or_mixed_parked_and_held_gated_or) {
    // Sub-test A: one wakeGoalDemandedParkedOrs call handles BOTH a parked key (w.pk != 0)
    // and an unparked held gated-OR trigger (w.pk == 0) in two phases without invalidating
    // GatedOrKnownIndex.
    {
        gl::tests::DemandBuiltRuleRegistryFixture::clear();
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
        ea.body.setExprKey(anchor);
        const std::string orCompact =
            ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,10,12])!(strictOrder[1,4,9,13]))");
        ea.definitions.syncStaticImage();
        const std::string gatedRule = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                      "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])"
                                      + orCompact + ")))";
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(anchor), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(implication9[])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[13,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[20,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[9,10,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,13,15,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

        char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
        int32_t lengths[gl::kGatedOrDisjunctCap];
        ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(ea.body, gl::StrSpan(gatedRule), sp("(implication9[])"),
            copies, lengths, gl::kGatedOrDisjunctCap), 2);
        ea.body.expandedImplications.mint(gl::LbStatePairKey{
            ea.body.lbStateInterner.encode(gatedRule),
            ea.body.lbStateInterner.encode("main") });

        const gl::NameId subScope = ea.body.nameMap.encodePush(mainId, sp("subproof_(implication7685[1,4,15,9,2,14])"));
        const std::string subScopeName = ea.body.nameMap.decode(subScope);
        // Seed subScope rule premises directly so strictOrder[1,4,20,15] does not disintegrate
        // into an extra (in3[20,force_lev_0_0,15,4]) binding for gatedRule.
        const auto seedSubKnown = [&](const char* expr) {
            const gl::NameId eid = ea.body.nameMap.encode(sp(expr));
            gl::IntEncodedExpr row = gl::encodeExpression(sp(expr), gl::StrSpan(subScopeName), ea.body.nameMap, eid, subScope);
            row.maxIteration = 0;
            ea.body.intEncodedStatements.push_back(row);
            ea.body.intKnownStatements.insert(gl::StatementKey{ eid, subScope }, gl::StatementFlags{ true, false });
            ea.body.intStatementLevelsMap.assignSetRange(gl::packStatementKey(eid, subScope), lv, lv + 1);
        };
        seedSubKnown("(strictOrder[1,4,20,15])");
        seedSubKnown("(preorder[1,4,20,9])");
        seedSubKnown("(in3[20,21,15,4])");

        install(ea, "(>[1](preorder[u_1,u_4,u_13,1])(>[](strictOrder[u_1,u_4,1,u_15])"
                    "(>[](preorder[u_1,u_4,1,u_9])(in2[1,u_2,u_14]))))");
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                    "(>[9,10](in2[9,10,3])(>[11](strictOrder[1,4,11,10])(preorder[1,4,11,9]))))");

        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        const int64_t parkMain = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
            "(strictOrder[1,4,78,10])", "main");
        gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkMain,
            ea.body.valueInterner.encode("(or25[10,78,1,4])"), lv, 1, ea.body.valueInterner, gArena);
        gl::upsertStatementKey(ea.body.intKnownStatements,
            gl::packStatementKey(ea.body.nameMap.encode("(or25[10,78,1,4])"), mainId), /*local=*/true);

        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode("(in2[20,2,14])"), subScope), nullptr, 0);
        ea.body.integrationPrepared.mint(gl::mintTemplateKey(
            ea.body.templateInterner, ea.body.nameMap, "(preorder[1,4,78,9])", subScopeName));

        const int64_t demandPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
            "(preorder[1,4,13,20])", subScopeName);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkMain), 0);
        ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkMain), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);

        const std::string expectedOr = ea.structuralCompiler.compileExpression(
            "!(&!(preorder[1,4,13,20])!(strictOrder[1,4,10,21]))");
        const auto remailed = gl::decodeInternalMailStatements(
            ea.body.sameIterationInternalMail, ea.body.nameMap);
        int32_t expectedHits = 0;
        for (const auto& entry : remailed) {
            if (entry.first.original == expectedOr && entry.first.validityName == subScopeName) {
                ++expectedHits;
            }
        }
        ASSERT_EQ(expectedHits, 1);

        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::tests::DemandBuiltRuleRegistryFixture::clear();
    }

    // Sub-test B: when a parked disjunction at ancestor scope `main` IS the exact gated OR
    // that an unparked descendant trigger would build at `subScope`, Pass 1 runs BEFORE Pass 2
    // so `revisitRejectedOrdis2` cannot erase the ancestor statement before Pass 1 checks it;
    // zero duplicate instance is emitted at `subScope`, while the parked entry still wakes.
    {
        gl::tests::DemandBuiltRuleRegistryFixture::clear();
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
        ea.body.setExprKey(anchor);
        const std::string orCompact =
            ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,10,12])!(strictOrder[1,4,9,13]))");
        const std::string expectedOr = ea.structuralCompiler.compileExpression(
            "!(&!(preorder[1,4,13,20])!(strictOrder[1,4,10,21]))");
        ea.definitions.syncStaticImage();
        const std::string gatedRule = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                                      "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])"
                                      + orCompact + ")))";
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(anchor), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(implication9[])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[13,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[20,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,13,15,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

        char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
        int32_t lengths[gl::kGatedOrDisjunctCap];
        ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(ea.body, gl::StrSpan(gatedRule), sp("(implication9[])"),
            copies, lengths, gl::kGatedOrDisjunctCap), 2);
        ea.body.expandedImplications.mint(gl::LbStatePairKey{
            ea.body.lbStateInterner.encode(gatedRule),
            ea.body.lbStateInterner.encode("main") });

        const gl::NameId subScope = ea.body.nameMap.encodePush(mainId, sp("subproof_(implication7685[1,4,15,9,2,14])"));
        const std::string subScopeName = ea.body.nameMap.decode(subScope);
        // Seed subScope rule premises directly so strictOrder[1,4,20,15] does not disintegrate
        // into an extra (in3[20,force_lev_0_0,15,4]) binding for gatedRule.
        const auto seedSubKnown = [&](const char* expr) {
            const gl::NameId eid = ea.body.nameMap.encode(sp(expr));
            gl::IntEncodedExpr row = gl::encodeExpression(sp(expr), gl::StrSpan(subScopeName), ea.body.nameMap, eid, subScope);
            row.maxIteration = 0;
            ea.body.intEncodedStatements.push_back(row);
            ea.body.intKnownStatements.insert(gl::StatementKey{ eid, subScope }, gl::StatementFlags{ true, false });
            ea.body.intStatementLevelsMap.assignSetRange(gl::packStatementKey(eid, subScope), lv, lv + 1);
        };
        seedSubKnown("(strictOrder[1,4,20,15])");
        seedSubKnown("(preorder[1,4,20,9])");
        seedSubKnown("(in3[20,21,15,4])");
        install(ea, "(>[1](preorder[u_1,u_4,u_13,1])(>[](strictOrder[u_1,u_4,1,u_15])"
                    "(>[](preorder[u_1,u_4,1,u_9])(in2[1,u_2,u_14]))))");
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                    "(>[9,10](strictOrder[1,4,9,10])(in[9,8])))");

        // Park expectedOr at `main` under `(strictOrder[1,4,10,21])`.
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        const int64_t parkDup = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
            "(strictOrder[1,4,10,21])", "main");
        gl::insertRejectedOrdisIdsBlob(ea.body.overallHashMemory.rejectedMapOrdis2, parkDup,
            ea.body.valueInterner.encode(expectedOr), lv, 1, ea.body.valueInterner, gArena);
        gl::upsertStatementKey(ea.body.intKnownStatements,
            gl::packStatementKey(ea.body.nameMap.encode(expectedOr), mainId), /*local=*/true);

        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode("(in2[20,2,14])"), subScope), nullptr, 0);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode("(in[10,8])"), mainId), nullptr, 0);

        const int64_t demandPk = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
            "(preorder[1,4,13,20])", subScopeName);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeGoalDemandedParkedOrs(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.overallHashMemory.admissionMapOrdis2.lookup(parkDup), 0);
        ASSERT_EQ(ea.body.overallHashMemory.rejectedMapOrdis2.lookup(parkDup), 0);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMapOrdis2.lookup(demandPk), 0);
        const auto remailed = gl::decodeInternalMailStatements(
            ea.body.sameIterationInternalMail, ea.body.nameMap);
        for (const auto& entry : remailed) {
            ASSERT_FALSE(entry.first.original == expectedOr && entry.first.validityName == subScopeName);
        }

        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::tests::DemandBuiltRuleRegistryFixture::clear();
    }
}

TEST(goal_demand, is_atomic_bodied_existence_core_classifies_fta_entities) {
    gl::tests::ProverFixture ea("FTA");
    // Atomic-bodied configured existences in FTA qualify.
    ASSERT_TRUE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("inSequence")));
    ASSERT_TRUE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("preorder")));
    // Compound existences, non-existence operators, primitives, and unknown cores do not.
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("sequence")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("fold")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("quotient")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("hasPrimeFactorization")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("ordered")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("in")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("in2")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("")));
    ASSERT_FALSE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("noSuchPredicate")));
}

TEST(goal_demand, witnessed_existence_slot_qualifies_accepts_f8_and_rejects_bad_shapes) {
    gl::tests::ProverFixture ea("FTA");
    int32_t openArgIdx = -1;

    // F8 shape: Anchor + 3 non-anchor positive premises, single open arg (12) in head.
    const std::string f8Key[] = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(sequence[1,4,2,9,10])",
        "(fold[1,3,4,5,10,2,9,11])",
        "(inSequence[1,12,10])"
    };
    const gl::StrSpan f8Spans[] = {
        gl::StrSpan(f8Key[0]), gl::StrSpan(f8Key[1]), gl::StrSpan(f8Key[2]), gl::StrSpan(f8Key[3])
    };
    const gl::StrSpan f8Head = sp("(preorder[1,5,12,11])");
    ASSERT_TRUE(ea.admissionPolicy.witnessedExistenceSlotQualifies(f8Spans, 4, 3, f8Head, openArgIdx));
    ASSERT_EQ(openArgIdx, 1);

    // Fewer than kWitnessedExistenceMinPremises (3) non-anchor premises: reject.
    const gl::StrSpan twoPrem[] = { gl::StrSpan(f8Key[0]), gl::StrSpan(f8Key[1]), gl::StrSpan(f8Key[3]) };
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(twoPrem, 3, 2, f8Head, openArgIdx));

    // Negated premise: reject.
    const gl::StrSpan negPrem[] = {
        gl::StrSpan(f8Key[0]), sp("!(sequence[1,4,2,9,10])"), gl::StrSpan(f8Key[2]), gl::StrSpan(f8Key[3])
    };
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(negPrem, 4, 3, f8Head, openArgIdx));

    // Open arg absent from head: reject.
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(f8Spans, 4, 3, sp("(preorder[1,5,9,11])"), openArgIdx));

    // Two open args in existence premise: reject.
    const gl::StrSpan twoOpen[] = {
        gl::StrSpan(f8Key[0]), gl::StrSpan(f8Key[1]), gl::StrSpan(f8Key[2]), sp("(inSequence[1,12,13])")
    };
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(twoOpen, 4, 3, sp("(preorder[1,5,12,13])"), openArgIdx));

    // u_-prefixed token in rule key or head: reject.
    const gl::StrSpan uPrem[] = {
        gl::StrSpan(f8Key[0]), sp("(sequence[u_1,4,2,9,10])"), gl::StrSpan(f8Key[2]), sp("(inSequence[u_1,12,10])")
    };
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(uPrem, 4, 3, f8Head, openArgIdx));

    // Fixed arg bound only by anchor, not by any non-anchor premise: reject.
    const gl::StrSpan anchorOnly[] = {
        gl::StrSpan(f8Key[0]), sp("(sequence[2,4,2,9,10])"), sp("(fold[2,3,4,5,10,2,9,11])"), gl::StrSpan(f8Key[3])
    };
    ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(anchorOnly, 4, 3, f8Head, openArgIdx));
}

TEST(goal_demand, witnessed_existence_slot_refuses_a_function_value) {
    gl::tests::ProverFixture ea("FTA");
    addRecipeShapes(ea);
    int32_t openArgIdx = -1;

    // zzmac (t = d*w, e = p + t) has the shape of an atomic-bodied existence
    // and is a function value: its output is read off at known arguments.
    ASSERT_TRUE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("zzmac")));
    int32_t valueSlot = -1;
    ASSERT_TRUE(ea.admissionPolicy.functionValueIsReadOff(sp("(zzmac[4,5,11,13,14,15])"), 0, valueSlot));
    ASSERT_EQ(valueSlot, 5);

    // The arithmetic helper rule "l + w*p = a, p + e*v = y, a + e*u = x,
    // w*v = u give l + w*y = x": each of its three compound premises has one
    // open argument that the head holds, and none qualifies. In the first
    // premise the open argument is an input (l, slot 2), in the other two
    // the output (y and x, slot 5): the refusal does not depend on the slot.
    const gl::StrSpan macKey[] = {
        sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(zzmac[4,5,9,10,11,12])"), sp("(zzmac[4,5,11,13,14,15])"),
        sp("(zzmac[4,5,12,13,16,17])"), sp("(in3[10,14,16,5])")
    };
    const gl::StrSpan macHead = sp("(zzmac[4,5,9,10,15,17])");
    for (int32_t index = 1; index <= 3; ++index) {
        openArgIdx = 7;
        ASSERT_FALSE(ea.admissionPolicy.witnessedExistenceSlotQualifies(macKey, 5, index, macHead, openArgIdx));
        ASSERT_EQ(openArgIdx, -1);
    }

    // zzhid (there is an index i in N with F(i) = b) has the same shape and
    // hides an object: it is no function value, and its slot qualifies.
    ASSERT_TRUE(ea.admissionPolicy.isAtomicBodiedExistenceCore(sp("zzhid")));
    ASSERT_FALSE(ea.admissionPolicy.functionValueIsReadOff(sp("(zzhid[1,9,10,12])"), 0, valueSlot));
    const gl::StrSpan hidKey[] = {
        sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(sequence[1,4,2,9,10])"), sp("(fold[1,3,4,5,10,2,9,11])"),
        sp("(zzhid[1,9,10,12])")
    };
    ASSERT_TRUE(ea.admissionPolicy.witnessedExistenceSlotQualifies(hidKey, 4, 3, sp("(preorder[1,5,12,11])"), openArgIdx));
    ASSERT_EQ(openArgIdx, 3);
}

TEST(goal_demand, prepare_witnessed_atomic_existences_prepares_no_function_value) {
    gl::tests::ProverFixture ea("FTA");
    addRecipeShapes(ea);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const auto fact = [&](const char* text) {
        ea.statementMemory.addExprToMemoryBlock(sp(text), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    };
    const auto prepared = [&](const char* text) {
        return ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
            sp(text), sp("main"));
    };

    // A rule with three premises whose compound premise zzmac[+,*,a,b,d,e]
    // (t = b*d, e = a + t) has one open argument, the output e, which the
    // head holds. Its other premises and both parts of the compound are known.
    fact("(AnchorFTA[1,2,3,4,5,6,7,8])");
    fact("(in3[a,b,c,5])");
    fact("(in3[b,d,f,4])");
    fact("(in3[b,d,t,5])");
    fact("(in3[a,t,e,4])");
    install(ea,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,13](in3[9,10,13,5])(>[11,14](in3[10,11,14,4])"
        "(>[12](zzmac[4,5,9,10,11,12])(in3[12,13,14,4])))))");

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_FALSE(prepared("(zzmac[4,5,a,b,d,e])"));

    // Control: in the same block the pass prepares the compound that hides
    // an object (rule F8 with inSequence), and still no function value.
    fact("(sequence[1,4,2,9,10])");
    fact("(fold[1,3,4,5,10,2,9,11])");
    fact("(in[idx,1])");
    fact("(in2[idx,item,10])");
    install(ea,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
        "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))");

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(prepared("(inSequence[1,item,10])"));
    ASSERT_FALSE(prepared("(zzmac[4,5,a,b,d,e])"));
}

TEST(goal_demand, prepare_witnessed_atomic_existences_prepares_insequence_and_is_idempotent) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    const std::string f8Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
        "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
    install(ea, f8Rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(inSequence[1,item,10])"), sp("main")));

    // Re-running on unchanged state is an idempotent O(1) no-op.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, prepare_witnessed_atomic_existences_joins_descendant_scope_and_equiv_class) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId ordisScope = ea.body.nameMap.encodePush(mainId, sp("_ordis_branch0"));
    const std::string ordisName = ea.body.nameMap.decode(ordisScope);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Witness (in2) sits in a descendant _ordis_ branch using an equivalent alias P_alias = 10.
    ea.statementMemory.addExprToMemoryBlock(sp("(=[10,P_alias])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ordisName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_0_lev_1_1,P_alias])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ordisName), false);

    const std::string f8Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
        "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
    install(ea, f8Rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(inSequence[1,it_0_lev_1_1,10])"), gl::StrSpan(ordisName)));
}

TEST(goal_demand, prepare_witnessed_atomic_existences_respects_guards_and_caps) {
    // 1. Missing (in[idx,1]) witness: must not prepare.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        const std::string f8Rule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
        install(ea, f8Rule);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 2. Already known (inSequence[1,item,10]): must not prepare.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,item,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        const std::string f8Rule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
        install(ea, f8Rule);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 3. ban_disintegration, compressor_mode, maxIterationNumberVariable, maxNumberSecondaryVariables,
    //    and blocked/closed/frozen scopes skip.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const gl::NameId sRestricted = ea.body.nameMap.encodePush(mainId, sp("is_useful"));
        const gl::NameId sWipe = ea.body.nameMap.encodePush(mainId, sp("s_wipe"));
        const gl::NameId sFilter = ea.body.nameMap.encodePush(mainId, sp("s_filter"));
        const gl::NameId sFrozen = ea.body.nameMap.encodePush(mainId, sp("s_frozen"));
        ea.body.pendingWipeScopes.mint(sWipe);
        ea.body.intValidityNamesToFilter.mint(sFilter);
        ea.body.frozenOrBranches.mint(sFrozen);

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        for (gl::NameId sc : { sRestricted, sWipe, sFilter, sFrozen }) {
            const std::string scName = ea.body.nameMap.decode(sc);
            ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_0_lev_1_1,10])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(scName), false);
        }
        // Exceed iteration depth cap at main.
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_99_lev_1_1,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.parameters.maxIterationNumberVariable = 5;

        const std::string f8Rule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
        install(ea, f8Rule);

        ea.parameters.ban_disintegration = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.ban_disintegration = false;

        ea.parameters.compressor_mode = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.compressor_mode = false;

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Exceed secondary variable count cap (1 > 0) at main while depth 0 <= 5.
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_0_lev_1_1,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.parameters.maxNumberSecondaryVariables = 0;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Lifting the secondary cap to 1 now prepares the main witness.
        ea.parameters.maxNumberSecondaryVariables = 1;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
            sp("(inSequence[1,it_0_lev_1_1,10])"), sp("main")));
    }
}

TEST(goal_demand, prepare_witnessed_atomic_existences_sorts_candidates_deterministically_and_sees_later_changes) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    // Mint z_scope before a_scope so NameId order opposes decoded-lex order (I-84).
    const gl::NameId scopeZ = ea.body.nameMap.encodePush(mainId, sp("z_scope"));
    const gl::NameId scopeA = ea.body.nameMap.encodePush(mainId, sp("a_scope"));
    const gl::NameId scopeRestricted = ea.body.nameMap.encodePush(mainId, sp("is_useful"));
    ASSERT_LT(scopeZ, scopeA);
    const std::string nameZ = ea.body.nameMap.decode(scopeZ);
    const std::string nameA = ea.body.nameMap.decode(scopeA);
    const std::string nameRestricted = ea.body.nameMap.decode(scopeRestricted);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item_z,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameZ), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item_a,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameA), false);

    const std::string f8Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
        "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";

    // Initially owned only in restricted scope: must not prepare anything.
    install(ea, f8Rule, gl::StrSpan(nameRestricted));
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 0);

    // Adding a live main owner to the existing chain must be visible on the next sweep
    // and prepare candidates in decoded-lex order (a_scope before z_scope).
    install(ea, f8Rule, sp("main"));
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 2);

    const gl::StatementKey k1 = gl::Codec<gl::StatementKey>::decode(ea.body.integrationPrepared.decode(1));
    const gl::StatementKey k2 = gl::Codec<gl::StatementKey>::decode(ea.body.integrationPrepared.decode(2));
    ASSERT_EQ(ea.body.nameMap.decode(k1.validity), nameA);
    ASSERT_EQ(ea.body.templateInterner.decodeView(k1.orig).toStdString(), "(inSequence[1,item_a,10])");
    ASSERT_EQ(ea.body.nameMap.decode(k2.validity), nameZ);
    ASSERT_EQ(ea.body.templateInterner.decodeView(k2.orig).toStdString(), "(inSequence[1,item_z,10])");
}

namespace {
    // The F8 rule's block with two witnessed instances and distractor rows.
    void setUpWitnessedRows(gl::tests::ProverFixture& ea) {
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const char* facts[] = {
            "(AnchorFTA[1,2,3,4,5,6,7,8])", "(sequence[1,4,2,9,10])", "(fold[1,3,4,5,10,2,9,11])",
            "(in[idx,1])", "(in[jdx,1])", "(in[ldx,2])",
            "(in2[idx,item,10])", "(in2[jdx,second,10])", "(in2[kdx,thing,10])",
            "(in2[idx,more,30])", "(in2[ldx,last,10])"
        };
        for (const char* fact : facts) {
            ea.statementMemory.addExprToMemoryBlock(sp(fact), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))");
        ea.canonicalizer.initializeCanonicalScope(ea.body, gl::NameMap::MAIN_ID);
    }

    // The prepared integrations of a block, in id order: scope, then template.
    std::vector<std::string> preparedList(gl::tests::ProverFixture& ea) {
        std::vector<std::string> out;
        for (int32_t id = 1; id <= ea.body.integrationPrepared.count(); ++id) {
            const gl::StatementKey k = gl::Codec<gl::StatementKey>::decode(ea.body.integrationPrepared.decode(id));
            out.push_back(ea.body.nameMap.decode(k.validity) + " "
                + ea.body.templateInterner.decodeView(k.orig).toStdString());
        }
        return out;
    }
}


TEST(goal_demand, prepare_witnessed_atomic_existences_index_scans_for_an_equivalent_value) {
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const gl::NameId ordisScope = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("_ordis_branch0"));
        const std::string ordisName = ea.body.nameMap.decode(ordisScope);
        for (const char* fact : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(sequence[1,4,2,9,10])",
                "(fold[1,3,4,5,10,2,9,11])", "(in[idx,1])", "(in2[idx,other,20])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(fact), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        // The bound value 10 is equal to P_alias in the branch, so 10 has no
        // exact run. The row holding P_alias is reached through the exact run
        // of the witness idx at the first position; the unchanged test then
        // finds 10 and P_alias equal at the branch.
        ea.statementMemory.addExprToMemoryBlock(sp("(=[10,P_alias])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ordisName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_0_lev_1_1,P_alias])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ordisName), false);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))");
        ea.canonicalizer.initializeCanonicalScope(ea.body, ordisScope);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
            sp("(inSequence[1,it_0_lev_1_1,10])"), gl::StrSpan(ordisName)));
        ASSERT_EQ(ea.body.integrationPrepared.count(), 1);
    }
}







namespace {
    // A fact deposited into a block at a scope.
    void depositFact(gl::tests::ProverFixture& ea, const std::string& fact, gl::StrSpan scope,
                     bool doNotDisintegrate = false) {
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(fact), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, scope, doNotDisintegrate);
    }

    // The representative of the class {10, P_alias} and its other member.
    void tenAliasMembers(std::string& representative, std::string& other) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        depositFact(ea, "(=[10,P_alias])", sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, gl::NameMap::MAIN_ID);
        representative = ea.canonicalTemplates.canonicalArgumentAtScope(ea.body, sp("P_alias"),
            gl::NameMap::MAIN_ID).toStdString();
        ASSERT_EQ(ea.canonicalTemplates.canonicalArgumentAtScope(ea.body, sp("10"),
            gl::NameMap::MAIN_ID).toStdString(), representative);
        ASSERT_TRUE(representative == "10" || representative == "P_alias");
        other = representative == "10" ? "P_alias" : "10";
    }

    // The loops or rows of one collection, summed over matchers and kinds.
    int64_t visitTotal(const int64_t visits[2][4]) {
        int64_t total = 0;
        for (int m = 0; m < 2; ++m) for (int k = 0; k < 4; ++k) total += visits[m][k];
        return total;
    }

    const char* const kF8Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
        "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
}

TEST(goal_demand, phase3_canonical_argument_spells_by_the_classes_of_its_scope) {
    std::string representative;
    std::string other;
    tenAliasMembers(representative, other);
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId branch = ea.body.nameMap.encodePush(mainId, sp("_ordis_branch0"));
    depositFact(ea, "(=[10,P_alias])", gl::StrSpan(ea.body.nameMap.decode(branch)));
    const auto canonical = [&](const std::string& argument, gl::NameId scope) {
        return gl::phase3CanonicalArgument(ea.body, ea.canonicalizer, ea.canonicalTemplates,
            gl::StrSpan(argument), scope).toStdString();
    };

    // main holds no class: its view is an empty bucket and every argument stands.
    ASSERT_EQ(canonical(other, mainId), other);
    const int32_t mainBucket = ea.body.canonicalEquivalenceClassesMap.lookup(mainId);
    ASSERT_NE(mainBucket, 0);
    ASSERT_EQ(ea.body.canonicalEquivalenceClassesMap.runLen(mainBucket), 0);
    // The branch holds the class: both members name its representative.
    ASSERT_EQ(canonical(other, branch), representative);
    ASSERT_EQ(canonical(representative, branch), representative);
    // A name in no class and a name never minted stand.
    ASSERT_EQ(canonical("idx", branch), std::string("idx"));
    ASSERT_EQ(canonical("never_minted_name", branch), std::string("never_minted_name"));
}




namespace {
    // The block of two `_if_` scopes under a negated contradiction scope: the
    // rule's premises at main, `(in[idx,1])` and the equality
    // `(=[idx,a_idx])` at the first `_if_` scope, `(in2[<witness>,item,10])`
    // at the second. Returns the contradiction scope's name and the
    // representative of {idx, a_idx} at the first `_if_` scope.
    void setUpIfScopesWithAlias(gl::tests::ProverFixture& ea, const std::string& secondWitness,
                                std::string& contradictionName, std::string& representativeAtIfA) {
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId contradiction = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("contradiction_!(goal[x])"));
        const gl::NameId ifA = ea.body.nameMap.encodePush(contradiction, sp("if_a"));
        const gl::NameId ifB = ea.body.nameMap.encodePush(contradiction, sp("if_b"));
        contradictionName = ea.body.nameMap.decode(contradiction);
        for (const char* fact : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(sequence[1,4,2,9,10])",
                "(fold[1,3,4,5,10,2,9,11])" }) {
            depositFact(ea, fact, sp("main"));
        }
        const std::string ifAName = ea.body.nameMap.decode(ifA);
        depositFact(ea, "(in[idx,1])", gl::StrSpan(ifAName));
        depositFact(ea, "(=[idx,a_idx])", gl::StrSpan(ifAName));
        depositFact(ea, "(in2[" + secondWitness + ",item,10])", gl::StrSpan(ea.body.nameMap.decode(ifB)));
        install(ea, kF8Rule);
        ea.canonicalizer.initializeCanonicalScope(ea.body, ifA);
        representativeAtIfA = ea.canonicalTemplates.canonicalArgumentAtScope(ea.body, sp("idx"), ifA).toStdString();
    }
}





TEST(goal_demand, prepare_witnessed_atomic_existences_dedups_shared_query_and_dead_tail) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[w_k,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[div_cand,w_k,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,13])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[h_a,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[h_b,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[h_c,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[h_d,10,13,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Two qualifying rules sharing `(preorder, openArgIdx=2, fixed={1,5,10}, main)` plus a
    // premise-only dead variable (`9` on `in3[9,10,11,5]`) matching multiple rows at main.
    const std::string r1 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,11,12])))))";
    const std::string r2 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,12,11])))))";
    install(ea, r1);
    install(ea, r2);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 1);
    ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(preorder[1,5,div_cand,10])"), sp("main")));
}

TEST(goal_demand, prepare_witnessed_atomic_existences_orders_ex_patterns_by_fixed_and_equiv_child_scope) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childScope = ea.body.nameMap.encodePush(mainId, sp("_ordis_branch0"));
    const gl::NameId noEqScope = ea.body.nameMap.encodePush(mainId, sp("_ordis_branch1"));
    const std::string childName = ea.body.nameMap.decode(childScope);
    const std::string noEqName = ea.body.nameMap.decode(noEqScope);

    // Give `in` strictly fewer rows (1) than `in3` (5) so fixedCount/bindsOpenArg ordering
    // places `in3[open,w,fixed,*]` ahead of `in[w,N]`.
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[w_only,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[d1,w_x,14,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[d2,w_y,15,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Child scope with equivalence class: `w_only == w_alias` lets `(in3[div_eq,w_alias,10,5])`
    // join `(in[w_only,1])`.
    ea.statementMemory.addExprToMemoryBlock(sp("(=[w_only,w_alias])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[div_eq,w_alias,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);

    // Sibling child scope with no equivalence classes: `w_unmatched != w_only` must NOT match.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[div_miss,w_unmatched,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(noEqName), false);

    const std::string rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,11,12])))))";
    install(ea, rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 1);
    ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(preorder[1,5,div_eq,10])"), gl::StrSpan(childName)));
    ASSERT_FALSE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(preorder[1,5,div_miss,10])"), gl::StrSpan(noEqName)));
}

TEST(goal_demand, prepare_witnessed_atomic_existences_does_not_open_hypo_scope_in_hash_engine) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.parameters.inference_engine = gl::InferenceEngine::hash;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[w_k,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[div_open,w_k,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    const std::string rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,11,12])))))";
    install(ea, rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 1);
    for (int32_t id = 1; id <= ea.body.nameMap.nameCount(); ++id) {
        const gl::StrSpan nm = ea.body.nameMap.decodeView(id);
        ASSERT_FALSE(gl::containsSpan(nm, sp("_hypo_")));
    }
}

TEST(goal_demand, prepare_witnessed_atomic_existences_slot_index_matches_large_table_with_equiv_class) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childScope = ea.body.nameMap.encodePush(mainId, sp("_ordis_branch0"));
    const std::string childName = ea.body.nameMap.decode(childScope);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[w_key,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Seed 24 distractor in3 and coprime rows so table slices exceed the > 16 index threshold.
    for (int i = 0; i < 24; ++i) {
        const std::string d = "d_" + std::to_string(i);
        const std::string w = "w_" + std::to_string(i);
        const std::string r = "r_" + std::to_string(i);
        const std::string q = "q_" + std::to_string(i);
        const std::string in3Row = "(in3[" + d + "," + w + "," + r + ",5])";
        const std::string copRow = "(coprime[1,2,3,5," + r + "," + q + "])";
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(in3Row), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(copRow), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    }

    // Target match relies on child-scope equivalence `w_key == w_alias` through the coarse union-find index.
    ea.statementMemory.addExprToMemoryBlock(sp("(=[w_key,w_alias])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[div_hit,w_alias,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);

    const std::string rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,11,12])))))";
    install(ea, rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 1);
    ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
        ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
        sp("(preorder[1,5,div_hit,10])"), gl::StrSpan(childName)));
}

TEST(goal_demand, prepare_witnessed_atomic_existences_slot_index_zero_match_early_returns) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[w_missing,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(coprime[1,2,3,5,10,11])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Seed 24 distractor in3 and coprime rows so slot indexing activates (hi - lo > 16),
    // with zero rows matching `w_missing` (`sCount == 0` early return).
    for (int i = 0; i < 24; ++i) {
        const std::string d = "d_" + std::to_string(i);
        const std::string w = "w_" + std::to_string(i);
        const std::string r = "r_" + std::to_string(i);
        const std::string q = "q_" + std::to_string(i);
        const std::string in3Row = "(in3[" + d + "," + w + "," + r + ",5])";
        const std::string copRow = "(coprime[1,2,3,5," + r + "," + q + "])";
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(in3Row), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(copRow), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    }

    const std::string rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,10,11])"
        "(>[12](preorder[1,5,12,10])(coprime[1,2,3,5,11,12])))))";
    install(ea, rule);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);

    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
}

TEST(goal_demand, goal_open_operand_op_slot_qualifies_matrix) {
    gl::tests::ProverFixture ea("Peano");
    int32_t fixedPos = -1;
    int32_t opSlot = -1;

    // Positive case (fixedInputPos == 0): 9 * Y = V, where V + 6 = U.
    {
        const gl::StrSpan p[] = {
            sp("(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])"),
            sp("(in[Y,u_1])"),
            sp("(in3[u_9,Y,V,u_5])"),
            sp("(in3[V,u_6,U,u_4])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(p, 4, 2, fixedPos, opSlot));
        ASSERT_EQ(fixedPos, 0);
        ASSERT_EQ(opSlot, 3);
        // Second premise (V + 6 = U) has BOTH inputs non-u_-fixed: rejected.
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(p, 4, 3, fixedPos, opSlot));
        // Anchor and typing are rejected.
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(p, 4, 0, fixedPos, opSlot));
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(p, 4, 1, fixedPos, opSlot));
    }

    // Positive case (fixedInputPos == 1): M * u_9 = V, where V + 6 = U.
    {
        const gl::StrSpan p[] = {
            sp("(in3[M,u_9,V,u_5])"),
            sp("(in3[V,u_6,U,u_4])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(p, 2, 0, fixedPos, opSlot));
        ASSERT_EQ(fixedPos, 1);
        ASSERT_EQ(opSlot, 3);
    }

    // Negative: output u_-fixed, both inputs u_-fixed, both inputs open, open input shared,
    // output not shared outside typing, negated atom, compound operator.
    {
        const gl::StrSpan fixedOut[] = { sp("(in3[u_a,k,u_b,u_4])"), sp("(in3[k,u_6,U,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(fixedOut, 2, 0, fixedPos, opSlot));

        const gl::StrSpan bothFixed[] = { sp("(in3[u_9,u_10,V,u_5])"), sp("(in3[V,u_6,U,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(bothFixed, 2, 0, fixedPos, opSlot));

        const gl::StrSpan bothOpen[] = { sp("(in3[X,Y,V,u_5])"), sp("(in3[V,u_6,U,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(bothOpen, 2, 0, fixedPos, opSlot));

        const gl::StrSpan sharedOpenInput[] = { sp("(in3[u_9,Y,V,u_5])"), sp("(in3[Y,V,U,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(sharedOpenInput, 2, 0, fixedPos, opSlot));

        const gl::StrSpan unsharedOutput[] = { sp("(in3[u_9,Y,V,u_5])"), sp("(in[V,u_1])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(unsharedOutput, 2, 0, fixedPos, opSlot));

        const gl::StrSpan negated[] = { sp("!(in3[u_9,Y,V,u_5])"), sp("(in3[V,u_6,U,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalOpenOperandOpSlotQualifies(negated, 2, 0, fixedPos, opSlot));
    }

    // Compound configured operator must be rejected.
    gl::tests::ProverFixture fta("FTA");
    const gl::StrSpan compound[] = { sp("(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])") };
    ASSERT_FALSE(fta.admissionPolicy.goalOpenOperandOpSlotQualifies(compound, 1, 0, fixedPos, opSlot));
}

TEST(goal_demand, demand_goal_decomposed_operands_files_demand_and_respects_filters) {
    const auto installGoalRule = [](gl::tests::ProverFixture& ea, const std::string& impl,
                                    const std::string& goalText, gl::StrSpan scope = sp("main")) {
        install(ea, impl, scope);
        const gl::RuleOwner owner = gl::packRuleOwner(
            ea.body.ruleInterner.encode(gl::StrSpan(impl)), ea.body.nameMap.encode(scope));
        ea.body.lbMemory.integrationRuleGoals.insert(owner, ea.body.valueInterner.encode(gl::StrSpan(goalText)));
    };
    const auto hasDemand = [](gl::tests::ProverFixture& ea, const char* templ, const char* scope = "main") {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        const gl::NameId vid = ea.body.nameMap.lookup(sp(scope));
        return tid != 0 && vid != 0
            && ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, vid)) != 0;
    };

    const std::string goalRule =
        "(>[](in3[u_9,Y,V,u_5])(>[](in3[V,u_6,U,u_4])(in[u_9,u_1])))";

    // 1. Happy path: 8 + 7 = 9 and 7 * y = v produce (in3[9,y,marker,5]); idempotent on re-run.
    {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[8,7,9,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,force_lev_4_12,v,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        installGoalRule(ea, goalRule, "(in[9,1])");

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemand(ea, "(in3[9,force_lev_4_12,marker,5])"));

        // Second call with no new changes must not spin.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 2. Degenerate decompositions (0 + 9 = 9, 1 * 9 = 9), degenerate usages (0 * y = 0, 1 * y = y),
    //    and a standalone fact without a distinct r2 (no self-pairing r1 == r2) all skip.
    {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[1,9,9,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[8,7,9,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,force_lev_4_12,force_lev_4_12,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        installGoalRule(ea, goalRule, "(in[9,1])");

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_FALSE(hasDemand(ea, "(in3[9,force_lev_4_12,marker,5])"));
        ASSERT_FALSE(hasDemand(ea, "(in3[9,1,marker,5])"));
        ASSERT_FALSE(hasDemand(ea, "(in3[9,7,marker,5])"));
        ASSERT_FALSE(hasDemand(ea, "(in3[9,8,marker,5])"));
    }

    // 3. Algebra/Test y, already-known target, already-proved goal, closed/restricted scopes, and flags skip.
    {
        gl::tests::ProverFixture ea("Peano");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const int lv[1] = { 0 };
        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const gl::NameId sRestricted = ea.body.nameMap.encodePush(mainId, sp("is_useful"));
        const gl::NameId sWipe = ea.body.nameMap.encodePush(mainId, sp("s_wipe"));
        ea.body.pendingWipeScopes.mint(sWipe);

        ea.statementMemory.addExprToMemoryBlock(sp("(in3[8,7,9,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        // Algebra witness & Test witness at main -> skipped.
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,it_0_lev_1_1,v1,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,test_level_1_1,v2,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        // Already known (in3[9,y_known,V,5]) -> skipped.
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_known,v3,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,y_known,V_known,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        for (gl::NameId sc : { sRestricted, sWipe }) {
            const std::string scName = ea.body.nameMap.decode(sc);
            ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_bad,v_bad,5])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(scName), false);
        }
        installGoalRule(ea, goalRule, "(in[9,1])");

        ea.parameters.ban_disintegration = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.ban_disintegration = false;

        ea.parameters.compressor_mode = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.compressor_mode = false;

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // If a valid candidate is present alongside an already-proved goal, the goal check skips it.
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_ok,v_ok,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[9,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }
}

TEST(goal_demand, demand_goal_decomposed_operands_sorts_deterministically_and_dedups_commutative) {
    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ASSERT_TRUE(ea.admissionMemory.isDeclaredCommutativeOperation(ea.body, sp("5")));
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId scopeZ = ea.body.nameMap.encodePush(mainId, sp("z_scope"));
    const gl::NameId scopeA = ea.body.nameMap.encodePush(mainId, sp("a_scope"));
    ASSERT_LT(scopeZ, scopeA);
    const std::string nameZ = ea.body.nameMap.decode(scopeZ);
    const std::string nameA = ea.body.nameMap.decode(scopeA);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    // 5 is declared commutative in FTA anchor: 8 + 7 = 9 via equivalence (= [c9, 9]).
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[8,7,9,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(=[9,alias9])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameA), false);
    // In scopeZ: 7 * y_z = v_z -> expects (in3[9,y_z,marker,5]).
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_z,v_z,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameZ), false);
    // In scopeA: 7 * y_a = v_a -> expects (in3[9,y_a,marker,5]) filed BEFORE scopeZ in decoded lex order.
    // Also y_comm has commuted twin (y_comm * 9 = v_comm) already known in scopeA -> skipped.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_a,v_a,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameA), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,y_comm,v_comm_src,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameA), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[y_comm,alias9,v_comm_dst,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(nameA), false);

    const std::string goalRule =
        "(>[](in3[u_9,Y,V,u_5])(>[](in3[V,u_6,U,u_4])(bez1[u_9,u_10])))";
    install(ea, goalRule, sp("main"));
    const gl::RuleOwner owner = gl::packRuleOwner(
        ea.body.ruleInterner.encode(gl::StrSpan(goalRule)), gl::NameMap::MAIN_ID);
    ea.body.lbMemory.integrationRuleGoals.insert(owner, ea.body.valueInterner.encode(sp("(bez1[9,10])")));

    const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);

    // Exactly two keys added: scopeA before scopeZ (I-84, despite scopeZ < scopeA NameId).
    ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore + 2);
    const gl::StatementKey firstKey = gl::Codec<gl::StatementKey>::decode(
        ea.body.overallHashMemory.admissionMap.keyAt(admBefore + 1));
    const gl::StatementKey secondKey = gl::Codec<gl::StatementKey>::decode(
        ea.body.overallHashMemory.admissionMap.keyAt(admBefore + 2));
    ASSERT_EQ(ea.body.nameMap.decode(firstKey.validity), nameA);
    ASSERT_EQ(ea.body.templateInterner.decodeView(firstKey.orig).toStdString(), "(in3[9,y_a,marker,5])");
    ASSERT_EQ(ea.body.nameMap.decode(secondKey.validity), nameZ);
    ASSERT_EQ(ea.body.templateInterner.decodeView(secondKey.orig).toStdString(), "(in3[9,y_z,marker,5])");
}

TEST(goal_demand, goal_functional_link_slot_qualifies_matrix) {
    gl::tests::ProverFixture ea("Peano");
    int32_t varInputPos = -1;
    int32_t opSlot = -1;
    bool isReverse = false;

    // Positive forward (varInputPos == 0, isReverse == false): P + u_6 = Q.
    {
        const gl::StrSpan p[] = {
            sp("(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])"),
            sp("(in3[u_9,U,P,u_5])"),
            sp("(in3[P,u_6,Q,u_4])"),
            sp("(in3[u_10,V,Q,u_5])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            p, 4, 2, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, 0);
        ASSERT_EQ(opSlot, 3);
        ASSERT_FALSE(isReverse);
    }

    // Positive forward (varInputPos == 1, isReverse == false): u_6 + P = Q.
    {
        const gl::StrSpan p[] = {
            sp("(in3[u_6,P,Q,u_4])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            p, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, 1);
        ASSERT_EQ(opSlot, 3);
        ASSERT_FALSE(isReverse);
    }

    // Positive reverse (varInputPos == 0, isReverse == true): Q + u_6 = P.
    {
        const gl::StrSpan p[] = {
            sp("(in3[Q,u_6,P,u_4])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            p, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, 0);
        ASSERT_EQ(opSlot, 3);
        ASSERT_TRUE(isReverse);
    }

    // Positive reverse (varInputPos == 1, isReverse == true): u_6 + Q = P.
    {
        const gl::StrSpan p[] = {
            sp("(in3[u_6,Q,P,u_4])")
        };
        ASSERT_TRUE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            p, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, 1);
        ASSERT_EQ(opSlot, 3);
        ASSERT_TRUE(isReverse);
    }

    // Negative: non-u_ op (forward & reverse), both inputs u_, wrong output var,
    // same var, non-operator, compound operator.
    {
        const gl::StrSpan nonUOp[] = { sp("(in3[P,u_6,Q,4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            nonUOp, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, -1);
        ASSERT_EQ(opSlot, -1);
        ASSERT_FALSE(isReverse);

        const gl::StrSpan nonUOpRev[] = { sp("(in3[Q,u_6,P,4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            nonUOpRev, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
        ASSERT_EQ(varInputPos, -1);
        ASSERT_EQ(opSlot, -1);
        ASSERT_FALSE(isReverse);

        const gl::StrSpan bothU[] = { sp("(in3[u_6,u_7,Q,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            bothU, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));

        const gl::StrSpan wrongOut[] = { sp("(in3[P,u_6,R,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            wrongOut, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));

        const gl::StrSpan sameVar[] = { sp("(in3[P,u_6,P,u_4])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            sameVar, 1, 0, sp("P"), sp("P"), varInputPos, opSlot, isReverse));

        const gl::StrSpan nonOp[] = { sp("(in[P,u_1])") };
        ASSERT_FALSE(ea.admissionPolicy.goalFunctionalLinkSlotQualifies(
            nonOp, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));

        gl::tests::ProverFixture fta("FTA");
        const gl::StrSpan compound[] = { sp("(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])") };
        ASSERT_FALSE(fta.admissionPolicy.goalFunctionalLinkSlotQualifies(
            compound, 1, 0, sp("P"), sp("Q"), varInputPos, opSlot, isReverse));
    }
}

TEST(goal_demand, demand_goal_decomposed_operands_files_recursion_status_and_functional_chain) {
    const auto installGoalRule = [](gl::tests::ProverFixture& ea, const std::string& impl,
                                    const std::string& goalText) {
        install(ea, impl, sp("main"));
        const gl::RuleOwner owner = gl::packRuleOwner(
            ea.body.ruleInterner.encode(gl::StrSpan(impl)), gl::NameMap::MAIN_ID);
        ea.body.lbMemory.integrationRuleGoals.insert(owner, ea.body.valueInterner.encode(gl::StrSpan(goalText)));
    };
    const auto hasDemandWithRecStatus = [](gl::tests::ProverFixture& ea, const char* templ, bool& recOut) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        const gl::NameId vid = ea.body.nameMap.lookup(sp("main"));
        if (tid == 0 || vid == 0) return false;
        const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, vid));
        if (runId == 0) return false;
        int32_t blobLen = 0;
        gl::ScratchArena& gArena = gl::workerGenScratch();
        gl::ScratchScope gFrame(gArena);
        const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
        gl::AdmissionValueBlobView view(blob, blobLen);
        recOut = view.hasRecursionStatus();
        return true;
    };

    const std::string goalRule =
        "(>[](in3[u_9,U,P,u_5])(>[](in3[P,u_6,Q,u_4])(>[](in3[u_10,V,Q,u_5])(bez1[u_9,u_10]))))";

    // Pass 1 files (in3[9,force_lev_4_12,marker,5]) with hasRecursionStatus() == true,
    // Pass 2 files (in3[P,6,marker,4]) with hasRecursionStatus() == true when P is pure
    // and P's generation clears maxIt + 1 <= maxIterationNumberVariable, and skips deeper
    // pure witnesses at the minted-generation boundary.
    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[8,7,9,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[7,force_lev_4_12,v,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    // Impure it_0_ witness (not in productsOfRecursionIds) -> Pass 2 skips.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,y_seed,it_0_lev_1_1,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    // Pure witness in productsOfRecursionIds -> Pass 2 fires (in3[it_0_lev_1_2,6,marker,4]) with recStatus == true.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,y_pure,it_0_lev_1_2,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.overallHashMemory.productsOfRecursionIds.mint(ea.body.nameMap.encode(sp("it_0_lev_1_2")));
    // Pure witness already at maxIterationNumberVariable (1 + 1 = 2 > 1) -> Pass 2 skips dead it_2_ demand.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,y_deep,it_1_lev_1_3,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.overallHashMemory.productsOfRecursionIds.mint(ea.body.nameMap.encode(sp("it_1_lev_1_3")));
    installGoalRule(ea, goalRule, "(bez1[9,10])");

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);

    bool recStatus = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[9,force_lev_4_12,marker,5])", recStatus));
    ASSERT_TRUE(recStatus);

    bool impureDummy = false;
    ASSERT_FALSE(hasDemandWithRecStatus(ea, "(in3[it_0_lev_1_1,6,marker,4])", impureDummy));

    bool pureRecStatus = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[it_0_lev_1_2,6,marker,4])", pureRecStatus));
    ASSERT_TRUE(pureRecStatus);

    bool deepDummy = false;
    ASSERT_FALSE(hasDemandWithRecStatus(ea, "(in3[it_1_lev_1_3,6,marker,4])", deepDummy));
}

TEST(goal_demand, demand_goal_decomposed_operands_factors_associative_and_distributive_targets) {
    const auto hasDemandWithRecStatus = [](gl::tests::ProverFixture& ea, const char* templ, bool& recOut) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        const gl::NameId vid = ea.body.nameMap.lookup(sp("main"));
        if (tid == 0 || vid == 0) return false;
        const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, vid));
        if (runId == 0) return false;
        int32_t blobLen = 0;
        gl::ScratchArena& gArena = gl::workerGenScratch();
        gl::ScratchScope gFrame(gArena);
        const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
        gl::AdmissionValueBlobView view(blob, blobLen);
        recOut = view.hasRecursionStatus();
        return true;
    };

    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    const std::string goalRule =
        "(>[](in3[u_10,V,Q,u_5])(>[](in3[u_9,U,P,u_5])(>[](in3[P,u_6,Q,u_4])(bez1[u_9,u_10]))))";
    install(ea, goalRule, sp("main"));
    const gl::RuleOwner owner = gl::packRuleOwner(
        ea.body.ruleInterner.encode(gl::StrSpan(goalRule)), gl::NameMap::MAIN_ID);
    ea.body.lbMemory.integrationRuleGoals.insert(owner, ea.body.valueInterner.encode(sp("(bez1[9,10])")));

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,force_lev_4_12,P,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[P,6,Q,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[Q10Y,X,Q,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[q_b,force_lev_4_12,Q10Y,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[q,10,q_b,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,force_lev_4_11,X,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.overallHashMemory.productsOfRecursionIds.mint(ea.body.nameMap.encode(sp("P")));

    // Pass 3a (associative factoring): demands canonical sorted (in3[force_lev_4_12,q,marker,5])
    // with hasRecursionStatus() == true.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    bool pass3aRec = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[force_lev_4_12,q,marker,5])", pass3aRec));
    ASSERT_TRUE(pass3aRec);

    // Once Associativity provides Q10Y = 10 * k, Pass 3b (distributive factoring)
    // demands canonical sorted (in3[force_lev_4_11,k,marker,4]) with hasRecursionStatus() == true.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,k,Q10Y,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    bool pass3bRec = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[force_lev_4_11,k,marker,4])", pass3bRec));
    ASSERT_TRUE(pass3bRec);

    // Once Q = 10 * m is known, Pass 3 stops demanding factoring for Q.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,m,Q,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, file_two_input_op_demand_and_commutative_lookup) {
    // Without anchorContext, isDeclaredCommutativeOperation returns false.
    {
        gl::tests::ProverFixture noAnchor("Peano");
        ASSERT_FALSE(noAnchor.admissionMemory.isDeclaredCommutativeOperation(noAnchor.body, sp("5")));
        ASSERT_FALSE(noAnchor.admissionMemory.isDeclaredCommutativeOperation(noAnchor.body, sp("4")));
    }

    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;

    // AnchorFTA declares "+" ("4") and "*" ("5") commutative, not "6".
    ASSERT_TRUE(ea.admissionMemory.isDeclaredCommutativeOperation(ea.body, sp("4")));
    ASSERT_TRUE(ea.admissionMemory.isDeclaredCommutativeOperation(ea.body, sp("5")));
    ASSERT_FALSE(ea.admissionMemory.isDeclaredCommutativeOperation(ea.body, sp("6")));

    // First filing creates (in3[9,y,marker,5]) with hasRecursionStatus() == true; repeat returns false.
    ASSERT_TRUE(ea.admissionMemory.fileTwoInputOpDemand(
        ea.body, sp("in3"), sp("9"), sp("y"), sp("5"), sp("main"), /*recursionStatus=*/true));
    const int32_t tid = ea.body.templateInterner.lookup(sp("(in3[9,y,marker,5])"));
    const gl::NameId mainId = ea.body.nameMap.lookup(sp("main"));
    ASSERT_NE(tid, 0);
    const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, mainId));
    ASSERT_NE(runId, 0);
    int32_t blobLen = 0;
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchScope gFrame(gArena);
    const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
    ASSERT_TRUE(gl::AdmissionValueBlobView(blob, blobLen).hasRecursionStatus());

    ASSERT_FALSE(ea.admissionMemory.fileTwoInputOpDemand(
        ea.body, sp("in3"), sp("9"), sp("y"), sp("5"), sp("main"), /*recursionStatus=*/true));

    // When a matching algebra source is parked in rejectedMap under (in3[9,z,marker,5]),
    // fileTwoInputOpDemand files the demand and wakes/enqueues the source via revisitRejected2.
    const int lv[1] = { 0 };
    ea.rejectedSources.updateRejectedMap(
        sp("(in3[9,z,marker,5])"), sp("(existence1[1,9,z,5])"), 0, 1,
        lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    const int32_t mailBefore = ea.body.sameIterationInternalMail.statements_.count();
    const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
    ASSERT_TRUE(ea.admissionMemory.fileTwoInputOpDemand(
        ea.body, sp("in3"), sp("9"), sp("z"), sp("5"), sp("main"), /*recursionStatus=*/true));
    ASSERT_LT(admBefore, ea.body.overallHashMemory.admissionMap.count());
    ASSERT_LT(mailBefore, ea.body.sameIterationInternalMail.statements_.count());
}

TEST(goal_demand, demand_goal_decomposed_operands_reverse_link_factors_known_predecessor) {
    const auto hasDemandWithRecStatus = [](gl::tests::ProverFixture& ea, const char* templ, bool& recOut) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        const gl::NameId vid = ea.body.nameMap.lookup(sp("main"));
        if (tid == 0 || vid == 0) return false;
        const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, vid));
        if (runId == 0) return false;
        int32_t blobLen = 0;
        gl::ScratchArena& gArena = gl::workerGenScratch();
        gl::ScratchScope gFrame(gArena);
        const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
        gl::AdmissionValueBlobView view(blob, blobLen);
        recOut = view.hasRecursionStatus();
        return true;
    };

    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    // Reverse functional link (Q + 1 = P) as in bezEq Disjunct A.
    const std::string goalRule =
        "(>[](in3[u_9,U,P,u_5])(>[](in3[u_10,V,Q,u_5])(>[](in3[Q,u_6,P,u_4])(bez1[u_9,u_10]))))";
    install(ea, goalRule, sp("main"));
    const gl::RuleOwner owner = gl::packRuleOwner(
        ea.body.ruleInterner.encode(gl::StrSpan(goalRule)), gl::NameMap::MAIN_ID);
    ea.body.lbMemory.integrationRuleGoals.insert(owner, ea.body.valueInterner.encode(sp("(bez1[9,10])")));

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,force_lev_4_12,P,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.overallHashMemory.productsOfRecursionIds.mint(ea.body.nameMap.encode(sp("P")));

    // Without any visible Q + 1 = P witness, a reverse link must not mint speculative inverse demands.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    // Add commuted witness (6 + Q = P under commutative +) plus Q10Y + X = Q, q_b * y = Q10Y,
    // q * 10 = q_b, and 10 * x = X -> Pass 3a extracts Q and demands q * y with recursionStatus == true.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[6,Q,P,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[Q10Y,X,Q,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[q_b,force_lev_4_12,Q10Y,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[q,10,q_b,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,force_lev_4_11,X,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    bool pass3aRec = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[force_lev_4_12,q,marker,5])", pass3aRec));
    ASSERT_TRUE(pass3aRec);

    // Once Associativity gives Q10Y = 10 * k, Pass 3b demands k + x with recursionStatus == true.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,k,Q10Y,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    bool pass3bRec = false;
    ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[force_lev_4_11,k,marker,4])", pass3bRec));
    ASSERT_TRUE(pass3bRec);

    // Once Q = 10 * m is known, Pass 3 reaches quiescence.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,m,Q,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, goal_bridge_operator_slot_qualifies_matrix) {
    gl::tests::ProverFixture ea("FTA");
    const std::string anchor = "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
    const auto check = [&](const std::vector<std::string>& prems, int32_t slot,
            int32_t& openA, int32_t& openB, int32_t& opSlot) {
        std::vector<gl::StrSpan> spans;
        spans.reserve(prems.size());
        for (const std::string& p : prems) spans.push_back(gl::StrSpan(p));
        return ea.admissionPolicy.goalBridgeOperatorSlotQualifies(
            spans.data(), static_cast<int32_t>(spans.size()), slot, openA, openB, opSlot);
    };

    int32_t openA = -1, openB = -1, opSlot = -1;
    // Qualifying C8-shaped bridge: in1 fixed (u_11), in0=10 and out=12 open.
    ASSERT_TRUE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, openA, openB, opSlot));
    ASSERT_EQ(openA, 0);
    ASSERT_EQ(openB, 2);
    ASSERT_EQ(opSlot, 3);

    // Qualifying out-fixed bridge: out fixed (u_12), in0=10 and in1=11 open.
    ASSERT_TRUE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,11,u_12,u_4])", "(preorder[u_1,u_5,u_9,11])" },
        2, openA, openB, opSlot));
    ASSERT_EQ(openA, 0);
    ASSERT_EQ(openB, 1);
    ASSERT_EQ(opSlot, 3);

    // Rejections: 2 fixed value slots, 0 fixed value slots, repeated open var, extra unbound var.
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,u_12,u_4])" },
        2, openA, openB, opSlot));
    ASSERT_EQ(openA, -1);
    ASSERT_EQ(openB, -1);
    ASSERT_EQ(opSlot, -1);

    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, openA, openB, opSlot));
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,10,u_4])" },
        2, openA, openB, opSlot));
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(in3[12,13,u_12,u_5])" },
        2, openA, openB, opSlot));

    // Rejections: non-bridge premise coupling both open variables, typing-only side, negated premise, non-operator.
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,10,12])" },
        2, openA, openB, opSlot));
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(in[12,u_1])" },
        2, openA, openB, opSlot));
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "!(preorder[u_1,u_5,u_9,12])" },
        2, openA, openB, opSlot));
    ASSERT_FALSE(check({ anchor, "(preorder[u_1,u_5,u_9,10])", "(preorder[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, openA, openB, opSlot));
}

TEST(goal_demand, file_two_input_op_slot_demand_input_commutes_and_output_stays_single) {
    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::tests::ProverFixture ea("FTA");
    ea.body.anchorContext = &anchorBlock;
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;

    // Output-slot demand under commutative "+" stays single (D-681): no twin filed.
    const gl::StrSpan outArgs[4] = { sp("a"), sp("b"), sp("marker"), sp("4") };
    ASSERT_TRUE(ea.admissionMemory.fileTwoInputOpSlotDemand(
        ea.body, sp("in3"), outArgs, /*markedSlot=*/2, sp("main"), /*recursionStatus=*/false));
    const gl::NameId mainId = ea.body.nameMap.lookup(sp("main"));
    ASSERT_NE(ea.body.templateInterner.lookup(sp("(in3[a,b,marker,4])")), 0);
    ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[b,a,marker,4])")), 0);
    ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(
        gl::packStatementKey(ea.body.templateInterner.lookup(sp("(in3[a,b,marker,4])")), mainId)), 0);

    // Non-commutative op ("6") input-slot demand stays single too.
    const gl::StrSpan ncArgs[4] = { sp("marker"), sp("11"), sp("d0"), sp("6") };
    ASSERT_TRUE(ea.admissionMemory.fileTwoInputOpSlotDemand(
        ea.body, sp("in3"), ncArgs, /*markedSlot=*/0, sp("main"), /*recursionStatus=*/false));
    ASSERT_NE(ea.body.templateInterner.lookup(sp("(in3[marker,11,d0,6])")), 0);
    ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[11,marker,d0,6])")), 0);

    // Commutative op ("4") input-slot demand files both (marker,c,d,+) and (c,marker,d,+),
    // waking a parked existence filed under the commuted twin (c,marker,d,+).
    const int lv[1] = { 0 };
    ea.rejectedSources.updateRejectedMap(
        sp("(in3[11,marker,d1,4])"), sp("(existence1[1,11,d1,4])"), 0, 1,
        lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    const int32_t mailBefore = ea.body.sameIterationInternalMail.statements_.count();
    const gl::StrSpan commArgs[4] = { sp("marker"), sp("11"), sp("d1"), sp("4") };
    ASSERT_TRUE(ea.admissionMemory.fileTwoInputOpSlotDemand(
        ea.body, sp("in3"), commArgs, /*markedSlot=*/0, sp("main"), /*recursionStatus=*/false));
    ASSERT_NE(ea.body.templateInterner.lookup(sp("(in3[marker,11,d1,4])")), 0);
    ASSERT_NE(ea.body.templateInterner.lookup(sp("(in3[11,marker,d1,4])")), 0);
    ASSERT_LT(mailBefore, ea.body.sameIterationInternalMail.statements_.count());

    // A repeat filing when the demand is already present must not replay parked sources again.
    const int32_t mailAfterFirst = ea.body.sameIterationInternalMail.statements_.count();
    ASSERT_FALSE(ea.admissionMemory.fileTwoInputOpSlotDemand(
        ea.body, sp("in3"), commArgs, /*markedSlot=*/0, sp("main"), /*recursionStatus=*/false));
    ASSERT_EQ(mailAfterFirst, ea.body.sameIterationInternalMail.statements_.count());
}

TEST(goal_demand, goal_bridge_is_closure_law_matrix) {
    gl::tests::ProverFixture ea("FTA");
    const std::string anchor = "(AnchorFTA[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
    const auto check = [&](const std::string& goalCore, const std::vector<std::string>& goalArgs,
            const std::vector<std::string>& prems, int32_t slot, int32_t openA, int32_t openB) {
        std::vector<gl::StrSpan> gSpans;
        gSpans.reserve(goalArgs.size());
        for (const std::string& a : goalArgs) gSpans.push_back(gl::StrSpan(a));
        std::vector<gl::StrSpan> pSpans;
        pSpans.reserve(prems.size());
        for (const std::string& p : prems) pSpans.push_back(gl::StrSpan(p));
        return ea.admissionPolicy.goalBridgeIsClosureLaw(
            gl::StrSpan(goalCore), gSpans.data(), static_cast<int32_t>(gSpans.size()),
            pSpans.data(), static_cast<int32_t>(pSpans.size()), slot, openA, openB);
    };

    const std::vector<std::string> c8Goal = { "1", "5", "9", "11" };
    // Positive: C8 with fixed in1, fixed in0, and optional typing atoms.
    ASSERT_TRUE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, 0, 2));
    ASSERT_TRUE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[u_11,10,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, 1, 2));
    ASSERT_TRUE(check("preorder", c8Goal,
        { anchor, "(in[10,u_1])", "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(in[12,u_1])", "(preorder[u_1,u_5,u_9,12])" },
        3, 0, 2));

    // Negative: Rule 4 shape (preorder + prime -> preorder).
    ASSERT_FALSE(check("preorder", { "1", "4", "7", "9" },
        { anchor, "(preorder[u_1,u_4,10,u_9])", "(in3[u_9,10,11,u_5])", "(prime[u_1,u_4,u_5,u_6,u_7,11])" },
        2, 1, 2));
    // Negative: Rule 3 shape (coprime + preorder -> coprime).
    ASSERT_FALSE(check("coprime", { "1", "2", "3", "5", "12", "9" },
        { anchor, "(coprime[u_1,u_2,u_3,u_5,10,u_12])", "(in3[u_9,10,11,u_4])", "(preorder[u_1,u_5,u_12,11])" },
        2, 1, 2));
    // Negative: mismatched subject slot between varA and varB.
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,10,u_9])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, 0, 2));
    // Negative: extra non-typing fixed premise.
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(prime[u_1,u_4,u_5,u_6,u_7,u_9])", "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        3, 0, 2));
    // Negative: extra non-typing premise in group A.
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,u_9,10])", "(prime[u_1,u_4,u_5,u_6,u_7,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        3, 0, 2));
    // Negative: fixed value slot does not match goalArgs at subject slot.
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,u_9,10])", "(in3[10,u_12,12,u_4])", "(preorder[u_1,u_5,u_9,12])" },
        2, 0, 2));
    // Negative: repeated open variable producing two subject slots.
    ASSERT_FALSE(check("preorder", { "1", "5", "11", "11" },
        { anchor, "(preorder[u_1,u_5,10,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,12,12])" },
        2, 0, 2));
    // Negative: different predicate core and different arity.
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(strictOrder[u_1,u_5,u_9,10])", "(in3[10,u_11,12,u_4])", "(strictOrder[u_1,u_5,u_9,12])" },
        2, 0, 2));
    ASSERT_FALSE(check("preorder", c8Goal,
        { anchor, "(preorder[u_1,u_5,10])", "(in3[10,u_11,12,u_4])", "(preorder[u_1,u_5,12])" },
        2, 0, 2));
}

TEST(goal_demand, demand_goal_bridge_operands_closure_law_and_containment) {
    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    const int lv[1] = { 0 };
    const std::string c8Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](preorder[1,5,9,10])(>[11,12](in3[10,11,12,4])(>[](preorder[1,5,9,12])(preorder[1,5,9,11])))))";
    const auto hasDemandAt = [](gl::tests::ProverFixture& ea, const char* templ, gl::NameId scope) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        if (tid == 0) return false;
        return ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, scope)) != 0;
    };

    // 1. Closure-law bridge (C8) files forward output-slot demand even when rejectedMap is empty,
    //    never files unparked input-slot demands, and becomes a no-op once the output triple is known.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        install(ea, c8Rule, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        ASSERT_TRUE(ea.body.overallHashMemory.rejectedMap.empty());
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemandAt(ea, "(in3[9,11,marker,4])", mainId));
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[marker,11,9,4])")), 0);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,it_0_lev_3_9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[it_0_lev_3_9,11,it_0_lev_3_10,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[it_0_lev_3_9,11,marker,4])")), 0);
    }

    // 2. Closure-law bridge (C8) also wakes a parked input-slot existence inside an OR case.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        install(ea, c8Rule, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        const gl::NameId orScopeId = ea.body.nameMap.encodePush(mainId, sp("ordis_c8_case"));
        const std::string orScopeName = ea.body.nameMap.decode(orScopeId);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,it_0_lev_3_5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(orScopeName), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[11,marker,it_0_lev_3_5,4])"), sp("(existence1[1,11,it_0_lev_3_5,4])"), 1, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(orScopeName));
        const int32_t mailBefore = ea.body.sameIterationInternalMail.statements_.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemandAt(ea, "(in3[marker,11,it_0_lev_3_5,4])", orScopeId));
        ASSERT_TRUE(hasDemandAt(ea, "(in3[11,marker,it_0_lev_3_5,4])", orScopeId));
        ASSERT_TRUE(hasDemandAt(ea, "(in3[it_0_lev_3_5,11,marker,4])", orScopeId));
        ASSERT_TRUE(hasDemandAt(ea, "(in3[9,11,marker,4])", mainId));
        ASSERT_LT(mailBefore, ea.body.sameIterationInternalMail.statements_.count());
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[marker,11,9,4])")), 0);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[11,it_1_lev_3_7,it_0_lev_3_5,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(orScopeName), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 3. Anchored non-closure-law bridge rule (Rule 4 shape) never files forward output-slot
    //    demands, while still waking a parked input-slot existence when present in rejectedMap.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const std::string rule4 =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](preorder[1,4,10,9])(>[](in3[9,10,11,5])(>[](prime[1,4,5,6,7,11])(preorder[1,4,7,9])))))";
        install(ea, rule4, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,it_0_lev_3_5,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(prime[1,4,5,6,7,it_0_lev_3_6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,4,7,9])")), mainId), nullptr, 0);
        ASSERT_TRUE(ea.body.overallHashMemory.rejectedMap.empty());
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[9,it_0_lev_3_5,marker,5])")), 0);
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[9,marker,it_0_lev_3_6,5])")), 0);

        ea.rejectedSources.updateRejectedMap(
            sp("(in3[9,marker,it_0_lev_3_6,5])"), sp("(existence1[1,9,it_0_lev_3_6,5])"), 1, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemandAt(ea, "(in3[9,marker,it_0_lev_3_6,5])", mainId));
        ASSERT_EQ(ea.body.templateInterner.lookup(sp("(in3[9,it_0_lev_3_5,marker,5])")), 0);
    }

    // 4. Block-local anchor-free non-closure rule (induction-hypothesis shape) may file forward
    //    output-slot demands even when rejectedMap is empty, and becomes a no-op once known.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const std::string ihRule =
            "(>[11](in3[u_9,u_rec,11,u_5])"
            "(>[12](strictOrder[u_1,u_4,u_rec,12])(>[](in3[12,u_13,11,u_5])(preorder[u_1,u_4,u_13,u_9]))))";
        install(ea, ihRule, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,rec,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,4,13,9])")), mainId), nullptr, 0);
        ASSERT_TRUE(ea.body.overallHashMemory.rejectedMap.empty());
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemandAt(ea, "(in3[10,13,marker,5])", mainId));
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,13,it_0_lev_4_44,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 5. Guarded positive-product contradiction barrier below goal scope (preserving D-1023
    //    step-head exemption and ordinary OR branches).
    auto runContraCase = [&](const char* childSuffix, bool markAsStepHead, bool expectFiled) {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        install(ea, c8Rule, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp(childSuffix));
        const std::string childScope = ea.body.nameMap.decode(childId);
        if (markAsStepHead) {
            ea.body.stepHeadContradictionScope = childId;
        }
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,it_0_lev_3_5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScope), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_EQ(ea.body.mutatedThisBurst, expectFiled);
        ASSERT_EQ(hasDemandAt(ea, "(in3[it_0_lev_3_5,11,marker,4])", childId), expectFiled);
    };
    runContraCase("contradiction_(coprime[1,2,3,5,10,10])", /*markAsStepHead=*/false, /*expectFiled=*/false);
    runContraCase("ordis_(or16_case)", /*markAsStepHead=*/false, /*expectFiled=*/true);
    runContraCase("contradiction_(coprime[1,2,3,5,10,10])", /*markAsStepHead=*/true, /*expectFiled=*/true);

    // 6. Closure-law bridge (C8) still fires when a descendant equivalence class canonicalizes
    //    a goal argument (raw goal `(preorder[1,5,9,11])` canonicalizes `11 -> 10` at `orScopeId`).
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        install(ea, c8Rule, sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        const gl::NameId orScopeId = ea.body.nameMap.encodePush(mainId, sp("ordis_c8_canon"));
        const std::string orScopeName = ea.body.nameMap.decode(orScopeId);
        ea.body.nameMap.encode(sp("10"));
        ea.body.nameMap.encode(sp("11"));
        putClassAt(ea.body, orScopeId, { "10", "11" });
        ea.canonicalizer.initializeCanonicalScope(ea.body, orScopeId);
        {
            gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
            gl::ScratchScope gFrame(gArena);
            ASSERT_EQ(
                gl::phase3CanonicalIdAt(ea.body, ea.canonicalizer, ea.body.nameMap.lookup(sp("11")), orScopeId, gArena),
                ea.body.nameMap.lookup(sp("10")));
        }
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,it_0_lev_3_5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(orScopeName), false);
        ASSERT_TRUE(ea.body.overallHashMemory.rejectedMap.empty());
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(hasDemandAt(ea, "(in3[it_0_lev_3_5,10,marker,4])", orScopeId));
        ASSERT_FALSE(hasDemandAt(ea, "(in3[it_0_lev_3_5,11,marker,4])", orScopeId));
    }
}

// Phase-3 prefilters in demandGoalBridgeOperands preserve exact results with
// unrelated noise facts and exit early when no bridge-operator rule is visible.
TEST(goal_demand, demand_goal_bridge_operands_noise_prefilter_and_early_exit) {
    gl::Memory anchorBlock;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    const int lv[1] = { 0 };

    // Early exit: no rule contains an arity-4 bridge operator premise (with non-empty rejectedMap).
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](preorder[1,5,9,10])(preorder[1,5,10,9])))", sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[11,marker,it_0_lev_3_5,4])"), sp("(existence1[1,11,it_0_lev_3_5,4])"), 1, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        ea.body.mutatedThisBurst = false;
        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // With unrelated noise rows present, closure-law C8 wakes the parked input-slot demand
    // and files its forward output-slot demand identically.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](preorder[1,5,9,10])(>[11,12](in3[10,11,12,4])(>[](preorder[1,5,9,12])(preorder[1,5,9,11])))))",
            sp("main"));
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,9,it_0_lev_3_5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[50,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[51,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(in[52,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[11,marker,it_0_lev_3_5,4])"), sp("(existence1[1,11,it_0_lev_3_5,4])"), 1, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,9,11])")), mainId), nullptr, 0);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalBridgeOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        const int32_t directTid = ea.body.templateInterner.lookup(sp("(in3[marker,11,it_0_lev_3_5,4])"));
        const int32_t twinTid = ea.body.templateInterner.lookup(sp("(in3[11,marker,it_0_lev_3_5,4])"));
        const int32_t outTid = ea.body.templateInterner.lookup(sp("(in3[9,11,marker,4])"));
        ASSERT_NE(directTid, 0);
        ASSERT_NE(twinTid, 0);
        ASSERT_NE(outTid, 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(directTid, mainId)), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(twinTid, mainId)), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(outTid, mainId)), 0);
    }
}

TEST(goal_demand, demand_goal_decomposed_operands_skips_guarded_positive_contradiction_below_owner) {
    const auto hasDemandAtScopeWithRec = [](gl::tests::ProverFixture& ea, const char* templ,
                                            gl::NameId scopeId, bool& recOut) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        if (tid == 0) return false;
        const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(
            gl::packStatementKey(tid, scopeId));
        if (runId == 0) return false;
        int32_t blobLen = 0;
        gl::ScratchArena& gArena = gl::workerGenScratch();
        gl::ScratchScope gFrame(gArena);
        const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
        recOut = gl::AdmissionValueBlobView(blob, blobLen).hasRecursionStatus();
        return true;
    };

    const std::string goalRule =
        "(>[](in3[u_10,V,Q,u_5])(>[](in3[u_9,U,P,u_5])(>[](in3[P,u_6,Q,u_4])(bez1[u_9,u_10]))))";
    const int lv[1] = { 0 };

    auto runCase = [&](const char* childSuffix, bool markAsStepHead, bool expectFiled) {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        install(ea, goalRule, sp("main"));
        const gl::RuleOwner owner = gl::packRuleOwner(
            ea.body.ruleInterner.encode(gl::StrSpan(goalRule)), gl::NameMap::MAIN_ID);
        ea.body.lbMemory.integrationRuleGoals.insert(
            owner, ea.body.valueInterner.encode(sp("(bez1[9,10])")));

        const gl::NameId childId = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp(childSuffix));
        const std::string childScope = ea.body.nameMap.decode(childId);
        if (markAsStepHead) {
            ea.body.stepHeadContradictionScope = childId;
        }

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,b,9,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScope), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,force_lev_4_1,v,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScope), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,force_lev_4_2,P,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScope), false);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalDecomposedOperands(ea.body);
        ASSERT_EQ(ea.body.mutatedThisBurst, expectFiled);

        bool pass1Rec = false;
        bool pass2Rec = false;
        ASSERT_EQ(hasDemandAtScopeWithRec(ea, "(in3[9,force_lev_4_1,marker,5])", childId, pass1Rec),
            expectFiled);
        ASSERT_EQ(hasDemandAtScopeWithRec(ea, "(in3[P,6,marker,4])", childId, pass2Rec),
            expectFiled);
        if (expectFiled) {
            ASSERT_TRUE(pass1Rec);
            ASSERT_TRUE(pass2Rec);
        }
    };

    // Negative: guarded positive-product contradiction scope strictly below owner main.
    runCase("contradiction_(coprime[1,2,3,5,10,10])", /*markAsStepHead=*/false, /*expectFiled=*/false);
    // Positive control 1: ordinary OR branch strictly below owner main stays eligible.
    runCase("ordis_(or16_case)", /*markAsStepHead=*/false, /*expectFiled=*/true);
    // Positive control 2: step-head contradiction scope exemption (D-1023) stays eligible.
    runCase("contradiction_(coprime[1,2,3,5,10,10])", /*markAsStepHead=*/true, /*expectFiled=*/true);
}

TEST(goal_demand, extract_existence_goal_operator_target_matrix) {
    gl::tests::ProverFixture ea("FTA");
    gl::ExistenceGoalOperatorTarget target;

    // Positive: preorder[1,5,12,9] -> exists p in 1: 12 * p = 9.
    ASSERT_TRUE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(preorder[1,5,12,9])"), target));
    ASSERT_EQ(target.core.toStdString(), std::string("in3"));
    ASSERT_EQ(target.fixedArg.toStdString(), std::string("12"));
    ASSERT_EQ(target.targetOut.toStdString(), std::string("9"));
    ASSERT_EQ(target.op.toStdString(), std::string("5"));
    ASSERT_EQ(target.fixedInputPos, 0);
    ASSERT_EQ(target.in0, 0);
    ASSERT_EQ(target.in1, 1);
    ASSERT_EQ(target.outIdx, 2);
    ASSERT_EQ(target.opIdx, 3);

    // Negative: missing operator, non-typing conjuncts, negated, atomic, or unknown.
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(inSequence[1,12,10])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(existence1[1,12,9,5])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(hasMinimum[1,4,9])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(bez1[1,4,5,6,9,10])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("!(preorder[1,5,12,9])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(in3[12,9,10,5])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(noSuchPredicate[1,5,12,9])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(preorder[1,5,,9])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(preorder[1,5,u_12,9])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), target));
    ASSERT_FALSE(ea.admissionPolicy.extractExistenceGoalOperatorTarget(
        sp("(preorder[1,5,12])"), target));
}

TEST(goal_demand, goal_target_algebra_slot_qualifies_matrix) {
    gl::tests::ProverFixture ea("FTA");
    const auto check = [&](const std::vector<std::string>& prems, const std::string& head,
                           int32_t missSlot, int32_t& hTarget, int32_t& mOp, int32_t& hOp) {
        std::vector<gl::StrSpan> spans;
        spans.reserve(prems.size());
        for (const std::string& p : prems) spans.push_back(gl::StrSpan(p));
        return ea.admissionPolicy.goalTargetAlgebraSlotQualifies(
            spans.data(), static_cast<int32_t>(spans.size()), gl::StrSpan(head),
            missSlot, hTarget, mOp, hOp);
    };

    int32_t hTarget = -1, mOp = -1, hOp = -1;
    // Peano Row 8: distributivity (7*8=9, 7*10=11, 7*12=13, 8+10=12 => 9+11=13).
    const std::vector<std::string> row8 = {
        "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,5])", "(in3[7,10,11,5])",
        "(in3[7,12,13,5])", "(in3[8,10,12,4])"
    };
    const std::string row8Head = "(in3[9,11,13,4])";
    ASSERT_FALSE(check(row8, row8Head, 0, hTarget, mOp, hOp));
    ASSERT_EQ(hTarget, -1);
    for (int32_t slot = 1; slot <= 3; ++slot) {
        ASSERT_TRUE(check(row8, row8Head, slot, hTarget, mOp, hOp));
        ASSERT_EQ(hTarget, slot - 1);
        ASSERT_EQ(mOp, 3);
        ASSERT_EQ(hOp, 3);
    }
    ASSERT_FALSE(check(row8, row8Head, 4, hTarget, mOp, hOp));

    // Peano Row 2 (+ associativity) and Row 9 (* associativity).
    const std::vector<std::string> row2 = {
        "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,4])", "(in3[8,10,11,4])", "(in3[12,10,7,4])"
    };
    ASSERT_TRUE(check(row2, "(in3[11,12,9,4])", 1, hTarget, mOp, hOp));
    ASSERT_EQ(hTarget, 2);
    ASSERT_TRUE(check(row2, "(in3[11,12,9,4])", 2, hTarget, mOp, hOp));
    ASSERT_EQ(hTarget, 0);
    ASSERT_FALSE(check(row2, "(in3[11,12,9,4])", 3, hTarget, mOp, hOp));

    const std::vector<std::string> row9 = {
        "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,5])", "(in3[8,10,11,5])", "(in3[12,10,7,5])"
    };
    ASSERT_TRUE(check(row9, "(in3[11,12,9,5])", 1, hTarget, mOp, hOp));
    ASSERT_EQ(hTarget, 2);
    ASSERT_TRUE(check(row9, "(in3[11,12,9,5])", 2, hTarget, mOp, hOp));
    ASSERT_EQ(hTarget, 0);

    // Negative: <3 non-anchor premises, u_-prefix, negated premise, shared output, non-op head,
    // repeated output in head, output in op slot.
    ASSERT_FALSE(check({ "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,4])", "(in3[7,10,11,4])" },
        "(in3[9,11,13,4])", 1, hTarget, mOp, hOp));
    ASSERT_FALSE(check({ "(AnchorPeano[1,2,3,4,5,6])", "(in3[u_7,8,9,5])", "(in3[u_7,10,11,5])",
        "(in3[u_7,12,13,5])", "(in3[8,10,12,4])" }, "(in3[9,11,13,4])", 2, hTarget, mOp, hOp));
    ASSERT_FALSE(check({ "(AnchorPeano[1,2,3,4,5,6])", "!(in3[7,8,9,5])", "(in3[7,10,11,5])",
        "(in3[7,12,13,5])", "(in3[8,10,12,4])" }, "(in3[9,11,13,4])", 2, hTarget, mOp, hOp));
    ASSERT_FALSE(check({ "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,11,5])", "(in3[7,10,11,5])",
        "(in3[7,12,13,5])", "(in3[8,10,12,4])" }, "(in3[9,11,13,4])", 2, hTarget, mOp, hOp));
    ASSERT_FALSE(check(row8, "(preorder[1,4,11,13])", 2, hTarget, mOp, hOp));
    ASSERT_FALSE(check(row8, "(in3[11,11,13,4])", 2, hTarget, mOp, hOp));
    ASSERT_FALSE(check(row8, "(in3[9,13,10,11])", 2, hTarget, mOp, hOp));
}

TEST(goal_demand, demand_goal_target_algebra_operands_reductio_open_goal_and_guards) {
    const auto hasDemandWithRecStatus = [](gl::tests::ProverFixture& ea, const char* templ, bool& recOut) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        const gl::NameId vid = ea.body.nameMap.lookup(sp("main"));
        if (tid == 0 || vid == 0) return false;
        const int32_t runId = ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, vid));
        if (runId == 0) return false;
        int32_t blobLen = 0;
        gl::ScratchArena& gArena = gl::workerGenScratch();
        gl::ScratchScope gFrame(gArena);
        const char* blob = ea.body.overallHashMemory.admissionMap.peekRecordBytes(runId, 0, blobLen, gArena);
        gl::AdmissionValueBlobView view(blob, blobLen);
        recOut = view.hasRecursionStatus();
        return true;
    };

    const std::string peanoRow8 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,5])(>[10,11](in3[7,10,11,5])(>[12,13](in3[7,12,13,5])"
        "(>[](in3[8,10,12,4])(in3[9,11,13,4]))))))";
    const int lv[1] = { 0 };

    // 1. C8-shaped primedForContradiction block files (in3[12,it_0_lev_4_24,marker,5]) with recursionStatus=false.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])",
                "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        bool recStatus = true;
        ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[12,it_0_lev_4_24,marker,5])", recStatus));
        ASSERT_FALSE(recStatus);

        // Idempotent second invocation.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 2. Open positive goal (preorder[1,5,12,9]) in intToBeProved files the same demand.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = false;
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])",
                "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,12,9])")), mainId), nullptr, 0);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        bool recStatus = true;
        ASSERT_TRUE(hasDemandWithRecStatus(ea, "(in3[12,it_0_lev_4_24,marker,5])", recStatus));
        ASSERT_FALSE(recStatus);
    }

    // 3. Guards: already known triple, already satisfied target, Test witness, over-depth,
    //    over-secondary, and degenerate identity head row.
    {
        const auto runGuarded = [&](const char* goalKey, const std::vector<const char*>& stmts,
                                    const char* expectedAbsentDemand) {
            gl::Memory anchorBlock;
            anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
            gl::tests::ProverFixture ea("FTA");
            ea.body.anchorContext = &anchorBlock;
            ea.parameters.trackHistory = false;
            ea.parameters.maxIterationNumberVariable = 1;
            ea.parameters.maxNumberSecondaryVariables = 2;
            ea.body.isActive = true;
            ea.body.level = 4;
            ea.body.primedForContradiction = true;
            ea.body.setExprKey(goalKey);
            install(ea, peanoRow8, sp("main"));
            for (const char* stmt : stmts) {
                ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            }
            ea.body.mutatedThisBurst = false;
            ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
            ASSERT_FALSE(ea.body.mutatedThisBurst);
            if (expectedAbsentDemand != nullptr) {
                ASSERT_EQ(ea.body.templateInterner.lookup(sp(expectedAbsentDemand)), 0);
            }
        };

        // Already known op triple (direct and commutative twin).
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])",
              "(in3[12,it_0_lev_4_24,it_1_lev_4_9,5])" },
            "(in3[12,it_0_lev_4_24,marker,5])");
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])",
              "(in3[it_0_lev_4_24,12,it_1_lev_4_9,5])" },
            "(in3[12,it_0_lev_4_24,marker,5])");

        // Target already satisfied by a known fact.
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])",
              "(in3[12,force_lev_2_0,9,5])" },
            "(in3[12,it_0_lev_4_24,marker,5])");

        // Test witness excluded.
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,test_level_4_0,force_lev_3_0,4])" },
            "(in3[12,test_level_4_0,marker,5])");

        // Over-depth witness: it_1_lev_4_1 has generation 1 -> 1 + 1 > maxIterationNumberVariable (1).
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_1_lev_4_1,force_lev_3_0,4])" },
            "(in3[12,it_1_lev_4_1,marker,5])");

        // Over-secondary candidate: it_0_lev_4_1 and it_0_lev_4_2 together -> 2 + 1 > 2.
        runGuarded("__contradiction__!(preorder[1,5,it_0_lev_4_1,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[it_0_lev_4_1,force_lev_2_0,10,5])",
              "(in3[it_0_lev_4_1,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_0_lev_4_2,force_lev_3_0,4])" },
            "(in3[it_0_lev_4_1,it_0_lev_4_2,marker,5])");

        // Degenerate identity head rows skipped without masking by isKnownTargetAt:
        // (a) out == in0 (10 + 9 = 10) with missSlot = 2.
        runGuarded("__contradiction__!(preorder[1,5,12,9])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,10,5])", "(in3[10,9,10,4])",
              "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])" },
            "(in3[12,it_0_lev_4_24,marker,5])");

        // (b) out == in1 (10 + 9 = 9) with missSlot = 1.
        runGuarded("__contradiction__!(preorder[1,5,12,10])",
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,9,5])",
              "(in3[12,force_lev_3_0,9,5])", "(in3[10,9,9,4])",
              "(in3[it_0_lev_4_24,force_lev_2_0,force_lev_3_0,4])" },
            "(in3[12,it_0_lev_4_24,marker,5])");
    }

    // 4. Equivalence-class canonicalization and non-main child scope joining.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(=[12,alias12])",
                "(in3[alias12,force_lev_2_0,10,5])",
                "(in3[alias12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const gl::NameId childScopeId = ea.body.nameMap.encodePush(mainId, sp("ordis_c8_child"));
        const std::string childScopeName = ea.body.nameMap.decode(childScopeId);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScopeName), false);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const int32_t tid = ea.body.templateInterner.lookup(sp("(in3[12,it_0_lev_4_24,marker,5])"));
        ASSERT_NE(tid, 0);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, mainId)), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, childScopeId)), 0);
    }
}

TEST(goal_demand, demand_goal_target_algebra_operands_index_scan_and_verify_match) {
    const int lv[1] = { 0 };
    const std::string peanoRow8 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,5])(>[10,11](in3[7,10,11,5])(>[12,13](in3[7,12,13,5])"
        "(>[](in3[8,10,12,4])(in3[9,11,13,4]))))))";

    // 1. Multi-spelling aliases in main + child branch match identically across Index, Scan, Verify.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(=[12,alias12])",
                "(=[force_lev_3_0,alias_f3])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[alias12,force_lev_2_0,10,5])",
                "(in3[alias12,alias_f3,11,5])",
                "(in3[10,9,11,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        const gl::NameId childScopeId = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("_ordis_c"));
        const std::string childScopeName = ea.body.nameMap.decode(childScopeId);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(=[force_lev_2_0,alias_f2_child])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScopeName), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[alias_f2_child,it_0_lev_4_24,alias_f3,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScopeName), false);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const int32_t tid = ea.body.templateInterner.lookup(sp("(in3[12,it_0_lev_4_24,marker,5])"));
        ASSERT_NE(tid, 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, childScopeId)), 0);
    }

    // 2. Fact inside an _if_ scope spelled with parent's classes joins at sibling contradiction view.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = false;
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(=[12,alias12])",
                "(in3[alias12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        const gl::NameId contraId = ea.body.nameMap.encodePush(
            gl::NameMap::MAIN_ID, sp("contradiction_!(preorder[1,5,12,9])"));
        const gl::NameId ifId = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("if_branch"));
        const std::string contraName = ea.body.nameMap.decode(contraId);
        const std::string ifName = ea.body.nameMap.decode(ifId);
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,12,9])")), contraId), nullptr, 0);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,9,11,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(contraName), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ifName), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(=[force_lev_2_0,if_only_alias])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ifName), false);
        ea.canonicalizer.initializeCanonicalScope(ea.body, ifId);
        ASSERT_EQ(
            ea.canonicalTemplates.canonicalArgumentAtScope(ea.body, sp("force_lev_2_0"), ifId).toStdString(),
            std::string("if_only_alias"));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const int32_t tid = ea.body.templateInterner.lookup(sp("(in3[12,it_0_lev_4_24,marker,5])"));
        ASSERT_NE(tid, 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, contraId)), 0);
    }

    // 3. Commutative and non-commutative isKnownTargetAt and isKnownOpAt skip matches across Index & Scan.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])",
                "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])",
                "(in3[it_0_lev_4_24,12,it_1_lev_4_9,5])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }
}

// A rule whose one premise is the function value that carries a shot's value
// has no present premise: a block's own rule of an opened definition ("every
// entry of the word is the value at its index") has no anchor premise. The
// rule search reports no variant for it, since a marked-head implication
// needs a present premise (`HashRuleInstaller::installGoalDemandVariant`),
// and serving the shot installs nothing. With the anchor as a second premise
// the same rule gives its variant.
TEST(goal_demand, a_shot_rule_with_only_its_value_premise_gives_no_variant) {
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[9,10](in2[9,10,4])(zzval[1,9,4,10]))", sp("main"));
        ASSERT_TRUE(search(ea, "(zzval[1,2,4,marker])", "main").empty());
        ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzval[1,2,4,marker])"), sp("main"));
        ASSERT_EQ(ea.body.lbMemory.goalDemandInstalls.count(), 0);
    }
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,4])(zzval[1,9,4,10])))", sp("main"));
        const std::vector<Variant> found = search(ea, "(zzval[1,2,4,marker])", "main");
        ASSERT_EQ(found.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(found[0].key.size(), static_cast<std::size_t>(2));
    }
}

TEST(goal_demand, demand_goal_target_algebra_operands_wakes_parked_input_operand_and_guards) {
    const std::string peanoRow8 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,5])(>[10,11](in3[7,10,11,5])(>[12,13](in3[7,12,13,5])"
        "(>[](in3[8,10,12,4])(in3[9,11,13,4]))))))";
    const int lv[1] = { 0 };

    // 1. C8-shaped primedForContradiction block with parked difference witness
    //    (in3[force_lev_2_0,marker,force_lev_3_0,4]) wakes it via distributivity
    //    and files both commutative orientations; second call is a no-op.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"),
            sp("(preorder[1,4,force_lev_2_0,force_lev_3_0])"), 0, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        const int32_t mailBefore = ea.body.sameIterationInternalMail.statements_.count();

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_LT(mailBefore, ea.body.sameIterationInternalMail.statements_.count());

        const gl::NameId mainId = gl::NameMap::MAIN_ID;
        const int32_t directTid = ea.body.templateInterner.lookup(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"));
        const int32_t twinTid = ea.body.templateInterner.lookup(
            sp("(in3[marker,force_lev_2_0,force_lev_3_0,4])"));
        ASSERT_NE(directTid, 0);
        ASSERT_NE(twinTid, 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(directTid, mainId)), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(twinTid, mainId)), 0);

        // Idempotent second invocation once demand is filed.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // 2. Commuted parked twin in ancestor scope + child-scope known premise
    //    wakes the parked input demand at the joined child scope under alias
    //    canonicalization.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = false;
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(=[12,alias12])",
                "(in3[alias12,force_lev_2_0,10,5])",
                "(in3[10,9,11,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.body.intToBeProved.assignSet(
            gl::packStatementKey(ea.body.nameMap.encode(sp("(preorder[1,5,12,9])")), mainId), nullptr, 0);
        const gl::NameId childScopeId = ea.body.nameMap.encodePush(mainId, sp("ordis_c8_park"));
        const std::string childScopeName = ea.body.nameMap.decode(childScopeId);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[alias12,force_lev_3_0,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childScopeName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[marker,force_lev_2_0,force_lev_3_0,4])"),
            sp("(preorder[1,4,force_lev_2_0,force_lev_3_0])"), 0, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const int32_t tid = ea.body.templateInterner.lookup(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"));
        ASSERT_NE(tid, 0);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, mainId)), 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, childScopeId)), 0);
    }

    // 3. Guards: unparked difference, already-known difference, Test witness,
    //    over-depth operand, and over-secondary operands do not file a parked
    //    input demand.
    {
        const auto runParkedGuard = [&](const std::vector<const char*>& stmts,
                                        const char* parkedKey,
                                        const char* expectedAbsentDemand) {
            gl::Memory anchorBlock;
            anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
            gl::tests::ProverFixture ea("FTA");
            ea.body.anchorContext = &anchorBlock;
            ea.parameters.trackHistory = false;
            ea.parameters.maxIterationNumberVariable = 1;
            ea.parameters.maxNumberSecondaryVariables = 2;
            ea.body.isActive = true;
            ea.body.level = 4;
            ea.body.primedForContradiction = true;
            ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
            install(ea, peanoRow8, sp("main"));
            for (const char* stmt : stmts) {
                ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            }
            if (parkedKey != nullptr) {
                ea.rejectedSources.updateRejectedMap(
                    sp(parkedKey), sp("(preorder[1,4,force_lev_2_0,force_lev_3_0])"), 0, 1,
                    lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
            }
            ea.body.mutatedThisBurst = false;
            ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
            const int32_t tid = ea.body.templateInterner.lookup(sp(expectedAbsentDemand));
            const gl::NameId mainId = gl::NameMap::MAIN_ID;
            ASSERT_TRUE(tid == 0
                || ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, mainId)) == 0);
        };

        // (a) Not parked in rejectedMap.
        runParkedGuard(
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])" },
            nullptr,
            "(in3[force_lev_2_0,marker,force_lev_3_0,4])");

        // (b) Difference already known -> does not wake parked input demand.
        runParkedGuard(
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,force_lev_2_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])",
              "(in3[force_lev_2_0,it_0_lev_4_24,force_lev_3_0,4])" },
            "(in3[force_lev_2_0,marker,force_lev_3_0,4])",
            "(in3[force_lev_2_0,marker,force_lev_3_0,4])");

        // (c) Test witness excluded.
        runParkedGuard(
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,test_level_4_0,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])" },
            "(in3[test_level_4_0,marker,force_lev_3_0,4])",
            "(in3[test_level_4_0,marker,force_lev_3_0,4])");

        // (d) Over-depth: it_1_lev_4_1 has generation 1 -> 1 + 1 > maxIterationNumberVariable (1).
        runParkedGuard(
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,it_1_lev_4_1,10,5])",
              "(in3[12,force_lev_3_0,11,5])", "(in3[10,9,11,4])" },
            "(in3[it_1_lev_4_1,marker,force_lev_3_0,4])",
            "(in3[it_1_lev_4_1,marker,force_lev_3_0,4])");

        // (e) Over-secondary: two it_0 operands + 1 > maxNumberSecondaryVariables (2).
        runParkedGuard(
            { "(AnchorPeano[1,2,3,4,5,6])", "(in3[12,it_0_lev_4_1,10,5])",
              "(in3[12,it_0_lev_4_2,11,5])", "(in3[10,9,11,4])" },
            "(in3[it_0_lev_4_1,marker,it_0_lev_4_2,4])",
            "(in3[it_0_lev_4_1,marker,it_0_lev_4_2,4])");
    }

    // 4. Regression guard: when backtrackRem exits early in pushRem(initScope)
    //    for a parked premise (head row 1 fails p0 lookup), remUsed[parkedIdx]
    //    must be cleared so head row 2 does not leave all remUsed bits set and
    //    trip assert(bestP >= 0).
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ea("FTA");
        ea.body.anchorContext = &anchorBlock;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 1;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.body.isActive = true;
        ea.body.level = 4;
        ea.body.primedForContradiction = true;
        ea.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ea, peanoRow8, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[00,9,11,4])",
                "(in3[10,9,11,4])" }) {
            ea.statementMemory.addExprToMemoryBlock(sp(stmt), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"),
            sp("(preorder[1,4,force_lev_2_0,force_lev_3_0])"), 0, 1,
            lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalTargetAlgebraOperands(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const int32_t tid = ea.body.templateInterner.lookup(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"));
        ASSERT_NE(tid, 0);
        ASSERT_NE(ea.body.overallHashMemory.admissionMap.lookup(
            gl::packStatementKey(tid, gl::NameMap::MAIN_ID)), 0);
    }
}

TEST(goal_demand, prepare_goal_near_miss_implication_reductios_and_wipes) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    // Register a synthetic implication-defined predicate `zzimpl`.
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzimpl"] =
        gl::LogicalEntity("implication",
            { "(in2[u_1,u_2,u_3])", "(preorder[u_1,u_4,u_2,u_3])" },
            "(zzimpl[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp("child_scope"));
    const std::string childName = ea.body.nameMap.decode(childId);

    // Marker goal shot and non-implication `zzcomp` must NOT record into goalNearMisses.
    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzval[1,2,4,marker])"), sp("main"));
    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzcomp[1,2,3,4])"), sp("main"));
    ASSERT_EQ(ea.body.lbMemory.goalNearMisses.count(), 0);

    // Implication-defined ground near-miss records at both scopes.
    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzimpl[1,2,3,4])"), sp("main"));
    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzimpl[1,2,3,9])"), gl::StrSpan(childName));
    ASSERT_EQ(ea.body.lbMemory.goalNearMisses.count(), 2);

    // Wiping child_scope removes its recorded near-miss while keeping main's.
    ea.body.wipeSubtrees(&childId, 1);
    ASSERT_EQ(ea.body.lbMemory.goalNearMisses.count(), 1);

    // Quiescence pass opens `main_boundary_contradiction_(zzimpl[1,2,3,4])` and seeds `!(zzimpl[1,2,3,4])`.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareGoalNearMissImplicationReductios(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    const std::string contraScope = "main_boundary_contradiction_(zzimpl[1,2,3,4])";
    const gl::NameId contraId = ea.body.nameMap.lookup(gl::StrSpan(contraScope));
    ASSERT_NE(contraId, 0);
    ASSERT_TRUE(gl::lookupStatementFlags(
        ea.body.intKnownStatements, ea.body.nameMap,
        sp("!(zzimpl[1,2,3,4])"), gl::StrSpan(contraScope)) != nullptr);

    // No nested contradiction scope opens if a near-miss is recorded inside a contradiction scope.
    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzimpl[1,2,3,6])"), gl::StrSpan(contraScope));
    ASSERT_EQ(ea.body.lbMemory.goalNearMisses.count(), 2);
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareGoalNearMissImplicationReductios(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzimpl[1,2,3,4])_boundary_contradiction_(zzimpl[1,2,3,6])")), 0);
}

TEST(goal_demand, admission_set_integration_admits_blocks_settled_uniquely_definable) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["existence99"] = gl::LogicalEntity("existence",
        { "(zzval[u_1,u_2,u_3,w1])" },
        "(existence99[u_1,u_2,u_3])", 3);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or0[2,9])_((a))"));
    const std::string childScope = ea.body.nameMap.decode(childId);
    const int lv[1] = { 0 };

    // Mint Route-4 entries at main and child scope (admissionSetIntegration is exact-scope).
    const int64_t valMainKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzval[2,9,1,marker])", "main");
    const int64_t valChildKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzval[2,9,1,marker])", childScope);
    const int64_t valPeerKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzval[2,10,1,marker])", "main");
    const int64_t funMainKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzfun[2,9,1,marker])", "main");
    const int64_t replMainKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(zzval[repl_1,9,1,marker])", "main");
    const int64_t atomicMainKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(in3[2,3,marker,4])", "main");
    ea.body.overallHashMemory.admissionSetIntegration.mint(valMainKey);
    ea.body.overallHashMemory.admissionSetIntegration.mint(valChildKey);
    ea.body.overallHashMemory.admissionSetIntegration.mint(valPeerKey);
    ea.body.overallHashMemory.admissionSetIntegration.mint(funMainKey);
    ea.body.overallHashMemory.admissionSetIntegration.mint(replMainKey);
    ea.body.overallHashMemory.admissionSetIntegration.mint(atomicMainKey);

    // 1. Positive: unsettled uniquely-definable key is admitted.
    ASSERT_TRUE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,9,1,marker])"), sp("main"), mainId));
    ASSERT_TRUE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,9,1,marker])"), gl::StrSpan(childScope), childId));
    ASSERT_FALSE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,99,1,marker])"), sp("main"), mainId));

    // 2. Negative (settled): once `(zzval[2,9,1,77])` is known at main (and `(=[9,10])`
    //    merges 9 and 10), main, child, and class-peer queries all return false while
    //    the entries stay in admissionSetIntegration (I-22), and disintegrateExpr2 does
    //    not mint a duplicate witness for `(existence99[2,9,1])`.
    ea.statementMemory.addExprToMemoryBlock(sp("(zzval[2,9,1,77])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(=[9,10])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    ASSERT_FALSE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,9,1,marker])"), sp("main"), mainId));
    ASSERT_FALSE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,9,1,marker])"), gl::StrSpan(childScope), childId));
    ASSERT_FALSE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[2,10,1,marker])"), sp("main"), mainId));
    ASSERT_NE(ea.body.overallHashMemory.admissionSetIntegration.lookup(valMainKey), 0);
    ASSERT_NE(ea.body.overallHashMemory.admissionSetIntegration.lookup(valChildKey), 0);
    ASSERT_NE(ea.body.overallHashMemory.admissionSetIntegration.lookup(valPeerKey), 0);

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DisintProducts output(&arena);
    int disintLevels[1] = { 0 };
    ea.disintegrationProcessor.disintegrateExpr2(sp("(existence99[2,9,1])"), ea.body, 0, false,
        sp("main"), output, false, false, disintLevels, 1, false);
    bool mintedIntWitness = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
        if (text.toStdString().find("int_") != std::string::npos) mintedIntWitness = true;
    });
    ASSERT_FALSE(mintedIntWitness);

    // 3. Passthrough: non-uniquely-definable predicate, repl_-bearing marker, and atomic
    //    uniquely-definable predicate (`in3`) stay admitted even when settled.
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[2,3,77,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ASSERT_TRUE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzfun[2,9,1,marker])"), sp("main"), mainId));
    ASSERT_TRUE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(zzval[repl_1,9,1,marker])"), sp("main"), mainId));
    ASSERT_TRUE(ea.admissionMemory.admissionSetIntegrationAdmits(
        ea.body, sp("(in3[2,3,marker,4])"), sp("main"), mainId));
}

TEST(goal_demand, prepare_goal_near_miss_reductios_or_branch_fallback) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzimpl"] =
        gl::LogicalEntity("implication",
            { "(in2[u_1,u_2,u_3])", "(preorder[u_1,u_4,u_2,u_3])" },
            "(zzimpl[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const gl::NameId isScope = ea.body.nameMap.encodePush(mainId, sp("is_(in2[1,2,3])"));
    const std::string isScopeName = ea.body.nameMap.decode(isScope);

    // Goal sits at main.
    ea.body.intToBeProved.mint(gl::StatementKey{
        ea.body.nameMap.encode(sp("(zzval[1,2,3,9])")), mainId });

    // Active OR branches: a non-leaf ancestor `orParent`, two leaves `orLeafA` / `orLeafB`
    // sharing `main`'s innermostGoalScope, and `orOtherGoal` under its own intToBeProved scope.
    const gl::NameId orParent = ea.body.nameMap.encodePush(isScope, sp("ordis_(or0[1,2])_((a))"));
    const gl::NameId orLeafA = ea.body.nameMap.encodePush(orParent, sp("ordis_(or1[1,2])_((b))"));
    const gl::NameId orLeafB = ea.body.nameMap.encodePush(isScope, sp("ordis_(or2[1,2])_((c))"));
    const gl::NameId subGoalUnderLeafB = ea.body.nameMap.encodePush(orLeafB, sp("shot_(zzval[1,2,3,6])"));
    ea.body.intToBeProved.mint(gl::StatementKey{
        ea.body.nameMap.encode(sp("(zzval[1,2,3,6])")), subGoalUnderLeafB });
    const gl::NameId orNestedOtherGoal = ea.body.nameMap.encodePush(subGoalUnderLeafB, sp("ordis_(or4[1,2])_((e))"));
    const gl::NameId subGoalParent = ea.body.nameMap.encodePush(isScope, sp("shot_(zzval[1,2,3,5])"));
    ea.body.intToBeProved.mint(gl::StatementKey{
        ea.body.nameMap.encode(sp("(zzval[1,2,3,5])")), subGoalParent });
    const gl::NameId orOtherGoal = ea.body.nameMap.encodePush(subGoalParent, sp("ordis_(or3[1,2])_((d))"));

    ea.body.orLiveBranches.mint(orParent);
    ea.body.orLiveBranches.mint(orLeafA);
    ea.body.orLiveBranches.mint(orLeafB);
    ea.body.orLiveBranches.mint(orNestedOtherGoal);
    ea.body.orLiveBranches.mint(orOtherGoal);

    ea.integrationProcessor.serveGoalNearMiss(ea.body, sp("(zzimpl[1,2,3,4])"), gl::StrSpan(isScopeName));

    // Pass 1: exact scope opens first; OR leaves stay untouched.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareGoalNearMissImplicationReductios(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    const std::string exactContra = isScopeName + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    ASSERT_NE(ea.body.nameMap.lookup(gl::StrSpan(exactContra)), 0);
    const std::string leafAContra = ea.body.nameMap.decode(orLeafA) + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    const std::string leafBContra = ea.body.nameMap.decode(orLeafB) + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    const std::string nestedOtherContra = ea.body.nameMap.decode(orNestedOtherGoal) + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    const std::string parentContra = ea.body.nameMap.decode(orParent) + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    const std::string otherContra = ea.body.nameMap.decode(orOtherGoal) + "_boundary_contradiction_(zzimpl[1,2,3,4])";
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(leafAContra)), 0);
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(leafBContra)), 0);
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(nestedOtherContra)), 0);

    // Pass 2 (exact-scope stalled without proving expression): opens only on leaf branches sharing innermostGoalScope;
    // `orNestedOtherGoal` lives under a different innermostGoalScope so it must not shadow `orLeafB`.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareGoalNearMissImplicationReductios(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_NE(ea.body.nameMap.lookup(gl::StrSpan(leafAContra)), 0);
    ASSERT_NE(ea.body.nameMap.lookup(gl::StrSpan(leafBContra)), 0);
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(nestedOtherContra)), 0);
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(parentContra)), 0);
    ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(otherContra)), 0);

    // Pass 3: idempotent.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareGoalNearMissImplicationReductios(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
}

TEST(goal_demand, inside_proof_of_implication_and_positive_contra_below_matrix) {
    gl::tests::ProverFixture ea("Peano");
    gl::NameMap& nm = ea.body.nameMap;
    const gl::NameId mainId = nm.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    const gl::NameId directSub = nm.encodePush(mainId, sp("(zzimpl[1,2,3,4])"));
    const gl::NameId goalPrefixedSub = nm.encodePush(mainId, sp("(g[1])_subproof_(zzimpl[1,2,3,4])"));
    const gl::NameId posContra = nm.encodePush(mainId, sp("contradiction_(zzimpl[1,2,3,4])"));
    const gl::NameId deepUnderPosContra = nm.encodePush(posContra, sp("is_(in2[1,2,3])_9"));
    const gl::NameId negContra = nm.encodePush(mainId, sp("contradiction_!(zzimpl[1,2,3,4])"));
    const gl::NameId orBranch = nm.encodePush(mainId, sp("ordis_(or0[1,2])_((a))"));

    // ScopeSyntax::insideProofOfImplication
    ASSERT_FALSE(gl::ScopeSyntax::insideProofOfImplication(nm, 0, sp("(zzimpl[1,2,3,4])")));
    ASSERT_FALSE(gl::ScopeSyntax::insideProofOfImplication(nm, mainId, sp("(zzimpl[1,2,3,4])")));
    ASSERT_TRUE(gl::ScopeSyntax::insideProofOfImplication(nm, directSub, sp("(zzimpl[1,2,3,4])")));
    ASSERT_TRUE(gl::ScopeSyntax::insideProofOfImplication(nm, goalPrefixedSub, sp("(zzimpl[1,2,3,4])")));
    ASSERT_TRUE(gl::ScopeSyntax::insideProofOfImplication(nm, posContra, sp("(zzimpl[1,2,3,4])")));
    ASSERT_TRUE(gl::ScopeSyntax::insideProofOfImplication(nm, deepUnderPosContra, sp("(zzimpl[1,2,3,4])")));
    ASSERT_FALSE(gl::ScopeSyntax::insideProofOfImplication(nm, negContra, sp("(zzimpl[1,2,3,4])")));
    ASSERT_FALSE(gl::ScopeSyntax::insideProofOfImplication(nm, posContra, sp("(zzimpl[1,2,3,9])")));
    ASSERT_FALSE(gl::ScopeSyntax::insideProofOfImplication(nm, orBranch, sp("(zzimpl[1,2,3,4])")));

    // ScopeSyntax::hasPositiveContradictionBelow
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, mainId, mainId, 0));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, posContra, posContra, 0));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, posContra, mainId, 0));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, deepUnderPosContra, mainId, 0));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, deepUnderPosContra, posContra, 0));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, negContra, mainId, 0));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, orBranch, mainId, 0));
}

TEST(goal_demand, open_implication_subproof_refuses_self_and_positive_contra_nesting) {
    const auto makeWork = [](gl::WorkInstruction& wi, const char* sig) {
        const int32_t mark = wi.elemMark();
        wi.addElement(sp("(=[u_1,X])"));
        wi.addElement(sp("(=[u_2,X])"));
        wi.commitEntity(sp("implication"), sp(sig), sp(""), 2, mark);
    };
    const char* const sigU90 = "(implication90[u_1,u_2])";
    const char* const sigU91 = "(implication91[u_1,u_2])";

    gl::tests::ProverFixture ea("Peano");
    ea.body.setVarDefSets(sp("1:(1);2:(1);3:(1)"));
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    const gl::NameId directSub = ea.body.nameMap.encodePush(mainId, sp("(implication90[1,2])"));
    const std::string directSubName = ea.body.nameMap.decode(directSub);
    const gl::NameId goalSub = ea.body.nameMap.encodePush(mainId, sp("(g[1])_subproof_(implication90[1,2])"));
    const std::string goalSubName = ea.body.nameMap.decode(goalSub);
    const gl::NameId posContra = ea.body.nameMap.encodePush(mainId, sp("contradiction_(implication90[1,2])"));
    const std::string posContraName = ea.body.nameMap.decode(posContra);
    const gl::NameId negContra = ea.body.nameMap.encodePush(mainId, sp("contradiction_!(implication90[1,2])"));
    const std::string negContraName = ea.body.nameMap.decode(negContra);

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    gl::WorkInstruction wi90(&arena);
    makeWork(wi90, sigU90);
    gl::WorkInstruction wi91(&arena);
    makeWork(wi91, sigU91);

    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi90, 0, ea.body, gl::StrSpan(directSubName), gl::StrSpan()),
        gl::ImplicationSubproofOutcome::Refused);
    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi90, 0, ea.body, gl::StrSpan(goalSubName), gl::StrSpan()),
        gl::ImplicationSubproofOutcome::Refused);
    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi90, 0, ea.body, gl::StrSpan(posContraName), gl::StrSpan()),
        gl::ImplicationSubproofOutcome::Refused);
    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi91, 0, ea.body, gl::StrSpan(posContraName), gl::StrSpan()),
        gl::ImplicationSubproofOutcome::Opened);
    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi90, 0, ea.body, gl::StrSpan(negContraName), gl::StrSpan()),
        gl::ImplicationSubproofOutcome::Opened);
    ASSERT_EQ(ea.implicationSubproofs.openImplicationSubproof(wi90, 0, ea.body, sp("main"), sp("(g[2])")),
        gl::ImplicationSubproofOutcome::Opened);
}

TEST(goal_demand, drain_deferred_integration_preps_skips_outer_goal_inside_positive_contra) {
    const auto makeShotPrepFixture = [&](bool positiveContra, const char* ownerScope, bool owned, bool expectSkipped) {
        gl::tests::ProverFixture ea("FTA");
            ea.parameters.trackHistory = true;
        addShotShapes(ea);
        install(ea, kShotRule);
        gl::Memory& m = ea.body;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
        const gl::NameId contraId = m.nameMap.encodePush(mainId,
            sp(positiveContra ? "contradiction_(zzimpl[1,2,3,4])" : "contradiction_!(zzimpl[1,2,3,4])"));
        const std::string contraScope = m.nameMap.decode(contraId);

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
            const gl::StrSpan installScope = (std::strcmp(ownerScope, "main") == 0)
                ? sp("main") : gl::StrSpan(contraScope);
            ASSERT_TRUE(ea.compactRuleProcessor.installIntegrationCompact(m, gl::StrSpan(compact), installScope,
                sp("(served[x])"), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
                gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
            const std::vector<std::vector<char>> after = poolRuleData(m.joinRules, gl::JoinRuleStore::kPoolAll);
            ASSERT_TRUE(after.size() > before);
            copy = gl::LmvBlobView(after[before].data(), static_cast<int32_t>(after[before].size()))
                .originalImplicationId();
            gl::NameId resolvedOwner = 0;
            ASSERT_NE(gl::IntegrationProcessor::integrationRuleGoalOf(
                m, copy, gl::StrSpan(contraScope), &resolvedOwner), 0);
            ASSERT_EQ(resolvedOwner, m.nameMap.lookup(installScope));
        } else {
            gl::NameId unownedOwner = mainId;
            ASSERT_EQ(gl::IntegrationProcessor::integrationRuleGoalOf(
                m, copy, gl::StrSpan(contraScope), &unownedOwner), 0);
            ASSERT_EQ(unownedOwner, 0);
        }

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(zzval[1,K,4,marker])"),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed(contraScope), copy });
        ea.admissionMemory.drainDeferredIntegrationPreps(m);

        if (expectSkipped) {
            ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), 0);
            ASSERT_EQ(m.lbMemory.goalShots.count(), 0);
            ASSERT_TRUE(m.overallHashMemory.admissionMapIntegration.empty());
        } else {
            ASSERT_FALSE(m.overallHashMemory.admissionMapIntegration.empty());
            ASSERT_EQ(m.lbMemory.goalDemandInstalls.count(), owned ? 1 : 0);
            ASSERT_EQ(m.lbMemory.goalShots.count(), owned ? 1 : 0);
        }

        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    };

    // 1. Owned at main firing inside main_boundary_contradiction_(...) -> skipped.
    makeShotPrepFixture(/*positiveContra=*/true, "main", /*owned=*/true, /*expectSkipped=*/true);
    // 2. Unowned theorem copy firing inside main_boundary_contradiction_(...) -> NOT skipped.
    makeShotPrepFixture(/*positiveContra=*/true, "main", /*owned=*/false, /*expectSkipped=*/false);
    // 3. Owned at the positive contradiction scope itself firing there -> NOT skipped.
    makeShotPrepFixture(/*positiveContra=*/true, "contra", /*owned=*/true, /*expectSkipped=*/false);
    // 4. Owned at main firing inside negated main_boundary_contradiction_!(...) -> NOT skipped.
    makeShotPrepFixture(/*positiveContra=*/false, "main", /*owned=*/true, /*expectSkipped=*/false);
}

TEST(goal_demand, stage_equality_introduction_at_scope_dedups_and_queues) {
    struct EqRegGuard {
        EqRegGuard() {
            gl::tests::DemandBuiltRuleRegistryFixture::clear();
            gl::tests::GatedOrCopyRegistryFixture::clear();
        }
        ~EqRegGuard() {
            gl::tests::DemandBuiltRuleRegistryFixture::clear();
            gl::tests::GatedOrCopyRegistryFixture::clear();
        }
    } guard;

    gl::tests::ProverFixture ea("FTA");
    gl::Memory& mb = ea.body;
    const gl::NameId mainId = mb.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

    const std::string conj = ea.structuralCompiler.compileExpression("(&(=[i,n])(=[p,a]))");
    const std::string mapped = ce::replaceKeysInString(conj,
        {{"i", "u_1"}, {"p", "u_2"}, {"n", "u_4"}, {"a", "u_5"}});
    const std::string orName = ea.orRuleCompiler.findOrMintOrOperator({ "(in2[u_1,u_2,u_3])", mapped }, 5);
    const std::string premise = "(" + orName + "[1,2,u_11,u_10,u_15])";
    std::string eqRule;
    {
        gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope scope(arena);
        gl::forEachOrIntroductionRule(ea.definitions, gl::StrSpan(premise), arena,
            [&](gl::StrSpan, const gl::StrSpan*, int32_t premiseN, gl::StrSpan rule) {
                if (premiseN == 2) eqRule = rule.toStdString();
            });
    }
    ASSERT_FALSE(eqRule.empty());

    mb.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(eqRule), sp("(appendToSequence[10,15,11,13])")));
    const gl::DemandBuiltRule* parsed = gl::DemandBuiltRuleRegistry::instance().find(gl::StrSpan(eqRule));
    ASSERT_TRUE(parsed != nullptr);

    const gl::StrSpan values[2] = { sp("10_copy"), sp("15_copy") };
    ASSERT_TRUE(ea.rejectedSourceReplay.stageEqualityIntroductionAtScope(mb, *parsed, values, mainId));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);

    const std::string expectedInst = "(" + orName + "[10_copy,15_copy,11,10,15])";
    const int64_t expectedKey = gl::packStatementKey(mb.nameMap.lookup(gl::StrSpan(expectedInst)), mainId);
    ASSERT_NE(mb.equalityIntroductionRequests.lookup(expectedKey), 0);

    // Repeating the same staging at the same scope deduplicates without queueing again.
    ASSERT_FALSE(ea.rejectedSourceReplay.stageEqualityIntroductionAtScope(mb, *parsed, values, mainId));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
}

TEST(goal_demand, demand_goal_equality_introductions_serves_marked_admission_and_or_leaf) {
    struct EqRegGuard {
        EqRegGuard() {
            gl::tests::DemandBuiltRuleRegistryFixture::clear();
            gl::tests::GatedOrCopyRegistryFixture::clear();
        }
        ~EqRegGuard() {
            gl::tests::DemandBuiltRuleRegistryFixture::clear();
            gl::tests::GatedOrCopyRegistryFixture::clear();
        }
    } guard;

    const auto makeEqIntroRule = [](gl::tests::ProverFixture& fx, const char* uC1, const char* uC2,
                                    std::string& orNameOut, std::string& eqRuleOut) {
        const std::string conj = fx.structuralCompiler.compileExpression("(&(=[i,n])(=[p,a]))");
        const std::string mapped = ce::replaceKeysInString(conj,
            {{"i", "u_1"}, {"p", "u_2"}, {"n", "u_4"}, {"a", "u_5"}});
        orNameOut = fx.orRuleCompiler.findOrMintOrOperator({ "(in2[u_1,u_2,u_3])", mapped }, 5);
        const std::string prem = "(" + orNameOut + "[1,2,u_11," + std::string(uC1) + "," + std::string(uC2) + "])";
        gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope scope(arena);
        gl::forEachOrIntroductionRule(fx.definitions, gl::StrSpan(prem), arena,
            [&](gl::StrSpan, const gl::StrSpan*, int32_t premiseN, gl::StrSpan rule) {
                if (premiseN == 2) eqRuleOut = rule.toStdString();
            });
    };

    const auto holdEqIntroAtScope = [](gl::tests::ProverFixture& fx, const std::string& eqRule,
                                     gl::StrSpan scopeSpan) {
        ASSERT_TRUE(fx.rejectedSourceReplay.deferDemandBuiltRule(fx.body, gl::StrSpan(eqRule),
            sp("(appendToSequence[10,15,11,13])")));
        fx.body.expandedImplications.mint(gl::LbStatePairKey{
            fx.body.lbStateInterner.encode(gl::StrSpan(eqRule)),
            fx.body.lbStateInterner.encode(scopeSpan) });
        const int level = 0;
        fx.rejectedSourceReplay.recordEqualityIntroductionLevels(
            fx.body, gl::StrSpan(eqRule), scopeSpan, &level, 1);
    };
    const auto holdEqIntroAtMain = [&](gl::tests::ProverFixture& fx, const std::string& eqRule) {
        holdEqIntroAtScope(fx, eqRule, sp("main"));
    };

    const auto fileAdmKey = [](gl::Memory& m, const char* key, gl::StrSpan scope) {
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope wiScope(arena);
        gl::WorkInstruction wi(&arena);
        const int32_t mark = wi.elemMark();
        wi.addElement(sp(key));
        wi.commitEntity(sp("and"), sp(key), sp(""), 1, mark);
        wi.setMarkedGoal(sp("(g[1])"));
        wi.setGoal(sp("(g[1])"));
        int32_t runLen = 0;
        const int32_t* run = gl::ArenaIntegrationMap::flattenRun(wi, m.valueInterner, arena, runLen);
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, sp(key), scope);
        gl::ArenaIntegrationMap::fileInstruction(
            m.overallHashMemory.admissionMapIntegration, pk, run, runLen, m.valueInterner, arena);
    };

    const int lv[1] = { 0 };

    // Case A: F3(100) shape at main — reuses existing valid class-mate `it_0_lev_1_0` for `10`
    // (no `10_copy`), deposits `(=[15,15_copy])`, stages `or[it_0_lev_1_0,15_copy,11,10,15]`,
    // and is idempotent on repeat call.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        ea.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

        std::string orName, eqRule;
        makeEqIntroRule(ea, "u_10", "u_15", orName, eqRule);
        holdEqIntroAtMain(ea, eqRule);
        const std::string consumer = "(>[1,2](" + orName + "[1,2,u_11,u_10,u_15])(in2[1,2,u_13]))";
        install(ea, consumer);

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(=[it_0_lev_1_0,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(fold[1,3,4,5,13,2,10,15])")), mainId });
        fileAdmKey(ea.body, "(in2[u_10,u_15,marker])", sp("main"));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalEqualityIntroductions(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("(=[10,10_copy])")), 0);
        const std::string inst = "(" + orName + "[it_0_lev_1_0,15_copy,11,10,15])";
        const gl::NameId instId = ea.body.nameMap.lookup(gl::StrSpan(inst));
        ASSERT_NE(instId, 0);
        ASSERT_NE(ea.body.equalityIntroductionRequests.lookup(gl::packStatementKey(instId, mainId)), 0);
        ASSERT_NE(ea.body.nameMap.lookup(sp("(=[15,15_copy])")), 0);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalEqualityIntroductions(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // Case B: F5(53) shape — admission `(in2[u_repl_lev_4_4,marker,u_13])` at `implication6`
    // falls back to active leaf `_ordis_` branch `S2` where `(=[repl_lev_4_4,10])` holds.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        ea.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId impScope = ea.body.nameMap.encodePush(mainId, sp("(implication6[11,1,13])"));
        const std::string impScopeStr = ea.body.nameMap.decode(impScope);
        const gl::NameId s2Scope = ea.body.nameMap.encodePush(
            impScope, sp("ordis_(or14[repl_lev_4_4,2,10])_((=[repl_lev_4_4,10]))"));
        const std::string s2ScopeStr = ea.body.nameMap.decode(s2Scope);
        ea.body.orLiveBranches.mint(s2Scope);

        std::string orName, eqRule;
        makeEqIntroRule(ea, "u_10", "u_12", orName, eqRule);
        holdEqIntroAtMain(ea, eqRule);
        const std::string consumer = "(>[1,2](" + orName + "[1,2,u_11,u_10,u_12])(in2[1,2,u_13]))";
        install(ea, consumer);

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(=[repl_lev_4_4,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(s2ScopeStr), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(sequence[1,4,2,10,13])")), mainId });
        fileAdmKey(ea.body, "(in2[u_repl_lev_4_4,marker,u_13])", gl::StrSpan(impScopeStr));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandGoalEqualityIntroductions(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        const std::string inst = "(" + orName + "[repl_lev_4_4,12_copy,11,10,12])";
        const gl::NameId instId = ea.body.nameMap.lookup(gl::StrSpan(inst));
        ASSERT_NE(instId, 0);
        ASSERT_NE(ea.body.equalityIntroductionRequests.lookup(gl::packStatementKey(instId, s2Scope)), 0);
        ASSERT_EQ(ea.body.equalityIntroductionRequests.lookup(gl::packStatementKey(instId, impScope)), 0);
    }

    // Case C: Guards — join engine, already-known target fact, non-(1) anchor constant (I-327), closed scope.
    {
        gl::tests::ProverFixture eaJoin("FTA");
        eaJoin.parameters.inference_engine = gl::InferenceEngine::join;
        eaJoin.body.isActive = true;
        eaJoin.body.level = 0;
        eaJoin.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mJoin = eaJoin.body.nameMap.encode(sp("main"));
        std::string orJoin, ruleJoin;
        makeEqIntroRule(eaJoin, "u_10", "u_15", orJoin, ruleJoin);
        holdEqIntroAtMain(eaJoin, ruleJoin);
        install(eaJoin, "(>[1,2](" + orJoin + "[1,2,u_11,u_10,u_15])(in2[1,2,u_13]))");
        eaJoin.body.intToBeProved.mint(gl::StatementKey{ eaJoin.body.nameMap.encode(sp("(g[1])")), mJoin });
        fileAdmKey(eaJoin.body, "(in2[u_10,u_15,marker])", sp("main"));
        eaJoin.body.mutatedThisBurst = false;
        eaJoin.integrationProcessor.demandGoalEqualityIntroductions(eaJoin.body);
        ASSERT_FALSE(eaJoin.body.mutatedThisBurst);

        // Known target fact skipped.
        gl::tests::ProverFixture eaKnown("FTA");
        eaKnown.parameters.inference_engine = gl::InferenceEngine::hash;
        eaKnown.body.isActive = true;
        eaKnown.body.level = 0;
        eaKnown.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mKnown = eaKnown.body.nameMap.encode(sp("main"));
        std::string orKnown, ruleKnown;
        makeEqIntroRule(eaKnown, "u_10", "u_15", orKnown, ruleKnown);
        holdEqIntroAtMain(eaKnown, ruleKnown);
        install(eaKnown, "(>[1,2](" + orKnown + "[1,2,u_11,u_10,u_15])(in2[1,2,u_13]))");
        eaKnown.statementMemory.addExprToMemoryBlock(sp("(in2[10,15,13])"), eaKnown.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaKnown.body.intToBeProved.mint(gl::StatementKey{ eaKnown.body.nameMap.encode(sp("(g[1])")), mKnown });
        fileAdmKey(eaKnown.body, "(in2[u_10,u_15,marker])", sp("main"));
        eaKnown.body.mutatedThisBurst = false;
        eaKnown.integrationProcessor.demandGoalEqualityIntroductions(eaKnown.body);
        ASSERT_FALSE(eaKnown.body.mutatedThisBurst);

        // Non-(1) anchor constant `1` (set N) refused by I-327.
        gl::tests::ProverFixture eaAnc("FTA");
        eaAnc.parameters.inference_engine = gl::InferenceEngine::hash;
        eaAnc.body.isActive = true;
        eaAnc.body.level = 0;
        eaAnc.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mAnc = eaAnc.body.nameMap.encode(sp("main"));
        std::string orAnc, ruleAnc;
        makeEqIntroRule(eaAnc, "u_1", "u_15", orAnc, ruleAnc);
        holdEqIntroAtMain(eaAnc, ruleAnc);
        install(eaAnc, "(>[1,2](" + orAnc + "[1,2,u_11,u_1,u_15])(in2[1,2,u_13]))");
        eaAnc.body.intToBeProved.mint(gl::StatementKey{ eaAnc.body.nameMap.encode(sp("(g[1])")), mAnc });
        fileAdmKey(eaAnc.body, "(in2[u_1,u_15,marker])", sp("main"));
        eaAnc.body.mutatedThisBurst = false;
        eaAnc.integrationProcessor.demandGoalEqualityIntroductions(eaAnc.body);
        ASSERT_FALSE(eaAnc.body.mutatedThisBurst);
        ASSERT_EQ(eaAnc.body.nameMap.lookup(sp("(=[1,1_copy])")), 0);

        // Closed demand scope skipped.
        gl::tests::ProverFixture eaClosed("FTA");
        eaClosed.parameters.inference_engine = gl::InferenceEngine::hash;
        eaClosed.body.isActive = true;
        eaClosed.body.level = 0;
        eaClosed.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mClosed = eaClosed.body.nameMap.encode(sp("main"));
        const gl::NameId closedScope = eaClosed.body.nameMap.encodePush(mClosed, sp("closed_scope"));
        eaClosed.body.pendingWipeScopes.mint(closedScope);
        const std::string closedStr = eaClosed.body.nameMap.decode(closedScope);
        std::string orClosed, ruleClosed;
        makeEqIntroRule(eaClosed, "u_10", "u_15", orClosed, ruleClosed);
        holdEqIntroAtMain(eaClosed, ruleClosed);
        install(eaClosed, "(>[1,2](" + orClosed + "[1,2,u_11,u_10,u_15])(in2[1,2,u_13]))");
        eaClosed.body.intToBeProved.mint(gl::StatementKey{ eaClosed.body.nameMap.encode(sp("(g[1])")), mClosed });
        fileAdmKey(eaClosed.body, "(in2[u_10,u_15,marker])", gl::StrSpan(closedStr));
        eaClosed.body.mutatedThisBurst = false;
        eaClosed.integrationProcessor.demandGoalEqualityIntroductions(eaClosed.body);
        ASSERT_FALSE(eaClosed.body.mutatedThisBurst);
    }

    // Case D: F3(100) integration trial scope — held rule and consumer live at
    // `main_boundary_integration_int_0_lev_5_23_int_0_lev_5_24`, serving outer `main` demand
    // `(in2[u_10,u_15,marker])` via valid ancestor class-mates (`it_0_lev_2_3`, `it_0_lev_5_8`)
    // without copy deposits and idempotently on repeat call.
    {
        gl::tests::ProverFixture eaTrial("FTA");
        eaTrial.parameters.inference_engine = gl::InferenceEngine::hash;
        eaTrial.parameters.trackHistory = false;
        eaTrial.body.isActive = true;
        eaTrial.body.level = 0;
        eaTrial.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mTrial = eaTrial.body.nameMap.encode(sp("main"));
        const gl::NameId trialScope = eaTrial.body.nameMap.encodePush(
            mTrial, sp("integration_int_0_lev_5_23_int_0_lev_5_24"));
        const std::string trialStr = eaTrial.body.nameMap.decode(trialScope);

        std::string orTrial, ruleTrial;
        makeEqIntroRule(eaTrial, "u_10", "u_15", orTrial, ruleTrial);
        holdEqIntroAtScope(eaTrial, ruleTrial, gl::StrSpan(trialStr));
        const std::string consumer =
            "(>[1,2](" + orTrial + "[1,2,u_11,u_10,u_15])(in2[1,2,u_int_0_lev_5_23]))";
        install(eaTrial, consumer, gl::StrSpan(trialStr));

        eaTrial.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), eaTrial.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaTrial.statementMemory.addExprToMemoryBlock(sp("(=[10,it_0_lev_2_3])"), eaTrial.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaTrial.statementMemory.addExprToMemoryBlock(sp("(=[15,it_0_lev_5_8])"), eaTrial.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaTrial.body.intToBeProved.mint(gl::StatementKey{
            eaTrial.body.nameMap.encode(sp("(fold[1,3,4,5,13,2,10,15])")), mTrial });
        fileAdmKey(eaTrial.body, "(in2[u_10,u_15,marker])", sp("main"));

        eaTrial.body.mutatedThisBurst = false;
        eaTrial.integrationProcessor.demandGoalEqualityIntroductions(eaTrial.body);
        ASSERT_TRUE(eaTrial.body.mutatedThisBurst);
        const std::string inst = "(" + orTrial + "[it_0_lev_2_3,it_0_lev_5_8,11,10,15])";
        const gl::NameId instId = eaTrial.body.nameMap.lookup(gl::StrSpan(inst));
        ASSERT_NE(instId, 0);
        ASSERT_NE(eaTrial.body.equalityIntroductionRequests.lookup(gl::packStatementKey(instId, trialScope)), 0);
        ASSERT_EQ(eaTrial.body.equalityIntroductionRequests.lookup(gl::packStatementKey(instId, mTrial)), 0);
        ASSERT_EQ(eaTrial.body.nameMap.lookup(sp("(=[10,10_copy])")), 0);
        ASSERT_EQ(eaTrial.body.nameMap.lookup(sp("(=[15,15_copy])")), 0);

        eaTrial.body.mutatedThisBurst = false;
        eaTrial.integrationProcessor.demandGoalEqualityIntroductions(eaTrial.body);
        ASSERT_FALSE(eaTrial.body.mutatedThisBurst);
    }

    // Case E: Restricted guards — usefulness scope (`is_useful`, D-521) and integration trial
    // below a positive-product contradiction scope do not serve outer `main` demands.
    {
        gl::tests::ProverFixture eaUseful("FTA");
        eaUseful.parameters.inference_engine = gl::InferenceEngine::hash;
        eaUseful.parameters.trackHistory = false;
        eaUseful.body.isActive = true;
        eaUseful.body.level = 0;
        eaUseful.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mUseful = eaUseful.body.nameMap.encode(sp("main"));
        const gl::NameId usefulScope = eaUseful.body.nameMap.encodePush(mUseful, sp("is_useful"));
        const std::string usefulStr = eaUseful.body.nameMap.decode(usefulScope);
        std::string orUseful, ruleUseful;
        makeEqIntroRule(eaUseful, "u_10", "u_15", orUseful, ruleUseful);
        holdEqIntroAtScope(eaUseful, ruleUseful, gl::StrSpan(usefulStr));
        install(eaUseful, "(>[1,2](" + orUseful + "[1,2,u_11,u_10,u_15])(in2[1,2,u_int_0_lev_5_23]))",
            gl::StrSpan(usefulStr));
        eaUseful.statementMemory.addExprToMemoryBlock(sp("(=[10,it_0_lev_2_3])"), eaUseful.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaUseful.statementMemory.addExprToMemoryBlock(sp("(=[15,it_0_lev_5_8])"), eaUseful.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaUseful.body.intToBeProved.mint(gl::StatementKey{
            eaUseful.body.nameMap.encode(sp("(fold[1,3,4,5,13,2,10,15])")), mUseful });
        fileAdmKey(eaUseful.body, "(in2[u_10,u_15,marker])", sp("main"));
        eaUseful.body.mutatedThisBurst = false;
        eaUseful.integrationProcessor.demandGoalEqualityIntroductions(eaUseful.body);
        ASSERT_FALSE(eaUseful.body.mutatedThisBurst);

        gl::tests::ProverFixture eaContra("FTA");
        eaContra.parameters.inference_engine = gl::InferenceEngine::hash;
        eaContra.parameters.trackHistory = false;
        eaContra.body.isActive = true;
        eaContra.body.level = 0;
        eaContra.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mContra = eaContra.body.nameMap.encode(sp("main"));
        const gl::NameId contraScope = eaContra.body.nameMap.encodePush(
            mContra, sp("contradiction_(fold[1,3,4,5,13,2,10,15])"));
        const gl::NameId contraTrial = eaContra.body.nameMap.encodePush(
            contraScope, sp("integration_int_0_lev_5_23_int_0_lev_5_24"));
        const std::string contraTrialStr = eaContra.body.nameMap.decode(contraTrial);
        std::string orContra, ruleContra;
        makeEqIntroRule(eaContra, "u_10", "u_15", orContra, ruleContra);
        holdEqIntroAtScope(eaContra, ruleContra, gl::StrSpan(contraTrialStr));
        install(eaContra, "(>[1,2](" + orContra + "[1,2,u_11,u_10,u_15])(in2[1,2,u_int_0_lev_5_23]))",
            gl::StrSpan(contraTrialStr));
        eaContra.statementMemory.addExprToMemoryBlock(sp("(=[10,it_0_lev_2_3])"), eaContra.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaContra.statementMemory.addExprToMemoryBlock(sp("(=[15,it_0_lev_5_8])"), eaContra.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaContra.body.intToBeProved.mint(gl::StatementKey{
            eaContra.body.nameMap.encode(sp("(fold[1,3,4,5,13,2,10,15])")), mContra });
        fileAdmKey(eaContra.body, "(in2[u_10,u_15,marker])", sp("main"));
        eaContra.body.mutatedThisBurst = false;
        eaContra.integrationProcessor.demandGoalEqualityIntroductions(eaContra.body);
        ASSERT_FALSE(eaContra.body.mutatedThisBurst);

        // `skip_eq_classes` skips demandGoalEqualityIntroductions cleanly.
        gl::tests::ProverFixture eaSkip("FTA");
        eaSkip.parameters.inference_engine = gl::InferenceEngine::hash;
        eaSkip.parameters.trackHistory = false;
        eaSkip.parameters.skip_eq_classes = true;
        eaSkip.body.isActive = true;
        eaSkip.body.level = 0;
        eaSkip.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mSkip = eaSkip.body.nameMap.encode(sp("main"));
        std::string orSkip, ruleSkip;
        makeEqIntroRule(eaSkip, "u_10", "u_15", orSkip, ruleSkip);
        holdEqIntroAtMain(eaSkip, ruleSkip);
        install(eaSkip, "(>[1,2](" + orSkip + "[1,2,u_11,u_10,u_15])(in2[1,2,u_13]))");
        eaSkip.body.intToBeProved.mint(gl::StatementKey{ eaSkip.body.nameMap.encode(sp("(g[1])")), mSkip });
        fileAdmKey(eaSkip.body, "(in2[u_10,u_15,marker])", sp("main"));
        eaSkip.body.mutatedThisBurst = false;
        eaSkip.integrationProcessor.demandGoalEqualityIntroductions(eaSkip.body);
        ASSERT_FALSE(eaSkip.body.mutatedThisBurst);
    }

    // Case F: Integration trial variable-copy deposit + I-407 distinct-binding collision guard:
    // When `(=[10,15])` puts `10` and `15` in the same class at `S_trial`, `demandGoalEqualityIntroductions`
    // rejects cross-colliding `15`/`10` mates under I-407, deposits `(=[10,10_copy])` and
    // `(=[15,15_copy])` inside `S_trial`, and stages `(or[10_copy,15_copy,11,10,15])` at `S_trial`.
    {
        gl::tests::ProverFixture eaDistinct("FTA");
        eaDistinct.parameters.inference_engine = gl::InferenceEngine::hash;
        eaDistinct.parameters.trackHistory = false;
        eaDistinct.body.isActive = true;
        eaDistinct.body.level = 0;
        eaDistinct.body.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        const gl::NameId mDistinct = eaDistinct.body.nameMap.encode(sp("main"));
        const gl::NameId trialDistinct = eaDistinct.body.nameMap.encodePush(
            mDistinct, sp("integration_int_0_lev_5_23_int_0_lev_5_24"));
        const std::string trialDistinctStr = eaDistinct.body.nameMap.decode(trialDistinct);

        std::string orDistinct, ruleDistinct;
        makeEqIntroRule(eaDistinct, "u_10", "u_15", orDistinct, ruleDistinct);
        holdEqIntroAtScope(eaDistinct, ruleDistinct, gl::StrSpan(trialDistinctStr));
        install(eaDistinct,
            "(>[1,2](" + orDistinct + "[1,2,u_11,u_10,u_15])(in2[1,2,u_int_0_lev_5_23]))",
            gl::StrSpan(trialDistinctStr));

        eaDistinct.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"),
            eaDistinct.body, -1, 0, lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaDistinct.statementMemory.addExprToMemoryBlock(sp("(=[10,15])"),
            eaDistinct.body, -1, 0, lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(trialDistinctStr), false);
        eaDistinct.body.intToBeProved.mint(gl::StatementKey{
            eaDistinct.body.nameMap.encode(sp("(fold[1,3,4,5,13,2,10,15])")), mDistinct });
        fileAdmKey(eaDistinct.body, "(in2[u_10,u_15,marker])", sp("main"));

        eaDistinct.body.mutatedThisBurst = false;
        eaDistinct.integrationProcessor.demandGoalEqualityIntroductions(eaDistinct.body);
        ASSERT_TRUE(eaDistinct.body.mutatedThisBurst);

        const std::string collidedInst = "(" + orDistinct + "[15,10,11,10,15])";
        const gl::NameId collidedId = eaDistinct.body.nameMap.lookup(gl::StrSpan(collidedInst));
        if (collidedId != 0) {
            ASSERT_EQ(eaDistinct.body.equalityIntroductionRequests.lookup(
                gl::packStatementKey(collidedId, trialDistinct)), 0);
        }
        const std::string copyInst = "(" + orDistinct + "[10_copy,15_copy,11,10,15])";
        const gl::NameId copyInstId = eaDistinct.body.nameMap.lookup(gl::StrSpan(copyInst));
        ASSERT_NE(copyInstId, 0);
        ASSERT_NE(eaDistinct.body.equalityIntroductionRequests.lookup(
            gl::packStatementKey(copyInstId, trialDistinct)), 0);
        const gl::NameId copy10EqId = eaDistinct.body.nameMap.lookup(sp("(=[10,10_copy])"));
        const gl::NameId copy15EqId = eaDistinct.body.nameMap.lookup(sp("(=[15,15_copy])"));
        ASSERT_NE(copy10EqId, 0);
        ASSERT_NE(copy15EqId, 0);
        ASSERT_NE(eaDistinct.body.intKnownStatements.find(gl::StatementKey{ copy10EqId, trialDistinct }), nullptr);
        ASSERT_NE(eaDistinct.body.intKnownStatements.find(gl::StatementKey{ copy15EqId, trialDistinct }), nullptr);
    }
}

TEST(goal_demand, prepare_goal_rule_implication_reductios_opens_missing_named_implication) {
    // Positive W_mem-shaped case: visible rule (AnchorFTA, zzsubset[9,1], in[10,9] => zzhasmin[1,4,9])
    // missing only the ground named positive implication zzsubset[10,1] opens contradiction_(zzsubset[10,1]).
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");

        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const std::string contraScope = "main_boundary_contradiction_(zzsubset[10,1])";
        const gl::NameId contraId = ea.body.nameMap.lookup(gl::StrSpan(contraScope));
        ASSERT_NE(contraId, 0);
        ASSERT_NE(ea.body.lbMemory.contradictionScopes.find(static_cast<int64_t>(contraId)), nullptr);
        ASSERT_NE(gl::lookupStatementFlags(
            ea.body.intKnownStatements, ea.body.nameMap,
            sp("!(zzsubset[10,1])"), gl::StrSpan(contraScope)), nullptr);

        // Idempotent on second quiescence pass.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // Equivalence-class matching on the satisfied atomic premise: (in[9,10_eq]) + (=[10,10_eq]).
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");

        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10_eq])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(=[10,10_eq])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzsubset[10,1])")), 0);
    }

    // Negative cases: numbered/non-implication missing slots, unsatisfied side premise,
    // already-known target, inside contradiction scope, and parameter/engine guardrails.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzand"] =
            gl::LogicalEntity("and", { "(in[u_1,u_2])", "(in[u_2,u_1])" }, "(zzand[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["implication9999"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(implication9999[u_1,u_2])", 2);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzand[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](implication9999[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });

        // Side premise (in[*,10]) missing -> no reductio.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // With side premise present, zzand/implication9999 must not fire; only zzsubset would,
        // so add (zzsubset[10,1]) already known and verify nothing opens.
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(zzsubset[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Fresh scope test for skip_eq_classes / ban_disintegration / compressor_mode / join / contradiction scope.
        gl::tests::ProverFixture eaGuard("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(eaGuard.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(eaGuard.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        eaGuard.supportingRuleCompiler.compileDisintegrationPackages();
        eaGuard.parameters.trackHistory = false;
        eaGuard.body.isActive = true;
        eaGuard.body.level = 0;
        const gl::NameId guardMain = eaGuard.body.nameMap.encode(sp("main"));
        install(eaGuard,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");
        eaGuard.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), eaGuard.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaGuard.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10])"), eaGuard.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        const gl::NameId contraGoalScope = eaGuard.body.nameMap.encodePush(
            guardMain, sp("contradiction_!(zzhasmin[1,4,10])"));
        eaGuard.body.intToBeProved.mint(gl::StatementKey{
            eaGuard.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), contraGoalScope });
        eaGuard.body.mutatedThisBurst = false;
        eaGuard.integrationProcessor.prepareGoalRuleImplicationReductios(eaGuard.body);
        ASSERT_FALSE(eaGuard.body.mutatedThisBurst);

        // Move open goal to main and verify skip_eq_classes, ban_disintegration, compressor_mode, join guards.
        eaGuard.body.intToBeProved.mint(gl::StatementKey{
            eaGuard.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), guardMain });
        eaGuard.parameters.skip_eq_classes = true;
        eaGuard.integrationProcessor.prepareGoalRuleImplicationReductios(eaGuard.body);
        ASSERT_FALSE(eaGuard.body.mutatedThisBurst);
        eaGuard.parameters.skip_eq_classes = false;

        eaGuard.parameters.ban_disintegration = true;
        eaGuard.integrationProcessor.prepareGoalRuleImplicationReductios(eaGuard.body);
        ASSERT_FALSE(eaGuard.body.mutatedThisBurst);
        eaGuard.parameters.ban_disintegration = false;

        eaGuard.parameters.compressor_mode = true;
        eaGuard.integrationProcessor.prepareGoalRuleImplicationReductios(eaGuard.body);
        ASSERT_FALSE(eaGuard.body.mutatedThisBurst);
        eaGuard.parameters.compressor_mode = false;

        eaGuard.parameters.inference_engine = gl::InferenceEngine::join;
        eaGuard.integrationProcessor.prepareGoalRuleImplicationReductios(eaGuard.body);
        ASSERT_FALSE(eaGuard.body.mutatedThisBurst);
    }

    // Hardened edge cases: (a) unbound Depth-1 named implication slots bound only
    // via a side premise (`in2[10, 11, 1]`) or a side equality (`=[9, 13]`) must
    // NOT open reductios (`D-1184`, preventing
    // existential witness fan-out), and (b) a non-main open goal scope with a local
    // anchor-numeral equality `(=[a_local, 4])` still unifies the main-scope anchor
    // at g.scopeId and opens a head-and-anchor-bound Depth-1 named implication.
    {
        gl::tests::ProverFixture eaEdge("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(eaEdge.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(eaEdge.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        eaEdge.supportingRuleCompiler.compileDisintegrationPackages();

        eaEdge.parameters.trackHistory = false;
        eaEdge.body.isActive = true;
        eaEdge.body.level = 0;
        const gl::NameId mainId = eaEdge.body.nameMap.encode(sp("main"));
        const gl::NameId branchId = eaEdge.body.nameMap.encodePush(mainId, sp("ordis_(or0[1,2])_((a))"));
        const std::string branchName = eaEdge.body.nameMap.decode(branchId);

        // Rule A: anchor arg 4 vs local equality `(=[a_local, 4])` at branchId, plus
        // unbound `zzsubset[11, 1]` whose arg 11 is bound only by `(in2[10, 11, 1])`.
        install(eaEdge,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in2[10,11,1])(>[](zzsubset[11,1])(zzhasmin[1,4,9]))))");
        // Rule B: unbound `zzsubset[13, 1]` whose arg 13 is bound only by `(=[9, 13])`.
        install(eaEdge,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,13](=[9,13])(>[](zzsubset[13,1])(zzhasmin[1,4,9]))))");

        const int lv[1] = { 0 };
        eaEdge.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), eaEdge.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaEdge.statementMemory.addExprToMemoryBlock(
            sp("(=[a_local,4])"), eaEdge.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan(branchName), false);
        eaEdge.statementMemory.addExprToMemoryBlock(
            sp("(in2[10_v,11_v,1])"), eaEdge.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan(branchName), false);

        eaEdge.body.intToBeProved.mint(gl::StatementKey{
            eaEdge.body.nameMap.encode(sp("(zzhasmin[1,a_local,10_v])")), branchId });

        eaEdge.body.mutatedThisBurst = false;
        eaEdge.integrationProcessor.prepareGoalRuleImplicationReductios(eaEdge.body);
        ASSERT_FALSE(eaEdge.body.mutatedThisBurst);

        const std::string contraFromSide = branchName + "_boundary_contradiction_(zzsubset[11_v,1])";
        const std::string contraFromEq = branchName + "_boundary_contradiction_(zzsubset[10_v,1])";
        ASSERT_EQ(eaEdge.body.nameMap.lookup(gl::StrSpan(contraFromSide)), 0);
        ASSERT_EQ(eaEdge.body.nameMap.lookup(gl::StrSpan(contraFromEq)), 0);

        // Rule C: head-and-anchor-bound Depth-1 `zzsubset[9, 1]` at branchId with
        // local anchor-numeral equality `(=[a_local, 4])` opens cleanly.
        install(eaEdge,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");
        eaEdge.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10_v])"), eaEdge.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan(branchName), false);

        eaEdge.body.mutatedThisBurst = false;
        eaEdge.integrationProcessor.prepareGoalRuleImplicationReductios(eaEdge.body);
        ASSERT_TRUE(eaEdge.body.mutatedThisBurst);
        ASSERT_EQ(eaEdge.body.nameMap.lookup(gl::StrSpan(contraFromSide)), 0);
        ASSERT_NE(eaEdge.body.nameMap.lookup(gl::StrSpan(contraFromEq)), 0);
        ASSERT_NE(gl::lookupStatementFlags(
            eaEdge.body.intKnownStatements, eaEdge.body.nameMap,
            sp("!(zzsubset[10_v,1])"), gl::StrSpan(contraFromEq)), nullptr);
    }
}

TEST(goal_demand, prepare_goal_rule_implication_reductios_two_hop_and_depth1_priority) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();

    // Positive 2-hop chain: zzdiv goal <- zzbez (existence subgoal) <- zzcoprime (named implication).
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        // Hop 1 (G4-83 shape): zzbez[1,4,5,6,9,10], in3[10,11,12,5], preorder[1,5,9,12] => zzdiv[1,5,9,11]
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](zzbez[1,4,5,6,9,10])(>[11,12](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        // Hop 2 (G3-87 shape): in[9,1], in[10,1], zzcoprime[1,2,3,5,9,10] => zzbez[1,4,5,6,9,10]
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,9,10])))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[10,11,12,5])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(preorder[1,5,9,12])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,9,11])")), mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        const std::string contraScope = "main_boundary_contradiction_(zzcoprime[1,2,3,5,9,10])";
        const gl::NameId contraId = ea.body.nameMap.lookup(gl::StrSpan(contraScope));
        ASSERT_NE(contraId, 0);
        ASSERT_NE(ea.body.lbMemory.contradictionScopes.find(static_cast<int64_t>(contraId)), nullptr);
        ASSERT_NE(gl::lookupStatementFlags(
            ea.body.intKnownStatements, ea.body.nameMap,
            sp("!(zzcoprime[1,2,3,5,9,10])"), gl::StrSpan(contraScope)), nullptr);
        // Intermediate subgoal itself must not be opened as a reductio.
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzbez[1,4,5,6,9,10])")), 0);

        // Idempotent on second call.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // Depth-1 priority: when both depth-1 (zzsubset) and depth-2 (zzbez -> zzcoprime) match,
    // depth 1 runs first; only when depth 1 opens nothing new does depth 2 open zzcoprime.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in[11,1])(>[](zzsubset[9,1])(zzdiv[1,5,9,11]))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](zzbez[1,4,5,6,9,10])(>[11,12](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,9,10])))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[11,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[10,11,12,5])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(preorder[1,5,9,12])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,9,11])")), mainId });

        // Pass 1 opens only depth-1 zzsubset[9,1].
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzsubset[9,1])")), 0);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,10])")), 0);

        // Pass 2 sees depth 1 already prepared, so depth 2 falls back and opens zzcoprime.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,10])")), 0);
    }

    // Negative guardrails: missing side premise on hop 2, already-known intermediate subgoal,
    // and atomic missing hop-1 premise must not chain into depth 2.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        // Atomic missing premise in2[1,9,10] at hop 1 has all args grounded by satisfied
        // side premises (in3, preorder) and hop 2 has satisfied side premise (in[9,1]), so
        // isPositiveCompoundCore is the sole guardrail preventing depth-2 chaining.
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11,12](in2[1,9,10])(>[](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](in[9,1])(>[](zzcoprime[1,2,3,5,9,10])(in2[1,9,10]))))");
        // Compound subgoal zzbez missing side premise (in[10,1]) at hop 2.
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](zzbez[1,4,5,6,9,10])(>[11,12](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,9,10])))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[10,11,12,5])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(preorder[1,5,9,12])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,9,11])")), mainId });

        // Missing (in[10,1]) blocks hop 2 even though in2[1,9,10] is missing at hop 1.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Add (in[10,1]) AND make zzbez already known -> already-known subgoal must not chain.
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(zzbez[1,4,5,6,9,10])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }
}

TEST(goal_demand, prepare_goal_rule_implication_reductios_skips_negated_and_unbound_depth2) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();

    // Case 1: Negated depth-1 named implication already known at v=main must not open.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,10])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("!(zzsubset[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzsubset[10,1])")), 0);
    }

    // Case 2: Negated depth-1 intermediate subgoal already known at v=main must not chain to depth 2.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])", "(in[1,u_5])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](zzbez[1,4,5,6,9,10])(>[11,12](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,9,10])))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[10,11,12,5])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(preorder[1,5,9,12])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("!(zzbez[1,4,5,6,9,10])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,9,11])")), mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,10])")), 0);
    }

    // Case 3: Depth-2 missing named implication with a variable bound only by a side premise
    // must not open; once a head-and-anchor-bound depth-2 rule is present, only the bound one opens.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])", "(in[1,u_5])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const int lv[1] = { 0 };

        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](zzbez[1,4,5,6,9,10])(>[11,12](in3[10,11,12,5])(>[](preorder[1,5,9,12])(zzdiv[1,5,9,11])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[13](in[13,1])(>[](zzcoprime[1,2,3,5,9,13])(zzbez[1,4,5,6,9,10]))))))");

        ea.statementMemory.addExprToMemoryBlock(
            sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[9,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[10,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in[13,1])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(in3[10,11,12,5])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(
            sp("(preorder[1,5,9,12])"), ea.body, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,9,11])")), mainId });

        // With only the unbound depth-2 rule installed, nothing opens.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,13])")), 0);

        // Add the head-and-anchor-bound depth-2 rule; only zzcoprime[1,2,3,5,9,10] opens.
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,9,10])))))");
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,10])")), 0);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,13])")), 0);
    }
}

TEST(goal_demand, prepare_goal_rule_implication_reductios_requires_bridged_depth1_subgoals) {
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    const int lv[1] = { 0 };
    const auto setupFixture = [](gl::tests::ProverFixture& ea) -> gl::NameId {
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcoprime"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcoprime[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzbez"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])", "(in[1,u_5])" },
                "(zzbez[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzdiv"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" },
                "(zzdiv[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        return ea.body.nameMap.encode(sp("main"));
    };

    // Case 1: Goal-disconnected Depth-1 subgoal (no non-anchor variable shared with head) is blocked.
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,5])(>[12](strictOrder[1,4,12,10])(>[](zzbez[1,4,5,6,10,11])(zzdiv[1,5,7,12])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,7,9])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,11,10])")), 0);
    }

    // Case 2: Single-head-variable Depth-1 subgoal (head \ miss is empty) is blocked.
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,5])(>[](zzbez[1,4,5,6,10,11])(>[](preorder[1,4,7,9])(zzdiv[1,5,7,10])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,7,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,7,10])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,11,10])")), 0);
    }

    // Case 3a: Isolated hasSingleton failure (bridgesToOtherHead == true via 12,
    // while 9 repeats inside in3[9,9,11,12] and appears in no other literal,
    // proving literalOccurrenceCount counts each literal at most once).
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11,12](in3[9,9,11,12])(>[](zzbez[1,4,5,6,10,11])(zzdiv[1,5,10,12]))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,9,11,12])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,10,12])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,11,10])")), 0);
    }

    // Case 3b: Isolated bridgesToOtherHead failure (in3[10,11,13,5] has zero singletons
    // because 10, 11, and 13 each occur in >= 2 non-anchor literals, yet it omits 12 in head \ miss).
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[10,11,13](in3[10,11,13,5])(>[](in2[13,10,3])(>[12](preorder[1,4,6,12])(>[](zzbez[1,4,5,6,10,11])(zzdiv[1,5,10,12]))))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[10,11,13,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[13,10,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,6,12])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,10,12])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,11,10])")), 0);
    }

    // Case 3c: Multi-unbound-variable missSlot where only one unbound variable (11) is
    // bridged via in3[12,11,10,5] while the second (14) only appears in in2[10,14,3].
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzcop3"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" },
                "(zzcop3[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsub3"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" },
                "(zzsub3[u_1,u_2,u_3,u_4])", 4);
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[10,11,12](in3[12,11,10,5])(>[14](in2[10,14,3])(>[](zzsub3[1,10,11,14])(zzdiv[1,5,10,12])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in[9,1])(>[](zzcop3[1,9,10,11])(zzsub3[1,9,10,11]))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[12,11,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[10,14,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,10,12])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcop3[1,10,11,14])")), 0);
    }

    // Case 4: Bridged Euclid's lemma (singleton 13 only in non-binding premise in3[12,13,11,5]) is allowed.
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,13,11,5])(>[](zzbez[1,4,5,6,10,12])(zzdiv[1,5,12,9])))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[12,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[12,13,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,12,9])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,12,10])")), 0);
    }

    // Case 5: Head-and-anchor-bound 1-variable Depth-1 subgoal is allowed directly.
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[](zzbez[1,4,5,6,7,9])(zzdiv[1,5,7,9]))))");
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(>[10](in[10,1])(>[](zzcoprime[1,2,3,5,9,10])(zzbez[1,4,5,6,10,9])))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[7,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[9,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,7,9])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,9,7])")), 0);
    }

    // Case 6: Unanchored rules (anchorIdx == -1) with u_-prefixed constants:
    // goal-disconnected subgoal is blocked, then bridged Euclid rule opens zzcoprime.
    {
        gl::tests::ProverFixture ea("FTA");
        const gl::NameId mainId = setupFixture(ea);
        install(ea,
            "(>[9,10,11](in3[9,10,11,u_5])(>[12](strictOrder[u_1,u_4,12,10])(>[](zzbez[u_1,u_4,u_5,u_6,10,11])(zzdiv[u_1,u_5,u_7,12]))))");
        install(ea,
            "(>[9](in[9,u_1])(>[10](in[10,u_1])(>[](zzcoprime[u_1,u_2,u_3,u_5,9,10])(zzbez[u_1,u_4,u_5,u_6,10,9]))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[9,10,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,7,9])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,11,10])")), 0);

        install(ea,
            "(>[9,10,11](in3[9,10,11,u_5])(>[12,13](in3[12,13,11,u_5])(>[](zzbez[u_1,u_4,u_5,u_6,10,12])(zzdiv[u_1,u_5,12,9]))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in[12,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[12,13,11,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzdiv[1,5,12,9])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzcoprime[1,2,3,5,12,10])")), 0);
    }
}

// In an induction block with a typed equality goal (such as set/relation equality),
// live open `_if_` scopes below the goal's scope open extensionality `implication`
// subproofs on demand during Phase 3 (`prepareTypedEqualityGoalsInIfScopes`),
// skipping `(1)`-typed equalities, non-induction blocks, already-known equalities,
// ignored/restricted scopes, and unrelated sibling branches.
TEST(goal_demand, typed_equality_goals_open_extensionality_subproofs_in_if_scopes) {
    const auto findChild = [](gl::tests::ProverFixture& ea,
                              const std::vector<std::string>& keys) -> gl::Memory* {
        gl::Memory* m = &ea.body;
        for (const std::string& key : keys) {
            m = ea.simpleMapStore.findChild(m, key);
            if (m == nullptr) return nullptr;
        }
        return m;
    };

    const std::string kSetRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](interval[1,4,2,9,10])"
        "(>[11](interval[1,4,2,9,11])(=[10,11]))))";

    // Positive opening + idempotence + negative scope guardrails on set-typed `=`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.proofGridBuilder.addTheoremToMemory(kSetRow, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* setLB = findChild(ea, {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(interval[1,4,2,9,10])",
            "(interval[1,4,2,9,11])"
        });
        ASSERT_TRUE(setLB != nullptr);
        const gl::LogicalEntity* typed = ea.definitions.typedEqualityEntity(sp("P(1)"));
        ASSERT_TRUE(typed != nullptr);
        const std::string compact =
            gl::extractExpressionSpan(gl::StrSpan(typed->elements[0])).toStdString();

        const gl::NameId mainId = setLB->nameMap.encode(sp("main"));
        const gl::NameId orBranch = setLB->nameMap.encodePush(mainId, sp("ordis_(p[1])_((q[1]))"));
        const gl::NameId liveIf = setLB->nameMap.encodePush(orBranch, sp("if_(in[1,2])_shot_(r[1])"));
        const gl::NameId noIndIf = setLB->nameMap.encodePush(mainId, sp("if_(in[3,2])_shot_(s[1])"));
        const gl::NameId wipedIf = setLB->nameMap.encodePush(mainId, sp("if_(in[4,2])_shot_(w[1])"));
        const gl::NameId trialScope = setLB->nameMap.encodePush(mainId, sp("integration_test"));
        const gl::NameId trialIf = setLB->nameMap.encodePush(trialScope, sp("if_(in[5,2])_shot_(u[1])"));
        ea.canonicalizer.initializeCanonicalScope(*setLB, orBranch);
        ea.canonicalizer.initializeCanonicalScope(*setLB, liveIf);
        ea.canonicalizer.initializeCanonicalScope(*setLB, noIndIf);
        ea.canonicalizer.initializeCanonicalScope(*setLB, wipedIf);
        ea.canonicalizer.initializeCanonicalScope(*setLB, trialScope);
        ea.canonicalizer.initializeCanonicalScope(*setLB, trialIf);
        setLB->pendingWipeScopes.mint(wipedIf);

        // Non-induction block (`recursionAuxyImplId == 0`) opens nothing.
        setLB->isActive = true;
        setLB->recursionAuxyImplId = 0;
        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_FALSE(setLB->mutatedThisBurst);
        const std::string liveIfName = setLB->nameMap.decode(liveIf);
        const std::string fwdPayload = "(" + compact + "[10,11])";
        const std::string revPayload = "(" + compact + "[11,10])";
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(liveIfName + "_boundary_" + fwdPayload)), 0);

        // Induction block opens both subset implication subproofs under live `_if_` scopes,
        // while skipping pending-wipe and integration-trial `_if_` scopes.
        setLB->recursionAuxyImplId = 1;
        setLB->pendingWipeScopes.mint(noIndIf);
        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_TRUE(setLB->mutatedThisBurst);
        ASSERT_NE(setLB->nameMap.lookup(gl::StrSpan(liveIfName + "_boundary_" + fwdPayload)), 0);
        ASSERT_NE(setLB->nameMap.lookup(gl::StrSpan(liveIfName + "_boundary_" + revPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(liveIfName + "_boundary_contradiction_!" + fwdPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(liveIfName + "_boundary_contradiction_!" + revPayload)), 0);
        const std::string wipedIfName = setLB->nameMap.decode(wipedIf);
        const std::string trialIfName = setLB->nameMap.decode(trialIf);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(wipedIfName + "_boundary_" + fwdPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(trialIfName + "_boundary_" + fwdPayload)), 0);

        // Second call is idempotent (`mutatedThisBurst` remains false, counters unchanged).
        const int32_t scopesAfter = setLB->nameMap.nodes->size();
        const int32_t prepAfter = setLB->integrationPrepared.count();
        const int32_t piAfter = setLB->startIntPi;
        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_FALSE(setLB->mutatedThisBurst);
        ASSERT_EQ(setLB->nameMap.nodes->size(), scopesAfter);
        ASSERT_EQ(setLB->integrationPrepared.count(), prepAfter);
        ASSERT_EQ(setLB->startIntPi, piAfter);
    }

    // Skips `(1)`-typed digit equalities even inside a live induction `_if_` scope.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        const std::string kDigitRow =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(=[9,10])))";
        ea.proofGridBuilder.addTheoremToMemory(kDigitRow, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* digitLB = findChild(ea, { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[9,10,3])" });
        ASSERT_TRUE(digitLB != nullptr);
        digitLB->isActive = true;
        digitLB->recursionAuxyImplId = 1;
        const gl::NameId mainId = digitLB->nameMap.encode(sp("main"));
        const gl::NameId liveIf = digitLB->nameMap.encodePush(mainId, sp("if_(in[1,2])_shot_(d[1])"));
        ea.canonicalizer.initializeCanonicalScope(*digitLB, liveIf);
        digitLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*digitLB);
        ASSERT_FALSE(digitLB->mutatedThisBurst);
    }

    // Skips already-known `=` goals and `_if_` scopes in unrelated sibling branches.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.proofGridBuilder.addTheoremToMemory(kSetRow, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* setLB = findChild(ea, {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(interval[1,4,2,9,10])",
            "(interval[1,4,2,9,11])"
        });
        ASSERT_TRUE(setLB != nullptr);
        const gl::LogicalEntity* typed = ea.definitions.typedEqualityEntity(sp("P(1)"));
        ASSERT_TRUE(typed != nullptr);
        const std::string compact =
            gl::extractExpressionSpan(gl::StrSpan(typed->elements[0])).toStdString();
        const std::string fwdPayload = "(" + compact + "[10,11])";

        setLB->isActive = true;
        setLB->recursionAuxyImplId = 1;
        const gl::NameId mainId = setLB->nameMap.encode(sp("main"));
        const gl::NameId eqId = setLB->nameMap.encode(sp("(=[10,11])"));
        // Replace the `main` goal with a goal inside `branchA`, and place `_if_` in sibling `branchB`.
        setLB->intToBeProved.eraseSet(gl::StatementKey{ eqId, mainId });
        const gl::NameId branchA = setLB->nameMap.encodePush(mainId, sp("ordis_(p[1])_((q[1]))"));
        const gl::NameId branchB = setLB->nameMap.encodePush(mainId, sp("ordis_(p[1])_((r[1]))"));
        const gl::NameId ifInA = setLB->nameMap.encodePush(branchA, sp("if_(in[6,2])_shot_(a[1])"));
        const gl::NameId ifInB = setLB->nameMap.encodePush(branchB, sp("if_(in[7,2])_shot_(b[1])"));
        ea.canonicalizer.initializeCanonicalScope(*setLB, branchA);
        ea.canonicalizer.initializeCanonicalScope(*setLB, branchB);
        ea.canonicalizer.initializeCanonicalScope(*setLB, ifInA);
        ea.canonicalizer.initializeCanonicalScope(*setLB, ifInB);
        setLB->intToBeProved.assignSet(gl::StatementKey{ eqId, branchA }, nullptr, 0);

        const int lv[1] = { 0 };
        // Mark `(=[10,11])` known inside `branchA` (so `ifInA` skips already-known `=`),
        // while `ifInB` in sibling `branchB` must not receive `branchA`'s goal.
        ea.statementMemory.addExprToMemoryBlock(
            sp("(=[10,11])"), *setLB, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, gl::StrSpan(setLB->nameMap.decode(branchA)), false);
        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_FALSE(setLB->mutatedThisBurst);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(setLB->nameMap.decode(ifInA) + "_boundary_" + fwdPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(setLB->nameMap.decode(ifInB) + "_boundary_" + fwdPayload)), 0);
    }
}

// Covers blocking findings 1 & 2 for `prepareTypedEqualityGoalsInIfScopes`:
// resolves equality types at the goal's own scope rather than the `_if_` scope
// (preventing `scopeGoalArgLabel` crashes on non-block variables inside
// subproofs), respects `I-330` goal shadowing (`innermostGoalScope`), and
// skips `_if_` scopes inside contradiction or `_hypo_` subtrees.
TEST(goal_demand, typed_equality_goals_in_if_scopes_respect_goal_scope_typing_and_shadowing) {
    const auto findChild = [](gl::tests::ProverFixture& ea,
                              const std::vector<std::string>& keys) -> gl::Memory* {
        gl::Memory* m = &ea.body;
        for (const std::string& key : keys) {
            m = ea.simpleMapStore.findChild(m, key);
            if (m == nullptr) return nullptr;
        }
        return m;
    };

    const std::string kSetRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](interval[1,4,2,9,10])"
        "(>[11](interval[1,4,2,9,11])(=[10,11]))))";

    // Finding 1: subproof-scoped equality with `repl_lev_...` non-block variables
    // types against the goal's subproof scope (both `(1)` skip and `P(1)` open).
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.proofGridBuilder.addTheoremToMemory(kSetRow, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* setLB = findChild(ea, {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(interval[1,4,2,9,10])",
            "(interval[1,4,2,9,11])"
        });
        ASSERT_TRUE(setLB != nullptr);
        const gl::LogicalEntity* typed = ea.definitions.typedEqualityEntity(sp("P(1)"));
        ASSERT_TRUE(typed != nullptr);
        const std::string compact =
            gl::extractExpressionSpan(gl::StrSpan(typed->elements[0])).toStdString();

        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).emplace(
            "ifEqTestIntervalSubproof",
            gl::LogicalEntity("implication",
                { "(interval[u_1,u_2,u_3,u_4,1])", "(interval[u_1,u_2,u_3,u_4,2])", "(=[1,2])" },
                "(ifEqTestIntervalSubproof[u_1,u_2,u_3,u_4])", 4));
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).emplace(
            "ifEqTestBoundSubproof",
            gl::LogicalEntity("implication",
                { "(in[5,u_1])", "(=[6,7])" },
                "(ifEqTestBoundSubproof[u_1])", 1));
        gl::CompiledDefinitionFixture::sync(ea.definitions);

        setLB->isActive = true;
        setLB->recursionAuxyImplId = 1;
        const gl::NameId mainId = setLB->nameMap.encode(sp("main"));
        const gl::NameId setSubproof =
            setLB->nameMap.encodePush(mainId, sp("(ifEqTestIntervalSubproof[1,4,2,9])"));
        const gl::NameId boundSubproof =
            setLB->nameMap.encodePush(mainId, sp("(ifEqTestBoundSubproof[10])"));
        const gl::NameId setIf =
            setLB->nameMap.encodePush(setSubproof, sp("if_(in[1,2])_shot_(s[1])"));
        const gl::NameId boundIf =
            setLB->nameMap.encodePush(boundSubproof, sp("if_(in[1,2])_shot_(b[1])"));
        ea.canonicalizer.initializeCanonicalScope(*setLB, setSubproof);
        ea.canonicalizer.initializeCanonicalScope(*setLB, boundSubproof);
        ea.canonicalizer.initializeCanonicalScope(*setLB, setIf);
        ea.canonicalizer.initializeCanonicalScope(*setLB, boundIf);

        // Register goals using non-block variables so `scopeGoalArgLabel` runs.
        const gl::NameId setGoalId = setLB->nameMap.encode(sp("(=[repl_lev_3_0,repl_lev_3_1])"));
        const gl::NameId boundGoalId = setLB->nameMap.encode(sp("(=[repl_lev_3_4,repl_lev_3_5])"));
        setLB->intToBeProved.assignSet(gl::packStatementKey(setGoalId, setSubproof), nullptr, 0);
        setLB->intToBeProved.assignSet(gl::packStatementKey(boundGoalId, boundSubproof), nullptr, 0);

        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_TRUE(setLB->mutatedThisBurst);

        const std::string setIfName = setLB->nameMap.decode(setIf);
        const std::string boundIfName = setLB->nameMap.decode(boundIf);
        ASSERT_NE(setLB->nameMap.lookup(gl::StrSpan(
            setIfName + "_boundary_(" + compact + "[repl_lev_3_0,repl_lev_3_1])")), 0);
        ASSERT_NE(setLB->nameMap.lookup(gl::StrSpan(
            setIfName + "_boundary_(" + compact + "[repl_lev_3_1,repl_lev_3_0])")), 0);
        // `(1)`-typed subproof goal skips cleanly without opening anything under `boundIf`.
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(
            boundIfName + "_boundary_(" + compact + "[repl_lev_3_4,repl_lev_3_5])")), 0);
    }

    // Finding 2: `_if_` scopes inside a nested goal-holding subproof or inside a
    // contradiction scope do NOT inherit `main`'s typed equality goal.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.proofGridBuilder.addTheoremToMemory(kSetRow, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* setLB = findChild(ea, {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(interval[1,4,2,9,10])",
            "(interval[1,4,2,9,11])"
        });
        ASSERT_TRUE(setLB != nullptr);
        const gl::LogicalEntity* typed = ea.definitions.typedEqualityEntity(sp("P(1)"));
        ASSERT_TRUE(typed != nullptr);
        const std::string compact =
            gl::extractExpressionSpan(gl::StrSpan(typed->elements[0])).toStdString();
        const std::string fwdPayload = "(" + compact + "[10,11])";
        const std::string revPayload = "(" + compact + "[11,10])";

        setLB->isActive = true;
        setLB->recursionAuxyImplId = 1;
        const gl::NameId mainId = setLB->nameMap.encode(sp("main"));
        const gl::NameId nestedSubproof = setLB->nameMap.encodePush(
            mainId, gl::StrSpan("(=[10,11])_subproof_(" + fwdPayload + ")"));
        const gl::NameId subproofGoalId = setLB->nameMap.encode(sp("(in2[9,10,3])"));
        setLB->intToBeProved.assignSet(
            gl::packStatementKey(subproofGoalId, nestedSubproof), nullptr, 0);
        const gl::NameId subproofIf =
            setLB->nameMap.encodePush(nestedSubproof, sp("if_(in[1,2])_shot_(n[1])"));
        const gl::NameId negContra =
            setLB->nameMap.encodePush(mainId, sp("contradiction_!(in[1,2])"));
        const gl::NameId contraIf =
            setLB->nameMap.encodePush(negContra, sp("if_(in[3,2])_shot_(c[1])"));
        ea.canonicalizer.initializeCanonicalScope(*setLB, nestedSubproof);
        ea.canonicalizer.initializeCanonicalScope(*setLB, subproofIf);
        ea.canonicalizer.initializeCanonicalScope(*setLB, negContra);
        ea.canonicalizer.initializeCanonicalScope(*setLB, contraIf);

        setLB->mutatedThisBurst = false;
        ea.integrationProcessor.prepareTypedEqualityGoalsInIfScopes(*setLB);
        ASSERT_FALSE(setLB->mutatedThisBurst);

        const std::string subproofIfName = setLB->nameMap.decode(subproofIf);
        const std::string contraIfName = setLB->nameMap.decode(contraIf);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(subproofIfName + "_boundary_" + fwdPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(subproofIfName + "_boundary_" + revPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(contraIfName + "_boundary_" + fwdPayload)), 0);
        ASSERT_EQ(setLB->nameMap.lookup(gl::StrSpan(contraIfName + "_boundary_" + revPayload)), 0);
    }
}

TEST(goal_demand, quiescent_projection_witness_wakes_cross_scope_park) {
    const int lv[1] = { 0 };
    const auto addExistenceDef = [](gl::tests::ProverFixture& ea) {
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
        compiled["existence99"] = gl::LogicalEntity("existence",
            { "(in2[u_2,w1,u_3])" }, "(existence99[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    };
    // Positive + idempotency: cross-scope equality at `shotId` bridges an algebraic park
    // `(in2[rec,marker,f1])` at `main` into projection rule `(in2[1,2,f2]) -> (in[1,f2])`
    // at `shotId`, filing `(in2[rec,marker,f2])` at `shotId` and waking the source.
    {
        gl::tests::ProverFixture ea("FTA");
        addExistenceDef(ea);
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId shotId = ea.body.nameMap.encodePush(mainId, sp("if_(in[1,2])_shot_(s[1])"));
        const std::string shotName = ea.body.nameMap.decode(shotId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, shotId);

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,rec,f1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(=[f1,f2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(shotName), false);
        ea.canonicalizer.rebuildCanonicalScope(ea.body, shotId);

        ea.rejectedSources.updateRejectedMap(
            sp("(in2[rec,marker,f1])"), sp("(existence99[1,rec,f1])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        install(ea, "(>[1,2](in2[1,2,f2])(in[1,f2]))", gl::StrSpan(shotName));

        const gl::NameId goalId = ea.body.nameMap.encode(sp("(=[10,13])"));
        ea.body.intToBeProved.mint(gl::StatementKey{ goalId, shotId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_FALSE(ea.body.overallHashMemory.admissionMap.empty());
        ASSERT_FALSE(ea.body.sameIterationInternalMail.empty());

        // Second pass after mail drain (simulating a cap-blocked parked source
        // staying in rejectedMap) must not replay mail or mutate again.
        ea.body.sameIterationInternalMail.clear();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.sameIterationInternalMail.empty());
    }

    // Positive + negative for multi-argument atomic typing projection
    // `(in3[1,2,3,u_4]) -> (in[1,u_1])` waking parked `(in3[11,marker,7,4])` only when
    // `(in[11,1])` is still unknown.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        ea.statementMemory.addExprToMemoryBlock(sp("(existence1[1,11,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[11,marker,7,4])"), sp("(existence1[1,11,7,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        install(ea, "(>[2,3,5](in3[2,3,5,u_4])(in[2,u_1]))", sp("main"));
        const gl::NameId goalId = ea.body.nameMap.encode(sp("(=[11,7])"));
        ea.body.intToBeProved.mint(gl::StatementKey{ goalId, mainId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_FALSE(ea.body.overallHashMemory.admissionMap.empty());
        ASSERT_FALSE(ea.body.sameIterationInternalMail.empty());

        // When `(in[11,1])` is already known, skips without admitting.
        gl::tests::ProverFixture eaKnown("FTA");
        eaKnown.parameters.trackHistory = false;
        eaKnown.body.isActive = true;
        eaKnown.body.level = 0;
        const gl::NameId mainKnownId = eaKnown.body.nameMap.encode(sp("main"));
        eaKnown.canonicalizer.initializeCanonicalScope(eaKnown.body, mainKnownId);

        eaKnown.statementMemory.addExprToMemoryBlock(sp("(existence1[1,11,7,4])"), eaKnown.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaKnown.statementMemory.addExprToMemoryBlock(sp("(in[11,1])"), eaKnown.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        eaKnown.rejectedSources.updateRejectedMap(
            sp("(in3[11,marker,7,4])"), sp("(existence1[1,11,7,4])"),
            0, 1, lv, 1, eaKnown.body.overallHashMemory, eaKnown.body, sp("main"));
        install(eaKnown, "(>[2,3,5](in3[2,3,5,u_4])(in[2,u_1]))", sp("main"));
        const gl::NameId goalKnownId = eaKnown.body.nameMap.encode(sp("(=[11,7])"));
        eaKnown.body.intToBeProved.mint(gl::StatementKey{ goalKnownId, mainKnownId });

        eaKnown.body.mutatedThisBurst = false;
        eaKnown.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(eaKnown.body);
        ASSERT_FALSE(eaKnown.body.mutatedThisBurst);
        ASSERT_TRUE(eaKnown.body.overallHashMemory.admissionMap.empty());
    }

    // Negative (Model 3A): inside a live positive-product contradiction child scope
    // (`main_boundary_contradiction_(subset[10,1])`) not in `intToBeProved`, a parked
    // projection witness wakes strictly when the projected head's exact negation is
    // already known there, and stays parked when that negation is absent or inside a
    // `mintsNoWitness` numbered-implication reductio.
    {
        gl::tests::ProverFixture eaPos("FTA");
        addExistenceDef(eaPos);
        eaPos.parameters.trackHistory = false;
        eaPos.body.isActive = true;
        eaPos.body.level = 0;
        const gl::NameId mainId = eaPos.body.nameMap.encode(sp("main"));
        const gl::NameId contraId = eaPos.body.nameMap.encodePush(mainId, sp("contradiction_(subset[10,1])"));
        const std::string contraName = eaPos.body.nameMap.decode(contraId);
        eaPos.canonicalizer.initializeCanonicalScope(eaPos.body, mainId);
        eaPos.canonicalizer.initializeCanonicalScope(eaPos.body, contraId);
        eaPos.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,f0,9])"), eaPos.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, contraName, false);
        eaPos.statementMemory.addExprToMemoryBlock(sp("!(in[f0,1])"), eaPos.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, contraName, false);
        eaPos.rejectedSources.updateRejectedMap(
            sp("(in3[f0,marker,9,5])"), sp("(preorder[1,5,f0,9])"),
            0, 1, lv, 1, eaPos.body.overallHashMemory, eaPos.body, contraName);
        install(eaPos, "(>[2,3,5](in3[2,3,5,u_5])(in[2,u_1]))", sp("main"));
        eaPos.body.intToBeProved.mint(gl::StatementKey{ eaPos.body.nameMap.encode(sp("(hasMinimum[1,4,10])")), mainId });
        eaPos.body.mutatedThisBurst = false;
        eaPos.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(eaPos.body);
        ASSERT_TRUE(eaPos.body.mutatedThisBurst);
        ASSERT_FALSE(eaPos.body.overallHashMemory.admissionMap.empty());

        gl::tests::ProverFixture eaNoNeg("FTA");
        addExistenceDef(eaNoNeg);
        eaNoNeg.parameters.trackHistory = false;
        eaNoNeg.body.isActive = true;
        eaNoNeg.body.level = 0;
        const gl::NameId mainNoNeg = eaNoNeg.body.nameMap.encode(sp("main"));
        const gl::NameId contraNoNeg = eaNoNeg.body.nameMap.encodePush(mainNoNeg, sp("contradiction_(subset[10,1])"));
        const std::string contraNoNegName = eaNoNeg.body.nameMap.decode(contraNoNeg);
        eaNoNeg.canonicalizer.initializeCanonicalScope(eaNoNeg.body, mainNoNeg);
        eaNoNeg.canonicalizer.initializeCanonicalScope(eaNoNeg.body, contraNoNeg);
        eaNoNeg.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,f0,9])"), eaNoNeg.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, contraNoNegName, false);
        eaNoNeg.rejectedSources.updateRejectedMap(
            sp("(in3[f0,marker,9,5])"), sp("(preorder[1,5,f0,9])"),
            0, 1, lv, 1, eaNoNeg.body.overallHashMemory, eaNoNeg.body, contraNoNegName);
        install(eaNoNeg, "(>[2,3,5](in3[2,3,5,u_5])(in[2,u_1]))", sp("main"));
        eaNoNeg.body.intToBeProved.mint(gl::StatementKey{ eaNoNeg.body.nameMap.encode(sp("(hasMinimum[1,4,10])")), mainNoNeg });
        eaNoNeg.body.mutatedThisBurst = false;
        eaNoNeg.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(eaNoNeg.body);
        ASSERT_FALSE(eaNoNeg.body.mutatedThisBurst);
        ASSERT_TRUE(eaNoNeg.body.overallHashMemory.admissionMap.empty());

        gl::tests::ProverFixture eaNoMint("FTA");
        addExistenceDef(eaNoMint);
        eaNoMint.parameters.trackHistory = false;
        eaNoMint.body.isActive = true;
        eaNoMint.body.level = 0;
        const gl::NameId mainNoMint = eaNoMint.body.nameMap.encode(sp("main"));
        const gl::NameId implContra = eaNoMint.body.nameMap.encodePush(mainNoMint, sp("contradiction_!(implication12[1,2])"));
        const std::string implContraName = eaNoMint.body.nameMap.decode(implContra);
        eaNoMint.canonicalizer.initializeCanonicalScope(eaNoMint.body, mainNoMint);
        eaNoMint.canonicalizer.initializeCanonicalScope(eaNoMint.body, implContra);
        eaNoMint.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,f0,9])"), eaNoMint.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, implContraName, false);
        eaNoMint.statementMemory.addExprToMemoryBlock(sp("!(in[f0,1])"), eaNoMint.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, implContraName, false);
        eaNoMint.rejectedSources.updateRejectedMap(
            sp("(in3[f0,marker,9,5])"), sp("(preorder[1,5,f0,9])"),
            0, 1, lv, 1, eaNoMint.body.overallHashMemory, eaNoMint.body, implContraName);
        install(eaNoMint, "(>[2,3,5](in3[2,3,5,u_5])(in[2,u_1]))", sp("main"));
        eaNoMint.body.intToBeProved.mint(gl::StatementKey{ eaNoMint.body.nameMap.encode(sp("(hasMinimum[1,4,10])")), mainNoMint });
        eaNoMint.body.mutatedThisBurst = false;
        eaNoMint.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(eaNoMint.body);
        ASSERT_FALSE(eaNoMint.body.mutatedThisBurst);
        ASSERT_TRUE(eaNoMint.body.overallHashMemory.admissionMap.empty());
    }

    // Negative 1: when ground conclusion `(in[rec,f2])` is already known at `S_min`, skips.
    {
        gl::tests::ProverFixture ea("FTA");
        addExistenceDef(ea);
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId shotId = ea.body.nameMap.encodePush(mainId, sp("if_(in[1,2])_shot_(s[1])"));
        const std::string shotName = ea.body.nameMap.decode(shotId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, shotId);

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,rec,f1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(=[f1,f2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(shotName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[rec,f2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(shotName), false);
        ea.canonicalizer.rebuildCanonicalScope(ea.body, shotId);

        ea.rejectedSources.updateRejectedMap(
            sp("(in2[rec,marker,f1])"), sp("(existence99[1,rec,f1])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        install(ea, "(>[1,2](in2[1,2,f2])(in[1,f2]))", gl::StrSpan(shotName));

        const gl::NameId goalId = ea.body.nameMap.encode(sp("(=[10,13])"));
        ea.body.intToBeProved.mint(gl::StatementKey{ goalId, shotId });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.empty());
    }

    // Negative 2: empty `intToBeProved` skips without admitting anything.
    {
        gl::tests::ProverFixture ea("FTA");
        addExistenceDef(ea);
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[rec,marker,f1])"), sp("(existence99[1,rec,f1])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        install(ea, "(>[1,2](in2[1,2,f1])(in[1,f1]))", sp("main"));

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.empty());
    }
}

TEST(goal_demand, quiescent_unconnected_relation_wakes_park_with_commutative_twin_and_guards) {
    const int lv[1] = { 0 };
    const auto addExistenceDef = [](gl::tests::ProverFixture& ea) {
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
        compiled["existence99"] = gl::LogicalEntity("existence",
            { "(in3[u_2,w1,u_3,u_4])" }, "(existence99[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    };
    const auto setupAnchorAndBase = [&](gl::tests::ProverFixture& ea, gl::Memory& anchorBlock,
                                        gl::NameId& mainIdOut, gl::NameId& subIdOut,
                                        std::string& subNameOut, const char* subSuffix) {
        addExistenceDef(ea);
        ea.parameters.trackHistory = false;
        ea.parameters.commutativeAnchorPositions[0] = 4;
        ea.parameters.commutativeAnchorPositions[1] = 5;
        ea.parameters.commutativeAnchorPositionCount = 2;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        ea.body.parentMemory = &anchorBlock;
        ea.body.anchorContext = &anchorBlock;
        ea.body.isActive = true;
        ea.body.level = 0;
        mainIdOut = ea.body.nameMap.encode(sp("main"));
        subIdOut = ea.body.nameMap.encodePush(mainIdOut, sp(subSuffix));
        subNameOut = ea.body.nameMap.decode(subIdOut);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainIdOut);
        ea.canonicalizer.initializeCanonicalScope(ea.body, subIdOut);
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[f0,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    };

    // Positive: parked `(in3[2,marker,f0,4])` matches `(in3[9,10,11,4])` via the
    // declared-commutative twin `(in3[marker,2,f0,4])` when `(strictOrder[1,4,2,f0])`
    // is known at `subId` and the rule fails D-370 strictly on (7) (`preorder[1,4,6,9]`).
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,2,f0])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.count() > admBefore);
        ASSERT_FALSE(ea.body.sameIterationInternalMail.empty());

        // Idempotent: a second quiescent pass without admission growth does not replay.
        ea.body.sameIterationInternalMail.clear();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.sameIterationInternalMail.empty());
    }

    // Negative 1: missing `(strictOrder[1,4,2,f0])` premise stays parked.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative 2: rule failing (8) (disconnected relations with external variable) stays parked.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,6,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,f0,f1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,6,10])"
            "(>[12](strictOrder[1,4,11,12])(preorder[1,4,6,9])))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative 3: `mintsNoWitness` scope (`contradiction_!(implication12[1,2])`) stays parked.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, contraId = 0;
        std::string contraName;
        setupAnchorAndBase(ea, anchorBlock, mainId, contraId, contraName, "contradiction_!(implication12[1,2])");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(contraName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,2,f0])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(contraName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(contraName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), contraId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative 4: equality head `(=[2,9])` does not wake the park.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,f0,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,11,10])(=[2,9]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative 5: head omitting candidate witness `9` (`preorder[1,4,10,6]`) does not wake the park.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,2,f0])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,10,6]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative 6: rule satisfied solely at `main` (`sMin == NameMap::MAIN_ID`) stays parked.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupAnchorAndBase(ea, anchorBlock, mainId, subId, subName, "subproof_target");

        ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,2,f0])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
            0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }
}

TEST(goal_demand, quiescent_parked_algebra_branch1_short_circuits_branch2) {
    const int lv[1] = { 0 };
    gl::Memory anchorBlock;
    gl::tests::ProverFixture ea("FTA");
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["existence99"] = gl::LogicalEntity("existence",
        { "(in3[u_2,w1,u_3,u_4])" }, "(existence99[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.parameters.trackHistory = false;
    ea.parameters.commutativeAnchorPositions[0] = 4;
    ea.parameters.commutativeAnchorPositions[1] = 5;
    ea.parameters.commutativeAnchorPositionCount = 2;
    anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    ea.body.parentMemory = &anchorBlock;
    ea.body.anchorContext = &anchorBlock;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    const gl::NameId subId = ea.body.nameMap.encodePush(mainId, sp("subproof_target"));
    const std::string subName = ea.body.nameMap.decode(subId);
    ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
    ea.canonicalizer.initializeCanonicalScope(ea.body, subId);
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[f0,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[2,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    // Branch 1 (projection rule waking `(in3[11,marker,7,4])` at main; ignores `(in3[2,marker,f0,4])`
    // because `(in[2,1])` is already known).
    ea.statementMemory.addExprToMemoryBlock(sp("(existence1[1,11,7,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.rejectedSources.updateRejectedMap(
        sp("(in3[11,marker,7,4])"), sp("(existence1[1,11,7,4])"),
        0, 1, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    install(ea, "(>[2,3,5](in3[2,3,5,u_4])(in[2,u_1]))", sp("main"));
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[11,7])")), mainId });

    // Branch 2 (unconnected relation waking commuted `(in3[marker,2,f0,4])` at subId).
    ea.statementMemory.addExprToMemoryBlock(sp("(existence99[1,2,f0,4])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(strictOrder[1,4,2,f0])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
    ea.rejectedSources.updateRejectedMap(
        sp("(in3[2,marker,f0,4])"), sp("(existence99[1,2,f0,4])"),
        0, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
    install(ea,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))",
        sp("main"));
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in2[2,f0,3])")), subId });

    const auto hasAdm = [&](const char* templ, gl::NameId sc) {
        const int32_t tid = ea.body.templateInterner.lookup(sp(templ));
        return tid != 0 && ea.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(tid, sc)) != 0;
    };

    // First call: Branch 1 mutates and short-circuits Branch 2.
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(hasAdm("(in3[11,marker,7,4])", mainId));
    ASSERT_FALSE(hasAdm("(in3[marker,2,f0,4])", subId));
    ASSERT_FALSE(hasAdm("(in3[2,marker,f0,4])", subId));

    // Second call: Branch 1 is now a no-op, so Branch 2 runs and admits `(in3[2,marker,f0,4])` at subId.
    ea.body.sameIterationInternalMail.clear();
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_TRUE(hasAdm("(in3[2,marker,f0,4])", subId));
}

// The drain of the staged marker preparations reads the refusal of a held
// part (D-1045): with a stored
// instruction whose compound `zzval` a visible rule computes, a staged
// preparation of an instance of its held definition part `zzop` prepares
// nothing and files no key; without the computing rule it is prepared as
// before.
TEST(computed_compound, drain_prepares_no_held_part) {
    for (const bool computing : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        if (computing) install(ea, kComputingRule);
        {
            gl::ScratchArena& arena = genArenaOfTests();
            gl::ScratchScope frame(arena);
            gl::WorkInstruction wi(&arena);
            buildNestedCompoundInstruction(wi);
            fileUnderAt(m, wi, "(zzval[u_1,u_2,u_F,marker])", sp("main"));
        }
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const int32_t copy = m.ruleInterner.encode(std::string("(unownedCopy)"));
        const gl::SealedString fixedArr[3] = { sealed("1"), sealed("2"), sealed("F") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(zzop[1,2,F,marker])"),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
        const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
        const int32_t preparedBefore = preparedCount(m);
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        if (computing) {
            ASSERT_FALSE(preparedAtMain(m, "(zzop[1,2,F,marker])"));
            ASSERT_EQ(preparedCount(m), preparedBefore);
            ASSERT_EQ(m.overallHashMemory.admissionMapIntegration.count(), filedBefore);
        } else {
            ASSERT_TRUE(preparedAtMain(m, "(zzop[1,2,F,marker])"));
            ASSERT_TRUE(m.overallHashMemory.admissionMapIntegration.count() > filedBefore);
        }
        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    }
}

// The step way of ruleComputesCompound
// (D-1045): in a step block whose
// hypothesis is `(in2[rec,k,s])`, rung 1.4b's shape computes the value of
// the part at k when a statement names the part's value at `rec` at `main`
// or in an `_if_` fence below it; the hold then holds the part's definition.
// It does not with the statement in a plain child scope, without the
// statement, with a statement that differs in a fixed argument, with two step
// premises or two value premises, without a recursion hypothesis, and in a
// zero block.
TEST(computed_compound, step_rule_computes_from_the_value_at_the_predecessor_matrix) {
    const char* const part = "(zzval[u_s,u_k,u_W,pi_1])";
    const gl::NameId main = gl::NameMap::MAIN_ID;
    enum class Where { Main, Fence, Plain, Nowhere };
    const auto computes = [&](const char* rule, const char* hypothesis, Where where, const char* statement) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), main);
        if (hypothesis != nullptr) {
            m.recursionHypothesisId = m.nameMap.encode(sp(hypothesis));
            if (hypothesis[1] == '=') m.inductionSuccessorId = m.nameMap.encode(sp("s"));
        }
        gl::NameId at = main;
        if (where == Where::Fence) at = m.nameMap.encodePush(main, sp("if_(in2[1,2,W])_shot_(zzgoal[s,k,W])"));
        if (where == Where::Plain) at = m.nameMap.encodePush(main, sp("value_child"));
        if (where != Where::Nowhere) knowAt(m, statement, at);
        install(ea, rule);
        return ea.integrationProcessor.ruleComputesCompound(m, sp(part), main);
    };
    const char* const step = "(in2[rec,k,s])";
    const char* const atRec = "(zzval[s,rec,W,v])";
    ASSERT_TRUE(computes(kStepRule, step, Where::Main, atRec));
    ASSERT_TRUE(computes(kStepRule, step, Where::Fence, atRec));
    ASSERT_FALSE(computes(kStepRule, step, Where::Plain, atRec));
    ASSERT_FALSE(computes(kStepRule, step, Where::Nowhere, atRec));
    ASSERT_FALSE(computes(kStepRule, step, Where::Main, "(zzval[s,rec,V,v])"));
    ASSERT_FALSE(computes(
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[16](in2[16,10,3])"
        "(>[11,12](zzval[3,9,12,11])(>[13](in2[10,13,12])(>[14](in2[10,14,5])"
        "(>[15](zzop[11,13,14,15])(zzval[3,10,12,15]))))))))", step, Where::Main, atRec));
    ASSERT_FALSE(computes(
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11,12](zzval[3,9,12,11])(>[17](zzval[3,9,12,17])(>[13](in2[10,13,12])(>[14](in2[10,14,5])"
        "(>[15](zzop[11,13,14,15])(zzval[3,10,12,15]))))))))", step, Where::Main, atRec));
    ASSERT_FALSE(computes(kStepRule, nullptr, Where::Main, atRec));
    ASSERT_FALSE(computes(kStepRule, "(=[k,zero])", Where::Main, atRec));
    // The hold holds the part's definition once the value at `rec` is named.
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), main);
    makeStepBlock(m);
    install(ea, kStepRule);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    const auto stepInstruction = [&](gl::WorkInstruction& wi) {
        const std::string compound = part;
        commitPart(wi, "existence", "(existence952[u_s,u_k,u_W,u_q])", { compound, "(in2[pi_1,u_q,u_W])" }, 4);
        commitPart(wi, "existence", compound, { "(in2[u_k,pi_2,u_W])", "(in3[pi_2,u_k,pi_1,u_s])" }, 4);
        commitPart(wi, "atomic", "(in2[u_k,pi_2,u_W])", { "" }, 3);
        commitPart(wi, "atomic", "(in3[pi_2,u_k,pi_1,u_s])", { "" }, 4);
        commitPart(wi, "atomic", "(in2[pi_1,u_q,u_W])", { "" }, 3);
        wi.setMarkedGoal(sp("(zzgoal[s,k,W])"));
        wi.setGoal(sp("(zzgoal[s,k,W])"));
    };
    {
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        stepInstruction(wi);
        ASSERT_FALSE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, main, held));
    }
    knowAt(m, atRec, main);
    {
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        stepInstruction(wi);
        ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, main, held));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_TRUE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_FALSE(held[4]);
    }
}

// The step way reads a successor that the rule's head does not bind through
// the anchor (D-1045): the step
// premise's successor is the anchor variable at the slot where the block's
// anchor statement holds s; a block anchor with another name there gives
// nothing.
TEST(computed_compound, step_rule_reads_the_successor_through_the_anchor) {
    const char* const anchoredStepRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11,12](zzval[1,9,12,11])(>[13](in2[10,13,12])(>[14](in2[10,14,5])"
        "(>[15](zzop[11,13,14,15])(zzval[1,10,12,15])))))))";
    const char* const part = "(zzval[u_N,u_k,u_W,pi_1])";
    const auto computesUnder = [&](const char* blockAnchor) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        gl::Memory root;
        gl::Memory anchor;
        anchor.parentMemory = &root;
        anchor.setExprKey(blockAnchor);
        ea.body.parentMemory = &anchor;
        makeStepBlock(ea.body);
        knowAt(ea.body, "(zzval[N,rec,W,v])", gl::NameMap::MAIN_ID);
        install(ea, anchoredStepRule);
        const bool computes = ea.integrationProcessor.ruleComputesCompound(ea.body, sp(part),
            gl::NameMap::MAIN_ID);
        ea.body.parentMemory = nullptr;
        return computes;
    };
    ASSERT_TRUE(computesUnder("(AnchorFTA[N,z,s,p,m,o,t,d])"));
    ASSERT_FALSE(computesUnder("(AnchorFTA[N,z,q,p,m,o,t,d])"));
}

// The demand gate's last answer before `needed`
// (D-1045): a stored instruction whose
// compound `zzval` a visible rule computes holds its definition part `zzop`;
// a demand for an instance of that part at the instruction's key scope, or at
// an `_if_` fence below it, prepares nothing (`insideComputedCompound`). A
// demand that differs from the part in a fixed argument, a demand at a scope
// that reads only its own demands, the same instruction without the computing
// rule, and a held part with a second open argument need the construction; a
// law parked under the demand's key is offered first.
TEST(computed_compound, held_part_demand_matrix) {
    using Construction = gl::IntegrationProcessor::MarkedPremiseConstruction;
    const auto setUp = [](gl::tests::ProverFixture& ea, bool computing, const char* inner) {
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        if (computing) install(ea, kComputingRule);
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        buildNestedCompoundInstruction(wi, inner);
        fileUnderAt(m, wi, "(zzval[u_1,u_2,u_F,marker])", sp("main"));
    };
    const char* const inner = "(zzop[u_1,u_2,u_F,pi_2])";
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        setUp(ea, true, inner);
        gl::Memory& m = ea.body;
        const gl::NameId fence = m.nameMap.encodePush(gl::NameMap::MAIN_ID,
            sp("if_(in2[1,2,F])_shot_(zzgoal[1,2,F])"));
        const std::string fenceScope = m.nameMap.decodeView(fence).toStdString();
        const gl::NameId plain = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("held_child"));
        const std::string plainScope = m.nameMap.decodeView(plain).toStdString();
        const auto construction = [&](const char* marked, const std::string& scope) {
            return ea.integrationProcessor.markedCompoundPremiseConstruction(m, sp(marked), gl::StrSpan(scope));
        };
        ASSERT_TRUE(ea.integrationProcessor.markedPremiseInsideComputedCompound(m, sp("(zzop[1,2,F,marker])"),
            sp("main")));
        ASSERT_TRUE(construction("(zzop[1,2,F,marker])", "main") == Construction::insideComputedCompound);
        ASSERT_TRUE(construction("(zzop[1,2,F,marker])", fenceScope) == Construction::insideComputedCompound);
        ASSERT_TRUE(construction("(zzop[1,2,G,marker])", "main") == Construction::needed);
        ASSERT_FALSE(ea.integrationProcessor.markedPremiseInsideComputedCompound(m, sp("(zzop[1,2,G,marker])"),
            sp("main")));
        ASSERT_TRUE(construction("(zzop[1,2,F,marker])", plainScope) == Construction::needed);
        ASSERT_TRUE(construction("(zzval[1,2,F,marker])", "main") == Construction::needed);
    }
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        setUp(ea, false, inner);
        ASSERT_FALSE(ea.integrationProcessor.markedPremiseInsideComputedCompound(ea.body,
            sp("(zzop[1,2,F,marker])"), sp("main")));
        ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(ea.body, sp("(zzop[1,2,F,marker])"),
            sp("main")) == Construction::needed);
    }
    {
        // A held part with a second open argument is not the demanded object.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        setUp(ea, true, "(zzop[u_1,pi_5,u_F,pi_2])");
        ASSERT_FALSE(ea.integrationProcessor.markedPremiseInsideComputedCompound(ea.body,
            sp("(zzop[1,X,F,marker])"), sp("main")));
        ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(ea.body, sp("(zzop[1,X,F,marker])"),
            sp("main")) == Construction::needed);
    }
    // A law parked under the demand's key is offered before the refusal.
    gl::tests::ProverFixture ea("FTA");
    prepareLawBlock(ea);
    setUp(ea, true, inner);
    gl::Memory& m = ea.body;
    ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(m, sp("(zzop[1,2,F,marker])"),
        sp("main")) == Construction::insideComputedCompound);
    parkLaw(ea, m, "(zzop[1,2,F,marker])", "main");
    ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(m, sp("(zzop[1,2,F,marker])"),
        sp("main")) == Construction::offeredByParkedSource);
}

namespace {

    /// @brief The representative and the other member of the class
    ///        {a1, b1} at @p scopeName of a fresh FTA block, as the canonical
    ///        view of that scope reads them.
    std::pair<std::string, std::string> classMembersAt(const char* scopeName) {
        gl::tests::ProverFixture ea("FTA");
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        const gl::NameId scope = std::string(scopeName) == "main" ? gl::NameMap::MAIN_ID
            : m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp(scopeName));
        putClassAt(m, scope, { "a1", "b1" });
        ea.canonicalizer.initializeCanonicalScope(m, scope);
        const std::string representative =
            ea.canonicalTemplates.canonicalArgumentAtScope(m, sp("a1"), scope).toStdString();
        ASSERT_TRUE(representative == "a1" || representative == "b1");
        const std::string other = representative == "a1" ? "b1" : "a1";
        ASSERT_EQ(ea.canonicalTemplates.canonicalArgumentAtScope(m, gl::StrSpan(other), scope).toStdString(),
            representative);
        return { representative, other };
    }

    /// @brief The gate lemma's shape with the fixed name @p name at the
    ///        goal's third slot of its head and its shot premise.
    std::string gateLemmaAt(const std::string& name) {
        return "(>[10](zzop[u_2,u_6,u_" + name + ",10])(preorder[u_1,u_4,u_" + name + ",u_7]))";
    }

} // namespace

// The rule read of a goal reads the goal in two spellings
// (D-1051): its own, and, where the head does not bind
// there, the canonical names of its scope. With a class at `main` that
// equates the goal's argument with another name, a rule whose head holds the
// class representative as a fixed `u_` name binds the goal spelled with the
// other name and gives the shot in the representative's spelling; a rule
// whose head holds the other name binds the goal spelled with it and gives
// the shot in that spelling. Without the class the representative's rule does
// not bind.
TEST(goal_demand, goal_rule_read_reads_the_goal_in_the_canonical_names_of_its_scope) {
    const std::pair<std::string, std::string> members = classMembersAt("main");
    const std::string& representative = members.first;
    const std::string& other = members.second;
    const std::string goal = "(preorder[1,4," + other + ",7])";
    const auto shotsOf = [&](bool classed, const std::string& rule) {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        if (classed) putClassAt(m, gl::NameMap::MAIN_ID, { "a1", "b1" });
        install(ea, rule);
        return ruleShots(ea, goal.c_str(), "main");
    };
    const std::vector<std::string> canonical = shotsOf(true, gateLemmaAt(representative));
    ASSERT_EQ(canonical.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(canonical[0], "(zzop[2,6," + representative + ",marker])");
    const std::vector<std::string> own = shotsOf(true, gateLemmaAt(other));
    ASSERT_EQ(own.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(own[0], "(zzop[2,6," + other + ",marker])");
    ASSERT_TRUE(shotsOf(false, gateLemmaAt(representative)).empty());
}

// A class of a scope below `main` is read at that scope only
// (D-1051): the goal spelled with the other member,
// asked at the child scope, binds the representative's rule through the
// canonical reading there; asked at `main`, which holds no class, it does
// not.
TEST(goal_demand, goal_rule_read_reads_a_class_of_the_goal_scope_only_there) {
    const std::pair<std::string, std::string> members = classMembersAt("class_child");
    const std::string& representative = members.first;
    const std::string& other = members.second;
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("class_child"));
    const std::string childScope = m.nameMap.decodeView(child).toStdString();
    putClassAt(m, child, { "a1", "b1" });
    install(ea, gateLemmaAt(representative));
    const std::string goal = "(preorder[1,4," + other + ",7])";
    const std::vector<std::string> atChild = ruleShots(ea, goal.c_str(), childScope.c_str());
    ASSERT_EQ(atChild.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(atChild[0], "(zzop[2,6," + representative + ",marker])");
    ASSERT_TRUE(ruleShots(ea, goal.c_str(), "main").empty());
}

// AdmissionMemory::askRulesOfGoals records a shot the canonical reading gives
// once, in the canonical spelling, and a second call records nothing new
// (D-1051).
TEST(goal_demand, ask_rules_of_goals_records_a_canonical_shot_once) {
    const std::pair<std::string, std::string> members = classMembersAt("main");
    const std::string& representative = members.first;
    const std::string& other = members.second;
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    addShotShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    putClassAt(m, gl::NameMap::MAIN_ID, { "a1", "b1" });
    install(ea, gateLemmaAt(representative));
    const std::string goal = "(preorder[1,4," + other + ",7])";
    addGoal(m, goal.c_str(), gl::NameMap::MAIN_ID);
    ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
    const std::string shot = "(zzop[2,6," + representative + ",marker])";
    ASSERT_TRUE(shotRecordedAtMain(m, shot.c_str()));
    ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.lbMemory.goalShots.count(), 1);
}

namespace {

    /// @brief Register a compiled entity of @p category over the parameters
    ///        `u_1` to `u_<arity>` with the given elements, without a
    ///        configuration (a numbered `existence<N>`, `and<N>` or
    ///        `implication<N>` of a definition; tests only).
    void addGeneratedEntity(gl::tests::ProverFixture& ea, const std::string& name, const char* category,
                            const std::vector<std::string>& elements, int32_t arity) {
        std::string signature = "(" + name + "[";
        for (int32_t a = 1; a <= arity; ++a)
            signature += (a > 1 ? "," : "") + std::string("u_") + std::to_string(a);
        signature += "])";
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)[name] =
            gl::LogicalEntity(category, elements, signature, arity);
    }

    /// @brief The shapes of the described output
    ///        (D-1046).
    ///
    /// @details
    /// The FTA fixture has no `mac`, `termAt`, `termSeq` or `placeVal`; they
    /// are registered here in the compiled form the HWD batches compile them
    /// to (`files/definitions/*.mpl`), their numbered inner entities renamed
    /// to test numbers (`existence95002` is `termAt`'s inner existence,
    /// `implication95001` `termSeq`'s for-all part):
    /// - `mac[+,*,p,d,w,e]`: e at the result slot of `in3` (computes);
    /// - `termAt[*,i,W,A,t]`: t at the result slot of `in3` inside a numbered
    ///   existence (computes);
    /// - `termSeq[N,+,*,i0,n,W,A,T]`: T in the typing `sequence[…,T]` and as
    ///   the function of `in2[i,t,T]` inside the for-all part (describes);
    /// - `placeVal[N,s,+,*,i0,n,W,A,v]`: v at `fold`'s output slot
    ///   (computes; the fixture's real `fold`).
    /// These four and `zzdeep` are recorded as definitions of the
    /// configuration (`configuredNames`), as a compile records them.
    /// The synthetic shapes:
    /// - `zzdesc` (as `zzval`, with the output at the function slot of
    ///   `in2` instead of its value slot: describes);
    /// - `zzall` / `zzprem`: the output at the value slot of `in2` in an
    ///   implication's conclusion / premise (computes);
    /// - `zzwrap`: the output at an input slot of the configured compound
    ///   `zzdeep`, whose own definition holds that slot at the value slot of
    ///   `in2`: the walk does not descend into `zzdeep` (describes);
    /// - `zzcase`: a definition that is a disjunction (describes);
    /// - `zzwide255` / `zzwide256`: a conjunction of 255 / 256 numbered
    ///   existences that pass the output on and compute nothing: 256 / 257
    ///   entities to read (describes / beyond the bound: computes).
    void addDescribedShapes(gl::tests::ProverFixture& ea) {
        addOperatorShape(ea, "mac", "existence", { "(in3[u_4,u_5,1,u_2])", "(in3[u_3,1,u_6,u_1])" }, 6, 5);
        addGeneratedEntity(ea, "existence95002", "existence", { "(in2[u_1,1,u_2])", "(in3[u_3,1,u_4,u_5])" }, 5);
        addOperatorShape(ea, "termAt", "existence", { "(in2[u_2,1,u_4])", "(existence95002[u_2,u_3,1,u_5,u_1])" },
            5, 4);
        addGeneratedEntity(ea, "implication95001", "implication", { "(in2[1,2,u_1])", "(termAt[u_2,1,u_3,u_4,2])" },
            4);
        addOperatorShape(ea, "termSeq", "and", { "(sequence[u_1,u_2,u_4,u_5,u_8])",
            "(implication95001[u_8,u_3,u_6,u_7])" }, 8, 7);
        addOperatorShape(ea, "placeVal", "existence", { "(termSeq[u_1,u_3,u_4,u_5,u_6,u_7,u_8,1])",
            "(fold[u_1,u_2,u_3,u_3,1,u_5,u_6,u_9])" }, 9, 8);
        addOperatorShape(ea, "zzdesc", "existence", { "(in2[u_1,1,u_2])", "(in2[1,u_3,u_4])" }, 4, 3);
        addGeneratedEntity(ea, "implication95003", "implication", { "(in[1,u_1])", "(in2[1,u_2,u_3])" }, 3);
        addOperatorShape(ea, "zzall", "and", { "(implication95003[u_1,u_4,u_3])" }, 4, 3);
        addGeneratedEntity(ea, "implication95004", "implication", { "(in2[1,u_2,u_3])", "(in[1,u_1])" }, 3);
        addOperatorShape(ea, "zzprem", "and", { "(implication95004[u_1,u_4,u_3])" }, 4, 3);
        addOperatorShape(ea, "zzdeep", "existence", { "(in2[u_2,u_1,u_3])" }, 4, 3);
        addOperatorShape(ea, "zzwrap", "and", { "(zzdeep[u_2,u_1,u_1,u_1])" }, 2, 1);
        addOperatorShape(ea, "zzcase", "or", { "(in2[u_1,u_4,u_3])", "(in2[u_2,u_4,u_3])" }, 4, 3);
        addGeneratedEntity(ea, "existence95005", "existence", { "(in[1,u_1])" }, 1);
        addOperatorShape(ea, "zzwide255", "and", std::vector<std::string>(255, "(existence95005[u_2])"), 2, 1);
        addOperatorShape(ea, "zzwide256", "and", std::vector<std::string>(256, "(existence95005[u_2])"), 2, 1);
        // The definitions of the configuration among them, as a compile
        // records them: an element that is one counts by its own output
        // slots and is not descended into.
        for (const char* name : { "mac", "termAt", "termSeq", "placeVal", "zzdeep" })
            gl::CompiledDefinitionFixture::expressionsFromConfig(ea.definitions).insert(name);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
    }

    /// @brief An instruction with a compound @p inner (of the shape of
    ///        `zzdesc`, output pi_2, its inner witness @p witness) below the
    ///        compound `zzval` with its output @p outerValue open (pi_1) or
    ///        fixed (u_v): entities 0 the root existence (`zzval` and a
    ///        consumer of its value), 1 `zzval` (@p inner and a product),
    ///        2 @p inner (its two definition parts), 3 the product, 4 the
    ///        consumer, 5 and 6 the definition parts of @p inner. With
    ///        @p alsoAtRoot the root also lists a conjunction, entity 7,
    ///        that lists @p inner: a second path to it with no compound
    ///        above it, which the walk reaches after the first.
    void buildDescribedBelow(gl::WorkInstruction& wi, const std::string& outerValue, const std::string& inner,
                             const std::string& witness, bool alsoAtRoot = false) {
        const std::string outer = "(zzval[u_1,u_2,u_F," + outerValue + "])";
        const std::string innerPart = "(" + inner + "[u_1,u_2,u_F,pi_2])";
        const std::string product = "(in3[pi_2,u_2," + outerValue + ",u_4])";
        const std::string consumer = "(in2[" + outerValue + ",u_q,u_F])";
        const std::string innerValue = "(in2[u_1," + witness + ",u_2])";
        const std::string innerFunction = "(in2[" + witness + ",u_F,pi_2])";
        std::vector<std::string> rootElements = { outer, consumer };
        const std::string wrapper = "(and956[u_1,u_2,u_F])";
        if (alsoAtRoot) rootElements.push_back(wrapper);
        commitPart(wi, "existence", "(existence955[u_1,u_2,u_F,u_q])", rootElements, 4);
        commitPart(wi, "existence", outer, { innerPart, product }, 4);
        commitPart(wi, "existence", innerPart, { innerValue, innerFunction }, 4);
        commitPart(wi, "atomic", product, { "" }, 4);
        commitPart(wi, "atomic", consumer, { "" }, 3);
        commitPart(wi, "atomic", innerValue, { "" }, 3);
        commitPart(wi, "atomic", innerFunction, { "" }, 3);
        if (alsoAtRoot) commitPart(wi, "and", wrapper, { innerPart }, 3);
        wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
        wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    }

} // namespace

// AdmissionPolicy::definitionComputesOutput
// (D-1046): a compound operator's definition
// computes its output when an operator element of it holds the output at one
// of that element's own configured output slots. Real definitions of the
// fixture: `fold` (p at the value slot of `in2[m,p,g]`) computes;
// `appendToSequence` (g only as the function of `in2` in its two for-all
// parts and in a disjunction), `remainder` (r at an input slot of `in3`) and
// `residual` (a compound whose definition is the one element `in3[p,m,n,+]`,
// p at an input slot) describe. The HWD shapes: `mac`, `termAt` (through a
// numbered existence) and `placeVal` (at `fold`'s output slot, without
// descending into `fold`) compute, `termSeq` (a typing and the function of
// `in2` in its for-all part) describes. The walk enters an implication's
// conclusion and premises, does not descend into a configured compound
// element, does not walk a disjunction or a negated element, and answers
// true beyond its bound of 256 entities. The predicate is asked only about
// compound operators (its preconditions are asserted).
TEST(described_output, definition_computes_output_matrix) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addRecipeShapes(ea);
    addDescribedShapes(ea);
    const auto computes = [&](const char* name) {
        return ea.admissionPolicy.definitionComputesOutput(sp(name));
    };
    // Real definitions of the fixture.
    ASSERT_TRUE(computes("fold"));
    ASSERT_FALSE(computes("appendToSequence"));
    ASSERT_FALSE(computes("remainder"));
    ASSERT_FALSE(computes("residual"));
    // The HWD shapes.
    ASSERT_TRUE(computes("mac"));
    ASSERT_TRUE(computes("termAt"));
    ASSERT_TRUE(computes("placeVal"));
    ASSERT_FALSE(computes("termSeq"));
    // The synthetic shapes of the neighbouring tests.
    ASSERT_TRUE(computes("zzval"));
    ASSERT_TRUE(computes("zzop"));
    ASSERT_TRUE(computes("zzhidden"));
    ASSERT_TRUE(computes("zzimp"));
    ASSERT_FALSE(computes("zzneg"));
    // The walk.
    ASSERT_FALSE(computes("zzdesc"));
    ASSERT_TRUE(computes("zzall"));
    ASSERT_TRUE(computes("zzprem"));
    ASSERT_FALSE(computes("zzwrap"));
    ASSERT_FALSE(computes("zzcase"));
    ASSERT_FALSE(computes("zzwide255"));
    ASSERT_TRUE(computes("zzwide256"));
}

// holdDefinitionsOfComputedCompounds with a described output
// (D-1046), no rule and no statement: a
// compound whose definition only describes its open output is closed where
// the walk reaches it below a compound with its output open (`zzval` with
// pi_1 open): its two definition parts are held, the describing compound
// itself (whose key is filed), the open compound, the product, the root and
// the consumer stay free. Below the same compound with its output fixed the
// definition opens as before, and a compound whose definition computes its
// output is not closed below an open one.
TEST(described_output, hold_closes_a_describing_part_below_an_open_output) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addDescribedShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    const auto hold = [&](const gl::WorkInstruction& wi, bool* held) {
        return ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body, gl::NameMap::MAIN_ID, held);
    };
    {
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        buildDescribedBelow(wi, "pi_1", "zzdesc", "pi_3");
        ASSERT_FALSE(ea.integrationProcessor.ruleComputesCompound(ea.body, sp("(zzdesc[u_1,u_2,u_F,pi_2])"),
            gl::NameMap::MAIN_ID));
        ASSERT_FALSE(ea.integrationProcessor.statementNamesCompound(ea.body, sp("(zzdesc[u_1,u_2,u_F,pi_2])"),
            gl::NameMap::MAIN_ID));
        ASSERT_TRUE(hold(wi, held));
        for (int32_t e = 0; e <= 4; ++e) { ASSERT_FALSE(held[e]); }
        ASSERT_TRUE(held[5]);
        ASSERT_TRUE(held[6]);
    }
    {
        // Below a ground compound: the ground goal's proof builds the object.
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        buildDescribedBelow(wi, "u_v", "zzdesc", "pi_3");
        ASSERT_FALSE(hold(wi, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    {
        // A computing definition below an open output: built as before.
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        buildDescribedBelow(wi, "pi_1", "zzop", "pi_3");
        ASSERT_FALSE(hold(wi, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
}

// The two states of the walk (D-1046): a
// describing part that a conjunction of the root also lists, on a path with
// no compound above it, stays open although the walk reaches it first below
// the open compound and closes it in that state: nothing is held.
// A describing compound that is itself the root (a marked demand for its own
// value) is walked as before; a root of goal-shot shape whose definition
// computes (`zzval` with its output open, a marked compound premise) puts its
// parts below an open output, so a describing part of its definition is
// closed.
TEST(described_output, hold_reads_the_state_of_every_path) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addDescribedShapes(ea);
    ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    const auto hold = [&](const gl::WorkInstruction& wi, bool* held) {
        return ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, ea.body, gl::NameMap::MAIN_ID, held);
    };
    {
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        buildDescribedBelow(wi, "pi_1", "zzdesc", "pi_3", /*alsoAtRoot=*/true);
        ASSERT_FALSE(hold(wi, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    {
        // The root is the describing compound.
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        const std::string root = "(zzdesc[u_1,u_2,u_F,pi_1])";
        commitPart(wi, "existence", root, { "(in2[u_1,pi_2,u_2])", "(in2[pi_2,u_F,pi_1])" }, 4);
        commitPart(wi, "atomic", "(in2[u_1,pi_2,u_2])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[pi_2,u_F,pi_1])", { "" }, 3);
        wi.setMarkedGoal(sp("(zzdesc[u_1,u_2,u_F,marker])"));
        wi.setGoal(sp("(zzdesc[u_1,u_2,u_F,marker])"));
        ASSERT_FALSE(hold(wi, held));
        for (const bool h : held) { ASSERT_FALSE(h); }
    }
    {
        // The root is an open-output compound: entities 0 `zzval`, 1 the
        // describing part, 2 the product, 3 and 4 the describing part's
        // definition.
        bool held[8] = {};
        gl::WorkInstruction wi(&arena);
        const std::string root = "(zzval[u_1,u_2,u_F,pi_1])";
        const std::string inner = "(zzdesc[u_1,u_2,u_F,pi_2])";
        commitPart(wi, "existence", root, { inner, "(in3[pi_2,u_2,pi_1,u_4])" }, 4);
        commitPart(wi, "existence", inner, { "(in2[u_1,pi_3,u_2])", "(in2[pi_3,u_F,pi_2])" }, 4);
        commitPart(wi, "atomic", "(in3[pi_2,u_2,pi_1,u_4])", { "" }, 4);
        commitPart(wi, "atomic", "(in2[u_1,pi_3,u_2])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[pi_3,u_F,pi_2])", { "" }, 3);
        wi.setMarkedGoal(sp("(zzval[u_1,u_2,u_F,marker])"));
        wi.setGoal(sp("(zzval[u_1,u_2,u_F,marker])"));
        ASSERT_TRUE(hold(wi, held));
        ASSERT_FALSE(held[0]);
        ASSERT_FALSE(held[1]);
        ASSERT_FALSE(held[2]);
        ASSERT_TRUE(held[3]);
        ASSERT_TRUE(held[4]);
    }
}

// retireInstructionsInsideComputedCompounds follows the hold
// (D-1046): of two instructions stored under a
// key inside the definition of a describing compound, the one that reaches
// the compound below an open output leaves at the first check, the one that
// reaches it below a ground compound stays; with a computing compound in its
// place both stay.
TEST(described_output, retire_removes_the_instructions_closed_below_an_open_output) {
    for (const bool describing : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        addDescribedShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        const std::string inner = describing ? "zzdesc" : "zzop";
        const char* const innerKey = "(in2[u_1,marker,u_2])";
        int64_t innerPk = 0;
        {
            gl::WorkInstruction open(&arena);
            buildDescribedBelow(open, "pi_1", inner, "marker");
            innerPk = fileUnder(m, open, innerKey);
            gl::WorkInstruction ground(&arena);
            buildDescribedBelow(ground, "u_v", inner, "marker");
            fileUnder(m, ground, innerKey);
        }
        ASSERT_EQ(filedCount(m, innerPk), 2);
        ASSERT_EQ(ea.integrationProcessor.retireInstructionsInsideComputedCompounds(m), describing ? 1 : 0);
        ASSERT_EQ(filedCount(m, innerPk), describing ? 1 : 2);
        if (describing) {
            gl::ArenaIntegrationMap kept(&arena, &m.valueInterner);
            kept.buildFromCold(m.overallHashMemory.admissionMapIntegration, innerPk);
            gl::WorkInstruction survivor(&arena);
            kept.loadInstructionInto(0, survivor, m.valueInterner);
            ASSERT_EQ(survivor.signature(1).toStdString(), std::string("(zzval[u_1,u_2,u_F,u_v])"));
        }
    }
}

// A marked premise of a compound whose definition only describes its output
// is the root of its own instruction, so it is constructed as before
// (D-1046): the demand gate answers `needed`,
// the install-time demand, the derived demand of a recursion-owned chain and
// the drain of the staged marker preparations prepare it, and the drain's
// preparation files keys for its definition, exactly as for a compound whose
// definition computes its output.
TEST(described_output, a_described_output_demanded_at_the_root_is_constructed) {
    using Construction = gl::IntegrationProcessor::MarkedPremiseConstruction;
    for (const bool describing : { true, false }) {
        const std::string name = describing ? "zzdesc" : "zzval";
        const std::string marked = "(" + name + "[1,K,4,marker])";
        {
            // The gate and the install-time demand.
            gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
            addDescribedShapes(ea);
            gl::Memory& m = ea.body;
            ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
            m.level = 1;
            ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(m, gl::StrSpan(marked), sp("main"))
                == Construction::needed);
            const std::string element = "(" + name + "[1,K,4,9])";
            const gl::StrSpan chain[1] = { gl::StrSpan(element) };
            const gl::StrSpan fixed[3] = { sp("1"), sp("4"), sp("K") };
            ea.admissionMemory.updateAdmissionMap(m, chain, 1, fixed, 3,
                ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, 0, sp("main"));
            ASSERT_TRUE(algebraDemandAtMain(m, marked));
            ASSERT_TRUE(preparedAtMain(m, marked));
        }
        {
            // The derived demand of a recursion-owned chain.
            gl::tests::ProverFixture ea("FTA");
            ea.parameters.trackHistory = false;
            addShotShapes(ea);
            addDescribedShapes(ea);
            gl::Memory& m = ea.body;
            ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
            m.level = 1;
            {
                const int64_t key = gl::mintTemplateKey(m.templateInterner, m.nameMap,
                    std::string("(zzop[1,2,3,marker])"), std::string("main"));
                gl::AdmissionMapValue value;
                const std::string second = "(" + name + "[9,K,4,10])";
                for (const std::string& element : { std::string("(zzop[1,2,3,9])"), second })
                    value.key.push_back(m.valueInterner.encode(element));
                for (const char* arg : { "1", "2", "3", "4", "K" })
                    value.remainingArgs.push_back(m.valueInterner.encode(std::string(arg)));
                value.standardMaxAdmissionDepth = 1;
                value.standardMaxSecondaryNumber = 2;
                value.flag = true;
                gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
                gl::insertAdmissionValue(m.overallHashMemory.admissionMap, key, value, m.valueInterner, arena);
            }
            ea.admissionMemory.updateAdmissionMapRecursion(sp("(zzop[1,2,3,p])"), m, sp("main"), true);
            const std::string derived = "(" + name + "[p,K,4,marker])";
            ASSERT_TRUE(algebraDemandAtMain(m, derived));
            ASSERT_TRUE(preparedAtMain(m, derived));
        }
        {
            // The drain of the staged marker preparations.
            gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
            addDescribedShapes(ea);
            gl::Memory& m = ea.body;
            ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
            m.level = 1;
            gl::SealedPageSet pages;
            pages.bind(&gl::staticMemory());
            const auto sealed = [&pages](const std::string& v) {
                return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
            };
            const int32_t copy = m.ruleInterner.encode(std::string("(unownedCopy)"));
            const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
            m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed(marked),
                gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
            const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
            ea.admissionMemory.drainDeferredIntegrationPreps(m);
            ASSERT_TRUE(preparedAtMain(m, marked));
            ASSERT_TRUE(m.overallHashMemory.admissionMapIntegration.count() > filedBefore);
            m.deferredIntegrationPreps.clear();
            pages.seal();
            pages.freePages();
        }
    }
}

// Deferred outer-goal preparations fired strictly inside a companion D-532
// reductio scope (`contradiction_!(implication<digits>...)`) or its descendants
// are skipped, while preparations fired at `main` or inside a genuine
// `contradiction_!(preorder[...])` scope still run
// (D-1161).
TEST(goal_demand, drain_skips_outer_goal_prep_inside_numbered_implication_reductio) {
    const std::string marked = "(zzval[1,K,4,marker])";
    const std::string ownerRule = "(>[1](in[1,u_2])(in[1,u_3]))";
    const auto runDrainAt = [&](const char* firingPayload, const char* childPayload,
                                bool& preparedOut, int32_t& filedDeltaOut) {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        addDescribedShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        m.level = 1;
        install(ea, ownerRule, sp("main"));
        const int32_t copyId = m.ruleInterner.lookup(sp(ownerRule.c_str()));
        ASSERT_NE(copyId, 0);
        gl::RuleOwner owners[gl::JoinRuleStore::kMaxCopyRuleOwners];
        const int32_t ownerN = m.overallHashMemory.joinRules->copyRuleOwners(
            gl::packRuleOwner(copyId, gl::NameMap::MAIN_ID),
            m.overallHashMemory.joinPool, owners, gl::JoinRuleStore::kMaxCopyRuleOwners);
        ASSERT_TRUE(ownerN > 0);
        m.lbMemory.integrationRuleGoals.insert(owners[0], m.valueInterner.encode(sp("(zzval[1,K,4,9])")));

        gl::NameId firingId = gl::NameMap::MAIN_ID;
        if (firingPayload != nullptr) {
            firingId = m.nameMap.encodePush(firingId, sp(firingPayload));
            if (childPayload != nullptr) {
                firingId = m.nameMap.encodePush(firingId, sp(childPayload));
            }
        }
        const std::string firingScope = m.nameMap.decode(firingId);
        ea.canonicalizer.initializeCanonicalScope(m, firingId);

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const gl::SealedString fixedArr[3] = { sealed("1"), sealed("4"), sealed("K") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed(marked),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed(firingScope), copyId });
        const int32_t filedBefore = m.overallHashMemory.admissionMapIntegration.count();
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        filedDeltaOut = m.overallHashMemory.admissionMapIntegration.count() - filedBefore;
        int64_t pk = 0;
        preparedOut = gl::lookupTemplateKey(m.templateInterner, m.nameMap,
            gl::StrSpan(marked), gl::StrSpan(firingScope), pk)
            && m.integrationPreparedMarker.contains(pk);
        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    };

    bool prepared = false;
    int32_t delta = 0;
    runDrainAt(nullptr, nullptr, prepared, delta);
    ASSERT_TRUE(prepared);
    ASSERT_TRUE(delta > 0);

    runDrainAt("contradiction_!(implication6141[1,5,2,6])", nullptr, prepared, delta);
    ASSERT_FALSE(prepared);
    ASSERT_EQ(delta, 0);

    runDrainAt("contradiction_!(implication6141[1,5,2,6])", "(implication7000[1])", prepared, delta);
    ASSERT_FALSE(prepared);
    ASSERT_EQ(delta, 0);

    runDrainAt("contradiction_!(preorder[1,4,11,9])", nullptr, prepared, delta);
    ASSERT_TRUE(prepared);
    ASSERT_TRUE(delta > 0);
}

// The hold's entry state and computed roots
// (D-1046): a part held on entry (by the hold
// of D-784, here the conjunction that gives the second, open path) is no
// path, so the describing part is reached only below the open output and its
// definition is held beside the part held on entry. A root of goal-shot shape
// that a known statement names is a computed compound: every other part is
// held as before the branch, with or without a describing part inside, and
// with the closure of describing parts on or off.
TEST(described_output, hold_with_parts_held_on_entry_and_computed_roots) {
    gl::tests::ProverFixture ea("FTA");
    addShotShapes(ea);
    addDescribedShapes(ea);
    gl::Memory& m = ea.body;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    gl::ScratchArena& arena = genArenaOfTests();
    gl::ScratchScope frame(arena);
    {
        bool held[8] = {};
        held[7] = true;
        gl::WorkInstruction wi(&arena);
        buildDescribedBelow(wi, "pi_1", "zzdesc", "pi_3", /*alsoAtRoot=*/true);
        ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, gl::NameMap::MAIN_ID, held));
        for (int32_t e = 0; e <= 4; ++e) { ASSERT_FALSE(held[e]); }
        ASSERT_TRUE(held[5]);
        ASSERT_TRUE(held[6]);
        ASSERT_TRUE(held[7]);
    }
    knowAt(m, "(zzval[1,2,F,7])", gl::NameMap::MAIN_ID);
    for (const bool describingInside : { true, false }) {
        for (const bool closeDescribed : { true, false }) {
            gl::WorkInstruction wi(&arena);
            const std::string root = "(zzval[u_1,u_2,u_F,pi_1])";
            if (describingInside) {
                // 0 the root, 1 the describing part, 2 the product, 3 and 4
                // the describing part's definition.
                const std::string inner = "(zzdesc[u_1,u_2,u_F,pi_2])";
                commitPart(wi, "existence", root, { inner, "(in3[pi_2,u_2,pi_1,u_4])" }, 4);
                commitPart(wi, "existence", inner, { "(in2[u_1,pi_3,u_2])", "(in2[pi_3,u_F,pi_2])" }, 4);
                commitPart(wi, "atomic", "(in3[pi_2,u_2,pi_1,u_4])", { "" }, 4);
                commitPart(wi, "atomic", "(in2[u_1,pi_3,u_2])", { "" }, 3);
                commitPart(wi, "atomic", "(in2[pi_3,u_F,pi_2])", { "" }, 3);
            } else {
                // 0 the root, 1 and 2 its definition.
                commitPart(wi, "existence", root, { "(in2[u_1,pi_2,u_2])", "(in2[pi_2,pi_1,u_F])" }, 4);
                commitPart(wi, "atomic", "(in2[u_1,pi_2,u_2])", { "" }, 3);
                commitPart(wi, "atomic", "(in2[pi_2,pi_1,u_F])", { "" }, 3);
            }
            wi.setMarkedGoal(sp("(zzval[u_1,u_2,u_F,marker])"));
            wi.setGoal(sp("(zzval[u_1,u_2,u_F,marker])"));
            bool held[8] = {};
            ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, gl::NameMap::MAIN_ID,
                held, closeDescribed));
            ASSERT_FALSE(held[0]);
            for (int32_t e = 1; e < wi.entityCount(); ++e) { ASSERT_TRUE(held[e]); }
        }
    }
}

// The refusal of a held part does not read the closure of describing parts
// (D-1046): a stored record closes the
// describing compound `zzdesc` below the open `zzval`, and `zzdesc`'s
// definition holds the computing compound `zzop` with only its output open.
// The preparation's hold holds `zzop` there, but a demand `zzop[1,2,F,marker]`
// at that scope is not refused: nothing states that object's value
// (`needed`). Inside a named compound (a statement names `zzdesc`'s value) or
// a computed one (a visible rule computes `zzval`) the same demand is refused
// as before (`insideComputedCompound`).
TEST(described_output, a_part_held_only_by_the_closure_is_not_refused) {
    using Construction = gl::IntegrationProcessor::MarkedPremiseConstruction;
    // 0 the root, 1 the open `zzval`, 2 the describing `zzdesc`, 3 the
    // computing `zzop`, 4 the product, 5 the consumer, 6 `zzdesc`'s second
    // part, 7 and 8 `zzop`'s definition.
    const auto buildRecord = [](gl::WorkInstruction& wi) {
        const std::string outer = "(zzval[u_1,u_2,u_F,pi_1])";
        const std::string describing = "(zzdesc[u_1,u_2,u_F,pi_2])";
        const std::string computing = "(zzop[u_1,u_2,u_F,pi_3])";
        commitPart(wi, "existence", "(existence957[u_1,u_2,u_F,u_q])", { outer, "(in2[pi_1,u_q,u_F])" }, 4);
        commitPart(wi, "existence", outer, { describing, "(in3[pi_2,u_2,pi_1,u_4])" }, 4);
        commitPart(wi, "existence", describing, { computing, "(in2[pi_3,u_F,pi_2])" }, 4);
        commitPart(wi, "existence", computing, { "(in2[u_1,pi_4,u_2])", "(in2[pi_4,pi_3,u_F])" }, 4);
        commitPart(wi, "atomic", "(in3[pi_2,u_2,pi_1,u_4])", { "" }, 4);
        commitPart(wi, "atomic", "(in2[pi_1,u_q,u_F])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[pi_3,u_F,pi_2])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[u_1,pi_4,u_2])", { "" }, 3);
        commitPart(wi, "atomic", "(in2[pi_4,pi_3,u_F])", { "" }, 3);
        wi.setMarkedGoal(sp("(zzgoal[u_1,u_2,u_F])"));
        wi.setGoal(sp("(zzgoal[u_1,u_2,u_F])"));
    };
    const char* const demand = "(zzop[1,2,F,marker])";
    for (const int32_t variant : { 0, 1, 2 }) {
        // 0: nothing computed or named; 1: a statement names `zzdesc`'s
        // value; 2: a visible rule computes `zzval`.
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        addDescribedShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
        if (variant == 1) knowAt(m, "(zzdesc[1,2,F,7])", gl::NameMap::MAIN_ID);
        if (variant == 2) install(ea, kComputingRule);
        gl::ScratchArena& arena = genArenaOfTests();
        gl::ScratchScope frame(arena);
        {
            gl::WorkInstruction wi(&arena);
            buildRecord(wi);
            bool held[16] = {};
            ASSERT_TRUE(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, gl::NameMap::MAIN_ID,
                held, /*closeDescribedOutputs=*/true));
            ASSERT_TRUE(held[3]);
            bool computedOnly[16] = {};
            ASSERT_EQ(ea.integrationProcessor.holdDefinitionsOfComputedCompounds(wi, m, gl::NameMap::MAIN_ID,
                computedOnly, /*closeDescribedOutputs=*/false), variant != 0);
            ASSERT_EQ(computedOnly[3], variant != 0);
            fileUnderAt(m, wi, "(zzval[u_1,u_2,u_F,marker])", sp("main"));
        }
        ASSERT_EQ(ea.integrationProcessor.markedPremiseInsideComputedCompound(m, sp(demand), sp("main")),
            variant != 0);
        ASSERT_TRUE(ea.integrationProcessor.markedCompoundPremiseConstruction(m, sp(demand), sp("main"))
            == (variant == 0 ? Construction::needed : Construction::insideComputedCompound));
    }
}

namespace {

    /// @brief A block below the anchor `(AnchorFTA[1,...,8])` in which 13 and
    ///        the anchor argument 3 are functions at `main` (rows
    ///        `sequence[1,4,2,10,F]`, slot 4 of `sequence` marked
    ///        single-valued) and 14 is held only at the unmarked slot of
    ///        `inSequence`; a child scope of `main` registered; the shot
    ///        shapes and the offering law of the settled-premise tests
    ///        compiled (the law names `zzval`); history off for the
    ///        replay of a parked source (the rows are added with history on,
    ///        as the step-value fixture adds them).
    struct FunctionGoalFixture {
        gl::tests::ProverFixture ea{"FTA"};
        gl::Memory root;
        gl::Memory anchor;
        gl::Memory& m;
        std::string child;

        FunctionGoalFixture() : m(ea.body) {
            ea.parameters.trackHistory = true;
            addShotShapes(ea);
            addOfferingLaw(ea);
            anchor.parentMemory = &root;
            anchor.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
            m.parentMemory = &anchor;
            m.level = 2;
            m.isActive = true;
            m.nameMap.encode(sp("main"));
            ea.canonicalizer.initializeCanonicalScope(m, gl::NameMap::MAIN_ID);
            ea.definitions.recordSingleValuedSlot("sequence", 4);
            ea.definitions.syncStaticImage();
            row("(sequence[1,4,2,10,13])");
            row("(sequence[1,4,2,10,3])");
            row("(inSequence[1,9,14])");
            child = m.nameMap.decode(m.nameMap.encodePush(gl::NameMap::MAIN_ID,
                std::string("(implication3[1,2])")));
            ea.canonicalizer.initializeCanonicalScope(m, childId());
            ea.parameters.trackHistory = false;
        }

        ~FunctionGoalFixture() {
            m.parentMemory = nullptr;
        }

        /// @brief Register @p statement as a known row at `main`.
        void row(const std::string& statement) {
            const int levels[1] = { 2 };
            const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
            ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(statement), m, 0, 1, levels, 1,
                origin, -1, -1, sp("main"), true);
        }

        /// @brief The child scope's id.
        gl::NameId childId() {
            return m.nameMap.lookup(gl::StrSpan(child));
        }

        /// @brief The function value demand of @p goal at @p scope as the
        ///        goals' pass makes it: the class test, then the write when
        ///        the goal is of the class.
        void fileGoalValue(const char* goal, gl::NameId scope) {
            if (ea.admissionMemory.goalStatesFunctionValue(m, sp(goal), scope))
                ea.admissionMemory.writeGoalFunctionValueDemand(m, sp(goal), scope);
        }

        /// @brief Whether the algebra admission map holds @p key at exactly
        ///        @p scope.
        bool demandAt(const std::string& key, const std::string& scope) {
            int64_t packed = 0;
            return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(key), gl::StrSpan(scope), packed)
                && m.overallHashMemory.admissionMap.lookup(packed) != 0;
        }
    };

} // namespace

// A goal that states the value of a function at an index asks for that value
// (D-1052): the goal `(in2[9,b,13])` in a
// subproof, 13 a function at `main`, files the algebra demand
// `(in2[9,marker,13])` at the goal's scope and not at `main`, and the
// existence parked under that key at that scope is replayed into it.
TEST(goal_demand, a_function_value_goal_asks_for_the_value) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    ASSERT_TRUE(f.ea.admissionMemory.functionKnownAtOrAbove(m, sp("13"), f.childId()));
    parkLaw(f.ea, m, "(in2[9,marker,13])", f.child);
    ASSERT_FALSE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_FALSE(lawMailedAt(m, f.child));
    addGoal(m, "(in2[9,b,13])", f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,13])", "main"));
    ASSERT_TRUE(lawMailedAt(m, f.child));
}

// The demand is filed only for a function value of a given function
// (D-1052): nothing for an anchor argument,
// though 3 is a function there; nothing for a name held only at an unmarked
// slot; nothing for a goal of another predicate. Each case is asked through a
// direct call and through the goals' pass.
TEST(goal_demand, a_function_value_demand_needs_a_given_function) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    ASSERT_TRUE(f.ea.anchorInfo.name == "AnchorFTA");
    ASSERT_TRUE(f.ea.admissionMemory.functionKnownAtOrAbove(m, sp("3"), child));
    ASSERT_FALSE(f.ea.admissionMemory.functionKnownAtOrAbove(m, sp("14"), child));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    const int32_t prepared = m.integrationPreparedMarker.count();
    for (const char* goal : { "(in2[9,b,3])", "(in2[9,b,14])", "(in3[9,13,b,4])" }) {
        f.fileGoalValue(goal, child);
        ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
        ASSERT_EQ(m.integrationPreparedMarker.count(), prepared);
        addGoal(m, goal, child);
    }
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_EQ(m.integrationPreparedMarker.count(), prepared);
    ASSERT_FALSE(f.demandAt("(in2[9,marker,3])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,14])", f.child));
}

// The direct call files the demand as the goals' pass does
// (D-1052): the key at the goal's scope and
// not at `main`, and the existence parked under it there is replayed.
TEST(goal_demand, a_direct_call_files_the_function_value_demand) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    parkLaw(f.ea, m, "(in2[9,marker,13])", f.child);
    f.fileGoalValue("(in2[9,b,13])", f.childId());
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,13])", "main"));
    ASSERT_TRUE(lawMailedAt(m, f.child));
}

// A second ask changes nothing and wakes nothing
// (D-1052): the writer registers the marked
// premise as prepared at the first ask; at the second the identical demand
// value adds nothing, the prepared marker stops the preparation at its gate
// (no new integration name), and a source parked under the key in between
// is not replayed.
TEST(goal_demand, a_second_ask_changes_nothing_and_wakes_nothing) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    const int32_t preparedBefore = m.integrationPreparedMarker.count();
    addGoal(m, "(in2[9,b,13])", child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_TRUE(m.integrationPreparedMarker.count() > preparedBefore);
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp("(in2[9,marker,13])"),
        gl::StrSpan(f.child), key));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    const int32_t values = m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key));
    const int32_t prepared = m.integrationPreparedMarker.count();
    const int integrationNames = m.startIntPi;
    parkLaw(f.ea, m, "(in2[9,marker,13])", f.child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    f.fileGoalValue("(in2[9,b,13])", child);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), values);
    ASSERT_EQ(m.integrationPreparedMarker.count(), prepared);
    ASSERT_EQ(m.startIntPi, integrationNames);
    ASSERT_FALSE(lawMailedAt(m, f.child));
}

// A value of another kind under the same key does not stand in for the
// goal's ordinary demand (D-1052): with a
// recursion-status value already under `(in2[9,marker,13])` at the goal's
// scope, the goal adds its own value, one more in the key's run.
TEST(goal_demand, a_value_of_another_kind_does_not_stand_in) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const std::string element = "(in2[9,1,13])";
    const gl::StrSpan chain[1] = { gl::StrSpan(element) };
    const gl::StrSpan fixed[2] = { sp("13"), sp("9") };
    f.ea.admissionMemory.updateAdmissionMap(m, chain, 1, fixed, 2, f.ea.parameters.maxIterationNumberVariable,
        f.ea.parameters.standardMaxSecondaryNumber, 0, gl::StrSpan(f.child), /*recursionStatus=*/true);
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp("(in2[9,marker,13])"),
        gl::StrSpan(f.child), key));
    ASSERT_NE(m.overallHashMemory.admissionMap.lookup(key), 0);
    const int32_t values = m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key));
    addGoal(m, "(in2[9,b,13])", f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), values + 1);
}

// A function whose class representative at the goal's scope is an anchor
// argument asks nothing (D-1052): 16 is in
// the class of the anchor argument 3 at the child scope, so it is a function
// there and the writer would spell the key with 3; the representative test
// alone keeps the demand out, through a direct call and through the goals'
// pass.
TEST(goal_demand, a_function_in_the_class_of_an_anchor_argument_asks_nothing) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    putClassAt(m, child, { "3", "16" });
    ASSERT_TRUE(f.ea.canonicalTemplates.canonicalArgumentAtScope(m, sp("16"), child).toStdString() == "3");
    ASSERT_TRUE(f.ea.admissionMemory.functionKnownAtOrAbove(m, sp("16"), child));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    f.fileGoalValue("(in2[9,b,16])", child);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    addGoal(m, "(in2[9,b,16])", child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_FALSE(f.demandAt("(in2[9,marker,3])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,16])", f.child));
}

// A key at `main` does not stand in for the goal's scope
// (D-1052): with the demand already filed at
// `main`, the goal in the child scope still files it at the child, and the
// existence parked there is replayed.
TEST(goal_demand, a_key_at_main_does_not_stand_in_for_the_goal_scope) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    f.fileGoalValue("(in2[9,b,13])", gl::NameMap::MAIN_ID);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", "main"));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,13])", f.child));
    parkLaw(f.ea, m, "(in2[9,marker,13])", f.child);
    ASSERT_FALSE(lawMailedAt(m, f.child));
    addGoal(m, "(in2[9,b,13])", f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_TRUE(lawMailedAt(m, f.child));
}

// Model 2 (ENT_ladder2 sync merge): non-goal-touching equality-head rules
// blocked by a `join_distinct_binding` collision over strong (non-weak) class
// members deposit `(=[m,m_copy])` at final Phase-3 quiescence via
// `depositQuiescentJoinCollisionCopies`, skipping weak members.
TEST(goal_demand, quiescent_equality_collision_counts_strong_members_and_non_goal_heads) {
    const auto seedKnown = [](gl::Memory& m, const char* expr, const char* scope) {
        const gl::NameId eid = m.nameMap.encode(sp(expr));
        const gl::NameId sid = m.nameMap.encode(sp(scope));
        gl::IntEncodedExpr row = gl::encodeExpression(sp(expr), sp(scope), m.nameMap, eid, sid);
        row.maxIteration = 0;
        m.intEncodedStatements.push_back(row);
        m.intKnownStatements.insert(gl::StatementKey{ eid, sid }, gl::StatementFlags{ true, false });
        const int lv[1] = { 0 };
        m.intStatementLevelsMap.assignSetRange(gl::packStatementKey(eid, sid), lv, lv + 1);
    };

    const std::string cancelRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11,12](in3[9,10,11,12])"
        "(>[13,14](in3[13,14,11,12])"
        "(>[](strictOrder[1,4,9,11])(>[](strictOrder[1,4,13,11])(=[10,14]))))))";

    const auto setupBlock = [&](gl::tests::ProverFixture& ea) {
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in3[w0,x1,z0,4])", "main");
        seedKnown(m, "(in3[w0,x2,z0,4])", "main");
        seedKnown(m, "(strictOrder[1,4,w0,z0])", "main");
        install(ea, cancelRule, sp("main"));
        addGoal(m, "(in2[g0,g1,3])", gl::NameMap::MAIN_ID);
    };

    // 1. Positive: class {w0, w1} with w1 weak has strong size 1 < need 2.
    //    `depositGoalEqualityCollisionCopies` skips the non-goal rule;
    //    `depositQuiescentJoinCollisionCopies` deposits `(=[w0,w0_copy])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        ea.parameters.trackHistory = true;
        gl::history_mode::setEnabled(true);
        setupBlock(ea);
        gl::Memory& m = ea.body;
        putClassAt(m, gl::NameMap::MAIN_ID, { "w0", "w1" });
        gl::addOriginEncoded(m.exprOriginMap, m.originInterner,
            gl::ExpressionWithValidity("(=[w0,w1])", "main"),
            std::make_pair(std::string("task formulation"), std::vector<gl::ExpressionWithValidity>{}),
            8);
        gl::addOriginEncoded(m.exprOriginMap, m.originInterner,
            gl::ExpressionWithValidity("(=[w1,w0])", "main"),
            std::make_pair(std::string("task formulation"), std::vector<gl::ExpressionWithValidity>{}),
            8);
        const gl::NameId w1Id = m.nameMap.lookup(sp("w1"));
        ASSERT_NE(w1Id, 0);
        m.intWeakVariables.mint(gl::packStatementKey(w1Id, gl::NameMap::MAIN_ID));

        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m);
        ASSERT_TRUE(m.mutatedThisBurst);
        const gl::NameId copyEqId = m.nameMap.lookup(sp("(=[w0,w0_copy])"));
        ASSERT_NE(copyEqId, 0);
        ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ copyEqId, gl::NameMap::MAIN_ID }) != nullptr);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[w1,w1_copy])")), 0);
    }

    // 2. Negative: when w1 is strong, strong size is 2 >= need 2 -> no copy.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        setupBlock(ea);
        putClassAt(ea.body, gl::NameMap::MAIN_ID, { "w0", "w1" });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("(=[w0,w0_copy])")), 0);
    }

    // 3. Negative: when head sides x1, x2 are already equal, no copy.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        setupBlock(ea);
        putClassAt(ea.body, gl::NameMap::MAIN_ID, { "x1", "x2" });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("(=[w0,w0_copy])")), 0);
    }

    // 4. Negative: `join_distinct_binding == false` is a no-op.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = false;
        setupBlock(ea);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("(=[w0,w0_copy])")), 0);
    }

    // 5. Negative: anchor-handling alias head `(=[x2, 2])` deposits nothing even when
    //    a weak-collapsed class collides inside the matching rule.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(AnchorFTA[1,x2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in3[w0,2,z0,4])", "main");
        seedKnown(m, "(in3[w0,x2,z0,4])", "main");
        seedKnown(m, "(strictOrder[1,4,w0,z0])", "main");
        install(ea, cancelRule, sp("main"));
        addGoal(m, "(in2[g0,g1,3])", gl::NameMap::MAIN_ID);
        putClassAt(m, gl::NameMap::MAIN_ID, { "w0", "w1" });
        const gl::NameId w1Id = m.nameMap.lookup(sp("w1"));
        ASSERT_NE(w1Id, 0);
        m.intWeakVariables.mint(gl::packStatementKey(w1Id, gl::NameMap::MAIN_ID));
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m);
        ASSERT_FALSE(m.mutatedThisBurst);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[w0,w0_copy])")), 0);
    }
}

TEST(goal_demand, quiescent_join_collision_equality_premise_copy) {
    const auto seedKnown = [](gl::Memory& m, const char* expr, const char* scope) {
        const gl::NameId eid = m.nameMap.encode(sp(expr));
        const gl::NameId sid = m.nameMap.encode(sp(scope));
        gl::IntEncodedExpr row = gl::encodeExpression(sp(expr), sp(scope), m.nameMap, eid, sid);
        row.maxIteration = 0;
        m.intEncodedStatements.push_back(row);
        m.intKnownStatements.insert(gl::StatementKey{ eid, sid }, gl::StatementFlags{ true, false });
        const int lv[1] = { 0 };
        m.intStatementLevelsMap.assignSetRange(gl::packStatementKey(eid, sid), lv, lv + 1);
    };

    const std::string addZeroRule =
        "(>[1,2](=[1,2])(>[](in[1,u_1])(>[](in[2,u_1])(in3[1,u_2,2,u_4]))))";

    // 1. Positive (leaf main): any matched singleton numeric non-anchor variable whose
    //    equality-premise rule produces an unknown non-reflexive head deposits
    //    `(=[10,10_copy])`, skipping forbidden anchor `6`, multi-member `12`, and `it_0_lev_1_0`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        ea.parameters.trackHistory = true;
        gl::history_mode::setEnabled(true);
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[6,1])", "main");
        seedKnown(m, "(in[10,1])", "main");
        seedKnown(m, "(in[12,1])", "main");
        seedKnown(m, "(in[it_0_lev_1_0,1])", "main");
        putClassAt(m, gl::NameMap::MAIN_ID, { "12", "it_0_lev_1_1" });
        install(ea, addZeroRule, sp("main"));
        addGoal(m, "(coprime[1,2,3,5,9,12])", gl::NameMap::MAIN_ID);

        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/true);
        ASSERT_TRUE(m.mutatedThisBurst);
        const gl::NameId eq10Id = m.nameMap.lookup(sp("(=[10,10_copy])"));
        ASSERT_NE(eq10Id, 0);
        ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ eq10Id, gl::NameMap::MAIN_ID }) != nullptr);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[6,6_copy])")), 0);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[12,12_copy])")), 0);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[it_0_lev_1_0,it_0_lev_1_0_copy])")), 0);

        // Idempotent on repeat.
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/true);
        ASSERT_FALSE(m.mutatedThisBurst);
    }

    // 2. Negative: allowMainScope = false deposits nothing at main.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[10,1])", "main");
        install(ea, addZeroRule, sp("main"));
        addGoal(m, "(in3[10,2,10,4])", gl::NameMap::MAIN_ID);
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/false);
        ASSERT_FALSE(m.mutatedThisBurst);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[10,10_copy])")), 0);
    }

    // 3. Negative: when head is already known, no copy is deposited.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[10,1])", "main");
        seedKnown(m, "(in3[10,2,10,4])", "main");
        install(ea, addZeroRule, sp("main"));
        addGoal(m, "(coprime[1,2,3,5,9,12])", gl::NameMap::MAIN_ID);
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/true);
        ASSERT_FALSE(m.mutatedThisBurst);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[10,10_copy])")), 0);
    }

    // 4. Positive (non-main subScope): deposits locally at subId only, never at main.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        const gl::NameId subId = m.nameMap.encodePush(
            gl::NameMap::MAIN_ID, sp("(coprime[1,2,3,5,9,12])_subproof_(coprime[1,2,3,5,9,12])"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[10,1])", "main");
        install(ea, addZeroRule, sp("main"));
        addGoal(m, "(in2[2,repl_0,3])", subId);
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/false);
        ASSERT_TRUE(m.mutatedThisBurst);
        const gl::NameId eq10Id = m.nameMap.lookup(sp("(=[10,10_copy])"));
        ASSERT_NE(eq10Id, 0);
        ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ eq10Id, subId }) != nullptr);
        ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ eq10Id, gl::NameMap::MAIN_ID }) == nullptr);
    }

    // 5. Positive (primed contradiction block proving a negated theorem `__contradiction__(P[...])`
    //    with empty intToBeProved): deposits at NameMap::MAIN_ID.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.primedForContradiction = true;
        m.setExprKey("__contradiction__(coprime[1,2,3,5,9,12])");
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[10,1])", "main");
        install(ea, addZeroRule, sp("main"));
        ASSERT_TRUE(m.intToBeProved.empty());
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/true);
        ASSERT_TRUE(m.mutatedThisBurst);
        const gl::NameId eq10Id = m.nameMap.lookup(sp("(=[10,10_copy])"));
        ASSERT_NE(eq10Id, 0);
        ASSERT_TRUE(m.intKnownStatements.find(gl::StatementKey{ eq10Id, gl::NameMap::MAIN_ID }) != nullptr);
    }

    // 6. Negative: Pass-B equality-premise rule whose equality head becomes reflexive after
    //    unifying the premise equality variables is rejected.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.join_distinct_binding = true;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        seedKnown(m, "(AnchorFTA[1,2,3,4,5,6,7,8])", "main");
        seedKnown(m, "(in[10,1])", "main");
        install(ea, "(>[1,2](=[1,2])(>[](in[1,u_1])(>[](in[2,u_1])(=[1,2]))))", sp("main"));
        addGoal(m, "(coprime[1,2,3,5,9,12])", gl::NameMap::MAIN_ID);
        m.mutatedThisBurst = false;
        ea.integrationProcessor.depositQuiescentJoinCollisionCopies(m, /*allowMainScope=*/true);
        ASSERT_FALSE(m.mutatedThisBurst);
        ASSERT_EQ(m.nameMap.lookup(sp("(=[10,10_copy])")), 0);
    }
}

// Inductive step-lemma computation predicate (`stepRulePremisesComputeVariable`,
// D-1162): in an induction step block
// `(in2[rec,k,s])`, a rule computes an operator's open output at `k` from
// `(in2[r,k,s])`, the operator's value at predecessor `r`, and remaining
// premises that evaluate `openVariable` when `r` and its value are known;
// non-step blocks, zero blocks, missing induction slots, fixed-slot
// mismatches, non-evaluating remaining premises, and duplicate step premises
// are rejected.
TEST(goal_demand, step_rule_premises_compute_variable_matrix) {
    gl::ScratchArena& strArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    const gl::NameId main = gl::NameMap::MAIN_ID;

    // 1. Positive F1-shaped step lemma with bare and u_-prefixed target args.
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), main);
        m.recursionHypothesisId = m.nameMap.encode(sp("(in2[rec,k,s])"));
        const gl::StrSpan bound[3] = {
            sp("(in2[9,u_k,u_s])"), sp("(zzval[u_s,9,u_W,11])"), sp("(in3[11,u_k,12,u_m])")
        };
        const gl::StrSpan bareTarget[4] = { sp("s"), sp("k"), sp("W"), sp("marker") };
        const gl::StrSpan uTarget[4] = { sp("u_s"), sp("u_k"), sp("u_W"), sp("pi_1") };
        ASSERT_TRUE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, bound, 3, sp("12"), strArena));
        ASSERT_TRUE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, uTarget, 4, true, bound, 3, sp("12"), strArena));
    }

    // 2. Positive anchor-bound successor (`in2[9,u_k,3]` with parent anchor `(AnchorFTA[N,z,s,p,m,o,t,d])`).
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory root;
        gl::Memory anchor;
        anchor.parentMemory = &root;
        anchor.setExprKey("(AnchorFTA[N,z,s,p,m,o,t,d])");
        gl::Memory& m = ea.body;
        m.parentMemory = &anchor;
        ASSERT_EQ(m.nameMap.encode(sp("main")), main);
        m.recursionHypothesisId = m.nameMap.encode(sp("(in2[rec,k,s])"));
        const gl::StrSpan bound[4] = {
            sp("(AnchorFTA[u_N,u_z,3,u_p,u_m,u_o,u_t,u_d])"),
            sp("(in2[9,u_k,3])"), sp("(zzval[u_s,9,u_W,11])"), sp("(in3[11,u_k,12,u_m])")
        };
        const gl::StrSpan bareTarget[4] = { sp("s"), sp("k"), sp("W"), sp("marker") };
        const bool matched = ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, bound, 4, sp("12"), strArena);
        m.parentMemory = nullptr;
        ASSERT_TRUE(matched);
    }

    // 3. Positive canonical alias in equivalence class at `main` (`W` == `W2`).
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), main);
        ea.canonicalizer.initializeCanonicalScope(m, main);
        m.recursionHypothesisId = m.nameMap.encode(sp("(in2[rec,k,s])"));
        putClassAt(m, main, { "W", "W2" });
        const gl::StrSpan bound[3] = {
            sp("(in2[9,u_k,u_s])"), sp("(zzval[u_s,9,u_W2,11])"), sp("(in3[11,u_k,12,u_m])")
        };
        const gl::StrSpan bareTarget[4] = { sp("s"), sp("k"), sp("W"), sp("marker") };
        ASSERT_TRUE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, bound, 3, sp("12"), strArena));
    }

    // 4..9. Negative cases: non-step, zero block, non-induction arg, fixed-slot mismatch,
    // non-evaluating relation remainder, duplicate step premise.
    {
        gl::tests::ProverFixture ea("FTA");
        addShotShapes(ea);
        gl::Memory& m = ea.body;
        ASSERT_EQ(m.nameMap.encode(sp("main")), main);
        const gl::StrSpan bareTarget[4] = { sp("s"), sp("k"), sp("W"), sp("marker") };
        const gl::StrSpan goodBound[3] = {
            sp("(in2[9,u_k,u_s])"), sp("(zzval[u_s,9,u_W,11])"), sp("(in3[11,u_k,12,u_m])")
        };

        // 4. Non-step block (`recursionHypothesisId == 0`).
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, goodBound, 3, sp("12"), strArena));

        // 5. Zero block (`=[k,z]`).
        m.recursionHypothesisId = m.nameMap.encode(sp("(=[k,z])"));
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, goodBound, 3, sp("12"), strArena));

        // Enable step hypothesis for 6..9.
        m.recursionHypothesisId = m.nameMap.encode(sp("(in2[rec,k,s])"));

        // 6. Shot arguments do not contain induction variable `k`.
        const gl::StrSpan noKTarget[4] = { sp("s"), sp("j"), sp("W"), sp("marker") };
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, noKTarget, 4, false, goodBound, 3, sp("12"), strArena));

        // 7. Predecessor-value premise disagrees on a fixed slot (`u_V` vs `u_W`).
        const gl::StrSpan badSlotBound[3] = {
            sp("(in2[9,u_k,u_s])"), sp("(zzval[u_s,9,u_V,11])"), sp("(in3[11,u_k,12,u_m])")
        };
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, badSlotBound, 3, sp("12"), strArena));

        // 8. Remaining premise (`preorder`) does not compute `openVariable`.
        const gl::StrSpan relBound[3] = {
            sp("(in2[9,u_k,u_s])"), sp("(zzval[u_s,9,u_W,11])"), sp("(preorder[11,u_k,12,u_m])")
        };
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, relBound, 3, sp("12"), strArena));

        // 9. Duplicate step premise.
        const gl::StrSpan dupStepBound[4] = {
            sp("(in2[9,u_k,u_s])"), sp("(in2[16,u_k,u_s])"),
            sp("(zzval[u_s,9,u_W,11])"), sp("(in3[11,u_k,12,u_m])")
        };
        ASSERT_FALSE(ea.integrationProcessor.stepRulePremisesComputeVariable(
            m, main, sp("zzval"), 3, bareTarget, 4, false, dupStepBound, 4, sp("12"), strArena));
    }
}

// End-to-end marked rule search for a two-present-premise inductive step
// lemma below the four-premise floor (D-1162):
// accepted in an induction step block when the shot asks for the induction
// variable `K`, and refused in non-step blocks, zero blocks, for other
// variables, or when the predecessor premise mismatches a fixed slot.
TEST(goal_demand, marked_rule_search_accepts_step_lemma_below_floor) {
    const char* const f1Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](zzval[1,9,4,11])(>[12](in3[11,10,12,5])(zzval[1,10,4,12])))))";
    const char* const mismatchRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](zzval[2,9,4,11])(>[12](in3[11,10,12,5])(zzval[1,10,4,12])))))";
    const auto runSearch = [](const char* rule, const char* hypothesis, const char* shot) {
        gl::tests::ProverFixture ea("FTA");
            addShotShapes(ea);
        gl::Memory root;
        gl::Memory anchor;
        anchor.parentMemory = &root;
        anchor.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::Memory& m = ea.body;
        m.parentMemory = &anchor;
        if (hypothesis != nullptr) m.recursionHypothesisId = m.nameMap.encode(sp(hypothesis));
        install(ea, rule);
        const std::vector<Variant> found = search(ea, shot, "main");
        m.parentMemory = nullptr;
        return found;
    };

    ASSERT_TRUE(runSearch(f1Rule, nullptr, "(zzval[1,K,4,marker])").empty());
    ASSERT_TRUE(runSearch(f1Rule, "(=[K,2])", "(zzval[1,K,4,marker])").empty());
    {
        const std::vector<Variant> found = runSearch(f1Rule, "(in2[rec,K,3])", "(zzval[1,K,4,marker])");
        ASSERT_EQ(found.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(found[0].marked, std::string("12"));
        ASSERT_TRUE(found[0].identity.find("(in3[11,u_K,marker,5])") != std::string::npos);
    }
    ASSERT_TRUE(runSearch(f1Rule, "(in2[rec,K,3])", "(zzval[1,M,4,marker])").empty());
    ASSERT_TRUE(runSearch(mismatchRule, "(in2[rec,K,3])", "(zzval[1,K,4,marker])").empty());
}

// Phase-3 prefilters in prepareGoalRuleImplicationReductios preserve exact
// contradiction opening with unrelated noise facts and exit early with no
// named-implication rule; prepareWitnessedAtomicExistences preserves output with noise.
TEST(goal_demand, ph3_reductio_and_witnessed_existence_noise_prefilters) {
    const int lv[1] = { 0 };
    // Reductio early exit when no rule contains a named-implication premise.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](in[9,1])(zzhasmin[1,4,9])))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[10,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // Reductio with unrelated noise facts still opens contradiction_(zzsubset[10,1]).
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](zzsubset[9,1])(>[10](in[10,9])(zzhasmin[1,4,9]))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,50,51])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(preorder[1,5,52,53])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzsubset[10,1])")), 0);
    }

    // Witnessed atomic existences in Index mode ignore unrelated noise rows.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[idx,item,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,5,50,51])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(in[52,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))");
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareWitnessedAtomicExistences(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ea.body, ea.body.integrationPrepared, ea.body.lbMemory.canonicalUses.preparedMatches,
            sp("(inSequence[1,item,10])"), sp("main")));
    }

    // Unanchored Depth-1 reductio with a reflexive positive equality premise
    // succeeds even when `intEncodedStatements` has zero `=` or anchor rows.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzsubset"] =
            gl::LogicalEntity("implication", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzsubset[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzhasmin"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_3])" }, "(zzhasmin[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        // Production goal intake interns argument tokens into nameMap; keep intEncodedStatements empty.
        ea.body.nameMap.encode(sp("1"));
        ea.body.nameMap.encode(sp("4"));
        ea.body.nameMap.encode(sp("10"));
        install(ea, "(>[9](zzsubset[9,1])(>[](=[9,9])(zzhasmin[1,4,9])))");
        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(zzhasmin[1,4,10])")), mainId });
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareGoalRuleImplicationReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_(zzsubset[10,1])")), 0);
    }
}

namespace {

    /// @brief The rule of row 79 of HWD2 in the fixture's names, with one
    ///        word for A and R: A(j) = a (`in2[1,2,u_13]`, 13 a function at
    ///        `main`) and i + 0 = j (`in3[3,u_2,1,u_4]`, 2 and 4 arguments of
    ///        the anchor) give A(i) = a (`in2[3,2,u_13]`).
    const char* const kShiftRule = "(>[1,2](in2[1,2,u_13])(>[3](in3[3,u_2,1,u_4])(in2[3,2,u_13])))";

    /// @brief The goal A(9) = b of the subproof: the value of the function 13
    ///        at 9, a goal of the class that asks.
    const char* const kShiftGoal = "(in2[9,b,13])";

    /// @brief The question of the rule bound to the goal and its demand key:
    ///        the sum 9 + 0.
    const char* const kSumKey = "(in3[9,2,marker,4])";

} // namespace

// The goal class (D-1052,
// D-1114): a goal states the value of
// a function at an index when it is an `in2` statement whose function is a
// function at the goal's scope and no anchor argument. True for the value of
// 13 at 9; false for a goal of another predicate, for the anchor function 3
// as written, for 16 in the class of the anchor argument 3 at the child
// scope, and for 14, held only at an unmarked slot.
TEST(goal_demand, a_goal_states_a_function_value_only_in_its_class) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    gl::AdmissionMemory& admission = f.ea.admissionMemory;
    ASSERT_TRUE(admission.goalStatesFunctionValue(m, sp("(in2[9,b,13])"), child));
    ASSERT_TRUE(admission.goalStatesFunctionValue(m, sp("(in2[9,b,13])"), gl::NameMap::MAIN_ID));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(in3[9,13,b,4])"), child));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(preorder[1,4,9,7])"), child));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(in[9,1])"), child));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(in2[9,b,3])"), child));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(in2[9,b,14])"), child));
    putClassAt(m, child, { "3", "16" });
    ASSERT_TRUE(admission.functionKnownAtOrAbove(m, sp("16"), child));
    ASSERT_FALSE(admission.goalStatesFunctionValue(m, sp("(in2[9,b,16])"), child));
}

// The write half of the goal's function value demand
// (D-1052): called for a goal of the class, it
// files `(in2[9,marker,13])` at the goal's scope and not at `main`, and the
// existence parked there is replayed; a second call adds no value.
TEST(goal_demand, the_write_of_a_goal_function_value_demand) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    parkLaw(f.ea, m, "(in2[9,marker,13])", f.child);
    f.ea.admissionMemory.writeGoalFunctionValueDemand(m, sp("(in2[9,b,13])"), child);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,13])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,13])", "main"));
    ASSERT_TRUE(lawMailedAt(m, f.child));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    const int32_t prepared = m.integrationPreparedMarker.count();
    f.ea.admissionMemory.writeGoalFunctionValueDemand(m, sp("(in2[9,b,13])"), child);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_EQ(m.integrationPreparedMarker.count(), prepared);
}

// A rule that concludes a goal of the class asks for its one open atomic
// function value (D-1114): the rule
// of row 79 bound to the goal A(9) = b in a subproof has no compound premise
// to shoot, and its one open value is the sum 9 + 0 at the anchor's +. The
// rule read hands the question `in3[9,2,marker,4]`; the goals' pass files the
// key at the goal's scope and not at `main`, and the existence parked under
// it there is replayed. No shot is recorded.
TEST(goal_demand, a_goal_rule_asks_for_its_open_sum) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    install(f.ea, kShiftRule);
    ASSERT_TRUE(f.ea.admissionMemory.goalStatesFunctionValue(m, sp(kShiftGoal), f.childId()));
    const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
    ASSERT_TRUE(read.shots.empty());
    ASSERT_TRUE((read.questions == std::vector<std::string>{ kSumKey }));
    ASSERT_TRUE(ruleQuestions(f.ea, kShiftGoal, f.child.c_str(), /*askValues=*/false).questions.empty());
    parkLaw(f.ea, m, kSumKey, f.child);
    ASSERT_FALSE(lawMailedAt(m, f.child));
    addGoal(m, kShiftGoal, f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt(kSumKey, f.child));
    ASSERT_FALSE(f.demandAt(kSumKey, "main"));
    ASSERT_TRUE(lawMailedAt(m, f.child));
    ASSERT_EQ(m.lbMemory.goalShots.count(), 0);
}

// A goal outside the class asks no atomic value, although the rule that
// concludes it has exactly the one open atomic premise
// (D-1114): a typing `in`, an order
// `preorder`, an operation `in3`, the value of the anchor function 3 and the
// value of 14, which is no function. The rule read with the value path open
// would hand the sum's question; the goals' pass files no key for it.
TEST(goal_demand, a_goal_outside_the_class_asks_no_atomic_value) {
    const std::pair<const char*, const char*> cases[] = {
        { "(>[1,3](in3[3,u_2,1,u_4])(>[](in[1,u_1])(in[3,u_1])))", "(in[9,1])" },
        { "(>[1,3](in3[3,u_2,1,u_4])(>[](preorder[u_1,u_4,1,u_7])(preorder[u_1,u_4,3,u_7])))",
          "(preorder[1,4,9,7])" },
        { "(>[1,3,5](in3[3,u_2,1,u_4])(>[](=[1,5])(in3[3,u_2,5,u_4])))", "(in3[9,2,c,4])" },
        { "(>[1,2](in2[1,2,u_3])(>[3](in3[3,u_2,1,u_4])(in2[3,2,u_3])))", "(in2[9,b,3])" },
        { "(>[1,2](in2[1,2,u_14])(>[3](in3[3,u_2,1,u_4])(in2[3,2,u_14])))", "(in2[9,b,14])" } };
    for (const auto& c : cases) {
        FunctionGoalFixture f;
        gl::Memory& m = f.m;
        install(f.ea, c.first);
        const RuleQuestions read = ruleQuestions(f.ea, c.second, f.child.c_str());
        ASSERT_TRUE((read.questions == std::vector<std::string>{ kSumKey }));
        ASSERT_FALSE(f.ea.admissionMemory.goalStatesFunctionValue(m, sp(c.second), f.childId()));
        addGoal(m, c.second, f.childId());
        f.ea.admissionMemory.askRulesOfGoals(m);
        ASSERT_FALSE(f.demandAt(kSumKey, f.child));
        ASSERT_FALSE(f.demandAt(kSumKey, "main"));
    }
}

// A rule asks nothing when its value premise has a second open argument, or
// when another premise names an open variable other than the value
// (D-1114): the rule read hands no
// question, and the goals' pass files nothing beyond the goal's own function
// value demand.
TEST(goal_demand, a_goal_rule_with_a_second_open_variable_asks_nothing) {
    for (const char* rule : {
            // The sum premise has two open arguments, 5 and 1.
            "(>[1,2](in2[1,2,u_13])(>[3,5](in3[3,5,1,u_4])(in2[3,2,u_13])))",
            // A second premise names the value 1 and the open 6.
            "(>[1,2,6](in2[1,2,u_13])(>[](in2[1,6,u_14])(>[3](in3[3,u_2,1,u_4])(in2[3,2,u_13]))))" }) {
        FunctionGoalFixture f;
        gl::Memory& m = f.m;
        install(f.ea, rule);
        const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
        ASSERT_TRUE(read.shots.empty());
        ASSERT_TRUE(read.questions.empty());
        f.fileGoalValue(kShiftGoal, f.childId());
        const int32_t admissions = m.overallHashMemory.admissionMap.count();
        addGoal(m, kShiftGoal, f.childId());
        f.ea.admissionMemory.askRulesOfGoals(m);
        ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
        ASSERT_FALSE(f.demandAt(kSumKey, f.child));
    }
}

// A rule with a premise of a shot's shape asks one question, its shot
// (D-1114): bound to a goal of the
// class, the rule with the compound `zzop` and a second premise `in2[x1,10,3]`
// (a value of the anchor function 3 at the shot's output) gives the shot and
// no value question, and the goals' pass records the shot and files no key
// for that value; when the compound's shot fails (another premise names an
// open 12), the rule asks nothing at all.
TEST(goal_demand, a_goal_rule_with_a_shot_asks_no_atomic_value) {
    const char* const goal = "(in2[x1,a1,13])";
    {
        FunctionGoalFixture f;
        gl::Memory& m = f.m;
        install(f.ea, "(>[9,10,11](zzop[u_2,u_6,9,10])(>[](in2[11,10,u_3])(in2[11,9,u_13])))");
        ASSERT_TRUE(f.ea.admissionMemory.goalStatesFunctionValue(m, sp(goal), gl::NameMap::MAIN_ID));
        const RuleQuestions read = ruleQuestions(f.ea, goal, "main");
        ASSERT_TRUE((read.shots == std::vector<std::string>{ "(zzop[2,6,a1,marker])" }));
        ASSERT_TRUE(read.questions.empty());
        addGoal(m, goal, gl::NameMap::MAIN_ID);
        f.ea.admissionMemory.askRulesOfGoals(m);
        ASSERT_TRUE(shotRecordedAtMain(m, "(zzop[2,6,a1,marker])"));
        ASSERT_FALSE(f.demandAt("(in2[x1,marker,3])", "main"));
    }
    FunctionGoalFixture f;
    install(f.ea,
        "(>[9,10,11,12](zzop[u_2,u_6,9,10])(>[](in2[12,10,u_3])(>[](in2[11,12,u_5])(in2[11,9,u_13]))))");
    const RuleQuestions read = ruleQuestions(f.ea, goal, "main");
    ASSERT_TRUE(read.shots.empty());
    ASSERT_TRUE(read.questions.empty());
}

// The value demand needs a function that exists and is single-valued there
// (D-1114): of three rules that
// conclude a goal of the class, the one asking the value of the anchor
// function 3 files its key at the goal's scope; the one asking the value of
// 14 (held only at an unmarked slot, no anchor argument) and the one asking a
// sum under 13 (an operation of two that is no anchor argument) file nothing.
TEST(goal_demand, a_goal_rule_value_needs_a_given_function) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    install(f.ea, "(>[1,2](in2[1,2,u_13])(>[3](in2[3,1,u_3])(in2[3,2,u_13])))");
    install(f.ea, "(>[1,2](in2[1,2,u_13])(>[3](in2[3,1,u_14])(in2[3,2,u_13])))");
    install(f.ea, "(>[1,2](in2[1,2,u_13])(>[3](in3[3,u_2,1,u_13])(in2[3,2,u_13])))");
    const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
    ASSERT_TRUE(read.shots.empty());
    ASSERT_EQ(read.questions.size(), static_cast<std::size_t>(3));
    for (const char* question : { "(in2[9,marker,3])", "(in2[9,marker,14])", "(in3[9,2,marker,13])" })
        ASSERT_TRUE(std::find(read.questions.begin(), read.questions.end(), question) != read.questions.end());
    addGoal(m, kShiftGoal, f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,3])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,14])", f.child));
    ASSERT_FALSE(f.demandAt("(in3[9,2,marker,13])", f.child));
}

// The demand is filed once (D-1114):
// a second goals' pass and a direct call of the filer add no value under the
// key, prepare nothing, mint no integration name and wake no source parked
// under the key in between.
TEST(goal_demand, a_goal_rule_value_is_demanded_once) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    install(f.ea, kShiftRule);
    addGoal(m, kShiftGoal, child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt(kSumKey, f.child));
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), gl::StrSpan(f.child), key));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    const int32_t values = m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key));
    const int32_t prepared = m.integrationPreparedMarker.count();
    const int integrationNames = m.startIntPi;
    parkLaw(f.ea, m, kSumKey, f.child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    f.ea.admissionMemory.fileGoalRuleValueDemand(m, sp(kSumKey), child);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), values);
    ASSERT_EQ(m.integrationPreparedMarker.count(), prepared);
    ASSERT_EQ(m.startIntPi, integrationNames);
    ASSERT_FALSE(lawMailedAt(m, f.child));
}

// The filer called directly (D-1114):
// a value of the anchor function 3 is demanded (unlike a goal that states such
// a value, D-1052); a value of 14, which is no function, and a sum under 13,
// which is no anchor operation, are not; a sum under 17, in the class of the
// anchor's 4 at the goal's scope, is demanded under the key the writer spells
// with 4.
TEST(goal_demand, a_direct_call_files_the_goal_rule_value_demand) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    f.ea.admissionMemory.fileGoalRuleValueDemand(m, sp("(in2[9,marker,3])"), child);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,3])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,3])", "main"));
    const int32_t admissions = m.overallHashMemory.admissionMap.count();
    f.ea.admissionMemory.fileGoalRuleValueDemand(m, sp("(in2[9,marker,14])"), child);
    f.ea.admissionMemory.fileGoalRuleValueDemand(m, sp("(in3[9,2,marker,13])"), child);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), admissions);
    putClassAt(m, child, { "4", "17" });
    ASSERT_TRUE(f.ea.canonicalTemplates.canonicalArgumentAtScope(m, sp("17"), child).toStdString() == "4");
    f.ea.admissionMemory.fileGoalRuleValueDemand(m, sp("(in3[9,2,marker,17])"), child);
    ASSERT_TRUE(f.demandAt("(in3[9,2,marker,4])", f.child));
}

// The `in2` arm of the filer through the rule read
// (D-1114): a rule that concludes the
// goal A(9) = b and lacks the value of 15, a function known at `main` and no
// anchor argument, at 9 asks `in2[9,marker,15]`, and the goals' pass files it
// at the goal's scope.
TEST(goal_demand, a_goal_rule_asks_the_value_of_a_known_function) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    f.ea.parameters.trackHistory = true;
    f.row("(sequence[1,4,2,10,15])");
    f.ea.parameters.trackHistory = false;
    ASSERT_TRUE(f.ea.admissionMemory.functionKnownAtOrAbove(m, sp("15"), f.childId()));
    install(f.ea, "(>[1,2](in2[1,2,u_13])(>[3](in2[3,1,u_15])(in2[3,2,u_13])))");
    const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
    ASSERT_TRUE((read.questions == std::vector<std::string>{ "(in2[9,marker,15])" }));
    addGoal(m, kShiftGoal, f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt("(in2[9,marker,15])", f.child));
    ASSERT_FALSE(f.demandAt("(in2[9,marker,15])", "main"));
}

// A rule with two premises of the value's shape asks nothing
// (D-1114): the sum 9 + 0 and the
// value of the anchor function 3 at 9 are both open, with outputs of their
// own or with one shared output; the rule read hands no question, and the
// goals' pass files neither key.
TEST(goal_demand, a_goal_rule_with_two_open_values_asks_nothing) {
    for (const char* rule : {
            "(>[1,2,5](in2[1,2,u_13])(>[3](in3[3,u_2,1,u_4])(>[](in2[3,5,u_3])(in2[3,2,u_13]))))",
            "(>[1,2](in2[1,2,u_13])(>[3](in3[3,u_2,1,u_4])(>[](in2[3,1,u_3])(in2[3,2,u_13]))))" }) {
        FunctionGoalFixture f;
        gl::Memory& m = f.m;
        install(f.ea, rule);
        const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
        ASSERT_TRUE(read.shots.empty());
        ASSERT_TRUE(read.questions.empty());
        addGoal(m, kShiftGoal, f.childId());
        f.ea.admissionMemory.askRulesOfGoals(m);
        ASSERT_FALSE(f.demandAt(kSumKey, f.child));
        ASSERT_FALSE(f.demandAt("(in2[9,marker,3])", f.child));
    }
}

// The order of the writes for a goal of the class
// (D-1114): the goal's own function
// value demand is written before the demands of its rules' questions, so its
// key is the earlier entry of the admission map.
TEST(goal_demand, a_goal_writes_its_own_value_demand_before_its_rules_questions) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    install(f.ea, kShiftRule);
    addGoal(m, kShiftGoal, f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    int64_t ownKey = 0;
    int64_t sumKey = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp("(in2[9,marker,13])"),
        gl::StrSpan(f.child), ownKey));
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), gl::StrSpan(f.child), sumKey));
    const int32_t ownEntry = m.overallHashMemory.admissionMap.lookup(ownKey);
    const int32_t sumEntry = m.overallHashMemory.admissionMap.lookup(sumKey);
    ASSERT_TRUE(ownEntry != 0 && sumEntry != 0);
    ASSERT_TRUE(ownEntry < sumEntry);
}

// The value path through the anchor premise and through the canonical
// reading (D-1114): the rule in its
// theorem-store form keeps its anchor variables, and the read binds them to
// the block's anchor, so the sum premise `in3[22,2,20,4]` asks
// `in3[9,2,marker,4]`; a goal spelled with 16, in the class of the
// representative 13 at the child scope, binds the rule's head over 13 only in
// the canonical names, and asks the same.
TEST(goal_demand, a_goal_rule_asks_through_its_anchor_and_the_canonical_names) {
    const char* const anchoredRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[20,21](in2[20,21,u_13])"
        "(>[22](in3[22,2,20,4])(in2[22,21,u_13]))))";
    {
        FunctionGoalFixture f;
        gl::Memory& m = f.m;
        install(f.ea, anchoredRule);
        const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
        ASSERT_TRUE((read.questions == std::vector<std::string>{ kSumKey }));
        addGoal(m, kShiftGoal, f.childId());
        f.ea.admissionMemory.askRulesOfGoals(m);
        ASSERT_TRUE(f.demandAt(kSumKey, f.child));
    }
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    const gl::NameId child = f.childId();
    putClassAt(m, child, { "13", "16" });
    ASSERT_TRUE(f.ea.canonicalTemplates.canonicalArgumentAtScope(m, sp("16"), child).toStdString() == "13");
    install(f.ea, kShiftRule);
    ASSERT_TRUE(f.ea.admissionMemory.goalStatesFunctionValue(m, sp("(in2[9,b,16])"), child));
    const RuleQuestions read = ruleQuestions(f.ea, "(in2[9,b,16])", f.child.c_str());
    ASSERT_TRUE((read.questions == std::vector<std::string>{ kSumKey }));
    addGoal(m, "(in2[9,b,16])", child);
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_TRUE(f.demandAt(kSumKey, f.child));
}

// Only a function application and an operation are asked
// (D-1114): `zzatom`, a synthetic
// atomic core with the configuration of `in2` (one uniquely definable output
// slot), has the shape of a function value and is not compound, but the rule
// read hands no question for it, so the filer never sees it.
TEST(goal_demand, a_goal_rule_asks_no_value_of_another_atomic_core) {
    FunctionGoalFixture f;
    gl::Memory& m = f.m;
    gl::CompiledDefinitionRegistry& registry = f.ea.definitions;
    ce::CoreExpressionConfig config = gl::CompiledDefinitionFixture::coreExpressionMap(registry).at("in2");
    config.signature = "(zzatom[1,2,3])";
    config.definition = config.signature;
    gl::CompiledDefinitionFixture::coreExpressionMap(registry)["zzatom"] = config;
    gl::CompiledDefinitionFixture::compiledExpressions(registry)["zzatom"] =
        gl::LogicalEntity("atomic", {}, "(zzatom[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::expressionsFromConfig(registry).insert("zzatom");
    gl::CompiledDefinitionFixture::sync(registry);
    int32_t outSlot = -1;
    bool compound = true;
    ASSERT_TRUE(f.ea.admissionPolicy.functionValueShape(sp("(zzatom[u_9,1,u_4])"), outSlot, compound));
    ASSERT_FALSE(compound);
    ASSERT_EQ(outSlot, 1);
    install(f.ea, "(>[1,2](in2[1,2,u_13])(>[3](zzatom[3,1,u_4])(in2[3,2,u_13])))");
    const RuleQuestions read = ruleQuestions(f.ea, kShiftGoal, f.child.c_str());
    ASSERT_TRUE(read.shots.empty());
    ASSERT_TRUE(read.questions.empty());
    addGoal(m, kShiftGoal, f.childId());
    f.ea.admissionMemory.askRulesOfGoals(m);
    ASSERT_FALSE(f.demandAt("(zzatom[9,marker,4])", f.child));
}

// Positive 1 (D-1105): `implication25`-shaped
// two-premise equality rule `(>[7](in[7,1])(>[8](in3[7,2,8,5])(=[2,8])))` with
// `(in[x,1])`, `(in3[x,y,10,5])`, and negated head `!(=[10,2])` opens
// `main_boundary_contradiction_!(=[2,y])`, proves `!(=[2,y])` on discharge,
// and stays idempotent on a repeated quiescent call.
TEST(goal_demand, prepare_quiescent_rule_equality_reductios_implication25_and_discharge) {
    const int lv[1] = { 0 };
    const auto mintEqInOrAtom = [](gl::tests::ProverFixture& ea,
            const std::string& a, const std::string& b, const std::string& c) -> std::string {
        std::vector<int> perm;
        const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_1,u_2])", "(in[u_1,u_3])" }, 3, nullptr, &perm);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        const std::string args[3] = { a, b, c };
        assert(perm.size() == 3u);
        return "(" + orName + "[" + args[perm[0] - 1] + ","
            + args[perm[1] - 1] + "," + args[perm[2] - 1] + "])";
    };
    gl::tests::ProverFixture ea("FTA");
    const std::string orAtom = mintEqInOrAtom(ea, "y", "2", "1");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

    install(ea, "(>[7](in[7,u_1])(>[8](in3[7,u_2,8,u_5])(=[u_2,8])))");
    ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    ea.body.intToBeProved.mint(gl::StatementKey{
        ea.body.nameMap.encode(sp("(in[y,1])")), mainId });
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
    ASSERT_TRUE(ea.body.mutatedThisBurst);

    const std::string contraScope = "main_boundary_contradiction_!(=[2,y])";
    ASSERT_NE(ea.body.nameMap.lookup(gl::StrSpan(contraScope)), 0);
    ASSERT_NE(gl::lookupStatementFlags(ea.body.intKnownStatements, ea.body.nameMap,
        sp("(=[2,y])"), gl::StrSpan(contraScope)), nullptr);

    // Repeating at quiescence before discharge mutates nothing.
    const int32_t prepAfterOpen = ea.body.integrationPrepared.count();
    ea.body.mutatedThisBurst = false;
    ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_EQ(ea.body.integrationPrepared.count(), prepAfterOpen);

    // Seeding the rule-derived equality head `(=[10,2])` inside `contraScope` opposes `!(=[10,2])`
    // at `main`, so `dischargeContradictionScopes` emits `!(=[2,y])` at `main` on internal mail.
    ea.statementMemory.addExprToMemoryBlock(sp("(=[10,2])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(contraScope), false);
    ea.goalProcessor.dischargeContradictionScopes(ea.body, ea.body.nextIterationInternalMail);

    const gl::Mail nextMail = gl::makeHeapMail(
        ea.body.nextIterationInternalMail, ea.body.nameMap, ea.body.originInterner);
    bool provenAtMain = false;
    for (const auto& st : nextMail.statements) {
        if (st.first.original == "!(=[2,y])" && st.first.validityName == "main") {
            provenAtMain = true;
            break;
        }
    }
    ASSERT_TRUE(provenAtMain);
}

// Positive 2 (D-1105): Anchor* chain (`implication5264`
// shape) respects demand triggers, scope visibility, and shallowest-first ancestor dedup:
// (a) direct `!(=[2,y])` goal at `childId` with `!(=[2,10])` only in `childId` opens at `childId` only;
// (b) unresolved OR equality disjunct + `!(=[2,10])` at `main` with open goal in `childId` opens at `main` only.
TEST(goal_demand, prepare_quiescent_rule_equality_reductios_anchor_descendant_and_ancestor_dedup) {
    const int lv[1] = { 0 };
    const char* kAnchorRule =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[2,7,8,5])(=[2,8])))";

    // (a) Direct `!(=[2,y])` open goal + descendant-only negative head opens strictly at `childId`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or12[y,6,10])_((a))"));
        const std::string childName = ea.body.nameMap.decode(childId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, childId);

        install(ea, kAnchorRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[y,x,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[2,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("!(=[2,y])")), childId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.nameMap.lookup(sp("main_boundary_contradiction_!(=[2,y])")), 0);
        ASSERT_NE(ea.body.nameMap.lookup(gl::StrSpan(childName + "_boundary_contradiction_!(=[2,y])")), 0);
    }

    // (b) Main-scope unresolved OR equality disjunct + negative head with descendant goal opens at `main` only.
    {
        gl::tests::ProverFixture ea("FTA");
        std::vector<int> perm;
        const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_1,u_2])", "(in[u_1,u_3])" }, 3, nullptr, &perm);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ASSERT_EQ(perm.size(), 3u);
        const std::string baseArgs[3] = { "y", "2", "1" };
        const std::string orAtom = "(" + orName + "[" + baseArgs[perm[0] - 1] + ","
            + baseArgs[perm[1] - 1] + "," + baseArgs[perm[2] - 1] + "])";

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId childId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or12[y,6,10])_((a))"));
        const std::string childName = ea.body.nameMap.decode(childId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, childId);

        install(ea, kAnchorRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[y,x,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[2,10])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

        ea.body.intToBeProved.mint(gl::StatementKey{
            ea.body.nameMap.encode(sp("(in[y,1])")), childId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_!(=[2,y])")), 0);
        ASSERT_EQ(ea.body.nameMap.lookup(gl::StrSpan(childName + "_boundary_contradiction_!(=[2,y])")), 0);
    }

    // (c) Induction-fence reachability (`ScopeSyntax::fenceRootOf`):
    //     Facts and unresolved OR disjunct inside `main_boundary_is_..._y` serve open goal at `main` ONLY,
    //     opening `..._boundary_contradiction_!(=[2,y])` at `_is_` (not when goal is in sibling `ordis_`).
    {
        const auto runFenceCase = [&](bool siblingGoalOnly) -> bool {
            gl::tests::ProverFixture ea("FTA");
            std::vector<int> perm;
            const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
                { "(=[u_1,u_2])", "(in[u_1,u_3])" }, 3, nullptr, &perm);
            ea.supportingRuleCompiler.compileDisintegrationPackages();
            const std::string baseArgs[3] = { "y", "2", "1" };
            const std::string orAtom = "(" + orName + "[" + baseArgs[perm[0] - 1] + ","
                + baseArgs[perm[1] - 1] + "," + baseArgs[perm[2] - 1] + "])";

            ea.parameters.trackHistory = false;
            ea.body.isActive = true;
            ea.body.level = 0;
            const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
            const gl::NameId isId = ea.body.nameMap.encodePush(mainId, sp("is_(in3[marker1,marker2,u_9,u_5])_y"));
            const gl::NameId sibId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or12[y,6,10])_((s))"));
            const std::string isName = ea.body.nameMap.decode(isId);
            ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
            ea.canonicalizer.initializeCanonicalScope(ea.body, isId);
            ea.canonicalizer.initializeCanonicalScope(ea.body, sibId);

            install(ea, kAnchorRule);
            ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            ea.statementMemory.addExprToMemoryBlock(sp("!(=[2,10])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            ea.statementMemory.addExprToMemoryBlock(sp("(in3[y,x,10,5])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(isName), false);
            ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(isName), false);

            ea.body.intToBeProved.mint(gl::StatementKey{
                ea.body.nameMap.encode(sp("(in[x,1])")), siblingGoalOnly ? sibId : mainId });
            ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

            ea.body.mutatedThisBurst = false;
            ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
            const bool openedAtIs =
                ea.body.nameMap.lookup(gl::StrSpan(isName + "_boundary_contradiction_!(=[2,y])")) != 0;
            return ea.body.mutatedThisBurst && openedAtIs;
        };
        ASSERT_TRUE(runFenceCase(false));
        ASSERT_FALSE(runFenceCase(true));
    }
}

// Negative / guardrail matrix + I-84 deterministic ordering for
// `IntegrationProcessor::prepareQuiescentRuleEqualityReductios`.
TEST(goal_demand, prepare_quiescent_rule_equality_reductios_guardrails_and_determinism) {
    const int lv[1] = { 0 };
    const char* kRule = "(>[7](in[7,1])(>[8](in3[7,2,8,5])(=[2,8])))";

    // Negative 1: Mismatch at non-value operator slot (slot 3: 4 != 5) opens nothing.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, kRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,2,10,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[4,5])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 2: Strictly >1 value-slot mismatch (`(in[z,1])` + `(in3[x,y,10,5])`) opens nothing.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, kRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[z,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,y])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 3: Already-known symmetric inequality `!(=[y,2])` skips opening `!(=[2,y])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, kRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[y,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,y])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 3b: Non-`=` rule head `(in[...])` is ignored even with 1 value mismatch and `!(in[...])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, "(>[7](in3[7,2,10,5])(in[7,1]))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,y])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 3c: `=`-headed rule with 3 non-anchor premises exceeds the `1..2` premise bound and opens nothing.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, "(>[7](in[7,1])(>[8](in2[7,8,3])(>[9](in3[7,2,8,5])(=[2,8]))))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[x,10,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,y])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 3d: Demand gating: (a) unrelated open goal `(=[y,6])` with no OR equality disjunct opens nothing;
    // (b) compiled OR whose non-equality disjunct `(in[y,1])` is already satisfied opens nothing.
    {
        gl::tests::ProverFixture ea("FTA");
        std::vector<int> perm;
        const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_1,u_2])", "(in[u_1,u_3])" }, 3, nullptr, &perm);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ASSERT_EQ(perm.size(), 3u);
        const std::string baseArgs[3] = { "y", "2", "1" };
        const std::string orAtom = "(" + orName + "[" + baseArgs[perm[0] - 1] + ","
            + baseArgs[perm[1] - 1] + "," + baseArgs[perm[2] - 1] + "])";

        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        install(ea, kRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[y,6])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        // (a) No demanded equality -> opens nothing.
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);

        // (b) OR fact present, but non-equality disjunct `(in[y,1])` is already satisfied -> opens nothing.
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[y,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Negative 4: Guardrails (empty goals, contradiction-only goal, compressor_mode,
    // ban_disintegration, skip_eq_classes, join engine).
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId contraId = ea.body.nameMap.encodePush(mainId, sp("contradiction_(in[1,1])"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, contraId);
        install(ea, kRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,y,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        // Empty `intToBeProved`:
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Goal only inside a contradiction scope:
        const gl::StatementKey contraGoal{ ea.body.nameMap.encode(sp("!(=[2,y])")), contraId };
        ea.body.intToBeProved.mint(contraGoal);
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);

        // Active goal at main with disabled parameter switches:
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,y])")), mainId });
        ea.parameters.compressor_mode = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.compressor_mode = false;

        ea.parameters.ban_disintegration = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.ban_disintegration = false;

        ea.parameters.skip_eq_classes = true;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ea.parameters.skip_eq_classes = false;

        ea.parameters.inference_engine = gl::InferenceEngine::join;
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
    }

    // Determinism (I-84): Reversed fact/scope insertion order produces identical sorted scope mints.
    {
        const auto runWithOrder = [&](bool reverseInsert) -> std::vector<std::string> {
            gl::tests::ProverFixture ea("FTA");
            ea.parameters.trackHistory = false;
            ea.body.isActive = true;
            ea.body.level = 0;
            const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
            const gl::NameId b1 = ea.body.nameMap.encodePush(mainId, sp("ordis_(or0[1,2])_((alpha))"));
            const gl::NameId b2 = ea.body.nameMap.encodePush(mainId, sp("ordis_(or0[1,2])_((beta))"));
            const std::string b1Name = ea.body.nameMap.decode(b1);
            const std::string b2Name = ea.body.nameMap.decode(b2);
            ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
            ea.canonicalizer.initializeCanonicalScope(ea.body, b1);
            ea.canonicalizer.initializeCanonicalScope(ea.body, b2);

            install(ea, kRule);
            ea.statementMemory.addExprToMemoryBlock(sp("(in[x,1])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
            if (!reverseInsert) {
                ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,yb,10,5])"), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(b1Name), false);
                ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,ya,10,5])"), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(b2Name), false);
            } else {
                ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,ya,10,5])"), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(b2Name), false);
                ea.statementMemory.addExprToMemoryBlock(sp("(in3[x,yb,10,5])"), ea.body, -1, 0,
                    lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(b1Name), false);
            }
            ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,ya])")), b2 });
            ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[2,yb])")), b1 });
            ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

            ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
            std::vector<std::string> minted;
            for (int32_t i = 1; i <= ea.body.lbMemory.contradictionScopes.count(); ++i) {
                const gl::NameId sc = static_cast<gl::NameId>(
                    ea.body.lbMemory.contradictionScopes.decodeKey(i));
                minted.push_back(ea.body.nameMap.decode(sc));
            }
            return minted;
        };
        const std::vector<std::string> orderFwd = runWithOrder(false);
        const std::vector<std::string> orderRev = runWithOrder(true);
        ASSERT_EQ(orderFwd.size(), 2u);
        ASSERT_EQ(orderFwd, orderRev);
    }
}

// Positive + Negative (D-1105): Functional `Case B` (`Omit1`)
// rule `in3[x,y,z1,5] & in3[x,y,z2,5] => (=[z1,z2])` and already-known perturbed fact skip:
// (a) `in3[a',b,c,5]` + `in3[a,b,d,5]` + `!(=[c,d])` + `!(=[a,a'])` goal opens `!(=[a,a'])`;
// (b) missing `in3[a,b,d,5]` (`omit1` miss) opens nothing;
// (c) already-known perturbed `in3[a,b,c,5]` (both in `Omit1` and in `implication25`) opens nothing;
// (d) symmetric `!(=[d,u])` in `NegEq` `otherP` triggers when `!(=[u,v])` demand unblocks it.
TEST(goal_demand, prepare_quiescent_rule_equality_reductios_omit1_and_known_perturbed_skip) {
    const int lv[1] = { 0 };
    const char* kFuncRule = "(>[7,8,9,10](in3[7,8,9,5])(>[](in3[7,8,10,5])(=[9,10])))";

    // (a) `Omit1` Case B hit opens `main_boundary_contradiction_!(=[a,aa])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, kFuncRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[aa,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,b,d,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[c,d])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[a,aa])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_!(=[a,aa])")), 0);
    }

    // (b) Missing `in3[a,b,d,5]` (`omit1` bucket empty) opens nothing.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, kFuncRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[aa,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[c,d])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[a,aa])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // (c1) Already-known perturbed `in3[a,b,c,5]` in `Omit1` skips `!(=[a,aa])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, kFuncRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[aa,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,b,d,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[c,d])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[a,aa])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // (c2) Already-known perturbed `(in[b,1])` skips opening `!(=[a,b])` via `implication25`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, "(>[7](in[7,u_1])(>[8](in3[7,u_2,8,u_5])(=[u_2,8])))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in[a,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in[b,1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,2,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,2])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[a,b])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // (d) Symmetric `!(=[u,v])` `otherP` (`OtherMode::NegEq`) opens reductio on `!(=[a,aa])`.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, "(>[7,8](in3[7,8,10,5])(>[]!(=[7,10])(=[8,2])))");
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,aa,10,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[10,a])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[2,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("!(=[9,aa])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_!(=[9,aa])")), 0);
    }
}

// Compiled-OR equality disjuncts between two unfixed terms (neither a main anchor
// argument nor the matched rule's constant at `missSlot`) do not open a full-block
// `contradiction_!(=[a,aa])` scope, while a direct `!(=[a,aa])` open goal still does.
TEST(goal_demand, prepare_quiescent_rule_equality_reductios_skips_unfixed_or_witness_pair) {
    const int lv[1] = { 0 };
    const char* kFuncRule = "(>[7,8,9,10](in3[7,8,9,5])(>[](in3[7,8,10,5])(=[9,10])))";
    const auto mintEqInOrAtom = [](gl::tests::ProverFixture& ea,
            const std::string& a, const std::string& b, const std::string& c) -> std::string {
        std::vector<int> perm;
        const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
            { "(=[u_1,u_2])", "(in[u_1,u_3])" }, 3, nullptr, &perm);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        const std::string args[3] = { a, b, c };
        assert(perm.size() == 3u);
        return "(" + orName + "[" + args[perm[0] - 1] + ","
            + args[perm[1] - 1] + "," + args[perm[2] - 1] + "])";
    };

    // Unfixed compiled-OR witness pair (neither term is an anchor arg or missSlot constant) -> skipped.
    {
        gl::tests::ProverFixture ea("FTA");
        const std::string orAtom = mintEqInOrAtom(ea, "w1", "w2", "1");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, kFuncRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[w2,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[w1,b,d,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[c,d])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in[w1,1])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.integrationPrepared.count(), 0);
    }

    // Same pair backed by a main anchor row containing `w2` -> opens.
    {
        gl::tests::ProverFixture ea("FTA");
        const std::string orAtom = mintEqInOrAtom(ea, "w1", "w2", "1");
        ea.parameters.trackHistory = false;
        ea.body.isActive = true;
        ea.body.level = 0;
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

        install(ea, kFuncRule);
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,w2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[w2,b,c,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[w1,b,d,5])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("!(=[c,d])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(orAtom), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in[w1,1])")), mainId });
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.prepareQuiescentRuleEqualityReductios(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_NE(ea.body.nameMap.lookup(sp("main_boundary_contradiction_!(=[w1,w2])")), 0);
    }
}

TEST(goal_demand, demand_quiescent_deep_preimage_witnesses_wakes_and_guards) {
    const auto sp = [](const std::string& s) { return gl::StrSpan(s.data(), static_cast<int32_t>(s.size())); };
    const int lv[] = { 1 };
    constexpr const char* kPeano6 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(>[11](in2[11,9,3])(in3[7,10,11,4])))))";

    const auto installRule = [&](gl::tests::ProverFixture& ea, const char* ruleText, gl::StrSpan scope) {
        install(ea, ruleText, scope);
        ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
    };

    const auto setupPeanoSubScope = [&](gl::tests::ProverFixture& ea, gl::Memory& anchorBlock,
                                        gl::NameId& mainIdOut, gl::NameId& subIdOut, std::string& subNameOut) {
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.parameters.compressor_mode = false;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 3;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.parameters.standardMaxSecondaryNumber = 2;
        anchorBlock.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        ea.body.parentMemory = &anchorBlock;
        ea.body.anchorContext = &anchorBlock;
        ea.body.isActive = true;
        ea.body.level = 0;
        mainIdOut = ea.body.nameMap.encode(sp("main"));
        subIdOut = ea.body.nameMap.encodePush(mainIdOut, sp("subproof_orint_case"));
        subNameOut = ea.body.nameMap.decode(subIdOut);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainIdOut);
        ea.canonicalizer.initializeCanonicalScope(ea.body, subIdOut);
        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    };

    // Positive: parked deep preimage `(in2[marker,it_1_lev_1_1,3])` at a non-main
    // open goal scope matches `Peano:6` when `(in3[force_lev_1_1,it_1_lev_1_1,7,4])`
    // and `(in2[6,7,3])` are known -> admits demand, replays, sets mutatedThisBurst.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.count() > admBefore);
        ASSERT_FALSE(ea.body.sameIterationInternalMail.empty());

        // Idempotent when admissionMap stops growing.
        ea.body.sameIterationInternalMail.clear();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.sameIterationInternalMail.empty());
    }

    // Negative (a): park living only at main scope is skipped.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, sp("main"));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative (b): it_0 park (extractMaxIterationNumber < 1) is skipped.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_0_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_0_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_0_lev_1_1,3])"), sp("(inSequence[1,it_0_lev_1_1,3])"),
            1, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative (c): missing remaining premise `(in2[6,7,3])` leaves admissionMap untouched.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative (d): maxNumberSecondaryVariables = 1 refuses the 2-secondary candidate
    // without filing a dead demand even when standardMaxSecondaryNumber = 2.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);
        ea.parameters.maxNumberSecondaryVariables = 1;
        ea.parameters.standardMaxSecondaryNumber = 2;

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Negative (e): two-input operator `in3` park is ignored.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(preorder[1,4,2,it_1_lev_1_1])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in3[marker,2,it_1_lev_1_1,4])"), sp("(preorder[1,4,2,it_1_lev_1_1])"),
            2, 1, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea,
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,4])(>[10](in3[10,2,8,4])(>[11](in2[11,9,3])(in3[7,10,11,4])))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Positive (join + shared TheoremStore + real nested _boundary_orint_ scope):
    // incubator batches run InferenceEngine::join (D-862) and read Peano:6 solely
    // from the shared TheoremStore rather than local originals.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.inference_engine = gl::InferenceEngine::join;
        ea.parameters.incubator_mode = true;
        ea.parameters.maxIterationNumberVariable = 3;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.parameters.standardMaxSecondaryNumber = 2;
        ea.parameters.ban_disintegration = false;
        ea.parameters.compressor_mode = false;
        ea.parameters.trackHistory = false;
        anchorBlock.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        ea.body.parentMemory = &anchorBlock;
        ea.body.anchorContext = &anchorBlock;
        ea.body.isActive = true;
        ea.body.level = 0;

        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["or21"] = gl::LogicalEntity("or",
            { "(=[u_1,u_2])", "(=[u_3,u_2])", "(=[u_4,u_2])", "(=[u_5,u_2])", "(=[u_6,u_2])" },
            "(or21[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId impId = ea.body.nameMap.encodePush(
            mainId, sp("(interval[1,4,2,10,16])_subproof_(implication43[1,4,2,10,16])"));
        const gl::NameId orintId = ea.body.nameMap.encodePush(
            impId, sp("orint_(or21[2,repl_lev_1_2,6,7,9,10])_((=[10,repl_lev_1_2]))"));
        const std::string orintName = ea.body.nameMap.decode(orintId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, impId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, orintId);

        ea.theoremStore.noteStreamReader(anchorBlock, ea.body, sp("AnchorPeano"));
        std::string thm(kPeano6);
        ea.structuralCompiler.precompileStructuralOperators(thm);
        const std::string compact = ea.structuralCompiler.compileImplicationToCompact(thm);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
        ea.theoremStore.beginInstallWindow();
        ea.theoremStore.install(anchorBlock, gl::StrSpan(compact), gl::StrSpan(thm));
        ea.theoremStore.endInstallWindow();
        ASSERT_TRUE(ea.theoremStore.storeBlock(anchorBlock) != nullptr);
        ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 0);
        ea.body.theoremStore = &ea.theoremStore;
        ea.body.theoremStoreStream = &anchorBlock;
        ea.body.theoremStoreCursor = ea.theoremStore.latestSegment(anchorBlock);
        ea.body.theoremStoreCursorBefore = ea.body.theoremStoreCursor;

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(orintName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(orintName), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(orintName));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), orintId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.count() > admBefore);
        ASSERT_FALSE(ea.body.sameIterationInternalMail.empty());

        // Idempotent when admissionMap stops growing.
        ea.body.sameIterationInternalMail.clear();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_TRUE(ea.body.sameIterationInternalMail.empty());

        ea.theoremStore.clear();
        ea.body.theoremStore = nullptr;
        ea.body.theoremStoreStream = nullptr;
    }

    // Negative (f): maxIterationNumberVariable < 2 short-circuits cleanly.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);
        ea.parameters.maxIterationNumberVariable = 1;

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }

    // Positive (cross-scope equivalence isolation): park at S1 matches Peano:6 only
    // via a child-scope S2 equivalence class {3, 9}; demand must land at S2, never S1.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.inference_engine = gl::InferenceEngine::hash;
        ea.parameters.compressor_mode = false;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;
        ea.parameters.maxIterationNumberVariable = 3;
        ea.parameters.maxNumberSecondaryVariables = 2;
        ea.parameters.standardMaxSecondaryNumber = 2;
        anchorBlock.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        ea.body.parentMemory = &anchorBlock;
        ea.body.anchorContext = &anchorBlock;
        ea.body.isActive = true;
        ea.body.level = 0;

        const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
        const gl::NameId s1Id = ea.body.nameMap.encodePush(mainId, sp("subproof_outer"));
        const gl::NameId s2Id = ea.body.nameMap.encodePush(s1Id, sp("subproof_inner"));
        const std::string s1Name = ea.body.nameMap.decode(s1Id);
        ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
        ea.canonicalizer.initializeCanonicalScope(ea.body, s1Id);
        ea.canonicalizer.initializeCanonicalScope(ea.body, s2Id);

        ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,2,3,4,5,6])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,9])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(s1Name), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(s1Name), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,9])"), sp("(inSequence[1,it_1_lev_1_1,9])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(s1Name));
        putClassAt(ea.body, s2Id, { "3", "9" });
        installRule(ea, kPeano6, sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), s2Id });

        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_TRUE(ea.body.mutatedThisBurst);

        int32_t s1Count = 0;
        int32_t s2Count = 0;
        const auto& adm = ea.body.overallHashMemory.admissionMap;
        for (int32_t id = 1; id <= adm.count(); ++id) {
            const gl::StatementKey sk = gl::Codec<gl::StatementKey>::decode(adm.keyAt(id));
            if (sk.validity == s1Id) ++s1Count;
            if (sk.validity == s2Id) ++s2Count;
        }
        ASSERT_EQ(s1Count, 0);
        ASSERT_TRUE(s2Count > 0);
    }

    // Negative (g): rule whose premises are closed but head carries a free u_ variable is skipped.
    {
        gl::Memory anchorBlock;
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0, subId = 0;
        std::string subName;
        setupPeanoSubScope(ea, anchorBlock, mainId, subId, subName);

        ea.statementMemory.addExprToMemoryBlock(sp("(inSequence[1,it_1_lev_1_1,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in3[force_lev_1_1,it_1_lev_1_1,7,4])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(subName), false);
        ea.statementMemory.addExprToMemoryBlock(sp("(in2[6,7,3])"), ea.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ea.rejectedSources.updateRejectedMap(
            sp("(in2[marker,it_1_lev_1_1,3])"), sp("(inSequence[1,it_1_lev_1_1,3])"),
            2, 5, lv, 1, ea.body.overallHashMemory, ea.body, gl::StrSpan(subName));
        installRule(ea,
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(>[11](in2[11,9,3])(in3[u_7,10,11,4])))))",
            sp("main"));
        ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(=[10,repl_lev_1_2])")), subId });

        const int32_t admBefore = ea.body.overallHashMemory.admissionMap.count();
        ea.body.mutatedThisBurst = false;
        ea.integrationProcessor.demandQuiescentDeepPreimageWitnesses(ea.body);
        ASSERT_FALSE(ea.body.mutatedThisBurst);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.count(), admBefore);
    }
}

TEST(phase3_rule_scan_helpers, slice_key_atom_format_and_bind_helpers) {
    gl::ScratchArena& gArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchArena& strArena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::ScratchScope sFrame(strArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<char> buf(&gArena, &dirty);
    gl::PagedVector<gl::PagedCharSlice> slices(&gArena, &dirty);

    const gl::PagedCharSlice sA = gl::phase3AppendSlice(buf, sp("alpha"));
    const gl::PagedCharSlice sAb = gl::phase3AppendSlice(buf, sp("alphabet"));
    const gl::PagedCharSlice sB = gl::phase3AppendSlice(buf, sp("beta"));
    slices.push_back(sA);
    slices.push_back(sB);

    ASSERT_LT(gl::phase3CompareSlices(buf, sA, sAb), 0);
    ASSERT_TRUE(gl::phase3CompareSlices(buf, sB, sA) > 0);
    ASSERT_EQ(gl::phase3CompareSlices(buf, sA, sA), 0);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(buf, sA, sp("alpha")));
    ASSERT_FALSE(gl::phase3SliceEqualsSpan(buf, sA, sp("alph")));
    ASSERT_FALSE(gl::phase3SliceEqualsSpan(buf, sA, sp("alphb")));
    ASSERT_TRUE(gl::phase3SliceListContainsSpan(buf, slices, sp("beta")));
    ASSERT_FALSE(gl::phase3SliceListContainsSpan(buf, slices, sp("gamma")));
    const gl::ScratchString copied = gl::phase3CopySliceToScratch(strArena, buf, sAb);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(copied), sp("alphabet")));

    const int64_t kPos2 = gl::phase3PackPredKey(7, 0, 2);
    const int64_t kNeg2 = gl::phase3PackPredKey(7, 1, 2);
    const int64_t kPos3 = gl::phase3PackPredKey(7, 0, 3);
    ASSERT_NE(kPos2, kNeg2);
    ASSERT_NE(kPos2, kPos3);
    ASSERT_NE(kPos2, gl::phase3PackPredKey(8, 0, 2));

    ASSERT_TRUE(gl::phase3IsFlatAtom(sp("(in[a,b])")));
    ASSERT_FALSE(gl::phase3IsFlatAtom(sp("(P)")));
    ASSERT_FALSE(gl::phase3IsFlatAtom(sp("(P[(Q[a])])")));
    bool neg = false;
    gl::StrSpan posAtom;
    ASSERT_TRUE(gl::phase3IsSignedFlatAtom(sp("(in[a,b])"), neg, posAtom));
    ASSERT_FALSE(neg);
    ASSERT_TRUE(gl::equalSpans(posAtom, sp("(in[a,b])")));
    ASSERT_TRUE(gl::phase3IsSignedFlatAtom(sp("!(in[a,b])"), neg, posAtom));
    ASSERT_TRUE(neg);
    ASSERT_TRUE(gl::equalSpans(posAtom, sp("(in[a,b])")));
    ASSERT_FALSE(gl::phase3IsSignedFlatAtom(sp("!(P)"), neg, posAtom));

    const gl::StrSpan twoArgs[2] = { sp("x"), sp("y") };
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(gl::phase3BuildFlatAtom(strArena, sp("P"), nullptr, 0)), sp("(P)")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(gl::phase3BuildFlatAtom(strArena, sp("in"), twoArgs, 2)), sp("(in[x,y])")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(gl::phase3BuildSignedFlatAtom(strArena, false, sp("in"), twoArgs, 2)), sp("(in[x,y])")));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(gl::phase3BuildSignedFlatAtom(strArena, true, sp("in"), twoArgs, 2)), sp("!(in[x,y])")));

    const int vals[5] = { 3, 1, 2, 1, 3 };
    ASSERT_EQ(gl::phase3BuildSortedOrder(gArena, 0, [&](int32_t a, int32_t b) { return a < b; }), nullptr);
    int32_t* order = gl::phase3BuildSortedOrder(gArena, 5, [&](int32_t a, int32_t b) { return vals[a] < vals[b]; });
    const int32_t uniqN = gl::phase3CompactSortedUnique(order, 5, [&](int32_t p, int32_t c) { return vals[p] == vals[c]; });
    ASSERT_EQ(uniqN, 3);
    ASSERT_EQ(vals[order[0]], 1);
    ASSERT_EQ(vals[order[1]], 2);
    ASSERT_EQ(vals[order[2]], 3);
    ASSERT_EQ(gl::phase3CompactSortedUnique(nullptr, 0, [](int32_t, int32_t) { return false; }), 0);

    gl::StrReplacement bind[2] = { { sp("v1"), sp("t1") } };
    gl::StrSpan resolved;
    ASSERT_TRUE(gl::phase3ResolveArgBare(sp("u_c0"), bind, 1, resolved));
    ASSERT_TRUE(gl::equalSpans(resolved, sp("c0")));
    ASSERT_TRUE(gl::phase3ResolveArgBare(sp("v1"), bind, 1, resolved));
    ASSERT_TRUE(gl::equalSpans(resolved, sp("t1")));
    ASSERT_FALSE(gl::phase3ResolveArgBare(sp("v2"), bind, 1, resolved));

    gl::StrSpan parsedArgs[gl::ExecutionParameters::MAX_ARITY];
    int32_t arity = 0;
    int32_t slot = -1;
    ASSERT_TRUE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,b])"), false, true, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(neg);
    ASSERT_EQ(arity, 2);
    ASSERT_EQ(slot, 0);
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("!(in[marker,b])"), false, false, neg, arity, slot, parsedArgs));
    ASSERT_TRUE(gl::phase3ParseSingleMarkerAtom(sp("!(in[marker,b])"), true, false, neg, arity, slot, parsedArgs));
    ASSERT_TRUE(neg);
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,u_b])"), false, true, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,pi_b])"), false, true, neg, arity, slot, parsedArgs));
    ASSERT_TRUE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,u_b])"), false, false, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,marker])"), false, false, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,marker1])"), false, false, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[marker,marker2])"), false, false, neg, arity, slot, parsedArgs));
    ASSERT_FALSE(gl::phase3ParseSingleMarkerAtom(sp("(in[a,b])"), false, false, neg, arity, slot, parsedArgs));

    gl::Phase3IntBindState bs{};
    ASSERT_EQ(bs.resolveArg(-1, 42), 42);
    ASSERT_EQ(bs.resolveArg(0, 0), 0);
    ASSERT_TRUE(bs.bindVarOrFixed(-1, 42, 42));
    ASSERT_FALSE(bs.bindVarOrFixed(-1, 42, 43));
    ASSERT_TRUE(bs.bindVarOrFixed(0, 0, 11));
    ASSERT_EQ(bs.resolveArg(0, 0), 11);
    ASSERT_TRUE(bs.bindVarOrFixed(0, 0, 11));
    ASSERT_FALSE(bs.bindVarOrFixed(0, 0, 12));
    const int32_t saved = bs.bindTop;
    ASSERT_TRUE(bs.bindVarOrFixed(1, 0, 22));
    ASSERT_EQ(bs.resolveArg(1, 0), 22);
    bs.unbindTo(saved);
    ASSERT_EQ(bs.resolveArg(1, 0), 0);
    ASSERT_EQ(bs.resolveArg(0, 0), 11);
}

TEST(phase3_rule_scan_helpers, sort_range_backtrack_posting_and_candidate_helpers) {
    gl::ScratchArena& gArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope gFrame(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    gl::PagedVector<gl::Phase3ChainRef> refs(&gArena, &dirty);
    refs.push_back(gl::Phase3ChainRef{ true, 1 });
    refs.push_back(gl::Phase3ChainRef{ false, 4 });
    refs.push_back(gl::Phase3ChainRef{ false, 2 });
    refs.push_back(gl::Phase3ChainRef{ false, 2 });
    refs.push_back(gl::Phase3ChainRef{ true, 1 });
    gl::phase3SortDedupChainRefs(gArena, refs);
    ASSERT_EQ(refs.size(), 3);
    ASSERT_FALSE(refs[0].fromStore);
    ASSERT_EQ(refs[0].chainId, 2);
    ASSERT_FALSE(refs[1].fromStore);
    ASSERT_EQ(refs[1].chainId, 4);
    ASSERT_TRUE(refs[2].fromStore);
    ASSERT_EQ(refs[2].chainId, 1);

    struct MiniRow { int32_t predId; int32_t neg; int32_t arity; int32_t args[2]; };
    const MiniRow rows[3] = {
        { 1, 0, 2, { 10, 20 } },
        { 1, 0, 2, { 10, 30 } },
        { 1, 0, 2, { 11, 30 } }
    };
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> predKeySet(&gArena, &dirty);
    gl::PagedVector<gl::Phase3PostingHead> predLists(&gArena, &dirty);
    gl::PagedVector<int32_t> predNext(&gArena, &dirty);
    gl::ColdHashSet<gl::BytesKeyStore> argKeySet(&gArena, &dirty);
    gl::PagedVector<gl::Phase3PostingHead> argLists(&gArena, &dirty);
    gl::PagedVector<gl::Phase3PostingNode> argNodes(&gArena, &dirty);
    gl::phase3BuildPostingLists(3, [&](int32_t c) -> const MiniRow& { return rows[c]; },
        predKeySet, predLists, predNext, argKeySet, argLists, argNodes);
    const int32_t pBucket = predKeySet.lookup(gl::phase3PackPredKey(1, 0, 2));
    ASSERT_NE(pBucket, 0);
    int32_t head = -1;
    int32_t cnt = 0;
    bool useArg = false;
    gl::phase3SelectBestPostingList(1, 0, 2, pBucket, [](int32_t) { return 0; },
        predLists, argKeySet, argLists, head, cnt, useArg);
    ASSERT_FALSE(useArg);
    ASSERT_EQ(cnt, 3);
    gl::phase3SelectBestPostingList(1, 0, 2, pBucket, [](int32_t a) { return a == 0 ? 11 : 0; },
        predLists, argKeySet, argLists, head, cnt, useArg);
    ASSERT_TRUE(useArg);
    ASSERT_EQ(cnt, 1);
    ASSERT_EQ(argNodes[head].rowIdx, 2);
    gl::phase3SelectBestPostingList(1, 0, 2, pBucket, [](int32_t a) { return a == 0 ? 99 : 0; },
        predLists, argKeySet, argLists, head, cnt, useArg);
    ASSERT_EQ(cnt, 0);

    gl::PagedVector<char> cb(&gArena, &dirty);
    const gl::PagedCharSlice cMain = gl::phase3AppendSlice(cb, sp("main"));
    const gl::PagedCharSlice cCore = gl::phase3AppendSlice(cb, sp("in3"));
    const gl::PagedCharSlice c1 = gl::phase3AppendSlice(cb, sp("1"));
    const gl::PagedCharSlice c2 = gl::phase3AppendSlice(cb, sp("2"));
    const gl::Phase3TwoInputOpCandidate opA{ cMain, cCore, c1, c2, c1, 1, 0, 1, 2, false };
    const gl::Phase3TwoInputOpCandidate opB{ cMain, cCore, c1, c2, c2, 1, 0, 1, 2, false };
    ASSERT_EQ(gl::phase3CompareTwoInputOpCandidate(cb, opA, opA), 0);
    ASSERT_LT(gl::phase3CompareTwoInputOpCandidate(cb, opA, opB), 0);
    ASSERT_TRUE(gl::phase3CompareTwoInputOpCandidate(cb, opB, opA) > 0);
    const gl::Phase3TwoInputSlotCandidate slA{ cMain, cCore, 1, 0, 0, 1, 2, 3, false, { c1, c1, c1, c1 } };
    const gl::Phase3TwoInputSlotCandidate slB{ cMain, cCore, 1, 1, 0, 1, 2, 3, false, { c1, c1, c1, c1 } };
    ASSERT_EQ(gl::phase3CompareTwoInputSlotCandidate(cb, slA, slA), 0);
    ASSERT_LT(gl::phase3CompareTwoInputSlotCandidate(cb, slA, slB), 0);
    ASSERT_TRUE(gl::phase3CompareTwoInputSlotCandidate(cb, slB, slA) > 0);
}

TEST(phase3_rule_scan_helpers, block_scope_canonical_goal_store_and_writer_helpers) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    gl::ScratchArena& gArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchArena& strArena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::ScratchScope sFrame(strArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<char> textBuf(&gArena, &dirty);

    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId contraId = ea.body.nameMap.encodePush(mainId, sp("contradiction_(in[a,1])"));
    const gl::NameId contraChildId = ea.body.nameMap.encodePush(contraId, sp("if_1"));
    const gl::NameId orParentId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or0[1,2])_((a))"));
    const gl::NameId orChildId = ea.body.nameMap.encodePush(orParentId, sp("ordis_(or1[1,2])_((b))"));
    ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

    ASSERT_FALSE(gl::phase3ScopeClosedOrIgnored(ea.body, mainId));
    ASSERT_FALSE(gl::phase3ScopeClosedIgnoringTrial(ea.body, mainId));
    ASSERT_TRUE(gl::phase3IsRowVisibleAt(ea.body, mainId, contraChildId));
    ASSERT_FALSE(gl::phase3IsRowVisibleAt(ea.body, contraChildId, mainId));
    ASSERT_TRUE(gl::phase3NoStagedDeadOrBranchAtOrAbove(ea.body, mainId));
    const gl::NameId orDeadId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or2[1,2])_((x))"));
    const gl::NameId orDeadChildId = ea.body.nameMap.encodePush(orDeadId, sp("ordis_(or3[1,2])_((z))"));
    ea.body.pendingDeadOrBranches.mint(orDeadId);
    ASSERT_FALSE(gl::phase3NoStagedDeadOrBranchAtOrAbove(ea.body, orDeadChildId));
    const gl::NameId orFrozenId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or4[1,2])_((p))"));
    const gl::NameId orFrozenChildId = ea.body.nameMap.encodePush(orFrozenId, sp("ordis_(or5[1,2])_((r))"));
    ea.body.frozenOrBranches.mint(orFrozenId);
    ASSERT_TRUE(gl::phase3ScopeClosedOrIgnored(ea.body, orFrozenChildId));
    ASSERT_TRUE(gl::phase3ScopeClosedIgnoringTrial(ea.body, orFrozenChildId));
    const gl::NameId trialId = ea.body.nameMap.encodePush(mainId, sp("integration_trial_1"));
    ASSERT_TRUE(gl::phase3ScopeClosedOrIgnored(ea.body, trialId));
    ASSERT_FALSE(gl::phase3ScopeClosedIgnoringTrial(ea.body, trialId));

    ASSERT_TRUE(gl::phase3IsInsideContradictionScope(ea.body, contraChildId, 0));
    ASSERT_FALSE(gl::phase3IsInsideContradictionScope(ea.body, contraChildId, contraChildId));
    gl::PagedVector<gl::NameId> targetScopes(&gArena, &dirty);
    targetScopes.push_back(contraId);
    ASSERT_TRUE(gl::phase3VisibleToAnyScope(ea.body, mainId, targetScopes));
    ASSERT_FALSE(gl::phase3VisibleToAnyScope(ea.body, contraChildId, targetScopes));

    const gl::NameId aId = ea.body.nameMap.encode(sp("a"));
    const gl::NameId bId = ea.body.nameMap.encode(sp("b"));
    const gl::NameId cId = ea.body.nameMap.encode(sp("c"));
    ea.statementMemory.addExprToMemoryBlock(sp("(=[a,b])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);
    ea.canonicalizer.rebuildCanonicalScope(ea.body, mainId);
    ASSERT_EQ(gl::phase3CanonicalIdAt(ea.body, ea.canonicalizer, aId, mainId, gArena),
        gl::phase3CanonicalIdAt(ea.body, ea.canonicalizer, bId, mainId, gArena));
    ASSERT_TRUE(gl::phase3ArgsEquivalent(ea.body, ea.canonicalizer, ea.canonicalTemplates, sp("a"), sp("b"), mainId));
    ASSERT_FALSE(gl::phase3ArgsEquivalent(ea.body, ea.canonicalizer, ea.canonicalTemplates, sp("a"), sp("b"), 0));
    ASSERT_FALSE(gl::phase3ArgsEquivalent(ea.body, ea.canonicalizer, ea.canonicalTemplates, sp("a"), sp("c"), mainId));

    gl::StrReplacement extBind[4]{};
    int32_t extBindN = 0;
    const gl::StrSpan ruleArgs[2] = { sp("u_a"), sp("v0") };
    const gl::StrSpan groundMatch[2] = { sp("b"), sp("c") };
    ASSERT_TRUE(gl::phase3ExtendBareBindingAtScope(ea.body, ea.canonicalizer, ea.canonicalTemplates,
        ruleArgs, groundMatch, 2, mainId, extBind, extBindN, 4));
    ASSERT_EQ(extBindN, 1);
    const gl::StrSpan groundConflict[2] = { sp("b"), sp("a") };
    ASSERT_FALSE(gl::phase3ExtendBareBindingAtScope(ea.body, ea.canonicalizer, ea.canonicalTemplates,
        ruleArgs, groundConflict, 2, mainId, extBind, extBindN, 4));
    ASSERT_EQ(extBindN, 1);

    ASSERT_FALSE(gl::phase3IsWeakAtOrAbove(ea.body, bId, mainId));
    ea.body.intWeakVariables.mint(gl::packStatementKey(bId, mainId));
    ASSERT_TRUE(gl::phase3IsWeakAtOrAbove(ea.body, bId, mainId));

    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> forbIds(&gArena, &dirty);
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> classKeys(&gArena, &dirty);
    gl::PagedVector<int32_t> classSizes(&gArena, &dirty);
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> forbCanon(&gArena, &dirty);
    forbIds.mint(aId);
    gl::phase3BuildClassSizeMap(ea.body, mainId, forbIds, false, gArena, classKeys, classSizes, &forbCanon);
    ASSERT_GE(classSizes[classKeys.lookup(aId) - 1], 2);
    ASSERT_TRUE(forbCanon.contains(bId));
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> strongKeys(&gArena, &dirty);
    gl::PagedVector<int32_t> strongSizes(&gArena, &dirty);
    gl::phase3BuildClassSizeMap(ea.body, mainId, forbIds, true, gArena, strongKeys, strongSizes, nullptr);
    ASSERT_EQ(strongSizes[strongKeys.lookup(aId) - 1], classSizes[classKeys.lookup(aId) - 1] - 1);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorPeano[1,a,3,4,5,6])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("!(in[c,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,c,d,5])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    install(ea, "(>[7,8](in[7,1])(in[7,2]))");
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);

    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> collectedForb(&gArena, &dirty);
    gl::PagedVector<gl::PagedCharSlice> ancCopies(&gArena, &dirty);
    gl::phase3CollectForbiddenAnchorCopies(ea.body, textBuf, collectedForb, ancCopies);
    ASSERT_TRUE(collectedForb.contains(aId));

    const gl::Phase3StoreView store = gl::phase3ResolveTheoremStore(ea.body);
    ASSERT_EQ(store.storeBlock, nullptr);
    ASSERT_FALSE(gl::phase3StoreChainAllowed(ea.body, store, 1));
    const int32_t chainId = ea.body.overallHashMemory.originals.count();
    ASSERT_TRUE(chainId >= 1);
    ASSERT_TRUE(gl::phase3LocalChainVisible(ea.body, chainId, mainId, gl::Phase3OwnerFilter::ActiveNonHypo));
    ASSERT_TRUE(gl::phase3LocalChainVisible(ea.body, chainId, mainId, gl::Phase3OwnerFilter::NotPhase3Ignored));
    ASSERT_TRUE(gl::phase3LocalChainVisible(ea.body, chainId, 0, gl::Phase3OwnerFilter::MainOnly));
    gl::PagedVector<gl::Phase3ChainRef> gathered(&gArena, &dirty);
    gl::phase3GatherHeadChains(ea.body, store, sp("in"), mainId,
        gl::Phase3OwnerFilter::ActiveNonHypo, true, true, gathered, gArena);
    ASSERT_GE(gathered.size(), 1);
    const std::string frozenName = ea.body.nameMap.decode(orFrozenId);
    install(ea, "(>[7,8](in[7,2])(in[7,3]))", gl::StrSpan(frozenName));
    const int32_t frozenChainId = ea.body.overallHashMemory.originals.count();
    ASSERT_TRUE(frozenChainId > chainId);
    ASSERT_FALSE(gl::phase3LocalChainVisible(ea.body, frozenChainId, orFrozenChildId, gl::Phase3OwnerFilter::ActiveNonHypo));
    ASSERT_FALSE(gl::phase3LocalChainVisible(ea.body, frozenChainId, 0, gl::Phase3OwnerFilter::MainOnly));
    ASSERT_FALSE(gl::phase3LocalChainVisible(ea.body, frozenChainId, mainId, gl::Phase3OwnerFilter::NotPhase3Ignored));
    ASSERT_TRUE(gl::phase3LocalChainVisible(ea.body, frozenChainId, orFrozenChildId, gl::Phase3OwnerFilter::NotPhase3Ignored));

    ea.body.primedForContradiction = true;
    ea.body.setExprKey("__contradiction__!(in[c,2])");
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in[c,2])")), mainId });
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(in[c,3])")), contraId });
    int32_t rawGoalCount = 0;
    gl::phase3ForEachRawOpenGoal(ea.body, true, [&](gl::StrSpan, gl::NameId, gl::StrSpan) { ++rawGoalCount; });
    ASSERT_EQ(rawGoalCount, 3);
    addShotShapes(ea);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(zzval[1,2,3,9])")), mainId });
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(zzop[1,2,3,9])")), mainId });
    ea.body.intToBeProved.mint(gl::StatementKey{ ea.body.nameMap.encode(sp("(zzval[1,2,3,8])")), contraId });
    ea.body.setExprKey("__contradiction__!(zzval[1,2,3,9])");
    gl::PagedVector<gl::Phase3OpenGoal> openComp(&gArena, &dirty);
    int32_t* gOrd = nullptr;
    int32_t gUniq = 0;
    gl::phase3CollectOpenCompoundGoals(ea.body, ea.admissionPolicy, ea.equivalenceQueries,
        gArena, strArena, textBuf, true, true, gl::Phase3GoalSortMode::ScopePredGoal, openComp, gOrd, gUniq);
    ASSERT_EQ(openComp.size(), 3);
    ASSERT_EQ(gUniq, 2);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[0]].goalSlice, sp("(zzop[1,2,3,9])")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[1]].goalSlice, sp("(zzval[1,2,3,9])")));

    openComp.clear();
    gl::phase3CollectOpenCompoundGoals(ea.body, ea.admissionPolicy, ea.equivalenceQueries,
        gArena, strArena, textBuf, false, false, gl::Phase3GoalSortMode::ScopeGoal, openComp, gOrd, gUniq);
    ASSERT_EQ(gUniq, 3);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[0]].goalSlice, sp("(zzop[1,2,3,9])")));
    ASSERT_EQ(openComp[gOrd[0]].scopeId, mainId);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[1]].goalSlice, sp("(zzval[1,2,3,9])")));
    ASSERT_EQ(openComp[gOrd[1]].scopeId, mainId);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[2]].goalSlice, sp("(zzval[1,2,3,8])")));
    ASSERT_EQ(openComp[gOrd[2]].scopeId, contraId);

    openComp.clear();
    gl::phase3CollectOpenCompoundGoals(ea.body, ea.admissionPolicy, ea.equivalenceQueries,
        gArena, strArena, textBuf, false, false, gl::Phase3GoalSortMode::GoalScope, openComp, gOrd, gUniq);
    ASSERT_EQ(gUniq, 3);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[0]].goalSlice, sp("(zzop[1,2,3,9])")));
    ASSERT_EQ(openComp[gOrd[0]].scopeId, mainId);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[1]].goalSlice, sp("(zzval[1,2,3,8])")));
    ASSERT_EQ(openComp[gOrd[1]].scopeId, contraId);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, openComp[gOrd[2]].goalSlice, sp("(zzval[1,2,3,9])")));
    ASSERT_EQ(openComp[gOrd[2]].scopeId, mainId);
    gl::PagedVector<gl::NameId> goalScopes(&gArena, &dirty);
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> seenScopes(&gArena, &dirty);
    gl::phase3CollectOpenGoalScopes(ea.body, gArena, true, false, goalScopes, &seenScopes);
    ASSERT_EQ(goalScopes.size(), 1);
    ASSERT_EQ(goalScopes[0], mainId);
    ASSERT_TRUE(seenScopes.contains(mainId));

    ea.body.orLiveBranches.mint(orParentId);
    ea.body.orLiveBranches.mint(orChildId);
    gl::PagedVector<gl::NameId> leaves(&gArena, &dirty);
    gl::phase3CollectLeafDisintegrationBranches(ea.body, gArena, false, leaves);
    ASSERT_EQ(leaves.size(), 1);
    ASSERT_EQ(leaves[0], orChildId);

    const int32_t savedMaxIter = ea.parameters.maxIterationNumberVariable;
    ea.parameters.maxIterationNumberVariable = 2;
    ASSERT_TRUE(gl::phase3WithinWitnessBudgets(ea.admissionPolicy, ea.parameters, ea.body, sp("(in[a,1])"), mainId, 0, 0));
    ASSERT_FALSE(gl::phase3WithinWitnessBudgets(ea.admissionPolicy, ea.parameters, ea.body, sp("(in[it_3_lev_1_1,1])"), mainId, 0, 0));
    ASSERT_FALSE(gl::phase3WithinWitnessBudgets(ea.admissionPolicy, ea.parameters, ea.body, sp("(in[it_2_lev_1_1,1])"), mainId, 1, 0));
    const int32_t savedMaxSec = ea.parameters.maxNumberSecondaryVariables;
    ea.parameters.maxNumberSecondaryVariables = 1;
    ASSERT_TRUE(gl::phase3WithinWitnessBudgets(ea.admissionPolicy, ea.parameters, ea.body, sp("(in[it_0_lev_1_1,1])"), mainId, 0, 0));
    ASSERT_FALSE(gl::phase3WithinWitnessBudgets(ea.admissionPolicy, ea.parameters, ea.body, sp("(in[it_0_lev_1_1,1])"), mainId, 0, 1));
    ea.parameters.maxNumberSecondaryVariables = savedMaxSec;
    ea.parameters.maxIterationNumberVariable = savedMaxIter;

    ASSERT_FALSE(gl::phase3HasParkedTemplateAtOrAbove(ea.body, ea.canonicalTemplates,
        ea.body.overallHashMemory.rejectedMapIntegration,
        ea.body.lbMemory.canonicalUses.integrationParkMatches,
        sp("(in[marker,2])"), sp("main"), mainId, strArena));
    const int parkLevel = 1;
    ea.rejectedSources.updateRejectedMapIntegration(sp("(in[marker,2])"), sp("(existence98[2])"),
        0, 2, &parkLevel, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    ASSERT_TRUE(gl::phase3HasParkedTemplateAtOrAbove(ea.body, ea.canonicalTemplates,
        ea.body.overallHashMemory.rejectedMapIntegration,
        ea.body.lbMemory.canonicalUses.integrationParkMatches,
        sp("(in[marker,2])"), sp("main"), mainId, strArena));
    const std::string orParentName = ea.body.nameMap.decode(orParentId);
    ASSERT_TRUE(gl::phase3HasParkedTemplateAtOrAbove(ea.body, ea.canonicalTemplates,
        ea.body.overallHashMemory.rejectedMapIntegration,
        ea.body.lbMemory.canonicalUses.integrationParkMatches,
        sp("(in[marker,2])"), gl::StrSpan(orParentName), orParentId, strArena));

    gl::PagedVector<gl::Phase3VarCopyCandidate> copyCands(&gArena, &dirty);
    ea.body.mutatedThisBurst = false;
    gl::phase3DepositVariableCopyCandidates(ea.body, ea.disintegrationProcessor, gArena, strArena, textBuf, copyCands);
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    copyCands.push_back(gl::Phase3VarCopyCandidate{
        mainId, gl::phase3AppendSlice(textBuf, sp("main")), gl::phase3AppendSlice(textBuf, sp("c"))
    });
    copyCands.push_back(gl::Phase3VarCopyCandidate{
        mainId, gl::phase3AppendSlice(textBuf, sp("main")), gl::phase3AppendSlice(textBuf, sp("c"))
    });
    gl::phase3DepositVariableCopyCandidates(ea.body, ea.disintegrationProcessor, gArena, strArena, textBuf, copyCands);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_NE(ea.body.nameMap.lookup(sp("(=[c,c_copy])")), 0);

    struct StubAdmission {
        bool result = false;
        int32_t opCalls = 0;
        int32_t slotCalls = 0;
        bool fileTwoInputOpDemand(gl::Memory&, gl::StrSpan, gl::StrSpan, gl::StrSpan, gl::StrSpan, gl::StrSpan, bool) {
            ++opCalls;
            return result;
        }
        bool fileTwoInputOpSlotDemand(gl::Memory&, gl::StrSpan, const gl::StrSpan*, int32_t, gl::StrSpan, bool) {
            ++slotCalls;
            return result;
        }
    };
    StubAdmission stub{};
    const gl::PagedCharSlice slMain = gl::phase3AppendSlice(textBuf, sp("main"));
    const gl::PagedCharSlice slCore = gl::phase3AppendSlice(textBuf, sp("in3"));
    const gl::PagedCharSlice slD = gl::phase3AppendSlice(textBuf, sp("a"));
    const gl::Phase3TwoInputOpCandidate opCand{ slMain, slCore, slD, slD, slD, mainId, 0, 1, 3, false };
    const gl::Phase3TwoInputSlotCandidate slotCand{ slMain, slCore, mainId, 0, 0, 1, 2, 3, false, { slD, slD, slD, slD } };
    ea.body.mutatedThisBurst = false;
    ASSERT_FALSE(gl::phase3FileTwoInputOpCandidate(ea.body, stub, strArena, textBuf, opCand, false));
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    ASSERT_FALSE(gl::phase3FileTwoInputSlotCandidate(ea.body, stub, strArena, textBuf, slotCand, false));
    ASSERT_FALSE(ea.body.mutatedThisBurst);
    stub.result = true;
    ASSERT_TRUE(gl::phase3FileTwoInputOpCandidate(ea.body, stub, strArena, textBuf, opCand, false));
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ea.body.mutatedThisBurst = false;
    ASSERT_TRUE(gl::phase3FileTwoInputSlotCandidate(ea.body, stub, strArena, textBuf, slotCand, false));
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ASSERT_EQ(stub.opCalls, 2);
    ASSERT_EQ(stub.slotCalls, 2);
}

TEST(phase3_rule_scan_helpers, cluster1_part2_scan_and_filing_helpers) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    const int lv[1] = { 0 };

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchArena& strArena = gl::scratchArenas().forSlot(0);
    gl::ScratchScope gFrame(gArena);
    gl::ScratchScope sFrame(strArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<char> textBuf(&gArena, &dirty);

    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId orFrozenId = ea.body.nameMap.encodePush(mainId, sp("ordis_(or6[1,2])_((p))"));
    const gl::NameId orFrozenChildId = ea.body.nameMap.encodePush(orFrozenId, sp("ordis_(or7[1,2])_((r))"));
    ea.body.frozenOrBranches.mint(orFrozenId);
    ea.canonicalizer.initializeCanonicalScope(ea.body, mainId);

    ASSERT_FALSE(gl::phase3ScopeClosedOrIgnored(ea.body, mainId));
    ASSERT_TRUE(gl::phase3ScopeClosedOrIgnored(ea.body, orFrozenChildId));

    install(ea, "(>[7,8](in[7,1])(in[7,2]))");
    const int32_t localChainId = ea.body.overallHashMemory.originals.count();
    ASSERT_TRUE(localChainId >= 1);

    gl::tests::ProverFixture eaStore("Peano");
    eaStore.parameters.trackHistory = false;
    eaStore.body.isActive = true;
    eaStore.body.level = 0;
    install(eaStore, "(>[7,8](in[7,3])(in[7,4]))");
    const int32_t storeChainId = eaStore.body.overallHashMemory.originals.count();
    ASSERT_TRUE(storeChainId >= 1);

    const gl::Phase3StoreView storeView{ &eaStore.body, storeChainId };
    const gl::Phase3ChainRef localRef{ false, localChainId };
    const gl::Phase3ChainRef storeRef{ true, storeChainId };
    ASSERT_EQ(&gl::phase3ResolveChainSource(ea.body, storeView, localRef), &ea.body);
    ASSERT_EQ(&gl::phase3ResolveChainSource(ea.body, storeView, storeRef), &eaStore.body);

    const gl::IdVecKeyView localKv = gl::phase3ChainKeyView(ea.body, localChainId);
    const gl::IdVecKeyView storeKv = gl::phase3ChainKeyView(eaStore.body, storeChainId);
    ASSERT_EQ(localKv.count(), 2);
    ASSERT_EQ(storeKv.count(), 2);
    gl::StrSpan decoded[4]{};
    ASSERT_EQ(gl::phase3DecodeChainViews(ea.body, localKv, decoded, 4), 2);
    ASSERT_TRUE(gl::equalSpans(decoded[0], sp("(in[7,1])")));
    ASSERT_TRUE(gl::equalSpans(decoded[1], sp("(in[7,2])")));
    gl::StrSpan copied[4]{};
    ASSERT_EQ(gl::phase3CopyChainViews(eaStore.body, storeKv, strArena, copied, 4), 2);
    for (int32_t i = 0; i < 64; ++i) {
        const std::string filler = "(in[7," + std::to_string(100 + i) + "])";
        eaStore.body.ruleInterner.encode(gl::StrSpan(filler));
    }
    ASSERT_TRUE(gl::equalSpans(copied[0], sp("(in[7,3])")));
    ASSERT_TRUE(gl::equalSpans(copied[1], sp("(in[7,4])")));

    ea.statementMemory.addExprToMemoryBlock(sp("(in[p1,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("!(in[p2,1])"), ea.body, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    const gl::ArenaOffset strBefore = strArena.cursor();
    const gl::StrSpan posArgs[2] = { sp("p1"), sp("1") };
    const gl::StrSpan missPosArgs[2] = { sp("p1"), sp("9") };
    const gl::StrSpan negArgs[2] = { sp("p2"), sp("1") };
    const gl::StrSpan missNegArgs[2] = { sp("p2"), sp("9") };
    ASSERT_TRUE(gl::phase3FlatAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, sp("in"), posArgs, 2, mainId));
    ASSERT_FALSE(gl::phase3FlatAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, sp("in"), missPosArgs, 2, mainId));
    ASSERT_TRUE(gl::phase3SignedAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, false, sp("in"), posArgs, 2, mainId));
    ASSERT_FALSE(gl::phase3SignedAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, false, sp("in"), missPosArgs, 2, mainId));
    ASSERT_TRUE(gl::phase3SignedAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, true, sp("in"), negArgs, 2, mainId));
    ASSERT_FALSE(gl::phase3SignedAtomKnownAtOrAbove(
        ea.equivalenceQueries, ea.body, strArena, true, sp("in"), missNegArgs, 2, mainId));
    ASSERT_EQ(strArena.cursor(), strBefore);

    const gl::StrSpan noAnchor[2] = { sp("(in[a,1])"), sp("(in[b,2])") };
    const gl::StrSpan oneAnchor[2] = { sp("(in[a,1])"), sp("(AnchorPeano[1,2,3,4,5,6])") };
    const gl::StrSpan twoAnchors[2] = { sp("(AnchorPeano[1,2,3,4,5,6])"), sp("(AnchorPeano[1,2,3,4,5,7])") };
    ASSERT_EQ(gl::phase3FindSingleAnchorIndex(noAnchor, 2), -1);
    ASSERT_EQ(gl::phase3FindSingleAnchorIndex(oneAnchor, 2), 1);
    ASSERT_EQ(gl::phase3FindSingleAnchorIndex(twoAnchors, 2), -2);

    ASSERT_TRUE(gl::phase3IsTrivialNegatedEqSpan(sp("!(=[a,a])")));
    ASSERT_FALSE(gl::phase3IsTrivialNegatedEqSpan(sp("!(=[a,b])")));
    ASSERT_FALSE(gl::phase3IsTrivialNegatedEqSpan(sp("(=[a,a])")));
    ASSERT_FALSE(gl::phase3IsTrivialNegatedEqSpan(sp("!(in[a,a])")));
    ASSERT_FALSE(gl::phase3IsTrivialNegatedEqSpan(sp("!(x)")));

    const gl::StrSpan slotArgs[4] = { sp("q1"), sp("q2"), sp("marker"), sp("5") };
    const gl::Phase3TwoInputSlotCandidate slotCand = gl::phase3MakeTwoInputSlotCandidate(
        textBuf, sp("main"), sp("in3"), mainId, 2, 0, 1, 2, 3, true, slotArgs);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, slotCand.scope, sp("main")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, slotCand.core, sp("in3")));
    ASSERT_EQ(slotCand.scopeId, mainId);
    ASSERT_EQ(slotCand.markedSlot, 2);
    ASSERT_EQ(slotCand.in0, 0);
    ASSERT_EQ(slotCand.in1, 1);
    ASSERT_EQ(slotCand.outIdx, 2);
    ASSERT_EQ(slotCand.opIdx, 3);
    ASSERT_TRUE(slotCand.isComm);
    ASSERT_EQ(slotCand.args[2].off, 0);
    ASSERT_EQ(slotCand.args[2].len, 0);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, slotCand.args[0], sp("q1")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, slotCand.args[1], sp("q2")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, slotCand.args[3], sp("5")));

    const gl::StrSpan directAtom = sp("(in3[q1,q2,marker,5])");
    const gl::StrSpan twinAtom = sp("(in3[q2,q1,marker,5])");
    int32_t probeCalls = 0;
    ASSERT_TRUE(gl::phase3HasParkedWithCommutativeTwin(sp("in3"), 0, 1, slotArgs, directAtom, false, strArena,
        [&](gl::StrSpan s) { ++probeCalls; return gl::equalSpans(s, directAtom); }));
    ASSERT_EQ(probeCalls, 1);
    probeCalls = 0;
    ASSERT_FALSE(gl::phase3HasParkedWithCommutativeTwin(sp("in3"), 0, 1, slotArgs, directAtom, false, strArena,
        [&](gl::StrSpan s) { ++probeCalls; return gl::equalSpans(s, twinAtom); }));
    ASSERT_EQ(probeCalls, 1);
    probeCalls = 0;
    ASSERT_TRUE(gl::phase3HasParkedWithCommutativeTwin(sp("in3"), 0, 1, slotArgs, directAtom, true, strArena,
        [&](gl::StrSpan s) { ++probeCalls; return gl::equalSpans(s, directAtom); }));
    ASSERT_EQ(probeCalls, 1);
    probeCalls = 0;
    ASSERT_TRUE(gl::phase3HasParkedWithCommutativeTwin(sp("in3"), 0, 1, slotArgs, directAtom, true, strArena,
        [&](gl::StrSpan s) { ++probeCalls; return gl::equalSpans(s, twinAtom); }));
    ASSERT_EQ(probeCalls, 2);
    probeCalls = 0;
    ASSERT_FALSE(gl::phase3HasParkedWithCommutativeTwin(sp("in3"), 0, 1, slotArgs, directAtom, true, strArena,
        [&](gl::StrSpan) { ++probeCalls; return false; }));
    ASSERT_EQ(probeCalls, 2);

    int32_t uniqueCount = 99;
    ASSERT_TRUE(gl::phase3SortDedupByComparator(gArena, 0, uniqueCount,
        [](int32_t, int32_t) { return 0; }) == nullptr);
    ASSERT_EQ(uniqueCount, 0);
    const int32_t values[5] = { 30, 10, 20, 10, 30 };
    int32_t* sortedOrder = gl::phase3SortDedupByComparator(gArena, 5, uniqueCount,
        [&](int32_t left, int32_t right) {
            return values[left] < values[right] ? -1 : (values[left] > values[right] ? 1 : 0);
        });
    ASSERT_EQ(uniqueCount, 3);
    ASSERT_EQ(values[sortedOrder[0]], 10);
    ASSERT_EQ(values[sortedOrder[1]], 20);
    ASSERT_EQ(values[sortedOrder[2]], 30);

    ASSERT_EQ(gl::phase3TotalInternalMailStatements(ea.body), 0);
    const gl::NameId mailOrig = ea.body.nameMap.encode(sp("(in[mail,1])"));
    ea.body.sameIterationInternalMail.insertStatement(mailOrig, mainId, std::set<int>{ 1 });
    ASSERT_EQ(gl::phase3TotalInternalMailStatements(ea.body), 1);
    ea.body.nextIterationInternalMail.insertStatement(mailOrig, mainId, std::set<int>{ 2 });
    ASSERT_EQ(gl::phase3TotalInternalMailStatements(ea.body), 2);
    ea.body.replayMailDuringAbsorb = &ea.body.nextIterationInternalMail;
    ASSERT_EQ(gl::phase3TotalInternalMailStatements(ea.body), 3);
    ea.body.replayMailDuringAbsorb = nullptr;
    ASSERT_EQ(gl::phase3TotalInternalMailStatements(ea.body), 2);

    struct StubIntegrationReplay {
        bool addMailOnReplay = false;
        int32_t calls = 0;
        void revisitRejectedIntegration2(gl::StrSpan, gl::Memory& memoryBlock, gl::StrSpan, bool) {
            ++calls;
            if (addMailOnReplay) {
                const std::string mailText = "(in[mail," + std::to_string(calls) + "])";
                memoryBlock.sameIterationInternalMail.insertStatement(
                    memoryBlock.nameMap.encode(gl::StrSpan(mailText)),
                    gl::NameMap::MAIN_ID, std::set<int>{ 1 });
            }
        }
    };
    StubIntegrationReplay stubReplay{};
    ea.body.mutatedThisBurst = false;
    ASSERT_FALSE(gl::phase3TryFileIntegrationDemand(ea.body, ea.canonicalTemplates, stubReplay,
        strArena, sp("(in[marker,7])"), sp("main"), mainId, false));
    ASSERT_EQ(stubReplay.calls, 0);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    const int parkLevel = 1;
    ea.rejectedSources.updateRejectedMapIntegration(sp("(in[marker,7])"), sp("(existence98[7])"),
        0, 2, &parkLevel, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    ASSERT_TRUE(gl::phase3TryFileIntegrationDemand(ea.body, ea.canonicalTemplates, stubReplay,
        strArena, sp("(in[marker,7])"), sp("main"), mainId, false));
    ASSERT_EQ(stubReplay.calls, 1);
    ASSERT_TRUE(ea.body.mutatedThisBurst);
    ea.body.mutatedThisBurst = false;
    ASSERT_FALSE(gl::phase3TryFileIntegrationDemand(ea.body, ea.canonicalTemplates, stubReplay,
        strArena, sp("(in[marker,7])"), sp("main"), mainId, false));
    ASSERT_EQ(stubReplay.calls, 1);

    ea.rejectedSources.updateRejectedMapIntegration(sp("(in[marker,8])"), sp("(existence98[8])"),
        0, 2, &parkLevel, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    ASSERT_FALSE(gl::phase3TryFileIntegrationDemand(ea.body, ea.canonicalTemplates, stubReplay,
        strArena, sp("(in[marker,8])"), sp("main"), mainId, true));
    ASSERT_EQ(stubReplay.calls, 2);
    ASSERT_FALSE(ea.body.mutatedThisBurst);

    ea.rejectedSources.updateRejectedMapIntegration(sp("(in[marker,9])"), sp("(existence98[9])"),
        0, 2, &parkLevel, 1, ea.body.overallHashMemory, ea.body, sp("main"));
    stubReplay.addMailOnReplay = true;
    ASSERT_TRUE(gl::phase3TryFileIntegrationDemand(ea.body, ea.canonicalTemplates, stubReplay,
        strArena, sp("(in[marker,9])"), sp("main"), mainId, true));
    ASSERT_EQ(stubReplay.calls, 3);
    ASSERT_TRUE(ea.body.mutatedThisBurst);

    const int32_t savedMaxIter = ea.parameters.maxIterationNumberVariable;
    ea.parameters.maxIterationNumberVariable = 1;
    gl::PagedVector<gl::Phase3SingleMarkerDemandCandidate> singleCands(&gArena, &dirty);
    const gl::PagedCharSlice predSlice = gl::phase3AppendSlice(textBuf, sp("in"));
    gl::phase3TryAppendSingleMarkerDemandCandidate(ea.body, ea.admissionPolicy, ea.canonicalizer,
        ea.canonicalTemplates, ea.parameters, strArena, textBuf, mainId, false, 2, 0,
        predSlice, sp("(in[marker,1])"), singleCands);
    ASSERT_EQ(singleCands.size(), 1);
    ASSERT_EQ(singleCands[0].scopeId, mainId);
    ASSERT_FALSE(singleCands[0].negated);
    ASSERT_EQ(singleCands[0].arity, 2);
    ASSERT_EQ(singleCands[0].markerSlot, 0);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, singleCands[0].scopeText, sp("main")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, singleCands[0].pred, sp("in")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, singleCands[0].demandText, sp("(in[marker,1])")));
    gl::phase3TryAppendSingleMarkerDemandCandidate(ea.body, ea.admissionPolicy, ea.canonicalizer,
        ea.canonicalTemplates, ea.parameters, strArena, textBuf, mainId, true, 2, 0,
        predSlice, sp("!(in[marker,1])"), singleCands);
    ASSERT_EQ(singleCands.size(), 2);
    ASSERT_TRUE(singleCands[1].negated);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, singleCands[1].pred, sp("in")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(textBuf, singleCands[1].demandText, sp("!(in[marker,1])")));
    gl::phase3TryAppendSingleMarkerDemandCandidate(ea.body, ea.admissionPolicy, ea.canonicalizer,
        ea.canonicalTemplates, ea.parameters, strArena, textBuf, mainId, false, 2, 0,
        predSlice, sp("(in[marker,it_2_lev_1_1])"), singleCands);
    ASSERT_EQ(singleCands.size(), 2);
    ea.parameters.maxIterationNumberVariable = savedMaxIter;
}

TEST(phase3_rule_scan_helpers, exp4_unified_slice_var_atom_and_op_helpers) {
    gl::tests::ProverFixture ea("FTA");
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchArena& strArena = gl::workerStringScratch();
    gl::ScratchScope gFrame(gArena);
    gl::ScratchScope sFrame(strArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<char> buf(&gArena, &dirty);

    const gl::PagedCharSlice sA = gl::phase3AppendSlice(buf, sp("alpha"));
    const gl::PagedCharSlice sB = gl::phase3AppendSlice(buf, sp("beta"));
    const gl::PagedCharSlice sC = gl::phase3AppendSlice(buf, sp("gamma"));
    ASSERT_EQ(gl::phase3CompareSliceToSpan(buf, sA, sp("alpha")), 0);
    ASSERT_LT(gl::phase3CompareSliceToSpan(buf, sA, sp("alphab")), 0);
    ASSERT_TRUE(gl::phase3CompareSliceToSpan(buf, sC, sB.len ? sp("beta") : sp("")) > 0);

    const gl::PagedCharSlice arr[3] = { sA, sB, sC };
    const int32_t order[3] = { 0, 1, 2 };
    ASSERT_TRUE(gl::phase3BinarySearchSlice(buf, order, 3, [&](int32_t i) { return arr[i]; }, sp("beta")));
    ASSERT_FALSE(gl::phase3BinarySearchSlice(buf, order, 3, [&](int32_t i) { return arr[i]; }, sp("delta")));
    ASSERT_FALSE(gl::phase3BinarySearchSlice(buf, nullptr, 0, [&](int32_t i) { return arr[i]; }, sp("alpha")));

    int32_t rawVals[6] = { 1, 1, 2, 2, 2, 5 };
    ASSERT_EQ(gl::phase3CompactSortedUniqueArray(rawVals, 6, [](int32_t p, int32_t c) { return p == c; }), 3);
    ASSERT_EQ(rawVals[0], 1);
    ASSERT_EQ(rawVals[1], 2);
    ASSERT_EQ(rawVals[2], 5);
    ASSERT_EQ(gl::phase3CompactSortedUniqueArray<int32_t>(nullptr, 0, [](int32_t p, int32_t c) { return p == c; }), 0);

    gl::StrSpan vars[4];
    int32_t varN = 0;
    ASSERT_EQ(gl::phase3InternVar(vars, varN, 4, sp("x"), "overflow"), 0);
    ASSERT_EQ(gl::phase3InternVar(vars, varN, 4, sp("y"), "overflow"), 1);
    ASSERT_EQ(gl::phase3InternVar(vars, varN, 4, sp("x"), "overflow"), 0);
    ASSERT_EQ(varN, 2);

    const gl::NameId mainId = ea.body.nameMap.encode(sp("main"));
    ea.body.isActive = true;
    ea.body.level = 0;
    const gl::NameId ancEid = ea.body.nameMap.encode(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"));
    gl::IntEncodedExpr ancRow = gl::encodeExpression(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("main"), ea.body.nameMap, ancEid, mainId);
    ancRow.isAnchor = 1;
    ea.body.intEncodedStatements.push_back(ancRow);
    ea.body.intKnownStatements.insert(gl::StatementKey{ ancEid, mainId }, gl::StatementFlags{ true, false });
    gl::PagedVector<gl::Phase3MainAnchorSlice> anchors(&gArena, &dirty);
    gl::phase3CollectMainAnchorSlices(ea.body, buf, anchors, true);
    ASSERT_EQ(anchors.size(), 1);
    ASSERT_EQ(anchors[0].arity, 8);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(buf, anchors[0].predSlice, sp("AnchorFTA")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(buf, anchors[0].argSlices[0], sp("1")));

    gl::Phase3Arity4Op op{};
    gl::phase3ExtractArity4Op(ea.definitions.staticImage().coreConfig(sp("in3")),
        sp("(in3[a,b,c,op])"), 3, op, "bad op");
    ASSERT_TRUE(gl::equalSpans(op.core, sp("in3")));
    ASSERT_EQ(op.in0, 0);
    ASSERT_EQ(op.in1, 1);
    ASSERT_EQ(op.outIdx, 2);
    ASSERT_EQ(op.opIdx, 3);
    const gl::StrSpan rowArgs[4] = { sp("a"), sp("b"), sp("c"), sp("op") };
    ASSERT_TRUE(gl::phase3Arity4OpRowMatches(ea.body, ea.canonicalizer, ea.canonicalTemplates,
        rowArgs, 0, 1, 3, sp("a"), sp("b"), sp("op"), false, mainId));
    ASSERT_FALSE(gl::phase3Arity4OpRowMatches(ea.body, ea.canonicalizer, ea.canonicalTemplates,
        rowArgs, 0, 1, 3, sp("b"), sp("a"), sp("op"), false, mainId));
    ASSERT_TRUE(gl::phase3Arity4OpRowMatches(ea.body, ea.canonicalizer, ea.canonicalTemplates,
        rowArgs, 0, 1, 3, sp("b"), sp("a"), sp("op"), true, mainId));

    gl::PagedVector<gl::Phase3TwoInputOpCandidate> opCands(&gArena, &dirty);
    ASSERT_TRUE(gl::phase3QueueTwoInputOpDemand(ea.body, ea.admissionPolicy, ea.parameters, strArena,
        buf, opCands, mainId, sp("in3"), 0, 1, 2, 3, sp("z"), sp("a"), sp("op"),
        /*commCanon=*/true, /*isComm=*/true, 0, 0));
    ASSERT_EQ(opCands.size(), 1);
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(buf, opCands[0].d0, sp("a")));
    ASSERT_TRUE(gl::phase3SliceEqualsSpan(buf, opCands[0].d1, sp("z")));
    const int32_t savedIter = ea.parameters.maxIterationNumberVariable;
    ea.parameters.maxIterationNumberVariable = 0;
    ASSERT_FALSE(gl::phase3QueueTwoInputOpDemand(ea.body, ea.admissionPolicy, ea.parameters, strArena,
        buf, opCands, mainId, sp("in3"), 0, 1, 2, 3, sp("it_2_lev_1_1"), sp("a"), sp("op"),
        false, false, 0, 0));
    ea.parameters.maxIterationNumberVariable = savedIter;

    ASSERT_FALSE(gl::phase3IsNegEqPairKnown(ea.equivalenceQueries, ea.body, strArena, sp("a"), sp("b"), mainId));
    const gl::NameId negEid = ea.body.nameMap.encode(sp("!(=[b,a])"));
    ea.body.intEncodedStatements.push_back(gl::encodeExpression(sp("!(=[b,a])"), sp("main"), ea.body.nameMap, negEid, mainId));
    ea.body.intKnownStatements.insert(gl::StatementKey{ negEid, mainId }, gl::StatementFlags{ true, false });
    ASSERT_TRUE(gl::phase3IsNegEqPairKnown(ea.equivalenceQueries, ea.body, strArena, sp("a"), sp("b"), mainId));

    int32_t seenChains = 0;
    const gl::Phase3StoreView emptyStore{};
    gl::phase3ForEachVisibleOriginalChain(ea.body, emptyStore, gl::Phase3OwnerFilter::ActiveNonHypo, true,
        [&](const gl::Memory&, int32_t, bool, gl::IdVecKeyView) { ++seenChains; });
    ASSERT_EQ(seenChains, 0);

    gl::Phase3CompiledAtom cat{};
    gl::StrSpan cvars[2];
    int32_t cvarN = 0;
    ASSERT_FALSE(gl::phase3CompileAtom(sp("(in[u_x,y])"), false, cvars, cvarN, 2,
        [](gl::StrSpan) { return 1; }, [](gl::StrSpan) { return 0; }, cat));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(in[u_x,y])"), false, cvars, cvarN, 2,
        [](gl::StrSpan) { return 7; }, [](gl::StrSpan) { return 11; }, cat));
    ASSERT_EQ(cat.predId, 7);
    ASSERT_TRUE(cat.isTypingIn);
    ASSERT_EQ(cat.argVar[0], -1);
    ASSERT_EQ(cat.argFixed[0], 11);
    ASSERT_EQ(cat.argVar[1], 0);
    ASSERT_FALSE(gl::phase3CompileAtom(sp("(in[a,b])"), false, cvars, cvarN, 1,
        [](gl::StrSpan) { return 7; }, [](gl::StrSpan) { return 11; }, cat));
}

TEST(phase3_rule_scan_helpers, exp6_backtrack_match_slot_and_shared_helpers) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    m.isActive = true;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));

    // 2. phase3MatchAndBindPremise (repeated var match/mismatch, fixed arg, commit)
    const int16_t argVar[3] = { 0, 0, -1 };
    const gl::NameId argFixed[3] = { 0, 0, 5 };
    const gl::NameId rowOk[3] = { 7, 7, 5 };
    const gl::NameId rowBadRep[3] = { 7, 8, 5 };
    const gl::NameId rowBadFix[3] = { 7, 7, 6 };
    gl::NameId bound[2] = { 0, 0 };
    int16_t boundVars[3] = {};
    int32_t boundN = 0;
    ASSERT_FALSE(gl::phase3MatchAndBindPremise(3, argVar, argFixed, rowBadRep, bound, boundVars, &boundN));
    ASSERT_EQ(bound[0], 0);
    ASSERT_FALSE(gl::phase3MatchAndBindPremise(3, argVar, argFixed, rowBadFix, bound));
    ASSERT_TRUE(gl::phase3MatchAndBindPremise(3, argVar, argFixed, rowOk, bound, boundVars, &boundN));
    ASSERT_EQ(boundN, 1);
    ASSERT_EQ(boundVars[0], 0);
    ASSERT_EQ(bound[0], 7);

    // 3. phase3AddSlotCount
    gl::Phase3SlotCount slots[4] = {};
    int32_t slotN = 0;
    gl::phase3AddSlotCount(slots, slotN, 4, 7, true);
    gl::phase3AddSlotCount(slots, slotN, 4, 7, false);
    gl::phase3AddSlotCount(slots, slotN, 4, 9, true);
    ASSERT_EQ(slotN, 2);
    ASSERT_EQ(slots[0].canonId, 7);
    ASSERT_EQ(slots[0].varCount, 1);
    ASSERT_EQ(slots[0].fixedCount, 1);
    ASSERT_EQ(slots[1].canonId, 9);
    ASSERT_EQ(slots[1].varCount, 1);
    ASSERT_EQ(slots[1].fixedCount, 0);

    // 4. EquivalenceQueries::matchOpenElementChain
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchArena& strs = gl::workerStringScratch();
    const gl::StrSpan probes[1] = { sp("(p[pi_1])") };
    const int32_t order[1] = { 0 };
    const gl::NameId pId = m.nameMap.encode(sp("(p[2])"));
    m.intEncodedStatements.push_back(gl::encodeExpression(sp("(p[2])"), sp("main"), m.nameMap, pId, mainId));
    m.intKnownStatements.insert(gl::StatementKey{ pId, mainId }, gl::StatementFlags{ true, false });
    ASSERT_TRUE(ea.equivalenceQueries.matchOpenElementChain(
        m, mainId, probes, order, 1,
        [](gl::StrSpan s) { return gl::containsSpan(s, sp("pi_")); },
        [&](gl::StrSpan s) { return ea.equivalenceQueries.elementKnownAtOrAbove(s, mainId, m); },
        /*assertPositiveBinding=*/true, gen, strs));
    ASSERT_TRUE(ea.equivalenceQueries.matchOpenElementChain(
        m, mainId, probes, order, 0,
        [](gl::StrSpan) { return false; }, [](gl::StrSpan) { return false; },
        false, gen, strs));

    // 5. CanonicalTemplateMatcher shared helpers
    ea.canonicalizer.initializeCanonicalScope(m, mainId);
    bool rel = false;
    bool chg = false;
    const gl::StrSpan norm = ea.canonicalTemplates.canonicalAdmissionTextImpl(
        m, sp("(p[2])"), mainId, strs, false, gl::StrSpan(), &rel, chg);
    ASSERT_FALSE(chg);
    ASSERT_TRUE(gl::equalSpans(norm, sp("(p[2])")));
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> outKeys(&gen, &dirty);
    ea.canonicalTemplates.rebuildPendingCanonicalTemplates(
        m, m.lbMemory.canonicalUses.statementMatches, 1, mainId, false, false, false, gen, strs, true);
    ea.canonicalTemplates.collectCanonicalTemplateMatches(
        m, m.intKnownStatements, m.lbMemory.canonicalUses.statementMatches,
        sp("(p[2])"), mainId, mainId, outKeys, gen, true, false);
    ASSERT_EQ(outKeys.size(), 1);
}

TEST(phase3_rule_scan_helpers, exp6_disint_discovery_and_stmt_frame_loop) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    m.isActive = true;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchArena& strs = gl::workerStringScratch();

    // DisintegrationProcessor::runDisintDiscoveryPhase on witness-free atom + ensureDisintInstructionPrepared
    gl::WorkInstruction wi(&gen);
    gl::ScratchString prefixed;
    gl::CollectedArena discovered(&gen);
    gl::NewVarStore defs(&gen);
    gl::WitnessMetaStore witnesses(gen, 0, true);
    gl::DisintegrationProcessor::DisintDiscoveryState st{};
    st.piBeforePrepare = m.startIntPi;
    gl::DisintProducts out(&gen);
    const bool early = ea.disintegrationProcessor.runDisintDiscoveryPhase(
        sp("(in[2,3])"), m, 0, m.startInt, true, sp("main"), out,
        false, false, nullptr, 0, false, -1, 0, false, false, false,
        gen, strs, wi, prefixed, discovered, defs, witnesses, st);
    ASSERT_TRUE(early);
    ASSERT_TRUE(st.instructionPrepared);
    ea.disintegrationProcessor.ensureDisintInstructionPrepared(
        sp("(in[2,3])"), m, true, wi, prefixed, strs, st);

    // StatementMemory::addStatementForNegatedEquality (deferred negated-equality exit mode)
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> newStmts(&gen, &dirty);
    gl::PendingNegEqExitQueue negExits;
    gl::PendingIntGroupQueue groups;
    bool negReady = false;
    const int lv[1] = { 0 };
    ea.statementMemory.addStatementForNegatedEquality(
        sp("!(=[2,3])"), m, true, lv, 1, gl::TransientOrigin{}, sp("main"),
        newStmts, negReady, negExits, groups);
    ASSERT_TRUE(negReady);
    ASSERT_NE(m.intKnownStatements.find(gl::StatementKey{ m.nameMap.lookup(sp("!(=[2,3])")), mainId }), nullptr);

    // HashKeyBuilder::getRemainingArgs (both overloads share collectRemainingArgsFromSpans)
    const gl::StrSpan keySpans[2] = { sp("(p[u_b,u_a])"), sp("(q[u_a,u_c])") };
    gl::StrSpan remOut[4];
    ASSERT_EQ(gl::HashKeyBuilder::getRemainingArgs(keySpans, 2, remOut, 4), 3);
    ASSERT_TRUE(gl::equalSpans(remOut[0], sp("a")));
    ASSERT_TRUE(gl::equalSpans(remOut[1], sp("b")));
    ASSERT_TRUE(gl::equalSpans(remOut[2], sp("c")));
    const std::vector<std::string> keyVec = { "(p[u_b,u_a])", "(q[u_a,u_c])" };
    ASSERT_EQ(gl::HashKeyBuilder::getRemainingArgs(keyVec, remOut, 4), 3);
}

TEST(phase3_rule_scan_helpers, exp7_canon_table_and_mrv_matcher) {
    gl::tests::ProverFixture ea("FTA");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["p"] =
        gl::LogicalEntity("atomic", {}, "(p[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["q"] =
        gl::LogicalEntity("atomic", {}, "(q[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["r"] =
        gl::LogicalEntity("atomic", {}, "(r[u_1,u_2])", 2);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory& m = ea.body;
    m.isActive = true;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId subId = m.nameMap.encodePush(mainId, sp("sub_a"));
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope genFrame(gen);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    // Seed facts: p(1,2) at sub_a and main (tests isNonMain clearing + shallowest scope retention),
    // q(2,3) at sub_a, and !r(1,3) at sub_a.
    const auto addFact = [&](gl::StrSpan expr, gl::StrSpan scope) {
        const int lv[1] = { 0 };
        ea.statementMemory.addExprToMemoryBlock(expr, m, -1, 0, lv, 1,
            gl::TransientOrigin{}, -1, -1, scope, false);
    };
    const gl::StrSpan subView = m.nameMap.decodeView(subId);
    const std::string subName(subView.ptr, static_cast<std::size_t>(subView.len));
    addFact(sp("(p[1,2])"), sp(subName.c_str()));
    addFact(sp("(p[1,2])"), sp("main"));
    addFact(sp("(q[2,3])"), sp(subName.c_str()));
    addFact(sp("!(r[1,3])"), sp(subName.c_str()));

    // phase3PackCanonRowKey round-trip byte length.
    int32_t keyBuf[3 + gl::ExecutionParameters::MAX_ARITY];
    const gl::NameId sampleArgs[2] = { 10, 20 };
    const gl::StrSpan packed = gl::phase3PackCanonRowKey(keyBuf, 7, 1, 2, sampleArgs);
    ASSERT_EQ(packed.len, 5 * static_cast<int32_t>(sizeof(int32_t)));
    ASSERT_EQ(keyBuf[0], 7);
    ASSERT_EQ(keyBuf[1], 1);
    ASSERT_EQ(keyBuf[2], 2);

    // Phase3CanonTable::build, hasFact, lookupPredBucket.
    gl::Phase3CanonTable table(gen, &dirty);
    table.build(m, ea.canonicalizer, subId, gen, /*includeNeg=*/true,
        /*skipAnchors=*/false, /*excludeContraScopes=*/false, /*maxIter=*/-1,
        /*wantedPreds=*/nullptr, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/true,
        /*buildPostings=*/true);
    ASSERT_EQ(table.rows.size(), 3);
    const gl::NameId pId = m.nameMap.lookup(sp("p"));
    const gl::NameId qId = m.nameMap.lookup(sp("q"));
    const gl::NameId rId = m.nameMap.lookup(sp("r"));
    const gl::NameId n1 = m.nameMap.lookup(sp("1"));
    const gl::NameId n2 = m.nameMap.lookup(sp("2"));
    const gl::NameId n3 = m.nameMap.lookup(sp("3"));
    ASSERT_TRUE(pId != 0 && qId != 0 && rId != 0 && n1 != 0 && n2 != 0 && n3 != 0);
    const gl::NameId pArgs[2] = { n1, n2 };
    const gl::NameId rArgs[2] = { n1, n3 };
    const gl::NameId missArgs[2] = { n3, n1 };
    ASSERT_TRUE(table.hasFact(pId, 0, 2, pArgs));
    ASSERT_TRUE(table.hasFact(rId, 1, 2, rArgs));
    ASSERT_FALSE(table.hasFact(pId, 0, 2, missArgs));
    ASSERT_FALSE(table.hasFact(0, 0, 2, pArgs));
    ASSERT_TRUE(table.lookupPredBucket(pId, 0, 2) > 0);
    ASSERT_EQ(table.lookupPredBucket(pId, 1, 2), 0);
    ASSERT_EQ(table.lookupPredBucket(0, 0, 2), 0);
    bool sawMainP = false;
    for (int32_t i = 0; i < table.rows.size(); ++i) {
        if (table.rows[i].predId == pId) {
            ASSERT_EQ(table.rows[i].scopeId, mainId);
            ASSERT_FALSE(table.rows[i].isNonMain);
            ASSERT_EQ(table.rows[i].rawArgs[0], n1);
            sawMainP = true;
        }
    }
    ASSERT_TRUE(sawMainP);

    // phase3CompileAtom + phase3CanonicalizeAtomFixed + phase3ResolveCompiledArgs + phase3AddUniqueFixedId + phase3CollectDistinctSlotCounts.
    const auto internFn = [&](gl::StrSpan tok) { return static_cast<int32_t>(m.nameMap.lookup(tok)); };
    gl::StrSpan varToks[8];
    int32_t varN = 0;
    gl::Phase3CompiledAtom atoms[2]{};
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(p[u_1,Y])"), false, varToks, varN, 8, internFn, internFn, atoms[0]));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(q[Y,Z])"), false, varToks, varN, 8, internFn, internFn, atoms[1]));
    gl::NameId fixedCanon[2][gl::ExecutionParameters::MAX_ARITY]{};
    gl::phase3CanonicalizeAtomFixed(m, ea.canonicalizer, subId, atoms[0], fixedCanon[0], gen);
    gl::phase3CanonicalizeAtomFixed(m, ea.canonicalizer, subId, atoms[1], fixedCanon[1], gen);
    ASSERT_EQ(fixedCanon[0][0], n1);
    ASSERT_EQ(fixedCanon[0][1], 0u);

    gl::NameId seenRaw[4]{};
    gl::NameId seenCanon[4]{};
    int32_t fixedN = 0;
    gl::phase3AddUniqueFixedId(n1, fixedCanon[0][0], seenRaw, seenCanon, fixedN, 4);
    gl::phase3AddUniqueFixedId(n1, fixedCanon[0][0], seenRaw, seenCanon, fixedN, 4);
    ASSERT_EQ(fixedN, 1);

    // phase3MatchAtomsMRV: 0-premise, full match, and early-stop restoring boundCanon.
    gl::NameId bound[8]{};
    int32_t buckets[2] = { table.lookupPredBucket(pId, 0, 2), table.lookupPredBucket(qId, 0, 2) };
    int32_t zeroHits = 0;
    ASSERT_FALSE(gl::phase3MatchAtomsMRV(table, atoms, fixedCanon, buckets, 0, bound,
        [&](const gl::NameId*, const int32_t*) { ++zeroHits; return false; }));
    ASSERT_EQ(zeroHits, 1);

    gl::Phase3SlotCount counts[8]{};
    int32_t countN = 0;
    ASSERT_FALSE(gl::phase3CollectDistinctSlotCounts(varN, bound, seenCanon, fixedN, counts, countN, 8));
    gl::NameId resolved[gl::ExecutionParameters::MAX_ARITY]{};
    ASSERT_FALSE(gl::phase3ResolveCompiledArgs(atoms[0].arity, atoms[0].argVar, fixedCanon[0], bound, resolved));

    int32_t hits = 0;
    const bool stopped = gl::phase3MatchAtomsMRV(table, atoms, fixedCanon, buckets, 2, bound,
        [&](const gl::NameId* b, const int32_t* matchedRows) {
            ++hits;
            ASSERT_EQ(b[0], n2);
            ASSERT_EQ(b[1], n3);
            ASSERT_TRUE(matchedRows[0] >= 0 && matchedRows[1] >= 0);
            ASSERT_TRUE(gl::phase3ResolveCompiledArgs(atoms[0].arity, atoms[0].argVar, fixedCanon[0], b, resolved));
            ASSERT_EQ(resolved[0], n1);
            ASSERT_EQ(resolved[1], n2);
            ASSERT_TRUE(gl::phase3CollectDistinctSlotCounts(varN, b, seenCanon, fixedN, counts, countN, 8));
            ASSERT_EQ(countN, 3);
            return true;
        });
    ASSERT_TRUE(stopped);
    ASSERT_EQ(hits, 1);
    ASSERT_EQ(bound[0], 0u);
    ASSERT_EQ(bound[1], 0u);
}

TEST(phase3_rule_scan_helpers, exp8_canon_view_anchors_and_op_match) {
    gl::tests::ProverFixture ea("FTA");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["p"] =
        gl::LogicalEntity("atomic", {}, "(p[u_1,u_2])", 2);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.parameters.trackHistory = false;
    gl::Memory& m = ea.body;
    m.isActive = true;
    m.level = 0;
    const int lv[1] = { 0 };
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId contraId = m.nameMap.encodePush(mainId, sp("_contra_1"));
    const gl::NameId ifA = m.nameMap.encodePush(contraId, sp("if_a"));
    const gl::NameId ifB = m.nameMap.encodePush(contraId, sp("if_b"));
    const gl::NameId closedId = m.nameMap.encodePush(mainId, sp("_ordis_dead"));
    m.stepHeadContradictionScope = contraId;
    m.pendingWipeScopes.mint(closedId);

    const std::string ifAName = m.nameMap.decode(ifA);
    const std::string ifBName = m.nameMap.decode(ifB);
    const std::string closedName = m.nameMap.decode(closedId);

    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[a,b])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[b,c])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(p[a,b])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ifAName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(p[b,c])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(ifBName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(p[d,e])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(closedName), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in3[a,b,out1,5])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(=[a,a2])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);

    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(gen);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    // 1. phase3CollectMainAnchorIds
    gl::PagedVector<gl::Phase3MainAnchorIds> mainAnchors(&gen, &dirty);
    gl::phase3CollectMainAnchorIds(m, mainAnchors);
    ASSERT_EQ(mainAnchors.size(), 2);

    // 2. phase3CollectActiveFactScopes (includes contraId parent of _if_ rows, skips closedId).
    gl::PagedVector<gl::NameId> scopes(&gen, &dirty);
    gl::phase3CollectActiveFactScopes(m, /*includeContraParents=*/true, gen, scopes);
    bool sawMain = false, sawContra = false, sawIfA = false, sawIfB = false, sawClosed = false;
    for (int32_t i = 0; i < scopes.size(); ++i) {
        if (scopes[i] == mainId) sawMain = true;
        if (scopes[i] == contraId) sawContra = true;
        if (scopes[i] == ifA) sawIfA = true;
        if (scopes[i] == ifB) sawIfB = true;
        if (scopes[i] == closedId) sawClosed = true;
    }
    ASSERT_TRUE(sawMain && sawContra && sawIfA && sawIfB && !sawClosed);

    // 3. Phase3CanonTable::build(..., allowContradictionView=true) sees sibling _if_ rows at contraId.
    gl::Phase3CanonTable tableNoView(gen, &dirty);
    tableNoView.build(m, ea.canonicalizer, contraId, gen,
        /*includeNeg=*/false, /*skipAnchors=*/true, /*excludeContraScopes=*/false, -1,
        nullptr, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/false, /*buildPostings=*/true,
        /*allowContradictionView=*/false);
    gl::Phase3CanonTable tableWithView(gen, &dirty);
    tableWithView.build(m, ea.canonicalizer, contraId, gen,
        /*includeNeg=*/false, /*skipAnchors=*/true, /*excludeContraScopes=*/false, -1,
        nullptr, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/false, /*buildPostings=*/true,
        /*allowContradictionView=*/true);
    const gl::NameId pId = m.nameMap.lookup(sp("p"));
    const gl::NameId aId = gl::phase3CanonicalIdAt(m, ea.canonicalizer, m.nameMap.lookup(sp("a")), contraId, gen);
    const gl::NameId bId = m.nameMap.lookup(sp("b"));
    const gl::NameId cId = m.nameMap.lookup(sp("c"));
    const gl::NameId dId = m.nameMap.lookup(sp("d"));
    const gl::NameId eId = m.nameMap.lookup(sp("e"));
    const gl::NameId pArgsAB[2] = { aId, bId };
    const gl::NameId pArgsBC[2] = { bId, cId };
    const gl::NameId pArgsDE[2] = { dId, eId };
    ASSERT_FALSE(tableNoView.hasFact(pId, 0, 2, pArgsAB));
    ASSERT_TRUE(tableWithView.hasFact(pId, 0, 2, pArgsAB));
    ASSERT_TRUE(tableWithView.hasFact(pId, 0, 2, pArgsBC));
    ASSERT_FALSE(tableWithView.hasFact(pId, 0, 2, pArgsDE));

    // 4. phase3JoinedMatchScope joins sibling _if_ rows to contraId and rejects closedId.
    int32_t idxAB = -1, idxBC = -1;
    for (int32_t r = 0; r < tableWithView.rows.size(); ++r) {
        if (tableWithView.rows[r].predId == pId && tableWithView.rows[r].scopeId == ifA) idxAB = r;
        if (tableWithView.rows[r].predId == pId && tableWithView.rows[r].scopeId == ifB) idxBC = r;
    }
    ASSERT_TRUE(idxAB >= 0 && idxBC >= 0);
    const int32_t matchedPair[2] = { idxAB, idxBC };
    gl::NameId joined = 0;
    ASSERT_TRUE(gl::phase3JoinedMatchScope(m, 0, tableWithView, matchedPair, 2, joined));
    ASSERT_EQ(joined, contraId);
    ASSERT_FALSE(gl::phase3JoinedMatchScope(m, closedId, tableWithView, matchedPair, 1, joined));

    // 5. phase3HasArity4OpMatch (direct, swapped with isComm=false/true, visibility gate, wildcard).
    const gl::NameId in3Id = m.nameMap.lookup(sp("in3"));
    const gl::NameId out1Id = m.nameMap.lookup(sp("out1"));
    const gl::NameId op5Id = m.nameMap.lookup(sp("5"));
    ASSERT_TRUE(gl::phase3HasArity4OpMatch(tableWithView, in3Id, 0, 1, 2, 3,
        aId, bId, out1Id, op5Id, false, &m, contraId));
    ASSERT_FALSE(gl::phase3HasArity4OpMatch(tableWithView, in3Id, 0, 1, 2, 3,
        bId, aId, out1Id, op5Id, false, &m, contraId));
    ASSERT_TRUE(gl::phase3HasArity4OpMatch(tableWithView, in3Id, 0, 1, 2, 3,
        bId, aId, 0, op5Id, true, &m, contraId));
    ASSERT_FALSE(gl::phase3HasArity4OpMatch(tableWithView, 0, 0, 1, 2, 3,
        aId, bId, out1Id, op5Id, true));

    // 6. phase3MatchMainAnchors (0-anchor fast path and 2-anchor chained join modulo equality).
    const auto internFn = [&](gl::StrSpan tok) { return static_cast<int32_t>(m.nameMap.lookup(tok)); };
    gl::StrSpan ancVars[8];
    int32_t ancVarN = 0;
    gl::Phase3CompiledAtom ancAtoms[2]{};
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(AnchorFTA[X,Y])"), false, ancVars, ancVarN, 8,
        internFn, internFn, ancAtoms[0]));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(AnchorFTA[Y,Z])"), false, ancVars, ancVarN, 8,
        internFn, internFn, ancAtoms[1]));
    gl::NameId ancFixed[2][gl::ExecutionParameters::MAX_ARITY]{};
    gl::NameId ancBound[8]{};
    int32_t zeroAncHits = 0;
    gl::phase3MatchMainAnchors(m, ea.canonicalizer, contraId, mainAnchors, ancAtoms, ancFixed,
        0, ancBound, gen, [&](const gl::NameId*) { ++zeroAncHits; });
    ASSERT_EQ(zeroAncHits, 1);
    int32_t ancHits = 0;
    gl::phase3MatchMainAnchors(m, ea.canonicalizer, contraId, mainAnchors, ancAtoms, ancFixed,
        2, ancBound, gen, [&](const gl::NameId* bound) {
            ++ancHits;
            ASSERT_EQ(bound[0], aId);
            ASSERT_EQ(bound[1], bId);
            ASSERT_EQ(bound[2], cId);
        });
    ASSERT_EQ(ancHits, 1);
    ASSERT_EQ(ancBound[0], 0u);
    ASSERT_EQ(ancBound[1], 0u);
    ASSERT_EQ(ancBound[2], 0u);
}

TEST(goal_demand, phase3_wave5_shared_helpers_direct_coverage) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    m.isActive = true;
    m.level = 0;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId childId = m.nameMap.encodePush(mainId, sp("child_w5"));
    const int lv[1] = { 0 };

    // 1. Phase3CanonTable::build(..., symmetrizeNegEq = true) indexes both orientations of !=.
    ea.statementMemory.addExprToMemoryBlock(sp("!(=[a5,b5])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    const gl::NameId mirrorNegEqId = m.nameMap.lookup(sp("!(=[b5,a5])"));
    if (mirrorNegEqId != 0) m.intKnownStatements.erase(gl::StatementKey{ mirrorNegEqId, mainId });
    ea.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[a5,b5,c5,d5,e5,f5,g5,h5])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    const gl::NameId eqId = m.nameMap.lookup(sp("="));
    const gl::NameId a5 = m.nameMap.lookup(sp("a5"));
    const gl::NameId b5 = m.nameMap.lookup(sp("b5"));
    ASSERT_TRUE(eqId != 0 && a5 != 0 && b5 != 0);

    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchArena& str = gl::workerStringScratch();
    gl::ScratchScope gScope(gen);
    gl::ScratchScope sScope(str);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    gl::Phase3CanonTable tableAsym(gen, &dirty);
    tableAsym.build(m, ea.canonicalizer, mainId, gen, true, false, false, -1, nullptr,
        true, false, true, false, false);
    gl::Phase3CanonTable tableSym(gen, &dirty);
    tableSym.build(m, ea.canonicalizer, mainId, gen, true, false, false, -1, nullptr,
        true, false, true, false, true);
    const gl::NameId fwd[2] = { a5, b5 };
    const gl::NameId rev[2] = { b5, a5 };
    ASSERT_TRUE(tableAsym.hasFact(eqId, 1, 2, fwd));
    ASSERT_FALSE(tableAsym.hasFact(eqId, 1, 2, rev));
    ASSERT_TRUE(tableSym.hasFact(eqId, 1, 2, fwd));
    ASSERT_TRUE(tableSym.hasFact(eqId, 1, 2, rev));

    // 2. phase3CollectVisibleChainOwners (store visible/invisible + local dedup/filtering/slice-local).
    const gl::NameId closedId = m.nameMap.encodePush(mainId, sp("closed_w5"));
    const gl::NameId frozenId = m.nameMap.encodePush(mainId, sp("frozen_w5"));
    const gl::NameId siblingId = m.nameMap.encodePush(mainId, sp("sibling_w5"));
    const auto copyScope = [&](gl::NameId id) {
        const gl::StrSpan v = m.nameMap.decodeView(id);
        return std::string(v.ptr, static_cast<std::size_t>(v.len));
    };
    const std::string closedStr = copyScope(closedId);
    const std::string frozenStr = copyScope(frozenId);
    const std::string siblingStr = copyScope(siblingId);
    const std::string childStr = copyScope(childId);

    gl::PagedVector<gl::NameId> noTargets(&gen, &dirty);
    gl::PagedVector<gl::NameId> targets(&gen, &dirty);
    targets.push_back(childId);
    gl::PagedVector<gl::NameId> owners(&gen, &dirty);
    ASSERT_EQ(gl::phase3CollectVisibleChainOwners(m, m, 1, true, noTargets, owners), 0);
    ASSERT_EQ(gl::phase3CollectVisibleChainOwners(m, m, 1, true, targets, owners), 1);
    ASSERT_EQ(owners[0], mainId);
    const gl::StrSpan chainRun[1] = { sp("(in[1,u_a5])") };
    const gl::StrSpan remKey[1] = { sp("u_a5") };
    const auto addOwnerCopy = [&](const char* implText, gl::StrSpan scopeSpan) {
        ea.hashRuleInstaller.addToHashMemory(chainRun, 1, sp("(in[1,u_b5])"), remKey, 1,
            m, gl::JoinRuleStore::kPoolAll, lv, 1, sp(implText),
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber,
            false, ea.parameters.minNumOperatorsKey, sp("implication"), false,
            sp(implText), scopeSpan);
    };
    addOwnerCopy("(>[1](in[1,u_a5])(in[1,u_b5]))", sp("main"));
    addOwnerCopy("(>[2](in[2,u_a5])(in[2,u_b5]))", sp("main"));
    addOwnerCopy("(>[3](in[3,u_a5])(in[3,u_b5]))", gl::StrSpan(closedStr));
    addOwnerCopy("(>[4](in[4,u_a5])(in[4,u_b5]))", gl::StrSpan(frozenStr));
    addOwnerCopy("(>[5](in[5,u_a5])(in[5,u_b5]))", gl::StrSpan(siblingStr));
    addOwnerCopy("(>[6](in[6,u_a5])(in[6,u_b5]))", gl::StrSpan(childStr));
    m.intValidityNamesToFilter.mint(closedId);
    m.frozenOrBranches.mint(frozenId);
    const int32_t chainId = m.overallHashMemory.originals.count();
    ASSERT_EQ(m.overallHashMemory.originals.runLen(chainId), 6);
    // Pre-seed owners[0] = mainId to prove deduplication is slice-local (ownerStart..end) and preserves prefix.
    // Include closedId and frozenId in targets so both pass phase3VisibleToAnyScope
    // and are excluded solely by phase3ScopeClosedOrIgnored, while siblingId tests !phase3VisibleToAnyScope.
    targets.push_back(closedId);
    targets.push_back(frozenId);
    owners.clear();
    owners.push_back(mainId);
    ASSERT_EQ(gl::phase3CollectVisibleChainOwners(m, m, chainId, false, targets, owners), 2);
    ASSERT_EQ(owners.size(), 3);
    ASSERT_EQ(owners[0], mainId);
    ASSERT_EQ(owners[1], mainId);
    ASSERT_EQ(owners[2], childId);

    // 3. phase3PrepareRuleAtomsAtScope (requireAllBuckets true/false, null fixed outs, class canon)
    //    + phase3CompileAnchorAtoms (mixed skip + var bind + canon, non-flat/unminted negatives).
    const gl::NameId a5Alias = m.nameMap.encode(sp("a5_alias"));
    putClassAt(m, mainId, { "a5", "a5_alias" });
    ea.canonicalizer.initializeCanonicalScope(m, mainId);
    const auto internFn = [&](gl::StrSpan tok) { return static_cast<int32_t>(m.nameMap.lookup(tok)); };
    gl::StrSpan vars[8];
    int32_t varN = 0;
    gl::Phase3CompiledAtom prems[2]{};
    m.nameMap.encode(sp("missingPred"));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(=[u_a5_alias,u_b5])"), true, vars, varN, 8,
        internFn, internFn, prems[0]));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(missingPred[u_a5_alias,7,u_a5])"), false, vars, varN, 8,
        internFn, internFn, prems[1]));
    gl::NameId pFixed[2][gl::ExecutionParameters::MAX_ARITY]{};
    int32_t pBuckets[2]{};
    gl::NameId fRaw[gl::ExecutionParameters::MAX_KEY_SLOTS]{};
    gl::NameId fCanon[gl::ExecutionParameters::MAX_KEY_SLOTS]{};
    int32_t fN = 0;
    ASSERT_FALSE(gl::phase3PrepareRuleAtomsAtScope(m, ea.canonicalizer, tableSym, mainId,
        prems, 2, pFixed, pBuckets, gen, true, fRaw, fCanon, &fN));
    ASSERT_TRUE(pBuckets[0] > 0 && pBuckets[1] == 0);
    fN = 0;
    ASSERT_TRUE(gl::phase3PrepareRuleAtomsAtScope(m, ea.canonicalizer, tableSym, mainId,
        prems, 2, pFixed, pBuckets, gen, false, fRaw, fCanon, &fN));
    ASSERT_TRUE(pBuckets[0] > 0 && pBuckets[1] == 0 && fN == 3);
    ASSERT_TRUE(gl::phase3PrepareRuleAtomsAtScope(m, ea.canonicalizer, tableSym, mainId,
        prems, 1, pFixed, pBuckets, gen, true));
    ASSERT_TRUE(pBuckets[0] > 0);
    fN = 0;
    ASSERT_TRUE(gl::phase3PrepareRuleAtomsAtScope(m, ea.canonicalizer, tableSym, mainId,
        prems, 1, pFixed, pBuckets, gen, true, fRaw, fCanon, &fN));
    ASSERT_EQ(fN, 2);
    ASSERT_EQ(fRaw[0], a5Alias);
    ASSERT_EQ(fCanon[0], a5);
    ASSERT_EQ(pFixed[0][0], a5);

    const gl::StrSpan ancMixed[2] = {
        sp("(in[1,u_a5])"),
        sp("(AnchorFTA[u_a5_alias,9,u_c5,u_d5,u_e5,u_f5,u_g5,u_h5])")
    };
    gl::Phase3CompiledAtom ancAtoms[gl::kPhase3MaxAnchorDepth]{};
    gl::NameId ancFixed[gl::kPhase3MaxAnchorDepth][gl::ExecutionParameters::MAX_ARITY]{};
    int32_t ancN = 0;
    const int32_t varsBeforeAnc = varN;
    ASSERT_TRUE(gl::phase3CompileAnchorAtoms(m, ea.canonicalizer, mainId, ancMixed, 2,
        vars, varN, 8, internFn, ancAtoms, ancFixed, ancN, gen, true,
        "test: anchor cap"));
    ASSERT_EQ(ancN, 1);
    ASSERT_EQ(varN, varsBeforeAnc + 1);
    ASSERT_TRUE(ancAtoms[0].argVar[1] >= 0);
    ASSERT_EQ(ancFixed[0][0], a5);
    // Negative: non-flat anchor rejected when requireFlat == true.
    const gl::StrSpan ancNonFlat[1] = {
        sp("(AnchorFTA[(in[1,2]),u_b5,u_c5,u_d5,u_e5,u_f5,u_g5,u_h5])")
    };
    ASSERT_FALSE(gl::phase3CompileAnchorAtoms(m, ea.canonicalizer, mainId, ancNonFlat, 1,
        vars, varN, 8, internFn, ancAtoms, ancFixed, ancN, gen, true,
        "test: anchor cap"));
    // Negative: unminted anchor predicate rejected.
    const gl::StrSpan ancUnmintedPred[1] = { sp("(AnchorUnminted[u_a5,u_b5])") };
    ASSERT_FALSE(gl::phase3CompileAnchorAtoms(m, ea.canonicalizer, mainId, ancUnmintedPred, 1,
        vars, varN, 8, internFn, ancAtoms, ancFixed, ancN, gen, true,
        "test: anchor cap"));
    // Negative: unminted fixed constant rejected.
    const gl::StrSpan ancUnmintedConst[1] = {
        sp("(AnchorFTA[u_unminted_tok,u_b5,u_c5,u_d5,u_e5,u_f5,u_g5,u_h5])")
    };
    ASSERT_FALSE(gl::phase3CompileAnchorAtoms(m, ea.canonicalizer, mainId, ancUnmintedConst, 1,
        vars, varN, 8, internFn, ancAtoms, ancFixed, ancN, gen, true,
        "test: anchor cap"));

    // 4. phase3OpenSortedReductios (empty/skip negatives + negated/positive sorts, dedup, ancestor skip).
    gl::PagedVector<char> textBuf(&gen, &dirty);
    gl::PagedVector<gl::Phase3ReductioCandidate> emptyCands(&gen, &dirty);
    ASSERT_FALSE(gl::phase3OpenSortedReductios(m, ea.implicationSubproofs, gen, str, textBuf,
        emptyCands, false, true, true, [](const gl::Phase3ReductioCandidate&, gl::StrSpan, gl::StrSpan) { return false; }));
    gl::PagedVector<gl::Phase3ReductioCandidate> skipCands(&gen, &dirty);
    skipCands.push_back(gl::Phase3ReductioCandidate{
        mainId, 1,
        gl::phase3AppendSlice(textBuf, sp("main")),
        gl::phase3AppendSlice(textBuf, sp("!(=[a5,b5])")),
        {}, {}
    });
    ASSERT_FALSE(gl::phase3OpenSortedReductios(m, ea.implicationSubproofs, gen, str, textBuf,
        skipCands, false, true, true, [](const gl::Phase3ReductioCandidate&, gl::StrSpan, gl::StrSpan) { return true; }));

    // 4a. Negated compound contradictions: sortByDepth=true, dedupAncestors=true.
    const gl::StrSpan childView = m.nameMap.decodeView(childId);
    const std::string childScopeStr(childView.ptr, static_cast<std::size_t>(childView.len));
    gl::PagedVector<gl::Phase3ReductioCandidate> negCands(&gen, &dirty);
    const gl::PagedCharSlice mainSlice = gl::phase3AppendSlice(textBuf, sp("main"));
    const gl::PagedCharSlice childSlice = gl::phase3AppendSlice(textBuf, sp(childScopeStr.c_str()));
    const gl::PagedCharSlice neg78 = gl::phase3AppendSlice(textBuf, sp("!(in2[7,8,3])"));
    const gl::PagedCharSlice neg79 = gl::phase3AppendSlice(textBuf, sp("!(in2[7,9,3])"));
    negCands.push_back(gl::Phase3ReductioCandidate{ childId, 2, childSlice, neg78, {}, {} });
    negCands.push_back(gl::Phase3ReductioCandidate{ mainId, 2, mainSlice, neg78, {}, {} });
    negCands.push_back(gl::Phase3ReductioCandidate{ mainId, 1, mainSlice, neg78, {}, {} });
    negCands.push_back(gl::Phase3ReductioCandidate{ mainId, 2, mainSlice, neg79, {}, {} });
    m.mutatedThisBurst = false;
    const int32_t prepBeforeNeg = m.integrationPrepared.count();
    std::vector<std::string> visitedNeg;
    ASSERT_TRUE(gl::phase3OpenSortedReductios(m, ea.implicationSubproofs, gen, str, textBuf,
        negCands, /*positive=*/false, /*sortByDepth=*/true, /*dedupAncestors=*/true,
        [&](const gl::Phase3ReductioCandidate& c, gl::StrSpan expr, gl::StrSpan scope) {
            visitedNeg.push_back(std::to_string(c.depth) + ":" + std::string(scope.ptr, scope.len)
                + ":" + std::string(expr.ptr, expr.len));
            return false;
        }));
    ASSERT_TRUE(m.mutatedThisBurst);
    ASSERT_TRUE(m.integrationPrepared.count() > prepBeforeNeg);
    ASSERT_EQ(visitedNeg.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(visitedNeg[0], "1:main:!(in2[7,8,3])");
    ASSERT_EQ(visitedNeg[1], "2:main:!(in2[7,9,3])");
    ASSERT_NE(m.nameMap.lookup(sp("main_boundary_contradiction_!(in2[7,8,3])")), 0);
    ASSERT_NE(m.nameMap.lookup(sp("main_boundary_contradiction_!(in2[7,9,3])")), 0);
    ASSERT_EQ(m.nameMap.lookup(sp("main_boundary_child_w5_boundary_contradiction_!(in2[7,8,3])")), 0);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap,
        sp("(in2[7,8,3])"), sp("main_boundary_contradiction_!(in2[7,8,3])")) != nullptr);

    // 4b. Positive compound contradictions: sortByDepth=false, dedupAncestors=false.
    gl::PagedVector<gl::Phase3ReductioCandidate> posCands(&gen, &dirty);
    const gl::PagedCharSlice pos87 = gl::phase3AppendSlice(textBuf, sp("(in2[8,7,3])"));
    posCands.push_back(gl::Phase3ReductioCandidate{ childId, 1, childSlice, pos87, {}, {} });
    posCands.push_back(gl::Phase3ReductioCandidate{ mainId, 9, mainSlice, pos87, {}, {} });
    posCands.push_back(gl::Phase3ReductioCandidate{ mainId, 9, mainSlice, pos87, {}, {} });
    m.mutatedThisBurst = false;
    const int32_t prepBeforePos = m.integrationPrepared.count();
    std::vector<std::string> visitedPos;
    ASSERT_TRUE(gl::phase3OpenSortedReductios(m, ea.implicationSubproofs, gen, str, textBuf,
        posCands, /*positive=*/true, /*sortByDepth=*/false, /*dedupAncestors=*/false,
        [&](const gl::Phase3ReductioCandidate&, gl::StrSpan expr, gl::StrSpan scope) {
            visitedPos.push_back(std::string(scope.ptr, scope.len) + ":" + std::string(expr.ptr, expr.len));
            return false;
        }));
    ASSERT_TRUE(m.mutatedThisBurst);
    ASSERT_TRUE(m.integrationPrepared.count() > prepBeforePos);
    ASSERT_EQ(visitedPos.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(visitedPos[0], "main:(in2[8,7,3])");
    ASSERT_EQ(visitedPos[1], childScopeStr + ":(in2[8,7,3])");
    ASSERT_NE(m.nameMap.lookup(sp("main_boundary_contradiction_(in2[8,7,3])")), 0);
    ASSERT_NE(m.nameMap.lookup(sp("main_boundary_child_w5_boundary_contradiction_(in2[8,7,3])")), 0);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap,
        sp("!(in2[8,7,3])"), sp("main_boundary_contradiction_(in2[8,7,3])")) != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap,
        sp("!(in2[8,7,3])"), sp("main_boundary_child_w5_boundary_contradiction_(in2[8,7,3])")) != nullptr);
}

TEST(goal_demand, phase3_goal_rule_owners_and_head_chain_match_direct) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::Memory& m = ea.body;
    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchArena& str = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope gFrame(gen);
    gl::ScratchScope sFrame(str);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    const auto sp = [](const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    };

    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId closedScope = m.nameMap.encodePush(mainId, sp("closed_w6c"));
    const gl::NameId frozenScope = m.nameMap.encodePush(mainId, sp("frozen_w6c"));
    const std::string closedScopeStr = m.nameMap.decode(closedScope);
    const std::string frozenScopeStr = m.nameMap.decode(frozenScope);
    m.intValidityNamesToFilter.mint(closedScope);
    m.frozenOrBranches.mint(frozenScope);
    m.nameMap.encode(sp("1"));
    m.nameMap.encode(sp("2"));
    m.nameMap.encode(sp("3"));
    const gl::NameId aId = m.nameMap.encode(sp("a6c"));
    const gl::NameId aAliasId = m.nameMap.encode(sp("a6c_alias"));
    putClassAt(m, mainId, { "a6c", "a6c_alias" });
    ea.canonicalizer.initializeCanonicalScope(m, mainId);
    const int32_t goalVal = m.valueInterner.encode(sp("(in[a6c,2])"));
    const int32_t goalValIndirect = m.valueInterner.encode(sp("(in[a6c,3])"));

    // Install a simple rule (>[7,8](in[7,u_1])(in[7,u_2])) and build the head index.
    install(ea, "(>[7,8](in[7,u_1])(in[7,u_2]))");
    const gl::StrSpan chainRun[1] = { sp("(in[x6c,u_1])") };
    const gl::StrSpan remKey[1] = { sp("u_1") };
    const int lv0[1] = { 0 };
    const auto addCopy = [&](const char* implText, gl::StrSpan scopeSpan) {
        ea.hashRuleInstaller.addToHashMemory(chainRun, 1, sp("(in[x6c,u_2])"), remKey, 1,
            m, gl::JoinRuleStore::kPoolAll, lv0, 1, sp(implText),
            ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber,
            false, ea.parameters.minNumOperatorsKey, sp("implication"), false,
            sp(implText), scopeSpan);
    };
    addCopy("(>[11](in[11,1])(in[11,2]))", sp("main"));
    addCopy("(>[12](in[12,1])(in[12,2]))", gl::StrSpan(closedScopeStr));
    addCopy("(>[13](in[13,1])(in[13,2]))", gl::StrSpan(frozenScopeStr));
    addCopy("(>[14](in[14,1])(in[14,2]))", sp("main"));
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(m);
    const int32_t chainId = m.overallHashMemory.originals.count();
    ASSERT_TRUE(chainId > 0);
    ASSERT_EQ(m.overallHashMemory.originals.runLen(chainId), 4);
    const gl::RuleOwner ownerMain0 = gl::readRuleOwnerAt(m.overallHashMemory.originals, chainId, 0);
    const gl::RuleOwner ownerClosed = gl::readRuleOwnerAt(m.overallHashMemory.originals, chainId, 1);
    const gl::RuleOwner ownerFrozen = gl::readRuleOwnerAt(m.overallHashMemory.originals, chainId, 2);
    const gl::RuleOwner ownerIndirect = gl::readRuleOwnerAt(m.overallHashMemory.originals, chainId, 3);

    // 1. phase3CollectGoalRuleOwners: empty when absent; filtered & frozen closed scopes skipped;
    //    duplicate owners deduplicated; indirect joinRules->copyRuleOwners resolved.
    gl::PagedVector<gl::Phase3GoalRuleOwner> owners(&gen, &dirty);
    ASSERT_EQ(gl::phase3CollectGoalRuleOwners(m, chainId, owners), 0);
    m.lbMemory.integrationRuleGoals.insert(ownerMain0, goalVal);
    m.lbMemory.integrationRuleGoals.insert(ownerClosed, goalVal);
    m.lbMemory.integrationRuleGoals.insert(ownerFrozen, goalVal);
    const gl::RuleOwner underlyingRule = gl::packRuleOwner(
        m.ruleInterner.encode(sp("(>[15](in[15,1])(in[15,3]))")), mainId);
    m.lbMemory.integrationRuleGoals.insert(underlyingRule, goalValIndirect);
    gl::JoinAtom premise{};
    premise.nameId = m.nameMap.encode(sp("in"));
    premise.arity = 2;
    premise.variable[0] = 0;
    premise.variable[1] = -1;
    const char blob[1] = { 'b' };
    m.joinRules.append(&premise, 1, 1, blob, 1, ownerIndirect, mainId,
        gl::JoinRuleStore::kPoolAll, ownerMain0);
    m.joinRules.append(&premise, 1, 1, blob, 1, ownerIndirect, mainId,
        gl::JoinRuleStore::kPoolAll, underlyingRule);
    m.overallHashMemory.joinRules = &m.joinRules;
    m.overallHashMemory.joinPool = gl::JoinRuleStore::kPoolAll;
    ASSERT_EQ(gl::phase3CollectGoalRuleOwners(m, chainId, owners), 2);
    ASSERT_EQ(owners[0].scope, mainId);
    ASSERT_EQ(owners[0].goalId, goalVal);
    ASSERT_EQ(owners[1].scope, mainId);
    ASSERT_EQ(owners[1].goalId, goalValIndirect);

    // 2. phase3ForEachGoalHeadChainMatch: positive match with exact count, canonicalization,
    //    minted mismatch, unminted arg, and sortAndDedupChains/verifyHeadPredSpan flag combinations.
    gl::PagedVector<char> textBuf(&gen, &dirty);
    gl::PagedVector<gl::Phase3ChainRef> refs(&gen, &dirty);
    const gl::Phase3StoreView emptyStore{ nullptr, 0 };
    const gl::Phase3OpenGoal matchGoal{
        mainId, 2,
        gl::phase3AppendSlice(textBuf, sp("main")),
        gl::phase3AppendSlice(textBuf, sp("in")),
        gl::phase3AppendSlice(textBuf, sp("(in[a6c_alias,2])"))
    };
    int32_t hitCount = 0;
    int32_t boundACount = 0;
    bool fromStore = true;
    gl::phase3ForEachGoalHeadChainMatch(m, ea.canonicalizer, emptyStore, textBuf, matchGoal, mainId,
        gl::Phase3OwnerFilter::ActiveNonHypo, true, true, gl::ExecutionParameters::MAX_KEY_SLOTS,
        gen, str, refs,
        [&](const gl::StrSpan*, int32_t premiseN, gl::StrSpan*,
            int32_t& varCount, gl::NameId* baseBound) {
            ASSERT_FALSE(fromStore);
            ++hitCount;
            if (premiseN == 1 && varCount >= 1 && baseBound[0] == aId) {
                ++boundACount;
            }
        },
        &fromStore);
    ASSERT_EQ(hitCount, 2);
    ASSERT_EQ(boundACount, 2);

    // Same goal with sortAndDedupChains = false and verifyHeadPredSpan = false yields same matches.
    int32_t hitCountUnverified = 0;
    gl::phase3ForEachGoalHeadChainMatch(m, ea.canonicalizer, emptyStore, textBuf, matchGoal, mainId,
        gl::Phase3OwnerFilter::ActiveNonHypo, false, false, gl::ExecutionParameters::MAX_KEY_SLOTS,
        gen, str, refs,
        [&](const gl::StrSpan*, int32_t premiseN, gl::StrSpan*,
            int32_t& varCount, gl::NameId* baseBound) {
            if (premiseN == 1 && varCount >= 1 && baseBound[0] == aId) {
                ++hitCountUnverified;
            }
        });
    ASSERT_EQ(hitCountUnverified, 2);

    // Verify activeChainFromStore distinguishes local (false) and theorem-store (true) chains.
    {
        gl::Memory storeAnchorBlock;
        storeAnchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        m.anchorContext = &storeAnchorBlock;
        ea.theoremStore.noteStreamReader(storeAnchorBlock, m, sp("AnchorFTA"));
        std::string thm("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(in[9,2])))");
        ea.structuralCompiler.precompileStructuralOperators(thm);
        const std::string compact = ea.structuralCompiler.compileImplicationToCompact(thm);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
        ea.theoremStore.beginInstallWindow();
        ea.theoremStore.install(storeAnchorBlock, gl::StrSpan(compact), gl::StrSpan(thm));
        ea.theoremStore.endInstallWindow();
        ASSERT_TRUE(ea.theoremStore.storeBlock(storeAnchorBlock) != nullptr);
        m.theoremStore = &ea.theoremStore;
        m.theoremStoreStream = &storeAnchorBlock;
        m.theoremStoreCursor = ea.theoremStore.latestSegment(storeAnchorBlock);
        m.theoremStoreCursorBefore = m.theoremStoreCursor;
        const gl::Phase3StoreView realStore = gl::phase3ResolveTheoremStore(m);
        ASSERT_TRUE(realStore.storeBlock != nullptr);
        ASSERT_TRUE(realStore.storeBlock->overallHashMemory.originalsHeadIndex.built());
        int32_t localHits = 0;
        int32_t storeHits = 0;
        bool curFromStore = false;
        gl::phase3ForEachGoalHeadChainMatch(m, ea.canonicalizer, realStore, textBuf, matchGoal, mainId,
            gl::Phase3OwnerFilter::ActiveNonHypo, true, true, gl::ExecutionParameters::MAX_KEY_SLOTS,
            gen, str, refs,
            [&](const gl::StrSpan*, int32_t, gl::StrSpan*, int32_t&, gl::NameId*) {
                if (curFromStore) ++storeHits;
                else ++localHits;
            },
            &curFromStore);
        ASSERT_EQ(localHits, 2);
        ASSERT_EQ(storeHits, 1);
        ea.theoremStore.clear();
        m.theoremStore = nullptr;
        m.theoremStoreStream = nullptr;
    }

    // Minted fixed-constant mismatch skips cleanly (0 hits).
    const gl::Phase3OpenGoal mismatchGoal{
        mainId, 2,
        gl::phase3AppendSlice(textBuf, sp("main")),
        gl::phase3AppendSlice(textBuf, sp("in")),
        gl::phase3AppendSlice(textBuf, sp("(in[a6c,3])"))
    };
    int32_t mismatchCount = 0;
    gl::phase3ForEachGoalHeadChainMatch(m, ea.canonicalizer, emptyStore, textBuf, mismatchGoal, mainId,
        gl::Phase3OwnerFilter::ActiveNonHypo, true, true, gl::ExecutionParameters::MAX_KEY_SLOTS,
        gen, str, refs,
        [&](const gl::StrSpan*, int32_t, gl::StrSpan*, int32_t&, gl::NameId*) { ++mismatchCount; });
    ASSERT_EQ(mismatchCount, 0);

    const gl::Phase3OpenGoal unmintedGoal{
        mainId, 2,
        gl::phase3AppendSlice(textBuf, sp("main")),
        gl::phase3AppendSlice(textBuf, sp("in")),
        gl::phase3AppendSlice(textBuf, sp("(in[unminted_6c,2])"))
    };
    int32_t missCount = 0;
    gl::phase3ForEachGoalHeadChainMatch(m, ea.canonicalizer, emptyStore, textBuf, unmintedGoal, mainId,
        gl::Phase3OwnerFilter::ActiveNonHypo, true, true, gl::ExecutionParameters::MAX_KEY_SLOTS,
        gen, str, refs,
        [&](const gl::StrSpan*, int32_t, gl::StrSpan*, int32_t&, gl::NameId*) { ++missCount; });
    ASSERT_EQ(missCount, 0);
    ASSERT_NE(aAliasId, 0);
    m.overallHashMemory.joinRules = nullptr;
    m.overallHashMemory.joinPool = 0;
}

TEST(goal_demand, phase3_wave2_review_helpers_and_regressions) {
    const int lv[1] = { 0 };
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    gl::Memory& m = ea.body;
    m.isActive = true;
    m.level = 0;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId childId = m.nameMap.encodePush(mainId, sp("_ordis_w2"));
    const std::string childName = m.nameMap.decode(childId);
    const gl::NameId sibId = m.nameMap.encodePush(mainId, sp("_ordis_sib"));
    const std::string sibName = m.nameMap.decode(sibId);
    const gl::NameId closedId = m.nameMap.encodePush(mainId, sp("_ordis_closed"));
    m.intValidityNamesToFilter.mint(closedId);
    const gl::NameId contraId = m.nameMap.encodePush(mainId, sp("contradiction_w2"));
    const gl::NameId ifChildId = m.nameMap.encodePush(contraId, sp("if_w2"));
    m.stepHeadContradictionScope = contraId;
    const gl::NameId descBelowContraId = m.nameMap.encodePush(contraId, sp("sub_w2"));

    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope gFrame(gen);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    // 1. phase3ShallowestVisibleLocalOwner.
    install(ea, "(>[7,8](in[7,1])(in[7,2]))", gl::StrSpan(childName));
    const int32_t childOnlyChain = m.overallHashMemory.originals.count();
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, mainId, gl::Phase3OwnerFilter::ActiveNonHypo), 0u);
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, sibId, gl::Phase3OwnerFilter::ActiveNonHypo), 0u);
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, childId, gl::Phase3OwnerFilter::ActiveNonHypo), childId);
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, childId, gl::Phase3OwnerFilter::MainOnly), 0u);
    install(ea, "(>[7,8](in[7,1])(in[7,2]))", sp("main"));
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, childId, gl::Phase3OwnerFilter::ActiveNonHypo), mainId);
    ASSERT_EQ(gl::phase3ShallowestVisibleLocalOwner(m, childOnlyChain, childId, gl::Phase3OwnerFilter::MainOnly), mainId);

    // 2. phase3AppendUniqueActiveScopes (dedup, closed drop, eq-class & extra scopes).
    ea.statementMemory.addExprToMemoryBlock(sp("(=[a2,b2])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(childName), false);
    gl::PagedVector<gl::NameId> scopes(&gen, &dirty);
    scopes.push_back(mainId);
    scopes.push_back(mainId);
    scopes.push_back(closedId);
    const gl::NameId extras[2] = { sibId, closedId };
    gl::phase3AppendUniqueActiveScopes(m, gen, scopes, extras, 2, /*includeEqClassScopes=*/true);
    auto hasScope = [&](gl::NameId sc) {
        for (int32_t i = 0; i < scopes.size(); ++i) if (scopes[i] == sc) return true;
        return false;
    };
    ASSERT_TRUE(hasScope(mainId));
    ASSERT_TRUE(hasScope(childId));
    ASSERT_TRUE(hasScope(sibId));
    ASSERT_FALSE(hasScope(closedId));
    int32_t mainHits = 0;
    for (int32_t i = 0; i < scopes.size(); ++i) if (scopes[i] == mainId) ++mainHits;
    ASSERT_EQ(mainHits, 1);

    // 3. phase3UnifyAtomRawArgsAtScope, phase3RawRowsUnifyAtScope, and phase3MatchRequiresScope.
    ea.statementMemory.addExprToMemoryBlock(sp("(in[a2,1])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    ea.statementMemory.addExprToMemoryBlock(sp("(in[b2,2])"), m, -1, 0,
        lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
    const gl::NameId a2 = m.nameMap.lookup(sp("a2"));
    const gl::NameId b2 = m.nameMap.lookup(sp("b2"));
    const gl::NameId one = m.nameMap.lookup(sp("1"));
    const gl::NameId two = m.nameMap.lookup(sp("2"));
    const auto internFn = [&](gl::StrSpan tok) { return static_cast<int32_t>(m.nameMap.lookup(tok)); };
    gl::StrSpan vars[4];
    int32_t varN = 0;
    gl::Phase3CompiledAtom atoms[2]{};
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(in[X,u_1])"), false, vars, varN, 4, internFn, internFn, atoms[0]));
    ASSERT_TRUE(gl::phase3CompileAtom(sp("(in[X,u_2])"), false, vars, varN, 4, internFn, internFn, atoms[1]));
    const gl::NameId rawA[2] = { a2, one };
    const gl::NameId rawB[2] = { b2, two };
    gl::NameId bindMain[4]{};
    ASSERT_TRUE(gl::phase3UnifyAtomRawArgsAtScope(m, ea.canonicalizer, mainId, atoms[0], rawA, bindMain, gen));
    ASSERT_EQ(bindMain[0], a2);
    ASSERT_FALSE(gl::phase3UnifyAtomRawArgsAtScope(m, ea.canonicalizer, mainId, atoms[1], rawB, bindMain, gen));
    gl::NameId bindChild[4]{};
    ASSERT_TRUE(gl::phase3UnifyAtomRawArgsAtScope(m, ea.canonicalizer, childId, atoms[0], rawA, bindChild, gen));
    ASSERT_TRUE(gl::phase3UnifyAtomRawArgsAtScope(m, ea.canonicalizer, childId, atoms[1], rawB, bindChild, gen));

    gl::Phase3CanonTable childTable(gen, &dirty);
    childTable.build(m, ea.canonicalizer, childId, gen, false, false, false, -1, nullptr,
        true, /*keepRawArgs=*/true, true, true);
    int32_t rA = -1, rB = -1;
    for (int32_t i = 0; i < childTable.rows.size(); ++i) {
        if (childTable.rows[i].arity == 2 && childTable.rows[i].rawArgs[0] == a2 && childTable.rows[i].rawArgs[1] == one) rA = i;
        if (childTable.rows[i].arity == 2 && childTable.rows[i].rawArgs[0] == b2 && childTable.rows[i].rawArgs[1] == two) rB = i;
    }
    ASSERT_TRUE(rA >= 0 && rB >= 0);
    const int32_t matchedPair[2] = { rA, rB };
    gl::NameId tbMain[4]{}, tbChild[4]{};
    ASSERT_FALSE(gl::phase3RawRowsUnifyAtScope(m, ea.canonicalizer, childTable, mainId, atoms, matchedPair, 2, tbMain, gen));
    ASSERT_TRUE(gl::phase3RawRowsUnifyAtScope(m, ea.canonicalizer, childTable, childId, atoms, matchedPair, 2, tbChild, gen));

    ASSERT_TRUE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, childId, childId, [](gl::NameId) { return true; }));
    ASSERT_FALSE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, contraId, ifChildId, [](gl::NameId) { return true; }));
    ASSERT_FALSE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, childId, mainId, [](gl::NameId) { return true; }));
    ASSERT_TRUE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, childId, mainId, [&](gl::NameId cand) {
        gl::NameId vb[4]{};
        return gl::phase3RawRowsUnifyAtScope(m, ea.canonicalizer, childTable, cand, atoms, matchedPair, 2, vb, gen);
    }));
    ASSERT_FALSE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, descBelowContraId, ifChildId,
        [&](gl::NameId cand) { return cand == contraId; }));
    ASSERT_TRUE(gl::phase3MatchRequiresScope(m, ea.canonicalizer, descBelowContraId, ifChildId,
        [&](gl::NameId cand) { return cand == descBelowContraId; }));

    // 4. Finding #1 regression: child-only equality must NOT leak preparation to main.
    {
        gl::tests::ProverFixture ef("FTA");
        ef.parameters.trackHistory = false;
        ef.body.isActive = true;
        ef.body.level = 0;
        const gl::NameId fMain = gl::NameMap::MAIN_ID;
        const gl::NameId fBranch = ef.body.nameMap.encodePush(fMain, sp("_ordis_eq_child"));
        const std::string fBranchName = ef.body.nameMap.decode(fBranch);
        ef.statementMemory.addExprToMemoryBlock(sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ef.statementMemory.addExprToMemoryBlock(sp("(sequence[1,4,2,9,10])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ef.statementMemory.addExprToMemoryBlock(sp("(fold[1,3,4,5,10,2,9,11])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ef.statementMemory.addExprToMemoryBlock(sp("(in[idx,1])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ef.statementMemory.addExprToMemoryBlock(sp("(in2[idx,it_0_lev_1_1,P_alias])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        // Only child branch equates 10 = P_alias.
        ef.statementMemory.addExprToMemoryBlock(sp("(=[10,P_alias])"), ef.body, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, gl::StrSpan(fBranchName), false);
        const std::string f8Rule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])"
            "(>[12](inSequence[1,12,10])(preorder[1,5,12,11])))))";
        install(ef, f8Rule, sp("main"));
        ef.integrationProcessor.prepareWitnessedAtomicExistences(ef.body);
        ASSERT_FALSE(ef.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ef.body, ef.body.integrationPrepared, ef.body.lbMemory.canonicalUses.preparedMatches,
            sp("(inSequence[1,it_0_lev_1_1,10])"), sp("main")));
        ASSERT_TRUE(ef.canonicalTemplates.canonicalTemplatePresentAtOrAbove(
            ef.body, ef.body.integrationPrepared, ef.body.lbMemory.canonicalUses.preparedMatches,
            sp("(inSequence[1,it_0_lev_1_1,10])"), gl::StrSpan(fBranchName)));
    }

    // 5. Finding #3 regression: commutative parked-slot dedup preserves distinct operands (a != b).
    {
        const std::string peanoRow8 =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,5])(>[10,11](in3[7,10,11,5])(>[12,13](in3[7,12,13,5])"
            "(>[](in3[8,10,12,4])(in3[9,11,13,4]))))))";
        const std::string peanoRow8B =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,5])(>[10,11](in3[7,10,11,5])(>[12,13](in3[7,12,13,5])"
            "(>[](in3[10,8,12,4])(in3[11,9,13,4]))))))";
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture ed("FTA");
        ed.body.anchorContext = &anchorBlock;
        ed.parameters.trackHistory = false;
        ed.parameters.maxIterationNumberVariable = 1;
        ed.parameters.maxNumberSecondaryVariables = 2;
        ed.body.isActive = true;
        ed.body.level = 4;
        ed.body.primedForContradiction = true;
        ed.body.setExprKey("__contradiction__!(preorder[1,5,12,9])");
        install(ed, peanoRow8, sp("main"));
        install(ed, peanoRow8B, sp("main"));
        for (const char* stmt : {
                "(AnchorPeano[1,2,3,4,5,6])",
                "(in3[12,force_lev_2_0,10,5])",
                "(in3[12,force_lev_4_0,14,5])",
                "(in3[12,force_lev_3_0,11,5])",
                "(in3[10,9,11,4])",
                "(in3[9,14,11,4])" }) {
            ed.statementMemory.addExprToMemoryBlock(sp(stmt), ed.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        ed.rejectedSources.updateRejectedMap(
            sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"),
            sp("(preorder[1,4,force_lev_2_0,force_lev_3_0])"), 0, 1,
            lv, 1, ed.body.overallHashMemory, ed.body, sp("main"));
        ed.rejectedSources.updateRejectedMap(
            sp("(in3[marker,force_lev_4_0,force_lev_3_0,4])"),
            sp("(preorder[1,4,force_lev_4_0,force_lev_3_0])"), 0, 1,
            lv, 1, ed.body.overallHashMemory, ed.body, sp("main"));
        ed.integrationProcessor.demandGoalTargetAlgebraOperands(ed.body);
        const gl::NameId dMain = gl::NameMap::MAIN_ID;
        const int32_t t2 = ed.body.templateInterner.lookup(sp("(in3[force_lev_2_0,marker,force_lev_3_0,4])"));
        const int32_t t4 = ed.body.templateInterner.lookup(sp("(in3[marker,force_lev_4_0,force_lev_3_0,4])"));
        ASSERT_NE(t2, 0);
        ASSERT_NE(t4, 0);
        ASSERT_NE(ed.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(t2, dMain)), 0);
        ASSERT_NE(ed.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(t4, dMain)), 0);
    }

    // 6. Residual Finding #1 regression: weak-representative divergence between
    //    canonicalArgumentAtScope and phase3CanonicalIdAt / Phase3CanonTable must not
    //    break phase3HasArity4OpMatch inside demandGoalBridgeOperands.
    {
        gl::Memory anchorBlock;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::tests::ProverFixture eb("FTA");
        eb.body.anchorContext = &anchorBlock;
        eb.parameters.trackHistory = false;
        eb.body.isActive = true;
        eb.body.level = 0;
        const gl::NameId bMain = eb.body.nameMap.encode(sp("main"));
        const std::string c8Rule =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10](preorder[1,5,9,10])(>[11,12](in3[10,11,12,4])"
            "(>[](preorder[1,5,9,12])(preorder[1,5,9,11])))))";
        install(eb, c8Rule, sp("main"));
        for (const char* stmt : {
                "(AnchorFTA[1,2,3,4,5,6,7,8])",
                "(=[aWeak,bStrong])",
                "(preorder[1,5,9,bStrong])",
                "(in3[bStrong,11,12,4])",
                "(preorder[1,5,9,13])" }) {
            eb.statementMemory.addExprToMemoryBlock(sp(stmt), eb.body, -1, 0,
                lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        }
        eb.body.intToBeProved.assignSet(
            gl::packStatementKey(eb.body.nameMap.encode(sp("(preorder[1,5,9,11])")), bMain), nullptr, 0);
        eb.canonicalizer.initializeCanonicalScope(eb.body, bMain);
        const gl::NameId aWeakId = eb.body.nameMap.lookup(sp("aWeak"));
        const gl::NameId bStrongId = eb.body.nameMap.lookup(sp("bStrong"));
        ASSERT_NE(aWeakId, 0u);
        ASSERT_NE(bStrongId, 0u);
        eb.body.intWeakVariables.mint(gl::packStatementKey(aWeakId, bMain));
        ASSERT_EQ(gl::phase3CanonicalIdAt(eb.body, eb.canonicalizer, bStrongId, bMain, gen), bStrongId);
        ASSERT_TRUE(gl::equalSpans(
            eb.canonicalTemplates.canonicalArgumentAtScope(eb.body, sp("bStrong"), bMain), sp("aWeak")));
        eb.integrationProcessor.demandGoalBridgeOperands(eb.body);
        const int32_t ctrlTid = eb.body.templateInterner.lookup(sp("(in3[13,11,marker,4])"));
        ASSERT_NE(ctrlTid, 0);
        ASSERT_NE(eb.body.overallHashMemory.admissionMap.lookup(gl::packStatementKey(ctrlTid, bMain)), 0);
        ASSERT_EQ(eb.body.templateInterner.lookup(sp("(in3[aWeak,11,marker,4])")), 0);
        ASSERT_EQ(eb.body.templateInterner.lookup(sp("(in3[bStrong,11,marker,4])")), 0);
    }
}

TEST(goal_demand, phase3_wave8c_helpers_matrix) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    m.isActive = true;
    m.level = 0;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId eqId = m.nameMap.encode(sp("="));
    const gl::NameId inId = m.nameMap.encode(sp("in"));
    const gl::NameId opCoreId = m.nameMap.encode(sp("op4"));
    const gl::NameId aId = m.nameMap.encode(sp("a"));
    const gl::NameId bId = m.nameMap.encode(sp("b"));
    const gl::NameId cId = m.nameMap.encode(sp("c"));
    const gl::NameId opId = m.nameMap.encode(sp("plus"));

    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchArena& str = gl::workerStringScratch();
    gl::ScratchScope gFrame(gen);
    gl::ScratchScope sFrame(str);
    gl::DirtyState dirty = gl::DirtyState::Clean;

    // 1. phase3FlushTwoInputOpCandidates: filtering + commutative-twin deduplication.
    {
        struct FakeAdmissionMem {
            std::vector<std::string> filed;
            bool fileTwoInputOpDemand(gl::Memory&, gl::StrSpan core, gl::StrSpan d0,
                                      gl::StrSpan d1, gl::StrSpan op, gl::StrSpan sc, bool) {
                filed.push_back(sc.toStdString() + ":" + core.toStdString() + ":"
                    + d0.toStdString() + "," + d1.toStdString() + ":" + op.toStdString());
                return true;
            }
        } fakeMem;
        gl::PagedVector<char> buf(&gen, &dirty);
        gl::PagedVector<gl::Phase3TwoInputOpCandidate> cands(&gen, &dirty);
        const auto addOp = [&](const char* d0, const char* d1, bool isComm) {
            cands.push_back(gl::Phase3TwoInputOpCandidate{
                gl::phase3AppendSlice(buf, sp("main")),
                gl::phase3AppendSlice(buf, sp("op4")),
                gl::phase3AppendSlice(buf, sp(d0)),
                gl::phase3AppendSlice(buf, sp(d1)),
                gl::phase3AppendSlice(buf, sp("plus")),
                mainId, 0, 1, 3, isComm
            });
        };
        addOp("a", "b", true);
        addOp("b", "a", true);
        addOp("c", "b", false);
        gl::phase3FlushTwoInputOpCandidates(m, fakeMem, gen, str, buf, cands,
            /*skipCommTwins=*/true, /*recursionStatus=*/false,
            [&](const gl::Phase3TwoInputOpCandidate& rep) {
                return gl::phase3CompareSliceToSpan(buf, rep.d0, sp("c")) != 0;
            });
        ASSERT_EQ(fakeMem.filed.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(fakeMem.filed[0], std::string("main:op4:a,b:plus"));
    }

    // 2. phase3FlushTwoInputSlotCandidates: commutative swapped-slot twin deduplication.
    {
        struct FakeSlotMem {
            std::vector<std::string> filed;
            bool fileTwoInputOpSlotDemand(gl::Memory&, gl::StrSpan core, const gl::StrSpan args[4],
                                          int32_t marked, gl::StrSpan sc, bool) {
                filed.push_back(sc.toStdString() + ":" + core.toStdString() + ":"
                    + std::to_string(marked) + ":" + args[2].toStdString() + ":" + args[3].toStdString());
                return true;
            }
        } fakeSlotMem;
        gl::PagedVector<char> buf(&gen, &dirty);
        gl::PagedVector<gl::Phase3TwoInputSlotCandidate> cands(&gen, &dirty);
        const gl::StrSpan a0[4] = { sp("marker"), sp("a"), sp("c"), sp("plus") };
        const gl::StrSpan a1[4] = { sp("a"), sp("marker"), sp("c"), sp("plus") };
        cands.push_back(gl::phase3MakeTwoInputSlotCandidate(
            buf, sp("main"), sp("op4"), mainId, 0, 0, 1, 2, 3, true, a0));
        cands.push_back(gl::phase3MakeTwoInputSlotCandidate(
            buf, sp("main"), sp("op4"), mainId, 1, 0, 1, 2, 3, true, a1));
        gl::phase3FlushTwoInputSlotCandidates(m, fakeSlotMem, gen, str, buf, cands,
            /*skipCommTwins=*/true, /*recursionStatus=*/false);
        ASSERT_EQ(fakeSlotMem.filed.size(), static_cast<std::size_t>(1));
        fakeSlotMem.filed.clear();
        gl::phase3FlushTwoInputSlotCandidates(m, fakeSlotMem, gen, str, buf, cands,
            /*skipCommTwins=*/false, /*recursionStatus=*/false);
        ASSERT_EQ(fakeSlotMem.filed.size(), static_cast<std::size_t>(2));
    }

    // 3. phase3HasParkedAlgebraDemand + phase3TryQueueParkedTwoInputSlotDemand.
    {
        ASSERT_FALSE(gl::phase3HasParkedAlgebraDemand(
            m, ea.canonicalTemplates, str, sp("(op4[marker,a,c,plus])"), mainId, sp("main")));
        const int64_t pk = gl::mintTemplateKey(
            m.templateInterner, m.nameMap, sp("(op4[marker,a,c,plus])"), sp("main"));
        const int32_t srcId = m.valueInterner.encode(sp("(op4[b,a,c,plus])"));
        gl::insertRejectedValue(m.overallHashMemory.rejectedMap, pk,
            gl::RejectedMapValue{ srcId, 0, 0, {}, {}, 0 }, m.valueInterner, gen);
        ASSERT_TRUE(gl::phase3HasParkedAlgebraDemand(
            m, ea.canonicalTemplates, str, sp("(op4[marker,a,c,plus])"), mainId, sp("main")));

        gl::Phase3CanonTable emptyTable(gen, &dirty);
        gl::PagedVector<char> buf(&gen, &dirty);
        gl::PagedVector<gl::Phase3TwoInputSlotCandidate> cands(&gen, &dirty);
        const gl::StrSpan parkedArgs[4] = { sp("marker"), sp("a"), sp("c"), sp("plus") };
        const gl::NameId parkedIds[4] = { 0, aId, cId, opId };
        const gl::StrSpan unparkedArgs[4] = { sp("marker"), sp("b"), sp("c"), sp("plus") };
        const gl::NameId unparkedIds[4] = { 0, bId, cId, opId };
        ASSERT_FALSE(gl::phase3TryQueueParkedTwoInputSlotDemand(
            m, ea.admissionMemory, ea.admissionPolicy, ea.canonicalTemplates, ea.parameters,
            emptyTable, str, buf, cands, mainId, sp("op4"), opCoreId, 0, 0, 1, 2, 3,
            unparkedArgs, unparkedIds, /*requireParked=*/true));
        ASSERT_TRUE(gl::phase3TryQueueParkedTwoInputSlotDemand(
            m, ea.admissionMemory, ea.admissionPolicy, ea.canonicalTemplates, ea.parameters,
            emptyTable, str, buf, cands, mainId, sp("op4"), opCoreId, 0, 0, 1, 2, 3,
            parkedArgs, parkedIds, /*requireParked=*/true));
        ASSERT_EQ(cands.size(), 1);
        // Unminted non-marked argument (`allNonMarkedMinted == false`) skips table match.
        const gl::NameId unmintedIds[4] = { 0, 0, cId, opId };
        ASSERT_TRUE(gl::phase3TryQueueParkedTwoInputSlotDemand(
            m, ea.admissionMemory, ea.admissionPolicy, ea.canonicalTemplates, ea.parameters,
            emptyTable, str, buf, cands, mainId, sp("op4"), opCoreId, 0, 0, 1, 2, 3,
            parkedArgs, unmintedIds, /*requireParked=*/false));
        ASSERT_EQ(cands.size(), 2);
        // Already-known matching arity-4 row returns false without queuing.
        const gl::NameId opFactId = m.nameMap.encode(sp("(op4[b,a,c,plus])"));
        gl::IntEncodedExpr opRow = gl::encodeExpression(
            sp("(op4[b,a,c,plus])"), sp("main"), m.nameMap, opFactId, mainId);
        opRow.maxIteration = 0;
        m.intEncodedStatements.push_back(opRow);
        m.intKnownStatements.insert(gl::StatementKey{ opFactId, mainId }, gl::StatementFlags{ true, false });
        gl::Phase3CanonTable knownTable(gen, &dirty);
        knownTable.build(m, ea.canonicalizer, mainId, gen, true, false, false, -1, nullptr, false, false, true);
        ASSERT_FALSE(gl::phase3TryQueueParkedTwoInputSlotDemand(
            m, ea.admissionMemory, ea.admissionPolicy, ea.canonicalTemplates, ea.parameters,
            knownTable, str, buf, cands, mainId, sp("op4"), opCoreId, 0, 0, 1, 2, 3,
            parkedArgs, parkedIds, /*requireParked=*/false));
        ASSERT_EQ(cands.size(), 2);
    }

    // 4. phase3MatchOtherPremiseWithPosEq: positive equality and table-backed non-eq premise.
    {
        const gl::NameId factId = m.nameMap.encode(sp("(in[a,b])"));
        gl::IntEncodedExpr row = gl::encodeExpression(sp("(in[a,b])"), sp("main"), m.nameMap, factId, mainId);
        row.maxIteration = 0;
        m.intEncodedStatements.push_back(row);
        m.intKnownStatements.insert(gl::StatementKey{ factId, mainId }, gl::StatementFlags{ true, false });
        gl::Phase3CanonTable table(gen, &dirty);
        table.build(m, ea.canonicalizer, mainId, gen, true, false, false, -1, nullptr, false, false, true);

        gl::Phase3CompiledAtom eqAtom{};
        eqAtom.predId = static_cast<int32_t>(eqId);
        eqAtom.arity = 2;
        eqAtom.argVar[0] = 0;
        eqAtom.argVar[1] = 1;
        gl::NameId fixedZero[gl::ExecutionParameters::MAX_ARITY]{};
        gl::NameId bound[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
        bound[0] = aId;
        bound[1] = aId;
        ASSERT_TRUE(gl::phase3MatchOtherPremiseWithPosEq(table, eqId, eqAtom, fixedZero, bound, 2));
        bound[1] = bId;
        ASSERT_FALSE(gl::phase3MatchOtherPremiseWithPosEq(table, eqId, eqAtom, fixedZero, bound, 2));
        bound[1] = 0;
        ASSERT_TRUE(gl::phase3MatchOtherPremiseWithPosEq(table, eqId, eqAtom, fixedZero, bound, 2));

        gl::Phase3CompiledAtom inAtom{};
        inAtom.predId = static_cast<int32_t>(inId);
        inAtom.arity = 2;
        inAtom.argVar[0] = 0;
        inAtom.argVar[1] = -1;
        gl::NameId inFixed[gl::ExecutionParameters::MAX_ARITY]{};
        inFixed[1] = bId;
        ASSERT_TRUE(gl::phase3MatchOtherPremiseWithPosEq(table, eqId, inAtom, inFixed, bound, 2));
        inFixed[1] = cId;
        ASSERT_FALSE(gl::phase3MatchOtherPremiseWithPosEq(table, eqId, inAtom, inFixed, bound, 2));
    }
}
