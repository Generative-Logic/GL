/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// Unit tests for goal back tracking with one-shot catchers: the wanted shape,
// the catcher premise gate, the search and its catchers, the step limit, the
// service of a missing premise (named, parked, neither), the drain of the
// catchers' firings, the removal of a spent or retired catcher, the scope wipe
// and the deload of the records, and the doors the module adds to its
// collaborators (the catcher install and removal, the known-value lookup, the
// chain floors of the visible-chain walk).
#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "goal_backtrack_fixture.hpp"
#include "../prover.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../compiler/implication_builder.hpp"

#include <cstring>
#include <filesystem>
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

    /// @brief The rule data blobs of the join records in one pool of a
    ///        block's store, in record order.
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

    /// @brief The decoded demand values of the live `goalBacktrack` records of
    ///        one pool.
    std::vector<std::string> catcherValues(gl::Memory& m, int32_t pool) {
        std::vector<std::string> values;
        for (const std::vector<char>& data : poolRuleData(m.joinRules, pool)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalBacktrack) continue;
            values.push_back(m.ruleInterner.decode(lmv.valueId()));
        }
        return values;
    }

    /// @brief How many join records of @p owner are alive in any pool.
    int32_t aliveRecordsOf(const gl::JoinRuleStore& store, int64_t owner) {
        int32_t alive = 0;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (r.owner == owner && store.alive(r)) ++alive;
        }
        return alive;
    }

    /// @brief "s(a) = c and s(b) = c give a = b" in the FTA anchor.
    const char* const kSuccessorInjective =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](in2[11,10,3])(=[9,11]))))";

    /// @brief An asymmetric rule concluding an equality: "s(a) = c and
    ///        a * 1 = d give c = d" (its truth does not matter here).
    const char* const kAsymmetricEquality =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](in3[9,6,11,5])(=[10,11]))))";

    /// @brief "s(1) = a and s(1) = b give a = b": the successor's value is
    ///        unique; its two premises share the operator and the inputs.
    const char* const kUniqueSuccessorValue =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in2[1,9,3])"
        "(>[10](in2[1,10,3])(=[9,10]))))";

    /// @brief An equality rule whose only other premise is the anchor.
    const char* const kOnlyAnchorBeside =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(=[9,10])))";

    /// @brief An equality rule whose operator premises name variables no
    ///        other premise names.
    const char* const kUnnamedVariables =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11,12,13](in3[11,12,13,5])(=[9,13]))))";

    /// @brief Record @p text as a wanted statement at `main` and return its key.
    int64_t want(gl::tests::ProverFixture& ea, const char* text, int32_t step) {
        bool created = false;
        return ea.goalBacktrack.wantStatement(ea.body, sp(text), gl::NameMap::MAIN_ID, step, created);
    }

    /// @brief "s(a) = c and s(b) = c give a = b" with seven more successor
    ///        premises after c: a rule of ten premises, the anchor included
    ///        (its truth does not matter here).
    std::string tenPremiseRule() {
        std::string rule = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])";
        int32_t from = 10;
        for (int32_t to = 12; to <= 18; ++to) {
            rule += "(>[" + std::to_string(to) + "](in2[" + std::to_string(from) + "," + std::to_string(to) + ",3])";
            from = to;
        }
        rule += "(>[11](in2[11,10,3])(=[9,11])";
        rule += std::string(10, ')');
        return rule;
    }

    /// @brief The premise counts of the live `goalBacktrack` join records of
    ///        a block, in record order.
    std::vector<int32_t> catcherPremiseCounts(gl::Memory& m) {
        std::vector<int32_t> counts;
        for (int32_t i = 0; i < m.joinRules.rules.size(); ++i) {
            const gl::JoinRuleRecord r = m.joinRules.rules[i];
            if (!m.joinRules.alive(r)) continue;
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            m.joinRules.copyData(r, data.data());
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalBacktrack) continue;
            counts.push_back(r.premiseCount);
        }
        return counts;
    }

    /// @brief A sealed goal back tracking demand record of a catcher.
    gl::Ordis2DemandRecord catcherRecord(gl::SealedPageSet& pages, const std::string& expression,
                                         const std::string& scope, int32_t identityId, gl::NameId catcherScope) {
        gl::Ordis2DemandRecord rec;
        rec.expression = gl::SealedString::copyFrom(pages, expression.data(), static_cast<int32_t>(expression.size()));
        rec.validityName = gl::SealedString::copyFrom(pages, scope.data(), static_cast<int32_t>(scope.size()));
        rec.sourceImplId = identityId;
        rec.goalBacktrack = true;
        rec.catcherScope = catcherScope;
        return rec;
    }

    /// @brief Mark a statement known at `main`.
    void know(gl::Memory& m, const char* statement) {
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(statement), gl::NameMap::MAIN_ID), false);
    }

    /// @brief Give a block an open goal at `main`.
    void openGoal(gl::Memory& m, const char* goal) {
        m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode(goal), gl::NameMap::MAIN_ID), nullptr, 0);
    }

    /// @brief The `ruleInterner` id of a catcher's identity text, read back
    ///        from its owner key (the prefixed owner text).
    int32_t identityIdOf(gl::Memory& m, int64_t owner) {
        const std::string ownerText = m.ruleInterner.decode(static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32));
        const std::string prefix = gl::HashRuleInstaller::kGoalBacktrackCatcherOwnerPrefix;
        if (ownerText.compare(0, prefix.size(), prefix) != 0) return 0;
        return m.ruleInterner.lookup(sp(ownerText.c_str() + prefix.size()));
    }

    /// @brief The identity text of a catcher, read back from its owner key.
    std::string identityOf(gl::Memory& m, int64_t owner) {
        const int32_t id = identityIdOf(m, owner);
        return id == 0 ? std::string() : m.ruleInterner.decode(id);
    }

    /// @brief How many values of the admission map carry the goal back
    ///        tracking flag, over every key.
    int32_t flaggedValues(gl::Memory& m, gl::ScratchArena& arena) {
        const auto& map = m.overallHashMemory.admissionMap;
        int32_t flagged = 0;
        gl::ScratchScope frame(arena);
        for (int32_t id = 1; id <= map.count(); ++id)
            for (int32_t r = 0; r < map.runLen(id); ++r) {
                int32_t length = 0;
                const char* bytes = map.peekRecordBytes(id, r, length, arena);
                if (gl::AdmissionValueBlobView(bytes, length).goalBacktrack()) ++flagged;
            }
        return flagged;
    }

    /// @brief Put one class at a scope and rebuild the scope's class view.
    void putClassAt(gl::tests::ProverFixture& ea, gl::Memory& m, gl::NameId scope,
                    const std::set<std::string>& names) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(names, m.nameMap);
        m.assignClassesById(scope, { cls });
        ea.canonicalizer.initializeCanonicalScope(m, scope);
        ea.canonicalizer.rebuildCanonicalScope(m, scope);
    }

    /// @brief The Peano totality rule of `+` ("a and b natural numbers give
    ///        a + b exists"), a demand-built rule, and its carrier.
    const char* const kSumRule = "(>[1](in[1,u_1])(>[2](in[2,u_1])(existence1[u_1,1,2,u_4])))";
    const char* const kSumCarrier = "(implication18[1,1,1,4])";
    /// @brief The key "a + b = ?" and the instance the totality rule builds
    ///        for it.
    const char* const kSumKey = "(in3[a,b,marker,4])";
    const char* const kSumInstance = "(existence1[1,a,b,4])";
    /// @brief Two sources parked under `kSumKey`, in the run's order.
    const char* const kFirstSource = "(existence96[1,a,b,4])";
    const char* const kSecondSource = "(existence96[8,a,b,4])";

    /// @brief Clears the process-wide demand-built registry on entry and exit.
    struct RegistryGuard {
        RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
        ~RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    };

    /// @brief A Peano block that parks sources as the source replay tests do:
    ///        `existence96` is "there is w in u_1 with u_2 + u_3 = w"; the block
    ///        sits on the anchor, knows a and b as natural numbers at `main`
    ///        and holds the totality rule of `+`.
    struct ParkFixture {
        gl::tests::ProverFixture ea{"Peano"};
        gl::Memory& mb = ea.body;
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        int levels[2] = { 0, 2 };

        ParkFixture() {
            gl::CompiledDefinitionFixture::operators(ea.definitions).clear();
            gl::CompiledDefinitionFixture::operators(ea.definitions).insert("in3");
            gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity(
                "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
            ea.supportingRuleCompiler.compileDisintegrationPackages();
            // A replay into the park scope copies the source's history, which a
            // bare park does not have.
            ea.parameters.trackHistory = false;
            mb.level = 2;
            mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
            const int level = 0;
            for (const char* known : { "(in[a,1])", "(in[b,1])", kSumCarrier }) {
                const gl::NameId id = mb.nameMap.encode(known);
                mb.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
                mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, &level, 1);
            }
            mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(kSumRule),
                                                             mb.lbStateInterner.encode("main") });
            ea.canonicalizer.initializeCanonicalScope(mb, gl::NameMap::MAIN_ID);
        }

        /// @brief Park @p source under `kSumKey` at a scope (algebra kind).
        void park(const char* source, const std::string& scope = "main") {
            ea.rejectedSources.updateRejectedMap(sp(kSumKey), sp(source), 0, 1, levels, 2,
                mb.overallHashMemory, mb, gl::StrSpan(scope), nullptr, 0, 0);
        }

        /// @brief A child scope of `main` with its class view.
        gl::NameId child() {
            const gl::NameId scope = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
            ea.canonicalizer.initializeCanonicalScope(mb, scope);
            return scope;
        }

        /// @brief Record a wanted statement at a scope.
        int64_t wantAt(const char* text, gl::NameId scope, int32_t step) {
            bool created = false;
            return ea.goalBacktrack.wantStatement(mb, sp(text), scope, step, created);
        }

        /// @brief Whether a replay of @p source into a scope is receipted.
        bool replayedAt(const char* source, gl::NameId scope) {
            const gl::NameId id = mb.nameMap.lookup(source);
            return id != 0 && mb.existenceReplays.find(gl::packOriginKey(id, scope)) != nullptr;
        }

        /// @brief Register the totality rule of `+` as demand-built.
        bool registerSumRule() {
            return ea.rejectedSourceReplay.deferDemandBuiltRule(mb, sp(kSumRule), sp(kSumCarrier));
        }

        /// @brief File one admission value of `kSumKey` at `main` with @p flags
        ///        and no chain, reported to the canonical demand index.
        int64_t fileValue(uint8_t flags) {
            const int64_t pk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, sp(kSumKey), sp("main"));
            gl::insertAdmissionIdsBlob(mb.overallHashMemory.admissionMap, pk,
                ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, flags,
                nullptr, 0, nullptr, 0, mb.valueInterner, arena);
            mb.lbMemory.canonicalUses.algebraDemands.changed(pk);
            return pk;
        }

        /// @brief Whether a replay of @p source at `main` is receipted.
        bool replayed(const char* source) {
            const gl::NameId id = mb.nameMap.lookup(source);
            return id != 0 && mb.existenceReplays.find(gl::packOriginKey(id, gl::NameMap::MAIN_ID)) != nullptr;
        }

        /// @brief Whether the totality instance for a + b was built.
        bool instanceBuilt() { return mb.nameMap.lookup(kSumInstance) != 0; }
    };

} // namespace

// The new justification has its own name in the closed vocabulary.
TEST(goal_backtrack, justification_round_trips_through_its_name) {
    ASSERT_EQ(std::string(gl::ruleJustificationName(gl::RuleJustification::goalBacktrack)),
              std::string("goal backtrack"));
    ASSERT_TRUE(gl::ruleJustificationFromString(std::string("goal backtrack"))
        == gl::RuleJustification::goalBacktrack);
    ASSERT_TRUE(gl::ruleJustificationFromString(sp("goal backtrack")) == gl::RuleJustification::goalBacktrack);
}

// The text helpers: the anchor and equality predicates, the marked key of a
// missing premise and the equality of two values.
TEST(goal_backtrack, text_helpers_matrix) {
    ASSERT_TRUE(gl::GoalBacktrack::isAnchorText(sp("(AnchorFTA[1,2,3,4,5,6,7,8])")));
    ASSERT_FALSE(gl::GoalBacktrack::isAnchorText(sp("(in2[1,2,3])")));
    ASSERT_FALSE(gl::GoalBacktrack::isAnchorText(sp("(Anc")));
    ASSERT_TRUE(gl::GoalBacktrack::isEqualityText(sp("(=[a,b])")));
    ASSERT_FALSE(gl::GoalBacktrack::isEqualityText(sp("(in2[a,b,c])")));
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    ASSERT_EQ(gl::StrSpan(gl::GoalBacktrack::markSlotScratch(arena, sp("(in2[x,q,3])"), 1)).toStdString(),
              std::string("(in2[x,marker,3])"));
    ASSERT_EQ(gl::StrSpan(gl::GoalBacktrack::markSlotScratch(arena, sp("(in3[a,a,b,5])"), 2)).toStdString(),
              std::string("(in3[a,a,marker,5])"));
    ASSERT_EQ(gl::StrSpan(gl::GoalBacktrack::equalityScratch(arena, sp("w"), sp("q"))).toStdString(),
              std::string("(=[w,q])"));
}

// A wanted statement is a positive flat application or equality, never the
// anchor, a negation or a nested implication.
TEST(goal_backtrack, wanted_shape_matrix) {
    ASSERT_TRUE(gl::GoalBacktrack::wantedShape(sp("(=[15,9])")));
    ASSERT_TRUE(gl::GoalBacktrack::wantedShape(sp("(oddFree[3,5,7,9])")));
    ASSERT_FALSE(gl::GoalBacktrack::wantedShape(sp("!(=[15,9])")));
    ASSERT_FALSE(gl::GoalBacktrack::wantedShape(sp("(AnchorFTA[1,2,3,4,5,6,7,8])")));
    ASSERT_FALSE(gl::GoalBacktrack::wantedShape(sp("(>[1](in[1,2])(=[1,1]))")));
    ASSERT_FALSE(gl::GoalBacktrack::wantedShape(sp("(&(in[1,2])(in[1,3]))")));
    ASSERT_FALSE(gl::GoalBacktrack::wantedShape(sp("x")));
}

// The catcher premise gate: a completely specified operator premise with an
// other premise beside the anchor qualifies; the anchor alone beside it, a
// variable nothing else names, a relation and an operator whose output is not
// uniquely definable do not.
TEST(goal_backtrack, catcher_premise_gate_matrix) {
    gl::tests::ProverFixture ea("FTA");
    const gl::GoalBacktrack& gb = ea.goalBacktrack;
    int32_t slot = -1;
    const gl::StrSpan injective[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_p,10,3])"),
                                       sp("(in2[u_x,10,3])") };
    ASSERT_TRUE(gb.catcherPremiseQualifies(injective, 3, 1, slot));
    ASSERT_EQ(slot, 1);
    ASSERT_FALSE(gb.catcherPremiseQualifies(injective, 3, 0, slot));
    const gl::StrSpan onlyAnchor[2] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_p,u_x,3])") };
    ASSERT_FALSE(gb.catcherPremiseQualifies(onlyAnchor, 2, 1, slot));
    const gl::StrSpan unnamed[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_p,10,3])"),
                                     sp("(in3[11,12,u_x,5])") };
    ASSERT_FALSE(gb.catcherPremiseQualifies(unnamed, 3, 1, slot));
    ASSERT_FALSE(gb.catcherPremiseQualifies(unnamed, 3, 2, slot));
    const gl::StrSpan relation[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(preorder[1,4,u_p,u_x])"),
                                      sp("(in2[u_p,10,3])") };
    ASSERT_FALSE(gb.catcherPremiseQualifies(relation, 3, 1, slot));
    const gl::StrSpan notUnique[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"),
                                       sp("(nontrivialFactor[1,4,5,7,u_p,10])"), sp("(in2[u_p,10,3])") };
    ASSERT_FALSE(gb.catcherPremiseQualifies(notUnique, 3, 1, slot));
    // A rule that only says the operator's value is unique: the other premise
    // has the same operator and the same inputs, so neither premise qualifies.
    const gl::StrSpan uniqueValue[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[1,u_p,u_F])"),
                                         sp("(in2[1,u_x,u_F])") };
    ASSERT_FALSE(gb.catcherPremiseQualifies(uniqueValue, 3, 1, slot));
    ASSERT_FALSE(gb.catcherPremiseQualifies(uniqueValue, 3, 2, slot));
    // A negated twin does not name the value: the positive premise qualifies.
    const gl::StrSpan negatedTwin[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[1,u_p,u_F])"),
                                         sp("!(in2[1,u_x,u_F])") };
    slot = -1;
    ASSERT_TRUE(gb.catcherPremiseQualifies(negatedTwin, 3, 1, slot));
    ASSERT_EQ(slot, 1);
    // One input differs: both premises still qualify.
    const gl::StrSpan otherInput[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[1,u_p,u_F])"),
                                        sp("(in2[2,u_x,u_F])") };
    ASSERT_TRUE(gb.catcherPremiseQualifies(otherInput, 3, 1, slot));
    ASSERT_TRUE(gb.catcherPremiseQualifies(otherInput, 3, 2, slot));
}

// A rule that only says an operator's value is unique gives no catcher; beside
// it the successor's injectivity rule still gives its two.
TEST(goal_backtrack, a_unique_value_rule_gives_no_catcher) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kUniqueSuccessorValue);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 0);
    ASSERT_TRUE(catcherValues(m, gl::JoinRuleStore::kPoolAll).empty());
    install(ea, kSuccessorInjective);
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        const int64_t owner = m.lbMemory.goalBacktrackCatchers.keyAt(c);
        const std::string identity = identityOf(m, owner);
        ASSERT_TRUE(identity.find("(in2[1,") == std::string::npos);
    }
}

// The canonical text of a wanted statement puts an equality's sides in byte
// order.
TEST(goal_backtrack, canonical_statement_orders_an_equality) {
    gl::tests::ProverFixture ea("FTA");
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString a = ea.goalBacktrack.canonicalStatement(ea.body, sp("(=[x,p])"), gl::NameMap::MAIN_ID, arena);
    ASSERT_EQ(gl::StrSpan(a).toStdString(), std::string("(=[p,x])"));
    const gl::ScratchString b = ea.goalBacktrack.canonicalStatement(ea.body, sp("(=[p,x])"), gl::NameMap::MAIN_ID, arena);
    ASSERT_EQ(gl::StrSpan(b).toStdString(), std::string("(=[p,x])"));
    const gl::ScratchString c = ea.goalBacktrack.canonicalStatement(ea.body, sp("(in2[x,q,3])"), gl::NameMap::MAIN_ID, arena);
    ASSERT_EQ(gl::StrSpan(c).toStdString(), std::string("(in2[x,q,3])"));
}

// A rule that concludes the wanted equality gives a catcher for each of its
// completely specified operator premises; both orientations bind to the same
// two catchers here, which are installed once, in the three pools, as
// demands of justification goalBacktrack.
TEST(goal_backtrack, search_installs_the_catchers_of_a_concluding_rule) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    ASSERT_TRUE(marked);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
    const int32_t pools[3] = {
        gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal, gl::JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) {
        const std::vector<std::string> values = catcherValues(m, pool);
        ASSERT_FALSE(values.empty());
        for (const std::string& v : values) ASSERT_TRUE(v.rfind("(in2[", 0) == 0);
        for (const std::vector<char>& data : poolRuleData(m.joinRules, pool)) {
            const gl::LmvBlobView lmv(data.data(), static_cast<int32_t>(data.size()));
            if (lmv.justification() != gl::RuleJustification::goalBacktrack) continue;
            ASSERT_TRUE(lmv.ordis2Demand());
            ASSERT_FALSE(lmv.isMarker());
            ASSERT_EQ(lmv.validityId(), gl::NameMap::MAIN_ID);
            ASSERT_TRUE(m.lbMemory.goalBacktrackCatchers.lookup(gl::HashRuleInstaller::goalBacktrackCatcherOwner(
                m, m.ruleInterner.decodeView(lmv.originalImplicationId()), gl::NameMap::MAIN_ID)) != 0);
        }
    }
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(c).wanted, key);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(c).spent, 0);
    }
    // A second search finds no new rule: nothing is visited, nothing moves.
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 0);
    ASSERT_FALSE(marked);
}

// A rule of ten premises that concludes the wanted equality gives its
// catchers like a short rule does (D-1107): each
// catcher's demand holds the nine other premises.
TEST(goal_backtrack, a_ten_premise_rule_gives_catchers_of_nine_other_premises) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, tenPremiseRule());
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_TRUE(ea.goalBacktrack.searchWanted(m, key, marked) > 0);
    ASSERT_TRUE(marked);
    ASSERT_TRUE(m.lbMemory.goalBacktrackCatchers.count() > 0);
    const std::vector<int32_t> counts = catcherPremiseCounts(m);
    ASSERT_FALSE(counts.empty());
    for (const int32_t count : counts) ASSERT_EQ(count, 9);
}

// No catcher where the operator premise has only the anchor beside it, nor
// where its variables are named by no other premise.
TEST(goal_backtrack, search_skips_rules_outside_the_catcher_conditions) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kOnlyAnchorBeside);
    install(ea, kUnnamedVariables);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 0);
    ASSERT_TRUE(marked);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 0);
    ASSERT_TRUE(catcherValues(m, gl::JoinRuleStore::kPoolAll).empty());
}

// An equality binds a rule's head in both directions: the asymmetric rule
// gives two catchers per orientation.
TEST(goal_backtrack, an_equality_binds_in_both_directions) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kAsymmetricEquality);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 4);
    std::set<std::string> identities;
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        const int64_t owner = m.lbMemory.goalBacktrackCatchers.keyAt(c);
        identities.insert(identityOf(m, owner));
    }
    ASSERT_EQ(identities.size(), static_cast<std::size_t>(4));
    bool pAsSuccessor = false;
    bool xAsSuccessor = false;
    for (const std::string& identity : identities) {
        if (identity.find("(in2[9,u_p,3])") != std::string::npos) pAsSuccessor = true;
        if (identity.find("(in2[9,u_x,3])") != std::string::npos) xAsSuccessor = true;
    }
    ASSERT_TRUE(pAsSuccessor);
    ASSERT_TRUE(xAsSuccessor);
}

// A goal is seeded once; a later search visits only the rules that arrived
// since: with the old catchers spent, they do not come back, the new rule's
// catchers are installed.
TEST(goal_backtrack, a_goal_is_seeded_once_and_a_later_search_visits_only_new_rules) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode("(=[x,p])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ASSERT_TRUE(ea.goalBacktrack.enabled(m));
    ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.count(), 1);
    const int32_t text = m.valueInterner.lookup(sp("(=[p,x])"));
    ASSERT_TRUE(text != 0);
    const int64_t key = gl::packInt32Pair(text, static_cast<int32_t>(gl::NameMap::MAIN_ID));
    ASSERT_TRUE(m.lbMemory.goalBacktrackWanted.lookup(key) != 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->step, 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
    ASSERT_FALSE(ea.goalBacktrack.seedAndSearch(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.count(), 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);

    const int64_t oldCatchers[2] = {
        m.lbMemory.goalBacktrackCatchers.keyAt(1), m.lbMemory.goalBacktrackCatchers.keyAt(2) };
    for (const int64_t old : oldCatchers) ea.goalBacktrack.spendCatcher(m, old);
    install(ea, kAsymmetricEquality);
    ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 6);
    int32_t live = 0;
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        const int64_t owner = m.lbMemory.goalBacktrackCatchers.keyAt(c);
        if (m.lbMemory.goalBacktrackCatchers.valueAt(c).spent != 0) {
            ASSERT_EQ(aliveRecordsOf(m.joinRules, owner), 0);
            continue;
        }
        ++live;
        const std::string identity = identityOf(m, owner);
        ASSERT_TRUE(identity.find("in3") != std::string::npos);
    }
    ASSERT_EQ(live, 4);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->ownChainMark, m.overallHashMemory.originals.count());
}

// The step limit: a statement of step kGoalBacktrackMaxSteps is recorded but
// not searched; one step below it is searched.
TEST(goal_backtrack, the_step_limit_stops_the_search) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t atLimit = want(ea, "(=[p,x])", gl::ExecutionParameters::kGoalBacktrackMaxSteps);
    bool marked = true;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, atLimit, marked), 0);
    ASSERT_FALSE(marked);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 0);
    const int64_t below = want(ea, "(=[q,y])", gl::ExecutionParameters::kGoalBacktrackMaxSteps - 1);
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, below, marked), 2);
    ASSERT_TRUE(marked);
}

// A missing premise whose value a known statement names raises the equality
// of the two values as a wanted statement one step deeper and files nothing.
TEST(goal_backtrack, a_named_value_raises_the_equality_and_admits_nothing) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    know(m, "(in2[p,w,3])");
    const int64_t wanted = want(ea, "(=[p,x])", 1);
    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, wanted, 1));
    const int32_t raised = m.valueInterner.lookup(sp("(=[q,w])"));
    ASSERT_TRUE(raised != 0);
    const gl::GoalBacktrackWanted* record = m.lbMemory.goalBacktrackWanted.find(
        gl::packInt32Pair(raised, static_cast<int32_t>(gl::NameMap::MAIN_ID)));
    ASSERT_TRUE(record != nullptr);
    ASSERT_EQ(record->step, 2);
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    // The premise itself known: nothing at all.
    know(m, "(in2[p,q,3])");
    const int32_t wantedBefore = m.lbMemory.goalBacktrackWanted.count();
    ASSERT_FALSE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, wanted, 1));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.count(), wantedBefore);
}

// A missing premise whose value a source parked under exactly its marked key
// offers files the goal back tracking admission of that key (one value, no
// chain, the flag set), replays the parked source and keeps the premise
// waiting, filed.
TEST(goal_backtrack, a_parked_value_files_the_admission_and_keeps_the_waiting_premise) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    f.park(kFirstSource);
    const int64_t wanted = want(f.ea, "(=[q,r])", 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, wanted, 1));
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), pk));
    const auto& map = m.overallHashMemory.admissionMap;
    const int32_t run = map.lookup(pk);
    ASSERT_TRUE(run != 0);
    ASSERT_EQ(map.runLen(run), 1);
    {
        gl::ScratchScope frame(f.arena);
        int32_t length = 0;
        const char* bytes = map.peekRecordBytes(run, 0, length, f.arena);
        const gl::AdmissionValueBlobView view(bytes, length);
        ASSERT_EQ(view.flagByte(), gl::kAdmissionGoalBacktrackFlag);
        ASSERT_TRUE(view.goalBacktrack());
        ASSERT_EQ(view.keyCount(), 0);
        ASSERT_EQ(view.remCount(), 0);
    }
    ASSERT_TRUE(f.replayed(kFirstSource));
    const int64_t waitKey = gl::tests::GoalBacktrackFixture::waitingKey(f.ea.goalBacktrack, m,
        sp("(in3[a,b,q,4])"), wanted);
    const gl::GoalBacktrackWaiting* waiting = m.lbMemory.goalBacktrackWaiting.find(waitKey);
    ASSERT_TRUE(waiting != nullptr);
    ASSERT_EQ(waiting->filed, 1);
    ASSERT_EQ(waiting->step, 1);
    ASSERT_EQ(waiting->wanted, wanted);
    ASSERT_EQ(m.valueInterner.decode(waiting->premise), std::string("(in3[a,b,q,4])"));
    ASSERT_EQ(m.valueInterner.decode(waiting->markedKey), std::string(kSumKey));
    ASSERT_EQ(m.valueInterner.decode(waiting->value), std::string("q"));
}

// The admission replays only the first source parked under the key at the
// scope; the second stays parked and is not replayed.
TEST(goal_backtrack, the_admission_replays_only_the_first_source_parked_under_the_key) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    f.park(kSecondSource);
    f.park(kFirstSource);
    int64_t parkKey = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), parkKey));
    {
        gl::ScratchScope frame(f.arena);
        const gl::RejectedRunSnapshot records = gl::snapshotRejectedRun(m.overallHashMemory.rejectedMap, parkKey, f.arena);
        ASSERT_EQ(records.count, 2);
        ASSERT_EQ(m.valueInterner.decode(records.views[0].sourceExpressionId()), std::string(kFirstSource));
    }
    const int64_t wanted = want(f.ea, "(=[q,r])", 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, wanted, 1));
    ASSERT_TRUE(f.replayed(kFirstSource));
    ASSERT_FALSE(f.replayed(kSecondSource));
    ASSERT_EQ(m.overallHashMemory.rejectedMap.runLen(m.overallHashMemory.rejectedMap.lookup(parkKey)), 2);
}

// The replay door itself: the first record of the run under exactly the key
// at the scope is queued, the other is not; the parks stay.
TEST(goal_backtrack, replay_first_parked_source_queues_one_record) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    f.park(kFirstSource);
    f.park(kSecondSource);
    f.fileValue(gl::kAdmissionGoalBacktrackFlag);
    ASSERT_TRUE(f.ea.rejectedSourceReplay.replayFirstParkedSource(m, sp(kSumKey), sp("main")));
    ASSERT_TRUE(f.replayed(kFirstSource));
    ASSERT_FALSE(f.replayed(kSecondSource));
    int64_t parkKey = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), parkKey));
    ASSERT_EQ(m.overallHashMemory.rejectedMap.runLen(m.overallHashMemory.rejectedMap.lookup(parkKey)), 2);
}

// With the totality rule of + registered and held, the goal back tracking
// admission builds no instance of it: not at filing, not at the next burst's
// waiting scan, not at a later wake of the key. An ordinary value on the same
// key is a demand: the next wake builds the instance.
TEST(goal_backtrack, the_admission_builds_no_demand_built_instance) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    ASSERT_TRUE(f.registerSumRule());
    f.park(kFirstSource);
    const int64_t wanted = want(f.ea, "(=[q,r])", 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, wanted, 1));
    ASSERT_TRUE(f.replayed(kFirstSource));
    ASSERT_FALSE(f.instanceBuilt());
    f.ea.rejectedSourceReplay.buildWaitingInstances(m);
    ASSERT_FALSE(f.instanceBuilt());
    f.ea.rejectedSourceReplay.revisitRejected2(sp(kSumKey), m, sp("main"));
    ASSERT_FALSE(f.instanceBuilt());
    f.fileValue(0);
    f.ea.rejectedSourceReplay.revisitRejected2(sp(kSumKey), m, sp("main"));
    ASSERT_TRUE(f.instanceBuilt());
}

// The waiting scan skips a key whose only value is a goal back tracking value
// and offers the key again once it also holds an ordinary value.
TEST(goal_backtrack, the_waiting_scan_skips_a_key_with_only_goal_backtrack_values) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    ASSERT_TRUE(f.registerSumRule());
    f.fileValue(gl::kAdmissionGoalBacktrackFlag);
    f.ea.rejectedSourceReplay.buildWaitingInstances(m);
    ASSERT_FALSE(f.instanceBuilt());
    f.fileValue(0);
    f.ea.rejectedSourceReplay.buildWaitingInstances(m);
    ASSERT_TRUE(f.instanceBuilt());
}

// The visible demand of a key is goal back tracking only when at least one run
// at the scope or a strict ancestor exists and all its values carry the flag;
// an ordinary value at the scope or an ancestor, or no run at all, answers
// false.
TEST(goal_backtrack, demand_only_goal_backtrack_reads_the_scope_and_its_ancestors) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& map = m.overallHashMemory.admissionMap;
    const std::string child = m.nameMap.decode(m.nameMap.encodePush(gl::NameMap::MAIN_ID, "child"));
    const auto fileAt = [&](const char* key, const std::string& scope, uint8_t flags) {
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, std::string(key), scope);
        gl::insertAdmissionIdsBlob(map, pk, 1, 1, flags, nullptr, 0, nullptr, 0, m.valueInterner, arena);
    };
    const auto only = [&](const char* key, const std::string& scope) {
        return gl::RejectedSourceReplay::demandOnlyGoalBacktrack(m, sp(key), gl::StrSpan(scope));
    };
    const uint8_t flagged = gl::kAdmissionGoalBacktrackFlag;
    ASSERT_FALSE(only("(in3[a,b,marker,4])", "main"));
    // Flagged at main: visible at main and below it.
    fileAt("(in3[a,b,marker,4])", "main", flagged);
    ASSERT_TRUE(only("(in3[a,b,marker,4])", "main"));
    ASSERT_TRUE(only("(in3[a,b,marker,4])", child));
    // An ordinary value at the child makes it a demand there, not at main.
    fileAt("(in3[a,b,marker,4])", child, 0);
    ASSERT_FALSE(only("(in3[a,b,marker,4])", child));
    ASSERT_TRUE(only("(in3[a,b,marker,4])", "main"));
    // An ordinary value at main and a flagged one at the child: a demand.
    fileAt("(in3[c,d,marker,4])", "main", 0);
    fileAt("(in3[c,d,marker,4])", child, flagged);
    ASSERT_FALSE(only("(in3[c,d,marker,4])", child));
    // A key without any run.
    ASSERT_FALSE(only("(in3[e,f,marker,4])", child));
}

// Neither named nor parked: the premise waits and no admission key is
// written; once the value is named, the end-of-phase-3 look raises the
// equality and drops the waiting premise.
TEST(goal_backtrack, neither_named_nor_parked_files_nothing_and_waits) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    const int64_t wanted = want(ea, "(=[p,x])", 1);
    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, wanted, 1));
    ASSERT_EQ(m.overallHashMemory.admissionMap.count(), 0);
    ASSERT_EQ(m.templateInterner.lookup(sp("(in2[p,marker,3])")), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.valueAt(1).filed, 0);
    ASSERT_FALSE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    know(m, "(in2[p,w,3])");
    ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    ASSERT_TRUE(m.valueInterner.lookup(sp("(=[q,w])")) != 0);
}

// A catcher whose records of the burst give several missing premises serves
// nothing and is spent; a catcher with one premise serves it and is spent; a
// catcher without a record stays live.
TEST(goal_backtrack, the_drain_judges_each_catcher_by_all_its_records) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    openGoal(m, "(=[x,p])");
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    const int64_t first = m.lbMemory.goalBacktrackCatchers.keyAt(1);
    const int64_t second = m.lbMemory.goalBacktrackCatchers.keyAt(2);
    const int32_t firstId = identityIdOf(m, first);
    const int32_t secondId = identityIdOf(m, second);
    ASSERT_TRUE(firstId != 0 && secondId != 0);

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    m.admissionKeysOrdis2.push_back(catcherRecord(pages, "(in2[p,q,3])", "main", firstId, gl::NameMap::MAIN_ID));
    m.admissionKeysOrdis2.push_back(catcherRecord(pages, "(in2[p,r,3])", "main", firstId, gl::NameMap::MAIN_ID));
    ea.admissionMemory.drainAdmissionKeysOrdis2(m);
    m.admissionKeysOrdis2.clear();
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(first)->spent, 1);
    ASSERT_EQ(aliveRecordsOf(m.joinRules, first), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(second)->spent, 0);
    ASSERT_TRUE(aliveRecordsOf(m.joinRules, second) > 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.count(), 1);

    m.admissionKeysOrdis2.push_back(catcherRecord(pages, "(in2[x,q,3])", "main", secondId, gl::NameMap::MAIN_ID));
    m.admissionKeysOrdis2.push_back(catcherRecord(pages, "(in2[x,q,3])", "main", secondId, gl::NameMap::MAIN_ID));
    ea.admissionMemory.drainAdmissionKeysOrdis2(m);
    m.admissionKeysOrdis2.clear();
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(second)->spent, 1);
    ASSERT_EQ(aliveRecordsOf(m.joinRules, second), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    pages.seal();
    pages.freePages();
}

// A spent catcher's rules have left the join store and it is not installed
// again, even when its wanted statement is searched over every rule again.
TEST(goal_backtrack, a_spent_catcher_is_removed_and_not_installed_again) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    const int64_t first = m.lbMemory.goalBacktrackCatchers.keyAt(1);
    ASSERT_TRUE(aliveRecordsOf(m.joinRules, first) > 0);
    ea.goalBacktrack.spendCatcher(m, first);
    ASSERT_EQ(aliveRecordsOf(m.joinRules, first), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(first)->spent, 1);
    gl::GoalBacktrackWanted reset = *m.lbMemory.goalBacktrackWanted.find(key);
    reset.ownChainMark = 0;
    m.lbMemory.goalBacktrackWanted.upsert(key, reset);
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 0);
    ASSERT_TRUE(marked);
    ASSERT_EQ(aliveRecordsOf(m.joinRules, first), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
}

// A wanted statement that became known retires: its unfired catchers leave
// the join store and its waiting premises are dropped.
TEST(goal_backtrack, a_retired_wanted_statement_removes_its_catchers) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, key, 0));
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    ASSERT_FALSE(ea.goalBacktrack.wantedKnown(m, key));
    know(m, "(=[x,p])");
    ASSERT_TRUE(ea.goalBacktrack.wantedKnown(m, key));
    ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->retired, 1);
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(c).spent, 1);
        ASSERT_EQ(aliveRecordsOf(m.joinRules, m.lbMemory.goalBacktrackCatchers.keyAt(c)), 0);
    }
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    ASSERT_FALSE(ea.goalBacktrack.reviewAtPhase3End(m));
}

// A scope wipe removes the records of the wiped scope and keeps the others.
TEST(goal_backtrack, a_scope_wipe_removes_the_records) {
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const int32_t text = memory.valueInterner.encode(sp("(=[p,x])"));
    const int64_t atMain = gl::packInt32Pair(text, static_cast<int32_t>(gl::NameMap::MAIN_ID));
    const int64_t atChild = gl::packInt32Pair(text, static_cast<int32_t>(child));
    memory.lbMemory.goalBacktrackWanted.insert(atMain, gl::GoalBacktrackWanted{});
    memory.lbMemory.goalBacktrackWanted.insert(atChild, gl::GoalBacktrackWanted{});
    memory.lbMemory.goalBacktrackCatchers.insert(gl::packRuleOwner(7, gl::NameMap::MAIN_ID), gl::GoalBacktrackCatcher{});
    memory.lbMemory.goalBacktrackCatchers.insert(gl::packRuleOwner(7, child), gl::GoalBacktrackCatcher{});
    memory.lbMemory.goalBacktrackWaiting.insert(atMain, gl::GoalBacktrackWaiting{});
    memory.lbMemory.goalBacktrackWaiting.insert(atChild, gl::GoalBacktrackWaiting{});
    memory.wipeSubtrees(&child, 1);
    ASSERT_EQ(memory.lbMemory.goalBacktrackWanted.count(), 1);
    ASSERT_TRUE(memory.lbMemory.goalBacktrackWanted.lookup(atMain) != 0);
    ASSERT_EQ(memory.lbMemory.goalBacktrackCatchers.count(), 1);
    ASSERT_TRUE(memory.lbMemory.goalBacktrackCatchers.lookup(gl::packRuleOwner(7, gl::NameMap::MAIN_ID)) != 0);
    ASSERT_EQ(memory.lbMemory.goalBacktrackWaiting.count(), 1);
    ASSERT_TRUE(memory.lbMemory.goalBacktrackWaiting.lookup(atMain) != 0);
}

// The three record maps round-trip through a deload and are dischargeable.
TEST(goal_backtrack, the_records_roundtrip_and_discharge) {
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{4 << 20, 1 << 18});
    gl::LbMemory source(&manager), restored(&manager);
    gl::GoalBacktrackWanted wanted;
    wanted.step = 2;
    wanted.ownChainMark = 9;
    source.goalBacktrackWanted.insert(gl::packInt32Pair(5, 1), wanted);
    gl::GoalBacktrackCatcher catcher;
    catcher.wanted = gl::packInt32Pair(5, 1);
    catcher.spent = 1;
    source.goalBacktrackCatchers.insert(gl::packInt32Pair(11, 1), catcher);
    gl::GoalBacktrackWaiting waiting;
    waiting.wanted = gl::packInt32Pair(5, 1);
    waiting.premise = 15;
    waiting.markedKey = 12;
    waiting.value = 13;
    waiting.step = 2;
    waiting.filed = 1;
    source.goalBacktrackWaiting.insert(gl::packInt32Pair(14, 1), waiting);
    const std::filesystem::path dir = std::filesystem::path(".debug") / "test_deload_goal_backtrack";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string chain = "goal-backtrack";
    const auto files = gl::lbdeload::dumpLbMemory(source, chain, 0, dir, 1 << 18);
    gl::lbdeload::loadLbMemory(restored, chain, files, dir);
    ASSERT_EQ(restored.goalBacktrackWanted.count(), 1);
    ASSERT_EQ(restored.goalBacktrackWanted.find(gl::packInt32Pair(5, 1))->step, 2);
    ASSERT_EQ(restored.goalBacktrackWanted.find(gl::packInt32Pair(5, 1))->ownChainMark, 9);
    ASSERT_EQ(restored.goalBacktrackCatchers.find(gl::packInt32Pair(11, 1))->spent, 1);
    ASSERT_EQ(restored.goalBacktrackWaiting.find(gl::packInt32Pair(14, 1))->value, 13);
    ASSERT_EQ(restored.goalBacktrackWaiting.find(gl::packInt32Pair(14, 1))->premise, 15);
    ASSERT_FALSE(gl::LbMemory::survivesDischarge(gl::LbMemory::ContainerTag::GoalBacktrackWantedKeys));
    restored.clearDischargeableContainers();
    ASSERT_TRUE(restored.goalBacktrackWanted.empty());
    ASSERT_TRUE(restored.goalBacktrackCatchers.empty());
    ASSERT_TRUE(restored.goalBacktrackWaiting.empty());
}

// The module runs only for an active block with goals in a batch that
// disintegrates.
TEST(goal_backtrack, enabled_matrix) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    ASSERT_FALSE(ea.goalBacktrack.enabled(m));
    m.intToBeProved.assignSet(gl::packStatementKey(m.nameMap.encode("(=[x,p])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ASSERT_TRUE(ea.goalBacktrack.enabled(m));
    ea.parameters.ban_disintegration = true;
    ASSERT_FALSE(ea.goalBacktrack.enabled(m));
    ea.parameters.ban_disintegration = false;
    m.isActive = false;
    ASSERT_FALSE(ea.goalBacktrack.enabled(m));
    m.isActive = true;
}

// The catcher install writes one goalBacktrack demand into each of the three
// pools under the catcher's owner; the removal takes exactly those records
// out of every pool.
TEST(goal_backtrack, catcher_install_and_removal_doors) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    const gl::StrSpan key[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_x,10,3])"), sp("(in2[u_p,10,3])") };
    const char* identity = "(>[1,2,4,5,6,7,8,10](AnchorFTA[1,2,3,4,5,6,7,8])(>[](in2[u_x,10,3])(in2[u_p,10,3])))";
    const gl::RuleOwner owner = ea.hashRuleInstaller.installGoalBacktrackCatcher(m, key, 3, sp(identity), sp("main"));
    ASSERT_EQ(owner, gl::HashRuleInstaller::goalBacktrackCatcherOwner(m, sp(identity), gl::NameMap::MAIN_ID));
    ASSERT_TRUE(owner != gl::packRuleOwner(m.ruleInterner.encode(identity), gl::NameMap::MAIN_ID));
    const int32_t pools[3] = {
        gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal, gl::JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) ASSERT_FALSE(catcherValues(m, pool).empty());
    ASSERT_TRUE(aliveRecordsOf(m.joinRules, owner) > 0);
    ASSERT_TRUE(ea.hashRuleInstaller.removeGoalBacktrackCatcher(m, owner) > 0);
    ASSERT_EQ(aliveRecordsOf(m.joinRules, owner), 0);
    for (const int32_t pool : pools) ASSERT_TRUE(catcherValues(m, pool).empty());
    ASSERT_EQ(ea.hashRuleInstaller.removeGoalBacktrackCatcher(m, owner), 0);
}

// The catcher install door takes a catcher of ten other premises
// (D-1107): its demand records hold all ten, in
// each of the three pools.
TEST(goal_backtrack, the_catcher_install_door_takes_ten_other_premises) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    std::vector<std::string> others = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[u_x,10,3])" };
    for (int32_t k = 10; k < 18; ++k)
        others.push_back("(in2[" + std::to_string(k) + "," + std::to_string(k + 1) + ",3])");
    const std::string missing = "(in2[u_p,10,3])";
    ASSERT_EQ(others.size(), static_cast<std::size_t>(10));
    std::vector<gl::StrSpan> key;
    for (const std::string& text : others) key.push_back(gl::StrSpan(text));
    key.push_back(gl::StrSpan(missing));
    const std::string identity = gl::ImplicationBuilder::reconstructImplicationFullBind(others, missing);
    const gl::RuleOwner owner = ea.hashRuleInstaller.installGoalBacktrackCatcher(m, key.data(),
        static_cast<int32_t>(key.size()), gl::StrSpan(identity), sp("main"));
    const int32_t pools[3] = {
        gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal, gl::JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) ASSERT_FALSE(catcherValues(m, pool).empty());
    ASSERT_TRUE(aliveRecordsOf(m.joinRules, owner) > 0);
    const std::vector<int32_t> counts = catcherPremiseCounts(m);
    ASSERT_FALSE(counts.empty());
    for (const int32_t count : counts) ASSERT_EQ(count, 10);
}

// The known-value lookup returns the value a known statement names at the
// premise's output, and nothing when no statement matches the other
// arguments.
TEST(goal_backtrack, known_value_at_output) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    know(m, "(in2[p,w,3])");
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::ScratchString value;
    ASSERT_TRUE(ea.integrationProcessor.knownValueAtOutput(sp("(in2[p,q,3])"), 1, m, gl::NameMap::MAIN_ID,
        arena, value));
    ASSERT_EQ(gl::StrSpan(value).toStdString(), std::string("w"));
    gl::ScratchString none;
    ASSERT_FALSE(ea.integrationProcessor.knownValueAtOutput(sp("(in2[r,q,3])"), 1, m, gl::NameMap::MAIN_ID,
        arena, none));
    ASSERT_FALSE(ea.integrationProcessor.knownValueAtOutput(sp("(in3[p,q,w,5])"), 2, m, gl::NameMap::MAIN_ID,
        arena, none));
}

// The visible-chain walk starts at the given chain floors.
TEST(goal_backtrack, visible_chain_walk_starts_at_the_floors) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int32_t afterFirst = m.overallHashMemory.originals.count();
    install(ea, kAsymmetricEquality);
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(m);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    std::vector<std::string> all;
    ea.integrationProcessor.forEachVisibleHeadChain(m, sp("="), gl::NameMap::MAIN_ID, strings, gen,
        [&](const gl::StrSpan* elems, int32_t count) { all.push_back(elems[count - 1].toStdString()); });
    ASSERT_TRUE(all.size() >= static_cast<std::size_t>(2));
    ASSERT_EQ(all.back(), std::string("(=[10,11])"));
    std::vector<std::string> newer;
    ea.integrationProcessor.forEachVisibleHeadChain(m, sp("="), gl::NameMap::MAIN_ID, strings, gen,
        [&](const gl::StrSpan* elems, int32_t count) { newer.push_back(elems[count - 1].toStdString()); },
        afterFirst + 1, 1);
    ASSERT_EQ(newer.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(newer[0], std::string("(=[10,11])"));
}

namespace {

    /// @brief Two more sources parked under `kSumKey` (tests of one witness).
    const char* const kThirdSource = "(existence96[9,a,b,4])";
    const char* const kFourthSource = "(existence96[7,a,b,4])";

    /// @brief Register one statement at a scope as the deposit door would for
    ///        what the join reads.
    gl::IntEncodedExpr addRowAt(gl::Memory& m, const char* text, const std::string& scope) {
        gl::IntEncodedExpr e = gl::encodeExpression(sp(text), gl::StrSpan(scope), m.nameMap);
        e.maxIteration = 1;
        m.intEncodedStatements.push_back(e);
        m.intKnownStatements.insert(gl::StatementKey{ e.originalId, e.validityId },
                                    gl::StatementFlags{ true, false });
        m.intLocalEncodedStatements.push_back(e);
        m.intLocalEncodedStatementsDelta.push_back(e);
        return e;
    }

} // namespace

// A: a flagged key gets its one replay at filing and no other: a direct wake
// of the key, and new sources parked under it at its scope and at an ancestor,
// replay nothing and release nothing.
TEST(goal_backtrack, a_flagged_key_gets_no_replay_beyond_its_first_source) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    const gl::NameId child = f.child();
    const std::string childText = m.nameMap.decode(child);
    f.park(kFirstSource, childText);
    f.park(kSecondSource, childText);
    const int64_t wanted = f.wantAt("(=[q,r])", child, 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), child, wanted, 1));
    ASSERT_TRUE(f.replayedAt(kFirstSource, child));
    ASSERT_FALSE(f.replayedAt(kSecondSource, child));
    // (c) A direct wake of the key at its scope.
    f.ea.rejectedSourceReplay.revisitRejected2(sp(kSumKey), m, gl::StrSpan(childText));
    ASSERT_FALSE(f.replayedAt(kSecondSource, child));
    // (b) New sources parked under the key at the scope and at its ancestor,
    // woken as a new park wakes the demands that match it.
    f.park(kThirdSource, childText);
    f.park(kFourthSource, "main");
    {
        gl::ScratchScope frame(f.arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::BytesKeyStore> algebraParks(&f.arena, &dirty);
        gl::ColdHashSet<gl::BytesKeyStore> integrationParks(&f.arena, &dirty);
        algebraParks.mint(sp(kSumKey));
        f.ea.rejectedSourceReplay.wakeParkedExistencesAtExistingDemands(m, algebraParks, integrationParks, false);
    }
    f.ea.rejectedSourceReplay.revisitRejected2(sp(kSumKey), m, gl::StrSpan(childText));
    for (const char* other : { kSecondSource, kThirdSource, kFourthSource }) {
        ASSERT_FALSE(f.replayedAt(other, child));
        ASSERT_FALSE(f.replayedAt(other, gl::NameMap::MAIN_ID));
    }
    ASSERT_EQ(flaggedValues(m, f.arena), 1);
}

// A: the class re-key of a flagged key keeps the flag and its wake replays
// nothing; the release finds the value under the key's new spelling.
TEST(goal_backtrack, a_rekeyed_flagged_key_replays_nothing_and_its_release_finds_the_moved_value) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    f.park(kFirstSource);
    f.park(kSecondSource);
    const int64_t wanted = want(f.ea, "(=[q,r])", 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, wanted, 1));
    ASSERT_TRUE(f.replayed(kFirstSource));
    putClassAt(f.ea, m, gl::NameMap::MAIN_ID, { "a", "b" });
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, m.nameMap);
    f.ea.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMap(cls, m, sp("main"));
    int64_t oldKey = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), oldKey));
    ASSERT_EQ(m.overallHashMemory.admissionMap.lookup(oldKey), 0);
    ASSERT_EQ(flaggedValues(m, f.arena), 1);
    ASSERT_FALSE(f.replayed(kSecondSource));
    f.ea.goalBacktrack.retireWanted(m, wanted);
    ASSERT_EQ(flaggedValues(m, f.arena), 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
}

// A: the flagged value leaves when its waiting premise's value is named; an
// ordinary value of the key stays, and a key left without values leaves too.
TEST(goal_backtrack, the_flagged_value_leaves_when_its_premise_is_named) {
    for (const bool ordinaryToo : { true, false }) {
        const RegistryGuard guard;
        ParkFixture f;
        gl::Memory& m = f.mb;
        f.park(kFirstSource);
        const int64_t wanted = want(f.ea, "(=[q,r])", 1);
        ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, wanted, 1));
        const int64_t pk = ordinaryToo ? f.fileValue(0) : 0;
        int64_t key = 0;
        ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), key));
        ASSERT_EQ(flaggedValues(m, f.arena), 1);
        know(m, "(in3[a,b,w,4])");
        ASSERT_TRUE(f.ea.goalBacktrack.reviewAtPhase3End(m));
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
        ASSERT_EQ(flaggedValues(m, f.arena), 0);
        const int32_t run = m.overallHashMemory.admissionMap.lookup(key);
        if (ordinaryToo) {
            ASSERT_EQ(pk, key);
            ASSERT_TRUE(run != 0);
            ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(run), 1);
        } else {
            ASSERT_EQ(run, 0);
        }
    }
}

// A: the eraser takes the flagged values out of a run, keeps the others, and
// erases a key left without values.
TEST(goal_backtrack, erase_goal_backtrack_admission_values_keeps_the_ordinary_ones) {
    gl::Memory memory;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& map = memory.overallHashMemory.admissionMap;
    const int32_t chain = memory.valueInterner.encode("(in3[2,3,9,4])");
    const int64_t mixed = gl::mintTemplateKey(memory.templateInterner, memory.nameMap, "(in3[2,3,marker,4])", "main");
    const int64_t alone = gl::mintTemplateKey(memory.templateInterner, memory.nameMap, "(in3[2,4,marker,4])", "main");
    const int64_t plain = gl::mintTemplateKey(memory.templateInterner, memory.nameMap, "(in3[2,5,marker,4])", "main");
    gl::insertAdmissionIdsBlob(map, mixed, 1, 1, gl::kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0,
        memory.valueInterner, arena);
    gl::insertAdmissionIdsBlob(map, mixed, 1, 1, 0, &chain, 1, nullptr, 0, memory.valueInterner, arena);
    gl::insertAdmissionIdsBlob(map, alone, 1, 1, gl::kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0,
        memory.valueInterner, arena);
    gl::insertAdmissionIdsBlob(map, plain, 1, 1, 0, &chain, 1, nullptr, 0, memory.valueInterner, arena);
    const gl::ArenaOffset before = arena.cursor();
    ASSERT_EQ(gl::eraseGoalBacktrackAdmissionValues(map, mixed, arena), 1);
    ASSERT_EQ(gl::eraseGoalBacktrackAdmissionValues(map, alone, arena), 1);
    ASSERT_EQ(gl::eraseGoalBacktrackAdmissionValues(map, plain, arena), 0);
    ASSERT_EQ(gl::eraseGoalBacktrackAdmissionValues(map, alone, arena), 0);
    ASSERT_EQ(arena.cursor(), before);
    ASSERT_EQ(map.lookup(alone), 0);
    ASSERT_EQ(map.runLen(map.lookup(mixed)), 1);
    ASSERT_EQ(map.runLen(map.lookup(plain)), 1);
    int32_t length = 0;
    const char* bytes = map.peekRecordBytes(map.lookup(mixed), 0, length, arena);
    ASSERT_FALSE(gl::AdmissionValueBlobView(bytes, length).goalBacktrack());
    ASSERT_EQ(gl::AdmissionValueBlobView(bytes, length).keyCount(), 1);
    arena.popTo(before);
}

// B: a catcher fires only at its own scope: a binding deposited at a
// descendant scope stages nothing; at the catcher's scope one record names
// the catcher (its scope and its identity), and a repeat in the chunk is
// dropped.
TEST(goal_backtrack, a_catcher_firing_stages_a_record_only_at_its_own_scope) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    const gl::NameId child = m.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const std::string childText = m.nameMap.decode(child);
    const gl::IntEncodedExpr atMain = addRowAt(m, "(in2[p,a,3])", "main");
    const gl::IntEncodedExpr atChild = addRowAt(m, "(in2[q,a,3])", childText);
    const int32_t valueId = m.ruleInterner.encode(sp("(in2[1,w,3])"));
    const int32_t ruleId = m.ruleInterner.encode(sp("(>[1](in2[1,a,3])(in2[1,w,3]))"));
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    int32_t blobLength = 0;
    const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::goalBacktrack,
        false, false, false, true, blobLength);
    const gl::LmvBlobView lmv(blob, blobLength);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    {
        gl::JoinChunkDedup chunkDedup(&genArena);
        const auto fire = [&](const gl::IntEncodedExpr& premise, const char* value) {
            const gl::IntEncodedExpr* premises[1] = { &premise };
            gl::FiringPremises fp;
            ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(m, premises, 1, genArena, fp));
            fp.chunkDedup = &chunkDedup;
            fp.joinChunk = 0;
            gl::StrReplacement pairs[1];
            pairs[0].key = sp("1");
            pairs[0].value = sp(value);
            ea.ruleEvaluator.fireRuleRecord(m, fp, lmv, m.ruleInterner, false, pairs, 1, 0u, pages);
        };
        fire(atChild, "q");
        fire(atMain, "p");
        fire(atMain, "p");
    }
    pages.seal();
    int32_t records = 0;
    pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& r) {
        if (!r.isOrdis2Demand || !r.isGoalBacktrack) return;
        ++records;
        ASSERT_EQ(r.catcherScopeId, gl::NameMap::MAIN_ID);
        ASSERT_EQ(r.demandSourceImplId, ruleId);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.rplExpr2), sp("(in2[p,w,3])")));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(r.validityName), sp("main")));
    });
    ASSERT_EQ(records, 1);
    pages.freePages();
    genArena.popTo(mark);
}

// C: two wanted statements that ask for one premise wait with two records,
// each with its own step; retirement drops only its own; the equality a named
// value raises takes the remaining record's step.
TEST(goal_backtrack, two_wanted_statements_asking_one_premise_wait_with_two_records) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    using Fixture = gl::tests::GoalBacktrackFixture;
    const int64_t first = want(ea, "(=[p,x])", 1);
    const int64_t second = want(ea, "(=[p,y])", 2);
    const int64_t firstKey = Fixture::waitingKey(ea.goalBacktrack, m, sp("(in2[p,q,3])"), first);
    const int64_t secondKey = Fixture::waitingKey(ea.goalBacktrack, m, sp("(in2[p,q,3])"), second);
    ASSERT_TRUE(firstKey != secondKey);
    ASSERT_EQ(static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(firstKey))),
              static_cast<int32_t>(gl::NameMap::MAIN_ID));
    ASSERT_EQ(firstKey, Fixture::waitingKey(ea.goalBacktrack, m, sp("(in2[p,q,3])"), first));
    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, first, 1));
    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, second, 2));
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 2);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.find(firstKey)->step, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.find(secondKey)->step, 2);
    // G: the same premise for the same wanted statement writes nothing again.
    ASSERT_FALSE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[p,q,3])"), gl::NameMap::MAIN_ID, first, 1));
    ea.goalBacktrack.retireWanted(m, first);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    ASSERT_TRUE(m.lbMemory.goalBacktrackWaiting.find(secondKey) != nullptr);
    know(m, "(in2[p,w,3])");
    ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    const int32_t raised = m.valueInterner.lookup(sp("(=[q,w])"));
    ASSERT_TRUE(raised != 0);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(
        gl::packInt32Pair(raised, static_cast<int32_t>(gl::NameMap::MAIN_ID)))->step, 3);
}

// C and retireWanted: two wanted statements file one key once; the admission
// stays while one filed waiting premise needs it and leaves with the last.
TEST(goal_backtrack, retire_wanted_releases_the_admission_with_its_last_filed_premise) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    using Fixture = gl::tests::GoalBacktrackFixture;
    f.park(kFirstSource);
    const int64_t first = want(f.ea, "(=[q,r])", 1);
    const int64_t second = want(f.ea, "(=[q,s])", 1);
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, first, 1));
    ASSERT_TRUE(f.ea.goalBacktrack.serveMissingPremise(m, sp("(in3[a,b,q,4])"), gl::NameMap::MAIN_ID, second, 1));
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), key));
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), 1);
    f.ea.goalBacktrack.retireWanted(m, first);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(first)->retired, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
    ASSERT_EQ(flaggedValues(m, f.arena), 1);
    const int32_t markedKey = m.valueInterner.lookup(sp(kSumKey));
    ASSERT_EQ(Fixture::releaseAdmission(f.ea.goalBacktrack, m, markedKey, gl::NameMap::MAIN_ID), 0);
    ASSERT_EQ(flaggedValues(m, f.arena), 1);
    f.ea.goalBacktrack.retireWanted(m, second);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    ASSERT_EQ(flaggedValues(m, f.arena), 0);
    ASSERT_EQ(m.overallHashMemory.admissionMap.lookup(key), 0);
}

// D: a wanted statement whose canonical form changes after a class merge
// retires at the review; the goal is seeded again under its new form at the
// next stall, and none of the old statement's catchers is left live.
TEST(goal_backtrack, a_changed_canonical_form_retires_and_the_goal_is_seeded_again) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    using Fixture = gl::tests::GoalBacktrackFixture;
    install(ea, kSuccessorInjective);
    openGoal(m, "(=[x,p])");
    ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
    const int64_t old = gl::packInt32Pair(m.valueInterner.lookup(sp("(=[p,x])")),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    ASSERT_TRUE(m.lbMemory.goalBacktrackWanted.lookup(old) != 0);
    ASSERT_FALSE(Fixture::wantedFormChanged(ea.goalBacktrack, m, old));
    putClassAt(ea, m, gl::NameMap::MAIN_ID, { "a", "p" });
    ASSERT_TRUE(Fixture::wantedFormChanged(ea.goalBacktrack, m, old));
    ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(old)->retired, 1);
    ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
    int32_t open = 0;
    for (int32_t w = 1; w <= m.lbMemory.goalBacktrackWanted.count(); ++w) {
        if (m.lbMemory.goalBacktrackWanted.valueAt(w).retired != 0) continue;
        ++open;
        ASSERT_EQ(m.valueInterner.decode(static_cast<int32_t>(
            static_cast<uint64_t>(m.lbMemory.goalBacktrackWanted.keyAt(w)) >> 32)), std::string("(=[a,x])"));
    }
    ASSERT_EQ(open, 1);
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
        if (m.lbMemory.goalBacktrackCatchers.valueAt(c).wanted != old) continue;
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(c).spent, 1);
        ASSERT_EQ(aliveRecordsOf(m.joinRules, m.lbMemory.goalBacktrackCatchers.keyAt(c)), 0);
    }
}

// D: a block without an open goal spends a firing catcher without serving it;
// at the phase-3 hook it retires every open wanted statement.
TEST(goal_backtrack, a_block_without_an_open_goal_serves_nothing_and_retires_everything) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    const int64_t first = m.lbMemory.goalBacktrackCatchers.keyAt(1);
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    m.admissionKeysOrdis2.push_back(catcherRecord(pages, "(in2[p,q,3])", "main", identityIdOf(m, first),
        gl::NameMap::MAIN_ID));
    ea.admissionMemory.drainAdmissionKeysOrdis2(m);
    m.admissionKeysOrdis2.clear();
    pages.seal();
    pages.freePages();
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(first)->spent, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);

    ASSERT_TRUE(ea.goalBacktrack.serveMissingPremise(m, sp("(in2[x,q,3])"), gl::NameMap::MAIN_ID, key, 0));
    openGoal(m, "(=[x,p])");
    ASSERT_FALSE(ea.goalBacktrack.retireWithoutGoal(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->retired, 0);
    m.intToBeProved.eraseSet(gl::packStatementKey(m.nameMap.lookup("(=[x,p])"), gl::NameMap::MAIN_ID));
    ASSERT_TRUE(ea.goalBacktrack.retireWithoutGoal(m));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->retired, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c)
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(c).spent, 1);
    ASSERT_FALSE(ea.goalBacktrack.retireWithoutGoal(m));
}

// E: one staging window holds a whole pass: the installs inside it only move
// the depth counter, the window's end brings it back to 0 with the catchers'
// records in the join store; a pass leaves no window open.
TEST(goal_backtrack, one_staging_window_holds_a_whole_pass) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    using Fixture = gl::tests::GoalBacktrackFixture;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    ASSERT_EQ(m.ruleStagingArmDepth, 0);
    {
        const Fixture::CatcherInstallWindow window(m);
        ASSERT_EQ(m.ruleStagingArmDepth, 1);
        bool marked = false;
        ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
        ASSERT_EQ(m.ruleStagingArmDepth, 1);
    }
    ASSERT_EQ(m.ruleStagingArmDepth, 0);
    for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c)
        ASSERT_TRUE(aliveRecordsOf(m.joinRules, m.lbMemory.goalBacktrackCatchers.keyAt(c)) > 0);
    {
        const Fixture::CatcherInstallWindow empty(m);
        ASSERT_EQ(m.ruleStagingArmDepth, 1);
    }
    ASSERT_EQ(m.ruleStagingArmDepth, 0);
    openGoal(m, "(=[x,p])");
    install(ea, kAsymmetricEquality);
    ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
    ASSERT_EQ(m.ruleStagingArmDepth, 0);
    ASSERT_FALSE(ea.goalBacktrack.reviewAtPhase3End(m));
    ASSERT_EQ(m.ruleStagingArmDepth, 0);
}

// F: a catcher whose identity text is the text of a real rule at the same
// scope has its own owner: removing the catcher keeps the rule's records, and
// removing the rule (the removal door, then the sweep) keeps the catcher's.
TEST(goal_backtrack, a_catcher_and_a_real_rule_of_one_text_keep_their_own_records) {
    for (const bool catcherLeavesFirst : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
            gl::Memory& m = ea.body;
        install(ea, kSuccessorInjective);
        // Without multiplication the rule's one copy is its own text.
        const gl::RuleOwner rule = gl::packRuleOwner(m.ruleInterner.lookup(sp(kSuccessorInjective)),
            gl::NameMap::MAIN_ID);
        const int32_t ruleRecords = aliveRecordsOf(m.joinRules, rule);
        ASSERT_TRUE(ruleRecords > 0);
        const gl::StrSpan key[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_x,10,3])"), sp("(in2[u_p,10,3])") };
        const gl::RuleOwner catcher = ea.hashRuleInstaller.installGoalBacktrackCatcher(m, key, 3,
            sp(kSuccessorInjective), sp("main"));
        ASSERT_TRUE(catcher != rule);
        ASSERT_EQ(catcher, gl::HashRuleInstaller::goalBacktrackCatcherOwner(m, sp(kSuccessorInjective),
            gl::NameMap::MAIN_ID));
        ASSERT_EQ(m.ruleInterner.decode(static_cast<int32_t>(static_cast<uint64_t>(catcher) >> 32)),
            std::string(gl::HashRuleInstaller::kGoalBacktrackCatcherOwnerPrefix) + kSuccessorInjective);
        const int32_t catcherRecords = aliveRecordsOf(m.joinRules, catcher);
        ASSERT_TRUE(catcherRecords > 0);
        ASSERT_EQ(aliveRecordsOf(m.joinRules, rule), ruleRecords);
        if (catcherLeavesFirst) {
            ASSERT_TRUE(ea.hashRuleInstaller.removeGoalBacktrackCatcher(m, catcher) > 0);
            ASSERT_EQ(aliveRecordsOf(m.joinRules, catcher), 0);
            ASSERT_EQ(aliveRecordsOf(m.joinRules, rule), ruleRecords);
        } else {
            gl::GlobalMemoryManager manager;
            manager.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
            gl::LbArena sets(&manager);
            gl::DirtyState dirty = gl::DirtyState::Clean;
            gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &dirty);
            gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
            ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, gl::JoinRuleStore::kPoolAll,
                sp(kSuccessorInjective), sp("main"), visited));
            gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
            ASSERT_EQ(aliveRecordsOf(m.joinRules, rule), 0);
            ASSERT_EQ(aliveRecordsOf(m.joinRules, catcher), catcherRecords);
        }
    }
}

// G: the catcher door installs a catcher once per owner and records the
// wanted statement it serves.
TEST(goal_backtrack, install_catcher_installs_once_per_owner) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    using Fixture = gl::tests::GoalBacktrackFixture;
    const int64_t wanted = want(ea, "(=[p,x])", 0);
    const gl::StrSpan key[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in2[u_x,10,3])"), sp("(in2[u_p,10,3])") };
    const char* identity = "(>[1,2,4,5,6,7,8,10](AnchorFTA[1,2,3,4,5,6,7,8])(>[](in2[u_x,10,3])(in2[u_p,10,3])))";
    ASSERT_TRUE(Fixture::installCatcher(ea.goalBacktrack, m, key, 3, sp(identity), gl::NameMap::MAIN_ID, sp("main"), wanted));
    ASSERT_FALSE(Fixture::installCatcher(ea.goalBacktrack, m, key, 3, sp(identity), gl::NameMap::MAIN_ID, sp("main"), wanted));
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 1);
    const gl::RuleOwner owner = gl::HashRuleInstaller::goalBacktrackCatcherOwner(m, sp(identity), gl::NameMap::MAIN_ID);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(owner)->wanted, wanted);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(owner)->spent, 0);
    ASSERT_TRUE(aliveRecordsOf(m.joinRules, owner) > 0);
}

// G: an equality is raised once as a wanted statement of its step and
// searched at once.
TEST(goal_backtrack, raise_equality_records_and_searches_once) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    using Fixture = gl::tests::GoalBacktrackFixture;
    install(ea, kSuccessorInjective);
    ASSERT_TRUE(Fixture::raiseEquality(ea.goalBacktrack, m, sp("x"), sp("p"), gl::NameMap::MAIN_ID, 1));
    const int64_t key = gl::packInt32Pair(m.valueInterner.lookup(sp("(=[p,x])")),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->step, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
    ASSERT_FALSE(Fixture::raiseEquality(ea.goalBacktrack, m, sp("p"), sp("x"), gl::NameMap::MAIN_ID, 2));
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->step, 1);
    ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 2);
}

// G: the parked source under a key is the first record of the run under
// exactly the key at exactly the scope.
TEST(goal_backtrack, parked_source_under_reads_the_first_record) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    using Fixture = gl::tests::GoalBacktrackFixture;
    ASSERT_EQ(Fixture::parkedSourceUnder(f.ea.goalBacktrack, m, sp(kSumKey), sp("main")), 0);
    f.park(kSecondSource);
    f.park(kFirstSource);
    const int32_t source = Fixture::parkedSourceUnder(f.ea.goalBacktrack, m, sp(kSumKey), sp("main"));
    ASSERT_EQ(m.valueInterner.decode(source), std::string(kFirstSource));
    const gl::NameId child = f.child();
    ASSERT_EQ(Fixture::parkedSourceUnder(f.ea.goalBacktrack, m, sp(kSumKey), gl::StrSpan(m.nameMap.decode(child))), 0);
}

// G: the filing door writes one flagged value without a chain, replays the
// first parked source and writes nothing more when filed again.
TEST(goal_backtrack, file_admission_writes_one_flagged_value) {
    const RegistryGuard guard;
    ParkFixture f;
    gl::Memory& m = f.mb;
    using Fixture = gl::tests::GoalBacktrackFixture;
    f.park(kFirstSource);
    Fixture::fileAdmission(f.ea.goalBacktrack, m, sp(kSumKey), sp("main"));
    Fixture::fileAdmission(f.ea.goalBacktrack, m, sp(kSumKey), sp("main"));
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(m.templateInterner, m.nameMap, sp(kSumKey), sp("main"), key));
    ASSERT_EQ(m.overallHashMemory.admissionMap.runLen(m.overallHashMemory.admissionMap.lookup(key)), 1);
    ASSERT_TRUE(gl::admissionKeyOnlyGoalBacktrack(m.overallHashMemory.admissionMap, key, f.arena));
    ASSERT_TRUE(f.replayed(kFirstSource));
}

// G: record keys are sorted by decoded text, then by decoded scope, and only
// the records the predicate keeps are returned.
TEST(goal_backtrack, sorted_keys_order_by_text_then_scope_and_keep_filters) {
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const int32_t later = memory.valueInterner.encode(sp("(=[p,x])"));
    const int32_t earlier = memory.valueInterner.encode(sp("(=[a,x])"));
    auto& wanted = memory.lbMemory.goalBacktrackWanted;
    gl::GoalBacktrackWanted open;
    gl::GoalBacktrackWanted retired;
    retired.retired = 1;
    wanted.insert(gl::packInt32Pair(later, static_cast<int32_t>(child)), open);
    wanted.insert(gl::packInt32Pair(later, static_cast<int32_t>(gl::NameMap::MAIN_ID)), open);
    wanted.insert(gl::packInt32Pair(earlier, static_cast<int32_t>(gl::NameMap::MAIN_ID)), retired);
    gl::tests::ProverFixture ea("FTA");
    using Fixture = gl::tests::GoalBacktrackFixture;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    int32_t n = 0;
    const int64_t* all = Fixture::sortedKeys(ea.goalBacktrack, wanted, memory.valueInterner, memory, arena, n,
        [](int32_t) { return true; });
    ASSERT_EQ(n, 3);
    const std::string scopeNames[2] = { memory.nameMap.decode(gl::NameMap::MAIN_ID), memory.nameMap.decode(child) };
    const bool mainFirst = scopeNames[0] < scopeNames[1];
    ASSERT_EQ(all[0], gl::packInt32Pair(earlier, static_cast<int32_t>(gl::NameMap::MAIN_ID)));
    ASSERT_EQ(all[1], gl::packInt32Pair(later, static_cast<int32_t>(mainFirst ? gl::NameMap::MAIN_ID : child)));
    ASSERT_EQ(all[2], gl::packInt32Pair(later, static_cast<int32_t>(mainFirst ? child : gl::NameMap::MAIN_ID)));
    int32_t openN = 0;
    const int64_t* openKeys = Fixture::sortedKeys(ea.goalBacktrack, wanted, memory.valueInterner, memory, arena, openN,
        [&](int32_t id) { return wanted.valueAt(id).retired == 0; });
    ASSERT_EQ(openN, 2);
    ASSERT_EQ(openKeys[0], all[1]);
    ASSERT_EQ(openKeys[1], all[2]);
    int32_t none = -1;
    ASSERT_TRUE(Fixture::sortedKeys(ea.goalBacktrack, wanted, memory.valueInterner, memory, arena, none,
        [](int32_t) { return false; }) == nullptr);
    ASSERT_EQ(none, 0);
}

// The own-chain floor follows a sweep that erases chains: after a removed
// rule's chain left the chain map, a search still visits the rule that
// arrives next, although the chain count fell below the old mark.
TEST(goal_backtrack, the_own_chain_floor_follows_a_sweep_that_erases_chains) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& m = ea.body;
    install(ea, kSuccessorInjective);
    const int64_t key = want(ea, "(=[p,x])", 0);
    bool marked = false;
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 2);
    gl::HashMemory& hm = m.overallHashMemory;
    const int32_t chainsBefore = hm.originals.count();
    const int32_t erasedBefore = hm.originalsErasedChains;
    gl::GlobalMemoryManager manager;
    manager.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
    gl::LbArena sets(&manager);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &dirty);
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(m, gl::JoinRuleStore::kPoolAll,
        sp(kSuccessorInjective), sp("main"), visited));
    gl::HashRuleInstaller::finishRuleRemovals(m, gArena);
    ASSERT_TRUE(hm.originalsErasedChains > erasedBefore);
    ASSERT_TRUE(hm.originals.count() < chainsBefore);
    install(ea, kAsymmetricEquality);
    ASSERT_EQ(ea.goalBacktrack.searchWanted(m, key, marked), 4);
    ASSERT_TRUE(marked);
    ASSERT_EQ(m.lbMemory.goalBacktrackWanted.find(key)->ownErasedAtMark, hm.originalsErasedChains);
}

// The store floor follows a refill of the theorem store: a search that saw
// every store chain visits nothing more, and after a refill it walks the
// store again from its first chain, also when the store's chains are fewer
// than the old mark.
TEST(goal_backtrack, the_store_floor_follows_a_refill_of_the_theorem_store) {
    gl::tests::ProverFixture ea("Peano");
    const int previousMode = gl::setTheoremStoreMode(1);
    const std::string theorem =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))";
    std::string compact = theorem;
    ea.structuralCompiler.precompileStructuralOperators(compact);
    compact = ea.structuralCompiler.compileImplicationToCompact(compact);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    int burst = 0;
    gl::TheoremStore store(ea.lbStore, ea.statementMemory, ea.integrationProcessor, ea.parameters, burst);
    store.install(ea.body, gl::StrSpan(compact));
    gl::Memory* block = ea.lbStore.create<gl::Memory>();
    block->level = 0;
    block->isActive = true;
    block->setExprKey("StoreFloorBlock");
    block->nameMap.encode(sp("main"));
    block->theoremStore = &store;
    block->theoremStoreStream = &ea.body;
    block->theoremStoreCursorBefore = 0;
    block->theoremStoreCursor = 1;
    const int32_t storeEnd = store.chainEndOfSegment(ea.body, 1);
    ASSERT_TRUE(storeEnd > 0);
    bool created = false;
    const int64_t key = ea.goalBacktrack.wantStatement(*block, sp("(in3[b,a,c,4])"), gl::NameMap::MAIN_ID, 0, created);
    bool marked = false;
    ea.goalBacktrack.searchWanted(*block, key, marked);
    ASSERT_TRUE(marked);
    ASSERT_EQ(block->lbMemory.goalBacktrackWanted.find(key)->storeChainMark, storeEnd);
    ea.goalBacktrack.searchWanted(*block, key, marked);
    ASSERT_FALSE(marked);
    ++block->theoremStoreRefills;
    ea.goalBacktrack.searchWanted(*block, key, marked);
    ASSERT_TRUE(marked);
    ASSERT_EQ(block->lbMemory.goalBacktrackWanted.find(key)->storeRefillsAtMark, block->theoremStoreRefills);
    // A mark above the refilled store's chains is no floor after a refill.
    const int32_t recordId = block->lbMemory.goalBacktrackWanted.lookup(key);
    gl::GoalBacktrackWanted record = block->lbMemory.goalBacktrackWanted.valueAt(recordId);
    record.storeChainMark = storeEnd + 5;
    block->lbMemory.goalBacktrackWanted.setValueAt(recordId, record);
    ++block->theoremStoreRefills;
    ea.goalBacktrack.searchWanted(*block, key, marked);
    ASSERT_TRUE(marked);
    ASSERT_EQ(block->lbMemory.goalBacktrackWanted.find(key)->storeChainMark, storeEnd);
    block->lbMemory.contradictionFacts.clear();
    block->overallHashMemory.releaseAllCold();
    block->lbMemory.localPremisePatterns.release();
    block->lbMemory.localDeltaPremisePatterns.release();
    ea.lbStore.destroy(block);
    store.clear();
    gl::setTheoremStoreMode(previousMode);
}

// Exp 4b: parked-witness catchers inside GoalBacktrack replace
// IntegrationProcessor::demandGoalRuleParkedWitnesses using `u_marker` heads,
// Tier-1 direct goal rules, Tier-2 one-hop helper rules (compound parks only),
// multi-firing drain without disagreement drop, late-park reviewAtPhase3End
// wake, primedForContradiction support, and negative guards.
TEST(goal_backtrack, parked_witness_catchers_tier1_tier2_drain_and_guards) {
    const char* const tier1Rule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](zzval[1,2,9,10])(>[11](in2[10,11,3])(strictOrder[1,4,9,10]))))";
    const char* const tier2GoalRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](zzval[1,2,9,10])(>[11](in2[10,11,3])(>[12](strictOrder[1,4,10,12])(strictOrder[1,4,9,10])))))";
    const char* const tier2HelperRule =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](zzval[1,2,9,10])(>[11](preorder[1,5,11,10])(strictOrder[1,4,9,11]))))";
    const int parkLevel = 0;

    // 1. markSlotScratch replacement + enabled/retireWithoutGoal on primedForContradiction.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.nameMap.encode(sp("main"));
        gl::ScratchArena& strArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope sFrame(strArena);
        const gl::ScratchString uMarked = gl::GoalBacktrack::markSlotScratch(
            strArena, sp("(in2[10,11,3])"), 1, sp("u_marker"));
        ASSERT_EQ(std::string(uMarked.data(), static_cast<std::size_t>(uMarked.size())),
            "(in2[10,u_marker,3])");

        ASSERT_FALSE(ea.goalBacktrack.enabled(m));
        m.primedForContradiction = true;
        m.setExprKey("__contradiction__!(strictOrder[1,4,9,15])");
        ASSERT_TRUE(ea.goalBacktrack.enabled(m));
        bool created = false;
        ea.goalBacktrack.wantStatement(m, sp("(strictOrder[1,4,9,15])"), gl::NameMap::MAIN_ID, 0, created);
        ASSERT_TRUE(created);
        ASSERT_FALSE(ea.goalBacktrack.retireWithoutGoal(m));
        m.primedForContradiction = false;
        ASSERT_TRUE(ea.goalBacktrack.retireWithoutGoal(m));
    }

    // 2. collectOrdinaryParkedIntegrationShapes filters flags, pi_, and u_;
    //    accepts uniquely-definable compounds; isPositiveCompoundGoalCore classifies cores.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.nameMap.encode(sp("main"));
        ASSERT_TRUE(ea.integrationProcessor.isPositiveCompoundGoalCore(sp("(preorder[1,5,marker,20])")));
        ASSERT_FALSE(ea.integrationProcessor.isPositiveCompoundGoalCore(sp("(in2[15,marker,3])")));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[15,marker,3])"), sp("(existence98[15])"),
            0, 2 | gl::kRejectedFlagDoubleMarkerOnly, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[16,marker,3])"), sp("(existence98[16])"),
            0, 2 | gl::kRejectedFlagStepValueOnly, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[pi_0,marker,3])"), sp("(existence98[pi_0])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[u_15,marker,3])"), sp("(existence98[u_15])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        ASSERT_EQ(shapes[0].arity, 4);
        ASSERT_EQ(shapes[0].markerSlot, 2);
        ASSERT_TRUE(shapes[0].isCompound);
    }

    // 3. parkedPremiseMarkerSlot positive/negative matrix + compoundOnly filter.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.nameMap.encode(sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[15,marker,3])"), sp("(existence98[15])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 2);
        gl::IntegrationProcessor::ParkedIntegrationShape arr[2] = { shapes[0], shapes[1] };
        const int32_t idx[2] = { 0, 1 };
        int32_t slot = -1;
        const gl::StrSpan good[3] = {
            sp("(AnchorFTA[u_1,2,3,u_4,5,6,7,8])"),
            sp("(zzval[u_1,2,u_9,u_15])"),
            sp("(in2[u_15,11,3])")
        };
        ASSERT_TRUE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            good, 3, 2, shapeBuf, arr, idx, 2, false, slot));
        ASSERT_EQ(slot, 1);
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            good, 3, 2, shapeBuf, arr, idx, 2, true, slot));
        const gl::StrSpan twoIsolated[2] = { sp("(AnchorFTA[u_1,2,3,u_4,5,6,7,8])"), sp("(in2[10,11,3])") };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            twoIsolated, 2, 1, shapeBuf, arr, idx, 2, false, slot));
        const gl::StrSpan repeatedIsolated[2] = { sp("(AnchorFTA[u_1,2,3,u_4,5,6,7,8])"), sp("(in2[11,11,3])") };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            repeatedIsolated, 2, 1, shapeBuf, arr, idx, 2, false, slot));
        const gl::StrSpan uPi[2] = { sp("(AnchorFTA[u_1,2,3,u_4,5,6,7,8])"), sp("(in2[u_pi_0,11,3])") };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            uPi, 2, 1, shapeBuf, arr, idx, 2, false, slot));
        const gl::StrSpan typingIn[2] = { sp("(AnchorFTA[u_1,2,3,u_4,5,6,7,8])"), sp("(in[u_15,11])") };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            typingIn, 2, 1, shapeBuf, arr, idx, 2, false, slot));
    }

    // 4. Tier-1 & Tier-2 catcher installation, multi-firing drain without
    //    disagreement drop, and late-park wake via reviewAtPhase3End.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        install(ea, tier1Rule);
        install(ea, tier2GoalRule);
        install(ea, tier2HelperRule);
        const gl::NameId gid = m.nameMap.encode(sp("(strictOrder[1,4,9,int_0_lev_1_47])"));
        m.intToBeProved.assignSet(gl::packStatementKey(gid, gl::NameMap::MAIN_ID), nullptr, 0);
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[int_0_lev_1_47,marker,3])"), sp("(existence98[int_0_lev_1_47])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));

        ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
        const std::vector<std::string> vals = catcherValues(m, gl::JoinRuleStore::kPoolAll);
        bool sawTier1Val = false;
        bool sawTier2Val = false;
        for (const std::string& v : vals) {
            if (v.rfind("(in2[u_int_0_lev_1_47,u_marker,", 0) == 0) sawTier1Val = true;
            if (v.rfind("(preorder[u_1,", 0) == 0 && v.find(",u_marker,") != std::string::npos) sawTier2Val = true;
        }
        ASSERT_TRUE(sawTier1Val);
        ASSERT_TRUE(sawTier2Val);

        // Drain two distinct firings from the Tier-1 catcher (one parked, one unparked):
        // no disagreement drop, parked one wakes immediately, unparked one waits (`value == 0`).
        gl::RuleOwner t1Owner = 0;
        bool sawTier2Identity = false;
        for (int32_t c = 1; c <= m.lbMemory.goalBacktrackCatchers.count(); ++c) {
            const gl::RuleOwner cand = m.lbMemory.goalBacktrackCatchers.keyAt(c);
            const std::string dec = m.ruleInterner.decode(static_cast<int32_t>(static_cast<uint64_t>(cand) >> 32));
            if (dec.find("(in2[u_int_0_lev_1_47,u_marker,3])") != std::string::npos) t1Owner = cand;
            if (dec.find("(preorder[u_1,5,u_marker,10])") != std::string::npos) sawTier2Identity = true;
        }
        ASSERT_NE(t1Owner, 0);
        ASSERT_TRUE(sawTier2Identity);
        const std::string ownerText = m.ruleInterner.decode(
            static_cast<int32_t>(static_cast<uint64_t>(t1Owner) >> 32));
        const std::string prefix = gl::HashRuleInstaller::kGoalBacktrackCatcherOwnerPrefix;
        const std::string actualIdentity = ownerText.substr(prefix.size());
        const gl::NameId idId = m.ruleInterner.encode(gl::StrSpan(actualIdentity));

        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const gl::Ordis2DemandRecord r1 = catcherRecord(
            pages, "(in2[int_0_lev_1_47,marker,3])", "main", idId, gl::NameMap::MAIN_ID);
        const gl::Ordis2DemandRecord r2 = catcherRecord(
            pages, "(in2[77,marker,3])", "main", idId, gl::NameMap::MAIN_ID);
        m.admissionKeysOrdis2 = { r1, r2 };
        m.mutatedThisBurst = false;
        ea.goalBacktrack.drainCatcherFirings(m);
        m.admissionKeysOrdis2.clear();
        pages.seal();
        pages.freePages();
        ASSERT_TRUE(m.mutatedThisBurst);
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.find(t1Owner)->spent, 0);
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.valueAt(1).value, 0);

        // Once the unparked key arrives, reviewAtPhase3End wakes it and clears the waiting row.
        ASSERT_FALSE(ea.goalBacktrack.reviewAtPhase3End(m));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[77,marker,3])"), sp("(existence98[77])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 2);
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 0);
    }

    // 5. Negative Test-witness guard in tryServeParkedIntegrationWitness.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.nameMap.encode(sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[test_level_1_47,marker,3])"), sp("(existence98[test_level_1_47])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        bool settled = false;
        ASSERT_FALSE(ea.integrationProcessor.tryServeParkedIntegrationWitness(
            m, sp("(in2[test_level_1_47,marker,3])"), gl::NameMap::MAIN_ID, sp("main"), 1, settled));
        ASSERT_FALSE(settled);
    }

    // 6. Single-premise (premiseN == 1) ordinary compound parked witness rule serves
    //    directly in searchParkedCatchers; atomic double-marker parks are rejected
    //    by collectOrdinaryParkedIntegrationShapes.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        const char* const singlePremRule =
            "(>[9](preorder[u_1,u_5,9,u_20])(strictOrder[u_1,u_4,u_7,u_20]))";
        install(ea, singlePremRule);
        const gl::NameId gid = m.nameMap.encode(sp("(strictOrder[1,4,7,20])"));
        m.intToBeProved.assignSet(gl::packStatementKey(gid, gl::NameMap::MAIN_ID), nullptr, 0);
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        // Atomic park with double-marker flag is rejected by the compound shape collector.
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[44,marker,3])"), sp("(existence97[44])"),
            0, 2 | gl::kRejectedFlagDoubleMarkerOnly, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        ASSERT_TRUE(shapes[0].isCompound);
        ASSERT_EQ(shapes[0].markerSlot, 2);

        const gl::IntegrationProcessor::ParkedIntegrationShape arr[1] = { shapes[0] };
        const int32_t idx[1] = { 0 };
        int32_t slot = -1;
        const gl::StrSpan onePrem[1] = { sp("(preorder[u_1,u_5,9,u_20])") };
        ASSERT_TRUE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            onePrem, 1, 0, shapeBuf, arr, idx, 1, true, slot));
        ASSERT_EQ(slot, 2);

        // Positive: seedAndSearch serves the single-premise parked witness directly (mail grows).
        ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);

        // Negative: already admitted or settled witness does not re-serve on repeat.
        ASSERT_FALSE(ea.goalBacktrack.seedAndSearch(m));
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);
    }

    // 7. Compound uniquely-definable parked shapes (`isUniqDef == true`) are restricted
    //    to Tier-2 (`compoundOnly == true`) matches with all non-marker slots and all
    //    non-anchor side premises fully grounded (`u_`-prefixed).
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "uniqComp", /*uniquelyDefinable=*/true);
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(uniqComp[2,9,5,marker])"), sp("(existence96[9])"),
            0, 2 | gl::kRejectedFlagDoubleMarkerOnly, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        ASSERT_TRUE(shapes[0].isCompound);
        ASSERT_TRUE(shapes[0].isUniqDef);
        ASSERT_EQ(shapes[0].markerSlot, 3);

        const gl::IntegrationProcessor::ParkedIntegrationShape arr[1] = { shapes[0] };
        const int32_t idx[1] = { 0 };
        int32_t slot = -1;

        // Negative: Tier 1 (`compoundOnly == false`) rejects isUniqDef even when fully grounded.
        const gl::StrSpan groundedWithAnchor[3] = {
            sp("(AnchorFTA[u_1,u_2,u_3,u_4,u_5,6,7,8])"),
            sp("(in[u_9,u_1])"),
            sp("(uniqComp[u_2,u_9,u_5,10])")
        };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            groundedWithAnchor, 3, 2, shapeBuf, arr, idx, 1, /*compoundOnly=*/false, slot));

        // Positive: Tier 2 (`compoundOnly == true`, `allowUniqDef == true`) accepts fully-grounded non-marker slots
        // and non-anchor side premises, even alongside an AnchorFTA with bare anchor slots.
        ASSERT_TRUE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            groundedWithAnchor, 3, 2, shapeBuf, arr, idx, 1, /*compoundOnly=*/true, slot, /*allowUniqDef=*/true));
        ASSERT_EQ(slot, 3);

        // Negative: Tier 2 rejects when a non-marker slot holds a bare variable shared with a side premise.
        const gl::StrSpan sharedNonMarkerVar[2] = {
            sp("(in[9,u_1])"),
            sp("(uniqComp[u_2,9,u_5,10])")
        };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            sharedNonMarkerVar, 2, 1, shapeBuf, arr, idx, 1, /*compoundOnly=*/true, slot, /*allowUniqDef=*/true));

        // Negative: Tier 2 rejects when a non-anchor side premise holds a bare variable.
        const gl::StrSpan bareSidePremise[2] = {
            sp("(in[9,u_1])"),
            sp("(uniqComp[u_2,u_9,u_5,10])")
        };
        ASSERT_FALSE(gl::GoalBacktrack::parkedPremiseMarkerSlot(
            bareSidePremise, 2, 1, shapeBuf, arr, idx, 1, /*compoundOnly=*/true, slot, /*allowUniqDef=*/true));
    }

    // 8a. Single-premise (premiseN == 1) waiting-record (value == 0) fallback and
    //     late-park wake through reviewAtPhase3End.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        install(ea, "(>[9](preorder[u_1,u_5,9,u_20])(strictOrder[u_1,u_4,u_7,u_20]))");
        const gl::NameId gid = m.nameMap.encode(sp("(strictOrder[1,4,7,20])"));
        m.intToBeProved.assignSet(gl::packStatementKey(gid, gl::NameMap::MAIN_ID), nullptr, 0);
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,99])"), sp("(existence99[99])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 0);
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.count(), 1);
        ASSERT_EQ(m.lbMemory.goalBacktrackWaiting.valueAt(1).value, 0);

        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        ASSERT_TRUE(ea.goalBacktrack.reviewAtPhase3End(m));
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);
    }

    // 8b. End-to-end Tier-2 seedAndSearch with a compound isUniqDef == true shape:
    //     rejects the Tier-1 direct rule and installs only the Tier-2 helper catcher.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "uniqComp", /*uniquelyDefinable=*/true);
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        m.nameMap.encode(sp("main"));
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(uniqComp[2,9,5,marker])"), sp("(existence96[9])"),
            0, 2 | gl::kRejectedFlagDoubleMarkerOnly, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        install(ea, "(>[9,10](preorder[u_1,u_5,9,10])(strictOrder[u_1,u_4,u_7,10]))");
        install(ea, "(>[11,12](in[u_9,u_1])(>[](uniqComp[u_2,u_9,u_5,11])(preorder[u_1,u_5,12,u_20])))");
        install(ea, "(>[11](in[u_10,u_1])(>[](uniqComp[u_2,u_9,u_5,11])(strictOrder[u_1,u_4,u_7,u_20])))");
        const gl::NameId gid = m.nameMap.encode(sp("(strictOrder[1,4,7,20])"));
        m.intToBeProved.assignSet(gl::packStatementKey(gid, gl::NameMap::MAIN_ID), nullptr, 0);
        ASSERT_TRUE(ea.goalBacktrack.seedAndSearch(m));
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 1);
        const int64_t catcherKey = m.lbMemory.goalBacktrackCatchers.keyAt(1);
        const int32_t ownerTextId = static_cast<int32_t>(static_cast<uint64_t>(catcherKey) >> 32);
        const gl::StrSpan catcherView = m.ruleInterner.decodeView(ownerTextId);
        const std::string catcherText(catcherView.ptr, static_cast<std::size_t>(catcherView.len));
        ASSERT_TRUE(catcherText.find("(in[u_9,u_1])") != std::string::npos);
        ASSERT_TRUE(catcherText.find("(in[u_10,u_1])") == std::string::npos);
    }
}

// Direct coverage for GoalBacktrack::searchParkedCatchers (positive install,
// single-premise direct serve, negative early-return preconditions) and
// shared persistent `u_marker` catcher handoff on GoalBacktrack::retireWanted.
TEST(goal_backtrack, search_parked_catchers_direct_and_shared_handoff) {
    const int parkLevel = 0;

    // 1. Negative early-return preconditions on searchParkedCatchers.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        const gl::NameId closedId = m.nameMap.encodePush(mainId, sp("closed_spc"));
        const gl::NameId contraId = m.nameMap.encodePush(mainId, sp("contradiction_(strictOrder[1,4,10,20])"));
        ASSERT_TRUE(gl::ScopeSyntax::isContradictionScope(m.nameMap, contraId));
        m.intValidityNamesToFilter.mint(closedId);

        install(ea, "(>[8,9](preorder[u_1,u_5,9,u_20])(strictOrder[u_1,u_4,8,u_20]))");
        install(ea, "(>[9](preorder[u_1,u_5,9,u_20])(in[u_1,u_2]))");
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        const gl::IntegrationProcessor::ParkedIntegrationShape arr[1] = { shapes[0] };

        bool created = false;
        const int64_t compMain = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,7,20])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, compMain, shapeBuf, arr, 0), 0);

        const int64_t step1Key = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,8,20])"), mainId, 1, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, step1Key, shapeBuf, arr, 1), 0);

        const int64_t closedKey = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,9,20])"), closedId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, closedKey, shapeBuf, arr, 1), 0);

        const int64_t contraKey = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,10,20])"), contraId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, contraKey, shapeBuf, arr, 1), 0);

        const int64_t nonCompKey = ea.goalBacktrack.wantStatement(
            m, sp("(in[1,2])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, nonCompKey, shapeBuf, arr, 1), 0);

        const int64_t retiredKey = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,11,20])"), mainId, 0, created);
        ea.goalBacktrack.retireWanted(m, retiredKey);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, retiredKey, shapeBuf, arr, 1), 0);
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 0);

        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, compMain, shapeBuf, arr, 1), 1);
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);
    }

    // 2. Positive single-premise direct serve via searchParkedCatchers directly.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        install(ea, "(>[9](preorder[u_1,u_5,9,u_20])(strictOrder[u_1,u_4,u_7,u_20]))");
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(preorder[1,5,marker,20])"), sp("(existence99[20])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        const gl::IntegrationProcessor::ParkedIntegrationShape arr[1] = { shapes[0] };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,7,20])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arr, 1), 1);
        ASSERT_EQ(m.sameIterationInternalMail.statements_.count(), 1);
    }

    // 3. Positive Tier-1 install + shared persistent u_marker catcher handoff on retireWanted.
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        const gl::NameId mainId = m.nameMap.encode(sp("main"));
        // Two distinct open step-0 compound goals yield the identical u_marker catcher text.
        install(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                    "(>[9,10,11](in2[10,11,3])(strictOrder[1,4,9,10])))");
        ea.rejectedSources.updateRejectedMapIntegration(
            sp("(in2[10,marker,3])"), sp("(existence98[10])"),
            0, 2, &parkLevel, 1, m.overallHashMemory, m, sp("main"));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        gl::PagedVector<gl::IntegrationProcessor::ParkedIntegrationShape> shapes(&gArena, &dirty);
        ea.integrationProcessor.collectOrdinaryParkedIntegrationShapes(m, shapeBuf, shapes);
        ASSERT_EQ(shapes.size(), 1);
        const gl::IntegrationProcessor::ParkedIntegrationShape arr[1] = { shapes[0] };

        bool created = false;
        const int64_t goalA = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,7,10])"), mainId, 0, created);
        const int64_t goalB = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,8,10])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, goalA, shapeBuf, arr, 1), 1);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, goalB, shapeBuf, arr, 1), 0);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.count(), 1);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(1).wanted, goalA);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(1).spent, 0);

        // Retiring goalA hands off the live u_marker catcher to goalB instead of spending it.
        ea.goalBacktrack.retireWanted(m, goalA);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(1).spent, 0);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(1).wanted, goalB);

        // Retiring goalB (last open step-0 compound goal at main) spends the catcher.
        ea.goalBacktrack.retireWanted(m, goalB);
        ASSERT_EQ(m.lbMemory.goalBacktrackCatchers.valueAt(1).spent, 1);
    }
}

// D-1254: For Tier-2 `isUniqDef` parked shapes in `GoalBacktrack::searchParkedCatchers`,
// anchored outer rules require every non-anchor sibling to be signed flat, no reflexive
// disequality, every ground sibling known at or above the goal scope (via
// `IntegrationProcessor::elementKnownAtOrAbove`), exactly one positive non-typing open
// premise, and every open binary `in[v, u_S]` typing variable covered by that sole
// open premise; unanchored outer rules without a reflexive disequality remain eligible.
TEST(goal_backtrack, search_parked_catchers_uniq_def_anchored_single_open_gate) {
    const int lv[1] = { 0 };

    auto makeUniqDefFixture = [&](gl::tests::ProverFixture& ea, gl::NameId& mainId) {
        ea.parameters.trackHistory = false;
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzuniq"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])" }, "(zzuniq[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzwrap"] =
            gl::LogicalEntity("existence", { "(in[1,u_1])", "(in[1,u_2])" }, "(zzwrap[u_1,u_2,u_3])", 3);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        gl::Memory& m = ea.body;
        m.isActive = true;
        m.level = 0;
        mainId = m.nameMap.encode(sp("main"));
        // Substituting 10 -> u_20, 11 -> u_4 yields ground side premise (in[u_20,u_4])
        // and isolated marker slot 1 on (zzuniq[u_20,12]), installing 1 catcher.
        install(ea, "(>[9,10,11,12](in[10,11])(>[](zzuniq[10,12])(zzwrap[9,10,11])))");
    };

    auto makeZzuniqShape = [](gl::PagedVector<char>& shapeBuf, bool isUniqDef) {
        gl::IntegrationProcessor::ParkedIntegrationShape sh{};
        sh.scopeId = gl::NameMap::MAIN_ID;
        sh.arity = 2;
        sh.markerSlot = 1;
        sh.isCompound = true;
        sh.isUniqDef = isUniqDef;
        sh.predOff = static_cast<int32_t>(shapeBuf.size());
        sh.predLen = 6;
        for (const char ch : std::string("zzuniq")) shapeBuf.push_back(ch);
        return sh;
    };

    // 1. Anchored rule with two open non-typing premises rejects `isUniqDef` Tier-2 install,
    //    while the identical plain (`isUniqDef = false`) shape installs 1 catcher.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](zzwrap[9,10,4])(>[](in2[9,10,3])(strictOrder[1,4,10,11]))))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        const gl::IntegrationProcessor::ParkedIntegrationShape arrPlain[1] = {
            makeZzuniqShape(shapeBuf, false)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrPlain, 1), 1);
    }

    // 2. Anchored single-open rule requires ground sibling known via elementKnownAtOrAbove
    //    and covered typing variable `in[v, u_S]`.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in[10,1])(>[](in[9,1])(>[](zzwrap[9,10,4])(strictOrder[1,4,10,11])))))");
        // Direct negative check for IntegrationProcessor::elementKnownAtOrAbove.
        ASSERT_FALSE(ea.integrationProcessor.elementKnownAtOrAbove(sp("(in[20,1])"), mainId, m));
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,20,30])"), mainId, 0, created);
        // Ground sibling (in[20,1]) not yet known -> rejected.
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        // Seed (in[20,1]) -> direct positive check for elementKnownAtOrAbove and accepted install.
        ea.statementMemory.addExprToMemoryBlock(sp("(in[20,1])"), m, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        ASSERT_TRUE(ea.integrationProcessor.elementKnownAtOrAbove(sp("(in[20,1])"), mainId, m));
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 1);
    }

    // 3a. Anchored rule with uncovered typing variable 12 rejects `isUniqDef`,
    //     while the plain shape still installs 1 catcher.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11,12](in[12,1])(>[](zzwrap[9,10,4])(strictOrder[1,4,10,11]))))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        const gl::IntegrationProcessor::ParkedIntegrationShape arrPlain[1] = {
            makeZzuniqShape(shapeBuf, false)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrPlain, 1), 1);
    }

    // 3b. Anchored rule with reflexive disequality !(=[10,10]) rejects `isUniqDef`,
    //     while the plain shape still installs 1 catcher.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11]!(=[10,10])(>[](zzwrap[9,10,4])(preorder[1,4,10,11]))))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        const gl::IntegrationProcessor::ParkedIntegrationShape arrPlain[1] = {
            makeZzuniqShape(shapeBuf, false)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(preorder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrPlain, 1), 1);
    }

    // 4. Unanchored local rule with two open premises and no reflexive disequality
    //    remains exempt from the anchored single-open restriction and installs 1 catcher.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea, "(>[1,3,4,9,10,11](zzwrap[9,10,4])(>[](in2[9,10,3])(strictOrder[1,4,10,11])))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 1);
    }

    // 4b. Unanchored rule with reflexive disequality !(=[10,10]) isolates `hasReflDiseq`:
    //     neither `elementKnownAtOrAbove` nor `openNonTypingCount` runs on unanchored rules,
    //     so `arrUniq` returns 0 solely because of `hasReflDiseq` while `arrPlain` returns 1.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        install(ea, "(>[1,3,4,9,10,11]!(=[10,10])(>[](zzwrap[9,10,4])(preorder[1,4,10,11])))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        const gl::IntegrationProcessor::ParkedIntegrationShape arrPlain[1] = {
            makeZzuniqShape(shapeBuf, false)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(preorder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrPlain, 1), 1);
    }

    // 5. Duplicate Tier-2 query OR-ing: a rejecting anchored rule inserted first records
    //    `allowUniqDef = false`, and an accepting anchored single-open rule yielding the
    //    identical Tier-2 query `(zzwrap[9,u_20,u_4])` upgrades it to `allowUniqDef = true`.
    {
        gl::tests::ProverFixture ea("FTA");
        gl::NameId mainId = 0;
        makeUniqDefFixture(ea, mainId);
        gl::Memory& m = ea.body;
        ea.statementMemory.addExprToMemoryBlock(sp("(in[20,1])"), m, -1, 0,
            lv, 1, gl::TransientOrigin{}, -1, -1, sp("main"), false);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](zzwrap[9,10,4])(>[](in2[9,10,3])(strictOrder[1,4,10,11]))))");
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(gArena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<char> shapeBuf(&gArena, &dirty);
        const gl::IntegrationProcessor::ParkedIntegrationShape arrUniq[1] = {
            makeZzuniqShape(shapeBuf, true)
        };
        bool created = false;
        const int64_t wanted = ea.goalBacktrack.wantStatement(
            m, sp("(strictOrder[1,4,20,30])"), mainId, 0, created);
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 0);
        install(ea,
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in[10,1])(>[](in[9,1])(>[](zzwrap[9,10,4])(strictOrder[1,4,10,11])))))");
        ASSERT_EQ(ea.goalBacktrack.searchParkedCatchers(m, wanted, shapeBuf, arrUniq, 1), 1);
    }
}
