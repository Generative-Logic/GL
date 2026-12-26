/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for integration trial scopes
///        (D-481).
///
/// @details
/// A gated integration admission is made first in its own trial scope
/// `<parent>_boundary_integration_<names>`, named by the witnesses it mints,
/// where they only fire and join equality classes; once the gate elements of
/// every new name are known there, the parent admits the recorded witnesses
/// under the same names with the recorded expressions, and the trial scope is
/// wiped. Covers the scope classifier, the trial-record lifecycle across scope
/// wipes, the gate predicate, trial opening, the restrictions inside a trial
/// and promotion. The disintegration-level cases of the witness-link gate
/// (D-529) share this fixture; its helper-level cases
/// are in `test_witness_link_gate.cpp`.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "structural_compiler_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "integration_processor_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "rejected_source_replay_fixture.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../prover.hpp"
#include "../compiler.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {
    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief An open trial record at @p trialScope with one gate.
    gl::IntegrationTrialRec openTrial(gl::NameId trialScope, gl::NameId gate) {
        gl::IntegrationTrialRec trial;
        trial.trialScope = trialScope;
        trial.source = 40;
        trial.groupCount = 1;
        trial.groupEnd[0] = 1;
        trial.gates[0] = gate;
        return trial;
    }

    /// @brief A block with the one-witness existence `existence96`, whose
    ///        witness `w` has an operator fact `in3[u_2,u_3,w,u_4]`, and
    ///        helpers for demands, parks and wakes on its marker template.
    struct TrialFixture {
        gl::tests::ProverFixture analyzer{"Peano"};
        gl::Memory memory;
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        std::string source = "(existence96[1,2,3,4])";
        std::string marker = "(in3[2,3,marker,4])";
        int levels[2] = {0, 2};

        TrialFixture() {
            gl::CompiledDefinitionFixture::operators(analyzer.definitions).clear();
            gl::CompiledDefinitionFixture::operators(analyzer.definitions).insert("in3");
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence96"] =
                gl::LogicalEntity("existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"},
                    "(existence96[u_1,u_2,u_3,u_4])", 4);
            analyzer.supportingRuleCompiler.compileDisintegrationPackages();
            analyzer.parameters.trackHistory = true;
            memory.level = 2;
            memory.nameMap.encode(sp("main"));
        }

        /// @brief Make the source `existence97[1,2,3,4]`: a witness `v` with
        ///        `in[v,u_1]` and the nested existence `existence98`, whose
        ///        witness `w` has the route-3 constituent `in3[u_2,u_3,w,u_4]`
        ///        and the fact `in2[v,w,u_2]` relating it to `v`.
        void defineNestedSource() {
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence97"] =
                gl::LogicalEntity("existence", {"(in[v,u_1])", "(existence98[v,u_2,u_3,u_4])"},
                    "(existence97[u_1,u_2,u_3,u_4])", 4);
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence98"] =
                gl::LogicalEntity("existence", {"(in3[u_2,u_3,w,u_4])", "(in2[u_1,w,u_2])"},
                    "(existence98[u_1,u_2,u_3,u_4])", 4);
            analyzer.supportingRuleCompiler.compileDisintegrationPackages();
            source = "(existence97[1,2,3,4])";
        }

        /// @brief Make the source `existence93[1,2,3,4,5]`: a witness `w`
        ///        with the route-3 constituent `in3[u_2,u_3,w,u_4]` and the
        ///        other part `in2[u_1,w,u_5]`, which links `w` to `u_1` (a
        ///        number like `w`; `u_5` is a function) for the witness-link
        ///        gate (D-529).
        void defineLinkedSource() {
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence93"] =
                gl::LogicalEntity("existence", {"(in3[u_2,u_3,w,u_4])", "(in2[u_1,w,u_5])"},
                    "(existence93[u_1,u_2,u_3,u_4,u_5])", 5);
            analyzer.supportingRuleCompiler.compileDisintegrationPackages();
            source = "(existence93[1,2,3,4,5])";
        }

        /// @brief Make the source `existence94[1,2,3,4,5]`: a witness `v`
        ///        with `in[v,u_1]` and the nested existence `existence95`,
        ///        whose witness `w` has the route-3 constituent
        ///        `in3[u_2,u_3,w,u_4]` and the fact `in2[v,w,u_5]` relating it
        ///        to `v`. Every argument keeps one definition set (`u_5` is a
        ///        function), as the typing of an induction step block
        ///        requires.
        void defineTypedNestedSource() {
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence94"] =
                gl::LogicalEntity("existence", {"(in[v,u_1])", "(existence95[v,u_2,u_3,u_4,u_5])"},
                    "(existence94[u_1,u_2,u_3,u_4,u_5])", 5);
            gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence95"] =
                gl::LogicalEntity("existence", {"(in3[u_2,u_3,w,u_4])", "(in2[u_1,w,u_5])"},
                    "(existence95[u_1,u_2,u_3,u_4,u_5])", 5);
            analyzer.supportingRuleCompiler.compileDisintegrationPackages();
            source = "(existence94[1,2,3,4,5])";
        }

        /// @brief Mint the scope `<parent>_boundary_<payload>` and initialize
        ///        its canonical state; returns its name.
        std::string scope(gl::NameId parent, const char* payload) {
            const gl::NameId id = memory.nameMap.encodePush(parent, sp(payload));
            analyzer.canonicalizer.initializeCanonicalScope(memory, id);
            return memory.nameMap.decode(id);
        }

        /// @brief An integration demand on the marker template at @p at.
        void demand(const std::string& at) {
            memory.overallHashMemory.admissionSetIntegration.mint(
                gl::mintTemplateKey(memory.templateInterner, memory.nameMap, marker, at));
        }

        /// @brief Disintegrate the source at @p at; returns whether every
        ///        construction group is covered.
        bool disintegrate(const std::string& at, bool forced, gl::DisintProducts& output) {
            return analyzer.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0,
                forced, gl::StrSpan(at), output, true, false, levels, 2, true);
        }

        /// @brief Park the source's integration construction at @p at
        ///        (`main` by default); returns the park key.
        int64_t park(const std::string& at = std::string("main")) {
            analyzer.rejectedSources.updateRejectedMapIntegration(gl::StrSpan(marker), gl::StrSpan(source),
                0, 2, levels, 2, memory.overallHashMemory, memory, gl::StrSpan(at), nullptr, 0, 0);
            return gl::mintTemplateKey(memory.templateInterner, memory.nameMap, marker, at);
        }

        /// @brief Wake the parked integration constructions for a demand at
        ///        @p at.
        void wake(const std::string& at) {
            analyzer.rejectedSourceReplay.revisitRejectedIntegration2(gl::StrSpan(marker), memory,
                gl::StrSpan(at));
        }

        /// @brief The trial record key of the source at `main`.
        int64_t trialKey() {
            return gl::packOriginKey(analyzer.rejectedSources.canonicalExistenceId(memory,
                gl::StrSpan(source), gl::NameMap::MAIN_ID), gl::NameMap::MAIN_ID);
        }

        /// @brief The source arrives at @p at (`main` by default) through the
        ///        deposit door as a local statement, so it is known there with
        ///        its levels and history.
        void depositLocal(const std::string& at = std::string("main")) {
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(source), memory, 0, 1, levels, 2,
                gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0},
                -1, -1, gl::StrSpan(at), false);
        }

        /// @brief The receipt state of the source's construction at @p at.
        int32_t receipt(const std::string& at) {
            const int32_t* state = memory.existenceReplays.find(gl::packOriginKey(
                memory.nameMap.encode(gl::StrSpan(source)), memory.nameMap.encode(gl::StrSpan(at))));
            return state == nullptr ? 0 : *state;
        }

        /// @brief Run one ordinary absorb of the internal mail.
        void absorb() {
            analyzer.logicBlockOperations.standardProcessing(memory, nullptr,
                memory.sameIterationInternalMail, memory.nextIterationInternalMail, -1);
        }
    };

    /// @brief One entity of a marked integration instruction (tests only).
    struct EntitySpec {
        const char* category;
        std::string signature;
        int32_t arity;
        std::vector<std::string> elements;
    };

    /// @brief File the marked integration instruction made of @p entities
    ///        under @p key at @p scope (`main` by default), with the path
    ///        list @p pathList (empty for none, D-529) and the marked goal
    ///        @p markedGoal.
    void fileEntities(gl::Memory& m, const std::string& key, const std::vector<EntitySpec>& entities,
                      const std::string& pathList = std::string(), const std::string& scope = std::string("main"),
                      const std::string& markedGoal = std::string("(goal54[1,2,3,4,5,6])")) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        for (const EntitySpec& entity : entities) {
            const int32_t mark = wi.elemMark();
            for (const std::string& element : entity.elements) wi.addElement(gl::StrSpan(element));
            wi.commitEntity(sp(entity.category), gl::StrSpan(entity.signature), sp(""), entity.arity, mark);
        }
        // By default the root goal is distinct from the existence entity, as
        // in a real instruction (fold over its inner existence).
        wi.setMarkedGoal(gl::StrSpan(markedGoal));
        wi.setGoal(gl::StrSpan(markedGoal));
        wi.setPathVariables(gl::StrSpan(pathList));
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, key, scope);
        gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
        entries.buildFromCold(m.overallHashMemory.admissionMapIntegration, pk);
        entries.findOrEmplaceWork(wi, m.valueInterner);
        entries.writeToCold(m.overallHashMemory.admissionMapIntegration, pk);
    }

    /// @brief The entities of the instruction `fileInstruction` files: an
    ///        existence listing @p key with the and side `and56`, whose
    ///        elements are @p andElements; a nonempty @p nestedElements adds
    ///        the and `and57[u_5,marker]` with those elements.
    std::vector<EntitySpec> instructionEntities(const std::string& key,
                                                const std::vector<std::string>& andElements,
                                                const std::vector<std::string>& nestedElements) {
        std::vector<EntitySpec> entities = {
            { "existence", "(existence55[u_2,u_3,u_4,u_5,u_6])", 5, { key, "(and56[u_5,u_6,marker])" } },
            { "and", "(and56[u_5,u_6,marker])", 3, andElements } };
        if (!nestedElements.empty()) entities.push_back({ "and", "(and57[u_5,marker])", 2, nestedElements });
        return entities;
    }

    /// @brief File a marked integration instruction under @p key at `main`:
    ///        the entities of `instructionEntities`.
    void fileInstruction(gl::Memory& m, const std::string& key,
                         const std::vector<std::string>& andElements,
                         const std::vector<std::string>& nestedElements = {}) {
        fileEntities(m, key, instructionEntities(key, andElements, nestedElements));
    }

    /// @brief The entities of an instruction whose key existence has the
    ///        existence `existence59` beside @p key; its bound variable
    ///        @p bound is filled through `in2[<bound>,marker,u_2]` and its and
    ///        side `and60` carries @p gateElements.
    std::vector<EntitySpec> coadmissionEntities(const std::string& key,
                                                const std::vector<std::string>& gateElements,
                                                const std::string& bound) {
        return {
            { "existence", "(existence55[u_2,u_3,u_4,u_5,u_6])", 5, { key, "(existence59[u_2,u_5,u_6,marker])" } },
            { "existence", "(existence59[u_2,u_5,u_6,marker])", 4,
                { "(in2[" + bound + ",marker,u_2])", "(and60[u_5,u_6," + bound + "])" } },
            { "and", "(and60[u_5,u_6," + bound + "])", 3, gateElements } };
    }

    /// @brief File, under @p key at `main`, the instruction of
    ///        `coadmissionEntities` with the bound variable `pi_1`.
    void fileCoadmissionInstruction(gl::Memory& m, const std::string& key,
                                    const std::vector<std::string>& gateElements) {
        fileEntities(m, key, coadmissionEntities(key, gateElements, "pi_1"));
    }

    /// @brief Register the entities of a hand-built instruction as registry
    ///        entities carrying their compiled integration sets.
    ///
    /// @details
    /// Production instructions are instantiated from the registry, and Case B
    /// of `prepareIntegrationCore2` takes a table entity's integration set
    /// from the registry entity of its name
    /// (D-503). A test whose admission commits
    /// a hand-built instruction registers it first: the arguments of each
    /// table signature become the tokens `u_1`.. in order, and the one other
    /// argument of an existence's elements becomes its witness `1`. An
    /// implication an element names that the registry lacks is registered as
    /// `in[u_1,u_2]` implies `in[u_2,u_1]`; one the registry holds must have
    /// the element's arity. The counters move past the
    /// hand-picked numbers, so the compacts minted next take fresh names; the
    /// sets are compiled by the production compiler once every entity is in
    /// place.
    void registerTableEntities(gl::tests::ProverFixture& analyzer, const std::vector<EntitySpec>& entities) {
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
        std::vector<std::string> names;
        for (const EntitySpec& entity : entities) {
            const std::string category = entity.category;
            assert((category == "and" || category == "existence")
                && "registerTableEntities: an instruction lists and and existence entities");
            const std::string tableSignature = entity.signature;
            const std::string name = tableSignature.substr(1, tableSignature.find('[') - 1);
            const std::vector<std::string> tableArgs = ce::getArgs(tableSignature);
            assert(static_cast<int32_t>(tableArgs.size()) == entity.arity);
            std::map<std::string, std::string> tokens;
            std::string signature = "(" + name + "[";
            for (std::size_t i = 0; i < tableArgs.size(); ++i) {
                tokens[tableArgs[i]] = "u_" + std::to_string(i + 1);
                signature += (i == 0 ? "" : ",") + tokens[tableArgs[i]];
            }
            signature += "])";
            int32_t witnesses = 0;
            for (const std::string& element : entity.elements) {
                for (const std::string& argument : ce::getArgs(element)) {
                    if (tokens.count(argument) != 0) continue;
                    tokens[argument] = "1";
                    ++witnesses;
                }
            }
            assert(witnesses == (category == "existence" ? 1 : 0)
                && "registerTableEntities: an existence binds one witness, an and none");
            std::vector<std::string> elements;
            for (const std::string& element : entity.elements) {
                elements.push_back(ce::replaceKeysInString(element, tokens));
                const std::string core = element.substr(1, element.find('[') - 1);
                if (core.rfind("implication", 0) != 0) continue;
                const auto known = compiled.find(core);
                if (known != compiled.end()) {
                    assert(ce::getArgs(known->second.signature).size() == ce::getArgs(element).size()
                        && "registerTableEntities: an element names a registry implication of another arity");
                    continue;
                }
                assert(ce::getArgs(element).size() == 2 && "registerTableEntities: a binary implication");
                compiled[core] = gl::LogicalEntity("implication", { "(in[u_1,u_2])", "(in[u_2,u_1])" },
                    "(" + core + "[u_1,u_2])", 2);
            }
            compiled[name] = gl::LogicalEntity(category, elements, signature, entity.arity);
            names.push_back(name);
        }
        int* counters[] = { &gl::CompiledDefinitionFixture::implCounter(analyzer.definitions),
            &gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions),
            &gl::CompiledDefinitionFixture::andCounter(analyzer.definitions),
            &gl::CompiledDefinitionFixture::orCounter(analyzer.definitions) };
        for (int* counter : counters) *counter = std::max(*counter, 1000);
        for (const std::string& name : names) analyzer.integrationRuleCompiler.compileIntegrationImplications(name);
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    }

    /// @brief File the instruction of `instructionEntities` under @p key at
    ///        `main` with its entities registered (`registerTableEntities`),
    ///        for a test whose admission commits it; @p pathList as in
    ///        `fileEntities`.
    void fileRegisteredInstruction(gl::tests::ProverFixture& analyzer, gl::Memory& m, const std::string& key,
                                   const std::vector<std::string>& andElements,
                                   const std::string& pathList = std::string()) {
        const std::vector<EntitySpec> entities = instructionEntities(key, andElements, {});
        registerTableEntities(analyzer, entities);
        fileEntities(m, key, entities, pathList);
    }

    /// @brief The values recorded under the first instruction of @p key at
    ///        `main` (the witnesses the instruction was committed for).
    int32_t committedValues(gl::Memory& m, const std::string& key) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, key, std::string("main"));
        gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
        entries.buildFromCold(m.overallHashMemory.admissionMapIntegration, pk);
        assert(entries.entries.size() > 0);
        return entries.entries[0].valCount;
    }

    /// The route-3 key of TrialFixture's witness constituent `in3[2,3,w,4]`.
    const std::string kTrialKey = "(in3[u_2,u_3,marker,u_4])";

    /// @brief The witnesses @p trial lists, in slot order; their slot
    ///        ordinals below the trial slot go to @p ordinals when given.
    std::vector<std::string> trialWitnesses(gl::Memory& m, const gl::IntegrationTrialRec& trial,
                                            std::vector<int32_t>* ordinals = nullptr) {
        std::vector<std::string> names;
        for (int32_t i = 0; i < trial.witnessCount; ++i) {
            const int64_t* entry = m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(trial.trialScope, i));
            assert(entry != nullptr);
            if (ordinals != nullptr) ordinals->push_back(static_cast<int32_t>(static_cast<uint64_t>(*entry) >> 32));
            names.push_back(m.nameMap.decode(static_cast<gl::NameId>(static_cast<uint32_t>(*entry))));
        }
        return names;
    }

    /// @brief The statements @p trial lists for its promotion.
    std::vector<std::string> trialStatements(gl::Memory& m, const gl::IntegrationTrialRec& trial) {
        std::vector<std::string> statements;
        for (int32_t i = trial.witnessCount; i < trial.witnessCount + trial.expressionCount; ++i) {
            const int64_t* entry = m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(trial.trialScope, i));
            assert(entry != nullptr);
            if (static_cast<int32_t>(static_cast<uint64_t>(*entry) >> 32) != gl::kIntegrationTrialStatement) continue;
            statements.push_back(m.nameMap.decode(static_cast<gl::NameId>(static_cast<uint32_t>(*entry))));
        }
        return statements;
    }

    /// @brief Whether @p output holds @p text at @p validity.
    bool published(gl::DisintProducts& output, const std::string& text, const std::string& validity) {
        bool found = false;
        output.statements.forEachSorted([&](gl::StrSpan s, gl::StrSpan v) {
            if (gl::equalSpans(s, gl::StrSpan(text)) && gl::equalSpans(v, gl::StrSpan(validity))) found = true;
        });
        return found;
    }

    /// @brief Make the gates of the source's trial's first group known at
    ///        its trial scope and drain: the trial passes and the deposited
    ///        source is replayed at main.
    void passTrial(TrialFixture& f) {
        const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(f.trialKey());
        assert(trial != nullptr && trial->groupCount > 0);
        const gl::NameId trialScope = trial->trialScope;
        for (int32_t i = 0; i < trial->groupEnd[0]; ++i)
            gl::upsertStatementKey(f.memory.intKnownStatements,
                gl::packStatementKey(trial->gates[i], trialScope), true);
        f.analyzer.implicationSubproofs.drainIntegrationTrials(f.memory);
        assert(f.memory.lbMemory.integrationTrials.find(f.trialKey())->status == gl::IntegrationTrialRec::kPassed);
    }
} // namespace

// The payload test is a prefix test: a trial payload names a witness after
// `integration_`; the hypothetical-disintegration sentinel, whose payload
// contains `integration_` inside, and every other payload kind are not trials.
TEST(integration_trial, payload_prefix_classifies_trial_scopes) {
    using gl::ScopeSyntax;
    ASSERT_TRUE(ScopeSyntax::isIntegrationTrialPayload(sp("integration_int_0_lev_6_119")));
    ASSERT_TRUE(ScopeSyntax::isIntegrationTrialPayload(sp("integration_int_0_lev_6_119_int_0_lev_6_120")));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialPayload(sp("integration_")));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialPayload(
        sp("product_of_hypo_disintegration_of_integration_goal_(in[a,b])")));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialPayload(sp("orint_(or0[a,b])_((in[a,b]))")));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialPayload(sp("(implication7[a])")));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialPayload(sp("")));
}

// A trial scope and every scope below it are detected through the parent
// chain; `main` (also before any name is encoded), sibling scopes and the
// sentinel scope are not.
TEST(integration_trial, trial_scope_and_descendants_are_detected) {
    using gl::ScopeSyntax;
    gl::Memory m;
    ASSERT_FALSE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, gl::NameMap::MAIN_ID));
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    ASSERT_EQ(mainId, gl::NameMap::MAIN_ID);
    const gl::NameId trial = m.nameMap.encodePush(mainId, sp("integration_int_0_lev_6_119"));
    const gl::NameId inner = m.nameMap.encodePush(trial, sp("(implication7[a])"));
    const gl::NameId sibling = m.nameMap.encodePush(mainId, sp("(implication8[a])"));
    const gl::NameId sentinel = m.nameMap.encodePush(mainId,
        sp("product_of_hypo_disintegration_of_integration_goal_(in[a,b])"));
    ASSERT_EQ(m.nameMap.decode(trial), std::string("main_boundary_integration_int_0_lev_6_119"));
    ASSERT_TRUE(ScopeSyntax::isIntegrationTrialScope(m.nameMap, trial));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialScope(m.nameMap, inner));
    ASSERT_FALSE(ScopeSyntax::isIntegrationTrialScope(m.nameMap, mainId));
    ASSERT_TRUE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, trial));
    ASSERT_TRUE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, inner));
    ASSERT_FALSE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, mainId));
    ASSERT_FALSE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, sibling));
    ASSERT_FALSE(ScopeSyntax::atOrBelowIntegrationTrial(m.nameMap, sentinel));
}

// A scope wipe erases an open trial with its trial scope and every trial with
// its parent scope; a passed trial outlives its wiped trial scope as the
// parent's receipt, and a trial under an untouched parent survives. A trial's
// listed witnesses and expressions leave with its record.
TEST(integration_trial, scope_wipe_erases_open_trials_and_keeps_passed_receipts) {
    gl::Memory m;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId parent = m.nameMap.encodePush(mainId, sp("(implication7[a])"));
    const gl::NameId openScope = m.nameMap.encodePush(parent, sp("integration_w1"));
    const gl::NameId passedScope = m.nameMap.encodePush(parent, sp("integration_w2"));
    const gl::NameId mainTrial = m.nameMap.encodePush(mainId, sp("integration_w3"));
    const gl::NameId gate = m.nameMap.encode(sp("(in2[a,b,w1])"));
    const int64_t openKey = gl::packOriginKey(m.nameMap.encode(sp("(existence1[a])")), parent);
    const int64_t passedKey = gl::packOriginKey(m.nameMap.encode(sp("(existence2[a])")), parent);
    const int64_t mainKey = gl::packOriginKey(m.nameMap.encode(sp("(existence3[a])")), mainId);
    gl::IntegrationTrialRec passed = openTrial(passedScope, gate);
    passed.status = gl::IntegrationTrialRec::kPassed;
    m.lbMemory.integrationTrials.insert(openKey, openTrial(openScope, gate));
    m.lbMemory.integrationTrials.insert(passedKey, passed);
    m.lbMemory.integrationTrials.insert(mainKey, openTrial(mainTrial, gate));
    for (const gl::NameId scope : { openScope, passedScope, mainTrial }) {
        m.lbMemory.integrationTrialContents.insert(gl::packInt32Pair(scope, 0), gl::packInt32Pair(0, gate));
        m.lbMemory.integrationTrialContents.insert(gl::packInt32Pair(scope, 1),
            gl::packInt32Pair(gl::kIntegrationTrialStatement, gate));
    }

    const gl::NameId wiped[2] = { openScope, passedScope };
    m.wipeSubtrees(wiped, 2);
    ASSERT_TRUE(m.lbMemory.integrationTrials.find(openKey) == nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrials.find(passedKey) != nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrials.find(mainKey) != nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(openScope, 0)) == nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(passedScope, 1)) != nullptr);
    ASSERT_EQ(m.lbMemory.integrationTrialContents.count(), 4);

    m.wipeSubtrees(&parent, 1);
    ASSERT_TRUE(m.lbMemory.integrationTrials.find(passedKey) == nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrials.find(mainKey) != nullptr);
    ASSERT_EQ(m.lbMemory.integrationTrials.count(), 1);
    ASSERT_TRUE(m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(passedScope, 0)) == nullptr);
    ASSERT_TRUE(m.lbMemory.integrationTrialContents.find(gl::packInt32Pair(mainTrial, 1)) != nullptr);
    ASSERT_EQ(m.lbMemory.integrationTrialContents.count(), 2);
}

// Inside a trial scope and below it a disintegration mints no witness, even
// under an integration demand or when forced (an induction head fired there),
// and parks nothing; the unforced expansion still counts as complete. The same
// disintegration at a sibling scope mints.
TEST(integration_trial, disintegration_inside_a_trial_mints_no_witness) {
    for (const bool forced : {false, true}) {
        TrialFixture f;
        const std::string trial = f.scope(gl::NameMap::MAIN_ID, "integration_int_0_lev_2_9");
        const std::string inner = f.scope(f.memory.nameMap.lookup(gl::StrSpan(trial)), "(implication7[a])");
        for (const std::string& at : {trial, inner}) {
            f.demand(at);
            gl::DisintProducts output(&f.arena);
            const bool full = f.disintegrate(at, forced, output);
            ASSERT_EQ(f.memory.startInt, 0);
            if (!forced) ASSERT_TRUE(full);
            output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
                ASSERT_FALSE(gl::containsSpan(text, gl::StrSpan("__gl_temporary_witness_", 23)));
            });
        }
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMap.empty());
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.empty());
        ASSERT_TRUE(f.memory.existenceReplays.empty());

        const std::string sibling = f.scope(gl::NameMap::MAIN_ID, "child");
        f.demand(sibling);
        gl::DisintProducts output(&f.arena);
        f.disintegrate(sibling, forced, output);
        ASSERT_TRUE(f.memory.startInt > 0);
    }
}

// A trial scope prepares no integration: no task, start snapshot or scope is
// made there. The same preparation at main registers its task.
TEST(integration_trial, trial_scope_prepares_no_integration) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const gl::NameId trialId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("integration_int_0_lev_0_7"));
    const std::string trial = memory.nameMap.decode(trialId);
    const std::string expression = "(in[b,N])";
    const std::string unchangeable = "N";
    const gl::StrSpan run[1] = { gl::StrSpan(unchangeable) };
    const int32_t names = memory.nameMap.stackSize();

    analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(expression), run, 1, memory,
        gl::StrSpan(trial), gl::StrSpan());
    ASSERT_EQ(memory.integrationPreparedMarker.count(), 0);
    ASSERT_EQ(memory.nameMap.stackSize(), names);

    analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(expression), run, 1, memory,
        sp("main"), gl::StrSpan());
    ASSERT_TRUE(memory.integrationPreparedMarker.count() != 0);
}

// A fresh preparation records an explicit original goal first, else the goal
// driving it, else its own expression, which makes it a root
// (D-777).
TEST(integration_trial, original_integration_goal_prefers_the_explicit_then_the_driving_goal) {
    const gl::StrSpan expression = sp("(fold[F,i0,n,marker])");
    const gl::StrSpan driving = sp("(power[c,n,r])");
    const gl::StrSpan original = sp("(power[c,n,marker])");
    ASSERT_TRUE(gl::equalSpans(
        gl::IntegrationProcessor::originalIntegrationGoal(original, driving, expression), original));
    ASSERT_TRUE(gl::equalSpans(
        gl::IntegrationProcessor::originalIntegrationGoal(original, gl::StrSpan(), expression), original));
    ASSERT_TRUE(gl::equalSpans(
        gl::IntegrationProcessor::originalIntegrationGoal(gl::StrSpan(), driving, expression), driving));
    ASSERT_TRUE(gl::equalSpans(
        gl::IntegrationProcessor::originalIntegrationGoal(gl::StrSpan(), gl::StrSpan(), expression), expression));
}

// A goal already known at its scope or an ancestor prepares no integration
// (D-746): no task, start snapshot or name is
// made at main or at a child scope. A goal that is not known is prepared.
TEST(integration_trial, known_goal_prepares_no_integration) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const std::string known = "(in[b,N])";
    const std::string unchangeable = "N";
    const gl::StrSpan run[1] = { gl::StrSpan(unchangeable) };
    gl::upsertStatementKey(memory.intKnownStatements,
        gl::packStatementKey(memory.nameMap.encode(gl::StrSpan(known)), gl::NameMap::MAIN_ID), true, false);
    const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const std::string child = memory.nameMap.decode(childId);
    const int32_t names = memory.nameMap.stackSize();

    analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(known), run, 1, memory,
        sp("main"), gl::StrSpan());
    analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(known), run, 1, memory,
        gl::StrSpan(child), gl::StrSpan());
    ASSERT_EQ(memory.integrationPreparedMarker.count(), 0);
    ASSERT_EQ(memory.nameMap.stackSize(), names);

    const std::string unknown = "(in[c,N])";
    analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(unknown), run, 1, memory,
        sp("main"), gl::StrSpan());
    ASSERT_TRUE(memory.integrationPreparedMarker.count() != 0);
}

// An element of a fully fixed existence part known at the scope or an
// ancestor needs no integration key. The element of an unknown existence, of
// an existence with an open argument, and the existence part itself are not
// such elements (D-746).
TEST(integration_trial, element_of_known_existence_files_no_key) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    const std::string child = memory.nameMap.decode(childId);
    for (const char* known : { "(preorder[N,*,a,b])", "(preorder[N,*,a,pi_3])" })
        gl::upsertStatementKey(memory.intKnownStatements,
            gl::packStatementKey(memory.nameMap.encode(sp(known)), gl::NameMap::MAIN_ID), true, false);

    gl::ScratchArena& pages = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope pageFrame(pages);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope stringFrame(strings);
    gl::WorkInstruction wi(&pages);
    // 0: the known existence a | b, then its two elements (1, 2).
    int32_t mark = wi.elemMark();
    wi.addElement(sp("(in[pi_1,u_N])"));
    wi.addElement(sp("(in3[u_a,pi_1,u_b,u_*])"));
    wi.commitEntity(sp("existence"), sp("(preorder[u_N,u_*,u_a,u_b])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in[pi_1,u_N])"), sp(""), 2, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in3[u_a,pi_1,u_b,u_*])"), sp(""), 4, mark);
    // 3: the unknown existence a | c, then its element (4).
    mark = wi.elemMark();
    wi.addElement(sp("(in[pi_2,u_N])"));
    wi.addElement(sp("(in3[u_a,pi_2,u_c,u_*])"));
    wi.commitEntity(sp("existence"), sp("(preorder[u_N,u_*,u_a,u_c])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in3[u_a,pi_2,u_c,u_*])"), sp(""), 4, mark);
    // 5: an existence with the open argument pi_3 whose text is known, then
    // its element (6).
    mark = wi.elemMark();
    wi.addElement(sp("(in[pi_4,u_N])"));
    wi.addElement(sp("(in3[u_a,pi_4,pi_3,u_*])"));
    wi.commitEntity(sp("existence"), sp("(preorder[u_N,u_*,u_a,pi_3])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in3[u_a,pi_4,pi_3,u_*])"), sp(""), 4, mark);
    wi.setMarkedGoal(sp("(goal[N,a,marker])"));
    wi.setGoal(sp("(goal[N,a,marker])"));

    gl::IntegrationProcessor& processor = analyzer.integrationProcessor;
    ASSERT_TRUE(processor.partOfKnownExistence(wi, 1, memory, sp("main"), strings));
    ASSERT_TRUE(processor.partOfKnownExistence(wi, 2, memory, sp("main"), strings));
    ASSERT_TRUE(processor.partOfKnownExistence(wi, 2, memory, gl::StrSpan(child), strings));
    ASSERT_FALSE(processor.partOfKnownExistence(wi, 0, memory, sp("main"), strings));
    ASSERT_FALSE(processor.partOfKnownExistence(wi, 4, memory, sp("main"), strings));
    ASSERT_FALSE(processor.partOfKnownExistence(wi, 6, memory, sp("main"), strings));
}

// The known-part check reads knowledge up to the scope's classes: with b and
// d in one class at main and a | b known, an element of the existence a | d
// files no key; an element of a | e, outside the class, still does
// (D-746, I-254).
TEST(integration_trial, element_of_known_existence_counts_class_members) {
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    memory.nameMap.encode(sp("main"));
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "b", "d" }, memory.nameMap);
    memory.assignClassesById(gl::NameMap::MAIN_ID, { cls });
    seedFixtureCanonicalClasses(memory);
    gl::upsertStatementKey(memory.intKnownStatements,
        gl::packStatementKey(memory.nameMap.encode(sp("(preorder[N,*,a,b])")), gl::NameMap::MAIN_ID), true, false);

    gl::ScratchArena& pages = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope pageFrame(pages);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope stringFrame(strings);
    gl::WorkInstruction wi(&pages);
    // 0: the existence a | d, then its element (1); 2: the existence a | e, then its element (3).
    int32_t mark = wi.elemMark();
    wi.addElement(sp("(in[pi_1,u_N])"));
    wi.addElement(sp("(in3[u_a,pi_1,u_d,u_*])"));
    wi.commitEntity(sp("existence"), sp("(preorder[u_N,u_*,u_a,u_d])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in3[u_a,pi_1,u_d,u_*])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.addElement(sp("(in[pi_2,u_N])"));
    wi.addElement(sp("(in3[u_a,pi_2,u_e,u_*])"));
    wi.commitEntity(sp("existence"), sp("(preorder[u_N,u_*,u_a,u_e])"), sp(""), 4, mark);
    mark = wi.elemMark();
    wi.commitEntity(sp("atomic"), sp("(in3[u_a,pi_2,u_e,u_*])"), sp(""), 4, mark);
    wi.setMarkedGoal(sp("(goal[N,a,marker])"));
    wi.setGoal(sp("(goal[N,a,marker])"));

    gl::IntegrationProcessor& processor = analyzer.integrationProcessor;
    ASSERT_TRUE(processor.partOfKnownExistence(wi, 1, memory, sp("main"), strings));
    ASSERT_FALSE(processor.partOfKnownExistence(wi, 3, memory, sp("main"), strings));
}

// A construction parked at main never replays into a demanding trial scope;
// the park stays and a demanding sibling scope receives the replay.
TEST(integration_trial, parked_existence_never_replays_into_a_trial) {
    TrialFixture f;
    const std::string trial = f.scope(gl::NameMap::MAIN_ID, "integration_int_0_lev_2_9");
    const std::string sibling = f.scope(gl::NameMap::MAIN_ID, "child");
    const int64_t park = f.park();
    f.demand(trial);
    f.wake(trial);
    ASSERT_TRUE(f.memory.sameIterationInternalMail.statements_.empty());
    ASSERT_TRUE(f.memory.existenceReplays.empty());
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(park) != 0);

    f.demand(sibling);
    f.wake(sibling);
    ASSERT_FALSE(f.memory.sameIterationInternalMail.statements_.empty());
}

namespace {
    /// @brief The scopes of a block with a step-head scope, for the rule that
    ///        no witness is minted at or below it
    ///        (D-1014).
    struct StepHeadScopes {
        std::string stepHead;
        std::string nested;
        std::string ifScope;
        std::string nestedIf;
        std::string sibling;
    };

    /// @brief Give @p f's block the step-head scope
    ///        `main_boundary_contradiction_(existence96[5,6,7,8])`, recorded
    ///        in `Memory::stepHeadContradictionScope` as a step block's setup
    ///        task records it, with the scopes below it (a nested reductio
    ///        scope, an `_if_` scope under the step-head scope and one under
    ///        the nested scope) and a sibling scope under `main`.
    StepHeadScopes addStepHeadScopes(TrialFixture& f) {
        StepHeadScopes scopes;
        scopes.stepHead = f.scope(gl::NameMap::MAIN_ID, "contradiction_(existence96[5,6,7,8])");
        const gl::NameId stepHeadId = f.memory.nameMap.lookup(gl::StrSpan(scopes.stepHead));
        f.memory.stepHeadContradictionScope = stepHeadId;
        scopes.nested = f.scope(stepHeadId, "contradiction_!(in2[5,6,7])");
        scopes.ifScope = f.scope(stepHeadId, "if_(in[5,6])");
        scopes.nestedIf = f.scope(f.memory.nameMap.lookup(gl::StrSpan(scopes.nested)), "if_(in[7,6])");
        scopes.sibling = f.scope(gl::NameMap::MAIN_ID, "child");
        return scopes;
    }
} // namespace

// The scopes that mint no witness (D-1014): a step
// block's step-head scope and every scope below it (a nested reductio scope,
// `_if_` scopes under either), and as before every scope at or below an
// integration trial or the usefulness scope. `main`, a sibling of the
// step-head scope and a scope below that sibling mint. Without a step-head
// scope (id 0) the predicate is the restricted-scope predicate on every scope:
// the contradiction scope's name is not read.
TEST(step_head_no_witness, step_head_scope_and_descendants_mint_no_witness) {
    using gl::ScopeSyntax;
    gl::Memory m;
    const gl::NameId mainId = m.nameMap.encode(sp("main"));
    const gl::NameId stepHead = m.nameMap.encodePush(mainId, sp("contradiction_(odd[1,2])"));
    const gl::NameId nested = m.nameMap.encodePush(stepHead, sp("contradiction_!(even[3,2])"));
    const gl::NameId ifScope = m.nameMap.encodePush(stepHead, sp("if_(odd[3,2])"));
    const gl::NameId nestedIf = m.nameMap.encodePush(nested, sp("if_(in[3,1])"));
    const gl::NameId sibling = m.nameMap.encodePush(mainId, sp("(implication8[a])"));
    const gl::NameId siblingIf = m.nameMap.encodePush(sibling, sp("if_(in[3,1])"));
    const gl::NameId trial = m.nameMap.encodePush(mainId, sp("integration_int_0_lev_6_119"));
    const gl::NameId trialInner = m.nameMap.encodePush(trial, sp("(implication7[a])"));
    const gl::NameId useful = m.nameMap.encodePush(mainId, sp("is_useful"));
    const gl::NameId usefulInner = m.nameMap.encodePush(useful, sp("child"));
    ASSERT_EQ(m.nameMap.decode(useful), std::string(ScopeSyntax::kUsefulnessScopeName));

    for (const gl::NameId scope : { mainId, sibling, siblingIf })
        ASSERT_FALSE(ScopeSyntax::mintsNoWitness(m.nameMap, scope, stepHead));
    for (const gl::NameId scope : { stepHead, nested, ifScope, nestedIf, trial, trialInner, useful, usefulInner })
        ASSERT_TRUE(ScopeSyntax::mintsNoWitness(m.nameMap, scope, stepHead));

    for (const gl::NameId scope : { mainId, stepHead, nested, ifScope, nestedIf, sibling, siblingIf,
                                    trial, trialInner, useful, usefulInner })
        ASSERT_EQ(ScopeSyntax::mintsNoWitness(m.nameMap, scope, 0),
            ScopeSyntax::atOrBelowRestrictedScope(m.nameMap, scope));
    ASSERT_FALSE(ScopeSyntax::mintsNoWitness(m.nameMap, stepHead, 0));
    ASSERT_FALSE(ScopeSyntax::mintsNoWitness(m.nameMap, ifScope, 0));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(m.nameMap, trial, 0));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(m.nameMap, usefulInner, 0));

    // A step-head scope is an id, not a name pattern: with the sibling given
    // as the step-head scope, the contradiction scope mints and the sibling's
    // `_if_` scope does not.
    ASSERT_FALSE(ScopeSyntax::mintsNoWitness(m.nameMap, stepHead, sibling));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(m.nameMap, siblingIf, sibling));
}

// At the step-head scope and below it (a nested reductio scope, `_if_` scopes
// under the step-head scope and under the nested scope) a disintegration mints
// no witness under an integration demand, unforced or forced, parks nothing,
// writes no receipt and opens no integration trial; the unforced expansion
// counts as complete. The same source split at `main` and at a sibling scope
// of the same block still mints (D-1014).
TEST(step_head_no_witness, split_at_or_below_the_step_head_scope_mints_nothing) {
    for (const bool forced : {false, true}) {
        TrialFixture f;
        const StepHeadScopes scopes = addStepHeadScopes(f);
        for (const std::string& at : { scopes.stepHead, scopes.nested, scopes.ifScope, scopes.nestedIf }) {
            f.demand(at);
            gl::DisintProducts output(&f.arena);
            const bool full = f.disintegrate(at, forced, output);
            ASSERT_EQ(f.memory.startInt, 0);
            if (!forced) ASSERT_TRUE(full);
            output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
                ASSERT_FALSE(gl::containsSpan(text, gl::StrSpan("__gl_temporary_witness_", 23)));
            });
        }
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMap.empty());
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.empty());
        ASSERT_TRUE(f.memory.existenceReplays.empty());
        ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 0);

        int32_t before = f.memory.startInt;
        for (const std::string& at : { std::string("main"), scopes.sibling }) {
            f.demand(at);
            gl::DisintProducts output(&f.arena);
            f.disintegrate(at, forced, output);
            ASSERT_TRUE(f.memory.startInt > before);
            before = f.memory.startInt;
        }
    }
}

// A construction parked at `main` is never replayed into the step-head scope
// nor below it, though each demands it: nothing is mailed, no pending receipt
// bit is written, the block is not marked as changed in this burst, and the
// park stays. A demanding sibling scope of the step-head scope receives the
// replay (D-1014; G-89: the split refuses the same
// scopes).
TEST(step_head_no_witness, parked_existence_never_replays_at_or_below_the_step_head_scope) {
    TrialFixture f;
    const StepHeadScopes scopes = addStepHeadScopes(f);
    const int64_t park = f.park();
    f.memory.mutatedThisBurst = false;
    for (const std::string& at : { scopes.stepHead, scopes.nested, scopes.ifScope, scopes.nestedIf }) {
        f.demand(at);
        f.wake(at);
        ASSERT_EQ(f.receipt(at), 0);
    }
    ASSERT_TRUE(f.memory.sameIterationInternalMail.statements_.empty());
    ASSERT_TRUE(f.memory.existenceReplays.empty());
    ASSERT_FALSE(f.memory.mutatedThisBurst);
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(park) != 0);

    f.demand(scopes.sibling);
    f.wake(scopes.sibling);
    ASSERT_FALSE(f.memory.sameIterationInternalMail.statements_.empty());
    ASSERT_EQ(f.receipt(scopes.sibling) & 8, 8);
    ASSERT_TRUE(f.memory.mutatedThisBurst);
}

// Companion D-532 reductio scopes (`contradiction_!(implication<digits>...)`)
// and their descendants mint no witnesses (forced or unforced), park nothing,
// and refuse parked-source replays even when `stepHeadContradictionScope == 0`
// (D-1161).
TEST(step_head_no_witness, numbered_implication_reductio_mints_no_witness_and_skips_parked_replay) {
    for (const bool forced : { false, true }) {
        TrialFixture f;
        ASSERT_EQ(f.memory.stepHeadContradictionScope, 0);
        const std::string implReductio = f.scope(gl::NameMap::MAIN_ID,
            "contradiction_!(implication6141[1,5,2,6])");
        const gl::NameId implId = f.memory.nameMap.lookup(gl::StrSpan(implReductio));
        const std::string implChild = f.scope(implId, "(implication7000[1])");
        const std::string implIf = f.scope(implId, "if_(in[5,6])");
        const std::string genuine = f.scope(gl::NameMap::MAIN_ID, "contradiction_!(preorder[1,4,11,9])");

        for (const std::string& at : { implReductio, implChild, implIf }) {
            f.demand(at);
            gl::DisintProducts output(&f.arena);
            const bool full = f.disintegrate(at, forced, output);
            ASSERT_EQ(f.memory.startInt, 0);
            if (!forced) ASSERT_TRUE(full);
            output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
                ASSERT_FALSE(gl::containsSpan(text, gl::StrSpan("__gl_temporary_witness_", 23)));
            });
        }
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMap.empty());
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.empty());
        ASSERT_TRUE(f.memory.existenceReplays.empty());
        ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 0);

        const int64_t park = f.park();
        f.memory.mutatedThisBurst = false;
        for (const std::string& at : { implReductio, implChild, implIf }) {
            f.demand(at);
            f.wake(at);
            ASSERT_EQ(f.receipt(at), 0);
        }
        ASSERT_TRUE(f.memory.sameIterationInternalMail.statements_.empty());
        ASSERT_FALSE(f.memory.mutatedThisBurst);
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(park) != 0);

        f.demand(genuine);
        f.wake(genuine);
        ASSERT_FALSE(f.memory.sameIterationInternalMail.statements_.empty());
        ASSERT_EQ(f.receipt(genuine) & 8, 8);
    }
}

// A negated numbered conjunction deposited as an integration premise opens
// its case split at an ordinary scope; inside a trial scope it is a plain
// fact: no case split opens and nothing parks.
TEST(integration_trial, no_case_split_opens_inside_a_trial) {
    for (const bool trial : {false, true}) {
        gl::tests::ProverFixture ea(std::string("Peano"));
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["and987"] = gl::LogicalEntity("and",
            {"(in[u_1,u_2])", "!(in[u_2,u_1])"}, "(and987[u_1,u_2])", 2);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
        ea.body.primedForContradiction = true;
        ea.body.isActive = true;
        ea.body.nameMap.encode(sp("main"));
        const gl::NameId scopeId = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID,
            sp(trial ? "integration_int_0_lev_0_7" : "child"));
        const std::string scope = ea.body.nameMap.decode(scopeId);
        const std::string premise = "!(and987[a,N])";
        const int levels[1] = { 0 };
        const gl::TransientOrigin origin{ true, gl::OriginTag::premiseElement, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(premise), ea.body, 0, 0, levels, 1,
            origin, -1, -1, gl::StrSpan(scope),
            /*doNotDisintegrate=*/false, /*allowOrDisintegration=*/false,
            /*registeredOut=*/nullptr, /*recursionHead=*/false,
            /*convergenceMailOut=*/nullptr, /*replayKinds=*/0,
            /*replayIntegrationDepth=*/-1, /*integrationPremise=*/true);

        ASSERT_EQ(ea.body.pendingOrReleases.count(), trial ? 0 : 1);
        ASSERT_EQ(ea.body.orDisjunctCount.empty(), trial);
        ASSERT_TRUE(ea.body.overallHashMemory.rejectedMapOrdis2.empty());
        ASSERT_TRUE(gl::lookupStatementFlags(ea.body.intKnownStatements, ea.body.nameMap,
            gl::StrSpan(premise), gl::StrSpan(scope)) != nullptr);
    }
}

// The parent's publication pass skips every witness on trial; a trial pass
// publishes its own witness and the slots below it, the names minted with it;
// no filter publishes everything.
TEST(integration_trial, publication_filter_selects_parent_and_trial_passes) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::WitnessMetaStore store(arena);
    store.append(gl::TemporaryWitnessKind::Integration, 0, 0, 0, sp("(existence1[a])"));
    store.append(gl::TemporaryWitnessKind::Integration, 0, 1, 1, sp("(existence2[a])"));
    store.closeSubtree(1);
    store.append(gl::TemporaryWitnessKind::Algebra, 0, 0, 2, sp("(existence3[a])"));
    for (int32_t id = 1; id <= 3; ++id) ASSERT_TRUE(store.publishes(id));
    const uint8_t onTrial[4] = { 0, 1, 0, 0 };
    store.setPublicationFilter(onTrial, 0);
    ASSERT_FALSE(store.publishes(1));
    ASSERT_TRUE(store.publishes(3));
    store.setPublicationFilter(onTrial, 1);
    ASSERT_TRUE(store.publishes(1));
    ASSERT_TRUE(store.publishes(2));
    ASSERT_FALSE(store.publishes(3));
    store.setPublicationFilter(nullptr, 0);
    for (int32_t id = 1; id <= 3; ++id) ASSERT_TRUE(store.publishes(id));
}

// A gate element is a non-implication element whose arguments are all fixed
// or the argument the witness fills (the marker on its own route); another
// bound variable, a pattern argument or an implication never gates.
TEST(integration_trial, gate_elements_are_fixed_non_implications) {
    using AM = gl::AdmissionMemory;
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::StrSpan marker = sp("marker");
    ASSERT_TRUE(AM::isIntegrationTrialGateElement(sp("(in2[u_10,u_14,marker])"), marker, ea.definitions));
    ASSERT_TRUE(AM::isIntegrationTrialGateElement(sp("!(in2[u_1,marker])"), marker, ea.definitions));
    ASSERT_TRUE(AM::isIntegrationTrialGateElement(sp("(in[u_7,u_1])"), marker, ea.definitions));
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(implication32[u_1,marker])"), marker, ea.definitions));
    // A configured definition whose whole body is one implication never gates.
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(subset[u_1,marker])"), marker, ea.definitions));
    ASSERT_TRUE(AM::isIntegrationTrialGateElement(sp("!(subset[u_1,marker])"), marker, ea.definitions));
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(in2[u_5,x,marker])"), marker, ea.definitions));
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(in2[u_5,pi_1,marker])"), marker, ea.definitions));
    // On a coadmission route the witness fills a bound variable; the marker
    // then names another witness and never gates.
    ASSERT_TRUE(AM::isIntegrationTrialGateElement(sp("(in2[u_5,u_6,pi_1])"), sp("pi_1"), ea.definitions));
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(in2[u_5,marker,pi_1])"), sp("pi_1"), ea.definitions));
    ASSERT_FALSE(AM::isIntegrationTrialGateElement(sp("(in2[u_5,u_6,marker])"), sp("pi_1"), ea.definitions));
}

// The gates of an instruction are the fixed non-implication elements of the
// ands on the sides of the existence listing the key, nested ands included:
// a marker gate names the witness, a fixed gate counts while unknown. A
// repeated instruction adds no group; an instruction without an unknown gate
// is ungated, and a constituent without a key matches nothing.
TEST(integration_trial, trial_gates_walk_the_ands_of_the_key_existence) {
    const std::vector<std::string> andSide = { "(and57[u_5,marker])", "(implication58[u_6,marker])",
                                               "(in2[u_5,x,marker])" };
    const std::vector<std::string> nested = { "(in2[u_5,u_7,marker])", "(in[u_7,u_1])" };
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, andSide, nested);
        ASSERT_TRUE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
        ASSERT_TRUE(f.memory.nameMap.lookup(sp("(in2[5,7,w1])")) == 0);
        gl::IntegrationTrialRec record;
        ASSERT_TRUE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, &record));
        ASSERT_EQ(record.groupCount, 1);
        ASSERT_EQ(record.groupEnd[0], 2);
        ASSERT_EQ(record.gates[0], f.memory.nameMap.lookup(sp("(in2[5,7,w1])")));
        ASSERT_EQ(record.gates[1], f.memory.nameMap.lookup(sp("(in[7,1])")));
        ASSERT_TRUE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, &record));
        ASSERT_EQ(record.groupCount, 1);
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, sp("(in3[2,3,marker,9])"),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
    }
    {
        // The fixed gate is known: only the marker gate remains.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, andSide, nested);
        gl::upsertStatementKey(f.memory.intKnownStatements,
            gl::packStatementKey(f.memory.nameMap.encode(sp("(in[7,1])")), gl::NameMap::MAIN_ID), true);
        gl::IntegrationTrialRec record;
        ASSERT_TRUE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, &record));
        ASSERT_EQ(record.groupEnd[0], 1);
    }
    {
        // No gate element at all, or only a known fixed one: ungated.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, { "(implication58[u_6,marker])", "(in2[u_5,x,marker])" });
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
    }
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, { "(in[u_7,u_1])", "(implication58[u_6,marker])" });
        gl::upsertStatementKey(f.memory.intKnownStatements,
            gl::packStatementKey(f.memory.nameMap.encode(sp("(in[7,1])")), gl::NameMap::MAIN_ID), true);
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
    }
}

// The matched key is the admission premise, never a gate: an and element
// equal to it is skipped, and an and entity equal to it is not walked.
TEST(integration_trial, matched_key_is_never_a_gate) {
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, { kTrialKey, "(implication58[u_6,marker])" });
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
    }
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, {
            { "existence", "(existence55[u_2,u_3,u_4,u_5,u_6])", 5, { kTrialKey, "(and56[u_5,u_6,marker])" } },
            { "and", kTrialKey.c_str(), 4, { "(in[u_7,u_1])" } },
            { "and", "(and56[u_5,u_6,marker])", 3, { "(implication58[u_6,marker])" } } });
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr));
    }
}

// Another new name of the admission takes on the gates of the existence
// beside the key's existence whose bound variable it fills: the filler, with
// the marker read as the matched witness and the variable as the name, must
// be one of the facts. The matched witness alone is ungated here (the key's
// existence has no and beside the key).
TEST(integration_trial, coadmission_gates_come_from_the_filled_existence) {
    TrialFixture f;
    f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
    fileCoadmissionInstruction(f.memory, kTrialKey,
        { "(in2[u_5,u_6,pi_1])", "(implication58[u_6,pi_1])", "(in2[u_5,marker,pi_1])", "(in[u_7,u_1])" });
    const gl::StrSpan facts[2] = { sp("(in3[2,3,wI,4])"), sp("(in2[wB,wI,2])") };
    const gl::StrSpan others[1] = { sp("wB") };
    auto& gates = f.analyzer.admissionMemory;
    ASSERT_TRUE(gates.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"), sp("wI"),
        others, 1, facts, 2, nullptr));
    ASSERT_TRUE(f.memory.nameMap.lookup(sp("(in2[5,6,wB])")) == 0);
    gl::IntegrationTrialRec record;
    ASSERT_TRUE(gates.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"), sp("wI"),
        others, 1, facts, 2, &record));
    ASSERT_EQ(record.groupCount, 1);
    ASSERT_EQ(record.groupEnd[0], 2);
    ASSERT_EQ(record.gates[0], f.memory.nameMap.lookup(sp("(in2[5,6,wB])")));
    ASSERT_EQ(record.gates[1], f.memory.nameMap.lookup(sp("(in[7,1])")));
    // The name fills nothing without the filler fact: ungated.
    const gl::StrSpan unrelated[1] = { sp("(in3[2,3,wI,4])") };
    ASSERT_FALSE(gates.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"), sp("wI"),
        others, 1, unrelated, 1, nullptr));
    // The matched witness alone has no gate.
    ASSERT_FALSE(gates.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"), sp("wI"),
        nullptr, 0, nullptr, 0, nullptr));
}

// A new name filling a level above the key takes on the gates of that level:
// the gate elements for its variable in the ands of the entity whose text it
// fills. Without such an element the name comes along ungated.
TEST(integration_trial, name_above_the_key_takes_the_gates_of_its_level) {
    const gl::StrSpan facts[2] = { sp("(in3[2,3,wI,4])"), sp("(in2[wB,wI,2])") };
    const gl::StrSpan others[1] = { sp("wB") };
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, {
            { "existence", "(existence61[u_2,u_3,u_4,pi_1])", 4, { kTrialKey, "(and64[u_2,u_3,pi_1])" } },
            { "and", "(and64[u_2,u_3,pi_1])", 3, { "(in2[pi_1,marker,u_2])", "(in[u_3,pi_1])" } } });
        gl::IntegrationTrialRec record;
        ASSERT_TRUE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"),
            sp("wI"), others, 1, facts, 2, &record));
        ASSERT_EQ(record.groupCount, 1);
        ASSERT_EQ(record.groupEnd[0], 1);
        ASSERT_EQ(record.gates[0], f.memory.nameMap.lookup(sp("(in[3,wB])")));
    }
    {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, {
            { "existence", "(existence61[u_2,u_3,u_4,pi_1])", 4, { kTrialKey, "(and64[u_2,u_3,pi_1])" } },
            { "and", "(and64[u_2,u_3,pi_1])", 3, { "(in2[pi_1,marker,u_2])", "(implication58[u_3,pi_1])" } } });
        ASSERT_FALSE(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker), sp("main"),
            sp("wI"), others, 1, facts, 2, nullptr));
    }
}

// A nested witness whose route makes its enclosing witness a new name with
// a gate opens a trial for the source: both new names are minted, the scope
// is named after them in slot order, their facts go to the trial scope, the
// instruction is not committed, and the record holds the gate the enclosing
// witness takes on and lists both names.
TEST(integration_trial, coadmitted_witness_opens_a_trial) {
    TrialFixture f;
    f.defineNestedSource();
    fileCoadmissionInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,pi_1])", "(implication58[u_6,pi_1])" });
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 2);

    const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(f.trialKey());
    ASSERT_TRUE(trial != nullptr);
    ASSERT_EQ(trial->status, gl::IntegrationTrialRec::kOpen);
    std::vector<int32_t> ordinals;
    const std::vector<std::string> names = trialWitnesses(f.memory, *trial, &ordinals);
    ASSERT_EQ(names.size(), size_t{2});
    ASSERT_EQ(ordinals[0], 0);
    // The nested existence has an operator fact: its algebra slot comes
    // first and stays unminted.
    ASSERT_EQ(ordinals[1], 2);
    const std::string scope = f.memory.nameMap.decode(trial->trialScope);
    ASSERT_EQ(scope, "main_boundary_integration_" + names[0] + "_" + names[1]);
    const std::string& witness = names[0];
    ASSERT_EQ(trial->groupCount, 1);
    ASSERT_EQ(trial->groupEnd[0], 1);
    ASSERT_EQ(trial->gates[0], f.memory.nameMap.lookup(gl::StrSpan("(in2[5,6," + witness + "])")));
    ASSERT_TRUE(published(output, "(in3[2,3," + names[1] + ",4])", scope));

    bool atTrial = false, elsewhere = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan validity) {
        const std::string t(text.ptr, static_cast<size_t>(text.len));
        const std::string v(validity.ptr, static_cast<size_t>(validity.len));
        if (t.find(witness) == std::string::npos) return;
        if (v == scope) atTrial = true;
        else elsewhere = true;
    });
    ASSERT_TRUE(atTrial);
    ASSERT_FALSE(elsewhere);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);
}

// A passed trial admits at its parent what it listed: the source's
// expansion gives the listed slots their recorded names without drawing a
// number, the nested witness's route under the key is committed, and every
// listed statement is published at main.
TEST(integration_trial, passed_coadmission_trial_admits_its_recorded_names) {
    TrialFixture f;
    f.defineNestedSource();
    const std::vector<EntitySpec> entities = coadmissionEntities(kTrialKey,
        { "(in2[u_5,u_6,pi_lev_2_1])", "(implicationT58[u_6,pi_lev_2_1])" }, "pi_lev_2_1");
    registerTableEntities(f.analyzer, entities);
    fileEntities(f.memory, kTrialKey, entities);
    f.depositLocal();
    ASSERT_EQ(f.memory.startInt, 2);
    passTrial(f);
    const gl::IntegrationTrialRec trial = *f.memory.lbMemory.integrationTrials.find(f.trialKey());
    const std::vector<std::string> statements = trialStatements(f.memory, trial);
    ASSERT_TRUE(!statements.empty());

    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 2);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 1);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
    for (const std::string& statement : statements) ASSERT_TRUE(published(output, statement, "main"));
    const std::vector<std::string> names = trialWitnesses(f.memory, trial);
    ASSERT_TRUE(published(output, "(in3[2,3," + names[1] + ",4])", "main"));
}

// An enclosing witness has a place in the matched instruction above the key
// (a variable of the key's existence's signature or sides, or of an existence
// enclosing it), beside it (the bound variable of an existence on a side of
// the key's existence) or nowhere (D-482). A place counts
// only when the filling text, with the marker read as the nested witness, is
// one of the facts.
TEST(integration_trial, enclosing_fill_reads_the_levels_of_the_instruction) {
    using AM = gl::AdmissionMemory;
    const gl::StrSpan facts[2] = { sp("(in3[2,3,wI,4])"), sp("(in2[wB,wI,2])") };
    {
        // Above: the key's existence carries the variable in its signature
        // and in a side.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, {
            { "existence", "(existence61[u_2,u_3,u_4,pi_1])", 4, { kTrialKey, "(in2[pi_1,marker,u_2])" } } });
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), facts, 2), AM::kEnclosingFillAbove);
        const gl::StrSpan signatureOnly[2] = { sp("(in3[2,3,wI,4])"), sp("(existence61[2,3,4,wB])") };
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), signatureOnly, 2), AM::kEnclosingFillAbove);
    }
    {
        // Above: an existence enclosing the key's existence binds the variable.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, {
            { "existence", "(existence62[u_2,u_3,u_4])", 3, { "(in2[pi_2,u_3,u_2])", "(existence63[u_2,u_3,u_4,pi_2])" } },
            { "existence", "(existence63[u_2,u_3,u_4,pi_2])", 4, { kTrialKey, "(in[marker,u_2])" } } });
        const gl::StrSpan outer[2] = { sp("(in3[2,3,wI,4])"), sp("(in2[wB,3,2])") };
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), outer, 2), AM::kEnclosingFillAbove);
    }
    {
        // Beside: the bound variable of the existence on a side of the key's
        // existence, filled through its filler side.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileCoadmissionInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,pi_1])" });
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), facts, 2), AM::kEnclosingFillBeside);
        // Without the filler fact the witness has no place.
        const gl::StrSpan unrelated[1] = { sp("(in3[2,3,wI,4])") };
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), unrelated, 1), AM::kEnclosingFillNone);
    }
    {
        // Nowhere: the instruction has no variable for the witness.
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileInstruction(f.memory, kTrialKey, { "(in[u_7,u_1])" });
        ASSERT_EQ(f.analyzer.admissionMemory.integrationEnclosingFill(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("wB"), sp("wI"), facts, 2), AM::kEnclosingFillNone);
    }
}

// A nested witness matched by an integration key admits nothing beyond the
// levels of its instruction (D-482): when its enclosing
// witness has no place there and no route of its own, neither is minted, the
// instruction is not committed, and the source is parked under the enclosing
// witness's construction, not under the nested witness's present demand.
TEST(integration_trial, nested_witness_waits_for_an_enclosing_witness_without_a_level) {
    TrialFixture f;
    f.defineNestedSource();
    fileInstruction(f.memory, kTrialKey, { "(in[u_7,u_1])" });
    gl::DisintProducts output(&f.arena);
    f.disintegrate("main", false, output);
    ASSERT_EQ(f.memory.startInt, 0);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);
    const int64_t nestedPark = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        std::string("(in3[2,3,marker,4])"), std::string("main"));
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(nestedPark) == 0);
    const int64_t enclosingPark = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        std::string("(existence98[marker,2,3,4])"), std::string("main"));
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(enclosingPark) != 0);
}

// When the enclosing witness is admitted through its own route, the nested
// witness follows it in the same expansion under its key.
TEST(integration_trial, nested_witness_follows_its_admitted_enclosing_witness) {
    TrialFixture f;
    f.defineNestedSource();
    fileRegisteredInstruction(f.analyzer, f.memory, kTrialKey, { "(in[u_5,u_6])" });
    f.memory.overallHashMemory.admissionSetIntegration.mint(gl::mintTemplateKey(f.memory.templateInterner,
        f.memory.nameMap, std::string("(existence98[marker,2,3,4])"), std::string("main")));
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 2);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
}

// A witness whose only route is a gated instruction is minted, but its facts
// go to its own trial scope with the source's zoom into it; at main the
// instruction is not committed and no receipt or integration park is written.
// A second disintegration finds the open trial and adds nothing.
TEST(integration_trial, gated_route_opens_a_trial_scope) {
    TrialFixture f;
    fileInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,marker])", "(implication58[u_6,marker])" });
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);

    const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(f.trialKey());
    ASSERT_TRUE(trial != nullptr);
    ASSERT_EQ(trial->status, gl::IntegrationTrialRec::kOpen);
    ASSERT_TRUE(gl::ScopeSyntax::isIntegrationTrialScope(f.memory.nameMap, trial->trialScope));
    ASSERT_EQ(f.memory.nameMap.parentOf(trial->trialScope), gl::NameMap::MAIN_ID);
    ASSERT_EQ(f.memory.nameMap.decode(trial->source), f.source);
    ASSERT_EQ(trial->flags & 2, 2);
    const std::string scope = f.memory.nameMap.decode(trial->trialScope);
    std::vector<int32_t> ordinals;
    const std::vector<std::string> names = trialWitnesses(f.memory, *trial, &ordinals);
    ASSERT_EQ(names.size(), size_t{1});
    ASSERT_EQ(ordinals[0], 0);
    ASSERT_EQ(scope, "main_boundary_integration_" + names[0]);
    const std::string& witness = names[0];
    ASSERT_EQ(trial->groupCount, 1);
    ASSERT_EQ(trial->gates[0], f.memory.nameMap.lookup(gl::StrSpan("(in2[5,6," + witness + "])")));
    const std::vector<std::string> statements = trialStatements(f.memory, *trial);
    ASSERT_TRUE(!statements.empty());
    for (const std::string& statement : statements) ASSERT_TRUE(published(output, statement, scope));

    bool atTrial = false, elsewhere = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan validity) {
        const std::string t(text.ptr, static_cast<size_t>(text.len));
        const std::string v(validity.ptr, static_cast<size_t>(validity.len));
        if (t.find(witness) == std::string::npos) return;
        if (v == scope) atTrial = true;
        else elsewhere = true;
    });
    ASSERT_TRUE(atTrial);
    ASSERT_FALSE(elsewhere);

    const int32_t* receipt = f.memory.existenceReplays.find(f.trialKey());
    ASSERT_TRUE(receipt == nullptr || (*receipt & 2) == 0);
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.empty());
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);

    bool zoomed = false;
    for (const auto& entry : gl::decodeOriginMapSorted(f.memory.exprOriginMap, f.memory.originInterner)) {
        if (entry.first.first != f.source || entry.first.second != scope) continue;
        for (const auto& line : entry.second)
            if (line.first == "zoom in" && line.second.size() == 1
                && line.second[0].original == f.source && line.second[0].validityName == "main")
                zoomed = true;
    }
    ASSERT_TRUE(zoomed);

    gl::DisintProducts again(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, again));
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 1);
}

// The admission set (an ungated route) admits the witness at main as usual:
// no trial scope or record.
TEST(integration_trial, ungated_route_admits_as_usual) {
    TrialFixture f;
    fileRegisteredInstruction(f.analyzer, f.memory, kTrialKey, { "(in2[u_5,u_6,marker])" });
    f.demand("main");
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_TRUE(f.memory.lbMemory.integrationTrials.empty());
    bool atMain = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan validity) {
        if (gl::containsSpan(text, sp("int_")) && gl::equalSpans(validity, sp("main"))) atMain = true;
    });
    ASSERT_TRUE(atMain);
    const int32_t* receipt = f.memory.existenceReplays.find(f.trialKey());
    ASSERT_TRUE(receipt != nullptr && (*receipt & 2) != 0);
}

// The shared replay tail marks the replayed kinds pending in the target's
// receipt, mails the source there and cites it by zoom from its park scope.
TEST(integration_trial, source_replay_marks_pending_and_mails_the_source) {
    TrialFixture f;
    const std::string child = f.scope(gl::NameMap::MAIN_ID, "child");
    const int levels[2] = { 0, 2 };
    f.analyzer.rejectedSourceReplay.queueSourceReplay(f.memory, gl::StrSpan(f.source), sp("main"),
        gl::StrSpan(child), 2, 4, 3, levels, 2, 1);
    ASSERT_EQ(f.receipt(child), 8);
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), 1);
    ASSERT_FALSE(f.memory.sameIterationInternalMail.origins_.empty());
    // A relay source also marks the relay bit.
    TrialFixture g;
    const std::string other = g.scope(gl::NameMap::MAIN_ID, "child");
    g.analyzer.rejectedSourceReplay.queueSourceReplay(g.memory, gl::StrSpan(g.source), sp("main"),
        gl::StrSpan(other), 2, 8, 0, levels, 2, 0);
    ASSERT_EQ(g.receipt(other), 8 | 16);
}

// A passed trial's source is replayed at the trial's parent once; while that
// replay is pending, no second one is queued.
TEST(integration_trial, trial_source_replays_once_at_the_parent) {
    TrialFixture f;
    fileInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,marker])", "(implication58[u_6,marker])" });
    f.depositLocal();
    const gl::IntegrationTrialRec* open = f.memory.lbMemory.integrationTrials.find(f.trialKey());
    ASSERT_TRUE(open != nullptr);
    gl::IntegrationTrialRec trial = *open;
    trial.status = gl::IntegrationTrialRec::kPassed;
    const int32_t mailed = f.memory.sameIterationInternalMail.statements_.count();
    ASSERT_TRUE(f.analyzer.rejectedSourceReplay.replayTrialSource(f.memory, trial));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed + 1);
    ASSERT_EQ(f.receipt("main") & 8, 8);
    ASSERT_FALSE(f.analyzer.rejectedSourceReplay.replayTrialSource(f.memory, trial));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed + 1);
}

// The full trial cycle: the deposit opens a trial; while its gate is unknown
// the drain leaves it open; once the gate is known at the trial scope the
// drain passes it, replays the source at main and stages the trial scope's
// wipe; the absorb admits the witness at main under the name the trial minted
// and commits the instruction, and the passed record stays as receipt.
TEST(integration_trial, known_gate_promotes_the_witness_to_the_parent) {
    TrialFixture f;
    fileRegisteredInstruction(f.analyzer, f.memory, kTrialKey,
        { "(in2[u_5,u_6,marker])", "(implicationT58[u_6,marker])" });
    f.depositLocal();
    ASSERT_EQ(f.memory.startInt, 1);
    const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(f.trialKey());
    ASSERT_TRUE(trial != nullptr);
    const gl::NameId trialScope = trial->trialScope;
    const std::string gate = f.memory.nameMap.decode(trial->gates[0]);
    const std::string scope = f.memory.nameMap.decode(trialScope);
    const std::string witness = trialWitnesses(f.memory, *trial)[0];
    ASSERT_EQ(scope, "main_boundary_integration_" + witness);
    ASSERT_TRUE(gl::lookupStatementFlags(f.memory.intKnownStatements, f.memory.nameMap,
        gl::StrSpan("(in3[2,3," + witness + ",4])"), gl::StrSpan(scope)) != nullptr);

    f.analyzer.implicationSubproofs.drainIntegrationTrials(f.memory);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.find(f.trialKey())->status, gl::IntegrationTrialRec::kOpen);
    ASSERT_TRUE(f.memory.pendingWipeScopes.empty());

    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(gl::StrSpan(gate)), trialScope), true);
    f.analyzer.implicationSubproofs.drainIntegrationTrials(f.memory);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.find(f.trialKey())->status, gl::IntegrationTrialRec::kPassed);
    ASSERT_TRUE(f.memory.pendingWipeScopes.contains(trialScope));
    ASSERT_TRUE(f.memory.intValidityNamesToFilter.contains(trialScope));
    ASSERT_EQ(f.receipt("main") & 8, 8);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);

    f.absorb();
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_TRUE(gl::lookupStatementFlags(f.memory.intKnownStatements, f.memory.nameMap,
        gl::StrSpan("(in3[2,3," + witness + ",4])"), sp("main")) != nullptr);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
    ASSERT_EQ(f.receipt("main") & 2, 2);
    ASSERT_TRUE(f.memory.pendingWipeScopes.empty());
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 1);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.find(f.trialKey())->status, gl::IntegrationTrialRec::kPassed);
}

// A passed trial is the scope's receipt for the gate: the gated instruction
// admits the witness at main under the name the trial minted and is committed
// for it; the source's construction is complete there.
TEST(integration_trial, passed_trial_admits_its_witness_under_its_name) {
    TrialFixture f;
    fileRegisteredInstruction(f.analyzer, f.memory, kTrialKey,
        { "(in2[u_5,u_6,marker])", "(implicationT58[u_6,marker])" });
    f.depositLocal();
    ASSERT_EQ(f.memory.startInt, 1);
    passTrial(f);
    const std::string witness = trialWitnesses(f.memory, *f.memory.lbMemory.integrationTrials.find(f.trialKey()))[0];
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_EQ(f.memory.lbMemory.integrationTrials.count(), 1);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
    ASSERT_TRUE(published(output, "(in3[2,3," + witness + ",4])", "main"));
    const int32_t* receipt = f.memory.existenceReplays.find(f.trialKey());
    ASSERT_TRUE(receipt != nullptr && (*receipt & 2) != 0);
}

// A name the admission creates below the matched witness takes on the gates
// of its place too: the matched witness w has no gate of its own, but its
// admission also creates the counterexample witness x of the negative
// implication in w's source, and x fills the bound variable of the existence
// beside the key, whose and gates it. The trial mints both and lists them in
// slot order.
TEST(integration_trial, nested_name_on_the_other_side_gates_the_admission) {
    TrialFixture f;
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["existence99"] =
        gl::LogicalEntity("existence", {"(in3[u_2,u_3,w,u_4])", "!(implication100[w,u_2])"},
            "(existence99[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions)["implication100"] =
        gl::LogicalEntity("implication", {"(in2[x,u_1,u_2])", "(=[x,u_2])"}, "(implication100[u_1,u_2])", 2);
    f.analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    f.source = "(existence99[1,2,3,4])";
    fileCoadmissionInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,pi_1])" });
    gl::DisintProducts output(&f.arena);
    // Not fully covered: w's operator fact also gives it an algebra twin,
    // whose own counterexample witness stays unresolved.
    f.disintegrate("main", false, output);
    const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(f.trialKey());
    ASSERT_TRUE(trial != nullptr);
    ASSERT_EQ(f.memory.startInt, 2);
    std::vector<int32_t> ordinals;
    const std::vector<std::string> names = trialWitnesses(f.memory, *trial, &ordinals);
    ASSERT_EQ(names.size(), size_t{2});
    ASSERT_EQ(ordinals[0], 0);
    ASSERT_EQ(ordinals[1], 1);
    ASSERT_EQ(trial->groupCount, 1);
    ASSERT_EQ(trial->groupEnd[0], 1);
    ASSERT_EQ(trial->gates[0], f.memory.nameMap.lookup(gl::StrSpan("(in2[5,6," + names[1] + "])")));
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);
}

// A recorded name is given to a slot without drawing a number; the slot is
// named once, below a named enclosing slot.
TEST(integration_trial, materialize_as_names_a_slot_without_drawing_a_number) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::TemporaryWitnessStore store(arena, 0);
    const int32_t outer = store.append(gl::TemporaryWitnessKind::Integration, 0, 0, 0);
    const int32_t inner = store.append(gl::TemporaryWitnessKind::Integration, 0, outer, 1);
    int next = 7;
    ASSERT_TRUE(gl::equalSpans(store.materializeAs(outer, sp("int_0_lev_2_3")), sp("int_0_lev_2_3")));
    ASSERT_TRUE(gl::equalSpans(store.permanent(outer), sp("int_0_lev_2_3")));
    ASSERT_TRUE(gl::equalSpans(store.materialize(outer, 2, next), sp("int_0_lev_2_3")));
    ASSERT_EQ(next, 7);
    ASSERT_TRUE(gl::equalSpans(store.materializeAs(inner, sp("int_0_lev_2_4")), sp("int_0_lev_2_4")));
    ASSERT_EQ(store.lookup(sp("int_0_lev_2_4")), 0);
    ASSERT_EQ(next, 7);
}

// The top witness v's only route is a gated instruction on `in3[2,3,v,4]`,
// which opens its trial. A double-marker key on `in2[marker1,marker2,u_2]`
// gives the slot w nested in v's integration slot a route-5 hit, and
// `in2[v,w,2]` links w to v: that hit is an ungated admitting route of v, so
// no trial opens and v is admitted at main
// (D-501, D-481).
TEST(integration_trial, linked_double_marker_route_below_opens_no_trial) {
    for (const bool doubleKey : { false, true }) {
        TrialFixture f;
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions);
        compiled["existence97"] = gl::LogicalEntity("existence",
            {"(in3[u_2,u_3,v,u_4])", "(existence98[v,u_2,u_3,u_4])"}, "(existence97[u_1,u_2,u_3,u_4])", 4);
        compiled["existence98"] = gl::LogicalEntity("existence",
            {"(in2[u_1,w,u_2])"}, "(existence98[u_1,u_2,u_3,u_4])", 4);
        f.analyzer.supportingRuleCompiler.compileDisintegrationPackages();
        f.source = "(existence97[1,2,3,4])";
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileRegisteredInstruction(f.analyzer, f.memory, kTrialKey, { "(in2[u_5,u_6,marker])" });
        if (doubleKey)
            f.memory.overallHashMemory.admissionMapIntegrationDouble.insert(gl::mintTemplateKey(
                f.memory.templateInterner, f.memory.nameMap, std::string("(in2[marker1,marker2,u_2])"),
                std::string("main")), int64_t(0));
        gl::DisintProducts output(&f.arena);
        f.disintegrate("main", false, output);
        ASSERT_EQ(f.memory.lbMemory.integrationTrials.find(f.trialKey()) != nullptr, !doubleKey);
        if (!doubleKey) continue;
        ASSERT_TRUE((f.receipt("main") & 2) != 0);
    }
}
// The payload values of every instruction under @p key at `main`, in stored
// order (witness-link gate tests).
static std::vector<std::vector<std::string>> instructionPayloads(gl::Memory& m, const std::string& key) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, key, std::string("main"));
    gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
    entries.buildFromCold(m.overallHashMemory.admissionMapIntegration, pk);
    std::vector<std::vector<std::string>> out;
    for (int32_t i = 0; i < entries.entries.size(); ++i) {
        int32_t n = 0;
        const int32_t* ids = entries.sortedValueArray(i, n);
        std::vector<std::string> values;
        for (int32_t v = 0; v < n; ++v) values.push_back(m.valueInterner.decode(ids[v]));
        out.push_back(values);
    }
    return out;
}

// Every path list stored in the block's integration instructions.
static std::vector<std::string> storedPathLists(gl::Memory& m) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    auto& ami = m.overallHashMemory.admissionMapIntegration;
    std::vector<std::string> lists;
    for (int32_t id = 1; id <= ami.count(); ++id) {
        const int64_t pk = ami.keyAt(id);
        if (ami.lookup(pk) == 0) continue;
        gl::ArenaIntegrationMap entries(&arena, &m.valueInterner);
        entries.buildFromCold(ami, pk);
        for (int32_t i = 0; i < entries.entries.size(); ++i)
            if (entries.entries[i].pathVarsId != 0)
                lists.push_back(m.valueInterner.decode(entries.entries[i].pathVarsId));
    }
    return lists;
}

// The instruction of `coadmissionEntities` (its matched witness alone has no
// gate) with the bound variable `pi_lev_2_1`, registered for a commit, plus
// the atomic entities of the key and of the filler `in2[pi_lev_2_1,marker,u_2]`
// as a prepared instruction lists them: once the marker is filled, the
// filler keys the continuation (Case C).
static std::vector<EntitySpec> registeredLinkInstruction(TrialFixture& f) {
    std::vector<EntitySpec> entities = coadmissionEntities(kTrialKey,
        { "(in2[u_5,u_6,pi_lev_2_1])" }, "pi_lev_2_1");
    registerTableEntities(f.analyzer, entities);
    entities.push_back({ "atomic", kTrialKey, 4, {} });
    entities.push_back({ "atomic", "(in2[pi_lev_2_1,marker,u_2])", 3, {} });
    return entities;
}

// In an induction step block an instruction whose path list holds the
// argument the linked source links its witness to (1) refuses the route:
// the deposited source's witness is parked, the instruction records the
// refusal and the park-time rendezvous queues no replay. A new accepting
// instruction under the key reopens the demand, and the wake queues the
// replay.
TEST(witness_link_gate, step_block_parks_a_witness_linked_to_its_path) {
    TrialFixture f;
    f.defineLinkedSource();
    f.memory.recursionAuxyImplId = 1;
    const std::vector<EntitySpec> entities = registeredLinkInstruction(f);
    fileEntities(f.memory, kTrialKey, entities, "[1,9]");
    f.depositLocal();
    ASSERT_EQ(f.memory.startInt, 0);
    const int64_t park = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        std::string("(in3[2,3,marker,4])"), std::string("main"));
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(park) != 0);
    const std::vector<std::vector<std::string>> values = instructionPayloads(f.memory, kTrialKey);
    ASSERT_EQ(values.size(), std::size_t{1});
    ASSERT_EQ(values[0].size(), std::size_t{1});
    ASSERT_EQ(values[0][0], std::string("refused:(existence93[1,2,3,4,5])"));
    ASSERT_EQ(f.receipt("main") & 8, 0);

    fileEntities(f.memory, kTrialKey, entities, "[9]");
    f.wake("main");
    ASSERT_EQ(f.receipt("main") & 8, 8);
}

// An instruction whose list does not hold the linked argument admits the
// witness in a step block, and the continuation's list gains the witness.
TEST(witness_link_gate, step_block_admits_a_witness_linked_off_its_path) {
    TrialFixture f;
    f.defineLinkedSource();
    f.memory.recursionAuxyImplId = 1;
    fileEntities(f.memory, kTrialKey, registeredLinkInstruction(f), "[9]");
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    const std::vector<std::vector<std::string>> values = instructionPayloads(f.memory, kTrialKey);
    ASSERT_EQ(values.size(), std::size_t{1});
    ASSERT_EQ(values[0].size(), std::size_t{1});
    const std::string& witness = values[0][0];
    ASSERT_TRUE(witness.rfind("int_", 0) == 0);
    const std::string extended = "[" + std::min(witness, std::string("9")) + ","
        + std::max(witness, std::string("9")) + "]";
    const std::vector<std::string> lists = storedPathLists(f.memory);
    ASSERT_TRUE(std::find(lists.begin(), lists.end(), extended) != lists.end());
}

// Beside a refusing instruction an accepting one admits the witness; only
// the accepting instruction is committed.
TEST(witness_link_gate, accepting_instruction_admits_beside_a_refusing_one) {
    TrialFixture f;
    f.defineLinkedSource();
    f.memory.recursionAuxyImplId = 1;
    const std::vector<EntitySpec> entities = registeredLinkInstruction(f);
    fileEntities(f.memory, kTrialKey, entities, "[1,9]");
    fileEntities(f.memory, kTrialKey, entities, "[9]");
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    const std::vector<std::vector<std::string>> values = instructionPayloads(f.memory, kTrialKey);
    ASSERT_EQ(values.size(), std::size_t{2});
    ASSERT_TRUE(values[0].empty());
    ASSERT_EQ(values[1].size(), std::size_t{1});
}

// Outside induction step blocks the gate is off: the same list admits.
TEST(witness_link_gate, gate_is_off_outside_step_blocks) {
    TrialFixture f;
    f.defineLinkedSource();
    fileEntities(f.memory, kTrialKey, registeredLinkInstruction(f), "[1,9]");
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate("main", false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
}

// The enclosing fill and the trial gates read only the instructions the
// gate leaves open; outside step blocks every instruction counts.
TEST(witness_link_gate, enclosing_fill_and_trial_gates_skip_refusing_instructions) {
    using AM = gl::AdmissionMemory;
    const gl::StrSpan facts[2] = { sp("(in3[2,3,wI,4])"), sp("(in2[wB,wI,2])") };
    const gl::StrSpan others[1] = { sp("wB") };
    const gl::StrSpan linkedR[1] = { sp("R") };
    const gl::StrSpan linkedA[1] = { sp("A") };
    TrialFixture f;
    f.memory.recursionAuxyImplId = 1;
    f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
    fileEntities(f.memory, kTrialKey, coadmissionEntities(kTrialKey, { "(in2[u_5,u_6,pi_1])" }, "pi_1"), "[R]");
    auto& gates = f.analyzer.admissionMemory;
    const gl::StrSpan marker(f.marker);
    ASSERT_EQ(gates.integrationEnclosingFill(f.memory, marker, sp("main"), sp("wB"), sp("wI"), facts, 2,
        linkedA, 1), AM::kEnclosingFillBeside);
    ASSERT_EQ(gates.integrationEnclosingFill(f.memory, marker, sp("main"), sp("wB"), sp("wI"), facts, 2,
        linkedR, 1), AM::kEnclosingFillNone);
    ASSERT_TRUE(gates.integrationTrialGates(f.memory, marker, sp("main"), sp("wI"), others, 1, facts, 2,
        nullptr, linkedA, 1));
    ASSERT_FALSE(gates.integrationTrialGates(f.memory, marker, sp("main"), sp("wI"), others, 1, facts, 2,
        nullptr, linkedR, 1));
    f.memory.recursionAuxyImplId = 0;
    ASSERT_EQ(gates.integrationEnclosingFill(f.memory, marker, sp("main"), sp("wB"), sp("wI"), facts, 2,
        linkedR, 1), AM::kEnclosingFillBeside);
    ASSERT_TRUE(gates.integrationTrialGates(f.memory, marker, sp("main"), sp("wI"), others, 1, facts, 2,
        nullptr, linkedR, 1));
}

// The source's history: an implication whose premise `in2[7,8,s]` names 7 with
// the definition set of existence93's witness w (a number); the instruction's
// path list holds 7.
static void depositWithHistory(TrialFixture& f) {
    gl::addOriginEncoded(f.memory.exprOriginMap, f.memory.originInterner, sp("(in2[7,8,s])"), sp("main"),
        gl::OriginTag::taskFormulation, nullptr, 0, 30);
    const gl::OriginDep deps[2] = { { sp("(>[1](in2[1,8,s])(in[1,u_N]))"), sp("main") },
                                    { sp("(in2[7,8,s])"), sp("main") } };
    f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(f.source), f.memory, 0, 1, f.levels, 2,
        gl::TransientOrigin{true, gl::OriginTag::implication, deps, 2}, -1, -1, sp("main"), false);
}

// The witness-link gate reads no history: in an induction step block a
// witness whose source's history names a member of the instruction's path
// list is admitted exactly as without that history
// (D-657).
TEST(witness_link_gate, step_block_admission_ignores_the_source_history) {
    for (const bool history : { true, false }) {
        TrialFixture f;
        f.defineLinkedSource();
        gl::CompiledDefinitionFixture::operators(f.analyzer.definitions).clear();
        f.memory.recursionAuxyImplId = 1;
        fileEntities(f.memory, kTrialKey, registeredLinkInstruction(f), "[7,9]");
        if (history) depositWithHistory(f);
        else f.depositLocal();
        ASSERT_EQ(f.memory.startInt, 1);
    }
}

// In an induction step block a nested witness whose instruction gives its
// enclosing witness no level, while the enclosing witness has no route of
// its own, stays blocked (D-482): it parks nothing, and every instruction
// under its key records the refusal of the source. A park of that source
// under the key, as an earlier split leaves one, is then no demand for the
// replay check; an instruction filed later under the key is one again
// (G-89). Outside step blocks the blocked slot records nothing.
TEST(witness_link_gate, blocked_nested_slot_closes_the_demand_for_its_source) {
    using Fixture = gl::tests::RejectedSourceReplayFixture;
    for (const bool step : { true, false }) {
        TrialFixture f;
        f.defineTypedNestedSource();
        f.memory.recursionAuxyImplId = step ? 1 : 0;
        fileInstruction(f.memory, kTrialKey, { "(in[u_7,u_1])" });
        gl::DisintProducts output(&f.arena);
        f.disintegrate("main", false, output);
        ASSERT_EQ(f.memory.startInt, 0);
        const int64_t nestedPark = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
            f.marker, std::string("main"));
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(nestedPark) == 0);
        const int64_t enclosingPark = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
            std::string("(existence95[marker,2,3,4,5])"), std::string("main"));
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(enclosingPark) != 0);
        const std::vector<std::vector<std::string>> values = instructionPayloads(f.memory, kTrialKey);
        ASSERT_EQ(values.size(), std::size_t{1});
        if (!step) {
            ASSERT_TRUE(values[0].empty());
            continue;
        }
        ASSERT_EQ(values[0].size(), std::size_t{1});
        ASSERT_EQ(values[0][0], std::string("refused:(existence94[1,2,3,4,5])"));

        // A replay into the park scope copies the source's history, which a
        // bare park does not have.
        f.analyzer.parameters.trackHistory = false;
        ASSERT_EQ(f.park(), nestedPark);
        const gl::StrSpan main("main", 4);
        const auto queue = [&] {
            gl::ScratchScope frame(f.arena);
            const gl::RejectedRunSnapshot records = gl::snapshotRejectedRun(
                f.memory.overallHashMemory.rejectedMapIntegration, nestedPark, f.arena);
            ASSERT_EQ(records.count, 1);
            Fixture::ReplayVisit visit{gl::StrSpan(f.marker), main, true};
            return Fixture::queueParkedExistence(f.analyzer.rejectedSourceReplay, f.memory, gl::StrSpan(f.marker),
                records.views[0], main, main, true, visit);
        };
        ASSERT_FALSE(queue());
        fileInstruction(f.memory, kTrialKey, { "(in[u_8,u_1])" });
        ASSERT_TRUE(queue());
    }
}

// The payloads of an OR case and of an induction (catcher) scope, for the
// fixture's `scope`.
static const char* const kOrCasePayload = "ordis_(or1[5,6])_((in[5,6]))";
static const char* const kCatcherPayload = "is_(in3[marker1,marker2,u_9,u_5])_int_1_int_2";

// The payload of an `_if_` scope, the scope of one induction hypothesis
// firing (D-723).
static const char* const kIfPayload = "if_(in[5,6])";

// An `_if_` scope reads its fence root's integration demands like an
// induction scope does, and an OR case below it reads them as well: the owner
// is the first scope above that is neither an induction scope nor an `_if_`
// scope (D-572, D-723).
TEST(ancestor_integration_demand, ancestor_demand_owner_reads_through_if_scopes) {
    TrialFixture f;
    gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string ifAtMain = f.scope(gl::NameMap::MAIN_ID, kIfPayload);
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string ifInCatcher = f.scope(id(catcher), kIfPayload);
    const std::string caseInIf = f.scope(id(ifAtMain), kOrCasePayload);
    const std::string plain = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const std::string ifInPlain = f.scope(id(plain), kIfPayload);
    const std::string caseAtMain = f.scope(gl::NameMap::MAIN_ID, kOrCasePayload);
    const std::string ifInCase = f.scope(id(caseAtMain), kIfPayload);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(ifAtMain)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(ifInCatcher)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseInIf)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(ifInPlain)), id(plain));
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(ifInCase)), id(caseAtMain));
}

// An integration demand serves its own scope and the induction scopes and OR
// cases whose parent chain reaches its scope through induction scopes only:
// the serving owner is the first scope above them that is not an induction
// scope, and no other scope has one (D-572).
TEST(ancestor_integration_demand, ancestor_demand_owner_matrix) {
    TrialFixture f;
    gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string caseAtMain = f.scope(gl::NameMap::MAIN_ID, kOrCasePayload);
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string caseInCatcher = f.scope(id(catcher), kOrCasePayload);
    const std::string nestedCatcher = f.scope(id(catcher), kCatcherPayload);
    const std::string caseInNested = f.scope(id(nestedCatcher), kOrCasePayload);
    const std::string caseInCase = f.scope(id(caseAtMain), kOrCasePayload);
    const std::string plain = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const std::string caseInPlain = f.scope(id(plain), kOrCasePayload);
    const std::string catcherInPlain = f.scope(id(plain), kCatcherPayload);
    const std::string catcherInCase = f.scope(id(caseAtMain), kCatcherPayload);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, gl::NameMap::MAIN_ID), 0);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(plain)), 0);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(catcher)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(nestedCatcher)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(catcherInPlain)), id(plain));
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(catcherInCase)), id(caseAtMain));
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseAtMain)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseInCatcher)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseInNested)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseInCase)), id(caseAtMain));
    ASSERT_EQ(admission.ancestorDemandOwner(f.memory, id(caseInPlain)), id(plain));
}

// A route-3 demand is visible at its own scope and at the induction scopes and
// OR cases it serves, never at another scope below it; a served scope lists
// its own keys first, then its owner's.
TEST(ancestor_integration_demand, demands_are_visible_at_their_scope_and_the_scopes_they_serve) {
    TrialFixture f;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = f.scope(id(catcher), kOrCasePayload);
    const std::string plain = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const std::string unserved = f.scope(id(plain), kOrCasePayload);
    const std::vector<EntitySpec> entities = instructionEntities(kTrialKey, { "(in2[u_5,u_6,marker])" }, {});
    fileEntities(f.memory, kTrialKey, entities);
    gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
    const auto visible = [&](const std::string& marked, const std::string& at) {
        return admission.integrationDemandVisible(f.memory, gl::StrSpan(marked), gl::StrSpan(at), id(at));
    };
    ASSERT_TRUE(visible(kTrialKey, "main"));
    ASSERT_TRUE(visible(kTrialKey, served));
    ASSERT_TRUE(visible(kTrialKey, catcher));
    ASSERT_FALSE(visible(kTrialKey, plain));
    ASSERT_FALSE(visible(kTrialKey, unserved));
    ASSERT_FALSE(visible("(in3[u_2,u_9,marker,u_4])", served));

    fileEntities(f.memory, kTrialKey, entities, std::string(), served);
    const int64_t atMain = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, kTrialKey,
        std::string("main"));
    const int64_t atServed = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, kTrialKey, served);
    const auto keys = [&](const std::string& at) {
        gl::ScratchScope frame(f.arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<int64_t> out(&f.arena, &dirty);
        admission.matchingVisibleIntegrationDemands(f.memory, gl::StrSpan(kTrialKey), gl::StrSpan(at), id(at),
            out, f.arena);
        std::vector<int64_t> result;
        for (int32_t i = 0; i < out.size(); ++i) result.push_back(out[i]);
        return result;
    };
    ASSERT_TRUE(keys(served) == (std::vector<int64_t>{ atServed, atMain }));
    ASSERT_TRUE(keys("main") == std::vector<int64_t>{ atMain });
    ASSERT_TRUE(keys(catcher) == std::vector<int64_t>{ atMain });
    ASSERT_TRUE(keys(unserved).empty());
}

// A gated route-3 demand at main serves a source disintegrated in an OR case
// below a catcher: the trial opens below that case and nothing parks. In a
// plain child scope the same source parks.
TEST(ancestor_integration_demand, ancestor_demand_opens_a_trial_in_an_or_case) {
    TrialFixture f;
    fileInstruction(f.memory, kTrialKey, { "(in2[u_5,u_6,marker])", "(implication58[u_6,marker])" });
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = f.scope(f.memory.nameMap.lookup(gl::StrSpan(catcher)), kOrCasePayload);
    const gl::NameId servedId = f.memory.nameMap.lookup(gl::StrSpan(served));
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate(served, false, output));
    const int64_t key = gl::packOriginKey(f.analyzer.rejectedSources.canonicalExistenceId(f.memory,
        gl::StrSpan(f.source), servedId), servedId);
    const gl::IntegrationTrialRec* trial = f.memory.lbMemory.integrationTrials.find(key);
    ASSERT_TRUE(trial != nullptr);
    ASSERT_EQ(trial->status, gl::IntegrationTrialRec::kOpen);
    ASSERT_EQ(f.memory.nameMap.parentOf(trial->trialScope), servedId);
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.empty());
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 0);

    TrialFixture g;
    fileInstruction(g.memory, kTrialKey, { "(in2[u_5,u_6,marker])", "(implication58[u_6,marker])" });
    const std::string plain = g.scope(gl::NameMap::MAIN_ID, "case_child");
    gl::DisintProducts parked(&g.arena);
    g.disintegrate(plain, false, parked);
    ASSERT_TRUE(g.memory.lbMemory.integrationTrials.empty());
    ASSERT_TRUE(g.memory.overallHashMemory.rejectedMapIntegration.lookup(gl::mintTemplateKey(
        g.memory.templateInterner, g.memory.nameMap, g.marker, plain)) != 0);
}

// A route-3 demand filed at main after a source parked wakes the park in an OR
// case it serves; the parks in a plain child and in an OR case below a plain
// child stay.
TEST(ancestor_integration_demand, new_demand_wakes_the_parks_in_the_or_cases_it_serves) {
    TrialFixture f;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = f.scope(id(catcher), kOrCasePayload);
    const std::string plain = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const std::string unserved = f.scope(id(plain), kOrCasePayload);
    // The source arrives in the three scopes before any demand, the OR case
    // below the plain child first (a statement known at a parent is not
    // stored again below it): it parks in each with its history there.
    f.depositLocal(served);
    f.depositLocal(unserved);
    f.depositLocal(plain);
    for (const std::string& at : { served, plain, unserved })
        ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(gl::mintTemplateKey(
            f.memory.templateInterner, f.memory.nameMap, f.marker, at)) != 0);
    ASSERT_EQ(f.receipt(served) & 8, 0);
    fileEntities(f.memory, kTrialKey, instructionEntities(kTrialKey, { "(in2[u_5,u_6,marker])" }, {}));
    const int32_t mailed = f.memory.sameIterationInternalMail.statements_.count();
    f.analyzer.rejectedSourceReplay.wakeDescendantIntegrationParks(f.memory, gl::StrSpan(f.marker), sp("main"));
    ASSERT_EQ(f.receipt(served) & 8, 8);
    ASSERT_EQ(f.receipt(plain) & 8, 0);
    ASSERT_EQ(f.receipt(unserved) & 8, 0);
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed + 1);

    // A wake from the plain child, which serves the unserved case but owns no
    // demand, queues nothing.
    f.analyzer.rejectedSourceReplay.wakeDescendantIntegrationParks(f.memory, gl::StrSpan(f.marker),
        gl::StrSpan(plain));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed + 1);
    ASSERT_EQ(f.receipt(unserved) & 8, 0);
}

// A wildcard key (`pi_` at one non-marker position) is visible to every query
// that agrees with it at the other positions, whatever the query holds at the
// wildcard, once the block records the wildcard token; the matching demands
// list it (D-586).
TEST(two_marker_wildcard, wildcard_key_matches_any_value_at_its_open_argument) {
    TrialFixture f;
    const std::string wildcardKey = "(in3[u_2,pi_,marker,u_4])";
    fileEntities(f.memory, wildcardKey, instructionEntities(wildcardKey, { "(in2[u_5,u_6,marker])" }, {}));
    gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
    const gl::NameId mainId = f.memory.nameMap.lookup(sp("main"));
    const auto visible = [&](const std::string& marked) {
        return admission.integrationDemandVisible(f.memory, gl::StrSpan(marked), sp("main"), mainId);
    };
    // Without the recorded token only the exact text could match.
    ASSERT_FALSE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));
    ASSERT_FALSE(visible("(in3[u_2,u_3,marker,u_4])"));
    f.memory.overallHashMemory.hasWildcardIntegrationKey = true;
    ASSERT_TRUE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));
    ASSERT_TRUE(visible("(in3[u_2,u_3,marker,u_4])"));
    ASSERT_TRUE(visible("(in3[u_2,u_9,marker,u_4])"));
    ASSERT_FALSE(visible("(in3[u_7,u_3,marker,u_4])"));
    ASSERT_FALSE(visible("(in3[u_2,u_3,u_4,marker])"));

    const int64_t pk = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, wildcardKey,
        std::string("main"));
    gl::ScratchScope frame(f.arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> out(&f.arena, &dirty);
    admission.matchingVisibleIntegrationDemands(f.memory, sp("(in3[u_2,u_9,marker,u_4])"), sp("main"), mainId,
        out, f.arena);
    ASSERT_EQ(out.size(), 1);
    ASSERT_TRUE(out[0] == pk);
}

// A new wildcard key wakes the park it admits at its scope; a wildcard key that
// differs at a fixed argument, or one of another predicate, wakes nothing
// (D-586).
TEST(two_marker_wildcard, wildcard_key_wakes_the_parks_it_admits) {
    TrialFixture f;
    f.depositLocal();
    ASSERT_TRUE(f.memory.overallHashMemory.rejectedMapIntegration.lookup(gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, f.marker, std::string("main"))) != 0);
    f.memory.overallHashMemory.hasWildcardIntegrationKey = true;
    const int32_t mailed = f.memory.sameIterationInternalMail.statements_.count();

    const std::string other = "(in3[u_7,pi_,marker,u_4])";
    fileEntities(f.memory, other, instructionEntities(other, { "(in2[u_5,u_6,marker])" }, {}));
    f.analyzer.rejectedSourceReplay.wakeWildcardIntegrationParks(f.memory, sp("(in3[7,pi_,marker,4])"), sp("main"));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed);
    f.analyzer.rejectedSourceReplay.wakeWildcardIntegrationParks(f.memory, sp("(in2[pi_,marker,5])"), sp("main"));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed);

    const std::string wildcardKey = "(in3[u_2,pi_,marker,u_4])";
    fileEntities(f.memory, wildcardKey, instructionEntities(wildcardKey, { "(in2[u_5,u_6,marker])" }, {}));
    f.analyzer.rejectedSourceReplay.wakeWildcardIntegrationParks(f.memory, sp("(in3[2,pi_,marker,4])"), sp("main"));
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailed + 1);
}

// An existence part whose signature arguments are all fixed has its fixed
// witness among them only when a name doubles as both: then the integration
// stops (D-590). A distinct fixed witness,
// a bound witness and a part with an open argument do not count.
TEST(doubled_existence_witness, fixed_witness_among_its_own_arguments_is_detected) {
    TrialFixture f;
    gl::ScratchScope frame(f.arena);
    const auto doubled = [&](const std::string& signature, const std::vector<std::string>& elements) {
        gl::WorkInstruction wi(&f.arena);
        const int32_t mark = wi.elemMark();
        for (const std::string& element : elements) wi.addElement(gl::StrSpan(element));
        wi.commitEntity(sp("existence"), gl::StrSpan(signature), sp(""), 4, mark);
        wi.setMarkedGoal(sp("(goal54[1,2,3,4,5,6])"));
        wi.setGoal(sp("(goal54[1,2,3,4,5,6])"));
        return gl::tests::IntegrationProcessorFixture::witnessDoublesAsArgument(f.analyzer.integrationProcessor, wi);
    };
    // existence96[u_1,u_2,u_3,u_4]: (in[w,u_1]) and (in3[u_2,u_3,w,u_4]).
    ASSERT_TRUE(doubled("(existence96[u_1,u_2,u_3,u_4])", { "(in[u_3,u_1])", "(in3[u_2,u_3,u_3,u_4])" }));
    ASSERT_FALSE(doubled("(existence96[u_1,u_2,u_3,u_4])", { "(in[u_9,u_1])", "(in3[u_2,u_3,u_9,u_4])" }));
    ASSERT_FALSE(doubled("(existence96[u_1,u_2,u_3,u_4])", { "(in[pi_lev_2_0,u_1])", "(in3[u_2,u_3,pi_lev_2_0,u_4])" }));
    ASSERT_FALSE(doubled("(existence96[u_1,pi_lev_2_1,u_3,u_4])", { "(in[u_3,u_1])", "(in3[pi_lev_2_1,u_3,u_3,u_4])" }));
}

// A gate-free route-3 demand at main admits a source at once in a scope it
// serves, while the source parks in a plain child scope. Before a hypothesis
// shot on the path the admission leaves main's instruction untouched; after a
// shot at the catcher between the case and main it records the witness there.
TEST(ancestor_integration_demand, served_scopes_admit_and_update_only_after_a_shot) {
    TrialFixture g;
    g.defineLinkedSource();
    fileEntities(g.memory, kTrialKey, registeredLinkInstruction(g));
    const std::string plain = g.scope(gl::NameMap::MAIN_ID, "case_child");
    gl::DisintProducts parked(&g.arena);
    ASSERT_FALSE(g.disintegrate(plain, false, parked));
    ASSERT_EQ(g.memory.startInt, 0);
    ASSERT_EQ(committedValues(g.memory, kTrialKey), 0);
    ASSERT_TRUE(g.memory.overallHashMemory.rejectedMapIntegration.lookup(gl::mintTemplateKey(
        g.memory.templateInterner, g.memory.nameMap, g.marker, plain)) != 0);

    TrialFixture h;
    h.defineLinkedSource();
    fileEntities(h.memory, kTrialKey, registeredLinkInstruction(h));
    const std::string catcher = h.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = h.scope(h.memory.nameMap.lookup(gl::StrSpan(catcher)), kOrCasePayload);
    gl::DisintProducts admitted(&h.arena);
    ASSERT_TRUE(h.disintegrate(served, false, admitted));
    ASSERT_EQ(h.memory.startInt, 1);
    ASSERT_TRUE(h.memory.lbMemory.integrationTrials.empty());
    ASSERT_EQ(committedValues(h.memory, kTrialKey), 0);

    TrialFixture s;
    s.defineLinkedSource();
    fileEntities(s.memory, kTrialKey, registeredLinkInstruction(s));
    const std::string shotCatcher = s.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const gl::NameId shotCatcherId = s.memory.nameMap.lookup(gl::StrSpan(shotCatcher));
    const std::string shotCase = s.scope(shotCatcherId, kOrCasePayload);
    s.memory.lbMemory.hypothesisShots.mint(shotCatcherId);
    gl::DisintProducts updated(&s.arena);
    ASSERT_TRUE(s.disintegrate(shotCase, false, updated));
    ASSERT_EQ(s.memory.startInt, 1);
    ASSERT_EQ(committedValues(s.memory, kTrialKey), 1);
}

// The shot check walks from the served scope up to, not including, the owner:
// a shot at the scope or at a scope between counts, one at the owner or beside
// the path does not.
TEST(ancestor_integration_demand, hypothesis_shot_on_path_matrix) {
    TrialFixture f;
    gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = f.scope(id(catcher), kOrCasePayload);
    const std::string sibling = f.scope(id(catcher), kCatcherPayload);
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    ASSERT_FALSE(admission.hypothesisShotOnPath(f.memory, id(served), mainId));
    f.memory.lbMemory.hypothesisShots.mint(mainId);
    f.memory.lbMemory.hypothesisShots.mint(id(sibling));
    ASSERT_FALSE(admission.hypothesisShotOnPath(f.memory, id(served), mainId));
    f.memory.lbMemory.hypothesisShots.mint(id(catcher));
    ASSERT_TRUE(admission.hypothesisShotOnPath(f.memory, id(served), mainId));
    ASSERT_TRUE(admission.hypothesisShotOnPath(f.memory, id(catcher), mainId));
    ASSERT_FALSE(admission.hypothesisShotOnPath(f.memory, id(served), id(catcher)));
    f.memory.lbMemory.hypothesisShots.mint(id(served));
    ASSERT_TRUE(admission.hypothesisShotOnPath(f.memory, id(served), id(catcher)));
}

// The statement door records a statement fired by the induction hypothesis
// (`recursionHead`) as a shot at its scope, whatever the scope's kind.
TEST(ancestor_integration_demand, statement_door_records_a_hypothesis_shot) {
    TrialFixture f;
    const std::string served = f.scope(gl::NameMap::MAIN_ID, kOrCasePayload);
    const gl::NameId servedId = f.memory.nameMap.lookup(gl::StrSpan(served));
    f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan("(in[5,6])"), f.memory, 0, 1, f.levels, 2,
        gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0}, -1, -1, sp("main"), false);
    ASSERT_TRUE(f.memory.lbMemory.hypothesisShots.empty());
    f.analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan("(in[5,7])"), f.memory, 0, 1, f.levels, 2,
        gl::TransientOrigin{true, gl::OriginTag::taskFormulation, nullptr, 0}, -1, -1, gl::StrSpan(served), false,
        false, nullptr, /*recursionHead=*/true);
    ASSERT_EQ(f.memory.lbMemory.hypothesisShots.count(), 1);
    ASSERT_TRUE(f.memory.lbMemory.hypothesisShots.lookup(servedId) != 0);
}

// After a shot, a commit served by an ancestor's demand continues the
// instruction at the OR case as at its owner: the root goal, prepared at
// main, counts as prepared there and is not prepared again with its witness
// fixed, while the existence the new witness completes is prepared at the
// case.
TEST(ancestor_integration_demand, continuation_counts_the_preparations_above_its_scope) {
    TrialFixture f;
    f.defineLinkedSource();
    const std::string root = "(existence55[2,3,4,5,6])";
    fileEntities(f.memory, kTrialKey, registeredLinkInstruction(f), std::string(), std::string("main"), root);
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, root,
        std::string("main")));
    const std::string served = f.scope(gl::NameMap::MAIN_ID, kOrCasePayload);
    // The hypothesis shot in the case: the commit updates main's instruction.
    f.memory.lbMemory.hypothesisShots.mint(f.memory.nameMap.lookup(gl::StrSpan(served)));
    gl::DisintProducts output(&f.arena);
    ASSERT_TRUE(f.disintegrate(served, false, output));
    ASSERT_EQ(f.memory.startInt, 1);
    ASSERT_EQ(committedValues(f.memory, kTrialKey), 1);
    std::vector<std::string> preparedAtCase;
    for (int32_t i = 1; i <= f.memory.integrationPrepared.count(); ++i) {
        gl::StrSpan payload, scope;
        gl::decodeTemplateKeyView(f.memory.integrationPrepared.decode(i), f.memory.templateInterner,
            f.memory.nameMap, payload, scope);
        if (gl::equalSpans(scope, gl::StrSpan(served)))
            preparedAtCase.push_back(std::string(payload.ptr, static_cast<std::size_t>(payload.len)));
    }
    bool completed = false;
    for (const std::string& payload : preparedAtCase) {
        ASSERT_TRUE(payload.rfind("(existence55[", 0) != 0);
        completed = completed || payload.rfind("(existence59[2,5,6,", 0) == 0;
    }
    ASSERT_TRUE(completed);
}

// A record owned at a scope is present there and at every scope below it,
// never above or beside it; an unregistered scope sees nothing, and the exact
// probe at a descendant does not see the owner's record.
TEST(ancestor_integration_demand, present_at_or_above_reads_the_scope_and_its_ancestors) {
    TrialFixture f;
    const std::string child = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const gl::NameId childId = f.memory.nameMap.lookup(gl::StrSpan(child));
    const std::string grandchild = f.scope(childId, "case_grandchild");
    const std::string sibling = f.scope(gl::NameMap::MAIN_ID, "case_sibling");
    const std::string record = "(existence55[2,3,4,5,6])";
    f.memory.integrationPrepared.mint(gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, record,
        child));
    gl::CanonicalTemplateMatcher& templates = f.analyzer.canonicalTemplates;
    const auto present = [&](const std::string& at) {
        return templates.canonicalTemplatePresentAtOrAbove(f.memory, f.memory.integrationPrepared,
            f.memory.lbMemory.canonicalUses.preparedMatches, gl::StrSpan(record), gl::StrSpan(at));
    };
    ASSERT_TRUE(present(child));
    ASSERT_TRUE(present(grandchild));
    ASSERT_FALSE(present("main"));
    ASSERT_FALSE(present(sibling));
    ASSERT_FALSE(present("missing_scope"));
    ASSERT_FALSE(templates.canonicalTemplatePresent(f.memory, f.memory.integrationPrepared,
        f.memory.lbMemory.canonicalUses.preparedMatches, gl::StrSpan(record), gl::StrSpan(grandchild)));
}

namespace {

    /// @brief A supplied row with H15d's conclusion: a * b = c implies that
    ///        two numbers x, y exist with bezEq(c; a, x, b, y) or
    ///        bezEq(c; a, y, b, x), an existence over an OR.
    const char* const kExistenceOverOrRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "!(>[12](in[12,1])(>[13](in[13,1])(&!(bezEq[1,4,5,11,9,12,10,13])!(bezEq[1,4,5,11,9,13,10,12]))))))";

    /// @brief Compile a supplied row in @p analyzer and return its compiled head.
    std::string compiledHeadOf(gl::tests::ProverFixture& analyzer, std::string row) {
        analyzer.structuralCompiler.compileConjecture(row);
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
        return ce::disintegrateImplication(row, links, analyzer.definitions.configurations());
    }

    /// @brief Run the goal door's dry run of @p head (prepareIntegration's
    ///        step 4) at main of a fresh level-2 block and return the names
    ///        of the hypothesis scopes it opened.
    std::vector<std::string> hypothesisScopesOfDryRun(gl::tests::ProverFixture& analyzer,
                                                      const std::string& head) {
        std::vector<std::string> arguments = ce::getArgs(head);
        std::sort(arguments.begin(), arguments.end());
        arguments.erase(std::unique(arguments.begin(), arguments.end()), arguments.end());
        std::vector<gl::StrSpan> run;
        for (const std::string& argument : arguments) run.push_back(gl::StrSpan(argument));
        gl::Memory memory;
        memory.level = 2;   // a block's level: the dry run materializes the existences' witnesses
        memory.nameMap.encode(sp("main"));
        analyzer.integrationProcessor.prepareIntegration(gl::StrSpan(head), run.data(),
            static_cast<int32_t>(run.size()), memory, sp("main"), gl::StrSpan(head),
            /*typedEqualityGoal=*/true);
        std::vector<std::string> scopes;
        const std::string suffix = "_hypo_" + head;
        for (int32_t id = 1; id <= memory.nameMap.nameCount(); ++id) {
            const std::string name = memory.nameMap.decode(id);
            if (name.size() > suffix.size()
                && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
                scopes.push_back(name);
        }
        return scopes;
    }

    /// @brief The first or entity reachable from @p head's compiled entity
    ///        through compiled elements; its name goes to @p orName.
    const gl::LogicalEntity* orUnder(gl::tests::ProverFixture& analyzer, const std::string& head,
                                     std::string& orName) {
        std::vector<std::string> todo{ gl::extractExpressionSpan(gl::StrSpan(head)).toStdString() };
        std::set<std::string> seen;
        while (!todo.empty()) {
            const std::string name = todo.back();
            todo.pop_back();
            if (!seen.insert(name).second) continue;
            const gl::LogicalEntity* le = analyzer.definitions.compiledEntity(gl::StrSpan(name));
            if (le == nullptr) continue;
            if (le->category == "or") {
                orName = name;
                return le;
            }
            for (const std::string& element : le->elements) {
                if (element.empty()) continue;
                todo.push_back(gl::extractExpressionSpan(gl::StrSpan(element)).toStdString());
            }
        }
        return nullptr;
    }

} // namespace

// A supplied row's head may be an existence over an OR (D-643). Compiling the
// row mints its numbered existences and its numbered OR without a core
// configuration. The goal door's dry run (prepareIntegration's step 4) opens
// the existences into their witness typings and stops at the OR, so the
// head's operators and its input variables occur only in unconfigured
// statements; the goal is typed through its parts (I-267), and the (1)-typed
// variables open the hypothesis scope of the goal.
TEST(integration_trial, existence_over_or_goal_is_typed_through_its_parts) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string head = compiledHeadOf(analyzer, kExistenceOverOrRow);
    const gl::StrSpan core = gl::extractExpressionSpan(gl::StrSpan(head));
    ASSERT_TRUE(analyzer.definitions.compiledEntity(core) != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(core) == nullptr);

    // The parts type the row's numbers a, b, c (9, 10, 11) as (1), while N and
    // the two operations (1, 4, 5) take non-(1) types. Hypothetical scope
    // creation during prepareIntegration is retired.
    for (const char* numArg : { "9", "10", "11" }) {
        ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan(numArg)),
                                   sp("(1)")));
    }
    for (const char* otherArg : { "1", "4", "5" }) {
        const gl::StrSpan ds = analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan(otherArg));
        ASSERT_TRUE(ds.len > 0);
        ASSERT_FALSE(gl::equalSpans(ds, sp("(1)")));
    }
    ASSERT_TRUE(hypothesisScopesOfDryRun(analyzer, head).empty());
}

// A goal variable that no configured statement types is typed through the
// goal itself, all its parts together: one unnamed part alone can miss a link
// another part adds. In sequence(N,+,i0,k,Q) => exists P: sequence(N,+,i0,k,P)
// and exists y in N: (P = Q or y = k), the inner existence alone joins Q only
// with P, which nothing in it fixes, so Q would take `=`'s (1); through the
// whole goal, P's sequence slot types Q as a sequence. The inner existence is
// minted first and sorts first, so a search over the unnamed statements in
// sorted order would reach it before the goal. Only the numbers i0 and k
// (2, 9) open hypothesis variables.
TEST(integration_trial, untyped_goal_variable_is_typed_through_the_whole_goal) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string head = compiledHeadOf(analyzer,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "!(>[11](sequence[1,4,2,9,11])(>[12](in[12,1])(&!(=[11,10])!(=[12,9]))))))");
    const gl::StrSpan core = gl::extractExpressionSpan(gl::StrSpan(head));
    ASSERT_TRUE(analyzer.definitions.compiledEntity(core) != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(core) == nullptr);

    const ce::CoreExpressionConfig* sequenceConfig = analyzer.definitions.coreConfig(gl::StrSpan("sequence"));
    ASSERT_TRUE(sequenceConfig != nullptr);
    const std::pair<std::string, bool>* sequenceSet =
        gl::CompiledDefinitionRegistry::findDefinitionSet(sequenceConfig, 5);
    ASSERT_TRUE(sequenceSet != nullptr);
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("10")),
                               gl::StrSpan(sequenceSet->first)));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("2")),
                               sp("(1)")));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("9")),
                               sp("(1)")));
    ASSERT_TRUE(hypothesisScopesOfDryRun(analyzer, head).empty());
}

// A goal typed through its elements types every input variable through
// itself, whatever the dry run's configured statements say: `=` is configured
// (1) on both slots, but it only joins (I-267). In sequence(N,+,i0,k,Q) =>
// exists P: sequence(N,+,i0,k,P) and P = Q, the configured statement
// (=[P,Q]) of the dry run would type Q as (1); the whole goal types Q through
// P's sequence slot. Only the numbers i0 and k (2, 9) are typed as (1).
TEST(integration_trial, goal_typed_through_its_elements_reads_equality_as_a_join) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string head = compiledHeadOf(analyzer,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "!(>[11](sequence[1,4,2,9,11])!(=[11,10]))))");
    const gl::StrSpan core = gl::extractExpressionSpan(gl::StrSpan(head));
    ASSERT_TRUE(analyzer.definitions.compiledEntity(core) != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(core) == nullptr);

    const ce::CoreExpressionConfig* sequenceConfig = analyzer.definitions.coreConfig(gl::StrSpan("sequence"));
    ASSERT_TRUE(sequenceConfig != nullptr);
    const std::pair<std::string, bool>* sequenceSet =
        gl::CompiledDefinitionRegistry::findDefinitionSet(sequenceConfig, 5);
    ASSERT_TRUE(sequenceSet != nullptr);
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("10")),
                               gl::StrSpan(sequenceSet->first)));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("2")),
                               sp("(1)")));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("9")),
                               sp("(1)")));
    ASSERT_TRUE(hypothesisScopesOfDryRun(analyzer, head).empty());
}

// An or minted by OrRuleCompiler::findOrMintOrOperator (an or theorem's or, a
// reduced-or closure) is configured with arity and signature only. A supplied
// row whose OR has the same canonical body reuses that or, so the row's OR
// statement has a configuration that fixes no definition set. Its arguments
// are typed through its elements like an unnamed predicate's: + and * take
// bezEq's operation slots, not `=`'s (1), and only the numbers a, b, c open
// hypothesis variables.
TEST(integration_trial, or_from_the_or_mint_site_is_typed_through_its_elements) {
    std::vector<std::string> orElements;
    int orArity = 0;
    {
        gl::tests::ProverFixture probe("FTA");
        const std::string probeHead = compiledHeadOf(probe, kExistenceOverOrRow);
        std::string probeOr;
        const gl::LogicalEntity* probeEntity = orUnder(probe, probeHead, probeOr);
        ASSERT_TRUE(probeEntity != nullptr);
        orElements = probeEntity->elements;
        orArity = probeEntity->arity;
    }

    gl::tests::ProverFixture analyzer("FTA");
    bool minted = false;
    const std::string mintedOr = analyzer.orRuleCompiler.findOrMintOrOperator(orElements, orArity, &minted, nullptr);
    ASSERT_TRUE(minted);
    const ce::CoreExpressionConfig* orConfig = analyzer.definitions.coreConfig(gl::StrSpan(mintedOr));
    ASSERT_TRUE(orConfig != nullptr);
    ASSERT_TRUE(orConfig->definitionSets.empty());

    const std::string head = compiledHeadOf(analyzer, kExistenceOverOrRow);
    std::string rowOr;
    ASSERT_TRUE(orUnder(analyzer, head, rowOr) != nullptr);
    ASSERT_TRUE(rowOr == mintedOr);   // the row reuses the configured or

    const ce::CoreExpressionConfig* bezEqConfig = analyzer.definitions.coreConfig(gl::StrSpan("bezEq"));
    ASSERT_TRUE(bezEqConfig != nullptr);
    const std::pair<std::string, bool>* plusSet = gl::CompiledDefinitionRegistry::findDefinitionSet(bezEqConfig, 2);
    const std::pair<std::string, bool>* timesSet = gl::CompiledDefinitionRegistry::findDefinitionSet(bezEqConfig, 3);
    ASSERT_TRUE(plusSet != nullptr && timesSet != nullptr);
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("4")),
                               gl::StrSpan(plusSet->first)));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan("5")),
                               gl::StrSpan(timesSet->first)));
    for (const char* numArg : { "9", "10", "11" }) {
        ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(head), gl::StrSpan(numArg)),
                                   sp("(1)")));
    }
    ASSERT_TRUE(hypothesisScopesOfDryRun(analyzer, head).empty());
}

// ScopeTypeResolver::typesThroughElements: a core is typed through its
// compiled elements when it has no config entry (an unnamed predicate of a
// supplied row), its config entry carries no definition set (an or of the
// or-mint site) or it is a generic compact (typedThroughElements: only `=`
// reaches its formals); a configuration that fixes slots keeps the slot
// typing.
TEST(integration_trial, types_through_elements_matrix) {
    std::vector<std::string> orElements;
    int orArity = 0;
    {
        gl::tests::ProverFixture probe("FTA");
        const std::string probeHead = compiledHeadOf(probe, kExistenceOverOrRow);
        std::string probeOr;
        const gl::LogicalEntity* probeEntity = orUnder(probe, probeHead, probeOr);
        ASSERT_TRUE(probeEntity != nullptr);
        orElements = probeEntity->elements;
        orArity = probeEntity->arity;
    }
    gl::tests::ProverFixture analyzer("FTA");
    const auto throughElements = [&](const std::string& core) {
        return gl::ScopeTypeResolver::typesThroughElements(analyzer.definitions.staticImage().coreConfig(gl::StrSpan(core)));
    };

    // Configurations with slot types keep the slot typing.
    ASSERT_FALSE(throughElements("bezEq"));
    ASSERT_FALSE(throughElements("in"));
    ASSERT_FALSE(throughElements("="));
    ASSERT_FALSE(throughElements("AnchorFTA"));

    // An or of the or-mint site: a config entry without definition sets.
    bool minted = false;
    const std::string mintedOr = analyzer.orRuleCompiler.findOrMintOrOperator(orElements, orArity, &minted, nullptr);
    analyzer.definitions.syncStaticImage();
    ASSERT_TRUE(minted);
    ASSERT_TRUE(analyzer.definitions.staticImage().coreConfig(gl::StrSpan(mintedOr)) != nullptr);
    ASSERT_TRUE(throughElements(mintedOr));

    // An unnamed predicate of a supplied row: no config entry.
    const std::string head = compiledHeadOf(analyzer, kExistenceOverOrRow);
    const std::string headCore = gl::extractExpressionSpan(gl::StrSpan(head)).toStdString();
    ASSERT_TRUE(analyzer.definitions.coreConfig(gl::StrSpan(headCore)) == nullptr);
    ASSERT_TRUE(throughElements(headCore));
    ASSERT_TRUE(gl::ScopeTypeResolver::typesThroughElements(nullptr));

    // A generic compact keeps its configured (1) slots and is marked.
    gl::StaticDefSetEntry genericEntries[2] = {
        { gl::StrSpan("1", 1), gl::StrSpan("(1)", 3), false },
        { gl::StrSpan("2", 1), gl::StrSpan("(1)", 3), false }
    };
    gl::StaticCoreConfig generic{};
    generic.definitionSets = gl::StaticSpan<gl::StaticDefSetEntry>{ genericEntries, 2 };
    ASSERT_FALSE(gl::ScopeTypeResolver::typesThroughElements(&generic));
    generic.typedThroughElements = true;
    ASSERT_TRUE(gl::ScopeTypeResolver::typesThroughElements(&generic));
}

// A goal with slot types types its input variables by its own slots, like
// every other reader of I-267 (ScopeTypeResolver::definitionSetOf). The goal
// is the compact of exists w: appendToSequence(n, a, f, w) and w = g,
// configured as the compile-time typing gives it (g a sequence). Its dry run
// opens (appendToSequence[n,a,f,w']) and (=[w',g]); a search for g's type
// over the configured statements in sorted order would meet (=[w',g]) first
// and read `=`'s configured (1). Only the numbers n and a (9, 10) open
// hypothesis variables.
TEST(integration_trial, goal_with_slot_types_reads_equality_as_a_join) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string compact = analyzer.structuralCompiler.compileExpression(
        "!(>[13](appendToSequence[9,10,11,13])!(=[13,12]))");
    // The supporting rule families every compile seam prepares for new
    // entities (StructuralCompiler::compileSupportingFamilies): the dry run
    // opens the existence through its disintegration package.
    analyzer.supportingRuleCompiler.compileContrapositionFamilies();
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    const gl::StrSpan core = gl::extractExpressionSpan(gl::StrSpan(compact));
    ASSERT_TRUE(analyzer.definitions.compiledEntity(core) != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(core) == nullptr);

    // The configuration the compile-time typing gives the compact: each slot
    // takes its argument's type through appendToSequence's slots.
    const ce::CoreExpressionConfig* append = analyzer.definitions.coreConfig(gl::StrSpan("appendToSequence"));
    ASSERT_TRUE(append != nullptr);
    ce::CoreExpressionConfig cfg;
    const std::vector<std::string> args = ce::getArgs(compact);
    cfg.arity = static_cast<int>(args.size());
    cfg.signature = gl::DefinitionExpansion::removeUPrefixFromArguments(
        analyzer.definitions.compiledEntity(core)->signature);
    cfg.definition = cfg.signature;
    const std::map<std::string, int> appendSlot = { { "9", 1 }, { "10", 2 }, { "11", 3 }, { "12", 4 } };
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto slot = appendSlot.find(args[i]);
        ASSERT_TRUE(slot != appendSlot.end());
        const std::pair<std::string, bool>* ds = gl::CompiledDefinitionRegistry::findDefinitionSet(append, slot->second);
        ASSERT_TRUE(ds != nullptr);
        cfg.definitionSets[std::to_string(i + 1)] = std::make_pair(ds->first, false);
    }
    gl::CompiledDefinitionFixture::coreExpressionMap(analyzer.definitions)[core.toStdString()] = cfg;
    analyzer.definitions.syncStaticImage();
    ASSERT_FALSE(gl::ScopeTypeResolver::typesThroughElements(analyzer.definitions.staticImage().coreConfig(core)));

    const std::pair<std::string, bool>* appendSeqSet =
        gl::CompiledDefinitionRegistry::findDefinitionSet(append, 4);
    ASSERT_TRUE(appendSeqSet != nullptr);
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(compact), gl::StrSpan("9")),
                               sp("(1)")));
    ASSERT_TRUE(gl::equalSpans(analyzer.scopeTypes.definitionSetOf(gl::StrSpan(compact), gl::StrSpan("10")),
                               sp("(1)")));
    const gl::StrSpan gType = analyzer.scopeTypes.definitionSetOf(gl::StrSpan(compact), gl::StrSpan("12"));
    ASSERT_TRUE(gl::equalSpans(gType, gl::StrSpan(appendSeqSet->first)));
    ASSERT_FALSE(gl::equalSpans(gType, sp("(1)")));
    ASSERT_TRUE(hypothesisScopesOfDryRun(analyzer, compact).empty());
}

// A compact whose formals only `=` reaches is type-generic: compilation reuse
// hands it to arguments of any type, and I-267 types such a group only after
// reading all its constraints. The row sequence(N,+,i0,k,Q) =>
// exists P: sequence(N,+,i0,k,P) and exists y in N: (P = Q or y = k) mints its
// or (P = Q or y = k) unconfigured when the row compiles; the next batch
// configures it (StructuralCompiler::extendCoreExpressionMap). Typed together
// with a sequence for P, the configured or must give Q P's sequence type, not
// fix P and Q as numbers.
TEST(integration_trial, equality_only_or_configured_in_the_next_batch_keeps_its_arguments_open) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string head = compiledHeadOf(analyzer,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "!(>[11](sequence[1,4,2,9,11])(>[12](in[12,1])(&!(=[11,10])!(=[12,9]))))))");
    std::string orName;
    const gl::LogicalEntity* orEntity = orUnder(analyzer, head, orName);
    ASSERT_TRUE(orEntity != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(gl::StrSpan(orName)) == nullptr);
    gl::tests::StructuralCompilerFixture::extendCoreExpressionMap(analyzer.structuralCompiler);
    const gl::StaticCoreConfig* orConfig = analyzer.definitions.staticImage().coreConfig(gl::StrSpan(orName));
    ASSERT_TRUE(orConfig != nullptr);

    // The or's instance: the two formals of its first equality take P and Q,
    // the other formals y and k.
    const std::vector<std::string> formals = ce::getArgs(orEntity->signature);
    std::string firstEquality;
    for (const std::string& element : orEntity->elements)
        if (!element.empty() && firstEquality.empty())
            firstEquality = element[0] == '!' ? element.substr(1) : element;
    const std::vector<std::string> joined = ce::getArgs(firstEquality);
    ASSERT_EQ(static_cast<int32_t>(joined.size()), 2);
    const char* const others[] = { "12", "9" };
    int32_t nextOther = 0;
    std::string instance = "(" + orName + "[";
    for (std::size_t i = 0; i < formals.size(); ++i) {
        if (i > 0) instance += ",";
        if (formals[i] == joined[0]) instance += "11";
        else if (formals[i] == joined[1]) instance += "10";
        else {
            ASSERT_TRUE(nextOther < 2);
            instance += others[nextOther++];
        }
    }
    instance += "])";
    ASSERT_TRUE(gl::ScopeTypeResolver::typesThroughElements(orConfig));

    const ce::CoreExpressionConfig* sequenceConfig = analyzer.definitions.coreConfig(gl::StrSpan("sequence"));
    ASSERT_TRUE(sequenceConfig != nullptr);
    const std::pair<std::string, bool>* sequenceSet =
        gl::CompiledDefinitionRegistry::findDefinitionSet(sequenceConfig, 5);
    ASSERT_TRUE(sequenceSet != nullptr);
    gl::VarTypeTable table;
    gl::ScopeTypeResolver::typeLeafInto(analyzer.definitions, gl::StrSpan(std::string("(sequence[1,4,2,9,11])")), table);
    gl::ScopeTypeResolver::typeLeafInto(analyzer.definitions, gl::StrSpan(instance), table);
    const int32_t q = table.indexOf(gl::StrSpan("10", 2));
    ASSERT_TRUE(q >= 0);
    ASSERT_TRUE(gl::equalSpans(gl::ScopeTypeResolver::resolvedLabel(analyzer.definitions, table, q),
                               gl::StrSpan(sequenceSet->first)));
}

// A compact with one formal only `=` reaches is typed through its elements in
// context even when other formals are fixed (I-267,
// StructuralCompiler::extendCoreExpressionMap): the row
// sequence(N,+,i0,k,Q) => exists P: sequence(N,+,i0,k,P) and (P = Q or k in N)
// mints its or (a = b or c in S) unconfigured; the next batch configures it
// (1),(1),(1),P(1). Typed beside a sequence for P, the configured or must give
// Q P's sequence type, not fix P as a number.
TEST(integration_trial, or_with_fixed_and_equality_formals_is_typed_through_its_elements_in_context) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string head = compiledHeadOf(analyzer,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "!(>[11](sequence[1,4,2,9,11])(&!(=[11,10])!(in[9,1])))))");
    std::string orName;
    const gl::LogicalEntity* orEntity = orUnder(analyzer, head, orName);
    ASSERT_TRUE(orEntity != nullptr);
    ASSERT_TRUE(analyzer.definitions.coreConfig(gl::StrSpan(orName)) == nullptr);
    gl::tests::StructuralCompilerFixture::extendCoreExpressionMap(analyzer.structuralCompiler);
    const gl::StaticCoreConfig* orConfig = analyzer.definitions.staticImage().coreConfig(gl::StrSpan(orName));
    ASSERT_TRUE(orConfig != nullptr);

    // The or's instance: the formals of its equality take P (11) and Q (10),
    // those of its membership k (9) and N (1).
    std::vector<std::string> equalityFormals, memberFormals;
    for (const std::string& element : orEntity->elements) {
        if (element.empty()) continue;
        const std::string body = element[0] == '!' ? element.substr(1) : element;
        const std::string core = ce::extractExpression(body);
        if (core == "=") equalityFormals = ce::getArgs(body);
        else if (core == "in") memberFormals = ce::getArgs(body);
    }
    ASSERT_EQ(static_cast<int32_t>(equalityFormals.size()), 2);
    ASSERT_EQ(static_cast<int32_t>(memberFormals.size()), 2);
    std::string instance = "(" + orName + "[";
    const std::vector<std::string> formals = ce::getArgs(orEntity->signature);
    for (std::size_t i = 0; i < formals.size(); ++i) {
        if (i > 0) instance += ",";
        if (formals[i] == equalityFormals[0]) instance += "11";
        else if (formals[i] == equalityFormals[1]) instance += "10";
        else if (formals[i] == memberFormals[0]) instance += "9";
        else if (formals[i] == memberFormals[1]) instance += "1";
        else ASSERT_TRUE(false);
    }
    instance += "])";
    ASSERT_TRUE(gl::ScopeTypeResolver::typesThroughElements(orConfig));

    const ce::CoreExpressionConfig* sequenceConfig = analyzer.definitions.coreConfig(gl::StrSpan("sequence"));
    ASSERT_TRUE(sequenceConfig != nullptr);
    const std::pair<std::string, bool>* sequenceSet =
        gl::CompiledDefinitionRegistry::findDefinitionSet(sequenceConfig, 5);
    ASSERT_TRUE(sequenceSet != nullptr);
    const std::string sequenceLeaf = "(sequence[1,4,2,9,11])";
    gl::VarTypeTable table;
    gl::ScopeTypeResolver::typeLeafInto(analyzer.definitions, gl::StrSpan(sequenceLeaf), table);
    gl::ScopeTypeResolver::typeLeafInto(analyzer.definitions, gl::StrSpan(instance), table);
    const int32_t q = table.indexOf(gl::StrSpan("10", 2));
    ASSERT_TRUE(q >= 0);
    ASSERT_TRUE(gl::equalSpans(gl::ScopeTypeResolver::resolvedLabel(analyzer.definitions, table, q),
                               gl::StrSpan(sequenceSet->first)));
}

// The collectors list, in park order, the parks a scope's demand serves and
// the parks at or above a scope; inside a canonical maintenance pass the list
// form of the descendant wake queues exactly the served park.
TEST(ancestor_integration_demand, collected_park_lists_hold_the_served_and_visible_parks) {
    TrialFixture f;
    const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
    const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
    const std::string served = f.scope(id(catcher), kOrCasePayload);
    const std::string plain = f.scope(gl::NameMap::MAIN_ID, "case_child");
    const std::string unserved = f.scope(id(plain), kOrCasePayload);
    f.depositLocal(served);
    f.depositLocal(unserved);
    f.depositLocal(plain);
    const auto park = [&](const std::string& at) {
        return gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, f.marker, at);
    };
    const auto collect = [&](bool servedParks, gl::NameId scope, gl::StrSpan head = gl::StrSpan()) {
        std::vector<int64_t> out;
        gl::ScratchScope frame(f.arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<int64_t> keys(&f.arena, &dirty);
        if (servedParks) f.analyzer.rejectedSourceReplay.collectServedIntegrationParks(f.memory, scope, head, keys);
        else f.analyzer.rejectedSourceReplay.collectVisibleIntegrationParks(f.memory, scope, keys);
        for (int32_t i = 0; i < keys.size(); ++i) out.push_back(keys[i]);
        return out;
    };
    ASSERT_TRUE(collect(true, gl::NameMap::MAIN_ID) == std::vector<int64_t>({ park(served) }));
    // A head lists only parks of that predicate.
    const std::string markerHead = std::string(f.marker).substr(0, std::string(f.marker).find('[') + 1);
    ASSERT_TRUE(collect(true, gl::NameMap::MAIN_ID, gl::StrSpan(markerHead)) == std::vector<int64_t>({ park(served) }));
    ASSERT_TRUE(collect(true, gl::NameMap::MAIN_ID, sp("(zz[")).empty());
    ASSERT_TRUE(collect(true, id(plain)) == std::vector<int64_t>({ park(unserved) }));
    ASSERT_TRUE(collect(false, gl::NameMap::MAIN_ID).empty());
    ASSERT_TRUE(collect(false, id(unserved)) == std::vector<int64_t>({ park(unserved), park(plain) }));

    fileEntities(f.memory, kTrialKey, instructionEntities(kTrialKey, { "(in2[u_5,u_6,marker])" }, {}));
    f.memory.lbMemory.canonicalUses.deferWakes = true;
    {
        gl::ScratchScope frame(f.arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<int64_t> list(&f.arena, &dirty);
        f.analyzer.rejectedSourceReplay.collectServedIntegrationParks(f.memory, gl::NameMap::MAIN_ID, gl::StrSpan(), list);
        f.analyzer.rejectedSourceReplay.wakeDescendantIntegrationParks(f.memory, gl::StrSpan(f.marker), sp("main"), list);
    }
    ASSERT_EQ(f.memory.lbMemory.canonicalUses.wakeKinds.count(), 1);
    ASSERT_TRUE(f.memory.lbMemory.canonicalUses.wakeKinds.find(park(served)) != nullptr);
    f.analyzer.rejectedSourceReplay.drainCanonicalWakes(f.memory);
    ASSERT_EQ(f.receipt(served) & 8, 8);
    ASSERT_EQ(f.receipt(unserved) & 8, 0);
}

// Lookup of parked source canonical identity never mints on miss or caches 0,
// tracks canonicalUses.version, queueParkedExistence skips already-completed
// sources before admission probing, and AdmissionMemory duplicate-key wakes
// coalesce cleanly while preserving every filed demand record and !commit early-out.
TEST(ancestor_integration_demand, park_replay_precheck_and_visit_cache_preserve_semantics) {
    TrialFixture f;
    f.memory.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);

    // 1. lookupCanonicalExistenceIdOfParked: never mints or caches 0 on un-interned source;
    // returns exact canonical id once minted and invalidates on canonicalUses.version bump.
    const int32_t srcValId = f.memory.valueInterner.encode(gl::StrSpan(f.source));
    ASSERT_EQ(f.memory.nameMap.lookup(gl::StrSpan(f.source)), 0);

    gl::ScratchScope cacheFrame(f.arena);
    gl::Memory::CanonicalExistenceIdCache cache;
    cache.keys = reinterpret_cast<int64_t*>(f.arena.resolve(f.arena.alloc(
        static_cast<int32_t>(sizeof(int64_t) * gl::Memory::CanonicalExistenceIdCache::kSlots),
        alignof(int64_t))));
    cache.ids = reinterpret_cast<gl::NameId*>(f.arena.resolve(f.arena.alloc(
        static_cast<int32_t>(sizeof(gl::NameId) * gl::Memory::CanonicalExistenceIdCache::kSlots),
        alignof(gl::NameId))));
    std::memset(cache.keys, 0, sizeof(int64_t) * gl::Memory::CanonicalExistenceIdCache::kSlots);
    cache.version = f.memory.lbMemory.canonicalUses.version;
    f.memory.existenceIdCache = &cache;

    ASSERT_EQ(f.analyzer.rejectedSources.lookupCanonicalExistenceIdOfParked(
        f.memory, srcValId, gl::StrSpan(f.source), gl::NameMap::MAIN_ID), 0);
    ASSERT_EQ(f.memory.nameMap.lookup(gl::StrSpan(f.source)), 0);
    const gl::NameId mintedId = f.analyzer.rejectedSources.canonicalExistenceId(
        f.memory, gl::StrSpan(f.source), gl::NameMap::MAIN_ID);
    ASSERT_NE(mintedId, 0);
    ASSERT_EQ(f.analyzer.rejectedSources.lookupCanonicalExistenceIdOfParked(
        f.memory, srcValId, gl::StrSpan(f.source), gl::NameMap::MAIN_ID), mintedId);
    // Repeated lookup hits the non-zero cache entry, and version bump invalidates cleanly.
    ASSERT_EQ(f.analyzer.rejectedSources.lookupCanonicalExistenceIdOfParked(
        f.memory, srcValId, gl::StrSpan(f.source), gl::NameMap::MAIN_ID), mintedId);
    ++f.memory.lbMemory.canonicalUses.version;
    ASSERT_EQ(f.analyzer.rejectedSources.lookupCanonicalExistenceIdOfParked(
        f.memory, srcValId, gl::StrSpan(f.source), gl::NameMap::MAIN_ID), mintedId);
    ASSERT_EQ(cache.version, f.memory.lbMemory.canonicalUses.version);
    f.memory.existenceIdCache = nullptr;

    // 2. Pre-demand completion skip + wake deduplication across duplicate records.
    f.analyzer.parameters.trackHistory = false;
    f.park("main");
    f.memory.recursionAuxyImplId = 0;
    f.memory.nameMap.encode(sp("(in3[u_2,u_3,marker,u_4])"));
    fileInstruction(f.memory, "(in3[u_2,u_3,marker,u_4])", { "(in2[u_5,u_6,marker])" });
    f.demand("main");

    // Pre-mark the canonical source as already completed for construction kind 2 at main.
    const int64_t receiptKey = gl::packOriginKey(mintedId, gl::NameMap::MAIN_ID);
    f.memory.existenceReplays.upsert(receiptKey, 2);
    const int32_t mailBefore = f.memory.sameIterationInternalMail.statements_.count();
    f.wake("main");
    ASSERT_EQ(f.memory.sameIterationInternalMail.statements_.count(), mailBefore);

    // Clear the completed bit so the parked source becomes eligible and test two-pass
    // duplicate-key wake coalescing in drainAdmissionKeysAlgebra & drainAdmissionKeysOrdis2.
    f.memory.existenceReplays.erase(receiptKey);
    f.analyzer.rejectedSources.updateRejectedMap(
        sp("(in3[2,3,marker,4])"), gl::StrSpan(f.source), 0, 1, f.levels, 2,
        f.memory.overallHashMemory, f.memory, sp("main"));
    f.analyzer.rejectedSources.updateRejectedMap(
        sp("(in3[2,3,marker,4])"), gl::StrSpan(f.source), 1, 1, f.levels, 2,
        f.memory.overallHashMemory, f.memory, sp("main"));

    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto seal = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
    };
    const gl::SealedString algElem1[1] = { seal("(in3[2,3,c,4])") };
    const gl::SealedString algElem2[1] = { seal("(in3[2,3,d,4])") };
    gl::StagedAdmissionValue av1, av2;
    av1.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, algElem1, 1);
    av2.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, algElem2, 1);
    f.memory.admissionKeysAlgebra.push_back(gl::AdmissionKeyAlgebraRecord{
        gl::SealedExpressionWithValidity{ seal("(in3[2,3,marker,4])"), seal("main") }, av1 });
    f.memory.admissionKeysAlgebra.push_back(gl::AdmissionKeyAlgebraRecord{
        gl::SealedExpressionWithValidity{ seal("(in3[2,3,marker,4])"), seal("main") }, av2 });

    const int64_t algPk = gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, std::string("(in3[2,3,marker,4])"), std::string("main"));
    f.analyzer.admissionMemory.drainAdmissionKeysAlgebra(f.memory);
    f.memory.admissionKeysAlgebra.clear();
    // Both admission records under the duplicate key are preserved and !commit returns true.
    ASSERT_EQ(f.memory.overallHashMemory.admissionMap.runLen(
        f.memory.overallHashMemory.admissionMap.lookup(algPk)), 2);
    ASSERT_TRUE(f.analyzer.admissionMemory.isAdmittedIncludingAncestors(
        f.memory, sp("(in3[2,3,marker,4])"), sp("marker"), sp("(in3[2,3,marker,4])"), sp("main"),
        nullptr, false));
    // Re-queued once per receipt (state bits pending = 1 << 2 = 4).
    ASSERT_EQ(f.receipt("main") & 4, 4);

    // Duplicate Ordis2 records under the same key coalesce to a single wake while filing all blobs.
    const gl::SealedString ordKey = seal("(preorder[1,4,a,b])");
    const gl::SealedString ordScope = seal("main");
    f.memory.admissionKeysOrdis2.push_back(gl::Ordis2DemandRecord{
        ordKey, ordScope, f.memory.ruleInterner.encode("(>[](dummy1[u_1])(d1[u_1]))"), gl::SealedSpan<int>{} });
    f.memory.admissionKeysOrdis2.push_back(gl::Ordis2DemandRecord{
        ordKey, ordScope, f.memory.ruleInterner.encode("(>[](dummy2[u_1])(d2[u_1]))"), gl::SealedSpan<int>{} });
    const int64_t ordPk = gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, std::string("(preorder[1,4,a,b])"), std::string("main"));
    f.analyzer.admissionMemory.drainAdmissionKeysOrdis2(f.memory);
    f.memory.admissionKeysOrdis2.clear();
    ASSERT_EQ(f.memory.overallHashMemory.admissionMapOrdis2.runLen(
        f.memory.overallHashMemory.admissionMapOrdis2.lookup(ordPk)), 2);

    pages.seal();
    pages.freePages();
}

// Rule-18 direct unit test: production equi-rewriter sets
// HashMemory::hasWildcardIntegrationKey iff a rewritten integration key carries
// `pi_`, and clears cleanly on HashMemory::clear() and releaseAllCold().
TEST(two_marker_wildcard, has_wildcard_flag_tracks_filing_and_resets) {
    TrialFixture f;
    ASSERT_FALSE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));

    // Rewriting a concrete non-wildcard key leaves the flag false.
    fileEntities(f.memory, "(in3[u_b,u_3,marker,u_4])",
                 instructionEntities("(in3[u_b,u_3,marker,u_4])", { "(in2[u_5,u_6,marker])" }, {}));
    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "a", "b" }, f.memory.nameMap);
    f.memory.lbMemory.canonicalUses.deferWakes = true;
    f.analyzer.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMapIntegration(
        cls, f.memory, sp("main"));
    f.analyzer.rejectedSourceReplay.drainCanonicalWakes(f.memory);
    ASSERT_FALSE(f.memory.overallHashMemory.hasWildcardIntegrationKey);
    ASSERT_FALSE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));

    // Rewriting an integration key that carries `pi_` raises the flag through production code.
    fileEntities(f.memory, "(in3[u_b,pi_,marker,u_4])",
                 instructionEntities("(in3[u_b,pi_,marker,u_4])", { "(in2[u_5,u_6,marker])" }, {}));
    f.memory.lbMemory.canonicalUses.deferWakes = true;
    f.analyzer.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMapIntegration(
        cls, f.memory, sp("main"));
    f.analyzer.rejectedSourceReplay.drainCanonicalWakes(f.memory);
    ASSERT_TRUE(f.memory.overallHashMemory.hasWildcardIntegrationKey);
    ASSERT_TRUE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));

    f.memory.overallHashMemory.clear();
    ASSERT_FALSE(f.memory.overallHashMemory.hasWildcardIntegrationKey);
    ASSERT_FALSE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));

    f.memory.overallHashMemory.hasWildcardIntegrationKey = true;
    f.memory.overallHashMemory.releaseAllCold();
    ASSERT_FALSE(f.memory.overallHashMemory.hasWildcardIntegrationKey);
    ASSERT_FALSE(gl::AdmissionMemory::integrationWildcardFiled(f.memory));
}

// Rule-18 direct unit test: when an equivalence class rekeys an integration
// demand key (e.g., y2 -> y1), already-known flat statements at the same scope
// matching the rewritten key are replayed through drainCanonicalWakes even when
// the statement was already canonical and arrived before the key moved.
TEST(admission_integration_rewrite, rekeyed_key_replays_matching_known_statements) {
    TrialFixture f;
    const gl::NameId y1Id = f.memory.nameMap.encode(sp("y1"));
    const gl::NameId y2Id = f.memory.nameMap.encode(sp("y2"));
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId orScopeId = f.memory.nameMap.encode(sp("main_or_1"));
    // Populate complete canonical member snapshot for {y1, y2} -> y1.
    f.memory.lbMemory.canonicalMemberRepresentatives.upsert(
        gl::packInt32Pair(y1Id, mainId), gl::packCanonicalMemberRecord(y1Id, 0, false));
    f.memory.lbMemory.canonicalMemberRepresentatives.upsert(
        gl::packInt32Pair(y2Id, mainId), gl::packCanonicalMemberRecord(y1Id, 0, false));

    // Known statements present before the key is rekeyed.
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("(in3[w_match,y1,1,5])")), mainId), true, false);
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("(in3[w_other,z9,1,5])")), mainId), true, false);
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("!(in3[w_neg,y1,1,5])")), mainId), true, false);
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("(in3[w_scope,y1,1,5])")), orScopeId), true, false);
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("(in3[w_a,w_b,y1,5])")), mainId), true, false);
    gl::upsertStatementKey(f.memory.intKnownStatements,
        gl::packStatementKey(f.memory.nameMap.encode(sp("(in3[w_same,w_same,y1,5])")), mainId), true, false);

    // Demand keys filed under y2 before merge (atomic entities need no compiled definition).
    fileEntities(f.memory, "(in3[marker,u_y2,u_1,u_5])",
        { { "atomic", "(in3[marker,u_y2,u_1,u_5])", 4, {} } });
    fileEntities(f.memory, "(in3[marker,marker,u_y2,u_5])",
        { { "atomic", "(in3[marker,marker,u_y2,u_5])", 4, {} } });

    gl::EquivalenceClass cls;
    cls.setMembersFromNames({ "y1", "y2" }, f.memory.nameMap);
    f.memory.lbMemory.canonicalUses.deferWakes = true;
    f.analyzer.equivalenceAdmissionRewriter.applyEquivalenceClassToAdmissionMapIntegration(
        cls, f.memory, sp("main"));
    // Verify queueIntegrationKnownReplay recorded bit 4 on the rekeyed bare key.
    const int64_t queuedKey = gl::packStatementKey(
        f.memory.templateInterner.encode(sp("(in3[marker,y1,1,5])")), mainId);
    const int32_t* wakeBits = f.memory.lbMemory.canonicalUses.wakeKinds.find(queuedKey);
    ASSERT_TRUE(wakeBits != nullptr && ((*wakeBits) & 4) != 0);

    // Wildcard key filed directly in production `pi_` form (pre-existing
    // `addMissingUScratch` in the rewriter prefixes `pi_` -> `u_pi_`, tracked
    // separately in the ledger), with the filed-wildcard flag set as
    // `prepareIntegrationCore2` sets it.
    fileEntities(f.memory, "(in3[marker,pi_,u_y1,u_5])",
        { { "atomic", "(in3[marker,pi_,u_y1,u_5])", 4, {} } });
    f.memory.overallHashMemory.hasWildcardIntegrationKey = true;
    f.analyzer.rejectedSourceReplay.queueIntegrationKnownReplay(
        sp("(in3[marker,pi_,y1,5])"), f.memory, sp("main"));

    f.analyzer.rejectedSourceReplay.drainCanonicalWakes(f.memory);

    const auto readVals = [&](const char* keyText) {
        int64_t pk = 0;
        const bool ok = gl::lookupTemplateKey(f.memory.templateInterner, f.memory.nameMap,
            sp(keyText), sp("main"), pk);
        ASSERT_TRUE(ok);
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
            gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope scope(arena);
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        int32_t order[4];
        ASSERT_EQ(entries.sortedIndices(order, 4), 1);
        int32_t valCount = 0;
        const int32_t* vals = entries.sortedValueArray(order[0], valCount);
        std::vector<std::string> out;
        for (int32_t i = 0; i < valCount; ++i)
            out.push_back(f.memory.valueInterner.decodeView(vals[i]).toStdString());
        return out;
    };

    // Exact key receives w_match only (rejects w_other, w_neg, w_scope).
    const std::vector<std::string> exactVals = readVals("(in3[marker,u_y1,u_1,u_5])");
    ASSERT_EQ(exactVals.size(), std::size_t{1});
    ASSERT_EQ(exactVals[0], "w_match");

    // Repeated-marker key accepts w_same and rejects mismatched (w_a, w_b).
    const std::vector<std::string> repVals = readVals("(in3[marker,marker,u_y1,u_5])");
    ASSERT_EQ(repVals.size(), std::size_t{1});
    ASSERT_EQ(repVals[0], "w_same");

    // Wildcard key matches (w_a, w_b, y1, 5) via pi_ at slot 1; (w_same, w_same, y1, 5)
    // has both slots marked (`marker, marker`), so it stays on the repeated-marker key.
    const std::vector<std::string> wildVals = readVals("(in3[marker,pi_,u_y1,u_5])");
    ASSERT_EQ(wildVals.size(), std::size_t{1});
    ASSERT_EQ(wildVals[0], "w_a");
}

// Rule-18 direct unit tests: AdmissionMemory scratch, sorted-span, WorkInstruction
// traversal, and multi-entry continueIntegrationInstruction incremental updates.
TEST(admission_memory_helpers, scratch_span_and_instruction_walkers_match_contract) {
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& arena = gl::workerGenScratch();
    gl::ScratchScope sScope(strings);
    gl::ScratchScope gScope(arena);

    const gl::ScratchString emptyCat = gl::concatScratch(strings, {});
    ASSERT_EQ(gl::StrSpan(emptyCat).len, 0);
    const gl::ScratchString multiCat = gl::concatScratch(
        strings, { sp("u_"), sp("w"), sp(""), sp("7") });
    ASSERT_EQ(gl::StrSpan(multiCat).toStdString(), "u_w7");
    const gl::ScratchString in2 = gl::AdmissionMemory::in2AtomScratch(strings, sp("w1"), sp("marker"), sp("s"));
    ASSERT_EQ(gl::StrSpan(in2).toStdString(), "(in2[w1,marker,s])");

    ASSERT_EQ(gl::AdmissionMemory::chooseFreeIn2Arg(sp("a"), sp("b")).toStdString(), "1");
    ASSERT_EQ(gl::AdmissionMemory::chooseFreeIn2Arg(sp("1"), sp("b")).toStdString(), "2");
    ASSERT_EQ(gl::AdmissionMemory::chooseFreeIn2Arg(sp("2"), sp("1")).toStdString(), "3");

    gl::StrSpan sorted[4];
    int32_t sortedN = 0;
    gl::AdmissionMemory::insertSortedUniqueSpan(sorted, sortedN, 4, sp("c"), "cap");
    gl::AdmissionMemory::insertSortedUniqueSpan(sorted, sortedN, 4, sp("a"), "cap");
    gl::AdmissionMemory::insertSortedUniqueSpan(sorted, sortedN, 4, sp("c"), "cap");
    gl::AdmissionMemory::insertSortedUniqueSpan(sorted, sortedN, 4, sp("b"), "cap");
    gl::AdmissionMemory::insertSortedUniqueSpan(sorted, sortedN, 4, sp("d"), "cap");
    ASSERT_EQ(sortedN, 4);
    ASSERT_EQ(sorted[0].toStdString(), "a");
    ASSERT_EQ(sorted[1].toStdString(), "b");
    ASSERT_EQ(sorted[2].toStdString(), "c");
    ASSERT_EQ(sorted[3].toStdString(), "d");

    ASSERT_TRUE(gl::AdmissionMemory::instructionOpenVariable(sp("(in3[u_1,x,u_2,x])")).toStdString() == "x");
    ASSERT_TRUE(gl::AdmissionMemory::instructionOpenVariable(sp("(in3[u_1,u_2,marker,u_3])")).empty());
    ASSERT_TRUE(gl::AdmissionMemory::instructionOpenVariable(sp("(in3[u_1,x,y,marker])")).empty());

    const gl::StrSpan facts[2] = { sp("(in2[w1,v0,u0])"), sp("(in[w1,9])") };
    gl::StrSpan openVar;
    ASSERT_TRUE(gl::AdmissionMemory::instructionTextFillsFact(
        strings, sp("(in2[marker,z,u_u0])"), sp("w1"), sp("v0"), facts, 2, &openVar));
    ASSERT_EQ(openVar.toStdString(), "z");
    ASSERT_FALSE(gl::AdmissionMemory::instructionTextFillsFact(
        strings, sp("(in2[marker,z,u_u0])"), sp("w1"), sp("v9"), facts, 2, nullptr));
    ASSERT_FALSE(gl::AdmissionMemory::instructionTextFillsFact(
        strings, sp("(in2[marker,u_x,u_u0])"), sp("w1"), sp("v0"), facts, 2, nullptr));

    gl::WorkInstruction wi(&arena);
    auto add = [&](const char* cat, const char* sig, int32_t arity, std::initializer_list<const char*> elems) {
        const int32_t mark = wi.elemMark();
        for (const char* e : elems) wi.addElement(sp(e));
        wi.commitEntity(sp(cat), sp(sig), sp(""), arity, mark);
    };
    add("existence", "(exInner[u_1,marker])", 2, { "(k[u_1,marker])", "(sharedAnd[u_1,x])" });
    add("and", "(sharedAnd[u_1,x])", 2, { "(p[x])", "(subAnd[x])", "(skipMe[x])" });
    add("and", "(subAnd[x])", 1, { "(q[x])", "(k[u_1,marker])" });
    add("and", "(wrapperAnd[u_1,marker])", 2, { "(sharedAnd[u_1,x])", "(sharedAnd[u_1,x])", "(direct[u_1])" });
    add("existence", "(exOuter[u_1,marker])", 2, { "(exInner[u_1,marker])", "(wrapperAnd[u_1,marker])" });

    ASSERT_EQ(gl::AdmissionMemory::findInstructionEntity(wi, sp("existence"), sp("(exInner[u_1,marker])")), 0);
    ASSERT_EQ(gl::AdmissionMemory::findInstructionEntity(wi, sp("and"), sp("(exInner[u_1,marker])")), -1);
    ASSERT_TRUE(gl::AdmissionMemory::instructionEntityNames(wi, 0, sp("(k[u_1,marker])")));
    ASSERT_TRUE(gl::AdmissionMemory::instructionEntityNames(wi, 4, sp("(q[x])")));
    ASSERT_FALSE(gl::AdmissionMemory::instructionEntityNames(wi, 0, sp("(missing[x])")));
    ASSERT_TRUE(gl::AdmissionMemory::instructionTextFillsFact(
        strings, sp("(in2[marker,z,u_u0])"), sp("w1"), sp("v0"), facts, 2, nullptr));

    std::vector<int32_t> enclosed;
    const bool stoppedEncl = gl::AdmissionMemory::forEachEnclosingEntity(wi, 0, [&](int32_t idx) {
        enclosed.push_back(idx);
        return false;
    });
    ASSERT_FALSE(stoppedEncl);
    ASSERT_EQ(enclosed.size(), 2u);
    ASSERT_EQ(enclosed[0], 0);
    ASSERT_EQ(enclosed[1], 4);
    ASSERT_TRUE(gl::AdmissionMemory::forEachEnclosingEntity(wi, 0, [](int32_t) { return true; }));

    // andSidesOnly=true skips top-level non-and sides and deduplicates shared "and" children.
    std::vector<std::string> andLeaves;
    gl::AdmissionMemory::walkInstructionElements(
        wi, 4, sp("(exInner[u_1,marker])"), sp("(skipMe[x])"), true, false,
        [&](gl::StrSpan el) {
            andLeaves.push_back(el.toStdString());
            return false;
        });
    ASSERT_EQ(andLeaves, (std::vector<std::string>{ "(p[x])", "(q[x])", "(k[u_1,marker])", "(direct[u_1])" }));

    // andSidesOnly=false + visitDirectAndSide=true emits top-level sides and direct "and" signatures too.
    std::vector<std::string> allElems;
    gl::AdmissionMemory::walkInstructionElements(
        wi, 0, sp("(k[u_1,marker])"), sp("(skipMe[x])"), false, true,
        [&](gl::StrSpan el) {
            allElems.push_back(el.toStdString());
            return false;
        });
    ASSERT_EQ(allElems, (std::vector<std::string>{ "(sharedAnd[u_1,x])", "(p[x])", "(q[x])" }));

    // andSidesOnly=true directly on an "and" entity deduplicates repeated child "and" entities.
    std::vector<std::string> directAndLeaves;
    gl::AdmissionMemory::walkInstructionElements(
        wi, 3, sp("(skipMe[x])"), sp("(q[x])"), true, false,
        [&](gl::StrSpan el) {
            directAndLeaves.push_back(el.toStdString());
            return false;
        });
    ASSERT_EQ(directAndLeaves, (std::vector<std::string>{ "(p[x])", "(k[u_1,marker])", "(direct[u_1])" }));

    // Skipping a nested "and" signature skips its entire subtree; returning true halts early.
    std::vector<std::string> skipAndSubtree;
    gl::AdmissionMemory::walkInstructionElements(
        wi, 3, sp("(sharedAnd[u_1,x])"), gl::StrSpan(), true, false,
        [&](gl::StrSpan el) {
            skipAndSubtree.push_back(el.toStdString());
            return false;
        });
    ASSERT_EQ(skipAndSubtree, (std::vector<std::string>{ "(direct[u_1])" }));

    // andSidesOnly=false + visitDirectAndSide=false omits "and" signatures while walking their leaves.
    std::vector<std::string> leavesWithoutAndSig;
    ASSERT_FALSE(gl::AdmissionMemory::walkInstructionElements(
        wi, 4, sp("(exInner[u_1,marker])"), sp("(skipMe[x])"), false, false,
        [&](gl::StrSpan el) {
            leavesWithoutAndSig.push_back(el.toStdString());
            return false;
        }));
    ASSERT_EQ(leavesWithoutAndSig, (std::vector<std::string>{ "(p[x])", "(q[x])", "(k[u_1,marker])", "(direct[u_1])" }));

    int32_t earlyVisits = 0;
    ASSERT_TRUE(gl::AdmissionMemory::walkInstructionElements(
        wi, 3, gl::StrSpan(), gl::StrSpan(), true, false,
        [&](gl::StrSpan) {
            ++earlyVisits;
            return true;
        }));
    ASSERT_EQ(earlyVisits, 1);
}

TEST(admission_memory_helpers, decode_step_hypothesis_and_ordis2_drain_helpers_match_contract) {
    TrialFixture f;
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope sScope(strings);
    gl::ScratchScope gScope(gen);

    gl::StrSpan var, zero, succ;
    f.memory.recursionHypothesisId = f.memory.nameMap.encode(sp("(in2[rec,n,s])"));
    gl::AdmissionMemory::decodeStepHypothesis(f.memory, false, strings, var, zero, succ);
    // Mint into nameMap after decoding to confirm returned spans live on string scratch (I-3).
    f.memory.nameMap.encode(sp("unrelated_mint_after_decode_step"));
    ASSERT_EQ(var.toStdString(), "n");
    ASSERT_TRUE(zero.empty());
    ASSERT_EQ(succ.toStdString(), "s");

    f.memory.recursionHypothesisId = f.memory.nameMap.encode(sp("(=[k,0])"));
    f.memory.inductionSuccessorId = f.memory.nameMap.encode(sp("s_zero"));
    gl::AdmissionMemory::decodeStepHypothesis(f.memory, true, strings, var, zero, succ);
    ASSERT_EQ(var.toStdString(), "k");
    ASSERT_EQ(zero.toStdString(), "0");
    ASSERT_EQ(succ.toStdString(), "s_zero");

    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> wakePks(&gen, &dirty);
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> seenPks(&gen, &dirty);
    const int32_t impl1 = f.memory.ruleInterner.encode("(>[](h1[u_1])(d1[u_1]))");
    const int32_t impl2 = f.memory.ruleInterner.encode("(>[](h2[u_1])(d2[u_1]))");
    const int32_t levels[1] = { 2 };
    const int64_t pk1 = gl::AdmissionMemory::fileOrdis2DemandKey(
        f.memory, sp("(preorder[1,4,a,b])"), sp("main"), impl1, levels, 1, gen);
    const int64_t pk1Dup = gl::AdmissionMemory::fileOrdis2DemandKey(
        f.memory, sp("(preorder[1,4,a,b])"), sp("main"), impl2, nullptr, 0, gen);
    const int64_t pk2 = gl::AdmissionMemory::fileOrdis2DemandKey(
        f.memory, sp("(preorder[1,5,a,b])"), sp("main"), impl1, nullptr, 0, gen);
    ASSERT_EQ(pk1, pk1Dup);
    ASSERT_EQ(f.memory.overallHashMemory.admissionMapOrdis2.runLen(
        f.memory.overallHashMemory.admissionMapOrdis2.lookup(pk1)), 2);

    gl::AdmissionMemory::recordUniqueKey(wakePks, seenPks, pk1);
    gl::AdmissionMemory::recordUniqueKey(wakePks, seenPks, pk1Dup);
    gl::AdmissionMemory::recordUniqueKey(wakePks, seenPks, pk2);
    ASSERT_EQ(wakePks.size(), 2);
    ASSERT_EQ(wakePks[0], pk1);
    ASSERT_EQ(wakePks[1], pk2);

    std::vector<std::pair<std::string, std::string>> woken;
    gl::AdmissionMemory::wakeCoalescedTemplateKeys(
        f.memory, wakePks, strings, [&](gl::StrSpan k, gl::StrSpan sc) {
            f.memory.nameMap.encode(sp("mint_during_wake_callback"));
            f.memory.templateInterner.encode(sp("(minted_in_wake[1])"));
            woken.emplace_back(k.toStdString(), sc.toStdString());
        });
    ASSERT_EQ(woken.size(), 2u);
    ASSERT_EQ(woken[0].first, "(preorder[1,4,a,b])");
    ASSERT_EQ(woken[0].second, "main");
    ASSERT_EQ(woken[1].first, "(preorder[1,5,a,b])");
    ASSERT_EQ(woken[1].second, "main");
}

TEST(admission_memory_helpers, route3_query_admitting_walk_file_in2_and_continue_match_contract) {
    TrialFixture f;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childId = f.memory.nameMap.encodePush(mainId, sp("(or2[p,q])"));
    const std::string childScope = f.memory.nameMap.decode(childId);
    f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, mainId);
    f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, childId);

    const std::string keyExact = "(in3[u_2,u_3,marker,u_4])";
    const std::string keyWild = "(in3[u_2,pi_,marker,u_4])";
    const std::string keyLinked = "(in3[u_2,u_9,marker,u_4])";
    fileEntities(f.memory, keyExact,
        { { "atomic", keyExact, 4, {} }, { "atomic", "(in2[u_5,u_6,marker])", 3, {} } },
        "", "main", "(goalExact[1,2,3])");
    fileEntities(f.memory, keyWild,
        { { "atomic", keyWild, 4, {} } },
        "", "main", "(goalWild[1,2,3])");
    f.memory.overallHashMemory.hasWildcardIntegrationKey = true;
    fileEntities(f.memory, keyLinked,
        { { "atomic", keyLinked, 4, {} } },
        "[7]", childScope, "(goalLinked[1,2,3])");

    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& arena = gl::workerGenScratch();
    gl::ScratchScope sScope(strings);
    gl::ScratchScope gScope(arena);

    // Query variant walk includes exact + non-marker wildcard positions and halts on true.
    std::vector<std::string> variants;
    f.analyzer.admissionMemory.forEachIntegrationQueryVariant(
        f.memory, sp(keyExact.c_str()), strings, [&](gl::StrSpan q) {
            variants.push_back(q.toStdString());
            return false;
        });
    ASSERT_EQ(variants.size(), 4u);
    ASSERT_EQ(variants[0], keyExact);
    ASSERT_EQ(variants[2], keyWild);
    int32_t stopCount = 0;
    ASSERT_TRUE(f.analyzer.admissionMemory.forEachIntegrationQueryVariant(
        f.memory, sp(keyExact.c_str()), strings, [&](gl::StrSpan) {
            ++stopCount;
            return true;
        }));
    ASSERT_EQ(stopCount, 1);

    // Demand collection gathers both own scope matches and ancestor owner matches, including wildcards.
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> found(&arena, &dirty);
    f.analyzer.admissionMemory.collectIntegrationDemandMatches(
        f.memory, sp(keyExact.c_str()), childId, mainId, found, arena);
    ASSERT_EQ(found.size(), 2);

    // Admitting route instruction walk applies witness-link refusal and honors false early exit.
    f.memory.recursionAuxyImplId = f.memory.ruleInterner.encode("(>[](h[u_1])(g[u_1]))");
    const gl::StrSpan linkedArg[1] = { sp("7") };
    std::vector<std::string> visitedLinked;
    f.analyzer.admissionMemory.forEachAdmittingRouteInstruction(
        f.memory, sp("(in3[2,9,marker,4])"), gl::StrSpan(childScope), linkedArg, 1, nullptr,
        [&](gl::NameId, gl::StrSpan, gl::WorkInstruction& wi, gl::ScratchArena&) {
            visitedLinked.push_back(wi.goal().toStdString());
            return true;
        });
    ASSERT_TRUE(visitedLinked.empty());
    std::vector<std::string> visitedLinkedAllowed;
    f.analyzer.admissionMemory.forEachAdmittingRouteInstruction(
        f.memory, sp("(in3[2,9,marker,4])"), gl::StrSpan(childScope), nullptr, 0, nullptr,
        [&](gl::NameId, gl::StrSpan, gl::WorkInstruction& wi, gl::ScratchArena&) {
            visitedLinkedAllowed.push_back(wi.goal().toStdString());
            return true;
        });
    ASSERT_EQ(visitedLinkedAllowed.size(), 1u);
    std::vector<std::string> visitedUnlinked;
    f.analyzer.admissionMemory.forEachAdmittingRouteInstruction(
        f.memory, sp("(in3[2,3,marker,4])"), sp("main"), nullptr, 0, nullptr,
        [&](gl::NameId, gl::StrSpan, gl::WorkInstruction& wi, gl::ScratchArena&) {
            visitedUnlinked.push_back(wi.goal().toStdString());
            return false;
        });
    ASSERT_EQ(visitedUnlinked.size(), 1u);

    // fileIn2Demand handles swapped arguments and both recursionStatus values.
    gl::CompiledDefinitionFixture::operators(f.analyzer.definitions).insert("in2");
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);
    f.analyzer.admissionMemory.fileIn2Demand(
        f.memory, sp("9"), sp("2"), sp("(in2[9,1,2])"), sp("main"), true);
    const int64_t in2Pk = gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, std::string("(in2[9,marker,2])"), std::string("main"));
    ASSERT_NE(f.memory.overallHashMemory.admissionMap.lookup(in2Pk), 0);
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(
        f.memory.overallHashMemory.admissionMap, in2Pk, arena));
    f.analyzer.admissionMemory.fileIn2Demand(
        f.memory, sp("2"), sp("9"), sp("(in2[2,1,9])"), sp("main"), false);
    const int64_t in2NoRecPk = gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, std::string("(in2[2,marker,9])"), std::string("main"));
    ASSERT_NE(f.memory.overallHashMemory.admissionMap.lookup(in2NoRecPk), 0);
    ASSERT_FALSE(gl::admissionKeyHasRecursionStatus(
        f.memory.overallHashMemory.admissionMap, in2NoRecPk, arena));

    // continueIntegrationInstruction witness path (!fromStatementFill) sets publishedHere,
    // records one-way witness + size marker, and deduplicates repeat fills cleanly.
    const int64_t exactPk = gl::mintTemplateKey(
        f.memory.templateInterner, f.memory.nameMap, keyExact, std::string("main"));
    gl::ArenaIntegrationMap loaded(&arena, &f.memory.valueInterner);
    loaded.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, exactPk);
    gl::WorkInstruction wiSrc(&arena);
    loaded.loadInstructionInto(0, wiSrc, f.memory.valueInterner);
    const gl::StrReplacement repl[1] = { { sp("marker"), sp("u_w7") } };
    gl::InductionScopeSink sink;
    f.memory.recursionAuxyImplId = 0;
    f.analyzer.admissionMemory.continueIntegrationInstruction(
        f.memory, exactPk, wiSrc, sp("w7"), sp(keyExact.c_str()), sp("main"), mainId,
        false, false, repl, arena, strings, &sink);
    ASSERT_TRUE(sink.publishedHere);
    ASSERT_TRUE(f.analyzer.admissionMemory.oneWayWitnessAtScope(f.memory, sp("w7"), mainId));
    // Repeat fill of the already-seen value is skipped idempotently.
    sink.publishedHere = false;
    f.analyzer.admissionMemory.continueIntegrationInstruction(
        f.memory, exactPk, wiSrc, sp("w7"), sp(keyExact.c_str()), sp("main"), mainId,
        false, false, repl, arena, strings, &sink);
    ASSERT_FALSE(sink.publishedHere);
}

TEST(admission_memory_helpers, update_admission_map_integration_incremental_multi_entry) {
    TrialFixture f;
    f.memory.nameMap.encode(sp("(in3[2,3,c,4])"));
    const std::string key = "(in3[u_2,u_3,marker,u_4])";
    const std::vector<EntitySpec> entitiesA = {
        { "atomic", key, 4, {} },
        { "atomic", "(in2[u_5,u_6,marker])", 3, {} } };
    const std::vector<EntitySpec> entitiesB = {
        { "atomic", key, 4, {} },
        { "atomic", "(in2[u_5,u_7,marker])", 3, {} } };
    fileEntities(f.memory, key, entitiesA, "", "main", "(goalA[1,2,3])");
    fileEntities(f.memory, key, entitiesB, "", "main", "(goalB[1,2,3])");

    const int64_t pk = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, key, "main");
    f.memory.lbMemory.canonicalUses.integrationDemands.changed(pk);
    f.analyzer.admissionMemory.updateAdmissionMapIntegration(
        sp("(in3[2,3,c,4])"), f.memory, sp("main"), 0, 0, true, true, nullptr);

    gl::ScratchArena& arena = gl::workerGenScratch();
    gl::ScratchScope scope(arena);
    gl::ArenaIntegrationMap stored(&arena, &f.memory.valueInterner);
    stored.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
    ASSERT_EQ(stored.entries.size(), 2);
    const int32_t cId = f.memory.valueInterner.lookup(sp("c"));
    ASSERT_NE(cId, 0);
    for (int32_t e = 0; e < stored.entries.size(); ++e) {
        ASSERT_TRUE(stored.countValue(e, cId));
    }
}

namespace {
    /// @brief A marked goal of the trial key's instruction whose open
    ///        argument is `in3`'s output (position 3, uniquely definable in
    ///        Peano), and a version of it (tests only).
    const std::string kServedTrialGoal = "(in3[2,3,marker,4])";
    const std::string kServedTrialVersion = "(in3[2,3,c,4])";

    /// @brief Make @p statement known at @p scope, without the statement
    ///        door (tests only).
    void knowServedVersion(gl::Memory& m, const std::string& statement, gl::NameId scope) {
        gl::upsertStatementKey(m.intKnownStatements,
            gl::packStatementKey(m.nameMap.encode(gl::StrSpan(statement)), scope), true, false);
    }
} // namespace

// An OR case reads the demand its owner filed (D-572), and the served gate
// reads the case's scope: with the goal's version known at `main`, the key
// owned at `main` is no demand at the case (visibility probe, route-3 probe
// and commit); without the version it is one there, and the commit admits
// (the owner's instruction waits for the hypothesis shot).
TEST(served_instruction, or_case_reads_the_owner_demand_through_the_served_gate) {
    for (const bool known : { false, true }) {
        TrialFixture f;
        const auto id = [&](const std::string& name) { return f.memory.nameMap.lookup(gl::StrSpan(name)); };
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        const std::string catcher = f.scope(gl::NameMap::MAIN_ID, kCatcherPayload);
        const std::string served = f.scope(id(catcher), kOrCasePayload);
        ASSERT_EQ(f.analyzer.admissionMemory.ancestorDemandOwner(f.memory, id(served)), gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, instructionEntities(kTrialKey, { "(in2[u_5,u_6,marker])" }, {}),
            std::string(), std::string("main"), kServedTrialGoal);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(
            gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap, kTrialKey, std::string("main")));
        if (known) knowServedVersion(f.memory, kServedTrialVersion, gl::NameMap::MAIN_ID);
        gl::AdmissionMemory& admission = f.analyzer.admissionMemory;
        ASSERT_EQ(admission.integrationDemandVisible(f.memory, gl::StrSpan(kTrialKey), gl::StrSpan(served),
            id(served)), !known);
        ASSERT_EQ(admission.isAdmittedIntegration(f.memory, sp("(in3[2,3,w,4])"), sp("w"), gl::StrSpan(f.marker),
            gl::StrSpan(served), false), !known);
        gl::InductionScopeSink opened;
        ASSERT_EQ(admission.isAdmittedIntegration(f.memory, sp("(in3[2,3,w,4])"), sp("w"), gl::StrSpan(f.marker),
            gl::StrSpan(served), true, 0, nullptr, 0, nullptr, &opened), !known);
    }
}

// The trial gates read only the instructions the commit would fill
// (`forEachAdmittingRouteInstruction`): a gated instruction makes the
// admission a trial, and once its marked goal is served at the scope no
// instruction matches, so there is no trial.
TEST(served_instruction, trial_gates_skip_a_served_instruction) {
    const std::vector<std::string> andSide = { "(and57[u_5,marker])", "(implication58[u_6,marker])",
                                               "(in2[u_5,x,marker])" };
    const std::vector<std::string> nested = { "(in2[u_5,u_7,marker])", "(in[u_7,u_1])" };
    for (const bool known : { false, true }) {
        TrialFixture f;
        f.analyzer.canonicalizer.initializeCanonicalScope(f.memory, gl::NameMap::MAIN_ID);
        fileEntities(f.memory, kTrialKey, instructionEntities(kTrialKey, andSide, nested), std::string(),
            std::string("main"), kServedTrialGoal);
        if (known) knowServedVersion(f.memory, kServedTrialVersion, gl::NameMap::MAIN_ID);
        ASSERT_EQ(f.analyzer.admissionMemory.integrationTrialGates(f.memory, gl::StrSpan(f.marker),
            sp("main"), sp("w1"), nullptr, 0, nullptr, 0, nullptr), !known);
    }
}

namespace {
    /// @brief Register synthetic relation/property predicates for keyless root-existence
    ///        fallback unit tests without touching production configs.
    void registerFallbackPolicyTestEntities(TrialFixture& f, gl::Memory& anchorBlock) {
        anchorBlock.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
        f.memory.parentMemory = &anchorBlock;

        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions);
        auto& cfgMap = gl::CompiledDefinitionFixture::coreExpressionMap(f.analyzer.definitions);
        auto& cfgNames = gl::CompiledDefinitionFixture::expressionsFromConfig(f.analyzer.definitions);

        compiled["relTwo"] = gl::LogicalEntity(
            "and", { "(unaryProp[u_1,u_2])" }, "(relTwo[u_1,u_2,u_3])", 3);
        compiled["unaryProp"] = gl::LogicalEntity(
            "and", { "(in[u_2,u_1])" }, "(unaryProp[u_1,u_2])", 2);
        compiled["zeroIn"] = gl::LogicalEntity(
            "and", { "(in[u_1,1])" }, "(zeroIn[u_1])", 1);
        compiled["threeIn"] = gl::LogicalEntity(
            "and", { "(in[u_1,u_2])" }, "(threeIn[u_1,u_2,u_3])", 3);
        compiled["relNested"] = gl::LogicalEntity(
            "and", { "(in[u_2,u_1])" }, "(relNested[u_1,u_2,u_3])", 3);
        compiled["atomicRel"] = gl::LogicalEntity(
            "atomic", {}, "(atomicRel[u_1,u_2])", 2);
        compiled["unconfiguredAnd"] = gl::LogicalEntity(
            "and", { "(in[u_1,1])" }, "(unconfiguredAnd[u_1,u_2])", 2);

        auto addCfg = [&](const std::string& name, int arity, std::vector<int> inputs, bool inCfgNames) {
            ce::CoreExpressionConfig cfg;
            cfg.arity = arity;
            cfg.signature = "(" + name + "[...])";
            cfg.definition = cfg.signature;
            cfg.inputIndices = std::move(inputs);
            cfgMap[name] = std::move(cfg);
            if (inCfgNames) cfgNames.insert(name);
        };
        addCfg("relTwo", 3, { 1, 2 }, true);
        addCfg("unaryProp", 2, { 1 }, true);
        addCfg("zeroIn", 1, {}, true);
        addCfg("threeIn", 3, { 0, 1, 2 }, true);
        addCfg("relNested", 3, { 1, 2 }, true);
        addCfg("atomicRel", 2, { 0, 1 }, true);
        addCfg("unconfiguredAnd", 2, { 0, 1 }, false);
        gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);
    }
} // namespace

// Rule-18 direct unit test: `AdmissionPolicy::isRelationFallbackIntegrationKeyEligible`
// and `AdmissionPolicy::isIntegrationDemandLookupEligibleForBlock` accept configured
// non-atomic 2-input 0-output relations only when the block filed a fallback key,
// while preserving all I-227 exclusions and `HashMemory` reset semantics.
TEST(relation_fallback_admission, relation_fallback_and_lookup_gates_match_contract) {
    gl::Memory anchorBlock;
    TrialFixture f;
    registerFallbackPolicyTestEntities(f, anchorBlock);
    const auto& policy = f.analyzer.admissionPolicy;
    const gl::StrSpan anchor = sp("AnchorPeano");

    ASSERT_TRUE(policy.isRelationFallbackIntegrationKeyEligible(sp("(relTwo[1,p,9])")));
    ASSERT_TRUE(policy.isRelationFallbackIntegrationKeyEligible(sp("(relTwo[1,marker,9])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("!(relTwo[1,p,9])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(=[p,9])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(in[p,1])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(in3[2,p,9,4])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(unaryProp[1,p])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(zeroIn[p])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(threeIn[1,p,9])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(atomicRel[p,9])")));
    ASSERT_FALSE(policy.isRelationFallbackIntegrationKeyEligible(sp("(unconfiguredAnd[p,9])")));

    ASSERT_FALSE(f.memory.overallHashMemory.hasRelationFallbackIntegrationKey);
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(relTwo[1,p,9])"), f.memory, anchor));
    ASSERT_TRUE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(in3[2,p,9,4])"), f.memory, anchor));
    ASSERT_TRUE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(=[p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("!(=[p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(in[p,1])"), f.memory, anchor));
    ASSERT_TRUE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(in[p,9])"), f.memory, anchor));

    f.memory.overallHashMemory.hasRelationFallbackIntegrationKey = true;
    ASSERT_TRUE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(relTwo[1,p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("!(relTwo[1,p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(in[p,1])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("!(=[p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(atomicRel[p,9])"), f.memory, anchor));
    ASSERT_FALSE(policy.isIntegrationDemandLookupEligibleForBlock(sp("(unconfiguredAnd[p,9])"), f.memory, anchor));

    f.memory.overallHashMemory.clear();
    ASSERT_FALSE(f.memory.overallHashMemory.hasRelationFallbackIntegrationKey);
    f.memory.overallHashMemory.hasRelationFallbackIntegrationKey = true;
    f.memory.overallHashMemory.releaseAllCold();
    ASSERT_FALSE(f.memory.overallHashMemory.hasRelationFallbackIntegrationKey);
}

// Rule-18 direct unit test: `prepareIntegrationCore2NoDrain` files eligible direct
// 2-input 0-output relation conjuncts ONLY for a fresh keyless root existence
// goal (ignoring nested non-direct relations and keeping fallback inactive when
// an ordinary Case C key files), enabling witness admission via `isAdmittedIntegration`.
TEST(relation_fallback_admission, keyless_root_existence_files_direct_relation_only_and_admits) {
    auto prepareGoal = [&](gl::Memory& anchorBlock, TrialFixture& f, bool withOrdinaryKey) {
        registerFallbackPolicyTestEntities(f, anchorBlock);
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions);
        gl::CompiledDefinitionFixture::expressionsFromConfig(f.analyzer.definitions).insert("in");
        gl::CompiledDefinitionFixture::expressionsFromConfig(f.analyzer.definitions).insert("in3");

        compiled["rootKeyless"] = gl::LogicalEntity(
            "existence",
            withOrdinaryKey
                ? std::vector<std::string>{ "(in[w,u_1])", "(relTwo[u_1,w,u_2])", "(in3[u_1,w,u_2,1])" }
                : std::vector<std::string>{ "(in[w,u_1])", "(relTwo[u_1,w,u_2])" },
            "(rootKeyless[u_1,u_2])", 2);
        compiled["rootKeyless"].integrationImplications = {
            { "(implication9910[u_1,u_2])", gl::IntegrationRuleKind::OneLevel, -1 },
            { "(implication9911[u_1,u_2,u_3])", gl::IntegrationRuleKind::Occupied, -1 }
        };
        compiled["implication9910"] = gl::LogicalEntity(
            "implication",
            withOrdinaryKey
                ? std::vector<std::string>{ "(in[w,u_1])", "(relTwo[u_1,w,u_2])", "(in3[u_1,w,u_2,1])", "(rootKeyless[u_1,u_2])" }
                : std::vector<std::string>{ "(in[w,u_1])", "(relTwo[u_1,w,u_2])", "(rootKeyless[u_1,u_2])" },
            "(implication9910[u_1,u_2])", 2);
        compiled["implication9911"] = gl::LogicalEntity(
            "implication",
            withOrdinaryKey
                ? std::vector<std::string>{ "(in[u_3,u_1])", "(relTwo[u_1,u_3,u_2])", "(in3[u_1,u_3,u_2,1])", "(rootKeyless[u_1,u_2])" }
                : std::vector<std::string>{ "(in[u_3,u_1])", "(relTwo[u_1,u_3,u_2])", "(rootKeyless[u_1,u_2])" },
            "(implication9911[u_1,u_2,u_3])", 3);
        gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);

        gl::WorkInstruction wi(&f.arena);
        wi.setMarkedGoal(sp("(rootKeyless[1,9])"));
        wi.setGoal(sp("(rootKeyless[1,9])"));
        auto addEnt = [&](const char* cat, const char* sig, int arity, std::initializer_list<const char*> elems) {
            const int32_t m = wi.elemMark();
            for (const char* e : elems) wi.addElement(sp(e));
            wi.commitEntity(sp(cat), sp(sig), gl::StrSpan(), arity, m);
        };
        if (withOrdinaryKey) {
            addEnt("existence", "(rootKeyless[u_1,u_9])", 2, { "(in[pi_lev_2_0,u_1])", "(relTwo[u_1,pi_lev_2_0,u_9])", "(in3[u_1,pi_lev_2_0,u_9,u_1])" });
        } else {
            addEnt("existence", "(rootKeyless[u_1,u_9])", 2, { "(in[pi_lev_2_0,u_1])", "(relTwo[u_1,pi_lev_2_0,u_9])" });
        }
        addEnt("atomic", "(in[pi_lev_2_0,u_1])", 2, {});
        addEnt("and", "(relTwo[u_1,pi_lev_2_0,u_9])", 3, { "(unaryProp[u_1,pi_lev_2_0])", "(relNested[u_1,pi_lev_2_0,u_9])" });
        addEnt("and", "(unaryProp[u_1,pi_lev_2_0])", 2, {});
        addEnt("and", "(relNested[u_1,pi_lev_2_0,u_9])", 3, {});
        if (withOrdinaryKey) addEnt("atomic", "(in3[u_1,pi_lev_2_0,u_9,u_1])", 4, {});

        f.analyzer.integrationProcessor.prepareIntegrationCore2(
            wi, nullptr, 0, f.memory, sp("main"), sp("(rootKeyless[1,9])"), false);
    };

    {
        gl::Memory anchorBlock;
        TrialFixture f;
        prepareGoal(anchorBlock, f, false);
        ASSERT_TRUE(f.memory.overallHashMemory.hasRelationFallbackIntegrationKey);
        const auto& ami = f.memory.overallHashMemory.admissionMapIntegration;
        const int64_t relPk = gl::mintTemplateKey(
            f.memory.templateInterner, f.memory.nameMap, sp("(relTwo[u_1,marker,u_9])"), sp("main"));
        const int64_t nestedPk = gl::mintTemplateKey(
            f.memory.templateInterner, f.memory.nameMap, sp("(relNested[u_1,marker,u_9])"), sp("main"));
        ASSERT_NE(ami.lookup(relPk), 0);
        ASSERT_EQ(ami.lookup(nestedPk), 0);

        ASSERT_TRUE(f.analyzer.admissionMemory.isAdmittedIntegration(
            f.memory, sp("(relTwo[1,p0,9])"), sp("p0"), sp("(relTwo[1,marker,9])"), sp("main"), false));
        ASSERT_TRUE(f.analyzer.admissionMemory.isAdmittedIntegration(
            f.memory, sp("(relTwo[1,p0,9])"), sp("p0"), sp("(relTwo[1,marker,9])"), sp("main"), true));
    }

    {
        gl::Memory anchorBlock;
        TrialFixture f;
        prepareGoal(anchorBlock, f, true);
        ASSERT_FALSE(f.memory.overallHashMemory.hasRelationFallbackIntegrationKey);
        const auto& ami = f.memory.overallHashMemory.admissionMapIntegration;
        const int64_t ordPk = gl::mintTemplateKey(
            f.memory.templateInterner, f.memory.nameMap, sp("(in3[u_1,marker,u_9,u_1])"), sp("main"));
        const int64_t relPk = gl::mintTemplateKey(
            f.memory.templateInterner, f.memory.nameMap, sp("(relTwo[u_1,marker,u_9])"), sp("main"));
        ASSERT_NE(ami.lookup(ordPk), 0);
        ASSERT_EQ(ami.lookup(relPk), 0);

        ASSERT_FALSE(f.analyzer.admissionMemory.isAdmittedIntegration(
            f.memory, sp("(relTwo[1,p0,9])"), sp("p0"), sp("(relTwo[1,marker,9])"), sp("main"), false));
    }
}
