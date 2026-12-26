/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// Unit tests for the catch gate of an induction step block
// (D-880): the binding and collecting forms of the
// open-element lookup, the place of a key's witness in its instruction, the
// lemma-goal and applicability conditions, the fixed arguments of a key and
// the forced witness a key fixes, the role gate with one value per
// open witness, the gate rules of a value element, the gate decision with and
// without a permission, the permission drain, the opt-in premise patterns of
// the goal-demand install and the interception of a gate rule's firing.

#include "../memory.hpp"
#include "../logical_block/marked_premise_groups.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace {
    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief The tests' page-tier scratch arena.
    gl::ScratchArena& pages() {
        return gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    }

    /// @brief The tests' string-tier scratch arena.
    gl::ScratchArena& strings() {
        return gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    }

    /// @brief The lemma goal of the fixture's step block.
    const char kGoal[] = "(goal74[1,9])";
    /// @brief The catcher's key: a sequence of length k (9) whose witness is
    ///        the open `marker`.
    const char kKey[] = "(sq[u_1,u_9,marker])";

    /// @brief A weak step block for `(goal74[1,9])` with the recursion
    ///        hypothesis `(in2[rec,9,3])`, its goal at `main` and one `_if_`
    ///        scope of the hypothesis below `main`.
    struct CatchGateFixture {
        gl::tests::ProverFixture analyzer{"Peano"};
        gl::Memory& memory;
        gl::NameId ifScope = 0;
        std::string ifName;

        CatchGateFixture() : memory(analyzer.body) {
            memory.isActive = true;
            memory.nameMap.encode(sp("main"));
            memory.recursionHypothesisId = memory.nameMap.encode(sp("(in2[rec,9,3])"));
            memory.recursionAuxyImplId = 1;
            memory.weakStepBlock = true;
            ifScope = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, "if_(p[1])_shot_(goal74[1,rec])");
            ifName = memory.nameMap.decode(ifScope);
            memory.intToBeProved.assignSet(
                gl::packStatementKey(memory.nameMap.encode(sp(kGoal)), gl::NameMap::MAIN_ID), nullptr, 0);
            analyzer.canonicalizer.initializeCanonicalScope(memory, gl::NameMap::MAIN_ID);
        }

        /// @brief Make @p statement known at @p scope.
        void know(const std::string& statement, gl::NameId scope) {
            gl::upsertStatementKey(memory.intKnownStatements,
                gl::packStatementKey(memory.nameMap.encode(statement), scope), true, false);
        }
    };

    /// @brief Build the catcher's instruction, shaped like `placeVal`'s: the
    ///        existence `(pv[...])` binds the sequence witness (`marker`) with
    ///        the elements `(sq[u_1,u_9,marker])`, `(an[...])` and
    ///        `(fv[pi_v,u_1])`; the and `(an[...])` holds the universal
    ///        `(im[...])` over the witness's elements: `(in2[1,2,marker])` and
    ///        `(in2[1,3,u_2])` imply @p head. With @p extraPremises the
    ///        implication holds that many more premises `(in2[1,10,u_2])`,
    ///        `(in2[1,11,u_2])`, ... before its head.
    void buildInstruction(gl::WorkInstruction& wi, const std::string& head = "(in3[3,u_6,2,u_5])",
                          bool secondWitnessPremise = false, int32_t extraPremises = 0) {
        int32_t mark = wi.elemMark();
        wi.addElement(sp(kKey));
        wi.addElement(sp("(an[marker,u_2,u_9,pi_v])"));
        wi.addElement(sp("(fv[pi_v,u_1])"));
        wi.commitEntity(sp("existence"), sp("(pv[u_1,u_9,u_2,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(im[marker,u_2,u_5,u_6])"));
        wi.addElement(sp("(fd[marker,pi_v])"));
        wi.commitEntity(sp("and"), sp("(an[marker,u_2,u_9,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(in2[1,2,marker])"));
        wi.addElement(secondWitnessPremise ? sp("(in2[1,3,marker])") : sp("(in2[1,3,u_2])"));
        for (int32_t k = 0; k < extraPremises; ++k) {
            const std::string extra = "(in2[1," + std::to_string(10 + k) + ",u_2])";
            wi.addElement(gl::StrSpan(extra));
        }
        wi.addElement(gl::StrSpan(head));
        wi.commitEntity(sp("implication"), sp("(im[marker,u_2,u_5,u_6])"), sp(""), 4, mark);
        wi.setMarkedGoal(sp(kGoal));
        wi.setGoal(sp(kGoal));
    }

    /// @brief One gate rule visited by `forEachCatchGateRule` (tests only).
    struct GateRule {
        int32_t element = -1;
        std::vector<std::string> key;
        std::string markedArg;
        std::string identity;
    };

    /// @brief The gate rules of the fixture's instruction built with @p head
    ///        and @p extraPremises more premises of its implication.
    std::vector<GateRule> gateRules(CatchGateFixture& f, const std::string& head = "(in3[3,u_6,2,u_5])",
                                    bool secondWitnessPremise = false, int32_t* valueElements = nullptr,
                                    int32_t extraPremises = 0) {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::ScratchScope stringFrame(strings());
        gl::WorkInstruction wi(&arena);
        buildInstruction(wi, head, secondWitnessPremise, extraPremises);
        std::vector<GateRule> out;
        const int32_t n = f.analyzer.admissionMemory.forEachCatchGateRule(f.memory, wi, 0, strings(),
            [&](int32_t element, const gl::StrSpan* key, int32_t keyN, gl::StrSpan markedArg, gl::StrSpan identity) {
                GateRule rule;
                rule.element = element;
                for (int32_t k = 0; k < keyN; ++k) rule.key.push_back(key[k].toStdString());
                rule.markedArg = markedArg.toStdString();
                rule.identity = identity.toStdString();
                out.push_back(rule);
            });
        if (valueElements != nullptr) *valueElements = n;
        return out;
    }

    /// @brief The catch gate's decision on @p arriving at @p scope for the
    ///        fixture's instruction.
    bool refuses(CatchGateFixture& f, gl::NameId scope, const std::string& arriving) {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        buildInstruction(wi);
        return f.analyzer.admissionMemory.hypothesisCatchRefuses(f.memory, scope, sp(kKey), wi,
            gl::StrSpan(arriving));
    }

    /// @brief The forced witness `force_lev_5_7` as A's product sequence at
    ///        rec: its length, its tie to A (u_2 = 2) and the value `v1` with
    ///        `(fv[v1,1])`, all known in the fixture's `_if_` scope.
    void knowRoleOfSeven(CatchGateFixture& f) {
        f.know("(sq[1,rec,force_lev_5_7])", f.ifScope);
        f.know("(an[force_lev_5_7,2,rec,v1])", f.ifScope);
        f.know("(fv[v1,1])", f.ifScope);
    }
} // namespace

// The binding form reports each open variable once with its value; a second
// occurrence must repeat the value, and another head never fills.
TEST(catch_gate, open_element_binding_reports_values) {
    CatchGateFixture f;
    gl::StrSpan names[gl::ExecutionParameters::MAX_ARITY];
    gl::StrSpan values[gl::ExecutionParameters::MAX_ARITY];
    const int32_t n = f.analyzer.equivalenceQueries.openElementBinding(sp("(foo[pi_1,a,pi_1])"),
        sp("(foo[x,a,x])"), gl::NameMap::MAIN_ID, f.memory, names, values, gl::ExecutionParameters::MAX_ARITY);
    ASSERT_EQ(n, 1);
    ASSERT_TRUE(names[0].toStdString() == "pi_1");
    ASSERT_TRUE(values[0].toStdString() == "x");
    ASSERT_EQ(f.analyzer.equivalenceQueries.openElementBinding(sp("(foo[pi_1,a,pi_1])"), sp("(foo[x,a,y])"),
        gl::NameMap::MAIN_ID, f.memory, names, values, gl::ExecutionParameters::MAX_ARITY), -1);
    ASSERT_EQ(f.analyzer.equivalenceQueries.openElementBinding(sp("(foo[pi_1,a,pi_1])"), sp("(bar[x,a,x])"),
        gl::NameMap::MAIN_ID, f.memory, names, values, gl::ExecutionParameters::MAX_ARITY), -1);
    ASSERT_TRUE(f.analyzer.equivalenceQueries.openElementMatches(sp("(foo[pi_1,a,pi_1])"), sp("(foo[x,a,x])"),
        gl::NameMap::MAIN_ID, f.memory));
}

// The collecting form gathers every filling row at the scope and above; a row
// known only below the scope never counts.
TEST(catch_gate, collect_open_element_rows_reads_the_scope_and_its_ancestors) {
    CatchGateFixture f;
    f.know("(an[s1,2,rec,v1])", f.ifScope);
    f.know("(an[s2,2,rec,v2])", gl::NameMap::MAIN_ID);
    f.know("(an[s3,3,rec,v3])", f.ifScope);
    gl::ScratchArena& arena = pages();
    gl::ScratchScope frame(arena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<int64_t> below(&arena, &dirty);
    f.analyzer.equivalenceQueries.collectOpenElementRows(sp("(an[pi_s,2,rec,pi_v])"), f.ifScope, f.memory, below);
    ASSERT_EQ(below.size(), 2);
    gl::PagedVector<int64_t> top(&arena, &dirty);
    f.analyzer.equivalenceQueries.collectOpenElementRows(sp("(an[pi_s,2,rec,pi_v])"), gl::NameMap::MAIN_ID,
        f.memory, top);
    ASSERT_EQ(top.size(), 1);
    ASSERT_TRUE(f.memory.nameMap.decode(gl::Codec<gl::StatementKey>::decode(top[0]).orig) == "(an[s2,2,rec,v2])");
}

// The witness's place: the existence that lists the key directly or through
// the ands below it; a key no existence names has none.
TEST(catch_gate, catch_existence_entity_finds_the_binding_existence) {
    CatchGateFixture f;
    gl::ScratchArena& arena = pages();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    buildInstruction(wi);
    ASSERT_EQ(f.analyzer.admissionMemory.catchExistenceEntity(wi, sp(kKey)), 0);
    ASSERT_EQ(f.analyzer.admissionMemory.catchExistenceEntity(wi, sp("(fd[marker,pi_v])")), 0);
    ASSERT_EQ(f.analyzer.admissionMemory.catchExistenceEntity(wi, sp("(zz[u_1,marker])")), -1);
}

// The lemma goal is the block's goal at main; the applicability conditions
// each matter: the weak step block, the `_if_` scope and a forced witness in
// the arriving interface. The goal an instruction serves does not: an
// instruction of another goal is gated as well
// (D-879).
TEST(catch_gate, lemma_goal_and_applicability_conditions) {
    CatchGateFixture f;
    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    const gl::StrSpan arriving = sp("(ap[9,t1,force_lev_5_7,1])");
    ASSERT_TRUE(am.hypothesisCatchApplies(f.memory, f.ifScope, sp(kKey), sp(kGoal), arriving));
    ASSERT_FALSE(am.hypothesisCatchApplies(f.memory, gl::NameMap::MAIN_ID, sp(kKey), sp(kGoal), arriving));
    ASSERT_FALSE(am.hypothesisCatchApplies(f.memory, f.ifScope, sp(kKey), sp(kGoal), sp("(ap[9,t1,s7,1])")));
    ASSERT_TRUE(am.hypothesisCatchApplies(f.memory, f.ifScope, sp(kKey), sp("(goal74[1,8])"), arriving));
    f.memory.weakStepBlock = false;
    ASSERT_FALSE(am.hypothesisCatchApplies(f.memory, f.ifScope, sp(kKey), sp(kGoal), arriving));
}

// The fixed arguments of a key: its `u_` arguments in key order, the prefix
// sliced off; `marker` and the wildcard `pi_` are open.
TEST(catch_gate, catch_key_fixed_arguments_are_the_u_arguments) {
    gl::StrSpan fixed[gl::ExecutionParameters::MAX_ARITY];
    const int32_t n = gl::AdmissionMemory::catchKeyFixedArguments(
        sp("(in3[u_int_0_lev_5_47,u_force_lev_5_41,marker,u_5])"), fixed, gl::ExecutionParameters::MAX_ARITY);
    ASSERT_EQ(n, 3);
    ASSERT_TRUE(fixed[0].toStdString() == "int_0_lev_5_47");
    ASSERT_TRUE(fixed[1].toStdString() == "force_lev_5_41");
    ASSERT_TRUE(fixed[2].toStdString() == "5");
    const int32_t wildcard = gl::AdmissionMemory::catchKeyFixedArguments(sp("(sq[pi_,u_9,marker])"), fixed,
        gl::ExecutionParameters::MAX_ARITY);
    ASSERT_EQ(wildcard, 1);
    ASSERT_TRUE(fixed[0].toStdString() == "9");
    ASSERT_EQ(gl::AdmissionMemory::catchKeyFixedArguments(sp("(sq[pi_,marker])"), fixed,
        gl::ExecutionParameters::MAX_ARITY), 0);
}

// A forced witness the catcher's key fixes does not trigger the gate: the key
// asks for a value at given arguments and catches nothing. A forced witness
// the key does not fix triggers it, also beside one the key fixes; names are
// compared whole.
TEST(catch_gate, forced_witness_fixed_by_the_key_does_not_trigger_the_gate) {
    CatchGateFixture f;
    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    const gl::StrSpan fixingKey = sp("(in3[u_int_0_lev_5_47,u_force_lev_5_41,marker,u_5])");
    const gl::StrSpan product = sp("(pr[int_0_lev_5_47,force_lev_5_41,t1])");
    // (a) The only forced witness is a fixed argument of the key.
    ASSERT_FALSE(am.hypothesisCatchApplies(f.memory, f.ifScope, fixingKey, sp(kGoal), product));
    // (b) The same candidate for a key that does not fix it.
    ASSERT_TRUE(am.hypothesisCatchApplies(f.memory, f.ifScope, sp(kKey), sp(kGoal), product));
    ASSERT_TRUE(am.hypothesisCatchApplies(f.memory, f.ifScope,
        sp("(in3[u_int_0_lev_5_47,u_force_lev_5_410,marker,u_5])"), sp(kGoal), product));
    // (c) Two forced witnesses, of which the key fixes one.
    ASSERT_TRUE(am.hypothesisCatchApplies(f.memory, f.ifScope, fixingKey, sp(kGoal),
        sp("(pr[force_lev_5_42,force_lev_5_41,t1])")));
    // The refusal follows the same rule: no role for force_lev_5_41 is known,
    // so the gate refuses where it applies and lets the candidate pass where
    // the key fixes the witness.
    gl::ScratchArena& arena = pages();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    buildInstruction(wi);
    ASSERT_TRUE(am.hypothesisCatchRefuses(f.memory, f.ifScope, sp(kKey), wi, product));
    ASSERT_FALSE(am.hypothesisCatchRefuses(f.memory, f.ifScope, fixingKey, wi, product));
}

// The role gate: the forced witness must satisfy every element of the
// binding existence at rec; another sequence (tied to 3, not 2) is refused;
// the open witness `pi_v` takes one value across the elements.
TEST(catch_gate, role_gate_matches_the_place_with_one_value_per_open_witness) {
    CatchGateFixture f;
    knowRoleOfSeven(f);
    f.know("(sq[1,rec,force_lev_5_8])", f.ifScope);
    f.know("(an[force_lev_5_8,3,rec,v2])", f.ifScope);
    f.know("(fv[v2,1])", f.ifScope);
    f.know("(sq[1,rec,force_lev_5_9])", f.ifScope);
    f.know("(an[force_lev_5_9,2,rec,v3])", f.ifScope);
    gl::ScratchArena& arena = pages();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    buildInstruction(wi);
    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    ASSERT_TRUE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_7"), f.ifScope, 0));
    ASSERT_FALSE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_8"), f.ifScope, 0));
    // v3's `fv` row is missing; v1's does not count for it.
    ASSERT_FALSE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_9"), f.ifScope, 0));
    f.know("(fv[v3,1])", f.ifScope);
    ASSERT_TRUE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_9"), f.ifScope, 0));
    // The facts sit in the `_if_` scope: at main nothing holds.
    ASSERT_FALSE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_7"), gl::NameMap::MAIN_ID, 0));
}

// The value element's gate rule: the other premise and the atomic head,
// implying the witness premise with `marker`; a second premise naming the
// witness, or a head whose output holds no variable of the witness premise,
// gives no value element.
TEST(catch_gate, gate_rules_of_a_value_element) {
    CatchGateFixture f;
    int32_t valueElements = -1;
    const std::vector<GateRule> rules = gateRules(f, "(in3[3,u_6,2,u_5])", false, &valueElements);
    ASSERT_EQ(valueElements, 1);
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(rules[0].element, 0);
    ASSERT_EQ(rules[0].key.size(), static_cast<std::size_t>(3));
    ASSERT_TRUE(rules[0].key[0] == "(in2[1,3,u_2])");
    ASSERT_TRUE(rules[0].key[1] == "(in3[3,u_6,2,u_5])");
    ASSERT_TRUE(rules[0].key[2] == "(in2[1,2,marker])");
    ASSERT_TRUE(rules[0].markedArg == "marker");
    ASSERT_TRUE(rules[0].identity.find("(in2[1,2,marker])") != std::string::npos);
    // Pure: the same instruction gives the same identity.
    ASSERT_TRUE(gateRules(f)[0].identity == rules[0].identity);
    ASSERT_TRUE(gateRules(f, "(in3[3,u_6,2,u_5])", true, &valueElements).empty());
    ASSERT_EQ(valueElements, 0);
    ASSERT_TRUE(gateRules(f, "(in3[3,u_6,u_7,u_5])", false, &valueElements).empty());
    ASSERT_EQ(valueElements, 0);
}

// A gate rule of more than eight premises is visited like a short one
// (D-1107): with eight more premises of the
// implication the gate rule holds nine other premises and the atomic head,
// ten premises, then the witness premise.
TEST(catch_gate, a_gate_rule_of_ten_premises_is_visited) {
    CatchGateFixture f;
    int32_t valueElements = -1;
    const std::vector<GateRule> rules = gateRules(f, "(in3[3,u_6,2,u_5])", false, &valueElements, 8);
    ASSERT_EQ(valueElements, 1);
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(rules[0].key.size(), static_cast<std::size_t>(11));
    ASSERT_TRUE(rules[0].key[0] == "(in2[1,3,u_2])");
    for (int32_t k = 0; k < 8; ++k)
        ASSERT_TRUE(rules[0].key[static_cast<std::size_t>(1 + k)] == "(in2[1," + std::to_string(10 + k) + ",u_2])");
    ASSERT_TRUE(rules[0].key[9] == "(in3[3,u_6,2,u_5])");
    ASSERT_TRUE(rules[0].key[10] == "(in2[1,2,marker])");
    ASSERT_TRUE(rules[0].markedArg == "marker");
}

// A gate rule from a flat record of more than eight atoms is visited like a
// short one (D-1107): the head is an existence
// whose flat record holds ten atoms, the configured atom over the head's
// arguments and nine membership atoms over a bound placeholder each, so the
// gate rule holds the other premise and the ten atoms, eleven premises, then
// the witness premise.
TEST(catch_gate, a_gate_rule_from_a_flat_record_of_ten_atoms_is_visited) {
    CatchGateFixture f;
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions);
    gl::LogicalEntity existence;
    existence.category = "existence";
    existence.signature = "(tenAtoms[u_1,u_2,u_3,u_4])";
    existence.arity = 4;
    existence.elements = { "(in3[u_1,u_2,u_3,u_4])", "(in2[u_1,1,u_4])" };
    existence.integrationImplications = {
        { "(implication9903[u_1,u_2,u_3,u_4])", gl::IntegrationRuleKind::Flat, -1 } };
    compiled["tenAtoms"] = existence;
    gl::LogicalEntity flat;
    flat.category = "implication";
    flat.signature = "(implication9903[u_1,u_2,u_3,u_4])";
    flat.arity = 4;
    flat.elements = { "(in3[u_1,u_2,u_3,u_4])" };
    for (int32_t k = 0; k < 9; ++k) flat.elements.push_back("(in2[u_1,w" + std::to_string(k) + ",u_4])");
    flat.elements.push_back("(tenAtoms[u_1,u_2,u_3,u_4])");
    compiled["implication9903"] = flat;
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);

    int32_t valueElements = -1;
    const std::vector<GateRule> rules = gateRules(f, "(tenAtoms[3,u_6,2,u_5])", false, &valueElements);
    ASSERT_EQ(valueElements, 1);
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(rules[0].key.size(), static_cast<std::size_t>(12));
    ASSERT_TRUE(rules[0].key[0] == "(in2[1,3,u_2])");
    ASSERT_TRUE(rules[0].key[1] == "(in3[3,u_6,2,u_5])");
    for (int32_t k = 0; k < 9; ++k)
        ASSERT_TRUE(rules[0].key[static_cast<std::size_t>(2 + k)]
            == "(in2[3,pi_gate_" + std::to_string(k + 1) + ",u_5])");
    ASSERT_TRUE(rules[0].key[11] == "(in2[1,2,marker])");
    ASSERT_TRUE(rules[0].markedArg == "marker");
}

// The gate decision: without a permission the right candidate waits; a
// permission for (9, t1) lets exactly the candidate appending t1 at 9 pass;
// a role swap, an unshot value or an extra argument stays refused; outside
// the `_if_` scope or without a forced witness the gate does not apply.
TEST(catch_gate, refusal_follows_role_and_permission) {
    CatchGateFixture f;
    knowRoleOfSeven(f);
    f.know("(sq[1,rec,force_lev_5_8])", f.ifScope);
    f.know("(an[force_lev_5_8,3,rec,v2])", f.ifScope);
    f.know("(fv[v2,1])", f.ifScope);
    ASSERT_TRUE(refuses(f, f.ifScope, "(ap[9,t1,force_lev_5_7,1])"));
    const std::vector<GateRule> rules = gateRules(f);
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(1));
    const int32_t ruleId = f.memory.ruleInterner.encode(gl::StrSpan(rules[0].identity));
    f.memory.lbMemory.catchPermissions.insertSorted(gl::packInt32Pair(ruleId, f.ifScope),
        f.memory.templateInterner.encode(sp("(in2[9,t1,marker])")));
    ASSERT_FALSE(refuses(f, f.ifScope, "(ap[9,t1,force_lev_5_7,1])"));
    ASSERT_TRUE(refuses(f, f.ifScope, "(ap[9,t2,force_lev_5_7,1])"));
    ASSERT_TRUE(refuses(f, f.ifScope, "(ap[9,t1,force_lev_5_8,1])"));
    ASSERT_TRUE(refuses(f, f.ifScope, "(ap[9,t1,force_lev_5_7,5])"));
    ASSERT_FALSE(refuses(f, gl::NameMap::MAIN_ID, "(ap[9,t2,force_lev_5_7,1])"));
    ASSERT_FALSE(refuses(f, f.ifScope, "(ap[9,t2,s7,1])"));
}

// The drain files a staged permission once under its rule and firing scope.
TEST(catch_gate, drain_files_each_permission_once) {
    CatchGateFixture f;
    const int32_t ruleId = f.memory.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_9])(in2[1,2,marker]))"));
    f.memory.lbMemory.catchGateKeys.insertSorted(ruleId, f.memory.templateInterner.encode(sp("(sq[1,9,marker])")));
    gl::SealedPageSet sealed;
    sealed.bind(&gl::staticMemory());
    const std::string head = "(in2[9,t1,marker])";
    const gl::CatchPermissionRecord record{
        gl::SealedString::copyFrom(sealed, head.data(), static_cast<int32_t>(head.size())),
        gl::SealedString::copyFrom(sealed, f.ifName.data(), static_cast<int32_t>(f.ifName.size())), ruleId };
    f.memory.catchPermissionRecords.push_back(record);
    f.memory.catchPermissionRecords.push_back(record);
    f.analyzer.admissionMemory.drainCatchPermissions(f.memory);
    f.memory.catchPermissionRecords.clear();
    const int32_t row = f.memory.lbMemory.catchPermissions.lookup(gl::packInt32Pair(ruleId, f.ifScope));
    ASSERT_TRUE(row != 0);
    ASSERT_EQ(f.memory.lbMemory.catchPermissions.runLen(row), 1);
    ASSERT_TRUE(f.memory.templateInterner.decodeView(f.memory.lbMemory.catchPermissions.valueAt(row, 0))
        .toStdString() == head);
    sealed.seal();
    sealed.freePages();
}

// The opt-in premise patterns: with them a fact of a present premise passes
// the request statement filter; the goal-demand variants stay without.
TEST(catch_gate, goal_demand_install_stages_premise_patterns_on_request) {
    for (const bool stage : { true, false }) {
        CatchGateFixture f;
        const std::string a = "(in2[pi_1,pi_2,u_2])";
        const std::string b = "(in3[pi_2,u_6,pi_3,u_5])";
        const std::string head = "(in2[pi_1,pi_3,marker])";
        const gl::StrSpan key[3] = { gl::StrSpan(a), gl::StrSpan(b), gl::StrSpan(head) };
        f.analyzer.hashRuleInstaller.installGoalDemandVariant(f.memory, key, 3, sp("marker"),
            sp("(>[pi_1,pi_2,pi_3](in2[pi_1,pi_2,u_2])(in3[pi_2,u_6,pi_3,u_5])(in2[pi_1,pi_3,marker]))"),
            sp("main"), stage);
        const gl::IntEncodedExpr row = gl::encodeExpression(sp("(in2[a,b,2])"), sp("main"), f.memory.nameMap);
        ASSERT_EQ(gl::premisePatternAdmitsIn(f.memory.overallHashMemory.premisePatterns, f.memory.nameMap, row,
            gl::BlockAnchorNames{}), stage);
    }
}

// A gate rule's marker firing becomes a staged permission; any other marker
// firing keeps its algebra demand and integration preparation.
TEST(catch_gate, gate_rule_firing_is_intercepted_as_a_permission) {
    CatchGateFixture f;
    const int32_t ruleId = f.memory.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_9])(in2[1,2,marker]))"));
    const int32_t otherId = f.memory.ruleInterner.encode(sp("(>[1,2](in2[1,2,u_8])(in2[1,2,marker]))"));
    f.memory.lbMemory.catchGateKeys.insertSorted(ruleId, f.memory.templateInterner.encode(sp("(sq[1,9,marker])")));
    for (const bool gate : { true, false }) {
        gl::SealedPageSet sealed;
        sealed.bind(&gl::staticMemory());
        const auto s = [&](const std::string& text) {
            return gl::SealedString::copyFrom(sealed, text.data(), static_cast<int32_t>(text.size()));
        };
        gl::FiringRecord r;
        r.isMarker = true;
        r.rplExpr2 = s("(in2[9,t1,marker])");
        r.validityName = s(f.ifName);
        r.demandSourceImplId = gate ? ruleId : otherId;
        const int levels[1] = { 0 };
        r.levels = gl::SealedSpan<int>::copyFrom(sealed, levels, 1);
        r.originTag = s("implication");
        r.alreadyKnown = false;
        sealed.appendRecord(r);
        gl::SealedPageSet* parts[1] = { &sealed };
        f.analyzer.ruleEvaluator.applyFiringRecords(f.memory, parts, 1, false);
        ASSERT_EQ(f.memory.catchPermissionRecords.size(), static_cast<std::size_t>(gate ? 1 : 0));
        ASSERT_EQ(f.memory.deferredIntegrationPreps.size(), static_cast<std::size_t>(gate ? 0 : 1));
        ASSERT_EQ(f.memory.admissionKeysAlgebra.size(), static_cast<std::size_t>(gate ? 0 : 1));
        f.memory.catchPermissionRecords.clear();
        f.memory.deferredIntegrationPreps.clear();
        f.memory.admissionKeysAlgebra.clear();
        if (sealed.filling()) sealed.seal();
        sealed.freePages();
    }
}

// `catchRoleMatches` rejects on a failing closed element before enumerating
// open-element rows, matching open-before-closed semantics.
TEST(catch_gate, role_gate_closed_elements_short_circuit_before_open) {
    CatchGateFixture f;
    f.know("(an[force_lev_5_7,2,rec,v1])", f.ifScope);
    f.know("(an[force_lev_5_7,2,rec,v2])", f.ifScope);
    gl::ScratchArena& arena = pages();
    gl::ScratchScope frame(arena);
    gl::WorkInstruction wi(&arena);
    int32_t mark = wi.elemMark();
    wi.addElement(sp("(an[marker,u_2,u_9,pi_v])"));
    wi.addElement(sp("(sq[u_1,u_9,marker])"));
    wi.commitEntity(sp("existence"), sp("(pv[u_1,u_9,u_2,pi_v])"), sp(""), 4, mark);
    wi.setMarkedGoal(sp(kGoal));
    wi.setGoal(sp(kGoal));
    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    ASSERT_FALSE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_7"), f.ifScope, 0));
    f.know("(sq[1,rec,force_lev_5_7])", f.ifScope);
    ASSERT_TRUE(am.catchRoleMatches(f.memory, wi, 0, sp("force_lev_5_7"), f.ifScope, 0));
}

// `integrationDemandOpen` precomputed route-3 matches reproduce full-lookup
// decisions across forced catch-gate refusals, granted permission shots, and
// weak-step shared-input refusals.
TEST(catch_gate, integration_demand_open_precomputed_matches_full_lookup) {
    CatchGateFixture f;
    f.know("(in2[1,rec,force_lev_5_7])", f.ifScope);
    f.know("(an[force_lev_5_7,2,rec,v1])", f.ifScope);
    f.know("(fv[v1,1])", f.ifScope);
    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    const gl::StrSpan keySpan = sp("(in2[u_1,u_9,marker])");
    const gl::StrSpan barePark = sp("(in2[1,9,marker])");
    const gl::StrSpan ifSpan(f.ifName);
    const int64_t pk = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        keySpan.toStdString(), f.ifName);
    const auto buildEligible = [&](gl::WorkInstruction& wi) {
        int32_t mark = wi.elemMark();
        wi.addElement(keySpan);
        wi.addElement(sp("(an[marker,u_2,u_9,pi_v])"));
        wi.addElement(sp("(fv[pi_v,u_1])"));
        wi.commitEntity(sp("existence"), sp("(pv[u_1,u_9,u_2,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(im[marker,u_2,u_5,u_6])"));
        wi.addElement(sp("(fd[marker,pi_v])"));
        wi.commitEntity(sp("and"), sp("(an[marker,u_2,u_9,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(in2[1,2,marker])"));
        wi.addElement(sp("(in2[1,3,u_2])"));
        wi.addElement(sp("(in3[3,u_6,2,u_5])"));
        wi.commitEntity(sp("implication"), sp("(im[marker,u_2,u_5,u_6])"), sp(""), 4, mark);
        wi.setMarkedGoal(sp(kGoal));
        wi.setGoal(sp(kGoal));
    };
    const int32_t roleRuleId = [&]() {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        buildEligible(wi);
        std::string identity;
        am.forEachCatchGateRule(f.memory, wi, 0, strings(),
            [&](int32_t, const gl::StrSpan*, int32_t, gl::StrSpan, gl::StrSpan id) { identity = id.toStdString(); });
        return f.memory.ruleInterner.encode(gl::StrSpan(identity));
    }();
    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        buildEligible(wi);
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        entries.findOrEmplaceWork(wi, f.memory.valueInterner);
        entries.writeToCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(pk);
    }

    const std::string srcs[4] = {
        "(ap[9,t1,force_lev_5_7,1])",
        "(ap[9,t2,force_lev_5_7,1])",
        "(ap[9,t1,force_lev_5_8,1])",
        "(ap[9,t2,s7,1])"
    };
    for (int i = 0; i < 4; ++i) {
        const bool fullLookup = am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[i]));
        const bool precomputed = am.integrationDemandOpen(
            f.memory, barePark, ifSpan, gl::StrSpan(srcs[i]), &pk, 1);
        ASSERT_EQ(precomputed, fullLookup);
    }
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[0]), &pk, 1));
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[1]), &pk, 1));
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[2]), &pk, 1));
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[3]), &pk, 1));

    // Grant one shot permission `(in2[9,t1,marker])` and verify catch-gate decisions.
    f.memory.lbMemory.catchPermissions.insertSorted(gl::packInt32Pair(roleRuleId, f.ifScope),
        f.memory.templateInterner.encode(sp("(in2[9,t1,marker])")));
    for (int i = 0; i < 4; ++i) {
        const bool fullLookup = am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[i]));
        const bool precomputed = am.integrationDemandOpen(
            f.memory, barePark, ifSpan, gl::StrSpan(srcs[i]), &pk, 1);
        ASSERT_EQ(precomputed, fullLookup);
    }
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[0]), &pk, 1));
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[1]), &pk, 1));
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[2]), &pk, 1));
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, gl::StrSpan(srcs[3]), &pk, 1));

    // Weak-step shared-input refusal: an instruction whose goal shares no input
    // variable with `src` is refused by both full-lookup and precomputed calls.
    const gl::StrSpan disjointKeySpan = sp("(in2[u_4,u_9,marker])");
    const gl::StrSpan disjointBarePark = sp("(in2[4,9,marker])");
    const int64_t disjointPk = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        disjointKeySpan.toStdString(), f.ifName);
    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        buildEligible(wi);
        wi.setGoal(sp("(goal74[8,9])"));
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, disjointPk);
        entries.findOrEmplaceWork(wi, f.memory.valueInterner);
        entries.writeToCold(f.memory.overallHashMemory.admissionMapIntegration, disjointPk);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(disjointPk);
    }
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, disjointBarePark, ifSpan, gl::StrSpan(srcs[3])));
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, disjointBarePark, ifSpan, gl::StrSpan(srcs[3]), &disjointPk, 1));
}

// `integrationDemandOpen` and `isAdmittedIntegration` keep `catchKey` alive
// across `templateInterner` sub-page growth triggered by canonical statement
// lookups inside `catchRoleMatches`, skip `markId != 0` refused instructions,
// and continue past an instruction-0 catch refusal to open instruction 1.
TEST(catch_gate, integration_demand_open_multi_entry_refusal_mark_and_canonical_subpage_growth) {
    CatchGateFixture f;
    f.know("(in2[1,rec_alias,force_lev_5_7])", f.ifScope);
    f.know("(an[force_lev_5_7,2,rec,v1])", f.ifScope);
    f.know("(fv[v1,1])", f.ifScope);
    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> rows(&arena, &dirty);
        const gl::TransientOrigin origin{true, gl::OriginTag::broadcast, nullptr, 0};
        const int level = 1;
        f.analyzer.statementMemory.addStatement(sp("(=[rec,rec_alias])"), f.memory, true, &level, 1, origin,
            gl::StrSpan(f.ifName), rows);
    }

    // Populate `templateInterner` so subsequent canonical statement indexing
    // crosses sub-page growth boundaries during `catchRoleMatches`.
    for (int p = 0; p < 12; ++p) {
        const std::string pad = "(pad" + std::to_string(p) + "[u_1,u_2,marker,abcdefghijklmnop])";
        f.memory.templateInterner.encode(gl::StrSpan(pad));
    }

    gl::AdmissionMemory& am = f.analyzer.admissionMemory;
    const gl::StrSpan keySpan = sp("(in2[u_1,u_9,marker])");
    const gl::StrSpan barePark = sp("(in2[1,9,marker])");
    const gl::StrSpan ifSpan(f.ifName);
    const int64_t pk = gl::mintTemplateKey(f.memory.templateInterner, f.memory.nameMap,
        keySpan.toStdString(), f.ifName);

    const auto buildFirst = [&](gl::WorkInstruction& wi) {
        int32_t mark = wi.elemMark();
        wi.addElement(keySpan);
        wi.addElement(sp("(an[marker,u_2,u_9,pi_v])"));
        wi.addElement(sp("(fv[pi_v,u_1])"));
        wi.commitEntity(sp("existence"), sp("(pv[u_1,u_9,u_2,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(im[marker,u_2,u_5,u_6])"));
        wi.commitEntity(sp("and"), sp("(an[marker,u_2,u_9,pi_v])"), sp(""), 4, mark);
        mark = wi.elemMark();
        wi.addElement(sp("(in2[1,2,marker])"));
        wi.addElement(sp("(in2[1,3,u_2])"));
        wi.addElement(sp("(in3[3,u_6,2,u_5])"));
        wi.commitEntity(sp("implication"), sp("(im[marker,u_2,u_5,u_6])"), sp(""), 4, mark);
        wi.setMarkedGoal(sp(kGoal));
        wi.setGoal(sp(kGoal));
    };

    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi0(&arena);
        buildFirst(wi0);
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        entries.findOrEmplaceWork(wi0, f.memory.valueInterner);
        entries.writeToCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(pk);
    }

    const gl::StrSpan forcedSrc = sp("(ap[9,t1,force_lev_5_7,1])");
    // Instruction 0 fails Gate 2 (no catch permission), while canonical lookup
    // in `catchRoleMatches` extends `templateStrings`.
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, forcedSrc, &pk, 1));
    ASSERT_FALSE(am.isAdmittedIntegration(f.memory, barePark, sp("marker"), barePark, ifSpan,
        false, 0, nullptr, 0, &forcedSrc));

    // Append a second instruction (rl == 2) whose key is not bound inside an
    // existence (`catchExistenceEntity == -1`): entry 0 is refused by catch
    // gate, entry 1 stays open.
    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi1(&arena);
        wi1.setMarkedGoal(sp("(goal74[1,9])"));
        wi1.setGoal(sp("(goal74[1,9])"));
        const int32_t m1 = wi1.elemMark();
        wi1.commitEntity(sp("predicate"), keySpan, sp(""), 2, m1);
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        entries.findOrEmplaceWork(wi1, f.memory.valueInterner);
        entries.writeToCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(pk);
    }
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, forcedSrc));
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, forcedSrc, &pk, 1));
    ASSERT_TRUE(am.isAdmittedIntegration(f.memory, barePark, sp("marker"), barePark, ifSpan,
        false, 0, nullptr, 0, &forcedSrc));

    // Mark entry 1 as refused for `forcedSrc` (`markId != 0`): entry 0 is
    // still catch-refused and entry 1 is skipped via `hasMark`, leaving the
    // demand closed for `forcedSrc` while remaining open for a fresh source.
    {
        gl::ScratchArena& arena = pages();
        gl::ScratchScope frame(arena);
        gl::ArenaIntegrationMap entries(&arena, &f.memory.valueInterner);
        entries.buildFromCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        ASSERT_EQ(entries.entries.size(), 2);
        const int32_t refusedId = f.memory.valueInterner.encode(
            gl::StrSpan(am.refusalMarkScratch(f.memory, forcedSrc, f.ifScope, strings())));
        for (int32_t ei = 0; ei < entries.entries.size(); ++ei) {
            if (entries.entries[ei].goalId == f.memory.valueInterner.lookup(sp("(goal74[1,9])")))
                entries.insertValue(ei, refusedId);
        }
        entries.writeToCold(f.memory.overallHashMemory.admissionMapIntegration, pk);
        f.memory.lbMemory.canonicalUses.integrationDemands.changed(pk);
    }
    ASSERT_FALSE(am.integrationDemandOpen(f.memory, barePark, ifSpan, forcedSrc, &pk, 1));
    ASSERT_TRUE(am.integrationDemandOpen(f.memory, barePark, ifSpan, sp("(ap[9,t2,s7,1])"), &pk, 1));
}

// `MarkedGroupVisitCache` reproduces uncached `markedGroupAdmits` answers when
// groups are waiting and once ready.
TEST(catch_gate, marked_group_visit_cache_matches_uncached_admits) {
    CatchGateFixture f;
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(f.analyzer.definitions);
    gl::LogicalEntity existence;
    existence.category = "existence";
    existence.signature = "(witnessPairC[u_1,u_2,u_3])";
    existence.arity = 3;
    existence.elements = { "(preorder[u_1,u_2,1,u_3])", "(preorder[u_1,u_2,u_3,1])" };
    existence.integrationImplications = {
        { "(implication9903[u_1,u_2,u_3])", gl::IntegrationRuleKind::OneLevel, -1 } };
    compiled["witnessPairC"] = existence;
    gl::LogicalEntity oneLevel;
    oneLevel.category = "implication";
    oneLevel.signature = "(implication9903[u_1,u_2,u_3])";
    oneLevel.arity = 3;
    oneLevel.elements = { "(preorder[u_1,u_2,1,u_3])", "(preorder[u_1,u_2,u_3,1])", "(witnessPairC[u_1,u_2,u_3])" };
    compiled["implication9903"] = oneLevel;
    gl::CompiledDefinitionFixture::sync(f.analyzer.definitions);

    const int64_t groupEntry = gl::packInt32Pair(
        f.memory.lbStateInterner.encode("(t[marker])|(preorder[1,4,marker,a]);(preorder[1,4,a,marker])|(q[a])"),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    f.memory.lbMemory.markedPremiseGroups.mint(groupEntry);

    gl::MarkedGroupVisitCache waitingCache;
    ASSERT_FALSE(f.analyzer.admissionMemory.markedGroupAdmits(
        f.memory, sp("(witnessPairC[1,4,a])"), sp("(preorder[1,4,a,marker])"), sp("main"), &waitingCache));
    ASSERT_EQ(waitingCache.readyCount, 0);
    ASSERT_FALSE(f.analyzer.admissionMemory.markedGroupAdmits(
        f.memory, sp("(witnessPairC[1,4,b])"), sp("(preorder[1,4,b,marker])"), sp("main"), &waitingCache));

    f.know("(q[a])", gl::NameMap::MAIN_ID);
    gl::MarkedGroupVisitCache readyCache;
    ASSERT_TRUE(f.analyzer.admissionMemory.markedGroupAdmits(
        f.memory, sp("(witnessPairC[1,4,a])"), sp("(preorder[1,4,a,marker])"), sp("main"), &readyCache));
    ASSERT_EQ(readyCache.readyCount, 1);
    ASSERT_TRUE(f.analyzer.admissionMemory.markedGroupAdmits(
        f.memory, sp("(witnessPairC[1,4,a])"), sp("(preorder[1,4,a,marker])"), sp("main"), &readyCache));
    ASSERT_FALSE(f.analyzer.admissionMemory.markedGroupAdmits(
        f.memory, sp("(witnessPairC[1,4,b])"), sp("(preorder[1,4,b,marker])"), sp("main"), &readyCache));
}
