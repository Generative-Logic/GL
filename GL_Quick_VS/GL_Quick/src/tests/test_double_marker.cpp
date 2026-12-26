/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the double-marker integration demands
///        (D-492).
///
/// @details
/// Covers the `AdmissionMemory` side: the key template of a disjunct with
/// two open arguments, the probe template of a single-marker constituent,
/// predicate visibility, the route-5 probe at a scope and its strict
/// ancestors, and the filing door with its eligibility. The disjuncts are
/// the two `bezEq` leaves of FTA row 121's flattened `bez1` goal.

#include "../memory.hpp"
#include <cstring>
#include <set>
#include <string>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

namespace {

    /// @brief Span over a NUL-terminated literal.
    ///
    /// @param text The literal.
    /// @return The span (no terminator).
    gl::StrSpan span(const char* text) {
        return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
    }

    /// @brief Copy of a scratch string's bytes.
    ///
    /// @param s The scratch string.
    /// @return Its text.
    std::string text(const gl::ScratchString& s) {
        const gl::StrSpan view(s);
        return std::string(view.ptr, static_cast<std::size_t>(view.len));
    }

    /// @brief The test's string-tier scratch arena (the main-thread slot).
    ///
    /// @return The arena.
    gl::ScratchArena& stringArena() {
        return gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    }

    /// @brief Every double-marker key of @p m as `template@scope`.
    ///
    /// @param m The memory block.
    /// @return The keys.
    std::set<std::string> doubleKeys(gl::Memory& m) {
        std::set<std::string> out;
        const auto& keys = m.overallHashMemory.admissionMapIntegrationDouble;
        for (int32_t id = 1; id <= keys.count(); ++id) {
            const gl::StatementKey key = gl::Codec<gl::StatementKey>::decode(keys.keyAt(id));
            out.insert(m.templateInterner.decode(key.orig) + "@" + m.nameMap.decode(key.validity));
        }
        return out;
    }

    // Row 121's two or9 disjuncts: a = u_12, b = u_9, x = pi_lev_3_12,
    // y = pi_lev_3_13.
    const char* const kDisjunctA = "(bezEq[u_1,u_4,u_5,u_6,u_12,pi_lev_3_12,u_9,pi_lev_3_13])";
    const char* const kDisjunctB = "(bezEq[u_1,u_4,u_5,u_6,u_9,pi_lev_3_13,u_12,pi_lev_3_12])";

    /// @brief A work instruction on its own arena, for driving a goal's
    ///        Case B outside a block's prover step.
    struct InstructionFixture {
        gl::GlobalMemoryManager g;
        gl::LbArena lb;
        gl::WorkInstruction wi;
        InstructionFixture()
            : g(), lb((g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 }), &g)), wi(&lb) {}
    };

    /// @brief The core name of a compact expression `(name[...])`.
    ///
    /// @param compact The compact text.
    /// @return Its core name.
    std::string coreName(const std::string& compact) {
        const std::size_t open = compact.find('(');
        return compact.substr(open + 1, compact.find('[') - open - 1);
    }

} // namespace

// The key keeps the u_ arguments and marks the two open positions in order;
// any other count of open positions, or one name at both, is no double key.
TEST(double_marker, key_template_needs_two_distinct_open_arguments) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    gl::ScratchString out;
    ASSERT_TRUE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(span(kDisjunctA), arena, out));
    ASSERT_TRUE(text(out) == "(bezEq[u_1,u_4,u_5,u_6,u_12,marker1,u_9,marker2])");
    ASSERT_TRUE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(span(kDisjunctB), arena, out));
    ASSERT_TRUE(text(out) == "(bezEq[u_1,u_4,u_5,u_6,u_9,marker1,u_12,marker2])");
    ASSERT_TRUE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(span("!(=[pi_lev_0_1,pi_lev_0_2])"), arena, out));
    ASSERT_TRUE(text(out) == "!(=[marker1,marker2])");

    ASSERT_FALSE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(
        span("(bezEq[u_1,u_4,u_5,u_6,u_12,pi_lev_3_12,u_9,u_7])"), arena, out));
    ASSERT_FALSE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(
        span("(bezEq[u_1,u_4,u_5,u_6,x,pi_lev_3_12,u_9,y])"), arena, out));
    ASSERT_FALSE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(
        span("(bezEq[u_1,u_4,u_5,u_6,u_12,x,u_9,x])"), arena, out));
    ASSERT_FALSE(gl::AdmissionMemory::makeDoubleMarkerKeyScratch(
        span("(in3[u_1,u_2,u_3,u_4])"), arena, out));
}

// The probe marks the witness and the chosen other position (earlier one
// first) and gives every remaining argument the stored keys' u_ spelling.
TEST(double_marker, probe_template_marks_the_witness_and_one_other_position) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan caseHead = span("(bezEq[1,4,5,6,12,force_lev_3_1,9,marker])");
    ASSERT_TRUE(text(gl::AdmissionMemory::makeDoubleMarkerQueryScratch(caseHead, 7, 5, arena))
        == "(bezEq[u_1,u_4,u_5,u_6,u_12,marker1,u_9,marker2])");
    ASSERT_TRUE(text(gl::AdmissionMemory::makeDoubleMarkerQueryScratch(caseHead, 7, 0, arena))
        == "(bezEq[marker1,u_4,u_5,u_6,u_12,u_force_lev_3_1,u_9,marker2])");
    ASSERT_TRUE(text(gl::AdmissionMemory::makeDoubleMarkerQueryScratch(
        span("(bezEq[1,4,5,6,12,marker,9,z])"), 5, 7, arena))
        == "(bezEq[u_1,u_4,u_5,u_6,u_12,marker1,u_9,marker2])");
    ASSERT_TRUE(text(gl::AdmissionMemory::makeDoubleMarkerQueryScratch(span("!(=[marker,7])"), 0, 1, arena))
        == "!(=[marker1,marker2])");
}

// Filing, visibility and the route-5 probe: a key at main admits a case
// branch's one-open constituent; a key at a branch admits only there; a
// differing fixed argument or a second marker never matches.
TEST(double_marker, filed_keys_admit_one_open_constituents_at_scope_and_below) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::NameId root = gl::NameMap::MAIN_ID;
    const gl::NameId child = mb.nameMap.encodePush(root, "case_child");
    const std::string childName = mb.nameMap.decode(child);
    const gl::NameId sibling = mb.nameMap.encodePush(root, "case_sibling");
    const std::string siblingName = mb.nameMap.decode(sibling);
    const gl::StrSpan mainScope("main", 4);

    // Filing: a new key, a repeat that files nothing, a key at the branch.
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb, span(kDisjunctA), mainScope));
    ASSERT_FALSE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb, span(kDisjunctA), mainScope));
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb, span(kDisjunctB),
        gl::StrSpan(childName)));
    // One open argument, or a predicate that keys no integration
    // instruction, files nothing.
    ASSERT_FALSE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(bezEq[u_1,u_4,u_5,u_6,u_12,pi_lev_3_12,u_9,u_7])"), mainScope));
    ASSERT_FALSE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in[pi_lev_3_12,pi_lev_3_13])"), mainScope));
    const std::set<std::string> expected = {
        "(bezEq[u_1,u_4,u_5,u_6,u_12,marker1,u_9,marker2])@main",
        "(bezEq[u_1,u_4,u_5,u_6,u_9,marker1,u_12,marker2])@" + childName };
    ASSERT_TRUE(doubleKeys(mb) == expected);
    for (int32_t id = 1; id <= mb.overallHashMemory.admissionMapIntegrationDouble.count(); ++id)
        ASSERT_EQ(mb.overallHashMemory.admissionMapIntegrationDouble.valueAt(id), int64_t(0));

    // Visibility: at the key's scope and below; a predicate without keys
    // is never visible.
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerPredicateVisible(mb,
        span("(bezEq[1,4,5,6,12,y,9,marker])"), root));
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerPredicateVisible(mb,
        span("(bezEq[1,4,5,6,12,y,9,marker])"), child));
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerPredicateVisible(mb,
        span("(in3[1,4,marker,5])"), child));

    // Route 5: the main key admits at main and in the branch below it.
    const gl::StrSpan caseHead = span("(bezEq[1,4,5,6,12,force_lev_3_1,9,marker])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, caseHead, gl::StrSpan(childName)));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, caseHead, mainScope));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb,
        span("(bezEq[1,4,5,6,13,force_lev_3_1,9,marker])"), gl::StrSpan(childName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb,
        span("(bezEq[1,4,5,6,12,marker,9,marker])"), gl::StrSpan(childName)));
    // The branch key admits in its branch only.
    const gl::StrSpan reverse = span("(bezEq[1,4,5,6,9,y,12,marker])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, reverse, gl::StrSpan(childName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, reverse, mainScope));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, reverse, gl::StrSpan(siblingName)));
    // The probe records nothing.
    ASSERT_TRUE(doubleKeys(mb) == expected);
}

// The strong step's bound premise files the block's induction demand and
// records its key; a goal filing records none. Route 5 through the induction
// key admits only when the original is allowed (lemma input values, sets and
// operators; D-502); a goal key admits regardless
// of the original.
TEST(double_marker, induction_demand_records_its_key_and_gates_route_5) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "case_child");
    const std::string childName = mb.nameMap.decode(child);
    const gl::StrSpan mainScope("main", 4);

    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb, span(kDisjunctA), mainScope));
    ASSERT_EQ(mb.inductionDoubleKey, int64_t(0));
    // m = 11 and x = 12 open, n = 10 and + = 4 fixed.
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    int64_t key = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(in3[marker1,marker2,u_10,u_4])"), std::string("main"), key));
    ASSERT_EQ(mb.inductionDoubleKey, key);
    ASSERT_EQ(mb.overallHashMemory.admissionMapIntegrationDouble.count(), 2);

    // r + marker = 10 below main: the induction key admits only when allowed.
    const gl::StrSpan remainderStep = span("(in3[r,marker,10,4])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(childName)));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(childName), true));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(childName), false));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, mainScope, false));
    // The goal key is not gated.
    const gl::StrSpan caseHead = span("(bezEq[1,4,5,6,12,force_lev_3_1,9,marker])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, caseHead, gl::StrSpan(childName), false));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, caseHead, mainScope, false));
}

// One order per path (D-519): where the induction
// hypothesis already ate another slot, the strong demand is refused; at a
// scope where it ate nothing, or ate the strong slot itself, it admits.
TEST(double_marker, induction_demand_keeps_one_order_per_path) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "case_child");
    const gl::NameId other = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "case_other");
    const std::string childName = mb.nameMap.decode(child);
    const std::string otherName = mb.nameMap.decode(other);
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(mb.inductionDoubleKey != 0);

    const gl::StrSpan remainderStep = span("(in3[r,marker,10,4])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(childName)));
    mb.recordInductionEat(child, 7);
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(childName)));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(otherName)));
    mb.recordInductionEat(other, gl::Memory::kStrongInductionSlot);
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, remainderStep, gl::StrSpan(otherName)));
}

// Linking through the path facts (D-501):
// D1's chain reaches every enclosing witness (p's `in3[r,p,b,+]` reaches r,
// t's `and30[q,b,t,*,r,a,+,N]` reaches t and q), also transitively through
// separate facts; a witness no fact connects is not reached, and a shared
// fixed argument links nothing.
TEST(double_marker, enclosing_witnesses_link_through_the_path_facts) {
    const gl::StrSpan d1[] = {
        span("(in[p,1])"), span("(in3[r,p,10,4])"),
        span("(in[t,1])"), span("(and30[q,10,t,5,r,9,4,1])"),
        span("(in[q,1])"), span("(existence20[1,q,10,5,r,9,4])"),
        span("(in[r,1])"), span("(remainder[1,4,5,9,10,r])") };
    const gl::StrSpan enclosing[] = { span("t"), span("q"), span("r") };
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerEnclosingLinked(span("p"), enclosing, 3, d1, 8));

    // q reaches p only through t and r, each through its own fact.
    const gl::StrSpan chain[] = { span("(in3[q,10,t,5])"), span("(in3[t,r,9,4])"), span("(in3[r,p,10,4])") };
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerEnclosingLinked(span("p"), enclosing, 3, chain, 3));

    // q is named only with fixed arguments: not reached.
    const gl::StrSpan loose[] = { span("(in3[r,p,10,4])"), span("(in3[t,r,9,4])"),
        span("(in[q,1])"), span("(in3[q,10,10,5])") };
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerEnclosingLinked(span("p"), enclosing, 3, loose, 4));

    // The fixed 10 shared with the hit's fact does not link t.
    const gl::StrSpan onlyT[] = { span("t") };
    const gl::StrSpan fixedOnly[] = { span("(in3[r,p,10,4])"), span("(in3[t,10,9,4])") };
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerEnclosingLinked(span("p"), onlyT, 1, fixedOnly, 2));

    // A negated fact links like any other.
    const gl::StrSpan negated[] = { span("!(=[t,p])") };
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerEnclosingLinked(span("p"), onlyT, 1, negated, 1));
}

// A flat variant made of two witnesses' typing and one compiled non-atomic
// condition holding both qualifies, and names that condition
// (D-725); a negated, OR or atomic condition, one or three
// open positions (also one name at two of them), a second condition, a typing
// atom naming another argument, or a fourth premise do not.
TEST(double_marker, single_two_open_flat_premise_qualifies) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["or990"] = gl::LogicalEntity("or",
        { "(bezEq[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])", "(bezEq[u_1,u_2,u_3,u_4,u_7,u_8,u_5,u_6])" },
        "(or990[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])", 8);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const gl::StrSpan x = span("(in[pi_lev_2_15,u_1])");
    const gl::StrSpan y = span("(in[pi_lev_2_16,u_1])");
    const gl::StrSpan linSol[] = { x, y, span("(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])") };
    gl::StrSpan condition;
    ASSERT_TRUE(gl::AdmissionMemory::singleTwoOpenFlatPremise(linSol, 3, ea.definitions, condition));
    ASSERT_TRUE(std::string(condition.ptr, static_cast<std::size_t>(condition.len))
        == "(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])");
    // The typing atoms may stand anywhere in the list.
    const gl::StrSpan reordered[] = { x, linSol[2], y };
    ASSERT_TRUE(gl::AdmissionMemory::singleTwoOpenFlatPremise(reordered, 3, ea.definitions, condition));
    ASSERT_TRUE(std::string(condition.ptr, static_cast<std::size_t>(condition.len))
        == "(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])");

    const gl::StrSpan negated[] = { x, y, span("!(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(negated, 3, ea.definitions, condition));
    const gl::StrSpan disjunction[] = { x, y, span("(or990[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(disjunction, 3, ea.definitions, condition));
    // An atomic condition does not qualify, whatever its open arguments.
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).insert(std::make_pair(std::string("="),
        gl::LogicalEntity("atomic", std::vector<std::string>(1, ""), "(=[u_1,u_2])", 2)));
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const gl::LogicalEntity* in3 = ea.definitions.compiledEntity(span("in3"));
    ASSERT_TRUE(in3 != nullptr && in3->category == "atomic");
    const gl::StrSpan sum[] = { x, y, span("(in3[pi_lev_2_15,pi_lev_2_16,u_10,u_4])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(sum, 3, ea.definitions, condition));
    const gl::StrSpan equality[] = { x, y, span("(=[pi_lev_2_15,pi_lev_2_16])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(equality, 3, ea.definitions, condition));
    // Two open positions with different names, not two different names: one
    // name at two of three open positions (P[x,y,x]) or at both of two does
    // not qualify.
    const gl::StrSpan xyx[] = { x, y, span("(bezEq[u_1,u_4,u_5,pi_lev_2_15,u_9,pi_lev_2_16,u_11,pi_lev_2_15])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(xyx, 3, ea.definitions, condition));
    const gl::StrSpan xx[] = { x, y, span("(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_15])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(xx, 3, ea.definitions, condition));
    const gl::StrSpan oneOpen[] = { x, y, span("(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,u_12])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(oneOpen, 3, ea.definitions, condition));
    const gl::StrSpan threeOpen[] = { x, y, span("(bezEq[u_1,u_4,u_5,pi_lev_2_17,u_9,pi_lev_2_15,u_11,pi_lev_2_16])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(threeOpen, 3, ea.definitions, condition));
    const gl::StrSpan twoConditions[] = { x, span("(in3[u_9,pi_lev_2_15,pi_lev_2_16,u_5])"),
        span("(bezEq[u_1,u_4,u_5,u_10,u_9,pi_lev_2_15,u_11,pi_lev_2_16])") };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(twoConditions, 3, ea.definitions, condition));
    const gl::StrSpan typesAnother[] = { x, span("(in[u_9,u_1])"), linSol[2] };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(typesAnother, 3, ea.definitions, condition));
    const gl::StrSpan typesOneTwice[] = { x, x, linSol[2] };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(typesOneTwice, 3, ea.definitions, condition));
    const gl::StrSpan fourPremises[] = { x, y, span("(in[u_9,u_1])"), linSol[2] };
    ASSERT_FALSE(gl::AdmissionMemory::singleTwoOpenFlatPremise(fourPremises, 4, ea.definitions, condition));
}

// A root goal "there are x, y in N with bezEq(c; a, x, b, y)" installs its
// family through Case B and files the double-marker demand of its one
// two-witness condition at its scope; the same goal marked as a non-root
// instruction installs the one-level rule only and files no key
// (D-725).
TEST(double_marker, two_open_root_goal_files_its_flat_premise_key) {
    for (const bool root : { true, false }) {
        gl::tests::ProverFixture analyzer("FTA");
        std::string text = "!(>[12](in[12,1])(>[13](in[13,1])!(bezEq[1,4,5,10,9,12,11,13])))";
        analyzer.structuralCompiler.precompileStructuralOperators(text);
        const std::string name = coreName(text);
        const gl::LogicalEntity* entity = analyzer.definitions.compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(entity != nullptr);
        ASSERT_TRUE(entity->category == "existence");
        const std::string goal = gl::DefinitionExpansion::removeUPrefixFromArguments(entity->signature);
        gl::Memory memory;
        InstructionFixture f;
        analyzer.integrationBuilder.prepareIntegrationCore(gl::StrSpan(entity->signature), f.wi, memory,
            gl::StrSpan(goal));
        f.wi.setGoal(gl::StrSpan(goal));
        if (!root) {
            std::string other = goal;
            other.replace(other.rfind(','), std::string::npos, ",marker])");
            f.wi.setMarkedGoal(gl::StrSpan(other));
            f.wi.setGoal(gl::StrSpan(other));
        }
        analyzer.integrationProcessor.prepareIntegrationCore2(f.wi, nullptr, 0, memory,
            gl::StrSpan("main", 4), gl::StrSpan());

        const std::set<std::string> keys = doubleKeys(memory);
        if (!root) {
            ASSERT_TRUE(keys.empty());
            continue;
        }
        ASSERT_EQ(keys.size(), static_cast<std::size_t>(1));
        const std::string key = *keys.begin();
        ASSERT_TRUE(key.rfind("(bezEq[", 0) == 0);
        ASSERT_TRUE(key.size() >= 7 && key.compare(key.size() - 7, 7, "])@main") == 0);
        const std::size_t first = key.find("marker1");
        const std::size_t second = key.find("marker2");
        ASSERT_TRUE(first != std::string::npos && second != std::string::npos && first < second);
        ASSERT_TRUE(key.find("pi_") == std::string::npos);
        // Every argument other than the two markers is a fixed u_ argument.
        int fixedArgs = 0;
        for (std::size_t at = key.find("u_"); at != std::string::npos; at = key.find("u_", at + 2)) ++fixedArgs;
        ASSERT_EQ(fixedArgs, 6);
    }
}

// A root goal whose one two-witness condition is atomic ("there are x, y in N
// with x + y = c") installs its family through Case B and files no
// double-marker demand: only a compiled non-atomic condition qualifies
// (D-725).
TEST(double_marker, atomic_two_open_root_goal_files_no_key) {
    gl::tests::ProverFixture analyzer("FTA");
    std::string text = "!(>[12](in[12,1])(>[13](in[13,1])!(in3[12,13,10,4])))";
    analyzer.structuralCompiler.precompileStructuralOperators(text);
    const std::string name = coreName(text);
    const gl::LogicalEntity* entity = analyzer.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(entity != nullptr);
    ASSERT_TRUE(entity->category == "existence");
    const std::string goal = gl::DefinitionExpansion::removeUPrefixFromArguments(entity->signature);
    gl::Memory memory;
    InstructionFixture f;
    analyzer.integrationBuilder.prepareIntegrationCore(gl::StrSpan(entity->signature), f.wi, memory,
        gl::StrSpan(goal));
    f.wi.setGoal(gl::StrSpan(goal));
    analyzer.integrationProcessor.prepareIntegrationCore2(f.wi, nullptr, 0, memory,
        gl::StrSpan("main", 4), gl::StrSpan());
    ASSERT_TRUE(doubleKeys(memory).empty());
}
