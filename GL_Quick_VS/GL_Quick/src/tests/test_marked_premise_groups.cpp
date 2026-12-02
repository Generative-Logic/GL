/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the marked premise keys
///        (D-740): the trigger test, the rule binding,
///        the existence variants and the group cover, the group text, the
///        match against a defined-witness demand-built rule, the shared head
///        chain walk, the per-burst filing, route 6 and the per-burst recheck.
///
/// @details
/// The Peano and FTA fixtures supply the compiled definitions. A synthetic
/// existence `witnessPair[N,+,a]` (exists w: w <= a and a <= w) with a
/// one-level compact and a flat compact is added to the fixture's compiled
/// definitions where a test needs variants.

#include "../logical_block/marked_premise_groups.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace {

gl::StrSpan sp(const char* text) {
    return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
}

/// Clears the process-wide demand-built registry on entry and exit.
struct GroupsRegistryGuard {
    GroupsRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    ~GroupsRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
};

/// Adds `witnessPair[u_1,u_2,u_3]` = exists w: preorder(u_1,u_2,w,u_3) and
/// preorder(u_1,u_2,u_3,w), with a one-level compact (both elements) and a
/// flat compact (the first element and the typing of w).
void addWitnessPair(gl::tests::ProverFixture& ea) {
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    gl::LogicalEntity existence;
    existence.category = "existence";
    existence.signature = "(witnessPair[u_1,u_2,u_3])";
    existence.arity = 3;
    existence.elements = { "(preorder[u_1,u_2,1,u_3])", "(preorder[u_1,u_2,u_3,1])" };
    existence.integrationImplications = {
        { "(implication9901[u_1,u_2,u_3])", gl::IntegrationRuleKind::OneLevel, -1 },
        { "(implication9902[u_3,u_1,u_2])", gl::IntegrationRuleKind::Flat, -1 } };
    compiled["witnessPair"] = existence;
    gl::LogicalEntity oneLevel;
    oneLevel.category = "implication";
    oneLevel.signature = "(implication9901[u_1,u_2,u_3])";
    oneLevel.arity = 3;
    oneLevel.elements = { "(preorder[u_1,u_2,1,u_3])", "(preorder[u_1,u_2,u_3,1])", "(witnessPair[u_1,u_2,u_3])" };
    compiled["implication9901"] = oneLevel;
    gl::LogicalEntity flat;
    flat.category = "implication";
    flat.signature = "(implication9902[u_1,u_2,u_3])";
    flat.arity = 3;
    flat.elements = { "(preorder[u_2,u_3,2,u_1])", "(in[2,u_2])", "(witnessPair[u_2,u_3,u_1])" };
    compiled["implication9902"] = flat;
}

/// The texts of @p variants' atoms, one string per variant, `;`-joined.
std::vector<std::string> variantTexts(const gl::MarkedVariant* variants, int32_t n) {
    std::vector<std::string> out;
    for (int32_t v = 0; v < n; ++v) {
        std::string text;
        for (int32_t a = 0; a < variants[v].atomN; ++a)
            text += (a > 0 ? ";" : "") + variants[v].atoms[a].toStdString();
        out.push_back(text);
    }
    return out;
}

/// A group that owns its texts, trigger `(t[marker])`; not copyable, so its
/// view never outlives the texts.
struct OwnedGroup {
    std::vector<std::string> marked;
    std::vector<std::string> other;
    gl::MarkedGroupView view;
    OwnedGroup(std::vector<std::string> m, std::vector<std::string> o) : marked(std::move(m)), other(std::move(o)) {
        view.trigger = sp("(t[marker])");
        for (const std::string& text : marked) view.marked[view.markedN++] = gl::StrSpan(text);
        for (const std::string& text : other) view.other[view.otherN++] = gl::StrSpan(text);
    }
    OwnedGroup(const OwnedGroup&) = delete;
    OwnedGroup& operator=(const OwnedGroup&) = delete;
};

/// Makes @p text known at main in @p mb.
void know(gl::Memory& mb, const std::string& text) {
    const gl::NameId id = mb.nameMap.encode(text);
    const int level = 0;
    mb.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
    mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, &level, 1);
}

/// Files a group text at main in @p mb.
int64_t fileGroup(gl::Memory& mb, const std::string& text) {
    const int64_t entry = gl::packInt32Pair(mb.lbStateInterner.encode(text),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    mb.lbMemory.markedPremiseGroups.mint(entry);
    return entry;
}

/// Installs @p impl into @p ea's body as a rule chain.
void installRule(gl::tests::ProverFixture& ea, const std::string& impl) {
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

/// The group texts of @p mb, in filing order.
std::vector<std::string> groupTexts(gl::Memory& mb) {
    std::vector<std::string> out;
    for (int32_t id = 1; id <= mb.lbMemory.markedPremiseGroups.count(); ++id) {
        const int64_t entry = mb.lbMemory.markedPremiseGroups.keyAt(id);
        out.push_back(mb.lbStateInterner.decodeView(static_cast<int32_t>(static_cast<uint64_t>(entry) >> 32))
            .toStdString());
    }
    return out;
}

}

TEST(marked_premise_groups, marker_position_counts_exactly_one_marker) {
    ASSERT_EQ(gl::MarkedPremiseGroups::markerPosition(sp("(gcd[1,4,5,9,10,marker])")), 5);
    ASSERT_EQ(gl::MarkedPremiseGroups::markerPosition(sp("!(in3[marker,2,3,4])")), 0);
    ASSERT_EQ(gl::MarkedPremiseGroups::markerPosition(sp("(in3[1,2,3,4])")), -1);
    ASSERT_EQ(gl::MarkedPremiseGroups::markerPosition(sp("(in3[marker,marker,3,4])")), -1);
}

TEST(marked_premise_groups, a_trigger_has_its_marker_at_a_uniquely_definable_position) {
    gl::tests::ProverFixture ea("Peano");
    // Peano's in3 lists its result (the third argument) as uniquely definable.
    ASSERT_TRUE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("(in3[u_1,u_2,marker,u_4])")));
    ASSERT_TRUE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("(in3[a,b,marker,4])")));
    // An input, a negated key, two markers, an unconfigured predicate: no trigger.
    ASSERT_FALSE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("(in3[marker,u_2,u_3,u_4])")));
    ASSERT_FALSE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("!(in3[u_1,u_2,marker,u_4])")));
    ASSERT_FALSE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("(in3[u_1,marker,marker,u_4])")));
    ASSERT_FALSE(gl::MarkedPremiseGroups::markerAtUniquelyDefinable(ea.definitions, sp("(noSuchCore[u_1,marker])")));
}

TEST(marked_premise_groups, variants_instantiate_one_level_and_flat_compacts) {
    gl::tests::ProverFixture ea("Peano");
    addWitnessPair(ea);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    gl::MarkedVariant variants[gl::kMarkedVariantCap];
    const int32_t n = gl::MarkedPremiseGroups::markedVariants(ea.definitions, sp("(witnessPair[1,4,a])"), strings,
        variants, gl::kMarkedVariantCap);
    ASSERT_EQ(n, 2);
    const std::vector<std::string> texts = variantTexts(variants, n);
    ASSERT_EQ(texts[0], std::string("(preorder[1,4,marker,a]);(preorder[1,4,a,marker])"));
    ASSERT_TRUE(variants[0].kind == gl::IntegrationRuleKind::OneLevel);
    ASSERT_EQ(texts[1], std::string("(preorder[1,4,marker,a]);(in[marker,1])"));
    ASSERT_TRUE(variants[1].kind == gl::IntegrationRuleKind::Flat);
    // No compiled existence: no variant.
    ASSERT_EQ(gl::MarkedPremiseGroups::markedVariants(ea.definitions, sp("(in3[1,2,3,4])"), strings, variants,
        gl::kMarkedVariantCap), 0);
    ASSERT_EQ(gl::MarkedPremiseGroups::markedVariants(ea.definitions, sp("!(witnessPair[1,4,a])"), strings,
        variants, gl::kMarkedVariantCap), 0);
}

TEST(marked_premise_groups, atom_sets_compare_as_multisets) {
    const gl::StrSpan a[3] = { sp("(p[1])"), sp("(q[2])"), sp("(p[1])") };
    const gl::StrSpan b[3] = { sp("(q[2])"), sp("(p[1])"), sp("(p[1])") };
    const gl::StrSpan c[3] = { sp("(q[2])"), sp("(q[2])"), sp("(p[1])") };
    ASSERT_TRUE(gl::MarkedPremiseGroups::sameAtomSet(a, 3, b, 3));
    ASSERT_FALSE(gl::MarkedPremiseGroups::sameAtomSet(a, 3, c, 3));
    ASSERT_FALSE(gl::MarkedPremiseGroups::sameAtomSet(a, 3, b, 2));
}

TEST(marked_premise_groups, an_existence_covers_a_group_through_its_own_witness) {
    gl::tests::ProverFixture ea("Peano");
    addWitnessPair(ea);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    const OwnedGroup flat({ "(in[marker,1])", "(preorder[1,4,marker,a])" }, {});
    const OwnedGroup oneLevel({ "(preorder[1,4,a,marker])", "(preorder[1,4,marker,a])" }, {});
    // Either variant covers; the slot's constituent is a one-level element.
    ASSERT_TRUE(gl::MarkedPremiseGroups::coversGroup(ea.definitions, sp("(witnessPair[1,4,a])"),
        sp("(preorder[1,4,a,marker])"), flat.view, strings));
    ASSERT_TRUE(gl::MarkedPremiseGroups::coversGroup(ea.definitions, sp("(witnessPair[1,4,a])"),
        sp("(preorder[1,4,marker,a])"), oneLevel.view, strings));
    // A constituent of no one-level element, a group with a premise missing or
    // another argument: no cover.
    ASSERT_FALSE(gl::MarkedPremiseGroups::coversGroup(ea.definitions, sp("(witnessPair[1,4,a])"),
        sp("(in[marker,1])"), flat.view, strings));
    ASSERT_FALSE(gl::MarkedPremiseGroups::coversGroup(ea.definitions, sp("(witnessPair[1,4,a])"),
        sp("(preorder[1,4,a,marker])"), OwnedGroup({ "(preorder[1,4,marker,a])" }, {}).view, strings));
    ASSERT_FALSE(gl::MarkedPremiseGroups::coversGroup(ea.definitions, sp("(witnessPair[1,4,b])"),
        sp("(preorder[1,4,b,marker])"), oneLevel.view, strings));
}

TEST(marked_premise_groups, a_group_text_round_trips) {
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    const gl::StrSpan marked[2] = { sp("(preorder[1,5,marker,9])"), sp("(bez1[1,4,5,marker,9,10])") };
    const gl::StrSpan other[1] = { sp("(preorder[1,4,6,9])") };
    const gl::ScratchString text = gl::MarkedPremiseGroups::groupText(strings, sp("(gcd[1,4,5,9,10,marker])"),
        marked, 2, other, 1);
    ASSERT_EQ(gl::StrSpan(text).toStdString(), std::string(
        "(gcd[1,4,5,9,10,marker])|(preorder[1,5,marker,9]);(bez1[1,4,5,marker,9,10])|(preorder[1,4,6,9])"));
    gl::MarkedGroupView view;
    gl::MarkedPremiseGroups::parseGroupText(gl::StrSpan(text), view);
    ASSERT_EQ(view.trigger.toStdString(), std::string("(gcd[1,4,5,9,10,marker])"));
    ASSERT_EQ(view.markedN, 2);
    ASSERT_EQ(view.marked[1].toStdString(), std::string("(bez1[1,4,5,marker,9,10])"));
    ASSERT_EQ(view.otherN, 1);
    ASSERT_EQ(view.other[0].toStdString(), std::string("(preorder[1,4,6,9])"));
    // No other premise.
    const gl::ScratchString bare = gl::MarkedPremiseGroups::groupText(strings, sp("(t[marker])"), marked, 1, other, 0);
    gl::MarkedPremiseGroups::parseGroupText(gl::StrSpan(bare), view);
    ASSERT_EQ(view.markedN, 1);
    ASSERT_EQ(view.otherN, 0);
}

TEST(marked_premise_groups, a_rule_binds_to_the_key_and_splits_its_premises) {
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    const gl::StrSpan anchors[8] = { sp("1"), sp("2"), sp("3"), sp("4"), sp("5"), sp("6"), sp("7"), sp("8") };
    // Rung 1.9: 1 <= a, c | a, c | b, bez1(c;a,b) => gcd(a,b) = c.
    const gl::StrSpan rule[6] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(preorder[1,4,6,9])"),
        sp("(preorder[1,5,10,9])"), sp("(preorder[1,5,10,11])"), sp("(bez1[1,4,5,10,9,11])"),
        sp("(gcd[1,4,5,9,11,10])") };
    gl::MarkedGroupView group;
    ASSERT_TRUE(gl::MarkedPremiseGroups::bindRule(rule, 6, sp("(gcd[u_1,u_4,u_5,u_9,u_10,marker])"), anchors, 8,
        strings, group));
    ASSERT_EQ(group.trigger.toStdString(), std::string("(gcd[1,4,5,9,10,marker])"));
    ASSERT_EQ(group.markedN, 3);
    ASSERT_EQ(group.marked[0].toStdString(), std::string("(preorder[1,5,marker,9])"));
    ASSERT_EQ(group.marked[1].toStdString(), std::string("(preorder[1,5,marker,10])"));
    ASSERT_EQ(group.marked[2].toStdString(), std::string("(bez1[1,4,5,marker,9,10])"));
    ASSERT_EQ(group.otherN, 1);
    ASSERT_EQ(group.other[0].toStdString(), std::string("(preorder[1,4,6,9])"));
    // A premise variable no binding fixes: no group.
    const gl::StrSpan loose[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in3[9,12,10,5])"),
        sp("(gcd[1,4,5,9,11,10])") };
    ASSERT_FALSE(gl::MarkedPremiseGroups::bindRule(loose, 3, sp("(gcd[u_1,u_4,u_5,u_9,u_10,marker])"), anchors, 8,
        strings, group));
    // No premise names the value: no group.
    const gl::StrSpan unmarked[3] = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(preorder[1,4,6,9])"),
        sp("(gcd[1,4,5,9,11,10])") };
    ASSERT_FALSE(gl::MarkedPremiseGroups::bindRule(unmarked, 3, sp("(gcd[u_1,u_4,u_5,u_9,u_10,marker])"), anchors,
        8, strings, group));
    // A fixed head argument that differs from the key's: no group.
    const gl::StrSpan fixed[2] = { sp("(preorder[u_1,u_5,10,u_9])"), sp("(gcd[u_1,u_4,u_5,u_7,u_10,10])") };
    ASSERT_FALSE(gl::MarkedPremiseGroups::bindRule(fixed, 2, sp("(gcd[u_1,u_4,u_5,u_9,u_10,marker])"), anchors, 8,
        strings, group));
}

TEST(marked_premise_groups, a_group_matches_a_defined_witness_rule_head) {
    gl::tests::ProverFixture ea("Peano");
    const GroupsRegistryGuard guard;
    addWitnessPair(ea);
    const gl::StrSpan anchors[6] = { sp("1"), sp("2"), sp("3"), sp("4"), sp("5"), sp("6") };
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9](in[9,1])(witnessPair[1,4,9])))";
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors, 6, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::DefinedWitness);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    // The flat variant's premises, in another order.
    ASSERT_TRUE(gl::MarkedPremiseGroups::matchDemandBuiltGroup(parsed, ea.definitions,
        OwnedGroup({ "(in[marker,1])", "(preorder[1,4,marker,a])" }, {}).view, strings, values));
    int32_t nine = -1;
    for (int32_t b = 0; b < parsed.boundCount; ++b)
        if (gl::equalSpans(parsed.sliceSpan(parsed.bound[b]), sp("9"))) nine = b;
    ASSERT_TRUE(nine >= 0);
    ASSERT_EQ(values[nine].toStdString(), std::string("a"));
    // An anchor slot with another value, a premise too many, a premise with
    // the marker elsewhere: no match.
    ASSERT_FALSE(gl::MarkedPremiseGroups::matchDemandBuiltGroup(parsed, ea.definitions,
        OwnedGroup({ "(in[marker,1])", "(preorder[1,5,marker,a])" }, {}).view, strings, values));
    ASSERT_FALSE(gl::MarkedPremiseGroups::matchDemandBuiltGroup(parsed, ea.definitions,
        OwnedGroup({ "(in[marker,1])", "(preorder[1,4,marker,a])", "(preorder[1,4,a,marker])" }, {}).view, strings, values));
    ASSERT_FALSE(gl::MarkedPremiseGroups::matchDemandBuiltGroup(parsed, ea.definitions,
        OwnedGroup({ "(in[marker,1])", "(preorder[1,4,a,marker])" }, {}).view, strings, values));
}

TEST(marked_premise_groups, the_head_chain_walk_visits_visible_chains_of_the_head) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    installRule(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[10,9,11,5])"
        "(in3[9,10,11,5])))");
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
    gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(strings);
    std::vector<std::string> heads;
    ea.integrationProcessor.forEachVisibleHeadChain(ea.body, sp("in3"), gl::NameMap::MAIN_ID, strings, gen,
        [&](const gl::StrSpan* elements, int32_t count) { heads.push_back(elements[count - 1].toStdString()); });
    ASSERT_EQ(heads.size(), std::size_t(1));
    ASSERT_EQ(heads[0], std::string("(in3[9,10,11,5])"));
    // Another head predicate: nothing.
    heads.clear();
    ea.integrationProcessor.forEachVisibleHeadChain(ea.body, sp("in2"), gl::NameMap::MAIN_ID, strings, gen,
        [&](const gl::StrSpan* elements, int32_t count) { heads.push_back(elements[count - 1].toStdString()); });
    ASSERT_TRUE(heads.empty());
}

TEST(marked_premise_groups, a_trigger_key_files_the_group_of_each_rule_once) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.allow_multiplication = false;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    installRule(ea, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[10,9,11,5])"
        "(in3[9,10,11,5])))");
    const int64_t trigger = gl::packInt32Pair(mb.templateInterner.encode("(in3[u_9,u_10,marker,u_5])"),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    mb.overallHashMemory.admissionMapIntegration.inner().assignRun(trigger, nullptr, nullptr, 0);
    // An input marker is no trigger.
    const int64_t input = gl::packInt32Pair(mb.templateInterner.encode("(in3[marker,u_10,u_11,u_5])"),
        static_cast<int32_t>(gl::NameMap::MAIN_ID));
    mb.overallHashMemory.admissionMapIntegration.inner().assignRun(input, nullptr, nullptr, 0);
    ea.admissionMemory.fileMarkedPremiseGroups(mb);
    std::vector<std::string> texts = groupTexts(mb);
    ASSERT_EQ(texts.size(), std::size_t(1));
    ASSERT_EQ(texts[0], std::string("(in3[9,10,marker,5])|(in3[10,9,marker,5])|"));
    // The next burst files nothing new.
    ea.admissionMemory.fileMarkedPremiseGroups(mb);
    ASSERT_EQ(groupTexts(mb).size(), std::size_t(1));
}

TEST(marked_premise_groups, route_six_admits_when_the_other_premises_are_known) {
    gl::tests::ProverFixture ea("Peano");
    addWitnessPair(ea);
    gl::Memory& mb = ea.body;
    fileGroup(mb, "(t[marker])|(in[marker,1]);(preorder[1,4,marker,a])|(in[a,1])");
    const OwnedGroup group({ "(in[marker,1])", "(preorder[1,4,marker,a])" }, { "(in[a,1])" });
    // The other premise unknown: no admission.
    ASSERT_FALSE(ea.admissionMemory.markedGroupOthersKnown(mb, group.view, gl::NameMap::MAIN_ID));
    ASSERT_FALSE(ea.admissionMemory.markedGroupAdmits(mb, sp("(witnessPair[1,4,a])"), sp("(preorder[1,4,a,marker])"),
        sp("main")));
    know(mb, "(in[a,1])");
    ASSERT_TRUE(ea.admissionMemory.markedGroupOthersKnown(mb, group.view, gl::NameMap::MAIN_ID));
    ASSERT_TRUE(ea.admissionMemory.markedGroupAdmits(mb, sp("(witnessPair[1,4,a])"), sp("(preorder[1,4,a,marker])"),
        sp("main")));
    // Another instance, or a constituent below the existence's own witness:
    // no admission.
    ASSERT_FALSE(ea.admissionMemory.markedGroupAdmits(mb, sp("(witnessPair[1,4,b])"), sp("(preorder[1,4,b,marker])"),
        sp("main")));
    ASSERT_FALSE(ea.admissionMemory.markedGroupAdmits(mb, sp("(witnessPair[1,4,a])"), sp("(in[marker,1])"),
        sp("main")));
}

TEST(marked_premise_groups, the_recheck_builds_a_covering_rule_once_the_others_are_known) {
    gl::tests::ProverFixture ea("Peano");
    const GroupsRegistryGuard guard;
    addWitnessPair(ea);
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9](in[9,1])(witnessPair[1,4,9])))";
    const std::string carrier = "(implication9[])";
    know(mb, "(in[a,1])");
    know(mb, carrier);
    know(mb, "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), gl::StrSpan(carrier)));
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    const int64_t waiting = fileGroup(mb, "(t[marker])|(in[marker,1]);(preorder[1,4,marker,a])|(q[a])");
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // The other premise unknown: nothing built, nothing woken.
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    ASSERT_FALSE(mb.lbMemory.markedPremiseGroupsWoken.contains(waiting));
    know(mb, "(q[a])");
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(witnessPair[1,4,a])") != 0);
    ASSERT_TRUE(mb.lbMemory.markedPremiseGroupsWoken.contains(waiting));
    // The next burst offers again; the known instance builds nothing.
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
}

TEST(marked_premise_groups, a_rule_received_after_the_wake_is_built_in_a_later_burst) {
    gl::tests::ProverFixture ea("Peano");
    const GroupsRegistryGuard guard;
    addWitnessPair(ea);
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9](in[9,1])(witnessPair[1,4,9])))";
    const std::string carrier = "(implication9[])";
    know(mb, "(in[a,1])");
    know(mb, carrier);
    know(mb, "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    know(mb, "(q[a])");
    const int64_t group = fileGroup(mb, "(t[marker])|(in[marker,1]);(preorder[1,4,marker,a])|(q[a])");
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // No rule registered yet: the parks are woken, nothing is built.
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_TRUE(mb.lbMemory.markedPremiseGroupsWoken.contains(group));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // Registered, but the block does not hold it yet: nothing is built.
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), gl::StrSpan(carrier)));
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // Held: the next burst builds it, although the group was woken before.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.recheckMarkedPremiseGroups(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(witnessPair[1,4,a])") != 0);
}
