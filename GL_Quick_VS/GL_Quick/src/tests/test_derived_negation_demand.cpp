/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// Unit tests for the rule that a derived negated statement asks for nothing
// (D-1111): a rule with a negated head that
// the statement door installs while it disintegrates a negated statement
// deposited with a status other than 0 (and other than 3, a mailed arrival)
// files no admission demand; the carrier record keeps the property
// (`RuleInstallKind::LocalNoDemand`), and the canonical gate and the class
// hook's re-form repeat the decision.
#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "canonical_test_helpers.hpp"

#include "../prover.hpp"

#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief The derived negated statement of the tests: the negation of the
    ///        existence `zzneg[P,Q,R,S]` (a w with `zzval[P,Q,R,w]` and
    ///        `in[w,S]`).
    const char* const kNegatedDeposit = "!(zzneg[P,Q,R,S])";

    /// @brief The FTA fixture with the compound operator `zzval` (output at
    ///        slot 3, uniquely definable) and the existence `zzneg` of a w
    ///        with `zzval[u_1,u_2,u_3,w]` and `in[w,u_4]`, its two existence
    ///        implications compiled: the body direction
    ///        `zzval[..,w] -> !in[w,..]` is the rule a negated `zzneg`
    ///        installs (the typing direction is skipped, D-382), and its
    ///        premise has only its uniquely definable output open, so its
    ///        install files the demand `(zzval[P,Q,R,marker])` and prepares
    ///        its integration.
    void addNegatedExistence(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::addCompoundOperator(ea.definitions, "zzval");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["zzneg"] =
            gl::LogicalEntity("existence", { "(zzval[u_1,u_2,u_3,1])", "(in[1,u_4])" },
                "(zzneg[u_1,u_2,u_3,u_4])", 4);
        ea.existenceRuleCompiler.compileExistenceImplications("zzneg");
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.body.level = 1;
        ASSERT_EQ(ea.body.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    }

    /// @brief The body-direction compact of `zzneg` instantiated at
    ///        @p args (the existence's tokens `u_1`..`u_4` in order).
    std::string bodyCompact(gl::tests::ProverFixture& ea, const std::vector<std::string>& args) {
        const gl::LogicalEntity* le = ea.definitions.compiledEntity(sp("zzneg"));
        ASSERT_TRUE(le != nullptr);
        ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
        std::map<std::string, std::string> subst;
        for (std::size_t i = 0; i < args.size(); ++i) subst["u_" + std::to_string(i + 1)] = args[i];
        std::string body;
        int bodyN = 0;
        ea.definitions.syncStaticImage();
        for (const std::string& tmpl : le->implications) {
            if (ea.existenceRuleCompiler.isTypingDirectionCompact(gl::StrSpan(tmpl))) continue;
            body = ce::replaceKeysInString(tmpl, subst);
            ++bodyN;
        }
        ASSERT_EQ(bodyN, 1);
        return body;
    }

    /// @brief Whether the algebra admission key @p marked is filed at `main`.
    bool algebraDemandAtMain(gl::Memory& m, const std::string& marked) {
        int64_t key = 0;
        return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(marked),
                   sp("main"), key)
            && m.overallHashMemory.admissionMap.lookup(key) != 0;
    }

    /// @brief Whether the integration of @p marked was prepared at `main`.
    bool preparedAtMain(gl::Memory& m, const std::string& marked) {
        int64_t key = 0;
        return gl::lookupTemplateKey(m.templateInterner, m.nameMap, gl::StrSpan(marked),
                   sp("main"), key)
            && m.integrationPreparedMarker.lookup(key) != 0;
    }

    /// @brief The install kinds the carrier @p carrier holds at `main`, in
    ///        record order; empty when it holds none.
    std::vector<gl::RuleInstallKind> carrierRecordKinds(gl::Memory& m, const std::string& carrier) {
        std::vector<gl::RuleInstallKind> kinds;
        const gl::NameId oid = m.nameMap.lookup(gl::StrSpan(carrier));
        if (oid == 0) return kinds;
        const int32_t id = m.compactExpansions.lookup(gl::packStatementKey(oid, gl::NameMap::MAIN_ID));
        if (id == 0) return kinds;
        for (int32_t j = 0; j < m.compactExpansions.runLen(id); ++j)
            kinds.push_back(m.compactExpansions.recordAt(id, j).kind);
        return kinds;
    }

    /// @brief Deposit @p expression through the statement door at `main`.
    void deposit(gl::tests::ProverFixture& ea, const char* expression, int status) {
        const int lv[1] = { 0 };
        const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(sp(expression), ea.body, 0, status, lv, 1, origin,
            -1, -1, sp("main"), false);
    }

    /// @brief Form the class {P, A} at `main` (canonical `A`, the lex-min
    ///        member) and seed the canonical views.
    void formClassPA(gl::Memory& m) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames({ "P", "A" }, m.nameMap);
        m.assignClassesById(gl::NameMap::MAIN_ID, { cls });
        seedFixtureCanonicalClasses(m);
    }

} // namespace

// (d) The head test reads the innermost head of a rule, through every
// premise layer.
TEST(derived_negation, head_test_reads_the_innermost_head) {
    ASSERT_TRUE(gl::CompactRuleProcessor::implicationHeadIsNegated(
        sp("(>[1](zzval[u_P,u_Q,u_R,1])!(in[1,u_S]))")));
    ASSERT_FALSE(gl::CompactRuleProcessor::implicationHeadIsNegated(
        sp("(>[1](zzval[u_P,u_Q,u_R,1])(in[1,u_S]))")));
    // A negated premise is no negated head.
    ASSERT_FALSE(gl::CompactRuleProcessor::implicationHeadIsNegated(
        sp("(>[1]!(zzval[u_P,u_Q,u_R,1])(in[1,u_S]))")));
    // Two premise layers, the second with an empty binder.
    ASSERT_TRUE(gl::CompactRuleProcessor::implicationHeadIsNegated(
        sp("(>[1](in[1,u_2])(>[](in[u_2,3])!(in[1,3])))")));
    ASSERT_FALSE(gl::CompactRuleProcessor::implicationHeadIsNegated(
        sp("(>[1](in[1,u_2])(>[](in[u_2,3])(in[1,3])))")));
}

// The door's test: a negated deposit with a status other than 0 (a seed) and
// 3 (a mailed arrival) is a derived negation.
TEST(derived_negation, door_test_is_a_derived_negated_deposit) {
    for (const int status : { 1, 5 }) {
        ASSERT_TRUE(gl::CompactRuleProcessor::depositIsDerivedNegation(status, sp(kNegatedDeposit)));
        ASSERT_FALSE(gl::CompactRuleProcessor::depositIsDerivedNegation(status, sp("(zzneg[P,Q,R,S])")));
    }
    for (const int status : { 0, 3 }) {
        ASSERT_FALSE(gl::CompactRuleProcessor::depositIsDerivedNegation(status, sp(kNegatedDeposit)));
        ASSERT_FALSE(gl::CompactRuleProcessor::depositIsDerivedNegation(status, sp("(zzneg[P,Q,R,S])")));
    }
}

// `LocalNoDemand` is a local kind for every reader: local pools, multiplied
// copies, no integration route, no strong-step copy; its record round-trips,
// and `carrierKinds` reports it as a statement record with the property.
TEST(derived_negation, local_no_demand_kind_reads_as_local) {
    const gl::RuleInstallKind kind = gl::RuleInstallKind::LocalNoDemand;
    ASSERT_TRUE(gl::installKindIsLocal(kind));
    ASSERT_FALSE(gl::isIntegrationInstallKind(kind));
    ASSERT_FALSE(gl::isStrongCopyInstallKind(kind));
    gl::CompactExpansionRec rec;
    rec.implTextId = 7;
    rec.scopeId = 3;
    rec.kind = kind;
    const std::vector<char> bytes = gl::Codec<gl::CompactExpansionRec>::serialize(rec);
    ASSERT_TRUE(gl::Codec<gl::CompactExpansionRec>::deserialize(bytes.data(),
        static_cast<int32_t>(bytes.size())) == rec);

    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode(sp("main")), gl::NameMap::MAIN_ID);
    const std::string rule = "(>[1](in[1,a])!(in[1,b]))";
    gl::tests::CompactRuleProcessorFixture::appendCompactExpansion(m, sp("(implication1[a,b])"), sp("main"),
        gl::StrSpan(rule), sp("main"), gl::RuleInstallKind::LocalNoDemand);
    gl::tests::CompactRuleProcessorFixture::appendCompactExpansion(m, sp("(implication2[a,b])"), sp("main"),
        gl::StrSpan(rule), sp("main"), gl::RuleInstallKind::Local);
    const gl::CompactRuleProcessor::CarrierKinds noDemand =
        gl::CompactRuleProcessor::carrierKinds(m, sp("(implication1[a,b])"), sp("main"));
    ASSERT_TRUE(noDemand.statement && noDemand.localNoDemand && !noDemand.integration);
    const gl::CompactRuleProcessor::CarrierKinds local =
        gl::CompactRuleProcessor::carrierKinds(m, sp("(implication2[a,b])"), sp("main"));
    ASSERT_TRUE(local.statement && !local.localNoDemand && !local.integration);
}

// (a), (b) A negated existence through the door: deposited with status 1 it
// installs the body-direction rule `zzval[P,Q,R,w] -> !in[w,S]`, files no
// admission key for its premise and prepares no integration of it, and the
// carrier record is `LocalNoDemand`; deposited with status 0 (a seed) the
// same install files the key and prepares the integration, record `Local`.
TEST(derived_negation, negated_existence_rule_asks_nothing_unless_seeded) {
    for (const int status : { 1, 0 }) {
        gl::tests::ProverFixture ea("FTA");
        addNegatedExistence(ea);
        gl::Memory& m = ea.body;
        const std::string compact = bodyCompact(ea, { "P", "Q", "R", "S" });
        const int32_t rulesBefore = m.overallHashMemory.originals.count();
        deposit(ea, kNegatedDeposit, status);
        // The rule is installed either way.
        ASSERT_TRUE(m.overallHashMemory.originals.count() > rulesBefore);
        ASSERT_TRUE(gl::lookupStatementFlags(m.intKnownStatements, m.nameMap, gl::StrSpan(compact), sp("main"))
            != nullptr);
        const std::vector<gl::RuleInstallKind> kinds = carrierRecordKinds(m, compact);
        ASSERT_EQ(static_cast<int>(kinds.size()), 1);
        const bool derived = status == 1;
        ASSERT_TRUE(kinds[0] == (derived ? gl::RuleInstallKind::LocalNoDemand : gl::RuleInstallKind::Local));
        ASSERT_EQ(algebraDemandAtMain(m, "(zzval[P,Q,R,marker])"), !derived);
        ASSERT_EQ(preparedAtMain(m, "(zzval[P,Q,R,marker])"), !derived);
    }
}

// (c) Only a negated head from a derived negated deposit asks for nothing:
// the install door with the same premise keeps the demand for a positive head
// from a derived negated deposit, for a negated head from a positive deposit,
// from a seed (status 0) and from a mailed arrival (status 3, record
// `External`).
TEST(derived_negation, other_installs_keep_the_demand) {
    const std::string negatedHead = "(>[1](zzval[u_P,u_Q,u_R,1])!(in[1,u_S]))";
    const std::string positiveHead = "(>[1](zzval[u_P,u_Q,u_R,1])(in[1,u_S]))";
    struct Case { const std::string* rule; const char* doorExpr; int status;
                  bool demand; gl::RuleInstallKind kind; };
    const Case cases[] = {
        { &negatedHead, kNegatedDeposit, 1, false, gl::RuleInstallKind::LocalNoDemand },
        { &positiveHead, kNegatedDeposit, 1, true, gl::RuleInstallKind::Local },
        { &negatedHead, "(zzpos[P,Q,R,S])", 1, true, gl::RuleInstallKind::Local },
        { &negatedHead, kNegatedDeposit, 0, true, gl::RuleInstallKind::Local },
        { &negatedHead, kNegatedDeposit, 3, true, gl::RuleInstallKind::External },
    };
    const std::string carrier = "(implication9[])";
    for (const Case& c : cases) {
        gl::tests::ProverFixture ea("FTA");
        addNegatedExistence(ea);
        gl::Memory& m = ea.body;
        const int lv[1] = { 0 };
        ea.compactRuleProcessor.installExpandedImplication(m, gl::StrSpan(*c.rule), sp("main"),
            gl::StrSpan(carrier), c.status, 0, lv, 1, sp(c.doorExpr), sp("main"));
        ASSERT_TRUE(m.ruleInterner.lookup(gl::StrSpan(*c.rule)) != 0);
        const std::vector<gl::RuleInstallKind> kinds = carrierRecordKinds(m, carrier);
        ASSERT_EQ(static_cast<int>(kinds.size()), 1);
        ASSERT_TRUE(kinds[0] == c.kind);
        ASSERT_EQ(algebraDemandAtMain(m, "(zzval[P,Q,R,marker])"), c.demand);
        ASSERT_EQ(preparedAtMain(m, "(zzval[P,Q,R,marker])"), c.demand);
    }
}

// The canonical gate at the door carries the decision: with the class {P, A}
// at main the compact K = zzneg's body compact at P is not canonical, so the
// door installs nothing for K and expands K* (at A) instead; from a derived
// negated deposit K*'s rule asks for nothing and its record is
// `LocalNoDemand`, from a seed it files the demand, record `Local`.
TEST(derived_negation, canonical_gate_carries_the_decision) {
    for (const int status : { 1, 0 }) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        addNegatedExistence(ea);
        gl::Memory& m = ea.body;
        formClassPA(m);
        const std::string compact = bodyCompact(ea, { "P", "Q", "R", "S" });
        const std::string canonical = bodyCompact(ea, { "A", "Q", "R", "S" });
        const std::string rule = "(>[1](zzval[u_P,u_Q,u_R,1])!(in[1,u_S]))";
        const int lv[1] = { 0 };
        ea.compactRuleProcessor.installExpandedImplication(m, gl::StrSpan(rule), sp("main"),
            gl::StrSpan(compact), status, 0, lv, 1, sp(kNegatedDeposit), sp("main"));
        ASSERT_FALSE(gl::tests::CompactRuleProcessorFixture::compactExpandedHere(m, gl::StrSpan(compact), sp("main")));
        const std::vector<gl::RuleInstallKind> kinds = carrierRecordKinds(m, canonical);
        ASSERT_EQ(static_cast<int>(kinds.size()), 1);
        const bool derived = status == 1;
        ASSERT_TRUE(kinds[0] == (derived ? gl::RuleInstallKind::LocalNoDemand : gl::RuleInstallKind::Local));
        ASSERT_EQ(algebraDemandAtMain(m, "(zzval[A,Q,R,marker])"), !derived);
        ASSERT_EQ(preparedAtMain(m, "(zzval[A,Q,R,marker])"), !derived);
        ASSERT_FALSE(algebraDemandAtMain(m, "(zzval[P,Q,R,marker])"));
    }
}

// (e) The class hook re-forms from the record: after the door installed the
// rule of K (zzneg's body compact at P), the class {P, A} makes K
// non-canonical; the hook removes K's rule and queues K, with the property
// when K's record is `LocalNoDemand`, and `installCanonicalCompacts` expands
// K* (at A): from a derived negated deposit without demand and with a
// `LocalNoDemand` record, from a seed with the demand and a `Local` record.
TEST(derived_negation, class_hook_reform_repeats_the_decision) {
    for (const int status : { 1, 0 }) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = false;
        addNegatedExistence(ea);
        gl::Memory& m = ea.body;
        const std::string compact = bodyCompact(ea, { "P", "Q", "R", "S" });
        const std::string canonical = bodyCompact(ea, { "A", "Q", "R", "S" });
        deposit(ea, kNegatedDeposit, status);
        const bool derived = status == 1;
        ASSERT_EQ(static_cast<int>(carrierRecordKinds(m, compact).size()), 1);
        const int64_t compactKey = gl::packStatementKey(m.nameMap.lookup(gl::StrSpan(compact)),
            gl::NameMap::MAIN_ID);

        formClassPA(m);
        auto& arena = gl::genScratchArenas().forSlot(0);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::RejectedValidityBuckets buckets(&arena, &dirty);
        gl::PagedVector<int64_t> compactKeys(&arena, &dirty);
        gl::ColdHashSet<gl::BytesKeyStore> visited(&arena, &dirty);
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> removed(&arena, &dirty);
        gl::TypedColdSet<int64_t> pending(&arena, &dirty), pendingNoDemand(&arena, &dirty);
        gl::TypedColdMap<int64_t, int64_t> pendingIntegration(&arena, &dirty);
        removed.resetToFresh();
        const auto cls = m.canonicalEquivalenceClassesMap.recordAt(
            m.canonicalEquivalenceClassesMap.lookup(gl::NameMap::MAIN_ID), 0);
        ASSERT_TRUE(ea.compactRuleProcessor.applyEquivalenceClassToCompactImplications(cls, m, sp("main"),
            buckets, compactKeys, visited, removed, pending, pendingNoDemand, pendingIntegration) > 0);
        ASSERT_TRUE(pending.contains(compactKey));
        ASSERT_EQ(pendingNoDemand.contains(compactKey), derived);
        gl::CompactRuleProcessor::finishCompactRemovals(m, removed, arena);
        ASSERT_EQ(m.compactExpansions.lookup(compactKey), 0);
        ea.compactRuleProcessor.installCanonicalCompacts(m, pending, pendingNoDemand, pendingIntegration);
        ASSERT_TRUE(pending.empty() && pendingNoDemand.empty());

        const std::vector<gl::RuleInstallKind> kinds = carrierRecordKinds(m, canonical);
        ASSERT_EQ(static_cast<int>(kinds.size()), 1);
        ASSERT_TRUE(kinds[0] == (derived ? gl::RuleInstallKind::LocalNoDemand : gl::RuleInstallKind::Local));
        ASSERT_EQ(algebraDemandAtMain(m, "(zzval[A,Q,R,marker])"), !derived);
        if (derived) {
            // Nothing was prepared, neither at the door nor at the re-form.
            ASSERT_FALSE(preparedAtMain(m, "(zzval[P,Q,R,marker])"));
            ASSERT_FALSE(preparedAtMain(m, "(zzval[A,Q,R,marker])"));
        } else {
            // The seed's door install prepared its premise; whether the
            // re-form prepares the A spelling again is the preparation's own
            // business, untouched by this rule.
            ASSERT_TRUE(preparedAtMain(m, "(zzval[P,Q,R,marker])"));
        }
    }
}
