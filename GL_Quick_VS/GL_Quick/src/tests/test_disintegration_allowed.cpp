/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the per-rule `disintegrationAllowed` flag
///        (D-241): the
///        `isOrIntroInstall` shape detector, and the install-time
///        derivation in `addToHashMemory` (integration justification and
///        or-intro shape derive false; ordinary implications derive true).
///        Plus the input-slot demand route
///        (D-288): the
///        `inputSlotDemandSlotQualifies` predicate matrix and the fourth
///        qualification pass's untagged marker install. Plus the
///        theorem-relation demand route
///        (D-370): the
///        `theoremRelationDemandSlotQualifies` predicate matrix and the
///        fifth qualification pass's untagged marker install. Plus a
///        received value-equation theorem, which installs no output
///        marker (D-749).

#include "../memory.hpp"
#include <algorithm>
#include <cstddef>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "disintegration_processor_fixture.hpp"
#include "rejected_source_replay_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"
#include "../compiler.hpp"

namespace {

    /// @brief The rule data blobs of the join records in a hash memory's pool
    ///        of its block's store, in record order.
    ///
    /// @param hm The hash memory.
    /// @return One blob per record the pool holds, read through
    ///         `gl::LmvBlobView`.
    std::vector<std::vector<char>> poolRuleData(const gl::HashMemory& hm) {
        const gl::JoinRuleStore& store = *hm.joinRules;
        std::vector<std::vector<char>> out;
        for (int32_t i = 0; i < store.rules.size(); ++i) {
            const gl::JoinRuleRecord r = store.rules[i];
            if (!store.inPool(r, hm.joinPool)) continue;
            std::vector<char> data(static_cast<std::size_t>(r.dataLength));
            store.copyData(r, data.data());
            out.push_back(data);
        }
        return out;
    }

    /// @brief Deposit the ES3 description at @p ea's root LB, installing
    ///        the membership rules plus the per-leaf or-intro rules.
    ///
    /// @details The intro rules' premises are equalities, which a run holds
    /// as demand-built equality introductions
    /// (D-815); these tests read the
    /// install of an intro rule, so @p ea keeps them eager, the unit tests'
    /// reference world.
    ///
    /// @param ea The analyzer (IncubatorGauss3 config — the ES3 emitter).
    void depositEs3(gl::tests::ProverFixture& ea) {
        gl::tests::RejectedSourceReplayFixture::keepEqualityIntroductionsEager(ea.rejectedSourceReplay);
        const std::string es3 = "(EnumerationSet3[2,6,7,10])";
        const int lv[1] = { 0 };
        const gl::TransientOrigin origin{
            true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(es3), ea.body, 0, 0, lv, 1,
            origin, -1, -1, gl::StrSpan("main", 4), false);
    }

    /// @brief Find the installed or-intro chain: the or premise (every intro
    ///        rule's head) and one equality leaf (an intro rule's premise).
    ///
    /// @details
    /// Mirrors `test_or_intro_rules`: scans the root LB's decoded rule
    /// chains for the membership main rule `[(or…), (in[1,u_10])]` and one
    /// intro chain `[(=[u_X,1]), (or…)]`.
    ///
    /// @param ea         The analyzer holding the installed rules.
    /// @param orPremise  Out: the or head string.
    /// @param introLeaf  Out: one intro rule's leaf premise string.
    void findIntroShape(gl::tests::ProverFixture& ea,
                        std::string& orPremise, std::string& introLeaf) {
        const int32_t n = ((((ea.body).overallHashMemory)).originals).count();
        for (int32_t oi = 1; oi <= n; ++oi) {
            const auto c = gl::decodeValueVector(
                ((((ea.body).overallHashMemory)).originals).decodeKey(oi).ids,
                ((ea.body).ruleInterner));
            if (c.size() == 2 && c[1] == "(in[1,u_10])"
                && c[0].rfind("(or", 0) == 0) {
                orPremise = c[0];
            }
            if (c.size() == 2 && c[0].rfind("(=[u_", 0) == 0
                && c[1].rfind("(or", 0) == 0) {
                introLeaf = c[0];
            }
        }
        ASSERT_TRUE(!orPremise.empty());
        ASSERT_TRUE(!introLeaf.empty());
    }

} // namespace

TEST(disintegration_allowed, or_intro_shape_detected) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    gl::HashRuleClassifier classifier(ea.definitions);
    depositEs3(ea);
    std::string orPremise, introLeaf;
    findIntroShape(ea, orPremise, introLeaf);

    // Positive: one premise, the premise a flattened leaf of the or head.
    const gl::StrSpan leafRun[1] = { gl::StrSpan(introLeaf) };
    ASSERT_TRUE(classifier.isOrIntroInstall(leafRun, 1, gl::StrSpan(orPremise)));

    // Negative: the elimination direction — premise not a leaf.
    const std::string elim = "(in[1,u_10])";
    const gl::StrSpan elimRun[1] = { gl::StrSpan(elim) };
    ASSERT_FALSE(classifier.isOrIntroInstall(elimRun, 1, gl::StrSpan(orPremise)));

    // Negative: two premises can never be the intro shape.
    const gl::StrSpan pairRun[2] = { gl::StrSpan(introLeaf), gl::StrSpan(elim) };
    ASSERT_FALSE(classifier.isOrIntroInstall(pairRun, 2, gl::StrSpan(orPremise)));

    // Negative: a non-or head.
    ASSERT_FALSE(classifier.isOrIntroInstall(leafRun, 1, gl::StrSpan(elim)));
}

TEST(disintegration_allowed, intro_installs_false_elimination_true) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    depositEs3(ea);

    // Every or-intro install (original `(>[1](=[u_…)(or…))`) derives
    // disintegrationAllowed false; the elimination-direction install
    // (original `(>[1](in[1,u_10])(or…))`) derives true.
    int introSeen = 0, elimSeen = 0;
    for (const std::vector<char>& data : poolRuleData((ea.body).overallHashMemory)) {
        const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
        if (rec.isMarker()) continue;
        const std::string orig = gl::decodeValueVector(
            std::vector<int32_t>{ rec.originalImplicationId() },
            ((ea.body).ruleInterner))[0];
        if (orig.rfind("(>[1](=[u_", 0) == 0
            && orig.find("(or") != std::string::npos) {
            ASSERT_FALSE(rec.disintegrationAllowed());
            ++introSeen;
        }
        if (orig.rfind("(>[1](in[1,u_10])(or", 0) == 0) {
            ASSERT_TRUE(rec.disintegrationAllowed());
            ++elimSeen;
        }
    }
    ASSERT_TRUE(introSeen >= 3);
    ASSERT_TRUE(elimSeen >= 1);
}

TEST(disintegration_allowed, integration_justification_derives_false) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));

    const std::string chain0 = "(in3[1,2,3,u_4])";
    const std::string implInt = "(>[1,2,3](in3[1,2,3,u_4])(=[1,2]))";
    const std::string implImp = "(>[1,2,3](in3[1,2,3,u_4])(=[1,3]))";
    const std::string headInt = "(=[1,2])";
    const std::string headImp = "(=[1,3])";
    const int lv[1] = { 0 };

    const gl::StrSpan chainRun[1] = { gl::StrSpan(chain0) };
    ea.hashRuleInstaller.addToHashMemory(chainRun, 1, gl::StrSpan(headInt), nullptr, 0,
        ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(implInt),
        ea.parameters.maxIterationNumberVariable,
        ea.parameters.standardMaxSecondaryNumber, false,
        ea.parameters.minNumOperatorsKey, gl::StrSpan("integration", 11),
        false, gl::StrSpan(implInt));
    ea.hashRuleInstaller.addToHashMemory(chainRun, 1, gl::StrSpan(headImp), nullptr, 0,
        ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(implImp),
        ea.parameters.maxIterationNumberVariable,
        ea.parameters.standardMaxSecondaryNumber, false,
        ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
        false, gl::StrSpan(implImp));

    int integrationSeen = 0, implicationSeen = 0;
    for (const std::vector<char>& data : poolRuleData((ea.body).overallHashMemory)) {
        const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
        if (rec.justification() == gl::RuleJustification::integration) {
            ASSERT_FALSE(rec.disintegrationAllowed());
            ++integrationSeen;
        }
        if (rec.justification() == gl::RuleJustification::implication) {
            ASSERT_TRUE(rec.disintegrationAllowed());
            ++implicationSeen;
        }
    }
    ASSERT_TRUE(integrationSeen >= 1);
    ASSERT_TRUE(implicationSeen >= 1);
}

// isSubsetExclusionInstall (I-184): a
// one-premise rule whose negated premise, inserted into the reduced
// or-head's leaf list, matches a registered parent or is tagged; or-intro
// shapes, multi-premise rules, and non-or heads are not. Synthetic
// operators guarantee a clean registry corner.
TEST(disintegration_allowed, single_exclusion_shape_detected) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> parent = {
        "(zzsea[u_1])", "!(zzseb[u_1])", "(zzsec[u_1])" };
    ea.orRuleCompiler.findOrMintOrOperator(parent, 1);
    ea.orRuleCompiler.preMintReducedOrs();

    // Reduced heads for excluding leaf 0 and (negated) leaf 1.
    const std::string r0a = "!(zzseb[u_1])";
    const std::string r0b = "(zzsec[u_1])";
    gl::StrSpan r0[2] = { gl::StrSpan(r0a), gl::StrSpan(r0b) };
    const std::string* red0 = ea.compilationReuse.compiledOrByElements(r0, 2);
    ASSERT_TRUE(red0 != nullptr);
    const std::string r1a = "(zzsea[u_1])";
    const std::string r1b = "(zzsec[u_1])";
    gl::StrSpan r1[2] = { gl::StrSpan(r1a), gl::StrSpan(r1b) };
    const std::string* red1 = ea.compilationReuse.compiledOrByElements(r1, 2);
    ASSERT_TRUE(red1 != nullptr);

    // Positive: premise = negation of the excluded POSITIVE leaf.
    const std::string prem0 = "!(zzsea[u_1])";
    const std::string head0 = "(" + *red0 + "[u_1])";
    const gl::StrSpan run0[1] = { gl::StrSpan(prem0) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(run0, 1, gl::StrSpan(head0)));

    // Positive: excluding the NEGATED leaf — the premise is POSITIVE
    // (double-negation cancellation, I-175).
    const std::string prem1 = "(zzseb[u_1])";
    const std::string head1 = "(" + *red1 + "[u_1])";
    const gl::StrSpan run1[1] = { gl::StrSpan(prem1) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(run1, 1, gl::StrSpan(head1)));

    // Negative: or-INTRO shape (premise is a leaf of the head itself, not
    // an excluded disjunct) — no registered parent contains its negation.
    const gl::StrSpan introRun[1] = { gl::StrSpan(r1a) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(introRun, 1, gl::StrSpan(head1)));

    // Negative: two premises; negative: non-or head.
    const gl::StrSpan pairRun[2] = { gl::StrSpan(prem0), gl::StrSpan(prem1) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(pairRun, 2, gl::StrSpan(head0)));
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(run0, 1, gl::StrSpan(prem1)));
}

// The instance-argument mapping: a rule installed with concrete instance
// args (the head's signature-to-instance substitution permuting slots)
// still canonicalizes back onto its registered parent.
TEST(disintegration_allowed, single_exclusion_instance_args_canonicalize) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> parent = {
        "(zzsed[u_1,u_2])", "(zzsee[u_2,u_1])", "(zzsef[u_1,u_2])" };
    ea.orRuleCompiler.findOrMintOrOperator(parent, 2);
    ea.orRuleCompiler.preMintReducedOrs();

    // Reduced-minus-leaf-0 renumbers first-appearance: u_2 -> u_1,
    // u_1 -> u_2.
    const std::string ra = "(zzsee[u_1,u_2])";
    const std::string rb = "(zzsef[u_2,u_1])";
    gl::StrSpan rr[2] = { gl::StrSpan(ra), gl::StrSpan(rb) };
    const std::string* red = ea.compilationReuse.compiledOrByElements(rr, 2);
    ASSERT_TRUE(red != nullptr);

    // Parent instance (u_1, u_2) = (7, 9): excluded leaf (zzsed[7,9]),
    // reduced head instance (9, 7).
    const std::string prem = "!(zzsed[7,9])";
    const std::string head = "(" + *red + "[9,7])";
    const gl::StrSpan run[1] = { gl::StrSpan(prem) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(run, 1, gl::StrSpan(head)));

    // A mismatched instance pairing (args swapped on one side only) has no
    // parent to canonicalize onto.
    const std::string wrong = "!(zzsed[9,7])";
    const gl::StrSpan wrongRun[1] = { gl::StrSpan(wrong) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(wrongRun, 1, gl::StrSpan(head)));
}

// The j >= 2 generalization (order-free): premises may arrive in any order
// (the mail-compact round-trip stores the first-seen body and dedups
// name-sorted permutation families, I-52), the complement must match as a
// multiset under a consistent binding, and binding injectivity keeps
// degenerate repeated-arg instances untagged.
TEST(disintegration_allowed, subset_exclusion_two_premises_order_free) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> parent = {
        "(zzsga[u_1])", "(zzsgb[u_1,u_2])", "!(zzsgc[u_2])", "(zzsgd[u_1])" };
    ea.orRuleCompiler.findOrMintOrOperator(parent, 2);
    ea.orRuleCompiler.preMintReducedOrs();

    // The 2-ary reduction {B, D} (leaves 0 and 2 excluded); identity
    // renumbering, so the raw element spans probe it directly.
    const std::string ra = "(zzsgb[u_1,u_2])";
    const std::string rb = "(zzsgd[u_1])";
    gl::StrSpan rr[2] = { gl::StrSpan(ra), gl::StrSpan(rb) };
    const std::string* red = ea.compilationReuse.compiledOrByElements(rr, 2);
    ASSERT_TRUE(red != nullptr);

    // Parent instance (u_1, u_2) = (7, 9): head (red[7,9]); the excluded
    // POSITIVE leaf 0 gives premise !(zzsga[7]); the excluded NEGATED
    // leaf 2 gives the positive-core premise (zzsgc[9]) (I-175).
    const std::string head = "(" + *red + "[7,9])";
    const std::string pA = "!(zzsga[7])";
    const std::string pC = "(zzsgc[9])";

    const gl::StrSpan inOrder[2] = { gl::StrSpan(pA), gl::StrSpan(pC) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(inOrder, 2, gl::StrSpan(head)));

    const gl::StrSpan permuted[2] = { gl::StrSpan(pC), gl::StrSpan(pA) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(permuted, 2, gl::StrSpan(head)));

    // Complement mismatch: a premise instantiated off the parent's binding
    // (u_1 is pinned to 7 by the head's leaves) does not embed.
    const std::string pWrong = "!(zzsga[9])";
    const gl::StrSpan wrong[2] = { gl::StrSpan(pWrong), gl::StrSpan(pC) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(wrong, 2, gl::StrSpan(head)));

    // Degenerate repeated-arg instance: injectivity refuses u_1 and u_2
    // binding the same arg — the rule stays untagged.
    const std::string headDeg = "(" + *red + "[7,7])";
    const std::string pCDeg = "(zzsgc[7])";
    const gl::StrSpan degRun[2] = { gl::StrSpan(pA), gl::StrSpan(pCDeg) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(degRun, 2, gl::StrSpan(headDeg)));

    // Premise count overshooting every registered parent (2 + 3 = 5
    // leaves; this fixture's parent has 4) is a defined miss.
    const std::string pD = "!(zzsgd[7])";
    const gl::StrSpan three[3] = {
        gl::StrSpan(pA), gl::StrSpan(pC), gl::StrSpan(pD) };
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(three, 3, gl::StrSpan(head)));
}

namespace {

    /// @brief Span run over caller-stable string storage (a StrSpan over a
    ///        temporary would dangle — 09c pitfall 1).
    struct KeyRun {
        std::vector<std::string> storage;
        std::vector<gl::StrSpan> spans;
        explicit KeyRun(std::vector<std::string> s) : storage(std::move(s)) {
            for (const std::string& e : storage) spans.push_back(gl::StrSpan(e));
        }
        const gl::StrSpan* data() const { return spans.data(); }
        int32_t count() const { return static_cast<int32_t>(spans.size()); }
    };

    /// @brief Count UNTAGGED marker join records whose decoded value is an
    ///        `in3` invocation with the literal `marker` at argument position
    ///        @p argPos — the input-slot (1) vs output-slot (2)
    ///        discriminator for the demand-pass tests.
    ///
    /// @param ea     The analyzer whose root-LB all-rules pool is scanned.
    /// @param argPos The argument position the marker must occupy.
    /// @return The matching record count.
    int32_t countIn3MarkerAt(gl::tests::ProverFixture& ea, int32_t argPos) {
        int32_t hits = 0;
        for (const std::vector<char>& data : poolRuleData((ea.body).overallHashMemory)) {
            const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
            if (!rec.isMarker()) continue;
            const std::string v = gl::decodeValueVector(
                std::vector<int32_t>{ rec.valueId() },
                ((ea.body).ruleInterner))[0];
            if (v.rfind("(in3[", 0) != 0 || v.back() != ')') continue;
            const std::string inner =
                v.substr(5, v.size() - 7);   // strip "(in3[" and "])"
            std::vector<std::string> args;
            std::size_t pos = 0;
            while (true) {
                const std::size_t c = inner.find(',', pos);
                if (c == std::string::npos) {
                    args.push_back(inner.substr(pos));
                    break;
                }
                args.push_back(inner.substr(pos, c - pos));
                pos = c + 1;
            }
            if (argPos < static_cast<int32_t>(args.size())
                && args[argPos] == "marker") {
                ++hits;
            }
        }
        return hits;
    }

    /// @brief Count UNTAGGED marker join records whose decoded value applies
    ///        @p core with the literal `marker` at argument position @p argPos.
    ///
    /// @param ea     The analyzer whose root-LB all-rules pool is scanned.
    /// @param core   The operator name of the marked premise.
    /// @param argPos The argument position the marker must occupy.
    /// @return The matching record count.
    int32_t countMarkerOf(gl::tests::ProverFixture& ea, const std::string& core, int32_t argPos) {
        int32_t hits = 0;
        const std::string prefix = "(" + core + "[";
        for (const std::vector<char>& data : poolRuleData(ea.body.overallHashMemory)) {
            const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
            if (!rec.isMarker()) continue;
            const std::string v = gl::decodeValueVector(
                std::vector<int32_t>{ rec.valueId() }, ea.body.ruleInterner)[0];
            if (v.rfind(prefix, 0) != 0) continue;
            const std::vector<std::string> args = ce::getArgs(v);
            if (argPos < static_cast<int32_t>(args.size()) && args[argPos] == "marker") ++hits;
        }
        return hits;
    }

} // namespace

// The input-slot demand predicate on the C8 difference-transport shape
// (D-288): the witness slot qualifies; bound,
// anchor, out-of-range, head-starved, and premise-poor slots refuse.
TEST(disintegration_allowed, input_slot_demand_slot_qualification_matrix) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    // Row-56 shape: d·x=a, a+b=c, d·y=c, x+z=y ⟹ d·z=b with plain names —
    // 9=d, 10=x, 11=a, 12=b, 13=c, 14=y, 15=z (witness).
    const KeyRun key56({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,5])",
        "(in3[11,12,13,4])",
        "(in3[9,14,13,5])",
        "(in3[10,15,14,4])" });
    const std::string head56 = "(in3[9,15,12,5])";

    // The witness slot: premise 4 (x+z=y), input position 1 (z) — the one
    // qualifying pair.
    ASSERT_TRUE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 4, 1, gl::StrSpan(head56)));

    // Input position 0 of the same premise (x): the head takes only d and
    // z at its input slots, so condition (1) refuses.
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 4, 0, gl::StrSpan(head56)));

    // The anchor premise refuses outright.
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 0, 0, gl::StrSpan(head56)));

    // Premise 1 input slot 0 (d, shared with premise 3): confinement
    // refuses.
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 1, 0, gl::StrSpan(head56)));

    // Out-of-range input position (in3 declares two inputs).
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 4, 2, gl::StrSpan(head56)));

    // A head that does not take the candidate at an INPUT slot (15 at the
    // output slot): condition (1) refuses.
    const std::string headOut = "(in3[9,12,15,5])";
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key56.data(), key56.count(), 4, 1, gl::StrSpan(headOut)));

    // Premise-count gate: dropping a+b=c leaves the slot structurally
    // qualified (arg 4 is an anchor-slot name, 10/14 stay bound) but only
    // three non-anchor premises — kInputSlotDemandMinPremises refuses.
    const KeyRun key3({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,5])",
        "(in3[9,14,13,5])",
        "(in3[10,15,14,4])" });
    const std::string head3 = "(in3[9,15,12,5])";
    ASSERT_FALSE(ea.admissionPolicy.inputSlotDemandSlotQualifies(
        key3.data(), key3.count(), 3, 1, gl::StrSpan(head3)));
}

// The fourth qualification pass installs an UNTAGGED in3 marker with the
// marker at an INPUT slot for the row-56 shape, and installs none for a
// premise-poor introduction shape — D-288.
TEST(disintegration_allowed, input_slot_demand_pass_installs_untagged_marker) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    const std::vector<std::string> key56 = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,5])",
        "(in3[11,12,13,4])",
        "(in3[9,14,13,5])",
        "(in3[10,15,14,4])" };
    const std::string head56 = "(in3[9,15,12,5])";
    const std::string impl56 =
        "(>[9,10,11,12,13,14,15](in3[9,10,11,5])(in3[11,12,13,4])"
        "(in3[9,14,13,5])(in3[10,15,14,4])(in3[9,15,12,5]))";

    const int32_t inputBefore = countIn3MarkerAt(ea, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key56) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea.body).nameMap), ((ea.body).ruleInterner), gl::StrSpan(head56), ea.parameters.minNumOperatorsKey, gl::StrSpan(impl56), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea, 1) > inputBefore);

    // Control: a single-premise introduction shape (row 55) mints no
    // input-slot marker — the premise-count gate holds.
    gl::tests::ProverFixture ea2(std::string("FTA"));
    const std::vector<std::string> key55 = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,4])" };
    const std::string head55 = "(preorder[1,4,9,11])";
    const std::string impl55 =
        "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11]))";
    const int32_t ctrlBefore = countIn3MarkerAt(ea2, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key55) _sp.emplace_back(_s); ea2.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea2.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea2.body).nameMap), ((ea2.body).ruleInterner), gl::StrSpan(head55), ea2.parameters.minNumOperatorsKey, gl::StrSpan(impl55), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea2, 1) == ctrlBefore);
}

// Recursion block #1 records its installed induction implication's
// ruleInterner id (`Memory::recursionAuxyImplId`); the firing site marks that
// rule's fired head as the induction hypothesis
// (D-356). Every LB outside a recursion step
// block keeps 0.
TEST(disintegration_allowed, recursion_block_records_auxy_implication_id) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
    ASSERT_TRUE(innerLB != nullptr);
    // Not recursion step blocks: the id stays 0.
    ASSERT_EQ(((ea.body).recursionAuxyImplId), 0);
    ASSERT_EQ(((*(anchorLB)).recursionAuxyImplId), 0);
    ASSERT_EQ(((*(innerLB)).recursionAuxyImplId), 0);

    // The one digit arg (7 — the in2 INPUT slot; 8 is its output and is
    // removed by findDigitArgs) spawns recursion block #1 under the
    // innermost premise LB as rec0.
    gl::Memory* rec0 = ea.simpleMapStore.findChild(innerLB, "(in2[rec0,7,3])");
    ASSERT_TRUE(rec0 != nullptr);
    ASSERT_TRUE(ea.simpleMapStore.findChild(innerLB, "(in2[rec1,8,3])") == nullptr);
    ASSERT_TRUE(((*(rec0)).isPartOfRecursion));
    ASSERT_TRUE(((*(rec0)).recursionAuxyImplId) != 0);

    // The recorded id decodes to the block's own induction implication: an
    // implication text that cites the substituted induction variable.
    const std::string impl0 =
        ((*(rec0)).ruleInterner).decodeView(((*(rec0)).recursionAuxyImplId)).toStdString();
    ASSERT_TRUE(impl0.rfind("(>[", 0) == 0);
    ASSERT_TRUE(impl0.find("rec") != std::string::npos);
    // And it is exactly one of the installed rules' producer implications.
    bool found = false;
    for (const std::vector<char>& data : poolRuleData((*(rec0)).overallHashMemory)) {
        const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
        if (rec.originalImplicationId() == ((*(rec0)).recursionAuxyImplId)) { found = true; break; }
    }
    ASSERT_TRUE(found);
}

// The theorem-relation demand predicate
// (D-370) on the D2 consumer shape
// `a<b ∧ a+k=b → k≠0` (pool row 20): the witness slot qualifies; the
// successor-witness shape (one bound argument), an operator other-premise,
// a negated other-premise, an atomic other-premise, a disintegration
// product (`u_` argument), an integration install, a bound candidate and an
// out-of-range slot refuse.
TEST(disintegration_allowed, theorem_relation_demand_slot_qualification_matrix) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    // Collapse shape (c <= b, b + k = c => k = 0) and relation-connected shape
    // (d | b, d | c, b + k = c => d | k): condition (7) accepts positive
    // equality heads and heads naming a non-anchor argument of another premise.
    const KeyRun keyEq({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,10,9])",
        "(in3[9,11,10,4])" });
    const std::string headEq = "(=[2,11])";
    const std::string headConnected = "(preorder[1,4,11,10])";
    const std::string headUnaryAnchor = "(preorder[1,4,6,11])";
    const std::string headNegEqAnchor = "!(=[2,11])";
    const std::string headNoCand = "(preorder[1,4,9,10])";

    // The witness slot: premise 2 (b+k=c), input position 1 (k) qualifies only
    // when the head names both the candidate witness and a non-anchor known
    // variable from another premise (D-1157).
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headEq), false));
    ASSERT_TRUE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headConnected), false));
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headUnaryAnchor), false));
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headNegEqAnchor), false));
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headNoCand), false));

    // Disconnected multi-relation subkey whose non-anchor variables all lie in
    // the marked premise (2 <= b, 1 <= c, a * b = c => a < c, FTA1:25 / pool
    // row 60): refined condition (8) admits it; introducing an external
    // variable absent from the marked premise (12 in 11 | 12) is refused
    // (D-1168).
    const KeyRun keyDisconnected({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,10])",
        "(preorder[1,4,6,11])",
        "(in3[9,10,11,5])" });
    ASSERT_TRUE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyDisconnected.data(), keyDisconnected.count(), 3, 0,
        gl::StrSpan("(strictOrder[1,4,9,11])", 22), false));
    const KeyRun keyDisconnectedExtVar({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,10])",
        "(preorder[1,5,11,12])",
        "(in3[9,10,11,5])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyDisconnectedExtVar.data(), keyDisconnectedExtVar.count(), 3, 0,
        gl::StrSpan("(strictOrder[1,4,9,12])", 22), false));

    // Input position 0 of the same premise (b, bound by the relation):
    // confinement refuses.
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 0, gl::StrSpan(headConnected), false));

    // The anchor premise and the relation premise refuse outright.
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 0, 0, gl::StrSpan(headConnected), false));
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 1, 0, gl::StrSpan(headConnected), false));

    // Out-of-range input position (in3 declares two inputs).
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 2, gl::StrSpan(headConnected), false));

    // An integration install refuses.
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyEq.data(), keyEq.count(), 2, 1, gl::StrSpan(headConnected), true));

    // Successor-witness shape (row 13: s(p)=x ∧ x≤y → p≤y): the marked in2
    // premise has one non-marker argument bound by the relation —
    // kTheoremRelationDemandMinBoundArgs refuses.
    const KeyRun key13({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in2[9,10,3])",
        "(preorder[1,4,10,11])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        key13.data(), key13.count(), 1, 0, gl::StrSpan("(preorder[1,4,9,11])", 19), false));

    // An operator among the other premises (row 39: a<b ∧ 1≤c ∧ a·c=x ∧
    // b·c=y → x<y, marked at a·c=x input slot 1): condition (3) refuses.
    const KeyRun key39({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(strictOrder[1,4,9,10])",
        "(preorder[1,4,6,11])",
        "(in3[9,11,12,5])",
        "(in3[10,11,13,5])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        key39.data(), key39.count(), 3, 1, gl::StrSpan("(strictOrder[1,4,12,13])", 23), false));

    // A negated other-premise refuses.
    const KeyRun keyNeg({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "!(strictOrder[1,4,9,10])",
        "(in3[9,11,10,4])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyNeg.data(), keyNeg.count(), 2, 1, gl::StrSpan(headEq), false));

    // An atomic other-premise (a typing fact) refuses.
    const KeyRun keyAtom({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
        "(in3[9,11,10,4])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyAtom.data(), keyAtom.count(), 2, 1, gl::StrSpan(headEq), false));

    // A disintegration product (a `u_`-prefixed premise argument) is not a
    // received theorem: condition (1) refuses.
    const KeyRun keyU({
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(strictOrder[1,4,u_9,u_10])",
        "(in3[u_9,11,u_10,4])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyU.data(), keyU.count(), 2, 1, gl::StrSpan(headEq), false));

    // No anchor element: not a received theorem.
    const KeyRun keyNoAnchor({
        "(strictOrder[1,4,9,10])",
        "(in3[9,11,10,4])" });
    ASSERT_FALSE(ea.admissionPolicy.theoremRelationDemandSlotQualifies(
        keyNoAnchor.data(), keyNoAnchor.count(), 1, 1, gl::StrSpan(headEq), false));
}

// The compressor's demand-source predicate
// (D-689) on whole theorem texts: a
// theorem whose premise run qualifies the theorem-relation route (D-370,
// amended by D-1157) or the input-slot route (D-288)
// is a demand source; a unary-anchor-bound rule, the successor-witness shape,
// a theorem whose witness is not bound, and a theorem whose only operator
// premise sits next to a typing atom are not.
TEST(disintegration_allowed, theorem_files_input_slot_demand) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    // a + b = c, c <= b => a = 0 ([FTA1:11]): unary-anchor head refused by
    // condition (7) (D-1157).
    const std::string relationEqTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](preorder[1,4,11,10])(=[2,9]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(relationEqTheorem)));

    // a + b = c, d | b, d | c => d | a ([FTA1:9]): connected D-370 head names
    // both candidate a and non-anchor d.
    const std::string relationDivTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))";
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(relationDivTheorem)));

    // Unary-anchor heads (b < c, a + b = c => 1 <= a), candidate-free heads,
    // and disconnected multi-relation subkeys introducing an external variable
    // refuse under conditions (7) and (8); the marked-bound disconnected shape
    // (2 <= b, 1 <= c, a * b = c => a < c, FTA1:25) passes.
    const std::string unaryBoundTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](strictOrder[1,4,10,11])(preorder[1,4,6,9]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(unaryBoundTheorem)));
    const std::string disconnectedTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[](preorder[1,4,6,11])(strictOrder[1,4,9,11])))))";
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(disconnectedTheorem)));
    const std::string disconnectedExtVarTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[12](preorder[1,5,11,12])(strictOrder[1,4,9,12])))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(disconnectedExtVarTheorem)));
    const std::string candFreeHeadTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](preorder[1,4,11,10])(=[10,11]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(candFreeHeadTheorem)));

    // The C8 difference-transport shape: the D-288 route through z.
    const std::string transportTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](in3[11,12,13,4])(>[14](in3[9,14,13,5])(>[15](in3[10,15,14,4])"
        "(in3[9,15,12,5]))))))";
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(transportTheorem)));

    // Successor-witness shape s(p) = x, x ≤ y ⇒ p ≤ y: one argument bound by
    // the relation, below the bound-argument floor.
    const std::string successorTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(successorTheorem)));

    // a + b = c, 1 ≤ b ⇒ a ≠ c: c appears in no other premise (only in the
    // head), so concreteness refuses a; b is shared with the relation.
    const std::string unboundTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](preorder[1,4,6,10])!(=[9,11]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(unboundTheorem)));

    // A typing atom next to the operator premise: no relation premise, and
    // fewer premises than the D-288 floor.
    const std::string atomTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10,11](in3[9,10,11,4])(preorder[1,4,9,11]))))";
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(atomTheorem)));
}

// The fifth qualification pass installs an UNTAGGED in3 marker with the
// marker at an INPUT slot for a head-connected, relation-connected (or
// marked-bound disconnected) theorem-relation shape, and installs none for a
// unary-anchor head, candidate-free head, external-variable disconnected
// multi-relation subkey, or successor-witness shape (D-370,
// D-1157, D-1168).
TEST(disintegration_allowed, theorem_relation_demand_pass_installs_untagged_marker) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    const std::vector<std::string> keyConn = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,10,9])",
        "(in3[9,11,10,4])" };
    const std::string headConn = "(preorder[1,4,11,10])";
    const std::string implConn =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,10,9])"
        "(>[11](in3[9,11,10,4])(preorder[1,4,11,10]))))";

    const int32_t inputBefore = countIn3MarkerAt(ea, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : keyConn) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea.body).nameMap), ((ea.body).ruleInterner), gl::StrSpan(headConn), ea.parameters.minNumOperatorsKey, gl::StrSpan(implConn), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea, 1) > inputBefore);

    // Control 1: unary-anchor head (c <= b, b + k = c => 0 = k) mints no input-slot marker.
    gl::tests::ProverFixture eaUnary(std::string("FTA"));
    const std::string headUnary = "(=[2,11])";
    const std::string implUnary =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,10,9])"
        "(>[11](in3[9,11,10,4])(=[2,11]))))";
    const int32_t unaryBefore = countIn3MarkerAt(eaUnary, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : keyConn) _sp.emplace_back(_s); eaUnary.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), eaUnary.body.joinRules, gl::JoinRuleStore::kPoolAll, ((eaUnary.body).nameMap), ((eaUnary.body).ruleInterner), gl::StrSpan(headUnary), eaUnary.parameters.minNumOperatorsKey, gl::StrSpan(implUnary), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(eaUnary, 1) == unaryBefore);

    // Control 2: candidate-free head (c <= b, b + k = c => b = c) mints no input-slot marker.
    gl::tests::ProverFixture eaNoCand(std::string("FTA"));
    const std::string headNoCand = "(=[9,10])";
    const std::string implNoCand =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,10,9])"
        "(>[11](in3[9,11,10,4])(=[9,10]))))";
    const int32_t noCandBefore = countIn3MarkerAt(eaNoCand, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : keyConn) _sp.emplace_back(_s); eaNoCand.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), eaNoCand.body.joinRules, gl::JoinRuleStore::kPoolAll, ((eaNoCand.body).nameMap), ((eaNoCand.body).ruleInterner), gl::StrSpan(headNoCand), eaNoCand.parameters.minNumOperatorsKey, gl::StrSpan(implNoCand), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(eaNoCand, 1) == noCandBefore);

    // Control 3: disconnected multi-relation subkey whose non-anchor variables
    // all lie in the marked premise (2 <= b, 1 <= c, a * b = c => a < c,
    // FTA1:25 / pool row 60) installs the untagged input-slot marker.
    gl::tests::ProverFixture eaDisc(std::string("FTA"));
    const std::vector<std::string> keyDisc = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,10])",
        "(preorder[1,4,6,11])",
        "(in3[9,10,11,5])" };
    const std::string headDisc = "(strictOrder[1,4,9,11])";
    const std::string implDisc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[](preorder[1,4,6,11])(strictOrder[1,4,9,11])))))";
    const int32_t discBefore = countIn3MarkerAt(eaDisc, 0);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : keyDisc) _sp.emplace_back(_s); eaDisc.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), eaDisc.body.joinRules, gl::JoinRuleStore::kPoolAll, ((eaDisc.body).nameMap), ((eaDisc.body).ruleInterner), gl::StrSpan(headDisc), eaDisc.parameters.minNumOperatorsKey, gl::StrSpan(implDisc), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(eaDisc, 0) > discBefore);

    // Control 4: disconnected multi-relation subkey introducing an external
    // variable absent from the marked premise (11 | 12) mints no input-slot marker.
    gl::tests::ProverFixture eaDiscExt(std::string("FTA"));
    const std::vector<std::string> keyDiscExt = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,10])",
        "(preorder[1,5,11,12])",
        "(in3[9,10,11,5])" };
    const std::string headDiscExt = "(strictOrder[1,4,9,12])";
    const std::string implDiscExt =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[12](preorder[1,5,11,12])(strictOrder[1,4,9,12])))))";
    const int32_t discExtBefore = countIn3MarkerAt(eaDiscExt, 0);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : keyDiscExt) _sp.emplace_back(_s); eaDiscExt.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), eaDiscExt.body.joinRules, gl::JoinRuleStore::kPoolAll, ((eaDiscExt.body).nameMap), ((eaDiscExt.body).ruleInterner), gl::StrSpan(headDiscExt), eaDiscExt.parameters.minNumOperatorsKey, gl::StrSpan(implDiscExt), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(eaDiscExt, 0) == discExtBefore);

    // Control 5: the successor-witness shape (row 13) mints no input-slot
    // marker — the bound-argument floor holds.
    gl::tests::ProverFixture ea2(std::string("FTA"));
    const std::vector<std::string> key13 = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in2[9,10,3])",
        "(preorder[1,4,10,11])" };
    const std::string head13 = "(preorder[1,4,9,11])";
    const std::string impl13 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))";
    const int32_t ctrlBefore = countIn3MarkerAt(ea2, 1);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key13) _sp.emplace_back(_s); ea2.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea2.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea2.body).nameMap), ((ea2.body).ruleInterner), gl::StrSpan(head13), ea2.parameters.minNumOperatorsKey, gl::StrSpan(impl13), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea2, 1) == ctrlBefore);
}

// The operator-relation route (D-494) on
// the G2 transport rule (supplied row 123): the q*y slot and the t+r slot
// are missing premises whose output alone is unspecified and sits in the
// head; the anchor, the relation, a bound output, an unspecified input, a
// repeated output, a head without the output, too few in3 premises and a
// key without a relation refuse.
TEST(disintegration_allowed, operator_relation_slot_qualification_matrix) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::AdmissionPolicy& policy = ea.admissionPolicy;
    const std::string anchorFta = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string head = "(existence26[16,14,4,1,5,6,13,15,9])";
    const gl::StrSpan h(head);
    const KeyRun rule({ anchorFta, "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])" });

    // Relation premises: a positive compound predicate only.
    ASSERT_TRUE(policy.isRelationPremise(rule.data()[3]));
    ASSERT_FALSE(policy.isRelationPremise(rule.data()[0]));
    ASSERT_FALSE(policy.isRelationPremise(rule.data()[1]));
    const std::string negated = "!(bezEq[1,4,5,6,12,15,9,14])";
    ASSERT_FALSE(policy.isRelationPremise(gl::StrSpan(negated)));
    const std::string membership = "(in[9,1])";
    ASSERT_FALSE(policy.isRelationPremise(gl::StrSpan(membership)));
    const std::string equality = "(=[12,15])";
    ASSERT_FALSE(policy.isRelationPremise(gl::StrSpan(equality)));

    // Row 123: w = q*y (slot 4) and a = t+r (slot 2) qualify; t = b*q
    // (slot 1) has its output t bound by a = t+r; the anchor and the
    // relation are no missing in3.
    ASSERT_TRUE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 4, h, 2));
    ASSERT_TRUE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 2, h, 2));
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 1, h, 2));
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 0, h, 2));
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 3, h, 2));

    // The missing output must appear in the head.
    const std::string headWithoutOutput = "(existence26[17,14,4,1,5,6,13,15,9])";
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(rule.data(), rule.count(), 4,
        gl::StrSpan(headWithoutOutput), 2));

    // Every other argument must be specified by another premise.
    const KeyRun unspecified({ anchorFta, "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,18,16,5])" });
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(unspecified.data(),
        unspecified.count(), 4, h, 2));
    const KeyRun repeated({ anchorFta, "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,16,16,5])" });
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(repeated.data(),
        repeated.count(), 4, h, 2));

    // More than the threshold of in3 premises, and a relation, are needed.
    const KeyRun fewOperators({ anchorFta, "(in3[9,10,11,5])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])" });
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(fewOperators.data(),
        fewOperators.count(), 3, h, 2));
    const KeyRun noRelation({ anchorFta, "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(=[12,15])", "(in3[10,15,16,5])" });
    ASSERT_FALSE(policy.operatorRelationSlotQualifies(noRelation.data(),
        noRelation.count(), 4, h, 2));

    // Route (D) qualifies the rule for the regular pass; the classic gate
    // stays closed, and both overloads agree.
    ASSERT_FALSE(policy.baselineClassicQualifies(rule.data(), rule.count(), h, 2));
    ASSERT_TRUE(policy.implicationIsQualified(rule.data(), rule.count(), h, 2));
        ASSERT_FALSE(policy.implicationIsQualified(noRelation.data(), noRelation.count(), h, 2));
    }

// The regular pass installs the operator-relation output marker for row 123
// (an untagged in3 marker at the output slot) and none for the same rule
// whose head carries neither output.
TEST(disintegration_allowed, operator_relation_rule_installs_output_marker) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> key123 = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])" };
    const std::string head123 = "(existence26[16,14,4,1,5,6,13,15,9])";
    const std::string impl123 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](in3[11,12,13,4])(>[15,14](bezEq[1,4,5,6,12,15,9,14])"
        "(>[16](in3[10,15,16,5])(existence26[16,14,4,1,5,6,13,15,9]))))))";
    const int32_t outputBefore = countIn3MarkerAt(ea, 2);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key123) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea.body).nameMap), ((ea.body).ruleInterner), gl::StrSpan(head123), 2, gl::StrSpan(impl123), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea, 2) > outputBefore);

    gl::tests::ProverFixture ea2(std::string("FTA"));
    const std::string headControl = "(existence26[17,14,4,1,5,6,18,15,9])";
    const std::string implControl =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](in3[11,12,13,4])(>[15,14](bezEq[1,4,5,6,12,15,9,14])"
        "(>[16](in3[10,15,16,5])(existence26[17,14,4,1,5,6,18,15,9]))))))";
    const int32_t controlBefore = countIn3MarkerAt(ea2, 2);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key123) _sp.emplace_back(_s); ea2.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea2.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea2.body).nameMap), ((ea2.body).ruleInterner), gl::StrSpan(headControl), 2, gl::StrSpan(implControl), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countIn3MarkerAt(ea2, 2) == controlBefore);
}

// The compound-operator route (D-569) on FTA2
// row 16: the append slot is the missing compound premise (its output 13
// occurs only in the head); the anchor, the successor, the sequence relation,
// the fold (its output 14 feeds in3) and in3 refuse. A head without the
// output, an unspecified input, a fifth operator premise, row 17's three
// compound operators, an atomic or negated head and FTA pool row 87's two
// missing fold premises refuse too.
TEST(disintegration_allowed, compound_operator_slot_qualification_matrix) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::AdmissionPolicy& policy = ea.admissionPolicy;
    const std::string anchorFta = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string head = "(fold[1,3,4,5,13,2,10,15])";
    const gl::StrSpan h(head);
    const KeyRun row16({ anchorFta, "(in2[9,10,3])", "(sequence[1,4,2,9,11])",
        "(appendToSequence[10,12,11,13])", "(fold[1,3,4,5,11,2,9,14])", "(in3[14,12,15,5])" });
    ASSERT_TRUE(policy.compoundOperatorSlotQualifies(row16.data(), row16.count(), 3, h));
    for (const int32_t i : { 0, 1, 2, 4, 5 })
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row16.data(), row16.count(), i, h));

    // The missing output must appear in the head.
    const std::string headWithoutOutput = "(fold[1,3,4,5,16,2,10,15])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row16.data(), row16.count(), 3,
        gl::StrSpan(headWithoutOutput)));

    // Every other argument must be specified by another premise.
    const KeyRun unspecified({ anchorFta, "(in2[9,10,3])", "(sequence[1,4,2,9,11])",
        "(appendToSequence[10,17,11,13])", "(fold[1,3,4,5,11,2,9,14])", "(in3[14,12,15,5])" });
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(unspecified.data(), unspecified.count(), 3, h));

    // Exactly four operator premises: a fifth one refuses.
    const KeyRun fiveOperators({ anchorFta, "(in2[9,10,3])", "(sequence[1,4,2,9,11])",
        "(appendToSequence[10,12,11,13])", "(fold[1,3,4,5,11,2,9,14])", "(in3[14,12,15,5])",
        "(in3[9,9,16,4])" });
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(fiveOperators.data(), fiveOperators.count(), 3, h));

    // Exactly two compound operators: row 17 (append and two folds) refuses.
    const std::string head17 = "(in3[14,12,15,5])";
    const KeyRun row17({ anchorFta, "(in2[9,10,3])", "(sequence[1,4,2,9,11])", "(in[12,1])",
        "(appendToSequence[10,12,11,13])", "(fold[1,3,4,5,11,2,9,14])", "(fold[1,3,4,5,13,2,10,15])" });
    for (int32_t i = 0; i < row17.count(); ++i)
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row17.data(), row17.count(), i,
            gl::StrSpan(head17)));

    // The head must be a positive compound: row 16's key under an atomic head
    // naming the append output, or under the negated fold head, refuses.
    const std::string atomicHead = "(in3[13,12,15,5])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row16.data(), row16.count(), 3,
        gl::StrSpan(atomicHead)));
    const std::string negatedHead = "!(fold[1,3,4,5,13,2,10,15])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row16.data(), row16.count(), 3,
        gl::StrSpan(negatedHead)));

    // Exactly one missing compound premise: FTA pool row 87 (both fold values
    // only its in3 head names) refuses on every slot, and so does its key
    // under a compound head naming both fold values.
    const std::string head87 = "(in3[13,12,14,5])";
    const KeyRun row87({ anchorFta, "(in2[9,10,3])", "(sequence[1,4,2,10,11])", "(in2[10,12,11])",
        "(fold[1,3,4,5,11,2,9,13])", "(fold[1,3,4,5,11,2,10,14])" });
    const std::string compoundHead87 = "(fold[1,3,4,5,11,2,13,14])";
    for (int32_t i = 0; i < row87.count(); ++i) {
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row87.data(), row87.count(), i,
            gl::StrSpan(head87)));
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(row87.data(), row87.count(), i,
            gl::StrSpan(compoundHead87)));
    }

    // Route (E) qualifies row 16 for the regular pass; the classic and the
    // operator-relation gates stay closed, and both overloads agree.
    ASSERT_FALSE(policy.baselineClassicQualifies(row16.data(), row16.count(), h, 2));
    for (int32_t i = 0; i < row16.count(); ++i)
        ASSERT_FALSE(policy.operatorRelationSlotQualifies(row16.data(), row16.count(), i, h, 2));
    ASSERT_TRUE(policy.implicationIsQualified(row16.data(), row16.count(), h, 2));
        ASSERT_FALSE(policy.implicationIsQualified(row17.data(), row17.count(), gl::StrSpan(head17), 2));
    }

// The regular pass installs the compound-operator output marker for row 16:
// an untagged append marker at its output slot
// (D-569).
TEST(disintegration_allowed, compound_operator_rule_installs_output_marker) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> key16 = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[9,10,3])",
        "(sequence[1,4,2,9,11])", "(appendToSequence[10,12,11,13])",
        "(fold[1,3,4,5,11,2,9,14])", "(in3[14,12,15,5])" };
    const std::string head16 = "(fold[1,3,4,5,13,2,10,15])";
    const std::string impl16 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](sequence[1,4,2,9,11])(>[12,13](appendToSequence[10,12,11,13])"
        "(>[14](fold[1,3,4,5,11,2,9,14])(>[15](in3[14,12,15,5])(fold[1,3,4,5,13,2,10,15])))))))";
    const int32_t before = countMarkerOf(ea, "appendToSequence", 3);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key16) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ea.body.nameMap, ea.body.ruleInterner, gl::StrSpan(head16), ea.parameters.minNumOperatorsKey, gl::StrSpan(impl16), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countMarkerOf(ea, "appendToSequence", 3) > before);
}

// A received value-equation theorem (rung 1.25's shape, d ∣ c, 1 ≤ d,
// c mod d = r ⟹ r = 0; the FTA fixture configures no lcm) meets no
// admission route since the value-equation demand is removed
// (D-749): no regular gate qualifies it, and its
// install adds no output marker for the remainder premise, so nothing demands
// c mod d on the theorem's account.
TEST(disintegration_allowed, value_equation_theorem_installs_no_output_marker) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::AdmissionPolicy& policy = ea.admissionPolicy;
    const std::vector<std::string> key = { "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,5,11,12])", "(preorder[1,4,6,11])", "(remainder[1,4,5,12,11,13])" };
    const std::string head = "(=[13,2])";
    const std::string impl =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[11,12](preorder[1,5,11,12])"
        "(>[](preorder[1,4,6,11])(>[13](remainder[1,4,5,12,11,13])(=[13,2])))))";
    const KeyRun lemma(key);
    for (const int minOperators : { 0, ea.parameters.minNumOperatorsKey })
        ASSERT_FALSE(policy.implicationIsQualified(lemma.data(), lemma.count(),
            gl::StrSpan(head), minOperators));
    const int32_t before = countMarkerOf(ea, "remainder", 5);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ea.body.nameMap, ea.body.ruleInterner, gl::StrSpan(head), ea.parameters.minNumOperatorsKey, gl::StrSpan(impl), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countMarkerOf(ea, "remainder", 5) == before);
}

// Single-compound and equality-head extension of Route E
// (`D-1165`): a 4-operator key with 1
// compound operator (`remainder`) and a positive equality head (`=[13,11]`)
// or positive compound head (`preorder[1,5,13,11]`) qualifies slot 5 alone and
// installs a `remainder` output marker, while atomic operator heads, negated
// heads, heads omitting the output, 0 compounds, 3/5 operators, and repeated
// output occurrences refuse.
TEST(disintegration_allowed, compound_operator_single_compound_and_equality_head_matrix) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::AdmissionPolicy& policy = ea.admissionPolicy;
    const std::string anchorFta = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const KeyRun base({ anchorFta, "(preorder[1,4,6,11])", "(in3[9,9,10,5])",
        "(in3[11,11,12,5])", "(in3[14,12,10,5])", "(remainder[1,4,5,11,9,13])" });
    const std::string eqHead = "(=[13,11])";
    const gl::StrSpan eh(eqHead);

    ASSERT_TRUE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), 5, eh));
    for (int32_t i = 0; i < 5; ++i)
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), i, eh));
    ASSERT_TRUE(policy.implicationIsQualified(base.data(), base.count(), eh, 2));

    // Positive compound head naming the output also qualifies.
    const std::string compoundHead = "(preorder[1,5,13,11])";
    ASSERT_TRUE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), 5, gl::StrSpan(compoundHead)));

    // Atomic operator head, negated equality head, and equality head missing the output refuse.
    const std::string atomicHead = "(in3[13,9,11,5])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), 5, gl::StrSpan(atomicHead)));
    const std::string negEqHead = "!(=[13,11])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), 5, gl::StrSpan(negEqHead)));
    const std::string missingOutHead = "(=[9,11])";
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(base.data(), base.count(), 5, gl::StrSpan(missingOutHead)));

    // Zero compounds, five operators, three operators, and non-confined output all refuse.
    const KeyRun zeroCompounds({ anchorFta, "(in3[9,9,10,5])", "(in3[11,11,12,5])",
        "(in3[14,12,10,5])", "(in3[11,9,13,5])" });
    for (int32_t i = 0; i < zeroCompounds.count(); ++i)
        ASSERT_FALSE(policy.compoundOperatorSlotQualifies(zeroCompounds.data(), zeroCompounds.count(), i, eh));

    const KeyRun fiveOperators({ anchorFta, "(preorder[1,4,6,11])", "(in3[9,9,10,5])",
        "(in3[11,11,12,5])", "(in3[14,12,10,5])", "(in3[7,9,15,5])", "(remainder[1,4,5,11,9,13])" });
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(fiveOperators.data(), fiveOperators.count(), 6, eh));

    const KeyRun threeOperators({ anchorFta, "(preorder[1,4,6,11])", "(in3[9,9,10,5])",
        "(in3[11,11,12,5])", "(remainder[1,4,5,11,9,13])" });
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(threeOperators.data(), threeOperators.count(), 4, eh));

    const KeyRun nonConfinedOutput({ anchorFta, "(preorder[1,4,6,11])", "(in3[9,9,10,5])",
        "(in3[11,13,12,5])", "(in3[14,12,10,5])", "(remainder[1,4,5,11,9,13])" });
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(nonConfinedOutput.data(), nonConfinedOutput.count(), 5, eh));

    // Regular admission installs the `remainder` output marker.
    const std::string impl =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[11](preorder[1,4,6,11])"
        "(>[9,10](in3[9,9,10,5])(>[12](in3[11,11,12,5])(>[14](in3[14,12,10,5])"
        "(>[13](remainder[1,4,5,11,9,13])(=[13,11])))))))";
    const int32_t before = countMarkerOf(ea, "remainder", 5);
    ea.admissionMarkers.makeNormalizedKeysForAdmission(
        base.data(), base.count(), ea.body.joinRules, gl::JoinRuleStore::kPoolAll,
        ea.body.nameMap, ea.body.ruleInterner, gl::StrSpan(eqHead),
        ea.parameters.minNumOperatorsKey, gl::StrSpan(impl), gl::StrSpan("main"), 0);
    ASSERT_TRUE(countMarkerOf(ea, "remainder", 5) > before);
}

// A rule whose key holds an unnamed predicate of a supplied row reaches the
// regular admission pass, which looks up every non-anchor premise's
// configuration. The predicate (the compiled head of an existence over an OR,
// D-643) has a compiled entity and no configuration; like every numbered
// compact it has no output slot of its own (its parts carry the types,
// I-267), so it is no missing-premise candidate, while route D still installs
// the output marker of the rule's in3 (row 123's key, D-370), and every
// installed variant keeps the unnamed premise in its key.
TEST(disintegration_allowed, regular_admission_pass_takes_an_unnamed_premise_as_slotless) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::string row = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "!(>[12](in[12,1])(>[13](in[13,1])(&!(bezEq[1,4,5,11,9,12,10,13])!(bezEq[1,4,5,11,9,13,10,12]))))))";
    ea.structuralCompiler.compileConjecture(row);
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string unnamed = ce::disintegrateImplication(row, links, ea.definitions.configurations());
    const gl::StrSpan unnamedCore = gl::extractExpressionSpan(gl::StrSpan(unnamed));
    ASSERT_TRUE(ea.definitions.compiledEntity(unnamedCore) != nullptr);
    ASSERT_TRUE(ea.definitions.coreConfig(unnamedCore) == nullptr);

    const std::string anchorFta = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string head123 = "(existence26[16,14,4,1,5,6,13,15,9])";
    const std::vector<std::string> key = { anchorFta, "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])", unnamed };
    const KeyRun run(key);
    ASSERT_TRUE(ea.admissionPolicy.implicationIsQualified(run.data(), run.count(), gl::StrSpan(head123), 2));
    const std::string impl = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](in3[11,12,13,4])(>[14,15](bezEq[1,4,5,6,12,15,9,14])(>[16](in3[10,15,16,5])(>[]" + unnamed
        + head123 + "))))))";
    const int32_t before = countMarkerOf(ea, "in3", 2);
    do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ea.body.nameMap, ea.body.ruleInterner, gl::StrSpan(head123), 2, gl::StrSpan(impl), gl::StrSpan("main"), 0); } while (false);
    ASSERT_TRUE(countMarkerOf(ea, "in3", 2) > before);

    // Every marker variant this rule installed keeps the unnamed premise.
    const std::string unnamedName = unnamedCore.toStdString();
    int32_t variants = 0;
    for (const std::vector<char>& data : poolRuleData(ea.body.overallHashMemory)) {
        const gl::LmvBlobView rec(data.data(), static_cast<int32_t>(data.size()));
        if (!rec.isMarker()) continue;
        if (gl::decodeValueVector(std::vector<int32_t>{ rec.originalImplicationId() },
                ea.body.ruleInterner)[0] != impl) continue;
        ++variants;
        bool keepsUnnamed = false;
        for (int32_t k = 0; k < rec.keyIdCount(); ++k) {
            const std::string element = gl::decodeValueVector(
                std::vector<int32_t>{ rec.keyIdAt(k) }, ea.body.ruleInterner)[0];
            if (gl::extractExpressionSpan(gl::StrSpan(element)).toStdString() == unnamedName)
                keepsUnnamed = true;
        }
        ASSERT_TRUE(keepsUnnamed);
    }
    ASSERT_TRUE(variants > 0);
}

// Gate C (D-747): the regular pass installs route D's
// in3 output marker of row 123 when its added typing names a value another
// premise names, and none when the typing's value occurs nowhere else in the
// derivative key or the marked premise.
TEST(disintegration_allowed, regular_pass_refuses_a_key_with_a_dangling_typing) {
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string head = "(existence26[16,14,4,1,5,6,13,15,9])";
    for (const bool dangling : { false, true }) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        const std::string typing = dangling ? "(in[17,1])" : "(in[9,1])";
        const std::string bound = dangling ? "17" : "";
        const std::vector<std::string> key = { anchor, "(in3[9,10,11,5])", typing,
            "(in3[11,12,13,4])", "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])" };
        const std::string impl =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
            "(>[" + bound + "]" + typing + "(>[12,13](in3[11,12,13,4])(>[15,14](bezEq[1,4,5,6,12,15,9,14])"
            "(>[16](in3[10,15,16,5])(existence26[16,14,4,1,5,6,13,15,9])))))))";
        const int32_t before = countIn3MarkerAt(ea, 2);
        do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ea.body.nameMap, ea.body.ruleInterner, gl::StrSpan(head), 2, gl::StrSpan(impl), gl::StrSpan("main"), 0); } while (false);
        if (dangling) ASSERT_TRUE(countIn3MarkerAt(ea, 2) == before);
        else ASSERT_TRUE(countIn3MarkerAt(ea, 2) > before);
    }
}

// An incubator batch that bans disintegration never serves a marker's
// request: the predicate holds for it alone
// (D-867).
TEST(disintegration_allowed, markers_are_lost_only_in_an_incubator_that_bans_disintegration) {
    gl::ProverParameters p;
    for (const bool incubator : { false, true })
        for (const bool ban : { false, true }) {
            p.incubator_mode = incubator;
            p.ban_disintegration = ban;
            ASSERT_EQ(gl::markersLost(p), incubator && ban);
        }
}

// The rule of operator_relation_rule_installs_output_marker installs its
// output marker in a batch that disintegrates and none in an incubator batch
// that bans disintegration (D-867).
TEST(disintegration_allowed, an_incubator_that_bans_disintegration_installs_no_marker) {
    const std::vector<std::string> key123 = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in3[9,10,11,5])", "(in3[11,12,13,4])",
        "(bezEq[1,4,5,6,12,15,9,14])", "(in3[10,15,16,5])" };
    const std::string head123 = "(existence26[16,14,4,1,5,6,13,15,9])";
    const std::string impl123 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](in3[11,12,13,4])(>[15,14](bezEq[1,4,5,6,12,15,9,14])"
        "(>[16](in3[10,15,16,5])(existence26[16,14,4,1,5,6,13,15,9]))))))";
    for (const bool ban : { false, true }) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.incubator_mode = true;
        ea.parameters.ban_disintegration = ban;
        const std::size_t entriesBefore = poolRuleData((ea.body).overallHashMemory).size();
        const int32_t before = countIn3MarkerAt(ea, 2);
        do { std::vector<gl::StrSpan> _sp; for (const auto& _s : key123) _sp.emplace_back(_s); ea.admissionMarkers.makeNormalizedKeysForAdmission(_sp.data(), static_cast<int32_t>(_sp.size()), ea.body.joinRules, gl::JoinRuleStore::kPoolAll, ((ea.body).nameMap), ((ea.body).ruleInterner), gl::StrSpan(head123), 2, gl::StrSpan(impl123), gl::StrSpan("main"), 0); } while (false);
        if (ban) {
            ASSERT_EQ(countIn3MarkerAt(ea, 2), before);
            ASSERT_EQ(poolRuleData((ea.body).overallHashMemory).size(), entriesBefore);
        } else {
            ASSERT_TRUE(countIn3MarkerAt(ea, 2) > before);
        }
    }
}

TEST(disintegration_allowed, compiled_or_shape_index_stays_synced_and_matches_oracle) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ASSERT_TRUE(ea.definitions.compiledOrIndexSynced());

    // Defined misses for unregistered or non-OR expressions.
    ASSERT_TRUE(ea.definitions.compiledOr(gl::StrSpan("missingOr", 9)) == nullptr);
    ASSERT_TRUE(ea.definitions.compiledOr(gl::StrSpan("", 0)) == nullptr);

    // Build synthetic nested OR and reductions through OrRuleCompiler (tests
    // indexCompiledOr, forEachCompiledOrWithShape, and rebuildCompiledOrIndex).
    const std::vector<std::string> baseOr = { "(zzidxa[u_1])", "!(zzidxb[u_1,u_2])" };
    const std::string innerName = ea.orRuleCompiler.findOrMintOrOperator(baseOr, 2);
    ASSERT_TRUE(ea.definitions.compiledOrIndexSynced());
    const auto* innerEntry = ea.definitions.compiledOr(gl::StrSpan(innerName));
    ASSERT_TRUE(innerEntry != nullptr);
    ASSERT_EQ(innerEntry->leafCount, 2);

    const std::vector<std::string> outerOr = {
        "(" + innerName + "[u_2,u_1])", "(zzidxc[u_1])" };
    const std::string outerName = ea.orRuleCompiler.findOrMintOrOperator(outerOr, 2);
    ASSERT_TRUE(ea.definitions.compiledOrIndexSynced());
    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(ea.definitions.compiledOrIndexSynced());

    // Deterministic shape hash stability and equality for signature vs instance prefix.
    const uint64_t h1 = gl::CompiledDefinitionRegistry::orLeafShapeHash(
        true, true, 2, gl::StrSpan("(zzidxb", 7));
    const uint64_t h2 = gl::CompiledDefinitionRegistry::orLeafShapeHash(
        true, true, 2, gl::StrSpan("(zzidxb", 7));
    const uint64_t h3 = gl::CompiledDefinitionRegistry::orLeafShapeHash(
        false, true, 2, gl::StrSpan("(zzidxb", 7));
    ASSERT_EQ(h1, h2);
    ASSERT_TRUE(h1 != h3);

    const auto* outerEntry = ea.definitions.compiledOr(gl::StrSpan(outerName));
    ASSERT_TRUE(outerEntry != nullptr);
    ASSERT_EQ(outerEntry->leafCount, 3);
    int matchedBuckets = 0;
    ea.definitions.forEachCompiledOrWithShape(outerEntry->leafCount, outerEntry->leafShapeSum,
        [&](const gl::CompiledDefinitionRegistry::CompiledOrEntry& cand) -> bool {
            if (cand.name == outerName) ++matchedBuckets;
            return false;
        });
    ASSERT_EQ(matchedBuckets, 1);

    // Value copy of CompiledDefinitionRegistry keeps intact index without dangling pointers.
    gl::CompiledDefinitionRegistry registryCopy = ea.definitions;
    ASSERT_TRUE(registryCopy.compiledOrIndexSynced());
    ASSERT_TRUE(registryCopy.compiledOr(gl::StrSpan(outerName)) != nullptr);

    // Subset exclusion positive and negative checks on the nested OR via the shape index.
    const std::string subPremOk = "!(zzidxc[9])";
    const std::string subPremWrong = "!(zzidxc[7])";
    const std::string subHead = "(" + innerName + "[7,9])";
    const gl::StrSpan subRunOk[1] = { gl::StrSpan(subPremOk) };
    const gl::StrSpan subRunWrong[1] = { gl::StrSpan(subPremWrong) };
    ASSERT_TRUE(ea.hashRuleClassifier.isSubsetExclusionInstall(subRunOk, 1, gl::StrSpan(subHead)));
    ASSERT_FALSE(ea.hashRuleClassifier.isSubsetExclusionInstall(subRunWrong, 1, gl::StrSpan(subHead)));

    // Oracle check: isOrIntroInstall agrees with flattenRegistryOrLeavesScratch for every OR.
    gl::ScratchArena& sArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    int orVisited = 0;
    ea.definitions.syncStaticImage();
    ea.definitions.forEachCompiledOr([&](const std::string& name, const gl::LogicalEntity& le) -> bool {
        const auto* entry = ea.definitions.staticImage().compiledOr(gl::StrSpan(name));
        const gl::StaticLogicalEntity* staticLe = ea.definitions.staticImage().compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(entry != nullptr && staticLe != nullptr);
        if (entry->leafCount > gl::ExecutionParameters::kMaxReducedOrLeaves) return false;
        ++orVisited;
        gl::ScratchScope scope(sArena);
        gl::StrSpan leaves[gl::ExecutionParameters::kMaxReducedOrLeaves];
        const int32_t leafN = ea.hashRuleClassifier.flattenRegistryOrLeavesScratch(
            *staticLe, staticLe->signature, leaves, gl::ExecutionParameters::kMaxReducedOrLeaves, sArena);
        for (int32_t i = 0; i < leafN; ++i) {
            const gl::StrSpan run[1] = { leaves[i] };
            ASSERT_TRUE(ea.hashRuleClassifier.isOrIntroInstall(run, 1, gl::StrSpan(le.signature)));
        }
        return false;
    });
    ASSERT_TRUE(orVisited >= 3);

    // Rebuild resets and stays synced.
    registryCopy.rebuildCompiledOrIndex();
    ASSERT_TRUE(registryCopy.compiledOrIndexSynced());

    // Desynchronization detection (removed or altered OR entry) + oversized (> kMaxReducedOrLeaves) OR handling.
    auto& rawMap = gl::CompiledDefinitionFixture::compiledExpressions(registryCopy);
    rawMap["zzUnindexedOr"] = gl::LogicalEntity("or",
        { "(zzidxf[u_1])", "(zzidxg[u_1])" }, "(zzUnindexedOr[u_1])", 1);
    ASSERT_FALSE(registryCopy.compiledOrIndexSynced());
    registryCopy.indexCompiledOr("zzUnindexedOr");
    ASSERT_TRUE(registryCopy.compiledOrIndexSynced());

    std::vector<std::string> bigLeaves;
    for (int32_t i = 0; i <= gl::ExecutionParameters::kMaxReducedOrLeaves; ++i)
        bigLeaves.push_back("(zzbig" + std::to_string(i) + "[u_1])");
    rawMap["zzOversizedOr"] = gl::LogicalEntity("or", bigLeaves, "(zzOversizedOr[u_1])", 1);
    ASSERT_FALSE(registryCopy.compiledOrIndexSynced());
    registryCopy.indexCompiledOr("zzOversizedOr");
    ASSERT_TRUE(registryCopy.compiledOrIndexSynced());
    const auto* bigEntry = registryCopy.compiledOr(gl::StrSpan("zzOversizedOr"));
    ASSERT_TRUE(bigEntry != nullptr);
    ASSERT_EQ(bigEntry->leafCount, gl::ExecutionParameters::kMaxReducedOrLeaves + 1);
    bool visitedBigByShape = false;
    registryCopy.forEachCompiledOrWithShape(bigEntry->leafCount, bigEntry->leafShapeSum,
        [&](const gl::CompiledDefinitionRegistry::CompiledOrEntry& e) {
            if (e.name == "zzOversizedOr") { visitedBigByShape = true; return true; }
            return false;
        });
    ASSERT_FALSE(visitedBigByShape);

    rawMap.erase("zzUnindexedOr");
    rawMap.erase("zzOversizedOr");
    ASSERT_FALSE(registryCopy.compiledOrIndexSynced());
    registryCopy.rebuildCompiledOrIndex();
    ASSERT_TRUE(registryCopy.compiledOrIndexSynced());
}

TEST(disintegration_allowed, disint_inert_and_witness_free_fastpaths_match_semantics) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);

    compiled["and991"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(and991[u_1,u_2])", 2);
    compiled["namedAndTest"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(namedAndTest[u_1,u_2])", 2);
    compiled["implication991"] = gl::LogicalEntity("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(implication991[u_1,u_2])", 2);
    compiled["existence991"] = gl::LogicalEntity("existence",
        { "(in[w,u_1])", "(and991[w,u_2])" }, "(existence991[u_1,u_2])", 2);
    compiled["existence992"] = gl::LogicalEntity("existence",
        { "(in[1,u_1])", "(=[1,u_2])" }, "(existence992[u_1,u_2])", 2);
    ea.existenceRuleCompiler.compileExistenceImplications("existence992");
    const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
        { "(zzfpa[u_1])", "(zzfpb[u_1,u_2])" }, 2);
    ea.supportingRuleCompiler.compileDisintegrationPackages();

    const auto& dp = ea.disintegrationProcessor;

    // Positive and negative flat ground-argument atomics are inert; u_ args, wrong arity, uncompiled are not.
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("(in[1,2])"), false));
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("!(in[1,2])"), false));
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("(=[1,2])"), false));
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("!(=[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(in[u_1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(in[1])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(uncompiledOp[1,2])"), false));

    // Positive non-atomics are never inert.
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(and991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(implication991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(existence991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("(" + orName + "[1,2])"), false));

    // Negated numbered conjunction is inert unless acting as an integration premise; named is never inert.
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("!(and991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("!(and991[1,2])"), true));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("!(namedAndTest[1,2])"), false));

    // Negated existence is inert iff its implications list is empty; negated OR/implication are not inert.
    ASSERT_TRUE(dp.isInertForDisintegration(gl::StrSpan("!(existence991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("!(existence992[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("!(implication991[1,2])"), false));
    ASSERT_FALSE(dp.isInertForDisintegration(gl::StrSpan("!(" + orName + "[1,2])"), false));

    // End-to-end disintegrateExpr2 checks across Fast Path A, Fast Path B, and two-pass existence path.
    auto runDisint = [&](const std::string& expr, bool integrationPremise, bool allowOrDisint,
                         bool seedDummyGoal, std::set<std::string>& stmts, std::set<std::string>& impls,
                         std::set<std::string>& ors, int& startIntAfter, int32_t& pendingOrReleases) -> bool {
        gl::Memory mb;
        const auto mainId = mb.nameMap.encode("main");
        if (seedDummyGoal) {
            mb.intToBeProved.assignSet(
                gl::packStatementKey(mb.nameMap.encode("(dummyGoal[1])"), mainId), nullptr, 0);
        }
        const int before = mb.startInt;
        gl::DisintProducts out(&gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1));
        const bool ok = ea.disintegrationProcessor.disintegrateExpr2(
            gl::StrSpan(expr), mb, 0, false, gl::StrSpan("main", 4), out,
            /*trackHistoryLocal=*/false, allowOrDisint,
            nullptr, 0, /*allowOrProbe=*/false, 0, false, -1, false, integrationPremise, false);
        startIntAfter = mb.startInt - before;
        pendingOrReleases = mb.pendingOrReleases.count();
        stmts.clear();
        impls.clear();
        ors.clear();
        out.statements.forEachSorted([&](gl::StrSpan s, gl::StrSpan v) {
            ASSERT_TRUE(gl::equalSpans(v, gl::StrSpan("main", 4)));
            stmts.insert(s.toStdString());
        });
        out.implications.forEachSortedWithSource([&](gl::StrSpan r, gl::StrSpan, gl::StrSpan) {
            impls.insert(r.toStdString());
        });
        out.orSources.forEachSorted([&](gl::StrSpan o, gl::StrSpan) {
            ors.insert(o.toStdString());
        });
        return ok;
    };

    std::set<std::string> stmts, impls, ors;
    int deltaStart = 0;
    int32_t pendingOrs = 0;

    // 1. Atomic ground (Fast Path A) vs atomic with u_ (Fast Path B strips u_).
    ASSERT_TRUE(runDisint("!(in[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "!(in[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());

    ASSERT_TRUE(runDisint("(in[u_1,u_2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "(in[u_1,u_2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());

    // 2. Witness-free AND, implication, OR (Fast Path B).
    ASSERT_TRUE(runDisint("(and991[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "(and991[1,2])", "(in[1,2])", "(=[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());

    ASSERT_TRUE(runDisint("(implication991[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "(implication991[1,2])" }));
    ASSERT_TRUE(ors.empty() && impls.size() == 1);

    ASSERT_TRUE(runDisint("(" + orName + "[1,2])", false, true, true, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "(" + orName + "[1,2])" }));
    ASSERT_TRUE(impls.empty());
    ASSERT_TRUE(ors == std::set<std::string>({ "(" + orName + "[1,2])" }));
    ASSERT_EQ(pendingOrs, 1);

    // 3. Negated numbered conjunction: inert (no cohort release) vs integrationPremise (releases cohort).
    ASSERT_TRUE(runDisint("!(and991[1,2])", false, true, true, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "!(and991[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());
    ASSERT_EQ(pendingOrs, 0);

    ASSERT_TRUE(runDisint("!(and991[1,2])", true, true, true, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "!(and991[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());
    ASSERT_EQ(pendingOrs, 1);

    // 4. Existence-bearing expression still takes two-pass discovery/parking path.
    ASSERT_FALSE(runDisint("(existence991[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "(existence991[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());
    ASSERT_EQ(pendingOrs, 0);

    // 5. Negated empty-implications existence is inert (Fast Path A), while one with implications runs Fast Path B.
    ASSERT_TRUE(runDisint("!(existence991[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_TRUE(stmts == std::set<std::string>({ "!(existence991[1,2])" }));
    ASSERT_TRUE(impls.empty() && ors.empty());

    ASSERT_TRUE(runDisint("!(existence992[1,2])", false, false, false, stmts, impls, ors, deltaStart, pendingOrs));
    ASSERT_EQ(deltaStart, 0);
    ASSERT_EQ(stmts.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(stmts.count("!(existence992[1,2])"), static_cast<std::size_t>(1));
    ASSERT_EQ(impls.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(ors.empty());
}

TEST(disintegration_allowed, exp16_disintegration_helpers_contract) {
    // 1. bindSignatureArgs: 0-arity, 1-arity, and multi-arity bindings.
    gl::StrReplacement pairs[gl::ExecutionParameters::MAX_ARITY];
    const std::string cSig = "(c)", cInst = "(c)";
    ASSERT_EQ(gl::DisintegrationProcessor::bindSignatureArgs(
        gl::StrSpan(cSig), gl::StrSpan(cInst), pairs), 0);
    const std::string pSig = "(P[u_1])", pInst = "(P[u_x])";
    ASSERT_EQ(gl::DisintegrationProcessor::bindSignatureArgs(
        gl::StrSpan(pSig), gl::StrSpan(pInst), pairs), 1);
    ASSERT_TRUE(gl::equalSpans(pairs[0].key, gl::StrSpan("u_1", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[0].value, gl::StrSpan("u_x", 3)));
    const std::string rSig = "(R[u_1,u_2,u_3])", rInst = "(R[u_a,u_b,u_c])";
    ASSERT_EQ(gl::DisintegrationProcessor::bindSignatureArgs(
        gl::StrSpan(rSig), gl::StrSpan(rInst), pairs), 3);
    ASSERT_TRUE(gl::equalSpans(pairs[0].key, gl::StrSpan("u_1", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[0].value, gl::StrSpan("u_a", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[1].key, gl::StrSpan("u_2", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[1].value, gl::StrSpan("u_b", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[2].key, gl::StrSpan("u_3", 3)));
    ASSERT_TRUE(gl::equalSpans(pairs[2].value, gl::StrSpan("u_c", 3)));

    // 2. uPrefixScratch: non-empty, empty, and ScratchScope cursor rewind.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::ScratchArena& sArena = gl::workerStringScratch();
    const gl::ArenaOffset markBefore = sArena.cursor();
    {
        gl::ScratchScope scope(sArena);
        const gl::StrSpan prefixed = gl::DisintegrationProcessor::uPrefixScratch(sArena, gl::StrSpan("it_0"));
        ASSERT_TRUE(gl::equalSpans(prefixed, gl::StrSpan("u_it_0")));
        const gl::StrSpan emptyPrefixed = gl::DisintegrationProcessor::uPrefixScratch(sArena, gl::StrSpan());
        ASSERT_TRUE(gl::equalSpans(emptyPrefixed, gl::StrSpan("u_")));
    }
    ASSERT_EQ(sArena.cursor(), markBefore);

    // 3. maxOriginsCap: standard mode vs compressor mode.
    const bool savedCompressorMode = ana.parameters.compressor_mode;
    const int savedMaxOrigins = ana.parameters.max_origin_per_expr;
    const int savedCompMaxOrigins = ana.parameters.compressor_max_origins_per_expr;
    ana.parameters.max_origin_per_expr = 3;
    ana.parameters.compressor_max_origins_per_expr = 17;
    ana.parameters.compressor_mode = false;
    ASSERT_EQ(gl::tests::DisintegrationProcessorFixture::maxOriginsCap(ana.disintegrationProcessor), 3);
    ana.parameters.compressor_mode = true;
    ASSERT_EQ(gl::tests::DisintegrationProcessorFixture::maxOriginsCap(ana.disintegrationProcessor), 17);
    ana.parameters.compressor_mode = savedCompressorMode;
    ana.parameters.max_origin_per_expr = savedMaxOrigins;
    ana.parameters.compressor_max_origins_per_expr = savedCompMaxOrigins;

    // 4. emitDisintOrigin: history gates, toMailOut split, and per-key cap enforcement.
    const bool savedTrackHistory = ana.parameters.trackHistory;
    const bool savedGlobalHistory = gl::history_mode::enabled();
    gl::history_mode::setEnabled(true);
    ana.parameters.max_origin_per_expr = 1;
    ana.parameters.compressor_mode = false;
    {
        gl::Memory mb;
        const std::string targetExpr = "(in[1,2])";
        const std::string depA = "(in[1,3])";
        const std::string depB = "(in[1,4])";
        const gl::StrSpan exprSpan(targetExpr);
        const gl::StrSpan mainSpan("main", 4);
        const gl::OriginDep dA[1] = { { gl::StrSpan(depA), mainSpan } };
        const gl::OriginDep dB[1] = { { gl::StrSpan(depB), mainSpan } };

        // 4a. trackHistoryLocal == false -> no-op.
        ana.parameters.trackHistory = true;
        gl::tests::DisintegrationProcessorFixture::emitDisintOrigin(
            ana.disintegrationProcessor, mb, exprSpan, mainSpan, gl::OriginTag::expansion,
            dA, 1, /*trackHistoryLocal=*/false, /*recordCapture=*/true, /*toMailOut=*/true);
        ASSERT_EQ(mb.exprOriginMap.count(), 0);
        ASSERT_EQ(mb.mailOut.origins_.count(), 0);
        ASSERT_FALSE(mb.mailOutPending);

        // 4b. parameters.trackHistory == false -> no-op even when trackHistoryLocal is true.
        ana.parameters.trackHistory = false;
        gl::tests::DisintegrationProcessorFixture::emitDisintOrigin(
            ana.disintegrationProcessor, mb, exprSpan, mainSpan, gl::OriginTag::expansion,
            dA, 1, /*trackHistoryLocal=*/true, /*recordCapture=*/true, /*toMailOut=*/true);
        ASSERT_EQ(mb.exprOriginMap.count(), 0);
        ASSERT_EQ(mb.mailOut.origins_.count(), 0);
        ASSERT_FALSE(mb.mailOutPending);

        // 4c. toMailOut == false -> records only into exprOriginMap.
        ana.parameters.trackHistory = true;
        gl::tests::DisintegrationProcessorFixture::emitDisintOrigin(
            ana.disintegrationProcessor, mb, exprSpan, mainSpan, gl::OriginTag::expansion,
            dA, 1, /*trackHistoryLocal=*/true, /*recordCapture=*/false, /*toMailOut=*/false);
        int64_t coldKey = 0;
        ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, exprSpan, mainSpan, coldKey));
        ASSERT_EQ(mb.exprOriginMap.runLen(mb.exprOriginMap.lookup(coldKey)), 1);
        ASSERT_EQ(mb.mailOut.origins_.count(), 0);
        ASSERT_FALSE(mb.mailOutPending);

        // 4d. Cap enforcement (cap == 1): second non-equality origin on same key is dropped on exprOriginMap,
        // while first mailOut write (toMailOut == true) populates mailOut.origins_ once and caps the next.
        const std::string exprTwo = "(in[5,6])";
        const gl::StrSpan exprTwoSpan(exprTwo);
        gl::tests::DisintegrationProcessorFixture::emitDisintOrigin(
            ana.disintegrationProcessor, mb, exprTwoSpan, mainSpan, gl::OriginTag::disintegration,
            dA, 1, /*trackHistoryLocal=*/true, /*recordCapture=*/true, /*toMailOut=*/true);
        gl::tests::DisintegrationProcessorFixture::emitDisintOrigin(
            ana.disintegrationProcessor, mb, exprTwoSpan, mainSpan, gl::OriginTag::disintegration,
            dB, 1, /*trackHistoryLocal=*/true, /*recordCapture=*/false, /*toMailOut=*/true);
        int64_t coldKeyTwo = 0;
        int64_t mailKeyTwo = 0;
        ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, exprTwoSpan, mainSpan, coldKeyTwo));
        ASSERT_TRUE(gl::lookupOriginKey(mb.mailOutInterner, exprTwoSpan, mainSpan, mailKeyTwo));
        ASSERT_EQ(mb.exprOriginMap.runLen(mb.exprOriginMap.lookup(coldKeyTwo)), 1);
        ASSERT_EQ(mb.mailOut.origins_.runLen(mb.mailOut.origins_.lookup(mailKeyTwo)), 1);
        ASSERT_TRUE(mb.mailOutPending);
    }
    ana.parameters.trackHistory = savedTrackHistory;
    ana.parameters.max_origin_per_expr = savedMaxOrigins;
    ana.parameters.compressor_mode = savedCompressorMode;
    gl::history_mode::setEnabled(savedGlobalHistory);
}

TEST(disintegration_allowed, exp26_disintegration_refactor_contract) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["namedAnd26"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(namedAnd26[u_1,u_2])", 2);
    compiled["and26"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(and26[u_1,u_2])", 2);
    compiled["existence26Empty"] = gl::LogicalEntity("existence",
        { "(in[w,u_1])", "(and26[w,u_2])" }, "(existence26Empty[u_1,u_2])", 2);
    compiled["existence26"] = gl::LogicalEntity("existence",
        { "(in[1,u_1])", "(=[1,u_2])" }, "(existence26[u_1,u_2])", 2);
    ea.existenceRuleCompiler.compileExistenceImplications("existence26");
    compiled["andHypo26"] = gl::LogicalEntity("and",
        { "(=[u_1,u_2])", "(=[u_2,u_3])" }, "(andHypo26[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    // 1. Inline disintegrateExprCore2 forwarding across hit < 0 positive atomic,
    // negated compiled existence, and negated named conjunction.
    gl::ScratchArena& gArena = gl::workerGenScratch();
    gl::ScratchArena& sArena = gl::workerStringScratch();
    {
        gl::Memory mb;
        gl::WorkInstruction emptyInst(&gArena);
        gl::CollectedArena collected(&gArena);
        gl::NewVarStore newVars(&gArena);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            ea.disintegrationProcessor, gl::StrSpan("(in[1,2])"), emptyInst, mb, 0,
            collected, newVars, gl::StrSpan("main", 4), /*trackHistoryLocal=*/false);
        std::set<std::string> keys;
        collected.forEachKey([&](gl::StrSpan k) { keys.insert(k.toStdString()); });
        ASSERT_TRUE(keys == std::set<std::string>({ "(in[1,2])" }));
    }
    {
        gl::Memory mb;
        gl::WorkInstruction emptyInst(&gArena);
        gl::CollectedArena collected(&gArena);
        gl::NewVarStore newVars(&gArena);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            ea.disintegrationProcessor, gl::StrSpan("!(existence26[1,2])"), emptyInst, mb, 0,
            collected, newVars, gl::StrSpan("main", 4), /*trackHistoryLocal=*/false);
        std::set<std::string> keys;
        std::set<std::string> impls;
        collected.forEachKey([&](gl::StrSpan k) {
            keys.insert(k.toStdString());
            collected.forImpls(k, [&](gl::StrSpan r, gl::StrSpan) { impls.insert(r.toStdString()); });
        });
        ASSERT_EQ(keys.size(), static_cast<std::size_t>(2));
        ASSERT_EQ(keys.count("!(existence26[1,2])"), static_cast<std::size_t>(1));
        ASSERT_EQ(impls.size(), static_cast<std::size_t>(1));
    }
    {
        gl::Memory mb;
        gl::WorkInstruction emptyInst(&gArena);
        gl::CollectedArena collected(&gArena);
        gl::NewVarStore newVars(&gArena);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            ea.disintegrationProcessor, gl::StrSpan("!(namedAnd26[1,2])"), emptyInst, mb, 0,
            collected, newVars, gl::StrSpan("main", 4), /*trackHistoryLocal=*/false);
        std::set<std::string> keys;
        std::set<std::string> impls;
        collected.forEachKey([&](gl::StrSpan k) {
            keys.insert(k.toStdString());
            collected.forImpls(k, [&](gl::StrSpan r, gl::StrSpan) { impls.insert(r.toStdString()); });
        });
        ASSERT_TRUE(keys == std::set<std::string>({ "!(namedAnd26[1,2])" }));
        ASSERT_EQ(impls.size(), static_cast<std::size_t>(2));
    }
    {
        gl::Memory mb;
        gl::WorkInstruction emptyInst(&gArena);
        gl::CollectedArena collected(&gArena);
        gl::NewVarStore newVars(&gArena);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            ea.disintegrationProcessor, gl::StrSpan("!(existence26Empty[1,2])"), emptyInst, mb, 0,
            collected, newVars, gl::StrSpan("main", 4), /*trackHistoryLocal=*/false);
        gl::tests::DisintegrationProcessorFixture::disintegrateExprCore2(
            ea.disintegrationProcessor, gl::StrSpan("!(and26[1,2])"), emptyInst, mb, 0,
            collected, newVars, gl::StrSpan("main", 4), /*trackHistoryLocal=*/false);
        std::set<std::string> keys;
        std::set<std::string> impls;
        collected.forEachKey([&](gl::StrSpan k) {
            keys.insert(k.toStdString());
            collected.forImpls(k, [&](gl::StrSpan r, gl::StrSpan) { impls.insert(r.toStdString()); });
        });
        ASSERT_TRUE(keys == std::set<std::string>({ "!(existence26Empty[1,2])", "!(and26[1,2])" }));
        ASSERT_TRUE(impls.empty());
    }

    // 2. Inline DisintegrationProcessor::uPrefixScratch delegates to gl::uPrefixScratch cleanly.
    const gl::ArenaOffset markBefore = sArena.cursor();
    {
        gl::ScratchScope scope(sArena);
        ASSERT_TRUE(gl::equalSpans(
            gl::DisintegrationProcessor::uPrefixScratch(sArena, gl::StrSpan("tok_9")),
            gl::StrSpan("u_tok_9")));
        ASSERT_TRUE(gl::equalSpans(
            gl::DisintegrationProcessor::uPrefixScratch(sArena, gl::StrSpan()),
            gl::StrSpan("u_")));
    }
    ASSERT_EQ(sArena.cursor(), markBefore);

    // 3. collectExprTokens matches bracket argument tokens on atomic and nested quantified expressions.
    std::vector<std::string> atomicToks;
    gl::collectExprTokens(gl::StrSpan("(P[w0,w1,7])"), [&](const gl::StrSpan& tok) {
        atomicToks.push_back(tok.toStdString());
    });
    ASSERT_TRUE(atomicToks == std::vector<std::string>({ "w0", "w1", "7" }));

    std::vector<std::string> quantToks;
    gl::collectExprTokens(gl::StrSpan("(>[x](in[x,S])(Q[x,w0]))"), [&](const gl::StrSpan& tok) {
        quantToks.push_back(tok.toStdString());
    });
    ASSERT_TRUE(quantToks == std::vector<std::string>({ "x", "x", "S", "x", "w0" }));
    ASSERT_TRUE(std::find(quantToks.begin(), quantToks.end(), "Q") == quantToks.end());

    std::vector<std::string> emptyToks;
    gl::collectExprTokens(gl::StrSpan("(c)"), [&](const gl::StrSpan& tok) { emptyToks.push_back(tok.toStdString()); });
    gl::collectExprTokens(gl::StrSpan("(P[])"), [&](const gl::StrSpan& tok) { emptyToks.push_back(tok.toStdString()); });
    ASSERT_TRUE(emptyToks.empty());
}

TEST(disint_cluster2a, flat_ground_atom_and_span_helpers) {
    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchArena& strArena = gl::workerStringScratch();
    using Fixture = gl::tests::DisintegrationProcessorFixture;

    // 1. copySpanScratch: non-empty copy + empty zero-bump copy.
    {
        gl::ScratchScope scope(strArena);
        const gl::ArenaOffset beforeEmpty = strArena.cursor();
        const gl::ScratchString emptyCopy = Fixture::copySpanScratch(strArena, gl::StrSpan());
        ASSERT_TRUE(emptyCopy.empty());
        ASSERT_EQ(strArena.cursor(), beforeEmpty);
        const gl::ScratchString textCopy = Fixture::copySpanScratch(strArena, gl::StrSpan("(in[1,2])"));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(textCopy), gl::StrSpan("(in[1,2])")));
    }

    // 2. sortOriginDeps: expression ordering, validity tie-break, and empty range.
    {
        gl::OriginDep emptyDeps[1] = { { gl::StrSpan("a", 1), gl::StrSpan("main", 4) } };
        Fixture::sortOriginDeps(emptyDeps, emptyDeps);
        gl::OriginDep deps[3] = {
            { gl::StrSpan("(b[1])", 6), gl::StrSpan("main_z", 6) },
            { gl::StrSpan("(a[1])", 6), gl::StrSpan("main", 4) },
            { gl::StrSpan("(b[1])", 6), gl::StrSpan("main_a", 6) }
        };
        Fixture::sortOriginDeps(deps, deps + 3);
        ASSERT_TRUE(gl::equalSpans(deps[0].original, gl::StrSpan("(a[1])")));
        ASSERT_TRUE(gl::equalSpans(deps[1].validity, gl::StrSpan("main_a")));
        ASSERT_TRUE(gl::equalSpans(deps[2].validity, gl::StrSpan("main_z")));
    }

    // 3. parseFlatGroundAtom: positive, zero-arg, negated gating, and malformed rejections.
    {
        bool neg = false;
        gl::StrSpan core;
        int32_t argCount = -1;
        const std::string posAtom = "(P[a,b])";
        ASSERT_TRUE(Fixture::parseFlatGroundAtom(gl::StrSpan(posAtom), false, neg, core, argCount));
        ASSERT_FALSE(neg);
        ASSERT_TRUE(gl::equalSpans(core, gl::StrSpan("P", 1)));
        ASSERT_EQ(argCount, 2);

        const std::string zeroArgAtom = "(P[])";
        ASSERT_TRUE(Fixture::parseFlatGroundAtom(gl::StrSpan(zeroArgAtom), false, neg, core, argCount));
        ASSERT_EQ(argCount, 0);

        const std::string negAtom = "!(P[a,b])";
        ASSERT_TRUE(Fixture::parseFlatGroundAtom(gl::StrSpan(negAtom), true, neg, core, argCount));
        ASSERT_TRUE(neg);
        ASSERT_TRUE(gl::equalSpans(core, gl::StrSpan("P", 1)));
        ASSERT_EQ(argCount, 2);

        const std::string longAtom = "(LongPredicate26[a,b])";
        ASSERT_TRUE(Fixture::parseFlatGroundAtom(gl::StrSpan(longAtom), false, neg, core, argCount));
        ASSERT_FALSE(neg);
        ASSERT_TRUE(gl::equalSpans(core, gl::StrSpan("LongPredicate26", 15)));
        ASSERT_EQ(argCount, 2);

        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("!(P[a,b])"), false, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("ab"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("(P[a, b])"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("(P[u_a])"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("(P[a,,b])"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("(P[a,])"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("((P[a]))"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("(P[a][b])"), true, neg, core, argCount));
        ASSERT_FALSE(Fixture::parseFlatGroundAtom(gl::StrSpan("([a])"), true, neg, core, argCount));
    }

    // 4. textNamesAnyTokenInSet: null, empty, hit, miss, and core exclusion.
    {
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::BytesKeyStore> names(&genArena, &dirty);
        ASSERT_FALSE(Fixture::textNamesAnyTokenInSet(gl::StrSpan("(P[w0,1])"), nullptr));
        ASSERT_FALSE(Fixture::textNamesAnyTokenInSet(gl::StrSpan("(P[w0,1])"), &names));
        names.mint(gl::StrSpan("w0"));
        names.mint(gl::StrSpan("P"));
        ASSERT_TRUE(Fixture::textNamesAnyTokenInSet(gl::StrSpan("(P[w0,1])"), &names));
        ASSERT_FALSE(Fixture::textNamesAnyTokenInSet(gl::StrSpan("(P[x,1])"), &names));
    }

    // 5. instructionHasExistenceEntity: empty, non-existence, existence, and counterexample.
    {
        gl::WorkInstruction emptyInst(&genArena);
        ASSERT_FALSE(Fixture::instructionHasExistenceEntity(emptyInst));

        gl::WorkInstruction nonExInst(&genArena);
        const int32_t s0 = nonExInst.elemMark();
        nonExInst.addElement(gl::StrSpan("(in[1,2])"));
        nonExInst.commitEntity(gl::StrSpan("and"), gl::StrSpan("(and1[1,2])"), gl::StrSpan(), 2, s0);
        ASSERT_FALSE(Fixture::instructionHasExistenceEntity(nonExInst));

        gl::WorkInstruction exInst(&genArena);
        const int32_t s1 = exInst.elemMark();
        exInst.addElement(gl::StrSpan("(in[w,1])"));
        exInst.commitEntity(gl::StrSpan("existence"), gl::StrSpan("(ex1[1])"), gl::StrSpan(), 1, s1);
        ASSERT_TRUE(Fixture::instructionHasExistenceEntity(exInst));

        gl::WorkInstruction ceInst(&genArena);
        const int32_t s2 = ceInst.elemMark();
        ceInst.addElement(gl::StrSpan("(in[w,1])"));
        ceInst.commitEntity(gl::StrSpan("counterexample"), gl::StrSpan("(ce1[1])"), gl::StrSpan(), 1, s2);
        ASSERT_TRUE(Fixture::instructionHasExistenceEntity(ceInst));
    }
}

TEST(disint_cluster2a, witness_substitution_and_scope_helpers) {
    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchArena& strArena = gl::workerStringScratch();
    using Fixture = gl::tests::DisintegrationProcessorFixture;

    gl::WitnessMetaStore witnesses(genArena, 0, false);
    const int32_t slot1 = witnesses.append(
        gl::TemporaryWitnessKind::Algebra, 0, 0, 0, gl::StrSpan("(ex1[1])"), 0, -1);
    const int32_t slot2 = witnesses.append(
        gl::TemporaryWitnessKind::Integration, 0, slot1, 1, gl::StrSpan("(ex2[1])"), 0, 0);
    int nextPermanent = 10;
    const gl::StrSpan perm1 = witnesses.materialize(slot1, 0, nextPermanent);
    const std::string tok1 = witnesses.token(slot1).toStdString();
    const std::string tok2 = witnesses.token(slot2).toStdString();
    const std::string perm1Str = perm1.toStdString();

    // 1. substitutePermanentWitnesses: strips u_, substitutes materialized slot1 (deduped), leaves slot2.
    {
        gl::ScratchScope scope(strArena);
        const std::string raw = "(P[u_" + tok1 + "," + tok1 + "," + tok2 + "])";
        const gl::ScratchString sub = Fixture::substitutePermanentWitnesses(
            strArena, witnesses, gl::StrSpan(raw));
        const std::string expected = "(P[" + perm1Str + "," + perm1Str + "," + tok2 + "])";
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(sub), gl::StrSpan(expected)));
    }

    // 2. populateVarIdOfSlot: zero count and two populated slots.
    {
        gl::NewVarStore defs(&genArena);
        int32_t idsZero[1] = { -1 };
        Fixture::populateVarIdOfSlot(witnesses, defs, 0, idsZero);
        ASSERT_EQ(idsZero[0], 0);
        defs.addElement(gl::StrSpan(tok1), gl::StrSpan("(in[" + tok1 + ",N])"));
        defs.addElement(gl::StrSpan(tok2), gl::StrSpan("(in[" + tok2 + ",N])"));
        int32_t ids[3] = { -1, -1, -1 };
        Fixture::populateVarIdOfSlot(witnesses, defs, 2, ids);
        ASSERT_EQ(ids[0], 0);
        ASSERT_EQ(ids[1], defs.lookupVar(gl::StrSpan(tok1)));
        ASSERT_EQ(ids[2], defs.lookupVar(gl::StrSpan(tok2)));
    }

    // 3. ownScopeAncestorSlot: null, unflagged, self, and parent.
    {
        const uint8_t none[3] = { 0, 0, 0 };
        const uint8_t selfFlag[3] = { 0, 0, 1 };
        const uint8_t parentFlag[3] = { 0, 1, 0 };
        ASSERT_EQ(Fixture::ownScopeAncestorSlot(witnesses, nullptr, slot2), 0);
        ASSERT_EQ(Fixture::ownScopeAncestorSlot(witnesses, none, slot2), 0);
        ASSERT_EQ(Fixture::ownScopeAncestorSlot(witnesses, selfFlag, slot2), slot2);
        ASSERT_EQ(Fixture::ownScopeAncestorSlot(witnesses, parentFlag, slot2), slot1);
    }

    // 4. walkUnadmittedAncestorChain: empty walks, top-down order, and early predicate stop.
    {
        const int32_t slot3 = witnesses.append(
            gl::TemporaryWitnessKind::Integration, 0, slot2, 2, gl::StrSpan("(ex3[1])"), 0, 0);
        std::vector<int32_t> emptyZero;
        Fixture::walkUnadmittedAncestorChain(witnesses, genArena, 0,
            [](int32_t) { return true; },
            [&](int32_t cur) { emptyZero.push_back(cur); });
        ASSERT_TRUE(emptyZero.empty());

        std::vector<int32_t> emptyStopped;
        Fixture::walkUnadmittedAncestorChain(witnesses, genArena, slot3,
            [&](int32_t cur) { return cur != slot3; },
            [&](int32_t cur) { emptyStopped.push_back(cur); });
        ASSERT_TRUE(emptyStopped.empty());

        std::vector<int32_t> visited;
        Fixture::walkUnadmittedAncestorChain(witnesses, genArena, slot3,
            [&](int32_t cur) { return cur != slot1; },
            [&](int32_t cur) { visited.push_back(cur); });
        ASSERT_TRUE(visited == std::vector<int32_t>({ slot2, slot3 }));
    }

    // 5. emitDisintPublishedFiltered: skipProducts, namedValueNames, includeUnconditional, and callbacks.
    {
        gl::CollectedArena collected(&genArena);
        collected.ensureKey(gl::StrSpan("(keep[1])"));
        collected.markOrSource(gl::StrSpan("(keep[1])"));
        collected.markUnconditionalOrdis(gl::StrSpan("(keep[1])"));
        collected.insertImpl(gl::StrSpan("(keep[1])"), gl::StrSpan("(>[](in[1,2])(=[1,2]))"), gl::StrSpan("main"));
        collected.ensureKey(gl::StrSpan("(skip[2])"));
        collected.ensureKey(gl::StrSpan("(drop[nv0])"));

        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::BytesKeyStore> skipSet(&genArena, &dirty);
        skipSet.mint(gl::StrSpan("(skip[2])"));
        gl::ColdHashSet<gl::BytesKeyStore> namedSet(&genArena, &dirty);
        namedSet.mint(gl::StrSpan("nv0"));

        gl::DisintProducts out(&genArena);
        std::vector<std::string> allKeys, emittedStmts, emittedRules;
        Fixture::emitDisintPublishedFiltered(collected, gl::StrSpan("main"), out,
            /*includeUnconditional=*/false, &skipSet, &namedSet,
            [&](gl::StrSpan k) { allKeys.push_back(k.toStdString()); },
            [&](gl::StrSpan s) { emittedStmts.push_back(s.toStdString()); },
            [&](gl::StrSpan r) { emittedRules.push_back(r.toStdString()); });
        ASSERT_EQ(allKeys.size(), static_cast<std::size_t>(3));
        ASSERT_TRUE(emittedStmts == std::vector<std::string>({ "(keep[1])" }));
        ASSERT_EQ(emittedRules.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(out.statements.count(), 1);
        ASSERT_EQ(out.orSources.count(), 1);
        ASSERT_EQ(out.unconditionalOrdis.count(), 0);
        ASSERT_EQ(out.implications.count(), 1);

        gl::DisintProducts outUncond(&genArena);
        Fixture::emitDisintPublishedFiltered(collected, gl::StrSpan("main"), outUncond,
            /*includeUnconditional=*/true, &skipSet, &namedSet,
            [](gl::StrSpan) {}, [](gl::StrSpan) {}, [](gl::StrSpan) {});
        ASSERT_EQ(outUncond.unconditionalOrdis.count(), 1);
    }
}

TEST(disint_cluster2a, contraposition_walk_and_or_helpers) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const bool savedTrack = ea.parameters.trackHistory;
    ea.parameters.trackHistory = true;
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["impSrc26"] = gl::LogicalEntity("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(impSrc26[u_1,u_2])", 2);
    compiled["impRev26"] = gl::LogicalEntity("implication",
        { "!(=[u_1,u_2])", "!(in[u_1,u_2])" }, "(impRev26[u_1,u_2])", 2);
    gl::LogicalEntity owner("implication", { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(ownerContra26[u_1,u_2])", 2);
    owner.supportingImplications.push_back("(impSrc26[u_1,u_2])");
    gl::ContrapositionTemplate contra;
    contra.sources.push_back("(impSrc26[u_1,u_2])");
    contra.sourceRule = "(impSrc26[u_1,u_2])";
    contra.reverseRule = "(impRev26[u_1,u_2])";
    owner.contrapositives.push_back(contra);
    compiled["ownerContra26"] = owner;
    compiled["impSrc26B"] = gl::LogicalEntity("implication",
        { "(=[u_1,u_2])", "(in[u_1,u_2])" }, "(impSrc26B[u_1,u_2])", 2);
    compiled["impGroup26"] = gl::LogicalEntity("implication",
        { "(=[u_1,u_2])", "(in[u_1,u_2])" }, "(impGroup26[u_1,u_2])", 2);
    compiled["impGroupRev26"] = gl::LogicalEntity("implication",
        { "!(=[u_1,u_2])", "!(in[u_1,u_2])" }, "(impGroupRev26[u_1,u_2])", 2);
    compiled["impDeepLeaf26"] = gl::LogicalEntity("implication",
        { "!(in[u_1,u_2])", "!(=[u_1,u_2])" }, "(impDeepLeaf26[u_1,u_2])", 2);
    gl::LogicalEntity impNestedMid("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(impNestedMid26[u_1,u_2])", 2);
    impNestedMid.supportingImplications.push_back("(impDeepLeaf26[u_1,u_2])");
    compiled["impNestedMid26"] = impNestedMid;
    gl::LogicalEntity impComp("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(impComp26[u_1,u_2])", 2);
    impComp.supportingImplications.push_back("(impDeepLeaf26[u_1,u_2])");
    compiled["impComp26"] = impComp;
    gl::LogicalEntity ownerComplex("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(ownerComplex26[u_1,u_2])", 2);
    ownerComplex.supportingImplications.push_back("(impNestedMid26[u_1,u_2])");
    ownerComplex.composedSupportingImplications.push_back("(impComp26[u_1,u_2])");
    gl::ContrapositionTemplate groupContra;
    groupContra.sources.push_back("(impSrc26[u_1,u_2])");
    groupContra.sources.push_back("(impSrc26B[u_1,u_2])");
    groupContra.sourceRule = "(impGroup26[u_1,u_2])";
    groupContra.reverseRule = "(impGroupRev26[u_1,u_2])";
    ownerComplex.contrapositives.push_back(groupContra);
    compiled["ownerComplex26"] = ownerComplex;
    gl::LogicalEntity ownerMismatch("implication",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(ownerMismatch26[u_1,u_2])", 2);
    ownerMismatch.supportingImplications.push_back("(impNestedMid26[u_1,u_2])");
    compiled["ownerMismatch26"] = ownerMismatch;
    compiled["ownerEmpty26"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(ownerEmpty26[u_1,u_2])", 2);
    compiled["orIntro26"] = gl::LogicalEntity("or",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(orIntro26[u_1,u_2])", 2);
    compiled["or998"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])" }, "(or998[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    ea.orRuleCompiler.compileOrSymmetry("or998");
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchArena& strArena = gl::workerStringScratch();
    using Fixture = gl::tests::DisintegrationProcessorFixture;

    // 1. collectContrapositionWalk: empty owner no-op, leanKeys=true, and leanKeys=false.
    {
        gl::CollectedArena emptyCollected(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerEmpty26[u_a,u_b])"), gl::StrSpan("(ownerEmpty26[a,b])"),
            nullptr, emptyCollected, gl::StrSpan(), false, true);
        int32_t emptyKeys = 0;
        emptyCollected.forEachKey([&](gl::StrSpan) { ++emptyKeys; });
        ASSERT_EQ(emptyKeys, 0);

        gl::CollectedArena leanCollected(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerContra26[u_a,u_b])"), gl::StrSpan("(ownerContra26[a,b])"),
            nullptr, leanCollected, gl::StrSpan(), false, true);
        int32_t leanImpls = 0;
        leanCollected.forEachKey([&](gl::StrSpan k) {
            leanCollected.forImpls(k, [&](gl::StrSpan, gl::StrSpan) { ++leanImpls; });
        });
        ASSERT_TRUE(leanCollected.isEnsured(gl::StrSpan("(impSrc26[a,b])")));
        ASSERT_TRUE(leanCollected.isEnsured(gl::StrSpan("(impRev26[a,b])")));
        ASSERT_EQ(leanImpls, 0);

        gl::Memory mb;
        gl::CollectedArena fullCollected(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerContra26[u_a,u_b])"), gl::StrSpan("(ownerContra26[a,b])"),
            &mb, fullCollected, gl::StrSpan("main"), true, false);
        int32_t fullImpls = 0;
        fullCollected.forEachKey([&](gl::StrSpan k) {
            fullCollected.forImpls(k, [&](gl::StrSpan, gl::StrSpan) { ++fullImpls; });
        });
        ASSERT_TRUE(fullCollected.isEnsured(gl::StrSpan("(impSrc26[a,b])")));
        ASSERT_TRUE(fullCollected.isEnsured(gl::StrSpan("(impRev26[a,b])")));
        ASSERT_EQ(fullImpls, 2);
        ASSERT_TRUE(mb.exprOriginMap.count() > 0);

        // Multi-source contrapositive (implicationGrouping), composedSupportingImplications
        // (implicationComposition), and nested depth > 1 frame push/pop.
        gl::Memory mbComplex;
        gl::CollectedArena complexCollected(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerComplex26[u_a,u_b])"), gl::StrSpan("(ownerComplex26[a,b])"),
            &mbComplex, complexCollected, gl::StrSpan("main"), true, false);
        ASSERT_TRUE(complexCollected.isEnsured(gl::StrSpan("(impComp26[a,b])")));
        ASSERT_TRUE(complexCollected.isEnsured(gl::StrSpan("(impDeepLeaf26[a,b])")));
        ASSERT_TRUE(complexCollected.isEnsured(gl::StrSpan("(impGroup26[a,b])")));
        ASSERT_TRUE(complexCollected.isEnsured(gl::StrSpan("(impGroupRev26[a,b])")));
        int64_t compKey = 0;
        const std::string compExpanded = gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "(in[u_a,u_b])" }, "(=[u_a,u_b])");
        ASSERT_TRUE(gl::lookupOriginKey(mbComplex.originInterner, gl::StrSpan(compExpanded),
            gl::StrSpan("main"), compKey));
        bool sawComposition = false;
        const auto compRun = mbComplex.exprOriginMap.lookup(compKey);
        for (int32_t ri = 0; ri < mbComplex.exprOriginMap.runLen(compRun); ++ri) {
            if (mbComplex.exprOriginMap.recordAt(compRun, ri).first == gl::OriginTag::implicationComposition)
                sawComposition = true;
        }
        ASSERT_TRUE(sawComposition);
        int64_t groupKey = 0;
        const std::string groupExpanded = gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "(=[u_a,u_b])" }, "(in[u_a,u_b])");
        ASSERT_TRUE(gl::lookupOriginKey(mbComplex.originInterner, gl::StrSpan(groupExpanded),
            gl::StrSpan("main"), groupKey));
        bool sawGrouping = false;
        const auto groupRun = mbComplex.exprOriginMap.lookup(groupKey);
        for (int32_t ri = 0; ri < mbComplex.exprOriginMap.runLen(groupRun); ++ri) {
            if (mbComplex.exprOriginMap.recordAt(groupRun, ri).first == gl::OriginTag::implicationGrouping)
                sawGrouping = true;
        }
        ASSERT_TRUE(sawGrouping);

        gl::CollectedArena nestedLean(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerComplex26[u_a,u_b])"), gl::StrSpan("(ownerComplex26[a,b])"),
            nullptr, nestedLean, gl::StrSpan(), false, true);
        ASSERT_TRUE(nestedLean.isEnsured(gl::StrSpan("(impComp26[a,b])")));
        ASSERT_TRUE(nestedLean.isEnsured(gl::StrSpan("(impDeepLeaf26[a,b])")));
        ASSERT_TRUE(nestedLean.isEnsured(gl::StrSpan("(impGroup26[a,b])")));
        ASSERT_TRUE(nestedLean.isEnsured(gl::StrSpan("(impGroupRev26[a,b])")));

        // Lean mode stops descending when prepared != addMissingUScratch(compact).
        gl::CollectedArena mismatchLean(&genArena);
        Fixture::collectContrapositionWalk(ea.disintegrationProcessor,
            gl::StrSpan("(ownerMismatch26[a,b])"), gl::StrSpan("(ownerMismatch26[a,b])"),
            nullptr, mismatchLean, gl::StrSpan(), false, true);
        ASSERT_TRUE(mismatchLean.isEnsured(gl::StrSpan("(impNestedMid26[a,b])")));
        ASSERT_FALSE(mismatchLean.isEnsured(gl::StrSpan("(impDeepLeaf26[a,b])")));
    }

    // 2. emitOrIntroductionRules: non-OR no-op, lazy-strip raw dep, and already-clean dep.
    {
        gl::Memory mb;
        gl::CollectedArena collected(&genArena);
        gl::ScratchScope scope(strArena);
        const std::string nonOrPremStr = "(in[u_1,u_2])";
        const gl::StrSpan nonOrPrem[1] = { gl::StrSpan(nonOrPremStr) };
        Fixture::emitOrIntroductionRules(ea.disintegrationProcessor, mb, collected,
            gl::StrSpan("(impSrc26[1,2])"), nonOrPrem, 1, gl::StrSpan("main"),
            gl::StrSpan("(impSrc26[1,2])"), true, true, strArena);
        ASSERT_EQ(mb.exprOriginMap.count(), 0);

        const std::string orPremStr = "(orIntro26[1,2])";
        const gl::StrSpan orPrem[1] = { gl::StrSpan(orPremStr) };
        Fixture::emitOrIntroductionRules(ea.disintegrationProcessor, mb, collected,
            gl::StrSpan("(impSrc26[1,2])"), orPrem, 1, gl::StrSpan("main"),
            gl::StrSpan("(impSrc26[u_1,u_2])"), false, true, strArena);
        int32_t introCount = 0;
        collected.forImpls(gl::StrSpan("(impSrc26[1,2])"), [&](gl::StrSpan, gl::StrSpan) { ++introCount; });
        ASSERT_EQ(introCount, 2);
        ASSERT_EQ(mb.exprOriginMap.count(), 2);

        gl::Memory mbClean;
        gl::CollectedArena collectedClean(&genArena);
        Fixture::emitOrIntroductionRules(ea.disintegrationProcessor, mbClean, collectedClean,
            gl::StrSpan("(impSrc26[1,2])"), orPrem, 1, gl::StrSpan("main"),
            gl::StrSpan("(impSrc26[1,2])"), true, true, strArena);
        int32_t cleanIntroCount = 0;
        collectedClean.forImpls(gl::StrSpan("(impSrc26[1,2])"), [&](gl::StrSpan, gl::StrSpan) { ++cleanIntroCount; });
        ASSERT_EQ(cleanIntroCount, 2);
        ASSERT_EQ(mbClean.exprOriginMap.count(), 2);
    }

    // 3. emitDisintExpansionOrigin: disabled no-op vs enabled u_-stripped recording.
    {
        gl::Memory mb;
        gl::ScratchScope scope(strArena);
        const gl::ArenaOffset markBefore = strArena.cursor();
        Fixture::emitDisintExpansionOrigin(ea.disintegrationProcessor, mb,
            gl::StrSpan("(and26[u_1,u_2])"), gl::StrSpan("(in[1,2])"),
            gl::StrSpan("main"), false, strArena);
        ASSERT_EQ(mb.exprOriginMap.count(), 0);
        ASSERT_EQ(strArena.cursor(), markBefore);

        Fixture::emitDisintExpansionOrigin(ea.disintegrationProcessor, mb,
            gl::StrSpan("(and26[u_1,u_2])"), gl::StrSpan("(in[1,2])"),
            gl::StrSpan("main"), true, strArena);
        int64_t key = 0;
        ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, gl::StrSpan("(in[1,2])"), gl::StrSpan("main"), key));
        ASSERT_EQ(mb.exprOriginMap.runLen(mb.exprOriginMap.lookup(key)), 1);
    }

    // 4. checkAndRecordSymmetricOr: null entity, allowOrProbe=false, first record, and symmetric duplicate.
    {
        gl::Memory mb;
        const gl::StaticLogicalEntity* symEntity =
            ea.definitions.staticImage().compiledEntity(gl::StrSpan("or998"));
        ASSERT_TRUE(symEntity != nullptr && symEntity->symmetricDigitSlots[0] != 0);
        ASSERT_FALSE(Fixture::checkAndRecordSymmetricOr(ea.disintegrationProcessor, mb,
            gl::StrSpan("(or998[1,2,3])"), nullptr, gl::StrSpan("main"), true));
        ASSERT_FALSE(Fixture::checkAndRecordSymmetricOr(ea.disintegrationProcessor, mb,
            gl::StrSpan("(or998[1,2,3])"), symEntity, gl::StrSpan("main"), false));
        ASSERT_FALSE(Fixture::checkAndRecordSymmetricOr(ea.disintegrationProcessor, mb,
            gl::StrSpan("(or998[1,2,3])"), symEntity, gl::StrSpan("main"), true));
        ASSERT_TRUE(Fixture::checkAndRecordSymmetricOr(ea.disintegrationProcessor, mb,
            gl::StrSpan("(or998[2,1,3])"), symEntity, gl::StrSpan("main"), true));
    }

    ea.parameters.trackHistory = savedTrack;
}

TEST(disint_cluster2a, fast_path_discover_and_origin_scopes) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["andFree26"] = gl::LogicalEntity("and",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(andFree26[u_1,u_2])", 2);
    compiled["existence26W"] = gl::LogicalEntity("existence",
        { "(in[w,u_1])", "(=[w,u_2])" }, "(existence26W[u_1,u_2])", 2);
    compiled["existence26Zero"] = gl::LogicalEntity("existence",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(existence26Zero[u_1,u_2])", 2);
    compiled["orFast26"] = gl::LogicalEntity("or",
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(orFast26[u_1,u_2])", 2);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    gl::ScratchArena& genArena = gl::workerGenScratch();
    gl::ScratchArena& strArena = gl::workerStringScratch();
    using Fixture = gl::tests::DisintegrationProcessorFixture;

    // 1. tryFastPathDisint: inert atomic hits fast path; compiled conjunction does not.
    {
        gl::Memory mb;
        gl::DisintProducts out(&genArena);
        ASSERT_TRUE(Fixture::tryFastPathDisint(ea.disintegrationProcessor,
            gl::StrSpan("(in[7,8])"), mb, false, gl::StrSpan("main"), out,
            false, false, 0, -1, false, false));
        ASSERT_EQ(out.statements.count(), 1);

        gl::DisintProducts outMiss(&genArena);
        ASSERT_FALSE(Fixture::tryFastPathDisint(ea.disintegrationProcessor,
            gl::StrSpan("(andFree26[7,8])"), mb, false, gl::StrSpan("main"), outMiss,
            false, false, 0, -1, false, false));
        ASSERT_EQ(outMiss.statements.count(), 0);

        const bool savedTrack = ea.parameters.trackHistory;
        const bool savedCompressor = ea.parameters.compressor_mode;
        ea.parameters.trackHistory = false;
        ea.parameters.compressor_mode = true;
        gl::DisintProducts outOr(&genArena);
        ASSERT_TRUE(Fixture::tryFastPathDisint(ea.disintegrationProcessor,
            gl::StrSpan("(orFast26[7,8])"), mb, false, gl::StrSpan("main"), outOr,
            false, false, 0, -1, false, false));
        ASSERT_EQ(outOr.statements.count(), 1);
        ASSERT_EQ(outOr.orSources.count(), 1);
        ea.parameters.trackHistory = savedTrack;
        ea.parameters.compressor_mode = savedCompressor;
    }

    // 2. publishWitnessFreeDisint: publishes witness-free conjunction cleanly with unchanged startInt.
    {
        gl::Memory mb;
        gl::ScratchScope scope(strArena);
        const std::string exprStr = "(andFree26[7,8])";
        const gl::StrSpan expr(exprStr);
        const gl::ScratchString prefixed =
            gl::DefinitionExpansion::prefixArgumentsWithUScratch(strArena, expr);
        gl::WorkInstruction inst(&genArena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), inst, mb, expr, true, nullptr, false);
        const int savedStartInt = mb.startInt;
        gl::NewVarStore defs(&genArena);
        gl::DisintProducts out(&genArena);
        ASSERT_TRUE(Fixture::publishWitnessFreeDisint(ea.disintegrationProcessor,
            gl::StrSpan(prefixed), inst, mb, 0, savedStartInt, gl::StrSpan("main"), out,
            false, false, nullptr, 0, false, defs, nullptr, false, false, false, genArena));
        ASSERT_EQ(mb.startInt, savedStartInt);
        ASSERT_TRUE(out.statements.count() >= 1);

        gl::WitnessMetaStore meta(genArena, 0, false);
        gl::NewVarStore defsMeta(&genArena);
        gl::DisintProducts outMeta(&genArena);
        ASSERT_TRUE(Fixture::publishWitnessFreeDisint(ea.disintegrationProcessor,
            gl::StrSpan(prefixed), inst, mb, 0, savedStartInt, gl::StrSpan("main"), outMeta,
            false, false, nullptr, 0, false, defsMeta, &meta, false, false, false, genArena));
        ASSERT_EQ(meta.count(), 0);
        ASSERT_EQ(mb.startInt, savedStartInt);
        ASSERT_TRUE(outMeta.statements.count() >= 1);
    }

    // 3. runDisintDiscoverPass: zero-witness and one-witness existence instructions.
    {
        gl::Memory mb;
        gl::ScratchScope scope(strArena);
        const std::string exprZeroStr = "(existence26Zero[7,8])";
        const gl::StrSpan exprZero(exprZeroStr);
        const gl::ScratchString prefZero =
            gl::DefinitionExpansion::prefixArgumentsWithUScratch(strArena, exprZero);
        gl::WorkInstruction instZero(&genArena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefZero), instZero, mb, exprZero, true, nullptr, false);
        gl::CollectedArena discZero(&genArena);
        gl::NewVarStore defsZero(&genArena);
        gl::WitnessMetaStore witZero(genArena, 0, false);
        Fixture::runDisintDiscoverPass(ea.disintegrationProcessor, exprZero, gl::StrSpan(prefZero),
            instZero, mb, 0, mb.startInt, gl::StrSpan("main"), 0, false, mb.startIntPi,
            discZero, defsZero, witZero, genArena);
        ASSERT_EQ(witZero.count(), 0);
        ASSERT_EQ(defsZero.varCount(), 0);

        const std::string exprOneStr = "(existence26W[7,8])";
        const gl::StrSpan exprOne(exprOneStr);
        const gl::ScratchString prefOne =
            gl::DefinitionExpansion::prefixArgumentsWithUScratch(strArena, exprOne);
        gl::WorkInstruction instOne(&genArena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefOne), instOne, mb, exprOne, true, nullptr, false);
        gl::CollectedArena discOne(&genArena);
        gl::NewVarStore defsOne(&genArena);
        gl::WitnessMetaStore witOne(genArena, 0, false);
        const int savedStartInt = mb.startInt;
        Fixture::runDisintDiscoverPass(ea.disintegrationProcessor, exprOne, gl::StrSpan(prefOne),
            instOne, mb, 0, savedStartInt, gl::StrSpan("main"), 0, false, mb.startIntPi,
            discOne, defsOne, witOne, genArena);
        ASSERT_EQ(witOne.count(), 1);
        ASSERT_EQ(defsOne.varCount(), 1);
        ASSERT_EQ(mb.startInt, savedStartInt);
    }

    // 4. recordPublishedWitnessOriginScopes: skips main and ownScopeSlots descendants, records non-main.
    {
        gl::Memory mb;
        gl::WitnessMetaStore wit(genArena, 0, false);
        const int32_t s1 = wit.append(gl::TemporaryWitnessKind::Algebra, 0, 0, 0, gl::StrSpan("(ex1[1])"), 0, -1);
        const int32_t s2 = wit.append(gl::TemporaryWitnessKind::Integration, 0, s1, 1, gl::StrSpan("(ex2[1])"), 0, 0);
        const int32_t s3 = wit.append(gl::TemporaryWitnessKind::Algebra, 0, 0, 2, gl::StrSpan("(ex3[1])"), 0, -1);
        wit.append(gl::TemporaryWitnessKind::Algebra, 0, 0, 3, gl::StrSpan("(ex4[1])"), 0, -1);
        int nextPerm = 1;
        const std::string p1 = wit.materialize(s1, 0, nextPerm).toStdString();
        wit.materialize(s2, 0, nextPerm);
        const std::string p3 = wit.materialize(s3, 0, nextPerm).toStdString();
        const uint8_t ownFlags[5] = { 0, 1, 0, 0, 0 };

        Fixture::recordPublishedWitnessOriginScopes(ea.disintegrationProcessor, mb,
            gl::StrSpan("main", 4), 0, wit, 4, ownFlags);
        ASSERT_EQ(mb.witnessOriginScope.count(), 0);

        const gl::NameId branchId = mb.nameMap.encode(gl::StrSpan("main_boundary_case"));
        Fixture::recordPublishedWitnessOriginScopes(ea.disintegrationProcessor, mb,
            gl::StrSpan("main_boundary_case"), branchId, wit, 4, ownFlags);
        ASSERT_EQ(mb.witnessOriginScope.find(static_cast<int64_t>(mb.nameMap.lookup(gl::StrSpan(p1)))), nullptr);
        const int64_t* recorded = mb.witnessOriginScope.find(static_cast<int64_t>(mb.nameMap.lookup(gl::StrSpan(p3))));
        ASSERT_TRUE(recorded != nullptr && static_cast<gl::NameId>(*recorded) == branchId);
        ASSERT_EQ(mb.witnessOriginScope.count(), 1);
    }

}

TEST(disintegration_allowed, collected_arena_by_id_matches_string_inserts) {
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = gArena.cursor();
    {
        gl::CollectedArena a(&gArena);
        gl::CollectedArena b(&gArena);
        const std::string k1("(k1[a])");
        const std::string k2("(k2[b])");
        const std::string c1("(c1[a])");
        const std::string sig("(or2[a,b])");
        const std::string wit("pi_lev_0_1");

        a.insertChild(k1, c1);
        a.ensureKey(k2);
        a.insertOrIntent(k1, sig, wit);
        a.insertOrIntent(k1, sig, gl::StrSpan());
        a.insertChild(k2, c1);

        const int32_t k1Id = b.mintString(k1);
        const int32_t c1Id = b.mintString(c1);
        b.insertChildById(k1Id, c1Id);
        const int32_t k2Id = b.mintString(k2);
        b.ensureKeyById(k2Id);
        const int32_t sigId = b.mintString(sig);
        const int32_t witId = b.mintString(wit);
        b.insertOrIntentById(k1Id, sigId, witId);
        b.insertOrIntentById(k1Id, sigId, 0);
        b.insertChildById(k2Id, c1Id);

        std::vector<std::string> keysA, keysB;
        a.forEachKey([&](const gl::StrSpan& k) { keysA.push_back(k.toStdString()); });
        b.forEachKey([&](const gl::StrSpan& k) { keysB.push_back(k.toStdString()); });
        ASSERT_TRUE(keysA == keysB);
        ASSERT_TRUE(a.isEnsured(k2));
        ASSERT_TRUE(b.isEnsured(k2));
        ASSERT_FALSE(b.isEnsured(k1));
        std::vector<std::string> chA1, chB1, chA2, chB2;
        a.forChildren(k1, [&](const gl::StrSpan& c) { chA1.push_back(c.toStdString()); });
        b.forChildren(k1, [&](const gl::StrSpan& c) { chB1.push_back(c.toStdString()); });
        a.forChildren(k2, [&](const gl::StrSpan& c) { chA2.push_back(c.toStdString()); });
        b.forChildren(k2, [&](const gl::StrSpan& c) { chB2.push_back(c.toStdString()); });
        ASSERT_TRUE(chA1 == chB1);
        ASSERT_TRUE(chA2 == chB2);
        ASSERT_EQ(chB1.size(), std::size_t{ 1 });
        ASSERT_EQ(chB2.size(), std::size_t{ 1 });
        std::vector<std::pair<std::string, std::string>> orA, orB;
        a.forOrIntents(k1, [&](const gl::StrSpan& s, const gl::StrSpan& w) {
            orA.emplace_back(s.toStdString(), w.toStdString());
        });
        b.forOrIntents(k1, [&](const gl::StrSpan& s, const gl::StrSpan& w) {
            orB.emplace_back(s.toStdString(), w.toStdString());
        });
        ASSERT_TRUE(orA == orB);
        ASSERT_EQ(orB.size(), std::size_t{ 2 });
        ASSERT_EQ(orB[0].first, sig);
        ASSERT_EQ(orB[0].second, wit);
        ASSERT_EQ(orB[1].first, sig);
        ASSERT_EQ(orB[1].second, std::string());
    }
    gArena.popTo(mark);
}
