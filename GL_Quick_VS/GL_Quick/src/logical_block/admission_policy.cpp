/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "admission_policy.hpp"
#include "canonical_template_matcher.hpp"
#include "../proof/worker_context.hpp"
#include "../memory_infra/witness_names.hpp"
#include <cstdio>
#include "marked_premise_groups.hpp"
#include "../compilation_state.hpp"
#include <algorithm>
namespace gl {
namespace {
/// @brief Check that @p args[targetIdx] occurs in no other premise while every other argument does.
///
/// @details Enforces confinement (the distinguished argument at @p targetIdx does not appear
/// in any other element of @p key) and concreteness (no non-target argument repeats @p targetIdx
/// and every other argument occurs in at least one other element of @p key).
///
/// @param key Rule premise span array.
/// @param keyN Number of premises in @p key.
/// @param index Candidate premise slot index in `[0, keyN)`.
/// @param args Parsed argument spans of `key[index]`.
/// @param argsN Number of entries in @p args.
/// @param targetIdx Index of the confined argument within @p args.
/// @return `true` iff confinement and concreteness hold.
bool isConfinedWithConcreteOtherArgs(const StrSpan* key, int32_t keyN, int32_t index,
                                     const StrSpan* args, int32_t argsN, int targetIdx) {
    assert(args != nullptr && targetIdx >= 0 && targetIdx < argsN && "isConfinedWithConcreteOtherArgs: target out of range");
    const StrSpan target = args[targetIdx];
    if (AdmissionPolicy::occursInOtherElements(key, keyN, index, target)) return false;
    for (int32_t a = 0; a < argsN; ++a) {
        if (a == targetIdx) continue;
        if (equalSpans(args[a], target)
            || !AdmissionPolicy::occursInOtherElements(key, keyN, index, args[a])) {
            return false;
        }
    }
    return true;
}
} // namespace
/// @brief Bind read-only definitions and the existing admission parameters.
/// @details References outlive this policy; construction performs no classification.
/// @param definitions Compiled definition and configuration readers.
/// @param parameters Existing prover policy parameters.
/// @return Constructed admission policy.
AdmissionPolicy::AdmissionPolicy(const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters)
    : definitions(definitions), parameters(parameters) {}

/// @brief Decide whether an expression core name is a configured operator.
///
/// @details Checks membership of non-empty @p core in the read-only
/// `CompiledDefinitionRegistry::operatorNames` set.
///
/// @param core Unwrapped core name span.
/// @return `true` iff @p core names a configured operator.
/// @invariant Pure read; allocates and mints nothing.
/// @see isAllowedAsOperatorInput, goalShotSlotQualifies, marksCompoundOutput.
bool AdmissionPolicy::isConfiguredOperatorCore(StrSpan core) const {
    return definitions.staticImage().isOperator(core);
}

/// @brief Decide whether an expression is a positive non-atomic compound form.
///
/// @details Requires a leading `'('`, rejects `(Anchor...` elements,
/// and checks that `compiledEntity(core)` exists and is non-`"atomic"`.
/// Callers needing polarity-transparent checks strip leading `'!'` first.
///
/// @param elem Positive expression span (non-negated).
/// @return `true` iff @p elem is a non-anchor compiled compound application.
/// @invariant Pure read; allocates and mints nothing.
/// @see ordis2KeyEligible, goalNearMissSlotQualifies, compoundOperatorSlotQualifies.
bool AdmissionPolicy::isPositiveCompoundCore(StrSpan elem) const {
    if (elem.len < 1 || elem.ptr[0] != '(' || isAnchorSpan(elem)) return false;
    const StaticLogicalEntity* le = definitions.staticImage().compiledEntity(extractExpressionSpan(elem));
    return le != nullptr && le->category != EntityCategory::Atomic;
}

/// @brief Verify missing single-output slot and specified non-output arguments against a head.
///
/// @details Shared structural check for missing-premise output-marker routes
/// (`operatorRelationSlotQualifies` and `compoundOperatorSlotQualifies`):
/// asserts `key[slot]` has a single configured output slot, checks that the
/// output argument occurs in no other premise and occurs in @p value, and
/// checks that every non-output argument differs from the output and occurs
/// in at least one other element of @p key.
///
/// @param key Rule premise span array.
/// @param keyN Number of premises in @p key.
/// @param slot Candidate premise slot index in `[0, keyN)`.
/// @param value Rule head expression span.
/// @return `true` iff the slot's output is uniquely missing and present in @p value.
/// @invariant Read-only; asserts single configured output slot in range.
/// @see operatorRelationSlotQualifies, compoundOperatorSlotQualifies.
bool AdmissionPolicy::missingOutputSlotMatchesHead(const StrSpan* key, int32_t keyN,
            int32_t slot, StrSpan value) const {
    const StrSpan elem = key[slot];
    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(elem));
    assert(cfg != nullptr && cfg->outputIndices.size() == 1
        && "missingOutputSlotMatchesHead: an operator has one output slot");
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argsN = getArgsSpans(elem, args, ExecutionParameters::MAX_ARITY);
    const int outIdx = cfg->outputIndices[0];
    assert(outIdx >= 0 && outIdx < argsN
        && "missingOutputSlotMatchesHead: output slot out of range");
    return elementContainsArg(value, args[outIdx])
        && isConfinedWithConcreteOtherArgs(key, keyN, slot, args, argsN, outIdx);
}

/// @brief The ordis2 pair's shared key-language predicate — may this
        ///        expression text be a demand key / park filing key
        ///        (D-267)?
        ///
        /// @details
        /// One predicate for BOTH halves of the pair so the two key
        /// populations can never diverge: the demand slot filter
        /// (`ordis2DemandSlotQualifies`, filters 2+3) and the park-side
        /// disjunct filing in `consumeOrLeavesCohort` both call it. A text
        /// is eligible iff (polarity-stripped — a negated form qualifies on
        /// its core, I-175, while demand and filing keep the `!` verbatim)
        /// its core has a compiled NON-atomic entity, and its argument
        /// count reaches `ExecutionParameters::kOrdis2DemandMinArity`. The
        /// `compiledEntity` fence alone is the operator test — it admits
        /// PREDICATES (preorder / strictOrder, empty output args), which
        /// the input-AND-output `operators` set excludes; consulting
        /// `operators` here was the 3X defect that silently disqualified
        /// the whole order family. Anchors and equality/membership shapes
        /// fail by construction (no compiled entity / arity).
        ///
        /// @param elem The clean expression text (no `u_` prefixes; polarity
        ///             verbatim).
        /// @return `true` iff the text is in the pair's key language.
        /// @invariant Read-only — consults `operators` and the I-137
        ///            `compiledEntity` fence, mints nothing.
        /// @see `consumeOrLeavesCohort` — the park filing;
        ///      `ExecutionParameters::kOrdis2DemandMinArity`.
bool AdmissionPolicy::ordis2KeyEligible(StrSpan elem) const {
        if (isAnchorSpan(elem)) return false;

        // COMPOUND: a compact with a compiled non-atomic entity;
        // polarity-transparent (a negated form qualifies on its core,
        // I-175 — the demand and the filing both carry the '!' verbatim,
        // only the eligibility test looks through it). The compiledEntity
        // fence alone IS the operator test: compiledExpressions holds only
        // compiled operator DEFINITIONS, so any hit is an operator by
        // construction — and crucially it admits PREDICATES (preorder /
        // strictOrder, output_args empty).
        const StrSpan bare = (elem.len > 0 && elem.ptr[0] == '!')
            ? StrSpan(elem.ptr + 1, elem.len - 1) : elem;
        if (!isPositiveCompoundCore(bare)) return false;

        // ARITY.
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argsN = getArgsSpans(elem, args,
                                           ExecutionParameters::MAX_ARITY);
        return argsN >= ExecutionParameters::kOrdis2DemandMinArity;
    }

/// @brief May premise slot @p index of an installing rule mint
        ///        ordis2 demand — the qualifying-slot analysis
        ///        (D-267)?
        ///
        /// @details
        /// Two layers. First the pair's shared key-language predicate
        /// @ref ordis2KeyEligible (compound with a compiled non-atomic
        /// entity, arity ≥ `kOrdis2DemandMinArity`, anchor refuse, polarity
        /// transparent). Then the SUBSET test (@ref slotArgumentsBoundByOthers):
        /// every argument of the slot must be bound by the rule's other
        /// NON-anchor premises, EXCEPT an anchor-slot argument and a
        /// `u_`-prefixed argument, which are ground by construction and count
        /// as bound. An anchor-slot argument names a fixed value of the anchor
        /// context (D-287 — the numeral 1 of `1 ≤ d` names an anchor slot and
        /// no substantive premise can ever bind it); a `u_` argument is a
        /// fixed name of the installing block (D-1225 — a
        /// rule taken from a definition's body has no anchor premise, and its
        /// slot `k ≤ i` holds the fixed names of the order's addition and of
        /// `k`, which no other premise of the rule names). A slot bound by
        /// anchor slots and fixed names alone still mints nothing (the A14
        /// shape): at least one argument must come from a substantive
        /// premise. B5 (two product premises + the 1≤c guard bind all four
        /// slot arguments) qualifies — the load-bearing consumer; B9's `1 ≤ d`
        /// slot qualifies through the anchor-slot exception. The final
        /// minimum-premise gate is justification-split: general rules need
        /// `kOrdis2DemandMinPremises` NON-anchor premises, integration-
        /// justified rules (a goal's flat integration-rule variants and
        /// per-level conjunct rules) normally need
        /// `kOrdis2DemandMinPremisesIntegration` — the D1 closure rule
        /// (three typings + two matched conjuncts + the one missing ground
        /// compound premise) — EXCEPT for a 2-premise existence integration
        /// rule `(in[w, u_S]) (compound[u_..., w]) => (goal[u_...])`, where
        /// `elem` is the positive compound slot, the sole other non-anchor
        /// premise is positive `(in[w, u_...])`, and every argument of `elem`
        /// is fixed by `u_` or equals the single witness `w` (which occurs in
        /// `elem`): once `in[w, u_S]` binds `w`, `elem` is ground and
        /// goal-demanded (e.g. `hasMinimum`).
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @param integrationJustified Whether the installing rule carries
        ///              the `"integration"` justification — selects the
        ///              integration floor in the minimum-premise gate.
        /// @return `true` iff the slot installs a demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see makeNormalizedKeysForAdmission — the third qualification
        ///      pass; `ordis2KeyEligible` — the shared key-language core.
bool AdmissionPolicy::ordis2DemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index,
            bool integrationJustified) const {
        const StrSpan elem = key[index];

        // Key-language filters (compound, arity, anchor refuse) — the
        // pair's ONE shared predicate, so a minted demand key is always a
        // text the park filing could have filed.
        if (!ordis2KeyEligible(elem)) return false;

        const int32_t nonAnchorN = countNonAnchorPremises(key, keyN);
        // Two-premise existence integration rule: `(in[w, u_S]) (compound[u_..., w])`.
        // It qualifies on its own terms here, before the subset test and the
        // minimum-premise gate below: its two premises reach neither floor.
        if (integrationJustified && nonAnchorN == 2
            && elem.len > 0 && elem.ptr[0] == '(') {
            int32_t otherIdx = -1;
            for (int32_t i = 0; i < keyN; ++i) {
                if (i != index && !isAnchorSpan(key[i])) {
                    otherIdx = i;
                    break;
                }
            }
            if (otherIdx >= 0 && key[otherIdx].len > 0 && key[otherIdx].ptr[0] == '('
                && equalSpans(extractExpressionSpan(key[otherIdx]), StrSpan("in", 2))) {
                StrSpan otherArgs[ExecutionParameters::MAX_ARITY];
                const int32_t otherN = getArgsSpans(key[otherIdx], otherArgs,
                                                    ExecutionParameters::MAX_ARITY);
                if (otherN == 2
                    && !startsWithSpan(otherArgs[0], "u_", 2)
                    && startsWithSpan(otherArgs[1], "u_", 2)) {
                    StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t elemN = getArgsSpans(elem, elemArgs,
                                                       ExecutionParameters::MAX_ARITY);
                    bool usesWitness = false;
                    bool allBound = elemN > 0;
                    for (int32_t a = 0; a < elemN && allBound; ++a) {
                        if (equalSpans(elemArgs[a], otherArgs[0])) {
                            usesWitness = true;
                        } else if (!startsWithSpan(elemArgs[a], "u_", 2)) {
                            allBound = false;
                        }
                    }
                    if (allBound && usesWitness) return true;
                }
            }
        }

        // SUBSET over the other NON-ANCHOR premises (the sharpened form,
        // maintainer-kept 2026-08-10): every slot argument must be bound by
        // a substantive premise, or be ground by construction (an anchor-slot
        // argument, D-287; a `u_` fixed name, D-1225),
        // with at least one bound substantively. Short rules bound only by
        // the anchor (the A14 shape) mint no demand — the strict route
        // through the Part-1 reduced or closes without them, and the parked
        // totality cohorts stay parked (D-267, filter decision).
        if (!slotArgumentsBoundByOthers(key, keyN, index)) return false;

        // MINIMUM PREMISE COUNT, checked LAST: only premise-rich rules
        // mint demand.
        const int32_t minPremises = integrationJustified
            ? ExecutionParameters::kOrdis2DemandMinPremisesIntegration
            : ExecutionParameters::kOrdis2DemandMinPremises;
        return nonAnchorN >= minPremises;
    }

/// @brief Are all arguments of premise slot @p index fixed by the rule's
        ///        other premises or by construction — the subset test of the demand routes?
        ///
        /// @details
        /// In an installed rule a bare argument is a rule variable and a
        /// `u_`-prefixed argument is a fixed name of the installing block. An
        /// argument of the slot is fixed in one of three ways. Another
        /// NON-anchor premise names it: it is bound substantively. The anchor
        /// premise names it: it is ground by construction, since it names a
        /// fixed value of the anchor context (the numeral 1 in `1 <= d`, the
        /// carrier set, an operator) that no substantive premise can ever bind
        /// (D-287). It is a `u_` argument: a fixed name of the installing
        /// block, ground by construction whether or not another premise names
        /// it (D-1225; a rule taken from a definition's
        /// body has no anchor premise, and its slot `k ≤ i` holds the fixed
        /// names of the order's addition and of `k`). A slot whose arguments
        /// are fixed only by anchor slots and fixed names does not qualify
        /// (the A14 shape): at least one argument must be bound substantively.
        /// Shared by the ordis2 demand route, the goal near-miss route and the
        /// multi-implication near-miss route.
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff every argument of `key[index]` is fixed and at
        ///         least one is bound substantively.
        /// @invariant Read-only; mints nothing.
        /// @see ordis2DemandSlotQualifies, goalNearMissSlotQualifies,
        ///      goalMultiImplicationNearMissSlotQualifies.
bool AdmissionPolicy::slotArgumentsBoundByOthers(const StrSpan* key, int32_t keyN,
            int32_t index) const {
        assert(index >= 0 && index < keyN
            && "slotArgumentsBoundByOthers: slot outside the premise run");
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argsN = getArgsSpans(key[index], args,
                                           ExecutionParameters::MAX_ARITY);
        bool anySubstantive = false;
        for (int32_t a = 0; a < argsN; ++a) {
            bool boundSubstantive = false;
            bool boundFixed = false;
            for (int32_t i = 0; i < keyN; ++i) {
                if (i == index || !elementContainsArg(key[i], args[a])) continue;
                if (isAnchorSpan(key[i])) boundFixed = true;
                else { boundSubstantive = true; break; }
            }
            // A `u_` argument is a fixed name of the installing block: ground
            // by construction, whether or not another premise names it. One
            // that a premise beside the anchor names is bound substantively by
            // the loop above; one that only the slot holds is fixed here and
            // binds nothing.
            if (!boundSubstantive && !boundFixed && startsWithSpan(args[a], "u_", 2)) {
                boundFixed = true;
            }
            if (boundSubstantive) anySubstantive = true;
            else if (!boundFixed) return false;
        }
        return anySubstantive;
    }

/// @brief May premise slot @p index of a goal's flat integration rule
        ///        install a near-miss demand variant
        ///        (D-574)?
        ///
        /// @details
        /// The slot is a positive compound premise (a compiled, non-atomic
        /// entity; never the anchor), it passes the subset test
        /// (`slotArgumentsBoundByOthers`: every argument is named by another
        /// premise beside the anchor, named by the anchor premise, or a
        /// `u_`-prefixed fixed name of the installing block, at least one
        /// named by a premise beside the anchor), and at least
        /// `ExecutionParameters::kGoalDemandMinPresentPremises` other
        /// NON-anchor premises sit beside it. A fixed name of the slot that no
        /// other premise names (e.g., `u_6, u_7` in `primeseq` on anchorless
        /// flat goal integration rules) is a name of the goal. When those
        /// others hold and the slot does not, the variant reports the slot's
        /// ground text: the one expression the goal's integration misses. No
        /// arity floor (the missing `ordered[N,+,G]` has three arguments) and
        /// no shared key language with the OR demands: only the goal-driven
        /// rule search reads the report.
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff the slot installs a near-miss demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      near-miss pass; slotArgumentsBoundByOthers.
bool AdmissionPolicy::goalNearMissSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const {
        assert(index >= 0 && index < keyN
            && "goalNearMissSlotQualifies: slot outside the premise run");
        if (!isPositiveCompoundCore(key[index])) return false;
        if (!slotArgumentsBoundByOthers(key, keyN, index)) return false;
        return countNonAnchorPremises(key, keyN) - 1
            >= ExecutionParameters::kGoalDemandMinPresentPremises;
    }

/// @brief Decide whether @p elem is a named (non-numbered) positive
        ///        compiled implication application.
        ///
        /// @details
        /// Accepts positive non-anchor expressions whose extracted operator
        /// core resolves in `definitions.compiledEntity` with category
        /// `"implication"` and is NOT a generated numbered compilation name
        /// (`!isNumberedCompilationName(core, "implication")`). Negated forms,
        /// anchors, non-implications (atomics, existences, conjunctions), and
        /// compiler-generated numbered `implication<N>` helpers return `false`.
        ///
        /// @param elem Candidate premise expression span.
        /// @return `true` iff @p elem is a positive named implication atom.
        /// @invariant Pure read; allocates and mints nothing (`0%` heap).
        /// @see goalMultiImplicationNearMissSlotQualifies,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission.
bool AdmissionPolicy::isNamedPositiveImplicationCore(StrSpan elem) const {
        if (elem.len < 1 || elem.ptr[0] != '(' || isAnchorSpan(elem)) return false;
        const StrSpan core = extractExpressionSpan(elem);
        const StaticLogicalEntity* le = definitions.staticImage().compiledEntity(core);
        return le != nullptr
            && le->category == EntityCategory::Implication
            && !isNumberedCompilationName(core, StrSpan("implication", 11));
    }

/// @brief May premise slot @p index of a goal's flat integration rule
        ///        install a simultaneous multi-implication near-miss demand
        ///        variant?
        ///
        /// @details
        /// Supports flat goal integration rules carrying two or more named
        /// positive implication premises (e.g., `primeseq` and `ordered` on
        /// `hasPrimeFactorization`'s expanded rule). Accepts slot @p index iff:
        /// (1) `isNamedPositiveImplicationCore(key[index])` holds,
        /// (2) total NON-anchor premises excluding the slot meet
        /// `ExecutionParameters::kGoalDemandMinPresentPremises`,
        /// (3) omitting all `isNamedPositiveImplicationCore` slots (`>= 2`)
        /// leaves a constructive core holding at least
        /// `ExecutionParameters::kGoalMultiImplicationMinCorePremises` NON-anchor
        /// premises and at least one positive compound premise
        /// (`isPositiveCompoundCore`), and
        /// (4) the slot passes the subset test against the constructive core
        /// (`slotArgumentsBoundByOthers`): every argument of `key[index]` is
        /// named by a core premise beside the anchor, named by the anchor
        /// premise, or a `u_`-prefixed fixed name of the installing block
        /// (a name of the goal, e.g., `u_6, u_7` in `primeseq`), with at least
        /// one named by a core premise beside the anchor.
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count (`<= MAX_ADMISSION_KEY_ELEMENTS + 1`).
        /// @param index The candidate premise slot index in `[0, keyN)`.
        /// @return `true` iff the slot qualifies for the simultaneous
        ///         multi-implication near-miss subkey.
        /// @invariant Read-only; allocates and mints nothing (`0%` heap).
        /// @see isNamedPositiveImplicationCore, goalNearMissSlotQualifies,
        ///      slotArgumentsBoundByOthers,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission.
bool AdmissionPolicy::goalMultiImplicationNearMissSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const {
        assert(index >= 0 && index < keyN
            && "goalMultiImplicationNearMissSlotQualifies: slot outside the premise run");
        constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
        assert(keyN <= kKeyCap
            && "goalMultiImplicationNearMissSlotQualifies: key size exceeds cap");
        if (!isNamedPositiveImplicationCore(key[index])) return false;
        if (countNonAnchorPremises(key, keyN) - 1
            < ExecutionParameters::kGoalDemandMinPresentPremises) {
            return false;
        }
        StrSpan coreKey[kKeyCap];
        int32_t coreCount = 0;
        int32_t impCount = 0;
        int32_t coreNonAnchor = 0;
        int32_t coreCompound = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            if (isNamedPositiveImplicationCore(key[i])) {
                ++impCount;
                continue;
            }
            coreKey[coreCount++] = key[i];
            if (!isAnchorSpan(key[i])) {
                ++coreNonAnchor;
                if (isPositiveCompoundCore(key[i])) ++coreCompound;
            }
        }
        if (impCount < 2
            || coreNonAnchor < ExecutionParameters::kGoalMultiImplicationMinCorePremises
            || coreCompound < 1) {
            return false;
        }
        coreKey[coreCount] = key[index];
        return slotArgumentsBoundByOthers(coreKey, coreCount + 1, coreCount);
    }

/// @brief Validate and unpack a positive compound configured operator with one output slot.
///
/// @details Checks that @p elem is a positive compound expression whose core is a configured
/// operator with exactly one configured output index, splits its arguments into @p args,
/// asserts the output index is in range, and stores @p outIdx.
///
/// @param elem Candidate expression span.
/// @param args Caller buffer of capacity at least `ExecutionParameters::MAX_ARITY`.
/// @param argsN Receives the parsed argument count.
/// @param outIdx Receives the single output slot index.
/// @return Pointer to the operator's `CoreExpressionConfig`, or `nullptr` if not a compound operator.
/// @invariant Pure read; allocates and mints nothing.
/// @see goalShotSlotQualifies, marksCompoundOutput.
const StaticCoreConfig* AdmissionPolicy::singleOutputCompoundOperator(
            StrSpan elem, StrSpan* args, int32_t& argsN, int& outIdx) const {
        assert(args != nullptr && "singleOutputCompoundOperator: null args buffer");
        if (!isPositiveCompoundCore(elem)) return nullptr;
        const StrSpan core = extractExpressionSpan(elem);
        if (!isConfiguredOperatorCore(core)) return nullptr;
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(core);
        assert(cfg != nullptr && cfg->outputIndices.size() == 1
            && "singleOutputCompoundOperator: an operator has one output slot");
        argsN = getArgsSpans(elem, args, ExecutionParameters::MAX_ARITY);
        outIdx = cfg->outputIndices[0];
        assert(outIdx >= 0 && outIdx < argsN
            && "singleOutputCompoundOperator: output slot out of range");
        return cfg;
    }

/// @brief Validate a positive configured core expression premise and resolve its @p inputPos argument slot.
///
/// @details Rejects anchor and negated elements, looks up `coreConfig`, verifies @p inputPos
/// bounds, splits arguments into @p args, and checks that `cfg->inputIndices[inputPos]` is in range.
///
/// @param elem Candidate premise expression span.
/// @param inputPos Zero-based position into the core expression's `inputIndices`.
/// @param args Caller buffer of capacity at least `ExecutionParameters::MAX_ARITY`.
/// @param argsN Receives the parsed argument count.
/// @param idx Receives the raw argument index of the candidate input slot.
/// @return `true` iff @p elem is a positive configured core expression with valid @p inputPos and resolved `idx` in `[0, argsN)`.
/// @invariant Pure read; allocates and mints nothing.
/// @see inputSlotDemandSlotQualifies, theoremRelationDemandSlotQualifies.
bool AdmissionPolicy::resolveInputSlotCandidate(StrSpan elem, int32_t inputPos,
            StrSpan* args, int32_t& argsN, int& idx) const {
        assert(args != nullptr && "resolveInputSlotCandidate: null args buffer");
        if (isAnchorSpan(elem) || (elem.len > 0 && elem.ptr[0] == '!')) return false;
        const StaticCoreConfig* cfg =
            definitions.staticImage().coreConfig(extractExpressionSpan(elem));
        if (cfg == nullptr || inputPos < 0
            || inputPos >= cfg->inputIndices.size()) {
            return false;
        }
        argsN = getArgsSpans(elem, args, ExecutionParameters::MAX_ARITY);
        idx = cfg->inputIndices[inputPos];
        return idx >= 0 && idx < argsN;
    }

/// @brief May premise slot @p index of a goal's flat integration rule be
        ///        shot as a marked goal (D-892)?
        ///
        /// @details
        /// A shot premise names one value the goal's integration still has to
        /// build and nothing else that is open: a positive compound operator
        /// premise (a configured operator whose compiled entity is not atomic;
        /// never the anchor) whose one output slot holds a rule variable that
        /// the configuration lists as uniquely definable, and whose every
        /// other argument is a `u_` name, fixed by the goal. The flat rule's
        /// premises that name no shot premise's output form the key of the
        /// shot's marker variant; the pass, not this predicate, asks the key
        /// for at least `ExecutionParameters::kGoalDemandMinPresentPremises`
        /// non-anchor premises, or for at least one when the key is computed
        /// from the goal (`premisesEvaluate`,
        /// D-1050).
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff the slot is a shot premise.
        /// @invariant Read-only; mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      goal-shot pass; goalNearMissSlotQualifies — the one-missing
        ///      sibling.
bool AdmissionPolicy::goalShotSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const {
        assert(index >= 0 && index < keyN
            && "goalShotSlotQualifies: slot outside the premise run");
        StrSpan args[ExecutionParameters::MAX_ARITY];
        int32_t argsN = 0;
        int outIdx = -1;
        if (uniqueOutputCompoundOperator(key[index], args, argsN, outIdx) == nullptr) return false;
        for (int32_t a = 0; a < argsN; ++a) {
            const bool fixed = startsWithSpan(args[a], "u_", 2);
            if (a == outIdx ? fixed : !fixed) return false;
        }
        return true;
    }

/// @brief Which premises of a goal's flat integration rule are chained
        ///        shots, and at which level
        ///        (D-1113)?
        ///
        /// @details
        /// Classifies every premise once: a shot of `goalShotSlotQualifies`
        /// (depth 0, its output defined), a chained candidate (the shape of a
        /// shot, `uniqueOutputCompoundOperator`, with a rule variable at its
        /// output that stands at none of its inputs, and no shot), an atomic
        /// function value (`functionValueShape` without `compound`: `in2`,
        /// `in3`), or nothing. Then relaxes the depths of the candidates and
        /// the function values until nothing changes: a premise whose every
        /// input that is no `u_` name is the output of another premise of
        /// finite depth gets the deepest of those inputs' depths, one more for
        /// a candidate; an input with several defining premises takes the
        /// shallowest. Depths only fall and are bounded below, so the
        /// relaxation ends; what it reaches is the least fixed point,
        /// independent of the visiting order. A candidate of finite depth is a
        /// chained shot of that level. Every premise of finite depth hands back
        /// its depth and its output.
        ///
        /// @param key    The flat rule's premise run (anchor included); at most
        ///               `ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS` + 1
        ///               premises (asserted).
        /// @param keyN   The premise count.
        /// @param level  Caller buffer of @p keyN entries; receives each
        ///               premise's level, 0 for a premise that is no chained
        ///               shot.
        /// @param depth  Caller buffer of @p keyN entries; receives the depth
        ///               at which each premise defines its output, -1 for a
        ///               premise that defines nothing.
        /// @param output Caller buffer of @p keyN entries; receives the output
        ///               argument of each premise with a depth (a slice of its
        ///               premise), untouched for every other premise.
        /// @return The number of chained shots.
        /// @invariant Read-only; mints nothing; 0% heap (stack arrays bounded
        ///            by the key cap).
        /// @see goalShotSlotQualifies, AdmissionMarkerBuilder::makeNormalizedKeysForAdmission.
int32_t AdmissionPolicy::chainedGoalShotLevels(const StrSpan* key, int32_t keyN, int32_t* level,
            int32_t* depth, StrSpan* output) const {
        constexpr int32_t kCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
        assert(keyN >= 0 && keyN <= kCap && "chainedGoalShotLevels: premise count exceeds the key cap");
        assert(level != nullptr && depth != nullptr && output != nullptr
            && "chainedGoalShotLevels: null result buffer");
        constexpr int32_t kNone = 0, kShot = 1, kFunctionValue = 2, kCandidate = 3;
        constexpr int32_t kUndefined = kCap + 1;
        int32_t role[kCap];
        int32_t outSlot[kCap];
        int32_t reach[kCap];
        StrSpan outArg[kCap];
        for (int32_t i = 0; i < keyN; ++i) {
            level[i] = 0;
            depth[i] = -1;
            role[i] = kNone;
            outSlot[i] = -1;
            reach[i] = kUndefined;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            int32_t argsN = 0;
            int outIdx = -1;
            if (uniqueOutputCompoundOperator(key[i], args, argsN, outIdx) != nullptr) {
                if (startsWithSpan(args[outIdx], "u_", 2)) continue;
                // An output that also stands at an input would be marked
                // twice in the fired premise: no candidate.
                bool repeated = false;
                for (int32_t a = 0; a < argsN && !repeated; ++a)
                    repeated = a != outIdx && equalSpans(args[a], args[outIdx]);
                if (repeated) continue;
                role[i] = goalShotSlotQualifies(key, keyN, i) ? kShot : kCandidate;
                outSlot[i] = outIdx;
                outArg[i] = args[outIdx];
                if (role[i] == kShot) reach[i] = 0;
                continue;
            }
            int32_t valueSlot = -1;
            bool compound = false;
            if (!functionValueShape(key[i], valueSlot, compound) || compound) continue;
            argsN = getArgsSpans(key[i], args, ExecutionParameters::MAX_ARITY);
            assert(valueSlot >= 0 && valueSlot < argsN
                && "chainedGoalShotLevels: a function value's output slot outside its arguments");
            role[i] = kFunctionValue;
            outSlot[i] = valueSlot;
            outArg[i] = args[valueSlot];
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (int32_t i = 0; i < keyN; ++i) {
                if (role[i] != kFunctionValue && role[i] != kCandidate) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argsN = getArgsSpans(key[i], args, ExecutionParameters::MAX_ARITY);
                int32_t deepest = 0;
                bool defined = true;
                for (int32_t a = 0; a < argsN && defined; ++a) {
                    if (a == outSlot[i] || startsWithSpan(args[a], "u_", 2)) continue;
                    int32_t shallowest = kUndefined;
                    for (int32_t k = 0; k < keyN; ++k) {
                        if (k == i || role[k] == kNone || reach[k] >= shallowest) continue;
                        if (equalSpans(outArg[k], args[a])) shallowest = reach[k];
                    }
                    defined = shallowest < kUndefined;
                    if (defined && shallowest > deepest) deepest = shallowest;
                }
                if (!defined) continue;
                const int32_t relaxed = deepest + (role[i] == kCandidate ? 1 : 0);
                assert(relaxed < kUndefined && "chainedGoalShotLevels: a depth beyond the premise count");
                if (relaxed < reach[i]) {
                    reach[i] = relaxed;
                    changed = true;
                }
            }
        }
        int32_t shots = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            if (role[i] == kNone || reach[i] >= kUndefined) continue;
            depth[i] = reach[i];
            output[i] = outArg[i];
            if (role[i] != kCandidate) continue;
            level[i] = reach[i];
            ++shots;
        }
        return shots;
    }

/// @brief Is @p expression a compound operator with `marker` at its
        ///        output and nowhere else?
        ///
        /// @details
        /// A positive compound operator expression (a configured operator
        /// whose compiled entity is not atomic; never the anchor) holding
        /// exactly one `marker` argument, at its one output slot; the other
        /// arguments may be anything. Two readers:
        /// - the deferred integration drain: a fired goal shot has this form,
        ///   and the drain runs the goal-driven rule search for such a record
        ///   whose firing rule is a goal's integration rule
        ///   (D-892);
        /// - the route-3 commit: an integration instruction whose marked goal
        ///   has this form is a compound operator's integration, whose inner
        ///   witnesses share the root's integration depth
        ///   (D-886).
        ///
        /// @param expression The marked expression (`u_` prefixes allowed).
        /// @return `true` iff it has the form.
        /// @invariant Read-only; mints nothing.
        /// @see goalShotSlotQualifies — the shot slot it comes from;
        ///      AdmissionMemory::drainDeferredIntegrationPreps,
        ///      AdmissionMemory::isAdmittedIntegration — the callers.
bool AdmissionPolicy::marksCompoundOutput(StrSpan expression) const {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        int32_t argsN = 0;
        int outIdx = -1;
        if (singleOutputCompoundOperator(expression, args, argsN, outIdx) == nullptr)
            return false;
        int32_t markers = 0;
        for (int32_t a = 0; a < argsN; ++a) {
            if (!equalSpans(args[a], StrSpan("marker", 6))) continue;
            if (a != outIdx) return false;
            ++markers;
        }
        return markers == 1;
    }

/// @brief Is @p elem a positive compound operator whose one output slot the
        ///        configuration lists as uniquely definable, and which?
        ///
        /// @details
        /// The shape test of a value that a compound operator fixes: a
        /// positive compound operator expression (a configured operator whose
        /// compiled entity is not atomic; never the anchor, never negated;
        /// `singleOutputCompoundOperator`) whose output index is in the core's
        /// `uniquelyDefinableIndices`. The arguments are not inspected. Three
        /// readers add their own argument tests on top:
        /// - `goalShotSlotQualifies`: the output a rule variable, every other
        ///   argument a `u_` name (D-892);
        /// - `IntegrationProcessor::markedUniqueCompoundOutput`: `marker` at
        ///   the output, every other argument a block name
        ///   (D-1041);
        /// - `IntegrationProcessor::recordNamedValue`: a statement whose
        ///   output is an ordinary witness and whose other arguments are no
        ///   unknowns (D-1038).
        /// An atomic operator (`in2`, `in3`), a relation, an operator whose
        /// output is not uniquely definable, a negated expression and the
        /// anchor answer `nullptr`.
        ///
        /// @param elem   Candidate expression span.
        /// @param args   Caller buffer of capacity at least
        ///               `ExecutionParameters::MAX_ARITY`; receives the
        ///               arguments when the shape holds.
        /// @param argsN  Receives the argument count when the shape holds.
        /// @param outIdx Receives the output slot index when the shape holds.
        /// @return The operator's configuration when the shape holds, else
        ///         `nullptr` (both answers are results).
        /// @invariant Pure read of the compiled definitions; allocates and
        ///            mints nothing.
        /// @see singleOutputCompoundOperator — the lower core it extends;
        ///      marksCompoundOutput — which keeps the lower core, since it does
        ///      not ask for a uniquely definable output.
const StaticCoreConfig* AdmissionPolicy::uniqueOutputCompoundOperator(
            StrSpan elem, StrSpan* args, int32_t& argsN, int& outIdx) const {
        const StaticCoreConfig* cfg = singleOutputCompoundOperator(elem, args, argsN, outIdx);
        if (cfg == nullptr || !isUniquelyDefinableSlot(*cfg, outIdx)) return nullptr;
        return cfg;
    }

/// @brief Do a rule's premises all evaluate as function values at
        ///        determined arguments, in some order (D-893, D-894,
        ///        D-1050,
        ///        D-1045)?
        ///
        /// @details
        /// The one walk of the computing-rule test, read by two callers: the
        /// integration asks whether a bound rule computes its head's output
        /// (`IntegrationProcessor::premisesComputeVariable`), and the goal-shot
        /// pass asks whether a shot's key is computed from the goal.
        /// Determined are the `u_` names, every argument of an anchor premise,
        /// and the outputs the walk adds. A premise evaluates when it is a
        /// function value that is read off (`functionValueIsReadOff`, the
        /// walk itself asking `functionValueShape` and answering a compound's
        /// recipe question on its frame stack, D-1011: a
        /// positive configured expression whose one output slot the
        /// configuration lists as uniquely definable, atomic, such as a
        /// function application `in2` or an operation `in3`, or a compound
        /// whose definition is a recipe, such as `mac`, t = d·w and
        /// e = p + t), its output holds a name that is not determined yet and
        /// its other arguments are determined; its output is then
        /// determined. The walk repeats until no
        /// premise evaluates. A premise that evaluates nothing (a typing, a
        /// relation, a negated premise, an operator whose output is already
        /// determined, a compound whose definition constructs an object)
        /// makes the answer false: such a compound's value is not read off,
        /// it has to be constructed, and a rule over such values cannot stand
        /// in for a definition (ENT2's lemma "powSeq, fold give power" is no
        /// recipe).
        ///
        /// @param premises The premises, in rule order (at most 64); a name
        ///                 the goal or a bound head fixes is spelled `u_`.
        /// @param premiseN Their number.
        /// @param variable A name that must be determined at the end, or an
        ///                 empty span when only the premises' evaluation is
        ///                 asked (the goal-shot key).
        /// @param depth    The nesting depth of recipe definitions this walk
        ///                 reads: 0 for a rule, one more for each definition
        ///                 `compoundDefinitionIsRecipe` opens (asserted below
        ///                 8: a direct caller passes a depth within the
        ///                 bound, and `compoundDefinitionIsRecipe` answers no
        ///                 recipe before it would pass 8).
        /// @return True iff every premise, the anchor aside, evaluated and,
        ///         when @p variable is not empty, @p variable is determined.
        /// @invariant Pure read of the texts and the configuration; mints
        ///            nothing; 0% heap (the definitions are read on the
        ///            worker's string scratch arena, rewound on return).
        /// @see IntegrationProcessor::premisesComputeVariable — the
        ///      integration's reader;
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      goal-shot pass; compoundDefinitionIsRecipe — the compound
        ///      premise.
bool AdmissionPolicy::premisesEvaluate(const StrSpan* premises, int32_t premiseN,
            StrSpan variable, int32_t depth) const {
        constexpr int32_t kDepthBound = 8;
        const auto fixed = [](StrSpan arg) { return startsWithSpan(arg, "u_", 2); };
        // One frame per walk: the asked walk at the bottom, above it the walk
        // of the recipe definition a compound premise of the walk below opens
        // (D-1011: an explicit stack, no call recursion). A frame asks its
        // premises in order whether each is a function value that is read off;
        // a compound one is answered by the frame above it, over the leaves its
        // definition flattens to, which the asking frame holds.
        struct WalkFrame {
            const StrSpan* premises;
            int32_t premiseN;
            StrSpan variable;
            int32_t depth;
            int32_t k;
            int32_t pendingOut;
            LbArena::Mark mark;
            bool used[64];
            bool readOff[64];
            int32_t outputOf[64];
            StrSpan leaves[kRecipeLeafCap];
        };
        WalkFrame frames[kDepthBound];
        const auto open = [&](WalkFrame& f, const StrSpan* walked, int32_t walkedN, StrSpan wanted,
                int32_t walkDepth) {
            assert(walkedN >= 0 && walkedN <= 64 && "premisesEvaluate: a rule of at most 64 premises");
            assert(walkDepth >= 0 && walkDepth < kDepthBound
                && "premisesEvaluate: recipe definitions nest at most 8 deep");
            f.premises = walked;
            f.premiseN = walkedN;
            f.variable = wanted;
            f.depth = walkDepth;
            f.k = 0;
            f.pendingOut = -1;
            for (int32_t k = 0; k < walkedN; ++k) {
                f.used[k] = isAnchorSpan(walked[k]);
                f.readOff[k] = false;
                f.outputOf[k] = 0;
            }
        };
        // The walk proper, once every premise's read-off answer is in:
        // determined are the u_ names, the anchor arguments and the outputs
        // it adds, until no premise evaluates.
        const auto evaluate = [&](WalkFrame& f) -> bool {
            constexpr int32_t kDeterminedCap = 64 * ExecutionParameters::MAX_ARITY;
            StrSpan determined[kDeterminedCap];
            int32_t determinedN = 0;
            const auto isDetermined = [&](StrSpan arg) {
                if (fixed(arg)) return true;
                for (int32_t d = 0; d < determinedN; ++d)
                    if (equalSpans(determined[d], arg)) return true;
                return false;
            };
            const auto determine = [&](StrSpan arg) {
                if (isDetermined(arg)) return;
                assert(determinedN < kDeterminedCap && "premisesEvaluate: determined names exceed their table");
                determined[determinedN++] = arg;
            };
            for (int32_t k = 0; k < f.premiseN; ++k) {
                if (!isAnchorSpan(f.premises[k])) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(f.premises[k], args, ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a) determine(args[a]);
            }
            for (bool progress = true; progress;) {
                progress = false;
                for (int32_t k = 0; k < f.premiseN; ++k) {
                    if (f.used[k] || !f.readOff[k]) continue;
                    const StrSpan premise = f.premises[k];
                    const int32_t out = f.outputOf[k];
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
                    assert(out >= 0 && out < argN && "premisesEvaluate: a configured output lies within the premise");
                    if (isDetermined(args[out])) continue;
                    bool evaluates = true;
                    for (int32_t a = 0; a < argN && evaluates; ++a) {
                        if (a == out) continue;
                        evaluates = isDetermined(args[a]);
                    }
                    if (!evaluates) continue;
                    f.used[k] = true;
                    determine(args[out]);
                    progress = true;
                }
            }
            for (int32_t k = 0; k < f.premiseN; ++k)
                if (!f.used[k]) return false;
            return f.variable.len == 0 || isDetermined(f.variable);
        };
        ScratchArena& arena = workerStringScratch();
        open(frames[0], premises, premiseN, variable, depth);
        int32_t top = 0;
        bool answered = false;
        while (true) {
            WalkFrame& f = frames[top];
            if (f.pendingOut >= 0) {
                // The walk above answered whether premise k's definition is
                // a recipe; its spelled leaves leave with its frame.
                arena.rewind(f.mark);
                if (answered) {
                    f.readOff[f.k] = true;
                    f.outputOf[f.k] = f.pendingOut;
                }
                f.pendingOut = -1;
                ++f.k;
                continue;
            }
            if (f.k < f.premiseN) {
                if (f.used[f.k]) {
                    ++f.k;
                    continue;
                }
                int32_t out = -1;
                bool compound = false;
                if (!functionValueShape(f.premises[f.k], out, compound)) {
                    ++f.k;
                    continue;
                }
                if (!compound) {
                    f.readOff[f.k] = true;
                    f.outputOf[f.k] = out;
                    ++f.k;
                    continue;
                }
                // compoundDefinitionIsRecipe at this frame's depth: the
                // definition's leaves, walked one level deeper.
                f.mark = arena.mark();
                int32_t leafN = 0;
                if (!flattenRecipeDefinition(f.premises[f.k], out, f.depth, arena, f.leaves, leafN)) {
                    arena.rewind(f.mark);
                    ++f.k;
                    continue;
                }
                f.pendingOut = out;
                assert(top + 1 < kDepthBound && "premisesEvaluate: recipe definitions nest at most 8 deep");
                open(frames[top + 1], f.leaves, leafN, StrSpan("o_", 2), f.depth + 1);
                ++top;
                continue;
            }
            answered = evaluate(f);
            if (top == 0) return answered;
            --top;
        }
    }

/// @brief Is the definition of a compound operator premise a recipe of
        ///        function values for its output
        ///        (D-1045)?
        ///
        /// @details
        /// @p premise is a positive configured compound operator (its
        /// compiled entity exists and is not atomic; asserted) whose output
        /// slot @p outputSlot is asked for while every other argument is
        /// known. Its definition is a recipe when its compiled entity is an
        /// existence or a conjunction whose elements, read as premises with
        /// the operator's other arguments determined, its output open and the
        /// definition's own bound variables open, all evaluate by the walk of
        /// `premisesEvaluate`, the output determined at the end. An element
        /// that is no definition of the configuration
        /// (`CompiledDefinitionRegistry::configuredNames`) and whose compiled
        /// entity is an existence or a conjunction (a numbered
        /// `existence<N>` or `and<N>`) is followed: its elements take its
        /// place, its parameters replaced by the element's arguments and its
        /// bound variables renamed apart. The compile gives a numbered entity
        /// a configuration entry of its own without output slots
        /// (`StructuralCompiler::extendCoreExpressionMap`), so "configured"
        /// means a name of the configuration, not a configuration entry, as
        /// in `definitionComputesOutput`
        /// (D-1048).
        /// A configured compound element evaluates only when its own
        /// definition is a recipe (the walk answers that question one level
        /// deeper on its own frame stack, D-1011). Any other definition (an implication, a
        /// disjunction) and any element that evaluates nothing (a negated
        /// element, a typing, a relation, a hidden object such as
        /// `placeVal`'s term sequence) make the answer false. `mac[+,*,p,d,w,e]`
        /// (t = d·w, e = p + t) is a recipe for e.
        ///
        /// A recipe is bounded: its definitions nest fewer than 8 levels deep
        /// (this function is asked at @p depth and walks at @p depth + 1,
        /// which must stay below 8), it flattens to at most 64 function
        /// values, read from at most 256 elements, and each entity read names
        /// at most 84 parameters and bound variables (4 × `MAX_ARITY`). A
        /// definition beyond a bound is no recipe.
        ///
        /// The elements are spelled for the walk: the operator's determined
        /// parameters keep their `u_` tokens, the output becomes the open
        /// name `o_`, and a bound variable `x` of the n-th entity read becomes
        /// `v<n>_x`.
        ///
        /// @param premise    The compound premise (positive, configured,
        ///                   compiled entity not atomic; asserted).
        /// @param outputSlot Its configured output slot (asserted within the
        ///                   premise).
        /// @param depth      The walk's depth at the premise; the elements
        ///                   are walked at @p depth + 1.
        /// @return True iff the definition is a recipe for the output, within
        ///         the bounds above.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap (the worker's string
        ///            scratch arena, rewound on return).
        /// @see premisesEvaluate — the walk it asks, which answers the same
        ///      question for nested compounds itself;
        ///      flattenRecipeDefinition — the flattening it walks.
bool AdmissionPolicy::compoundDefinitionIsRecipe(StrSpan premise, int32_t outputSlot,
            int32_t depth) const {
        ScratchArena& arena = workerStringScratch();
        ScratchScope frame(arena);
        StrSpan leaves[kRecipeLeafCap];
        int32_t leafN = 0;
        if (!flattenRecipeDefinition(premise, outputSlot, depth, arena, leaves, leafN)) return false;
        return premisesEvaluate(leaves, leafN, StrSpan("o_", 2), depth + 1);
    }

/// @brief Flatten the definition of a compound operator premise into the
        ///        function-value leaves the recipe test walks
        ///        (D-1048).
        ///
        /// @details
        /// The flattening of `compoundDefinitionIsRecipe`, shared with the
        /// evaluation of a recipe from known statements
        /// (`IntegrationProcessor::evaluateRecipeFromKnownStatements`).
        /// @p premise is a positive configured compound operator whose
        /// compiled entity exists and is not atomic (asserted). When that
        /// entity is an existence or a conjunction, its elements are spelled
        /// for the walk: the operator's parameters keep their `u_` tokens
        /// (the k-th parameter of the compiled signature stands for the
        /// premise's k-th argument), the parameter at @p outputSlot becomes
        /// the open name `o_`, and a bound variable `x` of the n-th entity
        /// read becomes `v<n>_x`. An element that is no definition of the
        /// configuration (`CompiledDefinitionRegistry::configuredNames`) and
        /// whose compiled entity is an existence or a conjunction (a
        /// numbered `existence<N>` or `and<N>`) is followed: its elements
        /// take its place, its parameters replaced by the element's
        /// arguments. The compile gives such a numbered entity a
        /// configuration entry of its own without output slots
        /// (`StructuralCompiler::extendCoreExpressionMap`), so the test is
        /// the name's membership in the configuration, not the presence of
        /// an entry, as in `definitionComputesOutput`. Every other element is
        /// a leaf, written to @p leaves in queue order.
        ///
        /// The answer is false, with @p leafN unspecified, when the
        /// operator's definition is no existence or conjunction, when the
        /// walk would pass the depth bound (@p depth + 1 reaches 8), when a
        /// queued element is negated, when more than
        /// `kRecipeLeafCap` leaves or `4 * kRecipeLeafCap` queued elements
        /// arise, or when an entity names more than 4 × `MAX_ARITY`
        /// parameters and bound variables: such a definition is no recipe.
        ///
        /// @param premise    The compound premise (positive, configured,
        ///                   compiled entity not atomic; asserted).
        /// @param outputSlot Its configured output slot (asserted within the
        ///                   premise).
        /// @param depth      The walk's depth at the premise.
        /// @param arena      The string scratch arena the spelled leaves are
        ///                   written to; the caller's scope keeps them.
        /// @param leaves     Caller array of `kRecipeLeafCap` spans that
        ///                   receives the leaves.
        /// @param leafN      Receives the number of leaves when the answer is
        ///                   true.
        /// @return True iff the definition flattens within the bounds above.
        /// @invariant Reads the configuration and the compiled entities only;
        ///            mints nothing; 0% heap (writes only to @p arena).
        /// @see compoundDefinitionIsRecipe,
        ///      IntegrationProcessor::evaluateRecipeFromKnownStatements — the
        ///      readers; definitionComputesOutput — the same follow test.
bool AdmissionPolicy::flattenRecipeDefinition(StrSpan premise, int32_t outputSlot, int32_t depth,
            ScratchArena& arena, StrSpan* leaves, int32_t& leafN) const {
        assert(depth >= 0 && "flattenRecipeDefinition: a walk depth is not negative");
        assert(premise.len > 0 && premise.ptr[0] == '('
            && "flattenRecipeDefinition: a positive compound premise");
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionSpan(premise));
        assert(entity != nullptr && entity->category != EntityCategory::Atomic
            && "flattenRecipeDefinition: the premise's compiled entity is a compound");
        assert(leaves != nullptr && "flattenRecipeDefinition: a leaf buffer");
        leafN = 0;
        if (entity->category != EntityCategory::Existence && entity->category != EntityCategory::And) return false;
        // The bounds of a recipe: a definition beyond one is no recipe.
        constexpr int32_t kDepthBound = 8;
        constexpr int32_t kQueueCap = 4 * kRecipeLeafCap;
        if (depth + 1 >= kDepthBound) return false;
        const StrSpan open("o_", 2);
        StrSpan queue[kQueueCap];
        int32_t queueN = 0;
        int32_t entityRead = 0;
        // Spell the elements of one entity for the walk: a parameter takes
        // the argument at its slot, a bound variable a fresh open name. False
        // when the entity names more than the rename table holds or its
        // elements overflow the queue: then the definition is no recipe.
        const auto spellElements = [&](const StaticLogicalEntity& definition, const StrSpan* values, int32_t valueN) {
            StrSpan parameters[ExecutionParameters::MAX_ARITY];
            const int32_t parameterN = getArgsSpans(definition.signature, parameters,
                ExecutionParameters::MAX_ARITY);
            assert(parameterN == valueN && "flattenRecipeDefinition: an entity read at its own arity");
            constexpr int32_t kRenameCap = 4 * ExecutionParameters::MAX_ARITY;
            StrReplacement renames[kRenameCap];
            int32_t renameN = 0;
            for (int32_t a = 0; a < parameterN; ++a) renames[renameN++] = StrReplacement{ parameters[a], values[a] };
            char prefix[16];
            const int prefixN = std::snprintf(prefix, sizeof(prefix), "v%d_", static_cast<int>(entityRead));
            assert(prefixN > 0 && prefixN < static_cast<int>(sizeof(prefix))
                && "flattenRecipeDefinition: the bound-variable prefix fits");
            ++entityRead;
            for (const StrSpan element : definition.elements) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a) {
                    bool known = false;
                    for (int32_t r = 0; r < renameN && !known; ++r) known = equalSpans(renames[r].key, args[a]);
                    if (known) continue;
                    if (renameN == kRenameCap) return false;
                    renames[renameN++] = StrReplacement{ args[a],
                        StrSpan(concatScratch(arena, { StrSpan(prefix, prefixN), args[a] })) };
                }
            }
            for (const StrSpan element : definition.elements) {
                if (queueN == kQueueCap) return false;
                queue[queueN++] = StrSpan(replaceKeysScratch(arena, element, renames, renameN));
            }
            return true;
        };
        {
            StrSpan values[ExecutionParameters::MAX_ARITY];
            StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
            const int32_t premiseArgN = getArgsSpans(premise, premiseArgs, ExecutionParameters::MAX_ARITY);
            assert(outputSlot >= 0 && outputSlot < premiseArgN
                && "flattenRecipeDefinition: the output slot lies within the premise");
            StrSpan parameters[ExecutionParameters::MAX_ARITY];
            const int32_t parameterN = getArgsSpans(entity->signature, parameters,
                ExecutionParameters::MAX_ARITY);
            assert(parameterN == premiseArgN && "flattenRecipeDefinition: the premise has its entity's arity");
            for (int32_t a = 0; a < parameterN; ++a) {
                assert(startsWithSpan(parameters[a], "u_", 2)
                    && "flattenRecipeDefinition: a compiled signature lists u_ parameters");
                values[a] = a == outputSlot ? open : parameters[a];
            }
            if (!spellElements(*entity, values, parameterN)) return false;
        }
        for (int32_t q = 0; q < queueN; ++q) {
            const StrSpan element = queue[q];
            if (element.len == 0 || element.ptr[0] != '(') return false;
            const StrSpan name = extractExpressionSpan(element);
            const StaticLogicalEntity* inner = definitions.staticImage().compiledEntity(name);
            const bool configured = definitions.staticImage().isConfigured(name);
            if (!configured && inner != nullptr
                    && (inner->category == EntityCategory::Existence || inner->category == EntityCategory::And)) {
                StrSpan values[ExecutionParameters::MAX_ARITY];
                const int32_t valueN = getArgsSpans(element, values, ExecutionParameters::MAX_ARITY);
                if (!spellElements(*inner, values, valueN)) return false;
                continue;
            }
            if (leafN == kRecipeLeafCap) return false;
            leaves[leafN++] = element;
        }
        return true;
    }

/// @brief Has a premise the shape of a function value: a positive configured
        ///        expression with one output slot that is uniquely definable
        ///        (D-1045)?
        ///
        /// @details
        /// The shape test of `functionValueIsReadOff`, shared with the walk of
        /// `premisesEvaluate`, which answers the recipe question of a compound
        /// premise itself, without asking `compoundDefinitionIsRecipe` (D-1011:
        /// no call recursion). True when @p premise starts with `(` (positive),
        /// its core has a configuration with exactly one output slot and the
        /// configuration lists that slot as uniquely definable; then
        /// @p outputSlot is that slot and @p compound says whether the core's
        /// compiled entity exists and is not atomic (its value is read off only
        /// when its definition is a recipe). A function application `in2` or an
        /// operation `in3` has the shape and is not compound; a typing, a
        /// relation and a negated premise do not have it.
        ///
        /// @param premise    The premise text.
        /// @param outputSlot Receives the output slot; written only when the
        ///                   answer is true.
        /// @param compound   Receives whether the compiled entity is a
        ///                   compound; written only when the answer is true.
        /// @return True iff @p premise has the shape.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap.
        /// @see functionValueIsReadOff, premisesEvaluate — the readers.
bool AdmissionPolicy::functionValueShape(StrSpan premise, int32_t& outputSlot, bool& compound) const {
        if (premise.len == 0 || premise.ptr[0] != '(') return false;
        const StrSpan core = extractExpressionSpan(premise);
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(core);
        if (config == nullptr || config->outputIndices.size() != 1) return false;
        const int32_t out = config->outputIndices[0];
        if (!isUniquelyDefinableSlot(*config, out)) return false;
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(core);
        outputSlot = out;
        compound = entity != nullptr && entity->category != EntityCategory::Atomic;
        return true;
    }

/// @brief Is a premise a function value that is read off at known arguments
        ///        (D-1045)?
        ///
        /// @details
        /// The one predicate of "a function value" for both floor exceptions
        /// of the marked rule search and for the walk of `premisesEvaluate`:
        /// a positive configured expression with exactly one output slot that
        /// the configuration lists as uniquely definable, which is atomic (its
        /// compiled entity is atomic or absent: a function application `in2`,
        /// an operation `in3`) or a compound whose definition is a recipe of
        /// such values (`compoundDefinitionIsRecipe`, which reads the
        /// operator's other arguments as known by definition, so no argument
        /// of @p premise needs to be determined). Its value is read off, not
        /// constructed. A relation, a typing, a negated premise, an operator
        /// whose output is not uniquely definable and a compound whose
        /// definition constructs an object are not.
        ///
        /// @param premise    The premise text.
        /// @param depth      The depth of the walk that asks (0 for a rule);
        ///                   a compound's definition is read one level
        ///                   deeper.
        /// @param outputSlot Receives the output slot; written only when the
        ///                   answer is true.
        /// @return True iff @p premise is such a function value.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap.
        /// @see premisesEvaluate, presentPremisesNameShotValues — the readers;
        ///      compoundDefinitionIsRecipe.
bool AdmissionPolicy::functionValueIsReadOff(StrSpan premise, int32_t depth, int32_t& outputSlot) const {
        int32_t out = -1;
        bool compound = false;
        if (!functionValueShape(premise, out, compound)) return false;
        if (compound && !compoundDefinitionIsRecipe(premise, out, depth)) return false;
        outputSlot = out;
        return true;
    }

/// @brief Does the compiled definition of a compound operator compute its
        ///        one output, or does it only describe it
        ///        (D-1046)?
        ///
        /// @details
        /// The question is asked of a configured operator whose compiled
        /// entity is a compound (not atomic) and whose configuration lists
        /// one output slot (`ce::CoreExpressionConfig::outputIndices`). The
        /// answer is true when some operator element of its compiled
        /// definition holds the operator's output variable at one of that
        /// element's own configured output slots: `fold`'s output p stands at
        /// the value slot of `in2[m,p,g]`, `placeVal`'s output at `fold`'s
        /// output slot, `mac`'s output at the result slot of `in3`. Such a
        /// definition computes the output once its hidden objects are known.
        /// The answer is false when the output stands only at slots that are
        /// no output slot of the element holding it: `termSeq`'s output T
        /// stands in the typing `sequence[…,T]`, which has no output slot,
        /// and as the function of `in2[i,t,T]` inside its for-all part, which
        /// is an input of `in2`. Such a definition only describes the output;
        /// opening it can only test known objects as candidates.
        ///
        /// The walk starts at the operator's compiled entity and follows the
        /// output from an entity to the elements that hold it:
        /// - an element that is no definition of the configuration
        ///   (`CompiledDefinitionRegistry::configuredNames`) and whose compiled
        ///   entity is an existence, a conjunction or an implication (a
        ///   numbered `existence<N>`, `and<N>` or `implication<N>`) is
        ///   followed: its parameters take the element's arguments, so the
        ///   output stands at the parameters where the element holds it. An
        ///   implication's elements are its premises and its conclusion, and
        ///   all of them are walked. The compile gives a numbered entity a
        ///   configuration entry of its own without output slots
        ///   (`StructuralCompiler::extendCoreExpressionMap`), so "configured"
        ///   means a name of the configuration, not a configuration entry;
        /// - an element that is a definition of the configuration (an atomic
        ///   operator such as `in2` or `in3`, a relation, a typing, a compound
        ///   operator such as `fold`) counts by its own configured output
        ///   slots and is not descended into;
        /// - a negated element, and a numbered element whose compiled entity
        ///   is a disjunction, counts for nothing and is not followed. Every
        ///   other element of a compiled definition is a definition of the
        ///   configuration or a numbered entity with a compiled entity of
        ///   one of these four categories (asserted).
        /// The operator's own compiled entity is walked in the same way when
        /// it is an existence, a conjunction or an implication; a definition
        /// of another category (a disjunction, such as a gate's truth table)
        /// computes nothing. Only elements that hold the output among their
        /// arguments are looked at: a bound variable of a definition is never
        /// the output.
        ///
        /// The walk reads at most 256 entities (the operator's own included).
        /// A definition that needs more is answered true, "computes": that is
        /// the answer that changes nothing, since the reader holds a
        /// definition only where the answer is false.
        ///
        /// The name must be a configured operator whose compiled entity is a
        /// compound with one configured output slot (asserted): the reader
        /// asks only about a part that `goalShotSlotQualifies` accepted.
        ///
        /// @param operatorName The operator's name (the core of an
        ///                     expression, `extractExpressionSpan`): a
        ///                     configured operator with a compound compiled
        ///                     entity and one output slot (asserted).
        /// @return True iff the operator's definition holds its output at a
        ///         configured output slot of one of its elements, or exceeds
        ///         the walk's bound.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap (a bounded stack
        ///            queue).
        /// @see IntegrationProcessor::holdDefinitionsOfComputedCompounds — the
        ///      reader, which closes such a definition only below an
        ///      open-output compound; compoundDefinitionIsRecipe — the walk it
        ///      mirrors.
bool AdmissionPolicy::definitionComputesOutput(StrSpan operatorName) const {
        assert(isConfiguredOperatorCore(operatorName) && "definitionComputesOutput: a configured operator");
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(operatorName);
        assert(entity != nullptr && entity->category != EntityCategory::Atomic
            && "definitionComputesOutput: the operator's compiled entity is a compound");
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(operatorName);
        assert(config != nullptr && config->outputIndices.size() == 1
            && "definitionComputesOutput: an operator has one output slot");
        const auto followed = [](const StaticLogicalEntity& definition) {
            return definition.category == EntityCategory::Existence || definition.category == EntityCategory::And
                || definition.category == EntityCategory::Implication;
        };
        if (!followed(*entity)) return false;
        // One bit per parameter slot of an entity: the slots that hold the
        // operator's output.
        static_assert(ExecutionParameters::MAX_ARITY <= 32,
            "definitionComputesOutput: a slot mask holds every argument slot");
        struct Visit {
            const StaticLogicalEntity* entity;
            int32_t arity;
            uint32_t outputSlots;
        };
        constexpr int32_t kEntityBound = 256;
        Visit queue[kEntityBound];
        int32_t queueN = 0;
        {
            const int32_t output = config->outputIndices[0];
            StrSpan parameters[ExecutionParameters::MAX_ARITY];
            const int32_t parameterN = getArgsSpans(entity->signature, parameters,
                ExecutionParameters::MAX_ARITY);
            assert(output >= 0 && output < parameterN
                && "definitionComputesOutput: the output slot lies within the operator's signature");
            queue[queueN++] = Visit{ entity, parameterN, uint32_t(1) << output };
        }
        for (int32_t q = 0; q < queueN; ++q) {
            const StaticLogicalEntity& definition = *queue[q].entity;
            const uint32_t outputParameters = queue[q].outputSlots;
            StrSpan parameters[ExecutionParameters::MAX_ARITY];
            const int32_t parameterN = getArgsSpans(definition.signature, parameters,
                ExecutionParameters::MAX_ARITY);
            assert(parameterN == queue[q].arity && "definitionComputesOutput: an entity read at its own arity");
            for (const StrSpan text : definition.elements) {
                assert(!text.empty() && "definitionComputesOutput: a compiled element has a text");
                if (text.ptr[0] == '!') continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
                // The element's slots that hold the output: an argument that
                // is one of the entity's output parameters.
                uint32_t outputArgs = 0;
                for (int32_t a = 0; a < argN; ++a)
                    for (int32_t p = 0; p < parameterN; ++p)
                        if (((outputParameters >> p) & 1u) != 0 && equalSpans(args[a], parameters[p])) {
                            outputArgs |= uint32_t(1) << a;
                            break;
                        }
                if (outputArgs == 0) continue;
                const StrSpan name = extractExpressionSpan(text);
                // A definition of the configuration counts by its own output
                // slots. A numbered entity is no definition of the
                // configuration, though the compile gives it a configuration
                // entry of its own without output slots
                // (`StructuralCompiler::extendCoreExpressionMap`).
                if (definitions.staticImage().isConfigured(name)) {
                    const StaticCoreConfig* elementConfig = definitions.staticImage().coreConfig(name);
                    assert(elementConfig != nullptr
                        && "definitionComputesOutput: a definition of the configuration has its entry");
                    for (const int32_t out : elementConfig->outputIndices) {
                        assert(out >= 0 && out < argN
                            && "definitionComputesOutput: a configured output lies within the element");
                        if (((outputArgs >> out) & 1u) != 0) return true;
                    }
                    continue;
                }
                // A numbered entity: followed, except a disjunction.
                const StaticLogicalEntity* inner = definitions.staticImage().compiledEntity(name);
                assert(inner != nullptr && "definitionComputesOutput: a numbered element has its compiled entity");
                if (inner->category == EntityCategory::Or) continue;
                assert(followed(*inner) && "definitionComputesOutput: a numbered element is an existence, "
                    "a conjunction, an implication or a disjunction");
                // The bound of the walk: a definition beyond it computes.
                if (queueN == kEntityBound) return true;
                queue[queueN++] = Visit{ inner, argN, outputArgs };
            }
        }
        return false;
    }

/// @brief Does a rule below the four-premise floor ask a goal shot only for
        ///        a function value at the shot's own names
        ///        (D-1051)?
        ///
        /// @details
        /// The second floor exception of the marked rule search
        /// (`IntegrationProcessor::forEachGoalDemandVariant`, goal shots only;
        /// the first is `premisesEvaluate`, D-894). @p premises are the rule's
        /// premises as the rule states them, before the head binding;
        /// @p carrying is the premise that carries the shot's open value at
        /// its output slot; the search hands only a positive configured
        /// operator premise with one output slot, never the anchor (asserted).
        /// The answer is true when all three hold:
        /// 1. the carrying premise is a function value that is read off
        ///    (`functionValueIsReadOff`, the predicate `premisesEvaluate`
        ///    reads: atomic, or a compound whose definition is a recipe,
        ///    with its output slot listed as uniquely definable): its value
        ///    is read off, not constructed;
        /// 2. at least one present premise is positive and not the anchor;
        /// 3. every present premise other than the anchor names at least one
        ///    of @p headBound, the rule variables the head binding fixed to
        ///    the shot's names (never a `u_` name the rule already had, never
        ///    an argument of the rule's anchor premise: an anchor constant is
        ///    no value of the shot).
        /// A present premise is every premise other than the carrying one that
        /// does not name the carrying premise's output, the anchor included,
        /// exactly the set the search keys its demand with. Such a demand
        /// fires only on facts about the shot's own values, so it names one
        /// value per fact; the floor guards demands that are keyed weakly.
        ///
        /// @param premises   The rule's premises, unbound, in rule order (at
        ///                   most 64).
        /// @param premiseN   Their number.
        /// @param carrying   The index of the premise that carries the open
        ///                   value (asserted in range).
        /// @param headBound  The rule variables the head binding fixed, the
        ///                   anchor premise's arguments aside.
        /// @param headBoundN Their number (at most `MAX_ARITY`).
        /// @return True iff the three conditions hold.
        /// @invariant Pure read of the texts and the configuration; mints
        ///            nothing; 0% heap.
        /// @see premisesEvaluate — the first exception;
        ///      IntegrationProcessor::forEachGoalDemandVariant — the reader.
bool AdmissionPolicy::presentPremisesNameShotValues(const StrSpan* premises, int32_t premiseN,
            int32_t carrying, const StrSpan* headBound, int32_t headBoundN) const {
        assert(premiseN >= 0 && premiseN <= 64
            && "presentPremisesNameShotValues: a rule of at most 64 premises");
        assert(carrying >= 0 && carrying < premiseN
            && "presentPremisesNameShotValues: the carrying premise lies within the rule");
        assert(headBoundN >= 0 && headBoundN <= ExecutionParameters::MAX_ARITY
            && "presentPremisesNameShotValues: at most one bound variable per head slot");
        const auto isAnchor = [](StrSpan e) {
            return e.len >= 7 && equalSpans(StrSpan(e.ptr, 7), StrSpan("(Anchor", 7));
        };
        const auto namesArgument = [](StrSpan expression, StrSpan argument) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argN; ++a)
                if (equalSpans(args[a], argument)) return true;
            return false;
        };
        // 1. The carrying premise is a function value that is read off at
        // known arguments, not constructed. The search hands only a positive
        // configured operator with one output slot.
        const StrSpan carrier = premises[carrying];
        assert(carrier.len > 0 && carrier.ptr[0] == '(' && !isAnchor(carrier)
            && "presentPremisesNameShotValues: the carrying premise is a positive operator premise");
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(extractExpressionSpan(carrier));
        assert(config != nullptr && config->outputIndices.size() == 1
            && "presentPremisesNameShotValues: the carrying premise is an operator with one output slot");
        (void)config;
        int32_t out = -1;
        if (!functionValueIsReadOff(carrier, 0, out)) return false;
        StrSpan carrierArgs[ExecutionParameters::MAX_ARITY];
        const int32_t carrierArgN = getArgsSpans(carrier, carrierArgs, ExecutionParameters::MAX_ARITY);
        assert(out >= 0 && out < carrierArgN
            && "presentPremisesNameShotValues: a configured output lies within the premise");
        const StrSpan value = carrierArgs[out];
        // 2. and 3. Every present premise, the anchor aside, names a variable
        // the head fixed, and at least one of them is positive.
        int32_t positive = 0;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == carrying || isAnchor(premises[k]) || namesArgument(premises[k], value)) continue;
            if (premises[k].len > 0 && premises[k].ptr[0] == '(') ++positive;
            bool names = false;
            for (int32_t b = 0; b < headBoundN && !names; ++b) names = namesArgument(premises[k], headBound[b]);
            if (!names) return false;
        }
        return positive >= 1;
    }

/// @brief May input slot @p inputPos of premise @p index mint an
        ///        UNTAGGED input-slot demand key — the witness-release
        ///        analysis (D-288)?
        ///
        /// @details
        /// The algebra-map sibling of the ordis input-slot candidate loop,
        /// sharing its three structural conditions on the candidate (the
        /// argument at the premise's config input slot @p inputPos):
        /// (1) the candidate also sits at a config input slot of the HEAD,
        /// (2) confinement — the candidate appears in no other key element
        /// (the head is allowed), (3) concreteness — every other argument
        /// of the marked premise appears in some other key element (anchor
        /// included), a repeated candidate failing. A negated or anchor
        /// premise, a non-config core (equality), an operator-less head,
        /// and an out-of-range slot are defined misses. Checked LAST, the
        /// fan-out gate: at least
        /// `ExecutionParameters::kInputSlotDemandMinPremises` NON-anchor
        /// premises (the D-267 RT lesson, mirrored). The qualifying shape
        /// is the C8 difference-transport rule: its `x + z = y` premise
        /// carries the witness `z` at an input slot of both the premise and
        /// the head while the three product/sum premises bind `x` and `y` —
        /// the fired (instantiated) key is byte-identical to the marker
        /// form under which the order-witness product parks in
        /// `rejectedMap`.
        ///
        /// @param key      The rule's premise run (anchor included).
        /// @param keyN     The premise count.
        /// @param index    The candidate premise slot.
        /// @param inputPos The position within the premise operator's
        ///                 `inputIndices` (NOT the raw argument index).
        /// @param value    The head expression text.
        /// @return `true` iff the (premise, input slot) pair installs an
        ///         untagged demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see makeNormalizedKeysForAdmission — the fourth qualification
        ///      pass; `ordis2DemandSlotQualifies` — the compound-slot
        ///      sibling; `isAdmittedIncludingAncestors` — the consumer-side
        ///      probe the route's keys are read through.
bool AdmissionPolicy::inputSlotDemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value) const {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        int32_t argsN = 0;
        int idx = -1;
        if (!resolveInputSlotCandidate(key[index], inputPos, args, argsN, idx))
            return false;
        const StrSpan cand = args[idx];

        // (1) Candidate at a config input slot of the HEAD — the demanded
        // witness must feed the head, or releasing it buys nothing.
        if (value.len > 0 && value.ptr[0] == '!') return false;
        const StaticCoreConfig* headCfg =
            definitions.staticImage().coreConfig(extractExpressionSpan(value));
        if (headCfg == nullptr) return false;
        StrSpan headArgs[ExecutionParameters::MAX_ARITY];
        const int32_t headArgsN = getArgsSpans(value, headArgs,
                                               ExecutionParameters::MAX_ARITY);
        bool atHeadInput = false;
        for (const int hIdx : headCfg->inputIndices) {
            if (hIdx >= 0 && hIdx < headArgsN
                && equalSpans(headArgs[hIdx], cand)) {
                atHeadInput = true;
                break;
            }
        }
        if (!atHeadInput) return false;

        // (2) Confinement + (3) concreteness.
        if (!isConfinedWithConcreteOtherArgs(key, keyN, index, args, argsN, idx))
            return false;

        // MINIMUM PREMISE COUNT, checked LAST.
        return countNonAnchorPremises(key, keyN)
            >= ExecutionParameters::kInputSlotDemandMinPremises;
    }

/// @brief Decide whether one (premise, input slot) pair of a
        ///        RECEIVED THEOREM rule installs an untagged input-slot
        ///        demand variant through the theorem-relation route
        ///        (D-370) — the fifth,
        ///        independent qualification pass of
        ///        `makeNormalizedKeysForAdmission`.
        ///
        /// @details
        /// The route the D2 remainder-uniqueness stall needed: the
        /// difference witness of `q < q'` sits at an INPUT slot of the
        /// two-input `in3`, its only flat consumer (`a<b ∧ a+k=b → k≠0`)
        /// has a negated-equality head and two non-anchor premises, so the
        /// D-288 route (head-input condition, premise floor) never files
        /// the demand and the witness parks forever. This route replaces
        /// the head-input condition and the premise floor with a
        /// STRUCTURAL description of the rule: a received theorem whose
        /// other premises are all compound relations.
        ///
        /// A pair qualifies iff ALL hold: (1) the rule is a received theorem
        /// — its key carries an anchor element, no premise argument is
        /// `u_`-prefixed (so the install's D-32 `productOfDisintegration`
        /// is false) and the justification is not integration; (2) the
        /// marked premise is a positive config-operator application and
        /// `inputPos` names one of its config input slots; (3) every OTHER
        /// non-anchor premise is a positive config-backed compound relation
        /// (`compiledEntity` category non-atomic AND `coreConfig` present —
        /// `strictOrder`, `preorder`, `remainder`, …; atoms such as `in`,
        /// equalities and runtime compacts refuse); (4) confinement — the
        /// candidate appears in no other key element; (5) concreteness —
        /// every other argument of the marked premise appears in some other
        /// key element (anchor included), a repeated candidate failing; (6)
        /// at least `ExecutionParameters::kTheoremRelationDemandMinBoundArgs`
        /// of the marked premise's other arguments are bound by a RELATION
        /// premise (anchor slots do not count) — the fan-out gate that keeps
        /// the successor-witness shapes out; (7) head connection
        /// (`D-1157`): `@p value` names the candidate
        /// witness AND at least one non-anchor variable occurring in another
        /// non-anchor premise (excluding candidate-free heads and unary-anchor
        /// heads such as `0 = w`, `1 <= w`, `w <= 1`); (8) relation
        /// connectedness (`D-1168`): the other
        /// non-anchor relation premises form a single connected component over
        /// non-anchor variables, unless every non-anchor variable in every
        /// relation premise occurs in the marked premise itself (admitting
        /// `a * b = c ∧ 2 ≤ b ∧ 1 ≤ c ⇒ a < c` with no external free variable
        /// while excluding `1 ≤ a ∧ gcd(a,b,d) ∧ d ∣ m ⇒ linSol(m,a,b)`). Output
        /// slots are not this route's business: the regular pass marks them for
        /// the rules its gate qualifies.
        ///
        /// @param key      The rule's premise run (anchor included).
        /// @param keyN     The premise count.
        /// @param index    The candidate premise slot.
        /// @param inputPos The position within the premise operator's
        ///                 `inputIndices` (NOT the raw argument index).
        /// @param value    The rule's head expression text.
        /// @param integrationJustified Whether the install carries the
        ///                 integration justification (refuses).
        /// @return `true` iff the (premise, input slot) pair installs an
        ///         untagged demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see inputSlotDemandSlotQualifies — the D-288 sibling;
        ///      makeNormalizedKeysForAdmission — the fifth qualification
        ///      pass; `isAdmittedIncludingAncestors` — the consumer-side
        ///      probe the route's keys are read through.
bool AdmissionPolicy::theoremRelationDemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified) const {
        return theoremRelationDemandSlotQualifiesCore(key, keyN, index, inputPos,
            value, integrationJustified, /*requireHeadConnection=*/true);
    }

/// @brief Check whether a theorem-relation premise slot satisfies all D-370
        ///        conditions except the head-connection condition (7).
        ///
        /// @details
        /// Delegates to `theoremRelationDemandSlotQualifiesCore` with
        /// `requireHeadConnection = false`, preserving conditions (1)–(6) and
        /// (8) unchanged. Used at Phase-3 local quiescence to wake already-parked
        /// single-marker algebra sources whose other rule premises are all known
        /// without weakening the eager install-time filter (7).
        ///
        /// @param key      Premise spans in rule order.
        /// @param keyN     Number of premises in @p key.
        /// @param index    Index of the candidate marked premise in @p key.
        /// @param inputPos Zero-based position into the operator's `inputIndices`.
        /// @param value    The rule's head expression text.
        /// @param integrationJustified Whether the install carries integration justification.
        /// @return `true` iff conditions (1)–(6) and (8) all hold.
        /// @invariant Read-only; mints and allocates nothing.
        /// @see theoremRelationDemandSlotQualifies,
        ///      IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses.
bool AdmissionPolicy::theoremRelationDemandSlotQualifiesWithoutHeadConnection(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified) const {
        return theoremRelationDemandSlotQualifiesCore(key, keyN, index, inputPos,
            value, integrationJustified, /*requireHeadConnection=*/false);
    }

/// @brief Shared implementation for theorem-relation demand qualification with
        ///        selectable head-connection check (condition 7).
        ///
        /// @details
        /// Evaluates D-370 conditions (1)–(6), optionally condition (7) when
        /// @p requireHeadConnection is `true`, and condition (8) relation connectedness.
        ///
        /// @param key      Premise spans in rule order.
        /// @param keyN     Number of premises in @p key.
        /// @param index    Index of the candidate marked premise in @p key.
        /// @param inputPos Zero-based position into the operator's `inputIndices`.
        /// @param value    The rule's head expression text.
        /// @param integrationJustified Whether the install carries integration justification.
        /// @param requireHeadConnection Whether to enforce condition (7).
        /// @return `true` iff all enabled conditions hold.
        /// @invariant Read-only; mints and allocates nothing.
        /// @see theoremRelationDemandSlotQualifies,
        ///      theoremRelationDemandSlotQualifiesWithoutHeadConnection.
bool AdmissionPolicy::theoremRelationDemandSlotQualifiesCore(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified,
            bool requireHeadConnection) const {
        constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
        assert(keyN >= 0 && keyN <= kKeyCap
            && "theoremRelationDemandSlotQualifies: key size exceeds cap");
        if (integrationJustified || index < 0 || index >= keyN) return false;
        bool anchored = false;
        for (int32_t i = 0; i < keyN; ++i) {
            if (isAnchorSpan(key[i])) { anchored = true; continue; }
            if (hasAnyFixedUArg(key[i])) return false;
        }
        if (!anchored) return false;

        // (2) The marked premise: a positive config operator, slot in range.
        StrSpan args[ExecutionParameters::MAX_ARITY];
        int32_t argsN = 0;
        int idx = -1;
        if (!resolveInputSlotCandidate(key[index], inputPos, args, argsN, idx))
            return false;
        const StrSpan cand = args[idx];

        // (3) Every other non-anchor premise is a positive config-backed
        // compound relation. At least one such premise must exist.
        int32_t relIndices[kKeyCap];
        int32_t relationN = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            if (i == index || isAnchorSpan(key[i])) continue;
            if (!isPositiveCompoundCore(key[i])) return false;
            if (definitions.staticImage().coreConfig(extractExpressionSpan(key[i])) == nullptr) return false;
            relIndices[relationN++] = i;
        }
        if (relationN == 0) return false;

        // (4) Confinement: the candidate appears in no other key element.
        if (occursInOtherElements(key, keyN, index, cand)) return false;

        // (5) Concreteness + (6) the bound-argument floor.
        int32_t boundByRelation = 0;
        for (int32_t a = 0; a < argsN; ++a) {
            if (a == idx) continue;
            if (equalSpans(args[a], cand)) return false;
            bool inAnchor = false, byRelation = false;
            for (int32_t i = 0; i < keyN; ++i) {
                if (i == index || !elementContainsArg(key[i], args[a])) continue;
                if (isAnchorSpan(key[i])) inAnchor = true; else byRelation = true;
            }
            if (!inAnchor && !byRelation) return false;
            if (!inAnchor && byRelation) ++boundByRelation;
        }
        if (boundByRelation < ExecutionParameters::kTheoremRelationDemandMinBoundArgs)
            return false;

        const auto isAnchorArg = [&](StrSpan tok) -> bool {
            for (int32_t i = 0; i < keyN; ++i) {
                if (isAnchorSpan(key[i]) && elementContainsArg(key[i], tok)) return true;
            }
            return false;
        };

        // (7) Head connection (D-1157): the head names
        // the candidate witness and at least one non-anchor known variable from
        // another non-anchor premise.
        if (requireHeadConnection) {
            bool headHasCand = false;
            bool headHasKnown = false;
            forEachSubstitutionToken(value, [&](StrSpan tok) {
                if (equalSpans(tok, cand)) {
                    headHasCand = true;
                    return;
                }
                if (headHasKnown || isAnchorArg(tok)) return;
                for (int32_t r = 0; r < relationN; ++r) {
                    if (elementContainsArg(key[relIndices[r]], tok)) {
                        headHasKnown = true;
                        return;
                    }
                }
            });
            if (!headHasCand || !headHasKnown) return false;
        }

        // (8) Relation connectedness (D-1168): when
        // two or more relation premises remain in the subkey, they must form a
        // single connected component over non-anchor variables, unless every
        // non-anchor variable in every relation premise occurs in the marked
        // premise itself (no external free variable outside the marked premise,
        // admitting FTA1:25 while excluding ENT1:32).
        if (relationN >= 2) {
            bool visited[kKeyCap] = {};
            visited[0] = true;
            int32_t visitedN = 1;
            bool progress = true;
            while (progress && visitedN < relationN) {
                progress = false;
                for (int32_t r = 0; r < relationN; ++r) {
                    if (visited[r]) continue;
                    StrSpan rArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t rArgN = getArgsSpans(key[relIndices[r]], rArgs,
                                                       ExecutionParameters::MAX_ARITY);
                    bool touchesVisited = false;
                    for (int32_t a = 0; a < rArgN && !touchesVisited; ++a) {
                        if (isAnchorArg(rArgs[a])) continue;
                        for (int32_t v = 0; v < relationN; ++v) {
                            if (visited[v] && elementContainsArg(key[relIndices[v]], rArgs[a])) {
                                touchesVisited = true;
                                break;
                            }
                        }
                    }
                    if (touchesVisited) {
                        visited[r] = true;
                        ++visitedN;
                        progress = true;
                    }
                }
            }
            if (visitedN != relationN) {
                bool allVarsInMarked = true;
                for (int32_t r = 0; r < relationN && allVarsInMarked; ++r) {
                    StrSpan rArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t rArgN = getArgsSpans(key[relIndices[r]], rArgs,
                                                       ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < rArgN; ++a) {
                        if (isAnchorArg(rArgs[a])) continue;
                        if (!elementContainsArg(key[index], rArgs[a])) {
                            allVarsInMarked = false;
                            break;
                        }
                    }
                }
                if (!allVarsInMarked) return false;
            }
        }
        return true;
    }

/// @brief Does a theorem, installed as a received rule, file an input-slot
        ///        admission demand — is it a demand source the compressor
        ///        keeps (D-689)?
        ///
        /// @details
        /// Disintegrates @p theorem into its premise run (the anchor premise
        /// included, as the theorem store installs it) and its head, then asks
        /// for every (premise, input slot) pair the two predicates that decide
        /// an untagged input-slot demand variant at install time: the fourth
        /// pass's `inputSlotDemandSlotQualifies` (D-288) and the fifth pass's
        /// `theoremRelationDemandSlotQualifies` (D-370), the latter for a
        /// non-integration install. A pair that qualifies either predicate makes
        /// the theorem a demand source: when its subkey matches live facts it
        /// files the instantiated marker key that admits a parked witness. Such
        /// a theorem does more than derive its head, so removing it as
        /// redundant can leave a witness parked in a later batch (the FTA2
        /// stall of row 37: `a + b = c, b < c ⇒ a ≠ 0` filed the demand for the
        /// witness of `0 ≤ 10`). The domain filters (anchor, negated premise,
        /// premise without a configuration) are the passes' own.
        ///
        /// @param theorem The theorem text, premises nested as `(>[…](P)…)`;
        ///                spans alias it for the call only.
        /// @return `true` iff some (premise, input slot) pair qualifies one of
        ///         the two demand predicates.
        /// @invariant Read-only; mints and allocates nothing. Asserts a theorem
        ///            with at least one premise, a head, and no more premises
        ///            than an installed key holds.
        /// @see inputSlotDemandSlotQualifies, theoremRelationDemandSlotQualifies,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      install-time passes; theoremInputSlotDemandSlots — the
        ///      enumeration it reads.
bool AdmissionPolicy::theoremFilesInputSlotDemand(StrSpan theorem) const {
        StrSpan key[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t keyN = 0;
        StrSpan head;
        constexpr int32_t kSlotCap =
            ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS * ExecutionParameters::MAX_ARITY;
        InputSlotDemandSlot slots[kSlotCap];
        return theoremInputSlotDemandSlots(theorem, key, keyN, head, slots, kSlotCap) > 0;
    }

/// @brief Enumerate every (premise, input slot) pair through which a theorem,
        ///        installed as a received rule, files an input-slot admission
        ///        demand.
        ///
        /// @details
        /// Disintegrates @p theorem into its premise run (the anchor premise
        /// included, as the theorem store installs it) and its head, and asks
        /// for every (premise, input slot) pair the two install-time predicates
        /// of the untagged input-slot demand variant: the fourth pass's
        /// `inputSlotDemandSlotQualifies` (D-288) and the fifth pass's
        /// `theoremRelationDemandSlotQualifies` (D-370) for a non-integration
        /// install. A pair that qualifies either is written once, in key order
        /// and then input order, exactly the pairs for which
        /// `makeNormalizedKeysForAdmission` installs a marker variant. The
        /// domain filters (anchor, negated premise, premise without a
        /// configuration) are the passes' own.
        ///
        /// @param theorem The theorem text, premises nested as `(>[…](P)…)`;
        ///                the written spans alias it.
        /// @param key     Receives the premise run; capacity
        ///                `ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS`.
        /// @param keyN    Receives the premise count.
        /// @param head    Receives the head.
        /// @param slots   Receives the qualifying pairs.
        /// @param slotCap Capacity of @p slots; asserted never exceeded.
        /// @return The number of pairs written.
        /// @invariant Read-only; mints and allocates nothing. Asserts a theorem
        ///            with at least one premise, a head, and no more premises
        ///            than an installed key holds.
        /// @see theoremFilesInputSlotDemand — the yes/no question;
        ///      gl::theoremDemands — the compressor's reader.
int32_t AdmissionPolicy::theoremInputSlotDemandSlots(StrSpan theorem, StrSpan* key,
        int32_t& keyN, StrSpan& head, InputSlotDemandSlot* slots, int32_t slotCap) const {
        constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
        keyN = 0;
        head = StrSpan();
        ce::disintegrateImplicationSpans(theorem, head,
            [&](StrSpan keySpan, const StrSpan*, int32_t) {
                assert(keyN < kKeyCap
                    && "theoremInputSlotDemandSlots: more premises than an installed key holds");
                key[keyN++] = keySpan;
            });
        assert(keyN > 0 && head.len > 0
            && "theoremInputSlotDemandSlots: a theorem has premises and a head");
        int32_t slotN = 0;
        for (int32_t index = 0; index < keyN; ++index) {
            const StrSpan elem = key[index];
            if (isAnchorSpan(elem)) continue;
            if (elem.len == 0 || elem.ptr[0] == '!') continue;
            const StaticCoreConfig* cfg =
                definitions.staticImage().coreConfig(extractExpressionSpan(elem));
            if (cfg == nullptr) continue;
            const int32_t inputN = cfg->inputIndices.size();
            for (int32_t ip = 0; ip < inputN; ++ip) {
                if (!inputSlotDemandSlotQualifies(key, keyN, index, ip, head)
                    && !theoremRelationDemandSlotQualifies(key, keyN, index, ip, head,
                           /*integrationJustified=*/false)) {
                    continue;
                }
                assert(slotN < slotCap
                    && "theoremInputSlotDemandSlots: more demand slots than the caller holds");
                slots[slotN].index = index;
                slots[slotN].inputPos = ip;
                ++slotN;
            }
        }
        return slotN;
    }

/// @brief Predicate: is @p elem a positive relation premise for the
        ///        operator-relation admission route?
        ///
        /// @details
        /// A relation premise is a positive application of a compiled
        /// compound definition (`compiledEntity` category non-atomic) whose
        /// configuration has no output slot: a predicate such as `bezEq`,
        /// `preorder` or `strictOrder`. Anchors, negated texts, atoms
        /// (`in`, `in3`, equality), runtime compacts without an entity and
        /// defined operators with an output slot are not relations.
        /// Read-only (D-494).
        ///
        /// @param elem One key element, polarity verbatim.
        /// @return `true` iff @p elem is a positive relation premise.
        /// @invariant Read-only; mints nothing.
        /// @see operatorRelationSlotQualifies — the sole production caller.
bool AdmissionPolicy::isRelationPremise(StrSpan elem) const {
        if (!isPositiveCompoundCore(elem)) return false;
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(elem));
        return cfg != nullptr && cfg->outputIndices.empty();
    }

/// @brief Decide whether premise slot @p index of a rule is the missing
        ///        premise of the operator-relation admission route.
        ///
        /// @details
        /// Extends the classic missing-premise admission, which needs more
        /// than `minNumOperatorsKey` in3 premises and an in3 head, to rules
        /// that pair the same in3 count with a relation and end in any head
        /// (D-494). The slot qualifies
        /// iff ALL hold: (1) the key carries more than `minNumOperatorsKey`
        /// positive in3 premises, the marked one included, and at least one
        /// relation premise (`isRelationPremise`); (2) the marked premise is
        /// a positive in3; (3) all of its arguments but one are specified:
        /// every argument other than the output appears in some other key
        /// element, anchor included, and a repeated output fails; (4) the
        /// one missing argument, the output, appears in no other key element
        /// and appears among the head's arguments. The regular pass then
        /// installs the slot's output-marker variant: when the other
        /// premises match, the demand asks for the operator's value on the
        /// specified inputs.
        ///
        /// @param key                The rule's premise run (anchor included).
        /// @param keyN               The premise count.
        /// @param index              The candidate premise slot, in range.
        /// @param value              The head expression span.
        /// @param minNumOperatorsKey The classic operator-count threshold.
        /// @return `true` iff the slot installs an output-marker variant.
        /// @invariant Read-only; mints nothing.
        /// @see implicationIsQualified — route (D);
        ///      makeNormalizedKeysForAdmission — the regular pass.
bool AdmissionPolicy::operatorRelationSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, StrSpan value,
            int minNumOperatorsKey) const {
        assert(index >= 0 && index < keyN
            && "operatorRelationSlotQualifies: slot outside the key");
        // (1) The rule: more than minNumOperatorsKey in3 premises beside at
        // least one relation premise.
        int32_t in3N = 0;
        bool relation = false;
        for (int32_t i = 0; i < keyN; ++i) {
            if (startsWithSpan(key[i], "(in3[", 5)) ++in3N;
            else if (isRelationPremise(key[i])) relation = true;
        }
        if (in3N <= minNumOperatorsKey || !relation) return false;
        return startsWithSpan(key[index], "(in3[", 5)
            && missingOutputSlotMatchesHead(key, keyN, index, value);
    }

/// @brief Decide whether premise slot @p index of a rule is the missing
        ///        compound premise of the compound-operator admission route.
        ///
        /// @details
        /// Extended from D-569 (D-1165):
        /// FTA2 row 16 (`in2`, `appendToSequence`, `fold`, `in3` -> `fold`) uses 4
        /// operator premises with 2 compounds, while `SQ_gcd` (`1 <= b, a*a = u, b*b = v,
        /// k*v = u, gcd(b,a,d) => d = b`) uses 4 operator premises with 1 compound
        /// (`gcd`) and a positive equality head. The slot qualifies iff ALL hold:
        /// (1) the key carries exactly `ExecutionParameters::kCompoundOperatorRoutePremises`
        /// (4) positive operator premises (a configuration with an output slot, the anchor
        /// excluded), between `1` and `ExecutionParameters::kCompoundOperatorRouteCompounds`
        /// (2) of them compound (a compiled non-atomic entity); (2) the marked premise
        /// is one of those compound operators; (3) all of its arguments but its output are
        /// specified: each occurs in another key element, anchor included, and a repeated
        /// output fails; (4) the output occurs in no other key element and among the head's
        /// arguments; (5) the head is a positive compound expression (`isPositiveCompoundCore`)
        /// or a positive equality `(=[...])`; (6) the marked premise is the rule's only
        /// compound premise meeting (2) to (4). Atomic operator heads (such as `in3`),
        /// negated heads, `0` or `>= 3` compounds, `!= 4` operators, and multiple missing
        /// compound slots refuse.
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate premise slot, in range.
        /// @param value The head expression span.
        /// @return `true` iff the slot installs an output-marker variant.
        /// @invariant Read-only; mints nothing.
        /// @see implicationIsQualified — route (E);
        ///      operatorRelationSlotQualifies — the in3 sibling (D);
        ///      makeNormalizedKeysForAdmission — the regular pass.
bool AdmissionPolicy::compoundOperatorSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, StrSpan value) const {
        assert(index >= 0 && index < keyN
            && "compoundOperatorSlotQualifies: slot outside the key");
        int32_t operatorN = 0, compoundN = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            const StrSpan el = key[i];
            if (el.len >= 1 && el.ptr[0] == '(' && !isAnchorSpan(el)
                && isConfiguredOperatorCore(extractExpressionSpan(el))) {
                ++operatorN;
                if (isPositiveCompoundCore(el)) ++compoundN;
            }
        }
        const bool validHead = isPositiveCompoundCore(value)
            || (value.len >= 4 && value.ptr[0] == '('
                && equalSpans(extractExpressionSpan(value), StrSpan("=", 1)));
        if (operatorN != ExecutionParameters::kCompoundOperatorRoutePremises
            || compoundN < 1
            || compoundN > ExecutionParameters::kCompoundOperatorRouteCompounds
            || !validHead) return false;
        bool indexMatched = false;
        for (int32_t j = 0; j < keyN; ++j) {
            if (!isPositiveCompoundCore(key[j])
                || !isConfiguredOperatorCore(extractExpressionSpan(key[j]))
                || !missingOutputSlotMatchesHead(key, keyN, j, value)) continue;
            if (j != index) return false;
            indexMatched = true;
        }
        return indexMatched;
    }
/// @brief Whether a derivative key types a value that nothing else in its
        ///        request names: gate C of the regular pass
        ///        (D-747).
        ///
        /// @details
        /// A build request (an admission marker variant the regular pass of
        /// `AdmissionMarkerBuilder::makeNormalizedKeysForAdmission` installs)
        /// is matched element by element against the facts of a scope. A
        /// positive typing `(in[v,s])` of the derivative key whose value v
        /// occurs in no other element of the key and not in the marked premise
        /// constrains v by its type alone: every typed value of the scope
        /// matches it, so the request is filed once per typed value while the
        /// value it asks for never depends on v. Rung 1.8's flattened goal
        /// rules filed 266,712 admission entries this way by burst 5 (run
        /// `t18_dump_01`, two such typings in most keys). A value written
        /// `u_...` is not checked; the anchor is an element like any other, so
        /// a value it names is named.
        ///
        /// @param subkey        The derivative key: the rule's premises without
        ///                      the marked premise and without every premise
        ///                      holding its output, the anchor kept.
        /// @param subCount      Number of elements of @p subkey.
        /// @param markedPremise The premise the request marks, unmarked.
        /// @return `true` iff some element of @p subkey is such a typing.
        /// @invariant Pure; allocates and mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      regular pass, its only caller.
bool AdmissionPolicy::holdsDanglingTyping(const StrSpan* subkey, int32_t subCount,
            StrSpan markedPremise) {
        for (int32_t i = 0; i < subCount; ++i) {
            if (!startsWithSpan(subkey[i], "(in[", 4)) continue;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(subkey[i], args,
                                               ExecutionParameters::MAX_ARITY);
            assert(argsN == 2 && "holdsDanglingTyping: a typing names a value and a set");
            const StrSpan typed = args[0];
            if (startsWithSpan(typed, "u_", 2)) continue;
            if (!elementContainsArg(markedPremise, typed)
                && !occursInOtherElements(subkey, subCount, i, typed)) {
                return true;
            }
        }
        return false;
    }

/// @brief Decide whether @p core names a configured existence entity whose
///        body consists strictly of positive atomic conjuncts joined by one
///        shared existential witness variable.
///
/// @details
/// Requires `definitions.coreConfig(core) != nullptr`, a compiled `existence`
/// entity with at least two body elements and at least two signature formals,
/// every body element positive (`'('`, non-anchor) whose core is either
/// uncompiled (`nullptr`) or `"atomic"`, and exactly one distinct non-formal
/// witness token across the entity's elements appearing in at least two of them.
///
/// @param core Unwrapped existence predicate name span.
/// @return `true` iff @p core qualifies for rule-demanded atomic-bodied
///         existence preparation.
/// @invariant Pure read; allocates and mints nothing.
/// @see `witnessedExistenceSlotQualifies`,
///      `IntegrationProcessor::prepareWitnessedAtomicExistences`.
bool AdmissionPolicy::isAtomicBodiedExistenceCore(StrSpan core) const {
        if (core.empty() || definitions.staticImage().coreConfig(core) == nullptr) return false;
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(core);
        if (entity == nullptr || entity->category != EntityCategory::Existence) return false;
        if (entity->elements.size() < 2) return false;

        StrSpan formals[ExecutionParameters::MAX_ARITY];
        const int32_t formalN = getArgsSpans(entity->signature, formals, ExecutionParameters::MAX_ARITY);
        if (formalN < 2) return false;

        StrSpan firstWitness;
        int32_t witnessElemHits = 0;
        for (const StrSpan elem : entity->elements) {
            if (elem.empty() || elem.ptr[0] != '(' || isAnchorSpan(elem)) return false;
            const StrSpan elemCore = extractExpressionSpan(elem);
            if (elemCore.empty()) return false;
            const StaticLogicalEntity* elemEntity = definitions.staticImage().compiledEntity(elemCore);
            if (elemEntity != nullptr && elemEntity->category != EntityCategory::Atomic) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(elem, args, ExecutionParameters::MAX_ARITY);
            if (argN < 1) return false;
            bool elemHasWitness = false;
            for (int32_t a = 0; a < argN; ++a) {
                bool isFormal = false;
                for (int32_t f = 0; f < formalN; ++f) {
                    if (equalSpans(args[a], formals[f])) {
                        isFormal = true;
                        break;
                    }
                }
                if (isFormal) continue;
                if (firstWitness.empty()) {
                    firstWitness = args[a];
                } else if (!equalSpans(firstWitness, args[a])) {
                    return false;
                }
                elemHasWitness = true;
            }
            if (elemHasWitness) ++witnessElemHits;
        }
        return !firstWitness.empty() && witnessElemHits >= 2;
    }

/// @brief Decide whether premise @p index of rule key `key[0..keyN)` with
///        head @p head qualifies for rule-demanded witnessed atomic-existence
///        preparation, and return its single open argument index.
///
/// @details
/// Requires: (a) `key[index]` is a positive non-anchor premise satisfying
/// `isAtomicBodiedExistenceCore` with at least two arguments; (b) `key` has at
/// least `ExecutionParameters::kWitnessedExistenceMinPremises` non-anchor
/// premises, all non-anchor premises are positive, and no non-anchor premise or
/// @p head carries a `u_`-prefixed argument; (c) `key[index]` has exactly one
/// open argument slot occurring in no other element of `key` and once in
/// `key[index]`, while every closed argument of `key[index]` occurs in at least
/// one other non-anchor premise; (d) `elementContainsArg(head, openArg)` holds;
/// (e) `key[index]` is no function value that is read off
/// (`functionValueIsReadOff`: a compound with one uniquely definable output
/// whose definition is a recipe, such as `mac[+,*,p,d,w,e]`), whichever of
/// its arguments is open. Such a compound hides no object, and the pass would
/// compose every instance of it whose parts are known, with nothing asking
/// for the rule's conclusion. Where the open argument is the output, the
/// route of function values serves a demand for it (D-1041, D-1044, D-1048);
/// where it is an input, nothing else finds it from the parts
/// (D-1123). Asked last.
///
/// @param key           Rule premise span array.
/// @param keyN          Number of elements in @p key.
/// @param index         Candidate existence premise index in @p key.
/// @param head          Rule head expression span.
/// @param openArgIdxOut Receives the unique open argument index on success (`-1` otherwise).
/// @return `true` iff the rule slot qualifies for witnessed existence preparation.
/// @invariant 0% heap; mints nothing; test (e) uses the worker's string
///            scratch arena, rewound on return.
/// @see `isAtomicBodiedExistenceCore`, `functionValueIsReadOff`,
///      `IntegrationProcessor::prepareWitnessedAtomicExistences`.
bool AdmissionPolicy::witnessedExistenceSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index, StrSpan head, int32_t& openArgIdxOut) const {
        openArgIdxOut = -1;
        if (index < 0 || index >= keyN || head.empty()) return false;
        if (isAnchorSpan(key[index]) || key[index].ptr[0] != '(') return false;
        if (!isAtomicBodiedExistenceCore(extractExpressionSpan(key[index]))) return false;
        int32_t nonAnchorCount = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            if (isAnchorSpan(key[i])) continue;
            if (key[i].ptr[0] != '(') return false;
            ++nonAnchorCount;
            if (hasAnyFixedUArg(key[i])) return false;
        }
        if (nonAnchorCount < ExecutionParameters::kWitnessedExistenceMinPremises) return false;

        if (hasAnyFixedUArg(head)) return false;

        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argsN = getArgsSpans(key[index], args, ExecutionParameters::MAX_ARITY);
        if (argsN < 2) return false;

        int32_t openIdx = -1;
        for (int32_t a = 0; a < argsN; ++a) {
            if (!occursInOtherElements(key, keyN, index, args[a])) {
                if (openIdx >= 0) return false;
                openIdx = a;
            } else {
                bool boundByNonAnchor = false;
                for (int32_t i = 0; i < keyN; ++i) {
                    if (i != index && !isAnchorSpan(key[i]) && elementContainsArg(key[i], args[a])) {
                        boundByNonAnchor = true;
                        break;
                    }
                }
                if (!boundByNonAnchor) return false;
            }
        }
        if (openIdx < 0) return false;
        for (int32_t a = 0; a < argsN; ++a) {
            if (a != openIdx && equalSpans(args[a], args[openIdx])) return false;
        }
        if (!elementContainsArg(head, args[openIdx])) return false;
        // The pass composes no instance of a function value, whichever of its
        // arguments is open (D-1123).
        // Asked last: the recipe walk is the one test here that is not cheap.
        {
            int32_t valueSlot = -1;
            if (functionValueIsReadOff(key[index], 0, valueSlot)) return false;
        }

        openArgIdxOut = openIdx;
        return true;
    }

/// @brief Validate and unpack a positive flat atomic two-input operator premise of arity 4.
///
/// @details Checks that @p elem has flat bracket syntax `(core[...])`, is a configured
///          operator (`isConfiguredOperatorCore`) whose compiled entity (if present) is
///          `"atomic"`, satisfies `ce::twoInputOperationSlot` with `cfg->arity == 4`,
///          and splits its 4 arguments into @p args with valid `in0`/`in1`/`out`/`op` slots.
///
/// @param elem      Candidate premise expression span.
/// @param args      Caller buffer of capacity `4`.
/// @param opSlotOut Receives the resolved operation argument index (`[0, 4)`) on success.
/// @return Pointer to the operator's `CoreExpressionConfig` on success, or `nullptr` otherwise.
/// @invariant Pure read; allocates and mints nothing.
/// @see `goalOpenOperandOpSlotQualifies`, `goalFunctionalLinkSlotQualifies`.
const StaticCoreConfig* AdmissionPolicy::resolveTwoInputAtomicOperator(
            StrSpan elem, StrSpan args[4], int& opSlotOut) const {
        opSlotOut = -1;
        if (!isPositiveSimpleBracketAtom(elem)) return nullptr;

        const StrSpan core = extractExpressionSpan(elem);
        if (!isConfiguredOperatorCore(core)) return nullptr;
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(core);
        if (cfg == nullptr) return nullptr;
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(core);
        if (entity != nullptr && entity->category != EntityCategory::Atomic) return nullptr;

        int opSlot = -1;
        if (!ce::twoInputOperationSlot(cfg->arity, cfg->inputIndices.ptr,
                cfg->inputIndices.size(), cfg->outputIndices.ptr,
                cfg->outputIndices.size(), opSlot)) {
            return nullptr;
        }
        assert(cfg->arity == 4 && "resolveTwoInputAtomicOperator: two-input operation expects arity 4");

        const int32_t argN = getArgsSpans(elem, args, 4);
        assert(argN == cfg->arity && "resolveTwoInputAtomicOperator: parsed arity disagrees with config");

        const int32_t in0 = cfg->inputIndices[0];
        const int32_t in1 = cfg->inputIndices[1];
        const int32_t outIdx = cfg->outputIndices[0];
        assert(in0 >= 0 && in0 < argN && in1 >= 0 && in1 < argN
            && outIdx >= 0 && outIdx < argN && opSlot >= 0 && opSlot < argN
            && "resolveTwoInputAtomicOperator: configured slot index out of bounds");
        (void)argN; (void)in0; (void)in1; (void)outIdx;
        opSlotOut = opSlot;
        return cfg;
    }

/// @brief Decide whether premise @p slot of a goal-owned integration rule
///        qualifies for decomposed-operand demand generation.
///
/// @details
/// Requires a positive flat two-input atomic configured operator premise whose
/// operation slot (`ce::twoInputOperationSlot`) and exactly one input slot are
/// `u_`-fixed, whose other input slot is open, differs from the output, and
/// occurs in no other non-typing premise, and whose output slot is open and
/// occurs in at least one other non-typing premise (ignoring `(Anchor...)` and
/// positive `(in[...])` typings).
///
/// @param premises        Rule premise span array (`u_`-prefixed bound form).
/// @param premiseN        Number of premises in @p premises.
/// @param slot            Candidate premise index in `[0, premiseN)`.
/// @param fixedInputPosOut Receives `0` or `1` (the `u_`-fixed input position) on success; `-1` otherwise.
/// @param operationSlotOut Receives the configured operation argument index on success; `-1` otherwise.
/// @return `true` iff the premise slot qualifies for goal decomposed-operand admission.
/// @invariant Pure read; allocates and mints nothing.
/// @see `IntegrationProcessor::demandGoalDecomposedOperands`.
bool AdmissionPolicy::goalOpenOperandOpSlotQualifies(const StrSpan* premises, int32_t premiseN, int32_t slot,
            int32_t& fixedInputPosOut, int32_t& operationSlotOut) const {
        fixedInputPosOut = -1;
        operationSlotOut = -1;
        assert(premiseN >= 0 && slot >= 0 && slot < premiseN && (premiseN == 0 || premises != nullptr)
            && "goalOpenOperandOpSlotQualifies: premise index out of bounds");

        StrSpan args[4];
        int opSlot = -1;
        const StaticCoreConfig* cfg = resolveTwoInputAtomicOperator(premises[slot], args, opSlot);
        if (cfg == nullptr) return false;

        const int32_t in0 = cfg->inputIndices[0];
        const int32_t in1 = cfg->inputIndices[1];
        const int32_t outIdx = cfg->outputIndices[0];

        if (!startsWithSpan(args[opSlot], "u_", 2)) return false;
        if (startsWithSpan(args[outIdx], "u_", 2)
            || equalSpans(args[outIdx], args[in0])
            || equalSpans(args[outIdx], args[in1])) {
            return false;
        }

        const bool in0Fixed = startsWithSpan(args[in0], "u_", 2);
        const bool in1Fixed = startsWithSpan(args[in1], "u_", 2);
        if (in0Fixed == in1Fixed) return false;

        const int32_t fixedInputPos = in0Fixed ? 0 : 1;
        const StrSpan openArg = in0Fixed ? args[in1] : args[in0];

        const auto isTypingOrAnchor = [](StrSpan p) -> bool {
            if (isAnchorSpan(p)) return true;
            return p.len > 0 && p.ptr[0] == '(' && equalSpans(extractExpressionSpan(p), StrSpan("in", 2));
        };

        bool outputShared = false;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == slot || isTypingOrAnchor(premises[k])) continue;
            if (exprHasExactArg(premises[k], openArg)) return false;
            if (exprHasExactArg(premises[k], args[outIdx])) outputShared = true;
        }
        if (!outputShared) return false;

        fixedInputPosOut = fixedInputPos;
        operationSlotOut = opSlot;
        return true;
    }

/// @brief Decide whether premise @p slot of a goal-owned integration rule
///        links two qualifying open-operand slot outputs via a functional step.
///
/// @details
/// Requires a positive flat two-input atomic configured operator premise
/// (`ce::twoInputOperationSlot`, arity 4) whose operation slot and exactly one
/// input slot are `u_`-fixed, and whose remaining input and output slots connect
/// @p seedOutVar and @p targetOutVar (distinct and non-`u_`) in either
/// orientation:
/// - forward (`isReverseOut = false`): open input `== seedOutVar`, output `== targetOutVar`;
/// - reverse (`isReverseOut = true`): open input `== targetOutVar`, output `== seedOutVar`.
///
/// @param premises         Rule premise span array (`u_`-prefixed bound form).
/// @param premiseN         Number of premises in @p premises.
/// @param slot             Candidate premise index in `[0, premiseN)`.
/// @param seedOutVar       Open output variable produced by the seed premise.
/// @param targetOutVar     Open output variable produced by the target premise.
/// @param varInputPosOut   Receives `0` or `1` (the open input position matching
///                         @p seedOutVar when forward, or @p targetOutVar when
///                         reverse) on success; `-1` otherwise.
/// @param operationSlotOut Receives the configured operation argument index on
///                         success; `-1` otherwise.
/// @param isReverseOut     Receives `true` if @p targetOutVar feeds @p seedOutVar
///                         (reverse link), `false` if forward or on failure.
/// @return `true` iff premise @p slot functionally links @p seedOutVar and
///         @p targetOutVar in either forward or reverse orientation.
/// @invariant Pure read; allocates and mints nothing.
/// @see `goalOpenOperandOpSlotQualifies`,
///      `IntegrationProcessor::demandGoalDecomposedOperands`.
bool AdmissionPolicy::goalFunctionalLinkSlotQualifies(const StrSpan* premises, int32_t premiseN,
            int32_t slot, StrSpan seedOutVar, StrSpan targetOutVar,
            int32_t& varInputPosOut, int32_t& operationSlotOut, bool& isReverseOut) const {
        varInputPosOut = -1;
        operationSlotOut = -1;
        isReverseOut = false;
        assert(premiseN >= 0 && slot >= 0 && slot < premiseN && (premiseN == 0 || premises != nullptr)
            && "goalFunctionalLinkSlotQualifies: premise index out of bounds");
        assert(!seedOutVar.empty() && !targetOutVar.empty()
            && "goalFunctionalLinkSlotQualifies: expected non-empty seed and target variables");

        if (equalSpans(seedOutVar, targetOutVar)
            || startsWithSpan(seedOutVar, "u_", 2)
            || startsWithSpan(targetOutVar, "u_", 2)) {
            return false;
        }

        StrSpan args[4];
        int opSlot = -1;
        const StaticCoreConfig* cfg = resolveTwoInputAtomicOperator(premises[slot], args, opSlot);
        if (cfg == nullptr) return false;

        const int32_t in0 = cfg->inputIndices[0];
        const int32_t in1 = cfg->inputIndices[1];
        const int32_t outIdx = cfg->outputIndices[0];

        if (!startsWithSpan(args[opSlot], "u_", 2)) return false;

        bool reverse = false;
        StrSpan openVar;
        if (equalSpans(args[outIdx], targetOutVar)) {
            reverse = false;
            openVar = seedOutVar;
        } else if (equalSpans(args[outIdx], seedOutVar)) {
            reverse = true;
            openVar = targetOutVar;
        } else {
            return false;
        }

        const bool in0Match = equalSpans(args[in0], openVar) && startsWithSpan(args[in1], "u_", 2);
        const bool in1Match = equalSpans(args[in1], openVar) && startsWithSpan(args[in0], "u_", 2);
        if (in0Match == in1Match) return false;

        varInputPosOut = in0Match ? 0 : 1;
        operationSlotOut = opSlot;
        isReverseOut = reverse;
        return true;
    }

/// @brief Decide whether premise @p slot of a goal-bound theorem rule
///        qualifies as a two-open-variable bridge operator.
///
/// @details
/// Checks that `premises[slot]` unpacks via `resolveTwoInputAtomicOperator`,
/// has a `u_`-fixed operation slot, has one `u_`-fixed value slot and two
/// distinct open value slots `openSlotAOut < openSlotBOut`, and that every
/// other non-anchor premise is a positive flat atom naming at most one of
/// the two open variables (no extra open variables), with each open variable
/// named in at least one non-typing (`core != "in"`) other premise.
///
/// @param premises         Rule premise span array (`u_`-prefixed goal-bound form).
/// @param premiseN         Number of premises in @p premises.
/// @param slot             Candidate premise index in `[0, premiseN)`.
/// @param openSlotAOut     Receives the smaller open value slot index on success; `-1` otherwise.
/// @param openSlotBOut     Receives the larger open value slot index on success; `-1` otherwise.
/// @param operationSlotOut Receives the configured operation argument index on success; `-1` otherwise.
/// @return `true` iff premise @p slot is a qualifying bridge operator.
/// @invariant Pure read; allocates and mints nothing.
/// @see `IntegrationProcessor::demandGoalBridgeOperands`.
bool AdmissionPolicy::goalBridgeOperatorSlotQualifies(const StrSpan* premises, int32_t premiseN,
            int32_t slot, int32_t& openSlotAOut, int32_t& openSlotBOut,
            int32_t& operationSlotOut) const {
        openSlotAOut = -1;
        openSlotBOut = -1;
        operationSlotOut = -1;
        assert(premiseN >= 0 && slot >= 0 && slot < premiseN && (premiseN == 0 || premises != nullptr)
            && "goalBridgeOperatorSlotQualifies: premise index out of bounds");

        StrSpan args[4];
        int opSlot = -1;
        const StaticCoreConfig* cfg = resolveTwoInputAtomicOperator(premises[slot], args, opSlot);
        if (cfg == nullptr) return false;
        if (!startsWithSpan(args[opSlot], "u_", 2)) return false;

        int32_t vSlots[3] = {
            cfg->inputIndices[0],
            cfg->inputIndices[1],
            cfg->outputIndices[0]
        };
        std::sort(vSlots, vSlots + 3);

        int32_t fixedN = 0;
        int32_t openSlots[3] = {};
        int32_t openN = 0;
        for (int32_t i = 0; i < 3; ++i) {
            const int32_t s = vSlots[i];
            if (startsWithSpan(args[s], "u_", 2)) {
                ++fixedN;
            } else {
                openSlots[openN++] = s;
            }
        }
        if (fixedN != 1 || openN != 2) return false;
        const StrSpan varA = args[openSlots[0]];
        const StrSpan varB = args[openSlots[1]];
        if (equalSpans(varA, varB)) return false;

        bool hasNonTypingA = false;
        bool hasNonTypingB = false;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == slot || isAnchorSpan(premises[k])) continue;
            const StrSpan p = premises[k];
            if (!isPositiveSimpleBracketAtom(p)) return false;
            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const int32_t pArgN = getArgsSpans(p, pArgs, ExecutionParameters::MAX_ARITY);
            bool hasA = false;
            bool hasB = false;
            for (int32_t a = 0; a < pArgN; ++a) {
                if (startsWithSpan(pArgs[a], "u_", 2)) continue;
                if (equalSpans(pArgs[a], varA)) hasA = true;
                else if (equalSpans(pArgs[a], varB)) hasB = true;
                else return false;
            }
            if (hasA && hasB) return false;
            if (!equalSpans(extractExpressionSpan(p), StrSpan("in", 2))) {
                if (hasA) hasNonTypingA = true;
                if (hasB) hasNonTypingB = true;
            }
        }
        if (!hasNonTypingA || !hasNonTypingB) return false;

        openSlotAOut = openSlots[0];
        openSlotBOut = openSlots[1];
        operationSlotOut = opSlot;
        return true;
    }

/// @brief Decide whether a qualifying bridge-operator rule has the
///        single-predicate closure-law shape that permits forward
///        output-slot demands.
///
/// @details
/// Accepts @p premises (already accepted by
/// `goalBridgeOperatorSlotQualifies` at @p slot with open value slots
/// @p openSlotA < @p openSlotB) iff, ignoring anchor premises and
/// typing atoms (`core == "in"`), there are zero fixed premises and
/// exactly one premise `idxA` naming `varA` and one premise `idxB`
/// naming `varB`, both positive flat atoms matching @p goalCore and
/// @p goalArgN. Across argument positions `0 .. goalArgN - 1`, exactly
/// one subject slot must hold `varA` in `idxA`, `varB` in `idxB`, and
/// match the stripped fixed value argument of `premises[slot]` against
/// `goalArgs[i]`; every other slot in both premises must be `u_`-prefixed
/// and match `goalArgs[i]` after stripping `u_`.
///
/// @param goalCore   Active open goal predicate core span (non-empty).
/// @param goalArgs   Active open goal argument spans (`goalArgN` entries).
/// @param goalArgN   Number of goal arguments in `[1, MAX_ARITY]`.
/// @param premises   Rule premise span array (`u_`-prefixed goal-bound form).
/// @param premiseN   Number of premises in @p premises (`> 0`).
/// @param slot       Qualifying bridge premise index in `[0, premiseN)`.
/// @param openSlotA  Smaller open value slot index in `[0, 4)`.
/// @param openSlotB  Larger open value slot index in `[0, 4)`, `> openSlotA`.
/// @return `true` iff the bound rule matches the closure-law bridge shape.
/// @invariant Pure read; allocates and mints nothing.
/// @see `goalBridgeOperatorSlotQualifies`,
///      `IntegrationProcessor::demandGoalBridgeOperands`.
bool AdmissionPolicy::goalBridgeIsClosureLaw(StrSpan goalCore, const StrSpan* goalArgs,
            int32_t goalArgN, const StrSpan* premises, int32_t premiseN,
            int32_t slot, int32_t openSlotA, int32_t openSlotB) const {
        assert(!goalCore.empty() && "goalBridgeIsClosureLaw: expected non-empty goal core");
        assert(goalArgs != nullptr && goalArgN > 0 && goalArgN <= ExecutionParameters::MAX_ARITY
            && "goalBridgeIsClosureLaw: invalid goal argument array");
        assert(premiseN > 0 && premises != nullptr && slot >= 0 && slot < premiseN
            && "goalBridgeIsClosureLaw: premise index out of bounds");
        assert(openSlotA >= 0 && openSlotA < 4 && openSlotB >= 0 && openSlotB < 4
            && openSlotA < openSlotB && "goalBridgeIsClosureLaw: invalid open value slots");

        StrSpan opArgs[4];
        int opSlot = -1;
        const StaticCoreConfig* cfg = resolveTwoInputAtomicOperator(premises[slot], opArgs, opSlot);
        assert(cfg != nullptr && "goalBridgeIsClosureLaw: bridge premise must unpack as arity-4 operator");

        const int32_t vSlots[3] = {
            cfg->inputIndices[0],
            cfg->inputIndices[1],
            cfg->outputIndices[0]
        };
        int32_t fixedValSlot = -1;
        for (int32_t i = 0; i < 3; ++i) {
            if (vSlots[i] != openSlotA && vSlots[i] != openSlotB) {
                fixedValSlot = vSlots[i];
                break;
            }
        }
        assert(fixedValSlot >= 0 && startsWithSpan(opArgs[fixedValSlot], "u_", 2)
            && "goalBridgeIsClosureLaw: expected a u_-fixed value slot");
        const StrSpan fixedValBare = stripUPrefixSpan(opArgs[fixedValSlot]);
        const StrSpan varA = opArgs[openSlotA];
        const StrSpan varB = opArgs[openSlotB];

        int32_t countA = 0;
        int32_t countB = 0;
        int32_t idxA = -1;
        int32_t idxB = -1;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == slot || isAnchorSpan(premises[k])) continue;
            const StrSpan p = premises[k];
            if (p.len < 3 || p.ptr[0] != '(' || p.ptr[p.len - 1] != ')') return false;
            const int32_t openBracket = findSpanFrom(p, StrSpan("[", 1), 1);
            if (openBracket < 0 || findSpanFrom(p, StrSpan("]", 1), openBracket + 1) != p.len - 2) {
                return false;
            }
            if (equalSpans(extractExpressionSpan(p), StrSpan("in", 2))) continue;

            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const int32_t pArgN = getArgsSpans(p, pArgs, ExecutionParameters::MAX_ARITY);
            bool hasA = false;
            bool hasB = false;
            for (int32_t a = 0; a < pArgN; ++a) {
                if (equalSpans(pArgs[a], varA)) hasA = true;
                else if (equalSpans(pArgs[a], varB)) hasB = true;
            }
            if (hasA && hasB) return false;
            if (!hasA && !hasB) return false;
            if (hasA) {
                ++countA;
                idxA = k;
            } else {
                ++countB;
                idxB = k;
            }
        }
        if (countA != 1 || countB != 1) return false;

        const StrSpan pA = premises[idxA];
        const StrSpan pB = premises[idxB];
        if (!equalSpans(extractExpressionSpan(pA), goalCore)
            || !equalSpans(extractExpressionSpan(pB), goalCore)) {
            return false;
        }
        StrSpan argsA[ExecutionParameters::MAX_ARITY];
        StrSpan argsB[ExecutionParameters::MAX_ARITY];
        if (getArgsSpans(pA, argsA, ExecutionParameters::MAX_ARITY) != goalArgN
            || getArgsSpans(pB, argsB, ExecutionParameters::MAX_ARITY) != goalArgN) {
            return false;
        }

        int32_t subjectSlots = 0;
        for (int32_t i = 0; i < goalArgN; ++i) {
            if (equalSpans(argsA[i], varA) && equalSpans(argsB[i], varB)) {
                if (!equalSpans(fixedValBare, goalArgs[i])) return false;
                ++subjectSlots;
            } else {
                if (!startsWithSpan(argsA[i], "u_", 2) || !startsWithSpan(argsB[i], "u_", 2)) {
                    return false;
                }
                if (!equalSpans(stripUPrefixSpan(argsA[i]), goalArgs[i])
                    || !equalSpans(stripUPrefixSpan(argsB[i]), goalArgs[i])) {
                    return false;
                }
            }
        }
        return subjectSlots == 1;
    }

/// @brief Unpack a positive flat atomic existence goal whose compiled body
///        defines one two-input operator target alongside witness typings.
///
/// @details
/// Checks positive flat bracketed non-anchor syntax and non-empty `u_`-free
/// arguments on @p goalText, looks up its compiled `"existence"` entity,
/// verifies signature arity, locates a unique configured arity-4 two-input
/// atomic operator element (`resolveTwoInputAtomicOperator`) whose non-empty
/// operation slot, output slot, and exactly one input slot name signature formals
/// while the other input names a non-empty `u_`-free non-formal witness, checks
/// that all other body elements are `(in[openWitness, formalSet])` typings, and
/// extracts `core`, `fixedArg`, `targetOut`, `op`, `fixedInputPos`, `in0`,
/// `in1`, `outIdx`, and `opIdx`.
///
/// @param goalText  Caller-stable positive flat goal expression span.
/// @param targetOut Receives the unpacked operator target on success, or
///                  default-initialized fields on failure.
/// @return `true` iff @p goalText unpacks a qualifying operator target.
/// @invariant Pure read; allocates and mints nothing. Output spans in
///            @p targetOut alias compiled definition storage (`core`) and
///            @p goalText (`fixedArg`, `targetOut`, `op`).
/// @see `ExistenceGoalOperatorTarget`, `goalTargetAlgebraSlotQualifies`,
///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
bool AdmissionPolicy::extractExistenceGoalOperatorTarget(StrSpan goalText,
            ExistenceGoalOperatorTarget& targetOut) const {
        targetOut = ExistenceGoalOperatorTarget{};
        if (!isPositiveSimpleBracketAtom(goalText) || isAnchorSpan(goalText)) return false;

        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionSpan(goalText));
        if (entity == nullptr || entity->category != EntityCategory::Existence || entity->elements.empty()) {
            return false;
        }

        StrSpan formalArgs[ExecutionParameters::MAX_ARITY];
        const int32_t formalN = getArgsSpans(entity->signature, formalArgs, ExecutionParameters::MAX_ARITY);
        StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
        const int32_t goalArgN = getArgsSpans(goalText, goalArgs, ExecutionParameters::MAX_ARITY);
        if (formalN <= 0 || formalN != goalArgN) return false;
        for (int32_t a = 0; a < goalArgN; ++a) {
            if (goalArgs[a].empty() || startsWithSpan(goalArgs[a], "u_", 2)) return false;
        }

        const auto findFormal = [&](StrSpan tok) -> int32_t {
            for (int32_t f = 0; f < formalN; ++f) {
                if (equalSpans(tok, formalArgs[f])) return f;
            }
            return -1;
        };

        int32_t opElemIdx = -1;
        const StaticCoreConfig* opCfg = nullptr;
        StrSpan opArgs[4];
        int opSlot = -1;
        const int32_t elemN = entity->elements.size();
        for (int32_t i = 0; i < elemN; ++i) {
            const StrSpan elem = entity->elements[i];
            StrSpan curArgs[4];
            int curOpSlot = -1;
            const StaticCoreConfig* curCfg = resolveTwoInputAtomicOperator(elem, curArgs, curOpSlot);
            if (curCfg != nullptr) {
                if (opElemIdx >= 0) return false;
                opElemIdx = i;
                opCfg = curCfg;
                opSlot = curOpSlot;
                for (int32_t s = 0; s < 4; ++s) opArgs[s] = curArgs[s];
            }
        }
        if (opElemIdx < 0) return false;
        for (int32_t s = 0; s < 4; ++s) {
            if (opArgs[s].empty()) return false;
        }

        const int32_t in0 = opCfg->inputIndices[0];
        const int32_t in1 = opCfg->inputIndices[1];
        const int32_t outIdx = opCfg->outputIndices[0];
        const int32_t fOp = findFormal(opArgs[opSlot]);
        const int32_t fOut = findFormal(opArgs[outIdx]);
        const int32_t fIn0 = findFormal(opArgs[in0]);
        const int32_t fIn1 = findFormal(opArgs[in1]);
        if (fOp < 0 || fOut < 0 || (fIn0 >= 0) == (fIn1 >= 0)) return false;

        const int32_t fixedInputPos = (fIn0 >= 0) ? 0 : 1;
        const int32_t fFixed = (fixedInputPos == 0) ? fIn0 : fIn1;
        const StrSpan openWitness = opArgs[(fixedInputPos == 0) ? in1 : in0];
        assert(!openWitness.empty() && findFormal(openWitness) < 0
            && "extractExistenceGoalOperatorTarget: open witness must be non-empty and non-formal");
        if (startsWithSpan(openWitness, "u_", 2)) return false;

        for (int32_t j = 0; j < elemN; ++j) {
            if (j == opElemIdx) continue;
            const StrSpan elem(entity->elements[j]);
            if (!isPositiveSimpleBracketAtom(elem)) return false;
            if (!equalSpans(extractExpressionSpan(elem), StrSpan("in", 2))) return false;
            StrSpan tArgs[ExecutionParameters::MAX_ARITY];
            const int32_t tArgN = getArgsSpans(elem, tArgs, ExecutionParameters::MAX_ARITY);
            if (tArgN != 2 || !equalSpans(tArgs[0], openWitness) || findFormal(tArgs[1]) < 0) return false;
        }

        targetOut.core = extractExpressionSpan(StrSpan(entity->elements[opElemIdx]));
        targetOut.fixedArg = goalArgs[fFixed];
        targetOut.targetOut = goalArgs[fOut];
        targetOut.op = goalArgs[fOp];
        targetOut.fixedInputPos = fixedInputPos;
        targetOut.in0 = in0;
        targetOut.in1 = in1;
        targetOut.outIdx = outIdx;
        targetOut.opIdx = opSlot;
        return true;
    }

/// @brief Decide whether premise @p missSlot of a flat positive rule qualifies
///        for rule-driven goal-target algebra admission.
///
/// @details
/// Requires at least `ExecutionParameters::kWitnessedExistenceMinPremises`
/// non-anchor premises, positive flat bracketed `u_`-free syntax across all
/// premises and @p head, a two-input atomic configured operator at @p head and at
/// non-anchor @p missSlot (`resolveTwoInputAtomicOperator`), satisfied
/// `missingOutputSlotMatchesHead`, and the missing output variable occurring
/// once in @p head at a non-operation value slot.
///
/// @param premises          Rule premise span array (`u_`-free form).
/// @param premiseN          Number of premises in @p premises.
/// @param head              Rule head expression span.
/// @param missSlot          Candidate premise index in `[0, premiseN)`.
/// @param headTargetSlotOut Receives the unique head value slot index matching
///                          the missing output on success; `-1` otherwise.
/// @param missOpSlotOut     Receives @p missSlot's configured operation slot
///                          index on success; `-1` otherwise.
/// @param headOpSlotOut     Receives @p head's configured operation slot
///                          index on success; `-1` otherwise.
/// @return `true` iff `(premises, head, missSlot)` qualifies.
/// @invariant Pure read; allocates and mints nothing.
/// @see `extractExistenceGoalOperatorTarget`,
///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
bool AdmissionPolicy::goalTargetAlgebraSlotQualifies(const StrSpan* premises, int32_t premiseN,
            StrSpan head, int32_t missSlot, int32_t& headTargetSlotOut,
            int32_t& missOpSlotOut, int32_t& headOpSlotOut) const {
        headTargetSlotOut = -1;
        missOpSlotOut = -1;
        headOpSlotOut = -1;
        assert(premiseN >= 0 && missSlot >= 0 && missSlot < premiseN && (premiseN == 0 || premises != nullptr)
            && "goalTargetAlgebraSlotQualifies: premise index out of bounds");

        if (countNonAnchorPremises(premises, premiseN) < ExecutionParameters::kWitnessedExistenceMinPremises) {
            return false;
        }

        const auto isFlatPositiveNoU = [](StrSpan elem) -> bool {
            return isPositiveSimpleBracketAtom(elem) && !hasAnyFixedUArg(elem, /*rejectEmpty=*/true);
        };

        if (!isFlatPositiveNoU(head)) return false;
        StrSpan headArgs[4];
        int headOpSlot = -1;
        if (resolveTwoInputAtomicOperator(head, headArgs, headOpSlot) == nullptr) return false;

        for (int32_t k = 0; k < premiseN; ++k) {
            if (!isFlatPositiveNoU(premises[k])) return false;
        }
        if (isAnchorSpan(premises[missSlot])) return false;

        StrSpan missArgs[4];
        int missOpSlot = -1;
        const StaticCoreConfig* missCfg =
            resolveTwoInputAtomicOperator(premises[missSlot], missArgs, missOpSlot);
        if (missCfg == nullptr) return false;

        if (!missingOutputSlotMatchesHead(premises, premiseN, missSlot, head)) return false;

        const StrSpan missOut = missArgs[missCfg->outputIndices[0]];
        int32_t hits = 0;
        int32_t hSlot = -1;
        for (int32_t s = 0; s < 4; ++s) {
            if (equalSpans(headArgs[s], missOut)) {
                ++hits;
                hSlot = s;
            }
        }
        if (hits != 1 || hSlot == headOpSlot) return false;

        headTargetSlotOut = hSlot;
        missOpSlotOut = missOpSlot;
        headOpSlotOut = headOpSlot;
        return true;
    }

/// @brief Identify every eliminable bound-variable argument slot of a
///        single-premise projection implication rule as a bitmask.
///
/// @details
/// Inspects a one-premise candidate implication `premise => head`.
/// Returns a non-zero bitmask with bit `p` set iff:
///   - both @p premise and @p head are signed flat bracket atoms
///     (`(pred[...])` or `!(pred[...])`, without nested brackets);
///   - @p premise's predicate resolves in `definitions.compiledEntity`
///     with category `"atomic"`;
///   - @p head binds at least one non-`u_` variable, and every bound
///     variable in @p head occurs as a bound variable in @p premise;
///   - slot `p` of @p premise holds a bound (non-`u_`) variable absent
///     from @p head's bound variable set that occurs exactly once in
///     @p premise (so a single `marker` at slot `p` eliminates that
///     variable while all other slots bind concretely from the parked
///     key, covering both binary projections like `(in2[1,2,u_f]) =>
///     (in[1,u_d])` and multi-argument atomic typing projections like
///     `(in3[1,2,3,u_4]) => (in[1,u_1])`).
///
/// @param premise Rule premise span (`(pred[...])` or `!(pred[...])`).
/// @param head    Rule conclusion span (`(pred[...])` or `!(pred[...])`).
/// @return Bitmask of zero-based eliminable argument slot indices in
///         @p premise, or `0` when @p premise => @p head is not a valid
///         atomic projection rule.
/// @invariant Pure read; allocates and mints nothing; asserts premise
///            arity fits in a 32-bit mask.
/// @see `IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses`.
uint32_t AdmissionPolicy::projectionEliminatedArgMask(StrSpan premise, StrSpan head) const {
    if (!isStrictFlatBracketAtom(premise, true) || !isStrictFlatBracketAtom(head, true)) return 0u;
    const StaticLogicalEntity* premEntity = this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(premise));
    if (premEntity == nullptr || premEntity->category != EntityCategory::Atomic) return 0u;

    StrSpan premArgs[ExecutionParameters::MAX_ARITY];
    const int32_t premArgN = getArgsSpans(premise, premArgs, ExecutionParameters::MAX_ARITY);
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
    if (premArgN <= 0 || headArgN <= 0) return 0u;
    assert(premArgN <= 32
        && "projectionEliminatedArgMask: premise arity exceeds 32-bit slot mask");

    StrSpan headVars[ExecutionParameters::MAX_ARITY];
    bool headVarCovered[ExecutionParameters::MAX_ARITY] = {};
    int32_t headVarN = 0;
    for (int32_t h = 0; h < headArgN; ++h) {
        if (headArgs[h].empty()) return 0u;
        if (startsWithSpan(headArgs[h], "u_", 2)) continue;
        bool duplicate = false;
        for (int32_t k = 0; k < headVarN; ++k) {
            if (equalSpans(headVars[k], headArgs[h])) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) headVars[headVarN++] = headArgs[h];
    }
    if (headVarN == 0) return 0u;

    bool inHead[ExecutionParameters::MAX_ARITY] = {};
    for (int32_t p = 0; p < premArgN; ++p) {
        if (premArgs[p].empty()) return 0u;
        if (startsWithSpan(premArgs[p], "u_", 2)) continue;
        for (int32_t k = 0; k < headVarN; ++k) {
            if (equalSpans(headVars[k], premArgs[p])) {
                headVarCovered[k] = true;
                inHead[p] = true;
                break;
            }
        }
    }
    for (int32_t k = 0; k < headVarN; ++k) {
        if (!headVarCovered[k]) return 0u;
    }

    uint32_t elimMask = 0u;
    for (int32_t p = 0; p < premArgN; ++p) {
        if (inHead[p] || startsWithSpan(premArgs[p], "u_", 2)) continue;
        int32_t occurrences = 0;
        for (int32_t q = 0; q < premArgN; ++q) {
            if (equalSpans(premArgs[p], premArgs[q])) ++occurrences;
        }
        if (occurrences == 1) {
            elimMask |= (uint32_t{1} << p);
        }
    }
    return elimMask;
}
} // namespace gl
