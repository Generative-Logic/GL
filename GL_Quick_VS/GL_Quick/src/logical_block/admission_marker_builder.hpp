/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "admission_policy.hpp"
namespace gl {
/// @brief Generate and install the eligible admission-marker variants of a rule.
/// @details Reads policy and definition interfaces, then delegates ordered index
/// writes to HashRuleIndex using the supplied memory and scratch lifetimes.
/// @brief Whether a batch's admission-marker and demand variants are never
///        served.
///
/// @details
/// An incubator batch that bans disintegration neither disintegrates nor
/// admits a witness: a marker's construction request and a demand's case
/// split are never served there, so the batch installs no marker or demand
/// variant (`AdmissionMarkerBuilder::makeNormalizedKeysForAdmission`) and
/// reaches no goal-demand install (`HashRuleInstaller::installGoalDemandVariant`)
/// (D-867). An incubator batch that disintegrates
/// (IncubatorGauss3) and every other batch keep them.
///
/// @param parameters The batch's prover parameters.
/// @return True for an incubator batch with `ban_disintegration` on.
inline bool markersLost(const ProverParameters& parameters) {
    return parameters.incubator_mode && parameters.ban_disintegration;
}

class AdmissionMarkerBuilder {
public:
/// @brief Bind the inputs required to generate admission-marker rules.
/// @details All references outlive this algorithm; construction installs no rules.
/// @param definitions Read-only operator and configuration definitions.
/// @param admissionPolicy Admission classification operations.
/// @param parameters Existing length thresholds.
/// @return Constructed marker generator.
AdmissionMarkerBuilder(const CompiledDefinitionRegistry& definitions, const AdmissionPolicy& admissionPolicy, const ProverParameters& parameters);

/// @brief Install one admission-marker rule variant family — the
        ///        shared interior of @ref makeNormalizedKeysForAdmission's
        ///        regular accept path and the ordis candidate loop, and the
        ///        door of the goal-driven marked-head implication
        ///        (`HashRuleInstaller::installGoalDemandVariant`).
        ///
        /// @details
        /// For each accepted element, the variant installer
        /// builds the marker form of `key[index]` (@p markedArg replaced by
        /// the literal `marker`), then the sorted-ordering main variants —
        /// the normalized key buffer with its reverse map, the reverse-map
        /// decimal rename and, in the first ordering, the marker join record
        /// via `appendJoinRule`.
        ///
        /// @param key           The full key element run.
        /// @param n             The key element count.
        /// @param index         The marked premise's index in @p key.
        /// @param markedArg     The argument replaced by `marker` (the regular
        ///                      route's output arg / the ordis route's
        ///                      input-slot candidate); a slice of `key[index]`.
        /// @param binary        Per-element subkey membership mask (1 = in the
        ///                      subkey), as built by the caller.
        /// @param subkey        The subkey elements (spans into @p key).
        /// @param subCount      The subkey element count.
        /// @param joinRules     The block's join rule store.
        /// @param pool          The pool the variant's join record enters
        ///                      (one `JoinRuleStore` pool bit).
        /// @param nameMap       `NameMap` for int16 encoding.
        /// @param ruleInterner  Rule-registry value interner.
        /// @param originalImpl  The admitting implication span (D-72 owner).
        /// @param ownerVid      The owner scope's NameMap id.
        /// @param ordis2Demand  The LMV tag: true only for the qualifying-slot
        ///                      demand-variant install
        ///                      (D-267). The value
        ///                      stays VERBATIM (no marker substitution) but
        ///                      still decimal-renamed with the subkey's
        ///                      normalized variables: changeable args
        ///                      back-substitute at fire, unchangeable u_
        ///                      args match literally and the firing path's
        ///                      u_-strip grounds them. The LMV is an OWN
        ///                      kind — isMarker stays false (no marker
        ///                      anywhere in the ordis2 machinery); the
        ///                      firing dispatch checks ordis2Demand FIRST,
        ///                      so it never fires as a head.
        /// @param op            Install or the removal policy.
        /// @param memo          The per-copy premise encode memo bound to
        ///                      @p key / @p n; every subkey element is
        ///                      `key[i]` for a masked `i` (asserted), so the
        ///                      installer reads its encodes through the mask
        ///                      instead of re-encoding the text.
        /// @param demandJustification The justification stamped on the
        ///                      LMV: `integration` for a demand extracted
        ///                      from an integration-justified rule,
        ///                      `goalDemand` for the goal near-miss demand
        ///                      and the goal-driven marked-head implication
        ///                      (D-574),
        ///                      `none` (the marker default) otherwise. Read
        ///                      by the firing site: its demand branch
        ///                      exempts `integration` and `goalDemand`
        ///                      demands from the purity gate (`D-357`), its
        ///                      marker branch exempts `goalDemand` markers.
        ///                      Default `none` — existing calls byte-stable.
        /// @return (void)
        /// @invariant Interner-touch sequence identical to the pre-extraction
        ///            inline code (the frozen mint order of the admission
        ///            build); scratch rides the per-slot string / gen arenas
        ///            under this function's own scopes (Rule 28).
        /// @see makeNormalizedKeysForAdmission — the seven call sites of the
        ///      admission build; `HashRuleInstaller::installGoalDemandVariant`;
        ///      `appendJoinRule` — the record door; `KeyEncodeMemo`.
/// @param owner Rule and scope owning the installed variant.
/// @param ruleOwner The packed owner of the rule whose install produced the
///                  copy @p originalImpl, stamped on the variant's join
///                  records (`JoinRuleRecord::ruleOwner`); 0 when the install
///                  lists no rule on the copy.
void installAdmissionMarkerVariants(
            const StrSpan* key, std::size_t n,
            std::size_t index, StrSpan markedArg,
            const int* binary, const StrSpan* subkey, int32_t subCount,
            JoinRuleStore& joinRules,
            int32_t pool,
            NameMap& nameMap,
            ValueInterner& ruleInterner,
            StrSpan originalImpl,
            NameId ownerVid,
            RuleOwner owner,
            RuleOwner ruleOwner,
            bool ordis2Demand,
            const RuleIndexOp& op,
            KeyEncodeMemo& memo,
            RuleJustification demandJustification = RuleJustification::none);

public:
/// @brief Span-run overload of @ref makeNormalizedKeysForAdmission — the
        ///        span-native body.
        ///
        /// @details
        /// Retains an anchor premise in every derivative key while keeping the
        /// regular, input-slot, theorem-relation, and ordis2-demand
        /// non-anchor qualification gates unchanged. Reads the key as a
        /// caller-owned `StrSpan` run and takes value /
        /// originalImpl / validity as spans so callers
        /// (`addToHashMemory`) reach it with 0% heap.
        ///
        /// @param key                The key elements as a `StrSpan` run; cap
        ///                           `MAX_ADMISSION_KEY_ELEMENTS + 1`.
        /// @param keyN               The element count.
        /// @param joinRules          The block's join rule store.
        /// @param pool               The pool the variants' join records enter
        ///                           (one `JoinRuleStore` pool bit).
        /// @param nameMap            `NameMap` for int16 encoding.
        /// @param ruleInterner       Rule-registry value interner.
        /// @param value              Head expression span.
        /// @param minNumOperatorsKey Threshold for `implicationIsQualified`.
        /// @param originalImpl       The admitting implication span (D-72 owner).
        /// @param validityName       Owner scope span.
        /// @param ruleOwner          The packed owner of the rule whose install
        ///                           produced the copy @p originalImpl, stamped
        ///                           on every variant's join records
        ///                           (`JoinRuleRecord::ruleOwner`); 0 when the
        ///                           install lists no rule on the copy.
        /// @param op                 Install (default) or the removal policy.
        /// @param memo               The caller's per-copy premise encode memo
        ///                           bound to exactly @p key / @p keyN
        ///                           (`addToHashMemory` shares its copy's
        ///                           memo); `nullptr` = a standalone call that
        ///                           owns a local memo. Either way every
        ///                           derivative key reads its premises through
        ///                           the memo, never re-encoding a text.
        /// @param integrationJustified Whether the installing rule carries the
        ///                           `"integration"` justification — selects the
        ///                           integration floor in the ordis2 demand
        ///                           pass's minimum-premise gate; refuses the
        ///                           theorem-relation pass.
        /// @param goalNearMiss       Whether the installing rule is a root
        ///                           goal's flat integration rule — runs the
        ///                           near-miss pass, which installs a
        ///                           `goalDemand` demand variant for each
        ///                           qualifying single omitted premise slot
        ///                           (`goalNearMissSlotQualifies`; D-574) and,
        ///                           when two or more named positive implication
        ///                           premises hold alongside a grounded
        ///                           constructive core, one simultaneous
        ///                           multi-implication variant per omitted named
        ///                           implication (`isNamedPositiveImplicationCore`,
        ///                           `goalMultiImplicationNearMissSlotQualifies`;
        ///                           D-1008).
        ///                           A removal replays it with the same value.
        /// @return (void)
        /// @see installAdmissionMarkerVariants.
void makeNormalizedKeysForAdmission(
            const StrSpan* key, int32_t keyN,
            JoinRuleStore& joinRules,
            int32_t pool,
            NameMap& nameMap,
            ValueInterner& ruleInterner,
            StrSpan value,
            int minNumOperatorsKey,
            StrSpan originalImpl,
            StrSpan validityName,
            RuleOwner ruleOwner,
            const RuleIndexOp& op = RuleIndexOp{},
            KeyEncodeMemo* memo = nullptr,
            bool integrationJustified = false,
            bool goalNearMiss = false);

private:
const CompiledDefinitionRegistry& definitions;
const AdmissionPolicy& admissionPolicy;
const ProverParameters& parameters;
};
} // namespace gl
