/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "admission_marker_builder.hpp"
#include "../inference/hash_key_builder.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/join_rules.hpp"
#include "../infra/join_mode.hpp"
#include "../infra/rt_tracker.hpp"
#include "rejected_source_memory.hpp"
namespace gl {
/// @brief Bind the inputs required to generate admission-marker rules.
/// @details All references outlive this algorithm; construction installs no rules.
/// @param definitions Read-only operator and configuration definitions.
/// @param admissionPolicy Admission classification operations.
/// @param parameters Existing length thresholds.
/// @return Constructed marker generator.
AdmissionMarkerBuilder::AdmissionMarkerBuilder(const CompiledDefinitionRegistry& definitions, const AdmissionPolicy& admissionPolicy, const ProverParameters& parameters)
 : definitions(definitions), admissionPolicy(admissionPolicy), parameters(parameters) {}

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
        /// via `appendJoinRule`. The regular and ordis2
        /// routes share key construction.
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
void AdmissionMarkerBuilder::installAdmissionMarkerVariants(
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
        RuleJustification demandJustification) {
        {
            constexpr int32_t kKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(n <= static_cast<std::size_t>(kKeyCap)
                && "installAdmissionMarkerVariants: key size exceeds cap");
            assert(memo.key == key && memo.keyN == static_cast<int32_t>(n)
                && "installAdmissionMarkerVariants: the memo is bound to another key run");

            // subkey[j] is key[subIdx[j]] — the j-th premise the caller's
            // mask selected, in key order (the span identity is asserted) —
            // so the memo is read through the mask.
            int32_t subIdx[kKeyCap];
            {
                int32_t j = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (!binary[i]) continue;
                    assert(j < subCount
                        && "installAdmissionMarkerVariants: more masked premises than subkey elements");
                    assert(subkey[j].ptr == key[i].ptr && subkey[j].len == key[i].len
                        && "installAdmissionMarkerVariants: a subkey element is not the masked premise");
                    subIdx[j++] = static_cast<int32_t>(i);
                }
                assert(j == subCount
                    && "installAdmissionMarkerVariants: mask and subkey disagree");
            }

            // Replace the marked arg with "marker" -> a ScratchString on the
            // string tier (replaceKeysScratch, byte-exact to
            // ce::replaceKeysInString), held across both blocks by mnkStrScope.
            // The ordis2-demand route keeps the value VERBATIM instead — no
            // marker token; changeable args ride the decimal rename below
            // and back-substitute at fire, unchangeable u_ args match
            // literally and the firing path's u_-strip grounds them — the
            // fired demand is ground either way.
            // Per-registry slot derivation (the two registries differ by one
            // slot; each fallback comes from its OWN slotCount() — see the
            // addToHashMemory site note).
            ScratchArena& mnkStrArena = workerStringScratch();
            ScratchScope mnkStrScope(mnkStrArena);
            StrReplacement markerPair[1];
            markerPair[0].key = ordis2Demand ? StrSpan() : markedArg;
            markerPair[0].value = StrSpan("marker", 6);
            const ScratchString replaced = ordis2Demand
                ? ScratchString::copyFrom(mnkStrArena, key[index].ptr,
                                          key[index].len)
                : replaceKeysScratch(mnkStrArena, key[index], markerPair, 1);

            // --- Main variants: the marker records ---
            // Every variant gets its marker record, whatever its premise
            // count; the stack runs below hold the key cap asserted above.
            {
                const int32_t sn = subCount;
                RT_SCOPE_HERE("ADM_WHOLEKEY");

                StrSpan sids[kKeyCap];
                for (int32_t i = 0; i < sn; ++i)
                    sids[i] = extractExpressionSpan(subkey[i]);

                ScratchArena& mnkGenArena = workerGenScratch();

                // getRemainingArgs yields a compareSpans sorted-unique run; the
                // record's fixed-name ids (ruleInterner) are minted in that order.
                StrSpan remScratch[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                const int32_t remScratchN = gl::HashKeyBuilder::getRemainingArgs(
                    subkey, subCount, remScratch,
                    ExecutionParameters::MAX_ADMISSION_REM_ARGS);



                // The premises in their first sorted ordering: the join record reads
                // them in this order, which numbers the head template's variables.
                int32_t ordering[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                sortedPremiseOrdering(sids, sn, ordering);
                ScratchScope orderingScope(mnkStrArena);

                // Span-native int encode (no heap EncodedExpression -> no
                // parseArgument); joinAtomsFromEncoded numbers the variables
                // that the value variant renames.
                IntEncodedExpr intEncoded[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                const NameId intEncCount = static_cast<NameId>(sn);
                assert(intEncCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "makeNormalizedKeysForAdmission: subkey element count exceeds cap");
                {
                RT_SCOPE_HERE("ADM_WK_ENCODE");
                for (int32_t k = 0; k < sn; ++k)
                    intEncoded[k] = memo.at(subIdx[ordering[k]], nameMap);
                }

                // Remove policy: no record (a removal kills the variant's
                // join records by their owner).
                if (!op.isRemove()) {
                    JoinAtom atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    NameId variableNames[ExecutionParameters::MAX_KEY_SLOTS];
                    const int32_t variableCount = joinAtomsFromEncoded(intEncoded, sn, atoms, variableNames);

                    // Rename run { normalized-var name -> decimal id } from
                    // the record numbering. mp2 order is NOT observable (replaceKeysScratch is
                    // greedy-longest, order-independent), so id order suffices —
                    // byte-identical to the former lex-ordered std::map. The key
                    // spans are NameMap decodeView: no NameMap mint falls between
                    // here and the last replaceKeysScratch use (the mints below are
                    // ruleInterner), so decodeView is I-3-safe (proved per-site).
                    StrReplacement mp2Pairs[ExecutionParameters::MAX_KEY_SLOTS];
                    int32_t mp2PairsN = 0;
                    int32_t valueId = 0;
                    bool isMarker = false;
                    {
                    RT_SCOPE_HERE("ADM_WK_VALUE_VARIANT");
                    for (int32_t v = 0; v < variableCount; ++v) {
                        assert(mp2PairsN < ExecutionParameters::MAX_KEY_SLOTS
                            && "makeNormalizedKeysForAdmission valueVariant: rename pair count exceeds cap");
                        char decTmp[12];
                        const int32_t decN = writeDecimalDigits(decTmp, v + 1);
                        char* decBuf = mnkStrArena.allocBytes(decN);
                        std::memcpy(decBuf, decTmp, static_cast<std::size_t>(decN));
                        mp2Pairs[mp2PairsN].key = nameMap.decodeView(variableNames[v]);
                        mp2Pairs[mp2PairsN].value = StrSpan(decBuf, decN);
                        ++mp2PairsN;
                    }

                    const ScratchString valueVariant =
                        replaceKeysScratch(mnkStrArena, StrSpan(replaced), mp2Pairs, mp2PairsN);

                    // Marker value id + isMarker flag (id-run door, no owning
                    // LMV). An ordis2-demand value carries no marker token
                    // and is NOT flagged isMarker — the demand kind is its
                    // own (maintainer decision 2026-08-10); the firing
                    // dispatch checks ordis2Demand FIRST, so the head
                    // branch never fires it.
                    valueId = ruleInterner.encode(StrSpan(valueVariant));
                    isMarker =
                        containsSpan(StrSpan(valueVariant), StrSpan("marker", 6));
                    } // RT_SCOPE ADM_WK_VALUE_VARIANT

                    // replKey ids: each valid subkey element (binary[i], subkey only
                    // — never key[index]) with the rename applied, minted in binary
                    // order == the former replKey vector order.
                    int32_t keyIds[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    int32_t keyIdsN = 0;
                    {
                    RT_SCOPE_HERE("ADM_WK_KEYIDS");
                    for (std::size_t i = 0; i < n; ++i) {
                        if (binary[i]) {
                            assert(keyIdsN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                                && "makeNormalizedKeysForAdmission replKey: element count exceeds cap");
                            const ScratchString e = replaceKeysScratch(
                                mnkStrArena, key[i], mp2Pairs, mp2PairsN);
                            keyIds[keyIdsN++] = ruleInterner.encode(StrSpan(e));
                        }
                    }
                    } // RT_SCOPE ADM_WK_KEYIDS

                    // remainingArgIds: walk remScratch (run order == former set-lex).
                    int32_t remIds[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                    int32_t originalImplId = 0;
                    {
                    RT_SCOPE_HERE("ADM_WK_LMV_FIELDS");
                    for (int32_t i = 0; i < remScratchN; ++i)
                        remIds[i] = ruleInterner.encode(remScratch[i]);
                    originalImplId = ruleInterner.encode(originalImpl);
                    }

                    // The variant's join record, one per pool, read in the
                    // first sorted ordering (its premise order numbers the
                    // variables as this ordering's head template does).
                    {
                        RT_SCOPE_HERE("ADM_JOIN_RECORD");
                        appendJoinRule(joinRules, intEncoded, sn, valueId, isMarker,
                            keyIds, keyIdsN, remIds, remScratchN, originalImplId, ownerVid,
                            nullptr, 0, demandJustification, false, true,
                            /*subsetExclusion=*/false, ordis2Demand,
                            owner, mnkGenArena, pool, ruleOwner);
                    }
                }
            }
        }
    }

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
void AdmissionMarkerBuilder::makeNormalizedKeysForAdmission(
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
        const RuleIndexOp& op,
        KeyEncodeMemo* memo,
        bool integrationJustified,
        bool goalNearMiss) {

        // An incubator batch that bans disintegration neither disintegrates
        // nor admits a witness, so no request a marker or demand variant
        // files is ever served: its rules install none, and a removal has
        // none to remove (D-867).
        if (markersLost(parameters)) return;
        constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
        assert(keyN <= kKeyCap
            && "makeNormalizedKeysForAdmission: key size exceeds cap");

        // The premise encode memo: the install's per-copy memo when the
        // caller shares one (bound to this very key run — asserted), else a
        // local one for a standalone call. Both are the same contract; every
        // derivative key below reads its premises through it.
        const bool standalone = (memo == nullptr);
        KeyEncodeMemo localMemo;
        if (standalone) {
            localMemo.bind(key, keyN);
            memo = &localMemo;
        }
        assert(memo->key == key && memo->keyN == keyN
            && "makeNormalizedKeysForAdmission: the memo is bound to another key run");
        KeyEncodeMemo& encMemo = *memo;
        const NameId ownerVid = nameMap.encode(validityName);
        // The admitting rule's owner identity for every derivative index entry
        // (same pair as the head install's: the implication text's ruleInterner
        // id + the install scope id).
        const RuleOwner owner =
            packRuleOwner(ruleInterner.encode(originalImpl), ownerVid);
        const auto installLeavingOut = [&](int32_t index, StrSpan markedArg, bool ordis2Demand,
                                           RuleJustification justification) {
            int binary[kKeyCap];
            StrSpan subkey[kKeyCap];
            int32_t subCount = 0;
            for (int32_t i = 0; i < keyN; ++i) {
                binary[i] = (i == index) ? 0 : 1;
                if (i != index) subkey[subCount++] = key[i];
            }
            assert(subCount >= 1
                && "makeNormalizedKeysForAdmission: qualifying slot with empty subkey");
            installAdmissionMarkerVariants(key,
                static_cast<std::size_t>(keyN),
                static_cast<std::size_t>(index), markedArg,
                binary, subkey, subCount, joinRules, pool, nameMap,
                ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                ordis2Demand, op, encMemo, justification);
        };

        // THIRD, independent qualification pass (D-267)
        {
            RT_SCOPE_HERE("ADM_PASS_ORDIS2");
            for (int32_t index = 0; index < keyN; ++index) {
                if (!admissionPolicy.ordis2DemandSlotQualifies(key, keyN, index,
                        integrationJustified)) continue;
                installLeavingOut(index, StrSpan(), /*ordis2Demand=*/true,
                    integrationJustified ? RuleJustification::integration
                                         : RuleJustification::none);
            }
        }

        // Goal near-miss (D-574) and goal-shot (D-892) passes on flat goal integration rules.
        if (goalNearMiss) {
            {
                RT_SCOPE_HERE("ADM_PASS_GOAL_NEAR_MISS");
                for (int32_t index = 0; index < keyN; ++index) {
                    if (!admissionPolicy.goalNearMissSlotQualifies(key, keyN, index)) continue;
                    installLeavingOut(index, StrSpan(), /*ordis2Demand=*/true,
                        RuleJustification::goalDemand);
                }
                int binary[kKeyCap];
                StrSpan subkey[kKeyCap];
                int32_t subCount = 0;
                int32_t impCount = 0;
                for (int32_t i = 0; i < keyN; ++i) {
                    const bool isImp = admissionPolicy.isNamedPositiveImplicationCore(key[i]);
                    binary[i] = isImp ? 0 : 1;
                    if (isImp) {
                        ++impCount;
                    } else {
                        subkey[subCount++] = key[i];
                    }
                }
                if (impCount >= 2 && subCount >= 1) {
                    for (int32_t index = 0; index < keyN; ++index) {
                        if (!admissionPolicy.goalMultiImplicationNearMissSlotQualifies(
                                key, keyN, index)) {
                            continue;
                        }
                        installAdmissionMarkerVariants(key,
                            static_cast<std::size_t>(keyN),
                            static_cast<std::size_t>(index), StrSpan(),
                            binary, subkey, subCount, joinRules, pool, nameMap,
                            ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                            /*ordis2Demand=*/true, op, encMemo,
                            RuleJustification::goalDemand);
                    }
                }
            }
            {
                RT_SCOPE_HERE("ADM_PASS_GOAL_SHOT");
                int32_t shotIndex[kKeyCap];
                StrSpan shotOutput[kKeyCap];
                int32_t shotN = 0;
                for (int32_t index = 0; index < keyN; ++index) {
                    if (!admissionPolicy.goalShotSlotQualifies(key, keyN, index)) continue;
                    const StaticCoreConfig* cfg =
                        definitions.staticImage().coreConfig(extractExpressionSpan(key[index]));
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t argsN = getArgsSpans(key[index], args,
                                                       ExecutionParameters::MAX_ARITY);
                    assert(cfg != nullptr && cfg->outputIndices.size() == 1
                        && cfg->outputIndices[0] < argsN
                        && "goal-shot pass: a shot premise has one output slot");
                    shotIndex[shotN] = index;
                    shotOutput[shotN] = args[cfg->outputIndices[0]];
                    ++shotN;
                }
                const auto namesShotOutput = [&](StrSpan premise) -> bool {
                    StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t pN = getArgsSpans(premise, pArgs,
                                                    ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < pN; ++a)
                        for (int32_t s = 0; s < shotN; ++s)
                            if (equalSpans(pArgs[a], shotOutput[s])) return true;
                    return false;
                };
                for (int32_t s = 0; s < shotN; ++s) {
                    int binary[kKeyCap];
                    StrSpan subkey[kKeyCap];
                    int32_t subCount = 0;
                    int32_t present = 0;
                    for (int32_t i = 0; i < keyN; ++i) {
                        const bool kept = i != shotIndex[s] && !namesShotOutput(key[i]);
                        binary[i] = kept ? 1 : 0;
                        if (!kept) continue;
                        subkey[subCount++] = key[i];
                        if (!AdmissionPolicy::isAnchorSpan(key[i])) ++present;
                    }
                    // The key needs `kGoalDemandMinPresentPremises` non-anchor
                    // premises. A key below that floor still installs when it
                    // is computed from the goal
                    // (D-1050): at least one
                    // non-anchor premise, and every non-anchor premise a
                    // function value at determined arguments in some order,
                    // atomic or a compound whose definition is a recipe
                    // (`AdmissionPolicy::premisesEvaluate`, the walk of
                    // D-894). Such a key names objects the goal's own
                    // arguments fix, one function value after the other, so
                    // it adds no search; row 2.2's `complSpec` keys its two
                    // `placeVal` shots by two `in2` this way.
                    if (present < ExecutionParameters::kGoalDemandMinPresentPremises
                        && !(present >= 1
                             && admissionPolicy.premisesEvaluate(subkey, subCount, StrSpan()))) continue;
                    installAdmissionMarkerVariants(key,
                        static_cast<std::size_t>(keyN),
                        static_cast<std::size_t>(shotIndex[s]), shotOutput[s],
                        binary, subkey, subCount, joinRules, pool, nameMap,
                        ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                        /*ordis2Demand=*/false, op, encMemo,
                        RuleJustification::goalDemand);
                }
                // Chained shots (D-1113), after the
                // shots above, which they leave as they are: a compound
                // operator premise whose inputs the rule defines (outputs of
                // the shots above, of chained shots of a lower level, of
                // atomic function values over such inputs) is shot too. The
                // effective depth of a rule variable is the shallowest depth
                // among the premises that define it. The key of a chained shot
                // S of level L is every other premise that is no chained shot
                // of level L or higher, does not name S's output and names no
                // rule variable of effective depth L or higher, the anchor
                // included. S installs when every input of S that is no `u_`
                // name is named by a premise of its key (a definer of an input
                // that names S's output, which another premise defines more
                // shallowly, leaves the key) and the key holds
                // `kGoalDemandMinPresentPremises` non-anchor premises; the
                // computed-key exception of D-1050 is not read for it.
                int32_t chainedLevel[kKeyCap];
                int32_t definedDepth[kKeyCap];
                StrSpan definedOutput[kKeyCap];
                const int32_t chainedN = admissionPolicy.chainedGoalShotLevels(key, keyN, chainedLevel,
                    definedDepth, definedOutput);
                // The deepest effective depth among the rule variables each
                // premise names, -1 for a premise that names none with a depth.
                int32_t namedDepth[kKeyCap];
                for (int32_t i = 0; i < keyN && chainedN > 0; ++i) {
                    namedDepth[i] = -1;
                    StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t pN = getArgsSpans(key[i], pArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < pN; ++a) {
                        if (startsWithSpan(pArgs[a], "u_", 2)) continue;
                        int32_t effective = -1;
                        for (int32_t k = 0; k < keyN; ++k) {
                            if (definedDepth[k] < 0 || !equalSpans(definedOutput[k], pArgs[a])) continue;
                            if (effective < 0 || definedDepth[k] < effective) effective = definedDepth[k];
                        }
                        if (effective > namedDepth[i]) namedDepth[i] = effective;
                    }
                }
                for (int32_t s = 0; s < keyN && chainedN > 0; ++s) {
                    if (chainedLevel[s] == 0) continue;
                    const int32_t shotLevel = chainedLevel[s];
                    int binary[kKeyCap];
                    StrSpan subkey[kKeyCap];
                    int32_t subCount = 0;
                    int32_t present = 0;
                    for (int32_t i = 0; i < keyN; ++i) {
                        const bool kept = i != s && chainedLevel[i] < shotLevel
                            && namedDepth[i] < shotLevel
                            && !gl::exprHasExactArg(key[i], definedOutput[s]);
                        binary[i] = kept ? 1 : 0;
                        if (!kept) continue;
                        subkey[subCount++] = key[i];
                        if (!AdmissionPolicy::isAnchorSpan(key[i])) ++present;
                    }
                    // Every input of the shot that is no `u_` name must be
                    // named by its key, so that the fired marked premise
                    // carries the fired values of its inputs; a shot whose key
                    // lost every premise naming an input installs nothing.
                    StrSpan sArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t sN = getArgsSpans(key[s], sArgs, ExecutionParameters::MAX_ARITY);
                    bool inputsNamed = true;
                    for (int32_t a = 0; a < sN && inputsNamed; ++a) {
                        if (equalSpans(sArgs[a], definedOutput[s])) continue;
                        if (startsWithSpan(sArgs[a], "u_", 2)) continue;
                        bool named = false;
                        for (int32_t k = 0; k < subCount && !named; ++k)
                            named = gl::exprHasExactArg(subkey[k], sArgs[a]);
                        inputsNamed = named;
                    }
                    if (!inputsNamed) continue;
                    if (present < ExecutionParameters::kGoalDemandMinPresentPremises) continue;
                    installAdmissionMarkerVariants(key,
                        static_cast<std::size_t>(keyN),
                        static_cast<std::size_t>(s), definedOutput[s],
                        binary, subkey, subCount, joinRules, pool, nameMap,
                        ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                        /*ordis2Demand=*/false, op, encMemo,
                        RuleJustification::goalDemand);
                }
            }
        }

        // FOURTH & FIFTH independent qualification passes: input-slot (D-288)
        // followed by theorem-relation (D-370), preserving pass-then-slot order
        // while skipping duplicate Pass-4 checks in Pass 5 via pass4Mask.
        uint64_t pass4Mask[kKeyCap] = {};
        const auto installInputSlotPass = [&](bool theoremRelation) {
            for (int32_t index = 0; index < keyN; ++index) {
                if (AdmissionPolicy::isAnchorSpan(key[index])) continue;
                if (key[index].len > 0 && key[index].ptr[0] == '!') continue;
                const StaticCoreConfig* elemCfg =
                    definitions.staticImage().coreConfig(extractExpressionSpan(key[index]));
                if (elemCfg == nullptr) continue;
                StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                const int32_t elemArgsN = getArgsSpans(key[index], elemArgs,
                    ExecutionParameters::MAX_ARITY);
                const int32_t inputN = elemCfg->inputIndices.size();
                assert(inputN <= 64 && "input-slot demand pass: input count exceeds mask");
                for (int32_t ip = 0; ip < inputN; ++ip) {
                    if (!theoremRelation) {
                        if (!admissionPolicy.inputSlotDemandSlotQualifies(key, keyN, index, ip, value))
                            continue;
                        pass4Mask[index] |= uint64_t(1) << ip;
                    } else {
                        if (((pass4Mask[index] >> ip) & 1u) != 0
                            || !admissionPolicy.theoremRelationDemandSlotQualifies(
                                key, keyN, index, ip, value, integrationJustified)) {
                            continue;
                        }
                    }
                    const int idx = elemCfg->inputIndices[ip];
                    assert(idx >= 0 && idx < elemArgsN
                        && "input-slot demand pass: qualified slot out of range");
                    installLeavingOut(index, elemArgs[idx], false, RuleJustification::none);
                }
            }
        };
        {
            RT_SCOPE_HERE("ADM_PASS_INPUT_SLOT");
            installInputSlotPass(false);
        }
        if (!integrationJustified) {
            RT_SCOPE_HERE("ADM_PASS_THEOREM_RELATION");
            installInputSlotPass(true);
        }

        const bool regularQualified =
            admissionPolicy.implicationIsQualified(key, keyN, value, minNumOperatorsKey);
        if (!regularQualified) return;

        const std::size_t n = static_cast<std::size_t>(keyN);
        const bool baselineQualified =
            admissionPolicy.baselineClassicQualifies(key, keyN, value, minNumOperatorsKey);
        const bool hasUPrefix = AdmissionPolicy::hasUPrefixInKey(key, keyN);

        RT_SCOPE_HERE("ADM_PASS_REGULAR");
        for (std::size_t index = 0; index < n; ++index) {
            // The anchor is permanent context for every derivative rule; it
            // is never itself the missing premise.
            if (AdmissionPolicy::isAnchorSpan(key[index])) continue;
            const StaticCoreConfig* cfg =
                definitions.staticImage().coreConfig(extractExpressionSpan(key[index]));
            // A premise without a configuration is an unnamed predicate of a
            // supplied row (D-643). Like every numbered compact it has no slot
            // of its own, its parts carry the types (I-267), so it is no
            // missing-premise candidate, as a configured numbered compact is
            // not.
            if (cfg == nullptr) {
                const StaticLogicalEntity* unnamed =
                    definitions.staticImage().compiledEntity(extractExpressionSpan(key[index]));
                assert(unnamed != nullptr && unnamed->category != EntityCategory::Atomic
                    && "regular pass: a premise without a configuration is an unnamed compact");
                continue;
            }
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(key[index], args,
                                               ExecutionParameters::MAX_ARITY);

            // Single output arg (0 or 1) — a StrSpan slice of key[index].
            StrSpan outputArg;
            bool haveOutput = false;
            for (int idx : cfg->outputIndices) {
                if (idx >= 0 && idx < argsN) {
                    assert(!haveOutput
                        && "Expression must have 0 or 1 output argument");
                    outputArg = args[idx];
                    haveOutput = true;
                }
            }
            if (!haveOutput) {
                continue;
            }

            // Binary mask + subkey (spans into key[], caller-stable).
            int binary[kKeyCap];
            for (int32_t i = 0; i < static_cast<int32_t>(n); ++i) binary[i] = 0;
            StrSpan subkey[kKeyCap];
            int32_t subCount = 0;
            int validCount = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (i == index) continue;
                const bool containsOutput =
                    gl::AdmissionPolicy::elementContainsArg(key[i], outputArg);
                if (gl::AdmissionPolicy::isAnchorSpan(key[i])) {
                    // The anchor always remains in the derivative key, while
                    // the existing non-output qualification count is unchanged.
                    binary[i] = 1;
                    subkey[subCount++] = key[i];
                    if (!containsOutput) validCount++;
                    continue;
                }
                if (!containsOutput) {
                    binary[i] = 1;
                    subkey[subCount++] = key[i];
                    validCount++;
                }
            }

            // Criteria (A)-(E) match AdmissionPolicy::implicationIsQualified without head-output narrowing.
            const bool acceptedByClassic = baselineQualified && (
                (validCount == static_cast<int>(n) - 1) ||
                (validCount == parameters.minLenLongKey - 1));
            const bool acceptedByLocalU = hasUPrefix &&
                admissionPolicy.elementMatchesLocalUCriterion(index, key, keyN, value);
            const bool acceptedByOperatorRelation = admissionPolicy.operatorRelationSlotQualifies(
                key, keyN, static_cast<int32_t>(index), value, minNumOperatorsKey);
            const bool acceptedByCompoundOperator = admissionPolicy.compoundOperatorSlotQualifies(
                key, keyN, static_cast<int32_t>(index), value);
            const bool accept = acceptedByClassic || acceptedByLocalU
                || acceptedByOperatorRelation || acceptedByCompoundOperator;

            if (!accept) continue;
            // Gate C: a request whose derivative key types a value nothing
            // else in the request names is filed once per typed value; it is
            // not installed (D-747).
            if (gl::AdmissionPolicy::holdsDanglingTyping(subkey, subCount, key[index])) {
                continue;
            }

            installAdmissionMarkerVariants(key, n, index, outputArg,
                binary, subkey, subCount, joinRules, pool, nameMap,
                ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                /*ordis2Demand=*/false, op, encMemo);
        }
    }
} // namespace gl
