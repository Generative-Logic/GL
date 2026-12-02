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
#include "../infra/hashburst_dump.hpp"
#include "../infra/rt_tracker.hpp"
#include "../proof/worker_context.hpp"
#include <fstream>
#include <sstream>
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
        /// via `appendJoinRule` (carrying @p ordisOnly). The regular and OR
        /// routes share key construction; the OR route marks its records with
        /// the corresponding rule tag.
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
        /// @param ordisOnly     The LMV tag: true only for ordis-route
        ///                      installs.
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
        bool ordisOnly,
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
            const unsigned mnkStrSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            const unsigned mnkGenSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& mnkStrArena = scratchArenas().forSlot(mnkStrSlot);
            ScratchScope mnkStrScope(mnkStrArena);
            StrReplacement markerPair[1];
            markerPair[0].key = ordis2Demand ? StrSpan() : markedArg;
            markerPair[0].value = StrSpan("marker", 6);
            const ScratchString replaced = ordis2Demand
                ? ScratchString::copyFrom(mnkStrArena, key[index].ptr,
                                          key[index].len)
                : replaceKeysScratch(mnkStrArena, key[index], markerPair, 1);

            // --- Main variants: the marker records ---
            {
                const int32_t sn = subCount;
                if (sn > parameters.sizeAllPermutationsAna) return;
                RT_SCOPE_HERE("ADM_WHOLEKEY");

                StrSpan sids[kKeyCap];
                for (int32_t i = 0; i < sn; ++i)
                    sids[i] = extractExpressionSpan(subkey[i]);

                ScratchArena& mnkGenArena = genScratchArenas().forSlot(mnkGenSlot);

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
                            ordisOnly, /*subsetExclusion=*/false, ordis2Demand,
                            owner, mnkGenArena, pool, ruleOwner);
                    }
                }
            }
        }
    }

/// @brief Span-run overload of @ref makeNormalizedKeysForAdmission — the
///        span-native body; the `const std::vector<std::string>&` form
///        forwards.
///
/// @details
/// Equivalent to the vector form: both retain an anchor premise in every
/// derivative key while leaving the regular, ordis-only, and ordis2-demand
/// non-anchor qualification gates unchanged. Both use the same
/// normalization / owner-map / marker LMV machinery on the same bytes and
/// the same interner-touch sequence. This overload reads the key as a
/// caller-owned `StrSpan` run and takes value /
/// originalImpl / validity as spans, so a span-native caller
/// (`addToHashMemory`) reaches it 0% heap. The vector form builds a stack
/// `StrSpan` run and delegates here.
///
/// @param key                The key elements as a `StrSpan` run; cap
///                           `MAX_ADMISSION_KEY_ELEMENTS + 1`.
/// @param keyN               The element count.
/// @param joinRules          The block's join rule store.
/// @param pool               The pool the variants' join records enter (one
///                           `JoinRuleStore` pool bit).
/// @param nameMap            `NameMap` for int16 encoding.
/// @param ruleInterner       Rule-registry value interner.
/// @param value              Head expression span.
/// @param minNumOperatorsKey Threshold for `implicationIsQualified`.
/// @param originalImpl       The admitting implication span (D-72 owner).
/// @param validityName       Owner scope span.
/// @param mbTrap             Reserved (debug instrumentation hook).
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
/// @return (void)
/// @see makeNormalizedKeysForAdmission(const std::vector<std::string>&, …)
///      — the twin oracle.
void AdmissionMarkerBuilder::makeNormalizedKeysForAdmission(
        const std::vector<std::string>& key,
        JoinRuleStore& joinRules,
        int32_t pool,
        NameMap& nameMap,
        ValueInterner& ruleInterner,
        const std::string& value,
        int minNumOperatorsKey,
        const std::string& originalImpl,
        const std::string& validityName,
        const Memory* mbTrap,
        bool integrationJustified) {
        // Vector forwarder onto the span-run body (the additive twin) — build a
        // stack StrSpan run over the caller-stable vector strings, byte-identical.
        // A standalone install lists no rule on the copy: its records carry
        // no rule ownership (rule owner 0).
        StrSpan keyRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        const int32_t keyFwdN = static_cast<int32_t>(key.size());
        assert(keyFwdN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1
            && "makeNormalizedKeysForAdmission forwarder: key size exceeds cap");
        for (int32_t i = 0; i < keyFwdN; ++i) keyRun[i] = StrSpan(key[i]);
        makeNormalizedKeysForAdmission(keyRun, keyFwdN, joinRules, pool, nameMap,
            ruleInterner, StrSpan(value), minNumOperatorsKey,
            StrSpan(originalImpl), StrSpan(validityName), /*ruleOwner=*/0, mbTrap,
            RuleIndexOp{}, nullptr, integrationJustified);
    }

/// @brief Span-run overload of @ref makeNormalizedKeysForAdmission — the
        ///        span-native body; the `const std::vector<std::string>&` form
        ///        forwards.
        ///
        /// @details
        /// Equivalent to the vector form: both retain an anchor premise in every
        /// derivative key while leaving the regular, ordis-only, and ordis2-demand
        /// non-anchor qualification gates unchanged. Both use the same
        /// normalization / owner-map / marker LMV machinery on the same bytes and
        /// the same interner-touch sequence. This overload reads the key as a
        /// caller-owned `StrSpan` run and takes value /
        /// originalImpl / validity as spans, so a span-native caller
        /// (`addToHashMemory`) reaches it 0% heap. The vector form builds a stack
        /// `StrSpan` run and delegates here.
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
        /// @param mbTrap             Reserved (debug instrumentation hook).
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
        ///                           qualifying premise slot
        ///                           (`goalNearMissSlotQualifies`;
        ///                           D-574).
        ///                           A removal replays it with the same value.
        /// @return (void)
        /// @see makeNormalizedKeysForAdmission(const std::vector<std::string>&, …)
        ///      — the twin oracle.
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
        const Memory* mbTrap,
        const RuleIndexOp& op,
        KeyEncodeMemo* memo,
        bool integrationJustified,
        bool goalNearMiss) {

        // An incubator batch that bans disintegration neither disintegrates
        // nor admits a witness, so no request a marker or demand variant
        // files is ever served: its rules install none, and a removal has
        // none to remove (D-867).
        if (markersLost(parameters)) return;

        static const bool traceEnabled = [] {
#ifdef _WIN32
            size_t required = 0;
            const errno_t result = getenv_s(&required, nullptr, 0, "GL_FTA_BLOWUP_TRACE");
            assert(result == 0);
            return required != 0;
#else
            return std::getenv("GL_FTA_BLOWUP_TRACE") != nullptr;
#endif
        }();
        const bool traceTarget = traceEnabled && mbTrap && hashburst_dump::isTargetLB(*mbTrap);
        const auto traceQualification = [&](const char* stage, int32_t index, int32_t validCount,
                bool classic = false, bool local = false, bool headOverlap = false) {
            if (!traceTarget) return;
            std::ostringstream line;
            line << "[FTA-DEMAND-RULE] " << stage << " scope=" << validityName.toStdString()
                 << " remove=" << op.isRemove() << " index=" << index << " valid=" << validCount
                 << " minimum=" << minNumOperatorsKey << " classic=" << classic << " local=" << local
                 << " headOverlap=" << headOverlap << " key={";
            for (int32_t i = 0; i < keyN; ++i) line << (i ? ";" : "") << key[i].toStdString();
            line << "} head=" << value.toStdString() << " carrier=" << originalImpl.toStdString() << "\n";
            // permanent instrument: GL_FTA_BLOWUP_TRACE (AGENTS.md Rule 36), off unless the variable is set
            std::ofstream trace(".debug/traps.log", std::ios::app);
            assert(trace.is_open());
            trace << line.str();
        };
        traceQualification("enter", -1, -1);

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
        const auto isAnchor = [](StrSpan elem) -> bool {
            return elem.len >= 7
                && equalSpans(StrSpan(elem.ptr, 7), StrSpan("(Anchor", 7));
        };

        // THIRD, independent qualification pass
        // (D-267) — runs REGARDLESS of the two
        // mutually exclusive routes below (it neither enables nor
        // suppresses them): each qualifying premise slot installs a
        // marker-style variant whose key is every other premise, including
        // the anchor context, and whose VALUE is the slot verbatim (no marker
        // token, polarity kept), flagged isMarker + ordis2Demand. Retaining
        // the anchor preserves the normalized equality classes that bind an
        // actual rule's anchor slots to its non-anchor premises. When the key
        // matches, the firing site's demand branch back-substitutes the match
        // into the value — the GROUND missing premise — and stages a demand
        // record for the post-fixpoint drain.
        {
            RT_SCOPE_HERE("ADM_PASS_ORDIS2");
            constexpr int32_t kO2KeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(keyN <= kO2KeyCap
                && "ordis2-demand pass: key size exceeds cap");
            for (int32_t index = 0; index < keyN; ++index) {
                if (!admissionPolicy.ordis2DemandSlotQualifies(key, keyN, index,
                        integrationJustified)) continue;
                int binary[kO2KeyCap];
                for (int32_t i = 0; i < keyN; ++i) binary[i] = 0;
                StrSpan subkey[kO2KeyCap];
                int32_t subCount = 0;
                for (int32_t i = 0; i < keyN; ++i) {
                    if (i == index) continue;
                    binary[i] = 1;
                    subkey[subCount++] = key[i];
                }
                // The subset condition binds >= 4 args through non-anchor
                // others, so a qualifying slot always has a subkey.
                assert(subCount >= 1
                    && "ordis2-demand pass: qualifying slot with empty subkey");
                installAdmissionMarkerVariants(key,
                    static_cast<std::size_t>(keyN),
                    static_cast<std::size_t>(index), StrSpan(),
                    binary, subkey, subCount, joinRules, pool, nameMap,
                    ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                    /*ordisOnly=*/false, /*ordis2Demand=*/true, op, encMemo,
                    integrationJustified ? RuleJustification::integration
                                         : RuleJustification::none);
            }
        }

        // The goal near-miss pass (D-574):
        // on a root goal's flat integration rule only, each qualifying
        // premise slot installs a demand-kind variant shaped like the
        // ordis2 pass's — key every other premise, anchor included, value
        // the slot verbatim — stamped `goalDemand`. Its firing reports the
        // ground missing premise to the goal-driven rule search, never to the
        // OR-demand map. Independent of every other pass.
        if (goalNearMiss) {
            RT_SCOPE_HERE("ADM_PASS_GOAL_NEAR_MISS");
            constexpr int32_t kNMKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(keyN <= kNMKeyCap
                && "goal near-miss pass: key size exceeds cap");
            for (int32_t index = 0; index < keyN; ++index) {
                if (!admissionPolicy.goalNearMissSlotQualifies(key, keyN, index)) continue;
                int binary[kNMKeyCap];
                StrSpan subkey[kNMKeyCap];
                int32_t subCount = 0;
                for (int32_t i = 0; i < keyN; ++i) {
                    binary[i] = (i == index) ? 0 : 1;
                    if (i != index) subkey[subCount++] = key[i];
                }
                assert(subCount >= 1
                    && "goal near-miss pass: qualifying slot with empty subkey");
                installAdmissionMarkerVariants(key,
                    static_cast<std::size_t>(keyN),
                    static_cast<std::size_t>(index), StrSpan(),
                    binary, subkey, subCount, joinRules, pool, nameMap,
                    ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                    /*ordisOnly=*/false, /*ordis2Demand=*/true, op, encMemo,
                    RuleJustification::goalDemand);
            }
        }

        // The goal-shot pass (D-892): on
        // a root goal's flat integration rule only, each shot premise (a
        // compound operator whose only open argument is its uniquely
        // definable output, `goalShotSlotQualifies`) installs a goal-demand
        // marker variant: the marked premise is the shot with `marker` at its
        // output, the key every premise that names no shot premise's output,
        // the anchor included, with at least
        // `kGoalDemandMinPresentPremises` non-anchor premises. Its firing
        // shoots the open premise as a marked integration goal at the
        // firing scope, and the deferred-preparation drain starts the
        // goal-driven rule search for the rules that conclude it
        // (`IntegrationProcessor::serveGoalNearMiss`). Independent of every other
        // pass.
        if (goalNearMiss) {
            RT_SCOPE_HERE("ADM_PASS_GOAL_SHOT");
            constexpr int32_t kShotKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(keyN <= kShotKeyCap
                && "goal-shot pass: key size exceeds cap");
            int32_t shotIndex[kShotKeyCap];
            StrSpan shotOutput[kShotKeyCap];
            int32_t shotN = 0;
            for (int32_t index = 0; index < keyN; ++index) {
                if (!admissionPolicy.goalShotSlotQualifies(key, keyN, index)) continue;
                const ce::CoreExpressionConfig* cfg =
                    definitions.coreConfig(extractExpressionSpan(key[index]));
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
                int binary[kShotKeyCap];
                StrSpan subkey[kShotKeyCap];
                int32_t subCount = 0;
                int32_t present = 0;
                for (int32_t i = 0; i < keyN; ++i) {
                    const bool kept = i != shotIndex[s] && !namesShotOutput(key[i]);
                    binary[i] = kept ? 1 : 0;
                    if (!kept) continue;
                    subkey[subCount++] = key[i];
                    if (!isAnchor(key[i])) ++present;
                }
                if (present < ExecutionParameters::kGoalDemandMinPresentPremises) continue;
                installAdmissionMarkerVariants(key,
                    static_cast<std::size_t>(keyN),
                    static_cast<std::size_t>(shotIndex[s]), shotOutput[s],
                    binary, subkey, subCount, joinRules, pool, nameMap,
                    ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                    /*ordisOnly=*/false, /*ordis2Demand=*/false, op, encMemo,
                    RuleJustification::goalDemand);
            }
        }

        // FOURTH, independent qualification pass
        // (D-288) — like the ordis2 pass above,
        // it neither enables nor suppresses the two mutually exclusive
        // routes below: each qualifying (premise, input slot) pair installs
        // an UNTAGGED marker variant whose marked argument is the premise's
        // input-slot candidate and whose subkey is every other premise,
        // anchor included. When the subkey matches live facts, the marker
        // branch stages the INSTANTIATED key — the exact marker form under
        // which a witness-minting disintegration probes (and parks in
        // rejectedMap): the demanded witness registers instead of parking,
        // and revisitRejected2 wakes an already-parked product. Untagged,
        // so isAdmitted reads it (unlike the ordisOnly route's or-cohort
        // evidence); consumers probe through the ancestor-inclusive twin
        // because a fired key lands at deeperOf(subkey constituents) while
        // the disintegration may deposit in a descendant (ordis-branch)
        // scope.
        {
            RT_SCOPE_HERE("ADM_PASS_INPUT_SLOT");
            constexpr int32_t kISKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(keyN <= kISKeyCap
                && "input-slot demand pass: key size exceeds cap");
            for (int32_t index = 0; index < keyN; ++index) {
                if (isAnchor(key[index])) continue;
                if (key[index].len > 0 && key[index].ptr[0] == '!') continue;
                const ce::CoreExpressionConfig* elemCfg =
                    definitions.coreConfig(extractExpressionSpan(key[index]));
                if (elemCfg == nullptr) continue;
                StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                const int32_t elemArgsN = getArgsSpans(key[index], elemArgs,
                    ExecutionParameters::MAX_ARITY);
                const int32_t inputN =
                    static_cast<int32_t>(elemCfg->inputIndices.size());
                for (int32_t ip = 0; ip < inputN; ++ip) {
                    if (!admissionPolicy.inputSlotDemandSlotQualifies(key, keyN, index, ip,
                            value)) {
                        continue;
                    }
                    const int idx = elemCfg->inputIndices[ip];
                    assert(idx >= 0 && idx < elemArgsN
                        && "input-slot demand pass: qualified slot out of range");
                    const StrSpan cand = elemArgs[idx];
                    int binary[kISKeyCap];
                    for (int32_t i = 0; i < keyN; ++i) binary[i] = 0;
                    StrSpan subkey[kISKeyCap];
                    int32_t subCount = 0;
                    for (int32_t i = 0; i < keyN; ++i) {
                        if (i == index) continue;
                        binary[i] = 1;
                        subkey[subCount++] = key[i];
                    }
                    assert(subCount >= 1
                        && "input-slot demand pass: qualifying slot with empty subkey");
                    installAdmissionMarkerVariants(key,
                        static_cast<std::size_t>(keyN),
                        static_cast<std::size_t>(index), cand,
                        binary, subkey, subCount, joinRules, pool, nameMap,
                        ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                        /*ordisOnly=*/false, /*ordis2Demand=*/false, op, encMemo);
                }
            }
        }

        // FIFTH, independent qualification pass
        // (D-370) — the theorem-relation route:
        // a RECEIVED THEOREM whose other premises are all compound relations
        // installs an UNTAGGED marker variant for each qualifying input
        // slot of its one operator premise, exactly like the fourth pass
        // (marked argument = the input-slot candidate, subkey = every other
        // premise, anchor included; instantiated by the marker branch when
        // the subkey matches live facts, drained into the algebra
        // admissionMap, read through the ancestor-inclusive probe). The
        // predicate replaces the D-288 head-input condition and premise
        // floor with the structural description of the rule plus the
        // bound-argument floor; a pair the fourth pass already installed
        // installs the same variant again, which the index dedups.
        {
            RT_SCOPE_HERE("ADM_PASS_THEOREM_RELATION");
            constexpr int32_t kTRKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(keyN <= kTRKeyCap
                && "theorem-relation demand pass: key size exceeds cap");
            for (int32_t index = 0; index < keyN; ++index) {
                if (isAnchor(key[index])) continue;
                if (key[index].len > 0 && key[index].ptr[0] == '!') continue;
                const ce::CoreExpressionConfig* elemCfg =
                    definitions.coreConfig(extractExpressionSpan(key[index]));
                if (elemCfg == nullptr) continue;
                StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                const int32_t elemArgsN = getArgsSpans(key[index], elemArgs,
                    ExecutionParameters::MAX_ARITY);
                const int32_t inputN =
                    static_cast<int32_t>(elemCfg->inputIndices.size());
                for (int32_t ip = 0; ip < inputN; ++ip) {
                    // A pair the fourth pass installed is not installed
                    // twice.
                    if (admissionPolicy.inputSlotDemandSlotQualifies(key, keyN, index, ip,
                            value)) {
                        continue;
                    }
                    if (!admissionPolicy.theoremRelationDemandSlotQualifies(key, keyN, index,
                            ip, integrationJustified)) {
                        continue;
                    }
                    const int idx = elemCfg->inputIndices[ip];
                    assert(idx >= 0 && idx < elemArgsN
                        && "theorem-relation demand pass: qualified slot out of range");
                    const StrSpan cand = elemArgs[idx];
                    int binary[kTRKeyCap];
                    for (int32_t i = 0; i < keyN; ++i) binary[i] = 0;
                    StrSpan subkey[kTRKeyCap];
                    int32_t subCount = 0;
                    for (int32_t i = 0; i < keyN; ++i) {
                        if (i == index) continue;
                        binary[i] = 1;
                        subkey[subCount++] = key[i];
                    }
                    assert(subCount >= 1
                        && "theorem-relation demand pass: qualifying slot with empty subkey");
                    installAdmissionMarkerVariants(key,
                        static_cast<std::size_t>(keyN),
                        static_cast<std::size_t>(index), cand,
                        binary, subkey, subCount, joinRules, pool, nameMap,
                        ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                        /*ordisOnly=*/false, /*ordis2Demand=*/false, op, encMemo);
                }
            }
        }

        // The regular gate's verdict, read by the two mutually exclusive
        // routes below.
        const bool regularQualified =
            admissionPolicy.implicationIsQualified(key, keyN, value, minNumOperatorsKey);

        // Two mutually exclusive qualification routes: the regular
        // (A)/(B)/(C) gates retain their existing eligibility criteria; a
        // rule failing all three may still install ordisOnly-tagged marker
        // keys through the ordis candidate loop below — or-cohort opening
        // demand evidence, invisible to general Pass-B admission.
        traceQualification(regularQualified ? "regular" : "not-regular", -1, -1);
        if (!regularQualified && !admissionPolicy.ordisRouteQualifies(key, keyN, value)) {
            return;
        }

        const std::size_t n = static_cast<std::size_t>(keyN);

        if (!regularQualified) {
            RT_SCOPE_HERE("ADM_PASS_ORDIS");
            // Ordis-only route: candidates are variables at config INPUT
            // slots of a premise, gated by (1) presence at a config input
            // slot of the HEAD (the maintainer-adopted extra filter), (2)
            // confinement — the candidate appears in no other key element
            // (the head is allowed), (3) concreteness — every other argument
            // of the marked premise appears in some subkey element, so a
            // fired key is fully instantiated. The subkey is every other
            // premise, including the anchor context (confinement already
            // guarantees none of them mentions the candidate). Deterministic
            // order: premise index ascending, config input-slot order.
            constexpr int32_t kKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(n <= static_cast<std::size_t>(kKeyCap)
                && "makeNormalizedKeysForAdmission ordis: key size exceeds cap");

            const ce::CoreExpressionConfig* headCfg =
                definitions.coreConfig(extractExpressionSpan(value));
            assert(headCfg
                && "ordis route: head operator core must be compiled");
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgsN = getArgsSpans(value, headArgs,
                                                   ExecutionParameters::MAX_ARITY);

            for (std::size_t index = 0; index < n; ++index) {
                const StrSpan elem = key[index];
                if (isAnchor(elem)) continue;
                const ce::CoreExpressionConfig* cfg =
                    definitions.coreConfig(extractExpressionSpan(elem));
                assert(cfg && "ordis route: premise operator core must be compiled");
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argsN = getArgsSpans(elem, args,
                                                   ExecutionParameters::MAX_ARITY);

                for (const int inIdx : cfg->inputIndices) {
                    if (inIdx < 0 || inIdx >= argsN) continue;
                    const StrSpan cand = args[inIdx];

                    // (1) Candidate at a config input slot of the head.
                    bool atHeadInput = false;
                    for (const int hIdx : headCfg->inputIndices) {
                        if (hIdx >= 0 && hIdx < headArgsN
                            && equalSpans(headArgs[hIdx], cand)) {
                            atHeadInput = true;
                            break;
                        }
                    }
                    if (!atHeadInput) continue;

                    // (2) Confinement: cand in no other key element.
                    bool confined = true;
                    for (std::size_t i = 0; i < n && confined; ++i) {
                        if (i == index) continue;
                        StrSpan iArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t iArgsN = getArgsSpans(key[i], iArgs,
                            ExecutionParameters::MAX_ARITY);
                        for (int32_t a = 0; a < iArgsN; ++a) {
                            if (equalSpans(iArgs[a], cand)) {
                                confined = false;
                                break;
                            }
                        }
                    }
                    if (!confined) continue;

                    // Subkey = every other premise, including the anchor.
                    int binary[kKeyCap];
                    for (int32_t i = 0; i < static_cast<int32_t>(n); ++i)
                        binary[i] = 0;
                    StrSpan subkey[kKeyCap];
                    int32_t subCount = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (i == index) continue;
                        binary[i] = 1;
                        subkey[subCount++] = key[i];
                    }

                    // (3) Concreteness: every other argument of the marked
                    // premise appears among some subkey element's args (a
                    // repeated candidate arg fails — it cannot be bound).
                    bool concrete = true;
                    for (int32_t a = 0; a < argsN && concrete; ++a) {
                        if (a == inIdx) continue;
                        const StrSpan other = args[a];
                        if (equalSpans(other, cand)) {
                            concrete = false;
                            break;
                        }
                        bool bound = false;
                        for (int32_t s = 0; s < subCount && !bound; ++s) {
                            StrSpan sArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t sArgsN = getArgsSpans(subkey[s],
                                sArgs, ExecutionParameters::MAX_ARITY);
                            for (int32_t sa = 0; sa < sArgsN; ++sa) {
                                if (equalSpans(sArgs[sa], other)) {
                                    bound = true;
                                    break;
                                }
                            }
                        }
                        if (!bound) concrete = false;
                    }
                    if (!concrete) continue;

                    installAdmissionMarkerVariants(key, n, index, cand,
                        binary, subkey, subCount, joinRules, pool, nameMap,
                        ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                        /*ordisOnly=*/true, /*ordis2Demand=*/false, op, encMemo);
                }
            }
            return;
        }

        RT_SCOPE_HERE("ADM_PASS_REGULAR");
        for (std::size_t index = 0; index < n; ++index) {
            // The anchor is permanent context for every derivative rule; it
            // is never itself the missing premise.
            if (isAnchor(key[index])) continue;
            const ce::CoreExpressionConfig* cfg =
                definitions.coreConfig(extractExpressionSpan(key[index]));
            // A premise without a configuration is an unnamed predicate of a
            // supplied row (D-643). Like every numbered compact it has no slot
            // of its own, its parts carry the types (I-267), so it is no
            // missing-premise candidate, as a configured numbered compact is
            // not.
            if (cfg == nullptr) {
                const LogicalEntity* unnamed =
                    definitions.compiledEntity(extractExpressionSpan(key[index]));
                assert(unnamed != nullptr && unnamed->category != "atomic"
                    && "regular pass: a premise without a configuration is an unnamed compact");
                traceQualification("no-output", static_cast<int32_t>(index), -1);
                continue;
            }
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(key[index], args,
                                               ExecutionParameters::MAX_ARITY);

            // Single output arg (0 or 1) — a StrSpan slice of key[index].
            constexpr int32_t kKeyCap =
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
            assert(n <= static_cast<std::size_t>(kKeyCap)
                && "makeNormalizedKeysForAdmission: key size exceeds cap");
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
                traceQualification("no-output", static_cast<int32_t>(index), -1);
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
                StrSpan iArgs[ExecutionParameters::MAX_ARITY];
                const int32_t iArgsN = getArgsSpans(key[i], iArgs,
                                                    ExecutionParameters::MAX_ARITY);
                bool containsOutput = false;
                for (int32_t a = 0; a < iArgsN; ++a) {
                    if (equalSpans(iArgs[a], outputArg)) { containsOutput = true; break; }
                }
                if (isAnchor(key[i])) {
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

            // Classic eligibility remains based on the existing (A)/(B)
            // qualification and non-output premise count. Anchor retention
            // changes only the installed derivative key.
            // (C) qualification (hasUPrefix + localUCriterion) admits keys
            // into this loop but does NOT enable the classic per-element
            // gates. Those keys must go through the local-u path below.
            // (D) qualification accepts exactly the slots that meet the
            // operator-relation gate: a missing in3 whose output alone is
            // unspecified and appears in the head. (E) accepts exactly the
            // missing compound operator of a four-operator rule
            // (D-569).
            const bool baselineQualified = admissionPolicy.baselineClassicQualifies(key, keyN, value, minNumOperatorsKey);
            const bool acceptedByClassic = baselineQualified && (
                (validCount == static_cast<int>(n) - 1) ||
                (validCount == parameters.minLenLongKey - 1));
            const bool acceptedByLocalU = gl::AdmissionPolicy::hasUPrefixInKey(key, keyN) &&
                admissionPolicy.elementMatchesLocalUCriterion(index, key, keyN, value);
            const bool acceptedByOperatorRelation = admissionPolicy.operatorRelationSlotQualifies(
                key, keyN, static_cast<int32_t>(index), value, minNumOperatorsKey);
            const bool acceptedByCompoundOperator = admissionPolicy.compoundOperatorSlotQualifies(
                key, keyN, static_cast<int32_t>(index), value);
            bool accept = acceptedByClassic || acceptedByLocalU || acceptedByOperatorRelation
                || acceptedByCompoundOperator;

            // Narrowing guard applies ONLY to the local u_-impl path.
            // Classic, operator-relation and compound-operator behavior is
            // not narrowed.
            if (accept && !acceptedByClassic && !acceptedByOperatorRelation
                && !acceptedByCompoundOperator &&
                admissionPolicy.outputMatchesHeadOutputSlot(outputArg, value)) {
                accept = false;
            }

            traceQualification(accept ? "install-marker" : "reject-marker", static_cast<int32_t>(index),
                validCount, acceptedByClassic, acceptedByLocalU, admissionPolicy.outputMatchesHeadOutputSlot(outputArg, value));
            if (!accept) continue;
            // Gate C: a request whose derivative key types a value nothing
            // else in the request names is filed once per typed value; it is
            // not installed (D-747).
            if (gl::AdmissionPolicy::holdsDanglingTyping(subkey, subCount, key[index])) {
                traceQualification("refuse-dangling-typing", static_cast<int32_t>(index), validCount);
                continue;
            }

            installAdmissionMarkerVariants(key, n, index, outputArg,
                binary, subkey, subCount, joinRules, pool, nameMap,
                ruleInterner, originalImpl, ownerVid, owner, ruleOwner,
                /*ordisOnly=*/false, /*ordis2Demand=*/false, op, encMemo);
        }
    }
} // namespace gl
