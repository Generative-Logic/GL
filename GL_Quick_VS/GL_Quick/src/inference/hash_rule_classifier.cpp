/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "hash_rule_classifier.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
namespace gl {
namespace {

/// @brief Zero-allocation parsed view of one query leaf in OR-shape detection.
struct ParsedQueryLeaf {
    StrSpan headPrefix;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    uint64_t shapeHash = 0;
    int32_t arity = 0;
    bool negated = false;
    bool hasBrackets = false;
    bool exactFlat = false;
};

/// @brief Parse a flat expression leaf into polarity, bracket prefix, arguments, and shape digest.
///
/// @details Splits @p text lexically at the first `'['` after an optional `'!'`
/// (matching `matchParsedLeaf`) and computes `CompiledDefinitionRegistry::orLeafShapeHash`
/// without heap allocation.
/// @param text Leaf span (lifetime owned by caller).
/// @param out Destination parsed leaf view.
/// @return None.
void parseCandidateLeaf(StrSpan text, ParsedQueryLeaf& out) {
    out.negated = (text.len > 0 && text.ptr[0] == '!');
    const StrSpan body = out.negated
        ? StrSpan(text.ptr + 1, text.len - 1) : text;
    int32_t lb = -1;
    for (int32_t i = 0; i < body.len; ++i) {
        if (body.ptr[i] == '[') {
            lb = i;
            break;
        }
    }
    if (lb < 0) {
        out.hasBrackets = false;
        out.headPrefix = body;
        out.arity = 0;
        out.exactFlat = false;
    } else {
        out.hasBrackets = true;
        out.headPrefix = StrSpan(body.ptr, lb);
        out.arity = getArgsSpans(body, out.args, ExecutionParameters::MAX_ARITY);
        bool flat = (body.len >= lb + 3 && body.ptr[body.len - 2] == ']'
            && body.ptr[body.len - 1] == ')');
        for (int32_t i = lb + 1; i < body.len - 2 && flat; ++i) {
            if (body.ptr[i] == ']') flat = false;
        }
        out.exactFlat = flat;
    }
    out.shapeHash = CompiledDefinitionRegistry::orLeafShapeHash(
        out.negated, out.hasBrackets, out.arity, out.headPrefix);
}

} // namespace

/// @brief Bind compiled definitions used to classify rule shapes.
/// @details The registry outlives this reader; construction performs no analysis.
/// @param definitions Read-only compiled definitions and configurations.
/// @return Constructed rule classifier.
HashRuleClassifier::HashRuleClassifier(const CompiledDefinitionRegistry& definitions) : definitions(definitions) {}

/// @brief Whether a rule install has the or-INTRO shape — a single
        ///        premise that is one flattened leaf of its or-category head.
        ///
        /// @details
        /// The install-time detector behind the rule data's
        /// `disintegrationAllowed` derivation
        /// (D-241). An or-intro rule —
        /// `(>[bound](D_k)(or…))`, emitted per flattened leaf by
        /// `disintegrateExprCore2`'s implication branch
        /// (D-237) — states a disjunction as a FACT from
        /// one true disjunct; its fired head is consumed flat (the
        /// description's membership-intro clause, the K rules), so it must
        /// never re-disintegrate into `_ordis_` branch scopes. Detection is
        /// by shape, not emission provenance, so a status-3 mail-recovered
        /// intro rule re-marks at its receiver-side reinstall exactly like a
        /// local install: exactly one premise; the head a positive compact
        /// whose compiled entity has category `or`; the premise byte-equal to
        /// one leaf of the head instance, where the leaves come from the same
        /// signature-to-instance substitution recursion the emission uses
        /// (recursing into or-category elements only, I-166 flattening).
        ///
        /// A compiled-map miss on the head is a defined negative (atomic or
        /// uncompiled head — not an or-intro), mirroring the emission site's
        /// probe contract.
        ///
        /// @param keyRun   The ordered implication-chain premises.
        /// @param keyN     Number of premises; only `keyN == 1` can match.
        /// @param headSpan The head (implication consequent).
        /// @return Whether the install is or-intro-shaped.
        /// @invariant Heap-free: compiled-map read-out probes plus scratch-
        ///            arena string builds under a per-call `ScratchScope`
        ///            (Rule 28).
        /// @see `disintegrateExprCore2` — the intro emission;
        ///      `addToHashMemory` — the sole production caller;
        ///      `LmvBlobView::disintegrationAllowed` — the derived flag.
bool HashRuleClassifier::isOrIntroInstall(const StrSpan* keyRun,
                                              int32_t keyN,
                                              StrSpan headSpan) {
        if (keyN != 1) return false;
        if (headSpan.len < 1 || headSpan.ptr[0] != '(') return false;
        const StaticCompiledOrEntry* orEntry =
            definitions.staticImage().compiledOr(extractExpressionUniversalSpan(headSpan));
        if (orEntry == nullptr) return false;

        StrSpan instArgs[ExecutionParameters::MAX_ARITY];
        const int32_t instN = getArgsSpans(headSpan, instArgs, ExecutionParameters::MAX_ARITY);
        assert(orEntry->arity == instN
            && "isOrIntroInstall: instance arity differs from compiled or");
        (void)instN;

        ParsedQueryLeaf prem;
        parseCandidateLeaf(keyRun[0], prem);

        ScratchArena* sArena = nullptr;
        StrReplacement pairs[ExecutionParameters::MAX_ARITY];
        int32_t pairN = 0;

        for (const StaticCompiledOrLeaf& leaf : orEntry->leaves) {
            if (leaf.simpleAtom && prem.exactFlat) {
                if (leaf.shapeHash != prem.shapeHash || leaf.negated != prem.negated
                    || !prem.hasBrackets || leaf.arity != prem.arity) {
                    continue;
                }
                if (!equalSpans(leaf.headPrefix, prem.headPrefix)) continue;
                bool argsMatch = true;
                for (int32_t a = 0; a < leaf.arity && argsMatch; ++a) {
                    const int32_t slot = leaf.sigSlot[a];
                    const StrSpan expected = slot >= 0
                        ? instArgs[slot]
                        : leaf.argTexts[a];
                    argsMatch = equalSpans(expected, prem.args[a]);
                }
                if (argsMatch) return true;
            } else {
                if (sArena == nullptr) {
                    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                        ? static_cast<unsigned>(gl::WorkerContext::coreId())
                        : scratchArenas().slotCount() - 1;
                    sArena = &scratchArenas().forSlot(slot);
                    for (int32_t a = 0; a < orEntry->arity; ++a) {
                        pairs[pairN].key = orEntry->sigArgs[a];
                        pairs[pairN].value = instArgs[a];
                        ++pairN;
                    }
                }
                ScratchScope leafScope(*sArena);
                const ScratchString subst =
                    replaceKeysScratch(*sArena, leaf.rawText, pairs, pairN);
                if (equalSpans(StrSpan(subst), keyRun[0])) return true;
            }
        }
        return false;
    }

/// @brief Scratch-arena twin of `flattenRegistryOrLeaves` — flatten
        /// a compiled or-category entity under an arbitrary instance, leaves
        /// as spans on the caller's arena.
        ///
        /// @details
        /// The heap-free form for the statified paths (Rule 28): the same
        /// signature-to-instance substitution walk (recursing into
        /// or-category elements only, I-166), each substituted element built
        /// with `replaceKeysScratch` on @p sArena. Passing the entity's own
        /// signature as @p instance yields the registry-term leaves (the
        /// heap twin's output); passing an instantiated cohort signature
        /// yields instance-term leaves. Output spans alias @p sArena (and,
        /// for substitution-free elements, the entity's element strings) —
        /// valid until the caller's enclosing scope rewinds.
        ///
        /// @param orLe     The or-category compiled entity to flatten.
        /// @param instance The root instance (`(name[args])` form) whose
        ///        args substitute the entity's signature args.
        /// @param out      Caller span array receiving the ordered leaves.
        /// @param cap      Capacity of @p out; overflow asserts before a
        ///        write (Rule 19).
        /// @param sArena   The caller's per-slot string-scratch arena.
        /// @return The number of leaves written (at least two, asserted).
        /// @invariant Byte-identical leaf sequence to the heap twin under
        ///            the identity instance (twin-tested).
        /// @see `flattenRegistryOrLeaves` — the heap twin (barrier seams);
        ///      `isSubsetExclusionInstall`, `consumeOrLeavesCohort` — the
        ///      statified consumers.
int32_t HashRuleClassifier::flattenRegistryOrLeavesScratch(
        const StaticLogicalEntity& orLe, StrSpan instance,
        StrSpan* out, int32_t cap, ScratchArena& sArena) {

        assert(orLe.category == EntityCategory::Or
            && "flattenRegistryOrLeavesScratch: entity must be or-category");
        struct Frame {
            const StaticLogicalEntity* node;
            StrReplacement pairs[ExecutionParameters::MAX_ARITY];
            int32_t pairN;
            int32_t elemIdx;
        };
        const unsigned slot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : genScratchArenas().slotCount() - 1;
        ScratchArena& frameArena = (&sArena == &genScratchArenas().forSlot(slot))
            ? scratchArenas().forSlot(slot)
            : genScratchArenas().forSlot(slot);
        ScratchScope frameScope(frameArena);
        Frame* frames = allocScratchArray<Frame>(
            frameArena, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
        int32_t outN = 0;
        int32_t sp = -1;

        const auto pushNode = [&](const StaticLogicalEntity& node, StrSpan inst) {
            assert(sp + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "flattenRegistryOrLeavesScratch: or nesting exceeds cap");
            ++sp;
            Frame& f = frames[sp];
            f.node = &node;
            StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
            const int32_t sigN = getArgsSpans(node.signature, sigArgs,
                                              ExecutionParameters::MAX_ARITY);
            StrSpan instArgs[ExecutionParameters::MAX_ARITY];
            const int32_t instN = getArgsSpans(inst, instArgs,
                                               ExecutionParameters::MAX_ARITY);
            assert(sigN == instN
                && "flattenRegistryOrLeavesScratch: instance arity differs from compiled or");
            f.pairN = 0;
            for (int32_t a = 0; a < sigN; ++a) {
                f.pairs[f.pairN].key = sigArgs[a];
                f.pairs[f.pairN].value = instArgs[a];
                ++f.pairN;
            }
            f.elemIdx = 0;
        };

        pushNode(orLe, instance);
        while (sp >= 0) {
            Frame& f = frames[sp];
            const int32_t elemN = f.node->elements.size();
            bool descended = false;
            while (f.elemIdx < elemN) {
                const ScratchString subst = replaceKeysScratch(
                    sArena, f.node->elements[f.elemIdx++], f.pairs, f.pairN);
                const StrSpan substSpan(subst);
                const StaticLogicalEntity* childLe =
                    (substSpan.len >= 1 && substSpan.ptr[0] == '(')
                    ? definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(substSpan))
                    : nullptr;
                if (childLe != nullptr && childLe->category == EntityCategory::Or) {
                    pushNode(*childLe, substSpan);
                    descended = true;
                    break;
                }
                assert(outN < cap
                    && "flattenRegistryOrLeavesScratch: leaf count exceeds cap");
                out[outN++] = substSpan;
            }
            if (!descended) --sp;
        }
        assert(outN >= 2
            && "flattenRegistryOrLeavesScratch: or entity flattens to fewer than two leaves");
        return outN;
    }

/// @brief Whether a rule install has the SUBSET-EXCLUSION shape —
        ///        j negated disjuncts implying the or of the rest of a
        ///        registered parent or (j = 1..k−2).
        ///
        /// @details
        /// The install-time detector behind the rule data's
        /// `subsetExclusion` (I-184). A
        /// subset-exclusion rule — `!D_i1 & .. & !D_ij -> or(D_rest)` with
        /// a genuine reduced (k−j)-ary or-compact head, emitted at flat or
        /// consumption — must fire PARK-FIRST: its head never carries the
        /// route-(b) open signal. Detection is by shape, not emission
        /// provenance (the D-241 discipline `isOrIntroInstall` set), so a
        /// status-3 mail-recovered rule re-marks at its receiver-side
        /// reinstall.
        ///
        /// Shape: 1..k−2 premises; the head a compact whose compiled
        /// entity has category `or`; and — the registry-parent requirement
        /// that keeps proved `!X -> or(..)`-shaped theorems untagged — some
        /// registered or's FLATTENED leaf list (same flattened-cohort
        /// discipline as the emission, I-166) embeds the head's
        /// instance-substituted leaves as an order-preserving subsequence
        /// while its remaining elements match the premises' negations
        /// (double-negation cancelling, I-175) as a multiset, under a
        /// consistent INJECTIVE signature-token-to-instance-arg binding.
        ///
        /// Premise ORDER is deliberately ignored: the mail-compact
        /// round-trip stores only the first-seen body and dedups whole
        /// name-sorted permutation families (I-52), so a reinstalled
        /// rule's premises may arrive permuted relative to emission order —
        /// an order-sensitive probe would silently untag exactly the
        /// mail-recovered rules the D-241 re-detection exists for.
        ///
        /// Known accepted edge: a DEGENERATE instance (repeated concrete
        /// args) violates binding injectivity and misses its parent — the
        /// rule stays untagged; its fired degenerate head is safe to
        /// flat-consume (D-270).
        ///
        /// @param keyRun   The implication-chain premises (any order).
        /// @param keyN     Number of premises; 1..kMaxReducedOrLeaves−2.
        /// @param headSpan The head (implication consequent).
        /// @return Whether the install is subset-exclusion-shaped.
        /// @invariant Heap-free: queries `StaticDefinitionImage::compiledOr` and
        ///            `StaticDefinitionImage::forEachCompiledOrWithShape` plus
        ///            scratch-arena builds under per-call `ScratchScope`s
        ///            (Rule 28); the embed walk is capped by
        ///            `kSubsetExclusionEmbedCap` (Rule 19 tripwire).
        /// @see `consumeOrLeavesCohort` — the emission;
        ///      `addToHashMemory` — the sole production caller;
        ///      `StaticDefinitionImage::compiledOr`,
        ///      `StaticDefinitionImage::forEachCompiledOrWithShape` — the registry lookup index;
        ///      `LmvBlobView::subsetExclusion` — the derived flag.
bool HashRuleClassifier::isSubsetExclusionInstall(const StrSpan* keyRun,
                                                      int32_t keyN,
                                                      StrSpan headSpan) {
        if (keyN < 1
            || keyN > ExecutionParameters::kMaxReducedOrLeaves - 2) {
            return false;
        }
        if (headSpan.len < 1 || headSpan.ptr[0] != '(') return false;
        const StaticCompiledOrEntry* redOr =
            definitions.staticImage().compiledOr(extractExpressionUniversalSpan(headSpan));
        if (redOr == nullptr) return false;

        const int32_t leafN = redOr->leafCount;
        const int32_t parentN = leafN + keyN;
        if (parentN > ExecutionParameters::kMaxReducedOrLeaves) return false;

        const unsigned slot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : scratchArenas().slotCount() - 1;
        ScratchArena& sArena = scratchArenas().forSlot(slot);
        ScratchScope scope(sArena);

        uint64_t queryShapeSum = 0;

        // The excluded-disjunct candidates: negate each premise with
        // double-negation cancellation (I-175). Premise ORDER is ignored (I-52).
        ParsedQueryLeaf dLeaves[ExecutionParameters::kMaxReducedOrLeaves];
        for (int32_t p = 0; p < keyN; ++p) {
            const StrSpan dSpan = DefinitionExpansion::negateScratch(sArena, keyRun[p]);
            parseCandidateLeaf(dSpan, dLeaves[p]);
            queryShapeSum += dLeaves[p].shapeHash;
        }

        // The head's leaves in INSTANCE terms, pre-flattened from redOr->leaves.
        StrSpan instArgs[ExecutionParameters::MAX_ARITY];
        const int32_t instN = getArgsSpans(headSpan, instArgs, ExecutionParameters::MAX_ARITY);
        assert(redOr->arity == instN
            && "isSubsetExclusionInstall: instance arity differs from compiled or");
        (void)instN;

        StrReplacement rootPairs[ExecutionParameters::MAX_ARITY];
        int32_t rootPairN = 0;
        bool rootPairsReady = false;

        ParsedQueryLeaf headLeaves[ExecutionParameters::kMaxReducedOrLeaves];
        for (int32_t i = 0; i < leafN; ++i) {
            const StaticCompiledOrLeaf& leaf = redOr->leaves[i];
            if (leaf.simpleAtom) {
                ParsedQueryLeaf& hl = headLeaves[i];
                hl.negated = leaf.negated;
                hl.hasBrackets = leaf.hasBrackets;
                hl.headPrefix = leaf.headPrefix;
                hl.arity = leaf.arity;
                hl.shapeHash = leaf.shapeHash;
                for (int32_t a = 0; a < leaf.arity; ++a) {
                    const int32_t s = leaf.sigSlot[a];
                    hl.args[a] = s >= 0
                        ? instArgs[s]
                        : leaf.argTexts[a];
                }
            } else {
                if (!rootPairsReady) {
                    for (int32_t a = 0; a < redOr->arity; ++a) {
                        rootPairs[rootPairN].key = redOr->sigArgs[a];
                        rootPairs[rootPairN].value = instArgs[a];
                        ++rootPairN;
                    }
                    rootPairsReady = true;
                }
                const ScratchString subst =
                    replaceKeysScratch(sArena, leaf.rawText, rootPairs, rootPairN);
                parseCandidateLeaf(StrSpan(subst), headLeaves[i]);
            }
            queryShapeSum += headLeaves[i].shapeHash;
        }

        // Injective signature-token-to-instance-arg binding (D-270).
        StrSpan boundArg[ExecutionParameters::MAX_ARITY + 1];
        bool boundSet[ExecutionParameters::MAX_ARITY + 1] = {};
        int32_t dfsSteps = 0;

        const auto matchParsedLeaf = [&](const StaticCompiledOrLeaf& regLeaf,
                                         const ParsedQueryLeaf& candLeaf,
                                         int32_t* undo, int32_t& undoN) -> bool {
            if (regLeaf.shapeHash != candLeaf.shapeHash) return false;
            if (regLeaf.negated != candLeaf.negated
                || regLeaf.hasBrackets != candLeaf.hasBrackets
                || regLeaf.arity != candLeaf.arity) {
                return false;
            }
            if (!equalSpans(regLeaf.headPrefix, candLeaf.headPrefix)) return false;
            if (!regLeaf.hasBrackets) return true;
            for (int32_t a = 0; a < regLeaf.arity; ++a) {
                const int32_t idx = regLeaf.sigTokIdx[a];
                const StrSpan cArg = candLeaf.args[a];
                if (idx == 0) {
                    if (!equalSpans(regLeaf.argTexts[a], cArg))
                        return false;
                    continue;
                }
                if (boundSet[idx]) {
                    if (!equalSpans(boundArg[idx], cArg)) return false;
                    continue;
                }
                bool argTaken = false;
                for (int32_t s = 1;
                     s <= ExecutionParameters::MAX_ARITY && !argTaken; ++s) {
                    argTaken = boundSet[s] && equalSpans(boundArg[s], cArg);
                }
                if (argTaken) return false;
                boundSet[idx] = true;
                boundArg[idx] = cArg;
                undo[undoN++] = idx;
            }
            return true;
        };

        struct EmbedFrame {
            int32_t hi;
            uint32_t usedMask;
            int32_t nextP;
            int32_t undo[ExecutionParameters::MAX_ARITY];
            int32_t undoN;
        };
        const auto embed = [&](const StaticCompiledOrLeaf* pl,
                               int32_t plN) -> bool {
            assert(plN <= ExecutionParameters::kMaxReducedOrLeaves
                && "isSubsetExclusionInstall: parent leaf count exceeds kMaxReducedOrLeaves");
            ++dfsSteps;
            assert(dfsSteps <= ExecutionParameters::kSubsetExclusionEmbedCap
                && "isSubsetExclusionInstall: embed search exceeds the Rule-19 cap");
            if (plN == 0) return true;
            EmbedFrame frames[ExecutionParameters::kMaxReducedOrLeaves];
            int32_t sp = 0;
            frames[0].hi = 0;
            frames[0].usedMask = 0u;
            frames[0].nextP = -1;
            frames[0].undoN = 0;
            while (sp >= 0) {
                EmbedFrame& f = frames[sp];
                bool descended = false;
                if (f.nextP < 0) {
                    f.nextP = 0;
                    if (f.hi < leafN) {
                        f.undoN = 0;
                        if (matchParsedLeaf(pl[sp], headLeaves[f.hi], f.undo, f.undoN)) {
                            ++dfsSteps;
                            assert(dfsSteps <= ExecutionParameters::kSubsetExclusionEmbedCap
                                && "isSubsetExclusionInstall: embed search exceeds the Rule-19 cap");
                            if (sp + 1 == plN) return true;
                            ++sp;
                            frames[sp].hi = f.hi + 1;
                            frames[sp].usedMask = f.usedMask;
                            frames[sp].nextP = -1;
                            frames[sp].undoN = 0;
                            descended = true;
                        } else {
                            for (int32_t u = 0; u < f.undoN; ++u) boundSet[f.undo[u]] = false;
                            f.undoN = 0;
                        }
                    }
                }
                if (descended) continue;
                while (f.nextP < keyN) {
                    const int32_t p = f.nextP++;
                    if (f.usedMask & (1u << p)) continue;
                    f.undoN = 0;
                    if (matchParsedLeaf(pl[sp], dLeaves[p], f.undo, f.undoN)) {
                        ++dfsSteps;
                        assert(dfsSteps <= ExecutionParameters::kSubsetExclusionEmbedCap
                            && "isSubsetExclusionInstall: embed search exceeds the Rule-19 cap");
                        if (sp + 1 == plN) return true;
                        ++sp;
                        frames[sp].hi = f.hi;
                        frames[sp].usedMask = f.usedMask | (1u << p);
                        frames[sp].nextP = -1;
                        frames[sp].undoN = 0;
                        descended = true;
                        break;
                    }
                    for (int32_t u = 0; u < f.undoN; ++u) boundSet[f.undo[u]] = false;
                    f.undoN = 0;
                }
                if (!descended) {
                    --sp;
                    if (sp >= 0) {
                        for (int32_t u = 0; u < frames[sp].undoN; ++u) boundSet[frames[sp].undo[u]] = false;
                        frames[sp].undoN = 0;
                    }
                }
            }
            return false;
        };

        // Multiset-indexed shape lookup: visits only pre-flattened compiled OR
        // entries whose (leafCount, leafShapeSum) match (parentN, queryShapeSum)
        // (D-935).
        bool found = false;
        definitions.staticImage().forEachCompiledOrWithShape(parentN, queryShapeSum,
            [&](const StaticCompiledOrEntry& parent) -> bool {
                for (int32_t s = 0; s <= ExecutionParameters::MAX_ARITY; ++s)
                    boundSet[s] = false;
                dfsSteps = 0;
                if (embed(parent.leaves.ptr, parent.leafCount)) {
                    found = true;
                    return true;
                }
                return false;
            });
        return found;
    }
}
