/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "proof_reconstructor.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../infra/join_mode.hpp"
namespace gl {

namespace {

/// @brief Return the current thread's general scratch arena slot for export reads.
/// @details Uses `WorkerContext::coreId()` when running on a worker thread and
/// the last reserved slot otherwise, matching `Memory::reloadFromImage`.
/// @return Reference to the slot's `ScratchArena`.
inline ScratchArena& exportScratchArena() {
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    return genScratchArenas().forSlot(slot);
}

/// @brief Read one interned origin string safely whether or not prefix-packed.
/// @details Uses `ValueInterner::copyView` into @p scratch when @p oi is
/// prefix-packed (avoiding the prefix-packed `decodeView` assertion) and
/// zero-copy `ValueInterner::decodeView` otherwise.
/// @param oi      Owning read-only origin interner.
/// @param id      Positive interned identifier.
/// @param scratch Caller-owned scratch arena (used only when prefix-packed).
/// @return Span valid until @p scratch rewinds (when packed) or while @p oi stays unmutated.
inline StrSpan readOriginSpan(const ValueInterner& oi, int32_t id, ScratchArena& scratch) {
    return oi.prefixPacked() ? oi.copyView(id, scratch) : oi.decodeView(id);
}

/// @brief Unpack one packed origin key into expression and validity spans safely under prefix packing.
/// @details Dispatches to `decodeOriginKeyCopy` when @p oi is prefix-packed and
/// `decodeOriginKeyView` otherwise.
/// @param pk      Packed `(exprId, valId)` origin key.
/// @param oi      Owning read-only origin interner.
/// @param exprOut Receives the expression span.
/// @param valOut  Receives the validity span.
/// @param scratch Caller-owned scratch arena (used only when prefix-packed).
/// @return No value.
inline void readOriginKey(int64_t pk, const ValueInterner& oi,
                          StrSpan& exprOut, StrSpan& valOut, ScratchArena& scratch) {
    if (oi.prefixPacked()) {
        decodeOriginKeyCopy(pk, oi, exprOut, valOut, scratch);
    } else {
        decodeOriginKeyView(pk, oi, exprOut, valOut);
    }
}

}  // namespace

/// @brief Bind the proof reconstructor operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param exportTheoremUsage Borrowed TheoremUsageGraph interface or state; must outlive this component.
/// @param exportCurrentChapterTheorem Borrowed std::string interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
ProofReconstructor::ProofReconstructor(SimpleMapStore& simpleMapStore, TheoremUsageGraph& exportTheoremUsage, std::string& exportCurrentChapterTheorem) : simpleMapStore(simpleMapStore), exportTheoremUsage(exportTheoremUsage), exportCurrentChapterTheorem(exportCurrentChapterTheorem) {}

/// @brief Probe whether a `__contradiction__` twin LB holds a record for
///        the walk's conclusion before the walk switches into it.
///
/// @details
/// Read-only reload (D-158), the conclusion lifted within the twin,
/// non-minting key probe, non-empty run. A twin that primed but never
/// converged holds no record and is not entered.
///
/// @param contraLB The `__contradiction__` twin candidate.
/// @param proved   The walk's conclusion.
/// @return true if the twin holds at least one origin record for
///         `proved`, lifted within the twin; false otherwise.
/// @invariant Non-minting (I-91).
/// @see walkBlock, ProofGraphWriter.
bool ProofReconstructor::contradictionLbHoldsRecord(Memory& contraLB,
    const ExpressionWithValidity& proved) {
    contraLB.ensureLoadedForRead(lbdeload::kDeloadDirectory);
    const ExpressionWithValidity lifted = liftToShallowestOriginAncestor(contraLB, proved);
    int64_t pk = 0;
    if (!lookupOriginKey(contraLB.originInterner, lifted.original,
                         lifted.validityName, pk)) {
        return false;
    }
    const int32_t oid = contraLB.exprOriginMap.lookup(pk);
    return oid != 0 && contraLB.exprOriginMap.runLen(oid) > 0;
}

/// @brief Read every statement one chapter walk can reach in one block and
///        settle them bottom-up.
///
/// @details
/// Discovery starts at @p conclusion and reads each reached statement's
/// recorded lines in the order they were recorded: a `hypothesis` line is part of no proof and is skipped, a `theorem` line
/// is skipped when its theorem's chapter already reaches the chapter being
/// built (D-276), and a `broadcast` or `externally provided theorem` line
/// justifies without a row. Of the conclusion only the lines recorded
/// before the first line that cites the chapter's theorem are read: that
/// line and the ones after it were recorded after the proof
/// (D-715). Every other line's dependencies become
/// statements of the walk: at their own scope where `citesAtOwnScope`
/// says so (every dependency of a `zoom in`, `induction scope` or
/// `int scope` line, and the refuted scope's citation of a scope-carrying
/// contradiction line); otherwise at the shallowest origin-bearing scope
/// (I-39), or, in the deeper-scope walk, at each origin-bearing scope
/// shallowest first (`originScopeAlternatives`).
///
/// Then the statements settle in phases, and within a phase in rounds.
/// Phase k admits the first k + 1 lines of every statement. In a phase, a
/// statement not yet settled settles in the first round in which one of
/// its admitted lines has every dependency settled in an earlier round,
/// with the first such line; the `_integration_goal` markers settle in
/// round 0. In a batch that runs the join engine so does a cited
/// `(=[x,x])`, with or without records: it holds by reflexivity, where the
/// join bound both sides of an equality premise to one name or a
/// `!(=[x,x])` met its witness (D-864,
/// D-866); its recorded lines, if any, are not read.
/// A chapter goal never settles. Each closed subproof scope locks onto its first
/// discovered closing opening's integration-goal template (skipping any later
/// `validity name` line with another template for the same scope), and any
/// `premise element` line at that scope whose template differs is excluded after
/// discovery so settling uses only the closed opening's derivation. So the
/// chapter follows every
/// statement's first recorded derivation wherever those close, and a later
/// one only where every earlier one fails; every settled statement is
/// justified by a line citing only statements settled before it, so the
/// chosen lines form an acyclic derivation, found without search.
///
/// A reached statement without records in this block has no lines and
/// never settles, so no line citing it is chosen: a line may cite a
/// statement whose history another block holds, such as a rule the block
/// inherited from an ancestor block and composed with its own
/// (`implication composition`). The conclusion without records is
/// `walkBlock`'s to resolve; a degraded chapter that reaches a statement
/// without records asserts (`emitDegraded`).
///
/// @param mb           The block whose history is read.
/// @param conclusion   The walk's conclusion, already at the scope it is
///                     read at.
/// @param deeperScopes Whether dependencies may be cited at deeper
///                     origin-bearing scopes.
/// @param settle       Receives the statements; empty on entry.
/// @return No value.
/// @invariant A settled statement other than a marker settled with one of
///            its own recorded lines in this block.
/// @see emitSettled, emitDegraded, walkBlock.
void ProofReconstructor::settleChapter(Memory& mb, const ExpressionWithValidity& conclusion,
                                       bool deeperScopes, ChapterSettle& settle) {
    assert(settle.statements.empty() && "settleChapter: the settle starts empty");
    // Post-prove READ reload (D-158): the walk reads this LB's origin history
    // through its cold string tables; a pressure-drained LB — discharged ones
    // included — comes back here. Defined no-op when resident. This is the
    // sanctioned export-side entry of the reload touch-point list.
    mb.ensureLoadedForRead(lbdeload::kDeloadDirectory);

    ScratchArena& scratch = exportScratchArena();
    std::unordered_map<int64_t, int32_t> idByPk;
    std::vector<int64_t> statementPks;
    const auto internPk = [&](int64_t pk) -> int32_t {
        const auto existing = idByPk.find(pk);
        if (existing != idByPk.end()) return existing->second;
        ScratchScope frame(scratch);
        StrSpan exprSpan;
        StrSpan valSpan;
        readOriginKey(pk, mb.originInterner, exprSpan, valSpan, scratch);
        ExpressionWithValidity key(
            std::string(exprSpan.ptr, static_cast<std::size_t>(exprSpan.len)),
            std::string(valSpan.ptr, static_cast<std::size_t>(valSpan.len)));
        const int32_t newId = static_cast<int32_t>(settle.statements.size());
        idByPk.emplace(pk, newId);
        statementPks.push_back(pk);
        settle.ids.emplace(key, newId);
        WalkStatement statement;
        statement.key = std::move(key);
        settle.statements.push_back(std::move(statement));
        return newId;
    };
    const int32_t mainValId = mb.originInterner.lookup(StrSpan("main", 4));
    const int32_t chapterTheoremExprId = exportCurrentChapterTheorem.empty()
        ? 0 : mb.originInterner.lookup(exportCurrentChapterTheorem);
    std::unordered_set<int64_t> chapterGoalPks;
    chapterGoalPks.reserve(g_chapterGoals.size() * 2 + 1);
    for (const ExpressionWithValidity& goal : g_chapterGoals) {
        int64_t gpk = 0;
        if (lookupOriginKey(mb.originInterner, goal.original, goal.validityName, gpk)) {
            chapterGoalPks.insert(gpk);
        }
    }
    // Cross-chapter admissibility (D-276): a `theorem` line cites its
    // statement as a proven theorem U, a foundation inside this chapter, so
    // nothing inside the chapter sees a cycle routed through U's own chapter.
    // The line is admissible only if U does not already reach the chapter's
    // theorem T in the committed usage graph (U == T included). An empty
    // exportCurrentChapterTheorem disables the check (findEnds and direct
    // unit-test callers).
    std::unordered_set<std::string> reaching;
    bool reachingRead = false;
    std::string tmpTheorem;
    // A theorem published after the chapter's theorem was no rule when the
    // prover proved it: a line citing one is a later re-derivation, and a
    // chapter cites only theorems published before its own
    // (D-769). Without a publication
    // position for the chapter's theorem (a debug probe, a direct caller, a
    // unit test without an order) the reachability check stands alone.
    const auto admissible = [&](StrSpan theoremSpan) {
        if (exportCurrentChapterTheorem.empty()) return true;
        if (!reachingRead) {
            const std::set<std::string> rawReaching =
                exportTheoremUsage.theoremsReaching(exportCurrentChapterTheorem);
            reaching.insert(rawReaching.begin(), rawReaching.end());
            reachingRead = true;
        }
        tmpTheorem.assign(theoremSpan.ptr, static_cast<std::size_t>(theoremSpan.len));
        if (reaching.count(tmpTheorem) != 0) return false;
        if (!exportTheoremUsage.hasPublication(exportCurrentChapterTheorem)) return true;
        return exportTheoremUsage.publishedBefore(tmpTheorem, exportCurrentChapterTheorem);
    };

    // The conclusion's own lines end where its theorem comes back
    // (D-715). A proved theorem returns to its block as a
    // rule and derives the conclusion once more: that line cites the chapter's
    // theorem, and it and every line after it were recorded after the proof.
    // Such a line may rest on theorems proved later, which may rest on this
    // one, so the conclusion's discovery stops at the first of them. A
    // conclusion left without a line does not settle, and `walkBlock` takes
    // the reductio of its contradiction block (D-51). With no chapter theorem
    // and no chapter goal (findEnds, direct callers) every line is read.
    const auto citesChapterTheoremPk = [&](const std::vector<int64_t>& dependencies) {
        for (const int64_t depPk : dependencies) {
            if (!chapterGoalPks.empty() && chapterGoalPks.count(depPk) != 0) return true;
            if (chapterTheoremExprId != 0
                && static_cast<int32_t>(static_cast<uint64_t>(depPk) >> 32) == chapterTheoremExprId) {
                return true;
            }
        }
        return false;
    };

    // Per-walk caches for scope prefix parsing and shallowest-origin lifting.
    struct ScopeLiftInfo {
        std::vector<int32_t> ancestorValIds;
        std::vector<int32_t> ancestorLens;
        std::size_t orBarrierIdx = 0;
        std::vector<std::size_t> contradictionIdxs;
    };
    std::unordered_map<int32_t, ScopeLiftInfo> scopeCache;
    std::unordered_map<int64_t, int64_t> liftCache;
    std::vector<StrSpan> tmpAncSpans;
    std::vector<char> peekScratch;
    std::vector<char> recorded;
    std::vector<int64_t> depPks;
    std::vector<int64_t> altPks;

    const auto getScopeInfo = [&](int32_t valId) -> const ScopeLiftInfo& {
        auto it = scopeCache.find(valId);
        if (it != scopeCache.end()) return it->second;
        ScopeLiftInfo info;
        ScratchScope frame(scratch);
        const StrSpan valSpan = readOriginSpan(mb.originInterner, valId, scratch);
        parseScopeLiftSpans(valSpan, tmpAncSpans, info.orBarrierIdx, info.contradictionIdxs);
        info.ancestorValIds.reserve(tmpAncSpans.size());
        info.ancestorLens.reserve(tmpAncSpans.size());
        for (const StrSpan& ancSpan : tmpAncSpans) {
            info.ancestorValIds.push_back(mb.originInterner.lookup(ancSpan));
            info.ancestorLens.push_back(ancSpan.len);
        }
        return scopeCache.emplace(valId, std::move(info)).first->second;
    };

    const auto hasZoomInAt = [&](int64_t pk) -> bool {
        const int32_t exactId = mb.exprOriginMap.lookup(pk);
        if (exactId == 0) return false;
        const int32_t exactRl = mb.exprOriginMap.runLen(exactId);
        for (int32_t r = 0; r < exactRl; ++r) {
            int32_t rLen = 0;
            const char* rBytes = mb.exprOriginMap.peekRecordBytes(exactId, r, rLen, peekScratch);
            assert(rBytes != nullptr && rLen >= 5 && "settleChapter: truncated origin record");
            if (static_cast<OriginTag>(static_cast<uint8_t>(rBytes[0])) == OriginTag::zoomIn) {
                return true;
            }
        }
        return false;
    };

    const auto hasOriginAtPk = [&](int64_t pk) -> bool {
        const int32_t oid = mb.exprOriginMap.lookup(pk);
        return oid != 0 && mb.exprOriginMap.runLen(oid) > 0;
    };

    const auto liftPk = [&](int64_t pk) -> int64_t {
        const auto cached = liftCache.find(pk);
        if (cached != liftCache.end()) return cached->second;
        const int32_t exprId = static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32);
        const int32_t valId = static_cast<int32_t>(pk & 0xFFFFFFFFLL);
        if (valId == mainValId && mainValId != 0) {
            liftCache.emplace(pk, pk);
            return pk;
        }
        if (hasZoomInAt(pk)) {
            liftCache.emplace(pk, pk);
            return pk;
        }
        const ScopeLiftInfo& info = getScopeInfo(valId);
        const std::size_t ancN = info.ancestorValIds.size();
        recorded.assign(ancN, 0);
        for (std::size_t a = 0; a < ancN; ++a) {
            const int32_t ancValId = info.ancestorValIds[a];
            if (ancValId == 0) continue;
            if (hasOriginAtPk(packOriginKey(exprId, ancValId))) {
                recorded[a] = 1;
            }
        }
        std::size_t minLift = info.orBarrierIdx;
        for (std::size_t c = info.contradictionIdxs.size(); c-- > 0;) {
            const std::size_t scopeIdx = info.contradictionIdxs[c];
            bool holds = false;
            for (std::size_t a = scopeIdx; a < ancN && !holds; ++a) {
                holds = recorded[a] != 0;
            }
            if (holds) {
                minLift = std::max(minLift, scopeIdx);
                break;
            }
        }
        int64_t result = pk;
        for (std::size_t a = minLift; a < ancN; ++a) {
            if (recorded[a]) {
                result = packOriginKey(exprId, info.ancestorValIds[a]);
                break;
            }
        }
        liftCache.emplace(pk, result);
        return result;
    };

    const auto implicationLiftsAllDepsAboveProductPk = [&](int32_t prodValId,
                                                           const std::vector<int64_t>& dependencies) -> bool {
        assert(prodValId != 0
            && "implicationLiftsAllDepsAboveProductPk: product validity id must be non-zero");
        if (mainValId != 0 && prodValId == mainValId) return false;
        bool hasProductScopeDep = false;
        for (const int64_t depPk : dependencies) {
            const int32_t depValId = static_cast<int32_t>(depPk & 0xFFFFFFFFLL);
            if (depValId == prodValId) {
                hasProductScopeDep = true;
                const int64_t lifted = liftPk(depPk);
                if (static_cast<int32_t>(lifted & 0xFFFFFFFFLL) == prodValId) {
                    return false;
                }
            }
        }
        return hasProductScopeDep;
    };

    const auto originScopeAlternativesPk = [&](int64_t pk, std::vector<int64_t>& out) {
        out.clear();
        const int64_t first = liftPk(pk);
        out.push_back(first);
        const int32_t exprId = static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32);
        const int32_t valId = static_cast<int32_t>(pk & 0xFFFFFFFFLL);
        const int32_t firstValId = static_cast<int32_t>(first & 0xFFFFFFFFLL);
        if (firstValId == valId) return;
        const ScopeLiftInfo& info = getScopeInfo(valId);
        int32_t shallowestLen = -1;
        for (std::size_t a = 0; a < info.ancestorValIds.size(); ++a) {
            if (info.ancestorValIds[a] == firstValId) {
                shallowestLen = info.ancestorLens[a];
                break;
            }
        }
        assert(shallowestLen >= 0
            && "originScopeAlternativesPk: lifted scope must belong to ancestor chain");
        for (std::size_t a = 1; a < info.ancestorValIds.size(); ++a) {
            const int32_t ancValId = info.ancestorValIds[a];
            if (ancValId == 0) continue;
            if (info.ancestorLens[a] <= shallowestLen) {
                continue;
            }
            const int64_t ancPk = packOriginKey(exprId, ancValId);
            if (hasOriginAtPk(ancPk)) {
                out.push_back(ancPk);
            }
        }
    };

    std::unordered_map<std::string, std::string> closedSubproofTemplate;
    {
        int64_t conclusionPk = 0;
        const bool interned = lookupOriginKey(
            mb.originInterner, conclusion.original, conclusion.validityName, conclusionPk);
        if (interned) {
            internPk(conclusionPk);
        } else {
            // Uninterned conclusion (e.g. missing origin): keep index 0 in settle.
            const int32_t newId = static_cast<int32_t>(settle.statements.size());
            statementPks.push_back(0);
            settle.ids.emplace(conclusion, newId);
            WalkStatement statement;
            statement.key = conclusion;
            settle.statements.push_back(std::move(statement));
        }
    }
    static const std::string kGoalSuffix = "_integration_goal";
    // Discovery, breadth first: the vector grows while it is read.
    for (std::size_t i = 0; i < settle.statements.size(); ++i) {
        ScratchScope iterScope(scratch);
        const int64_t pk = statementPks[i];
        StrSpan keyOrigSpan;
        StrSpan keyValSpan;
        int32_t keyValId = 0;
        if (pk != 0) {
            readOriginKey(pk, mb.originInterner, keyOrigSpan, keyValSpan, scratch);
            keyValId = static_cast<int32_t>(pk & 0xFFFFFFFFLL);
        } else {
            keyOrigSpan = StrSpan(settle.statements[i].key.original);
            keyValSpan = StrSpan(settle.statements[i].key.validityName);
        }
        settle.statements[i].goal = (pk != 0)
            ? (chapterGoalPks.count(pk) != 0)
            : (g_chapterGoals.count(settle.statements[i].key) != 0);
        // In a join batch a cited `(=[x,x])` holds by reflexivity whatever its
        // records say: no block states it (D-864), but a
        // line of it may exist (a disintegration's product, a fired head the
        // door then refused), and such a line cites what the citing statement
        // rests on.
        if (i != 0 && gl::join_mode::enabled() && isReflexiveEquality(keyOrigSpan)) {
            settle.statements[i].marker = true;
            continue;
        }
        const int32_t oid = (pk != 0) ? mb.exprOriginMap.lookup(pk) : 0;
        const int32_t runLen = (oid != 0) ? mb.exprOriginMap.runLen(oid) : 0;
        if (oid == 0 || runLen == 0) {
            // No derivation in this block's history: an `_integration_goal`
            // marker is justified without a row; any other statement has no
            // lines and never settles.
            const std::string_view origSv(keyOrigSpan.ptr, static_cast<std::size_t>(keyOrigSpan.len));
            settle.statements[i].marker =
                origSv.find(kGoalSuffix) != std::string_view::npos;
            continue;
        }
        std::vector<WalkLine> lines;
        lines.reserve(static_cast<std::size_t>(runLen));
        for (int32_t idx = 0; idx < runLen; ++idx) {
            int32_t recLen = 0;
            const char* bytes = mb.exprOriginMap.peekRecordBytes(oid, idx, recLen, peekScratch);
            assert(bytes != nullptr && recLen >= 5 && "settleChapter: truncated origin record");
            const OriginTag tag = static_cast<OriginTag>(static_cast<uint8_t>(bytes[0]));
            // `hypothesis` provenance steers proof direction but is part of
            // no proof.
            if (tag == OriginTag::hypothesis) continue;
            if (tag == OriginTag::theorem && !admissible(keyOrigSpan)) continue;
            const IdOriginBlobView view = viewIdOriginBlob(bytes, recLen);
            depPks.clear();
            depPks.reserve(static_cast<std::size_t>(view.depN));
            for (int32_t k = 0; k < view.depN; ++k) {
                depPks.push_back(idOriginDepAt(view, k));
            }
            // The conclusion reads only the lines recorded before its own
            // theorem came back (D-715).
            if (i == 0 && citesChapterTheoremPk(depPks)) break;
            WalkLine line;
            line.tag = tag;
            line.record = idx;
            // A theorem proved in a previous batch, or provided externally:
            // justified, no row.
            line.rowless = (tag == OriginTag::broadcast
                || tag == OriginTag::externallyProvidedTheorem);
            if (!line.rowless) {
                // A closed subproof is written with its opening: the premise
                // elements its scope assumed, at that scope, cited or not. Lock
                // the scope onto its first discovered closing opening before
                // interning the line's goal or companions.
                if (tag == OriginTag::validityName) {
                    assert(depPks.size() == 1
                        && "settleChapter: a validity name cites the subproof's goal");
                    ExpressionWithValidity closedGoal;
                    {
                        ScratchScope vgScope(scratch);
                        StrSpan cgExpr;
                        StrSpan cgVal;
                        readOriginKey(depPks.front(), mb.originInterner, cgExpr, cgVal, scratch);
                        closedGoal = ExpressionWithValidity(
                            std::string(cgExpr.ptr, static_cast<std::size_t>(cgExpr.len)),
                            std::string(cgVal.ptr, static_cast<std::size_t>(cgVal.len)));
                    }
                    std::string closedTemplate;
                    const std::vector<ExpressionWithValidity> premises =
                        subproofPremiseElementsCached(mb, closedGoal, &closedTemplate);
                    const auto inserted = closedSubproofTemplate.emplace(
                        closedGoal.validityName, closedTemplate);
                    if (inserted.first->second != closedTemplate) continue;
                    line.companions.reserve(premises.size());
                    for (const ExpressionWithValidity& premise : premises) {
                        int64_t premPk = 0;
                        const bool ok = lookupOriginKey(
                            mb.originInterner, premise.original, premise.validityName, premPk);
                        assert(ok && "settleChapter: companion premise is interned");
                        line.companions.push_back(internPk(premPk));
                    }
                }
                const bool pinImplicationProductScope = (tag == OriginTag::implication)
                    && implicationLiftsAllDepsAboveProductPk(keyValId, depPks);
                line.slots.reserve(depPks.size());
                for (std::size_t k = 0; k < depPks.size(); ++k) {
                    const int64_t depPk = depPks[k];
                    const int32_t depValId = static_cast<int32_t>(depPk & 0xFFFFFFFFLL);
                    std::vector<int32_t> slot;
                    if (citesAtOwnScopeTag(tag, keyOrigSpan, keyValSpan,
                                           depPks.data(), depPks.size(), k, mb.originInterner)
                        || (pinImplicationProductScope && depValId == keyValId)) {
                        slot.push_back(internPk(depPk));
                    } else if (!deeperScopes) {
                        slot.push_back(internPk(liftPk(depPk)));
                    } else {
                        originScopeAlternativesPk(depPk, altPks);
                        slot.reserve(altPks.size());
                        for (const int64_t altPk : altPks) {
                            slot.push_back(internPk(altPk));
                        }
                    }
                    line.slots.push_back(std::move(slot));
                }
            }
            lines.push_back(std::move(line));
        }
        settle.statements[i].lines = std::move(lines);
    }

    // At a closed subproof scope, exclude `premise element` lines belonging to
    // unclosed openings at the same scope name so a derivation settles only
    // from the closed opening's own template.
    if (!closedSubproofTemplate.empty()) {
        for (WalkStatement& statement : settle.statements) {
            const auto closedIt = closedSubproofTemplate.find(statement.key.validityName);
            if (closedIt == closedSubproofTemplate.end()) continue;
            std::vector<WalkLine> kept;
            kept.reserve(statement.lines.size());
            for (WalkLine& line : statement.lines) {
                if (line.tag == OriginTag::premiseElement) {
                    assert(line.slots.size() == 1 && !line.slots[0].empty()
                        && "settleChapter: a premise element cites its template");
                    const std::string& templateGoal =
                        settle.statements[line.slots[0].front()].key.original;
                    if (templateGoal != closedIt->second) continue;
                }
                kept.push_back(std::move(line));
            }
            statement.lines = std::move(kept);
        }
    }

    // Settle in phases and rounds with flattened open/filled arrays and
    // per-phase readiness buckets (exact equivalent of scanning every
    // statement per phase).
    struct SlotUse {
        int32_t statement;
        int32_t localLine;
        int32_t globalLine;
        int32_t filledIdx;
    };
    const int32_t count = static_cast<int32_t>(settle.statements.size());
    std::vector<int32_t> lineBase(static_cast<std::size_t>(count), 0);
    std::size_t totalLines = 0;
    std::size_t totalSlots = 0;
    std::size_t phases = 1;
    for (int32_t s = 0; s < count; ++s) {
        const std::vector<WalkLine>& lines = settle.statements[s].lines;
        lineBase[static_cast<std::size_t>(s)] = static_cast<int32_t>(totalLines);
        totalLines += lines.size();
        phases = std::max(phases, lines.size());
        for (const WalkLine& line : lines) {
            totalSlots += line.slots.size();
        }
    }
    std::vector<std::vector<SlotUse>> uses(static_cast<std::size_t>(count));
    std::vector<int32_t> open(totalLines, 0);
    std::vector<uint8_t> filled(totalSlots, 0);
    std::vector<std::vector<int32_t>> readyByPhase(phases);
    int32_t nextGlobalLine = 0;
    int32_t nextFilledIdx = 0;
    for (int32_t s = 0; s < count; ++s) {
        const WalkStatement& st = settle.statements[static_cast<std::size_t>(s)];
        const std::vector<WalkLine>& lines = st.lines;
        bool seeded = false;
        for (std::size_t l = 0; l < lines.size(); ++l) {
            const int32_t gLine = nextGlobalLine++;
            const std::size_t slotN = lines[l].slots.size();
            open[static_cast<std::size_t>(gLine)] = static_cast<int32_t>(slotN);
            if (!seeded && !st.marker && !st.goal && slotN == 0) {
                readyByPhase[l].push_back(s);
                seeded = true;
            }
            for (std::size_t k = 0; k < slotN; ++k) {
                const int32_t fIdx = nextFilledIdx++;
                for (const int32_t alternative : lines[l].slots[k]) {
                    uses[static_cast<std::size_t>(alternative)].push_back(SlotUse{
                        s, static_cast<int32_t>(l), gLine, fIdx });
                }
            }
        }
    }
    // A statement settles in `round` with its first line, among the first
    // `admitted`, whose slots are all filled.
    const auto settleIn = [&](int32_t s, int32_t round, std::size_t admitted) {
        WalkStatement& statement = settle.statements[static_cast<std::size_t>(s)];
        if (statement.round >= 0 || statement.goal) return false;
        const std::size_t limit = std::min(admitted, statement.lines.size());
        const int32_t base = lineBase[static_cast<std::size_t>(s)];
        for (std::size_t l = 0; l < limit; ++l) {
            if (open[static_cast<std::size_t>(base) + l] == 0) {
                statement.round = round;
                statement.chosen = static_cast<int32_t>(l);
                return true;
            }
        }
        return false;
    };
    int32_t round = 0;
    std::vector<int32_t> settled;
    for (int32_t s = 0; s < count; ++s) {
        if (settle.statements[static_cast<std::size_t>(s)].marker) {
            settle.statements[static_cast<std::size_t>(s)].round = 0;
            settled.push_back(s);
        }
    }
    std::vector<int32_t> completed;
    // No statement holds a settled round equal to `round` when a phase
    // starts, so the statements settling then cite only earlier rounds.
    for (std::size_t phase = 0; phase < phases; ++phase) {
        for (const int32_t s : readyByPhase[phase]) {
            if (settleIn(s, round, phase + 1)) settled.push_back(s);
        }
        while (!settled.empty()) {
            ++round;
            completed.clear();
            for (const int32_t a : settled) {
                for (const SlotUse& use : uses[static_cast<std::size_t>(a)]) {
                    uint8_t& slotFilled = filled[static_cast<std::size_t>(use.filledIdx)];
                    if (slotFilled != 0) continue;
                    slotFilled = 1;
                    if (--open[static_cast<std::size_t>(use.globalLine)] == 0) {
                        if (static_cast<std::size_t>(use.localLine) <= phase) {
                            completed.push_back(use.statement);
                        } else {
                            readyByPhase[static_cast<std::size_t>(use.localLine)].push_back(use.statement);
                        }
                    }
                }
            }
            settled.clear();
            for (const int32_t s : completed) {
                if (settleIn(s, round, phase + 1)) settled.push_back(s);
            }
        }
    }
}

/// @brief Write the chapter rows of a settled statement and of everything
///        its chosen line rests on.
///
/// @details
/// The statement's row cites, per slot of its chosen line, the first
/// statement settled before it; then each cited statement not yet
/// `covered` is written the same way. A marker or a rowless line writes
/// nothing.
///
/// @param settle  The settled walk.
/// @param id      Index of a settled statement.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant Every row cites only statements settled before its own.
/// @see settleChapter.
void ProofReconstructor::emitSettled(const ChapterSettle& settle, int32_t id,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    const WalkStatement& statement = settle.statements[id];
    assert(statement.round >= 0 && "emitSettled: the statement is settled");
    if (statement.marker) return;
    const WalkLine& line = statement.lines[statement.chosen];
    if (line.rowless) return;
    std::vector<int32_t> dependencies;
    dependencies.reserve(line.slots.size());
    std::vector<std::string> row;
    row.reserve(3 + line.slots.size() * 2);
    row.push_back(statement.key.original);
    row.push_back(statement.key.validityName);
    row.push_back(originTagName(line.tag));
    for (const std::vector<int32_t>& slot : line.slots) {
        int32_t pick = -1;
        for (const int32_t alternative : slot) {
            const int32_t round = settle.statements[alternative].round;
            if (round >= 0 && round < statement.round) {
                pick = alternative;
                break;
            }
        }
        assert(pick >= 0 && "emitSettled: every slot of the chosen line holds an earlier statement");
        dependencies.push_back(pick);
        row.push_back(settle.statements[pick].key.original);
        row.push_back(settle.statements[pick].key.validityName);
    }
    stack.push_back(std::move(row));
    for (const int32_t dependency : dependencies) {
        if (covered.insert(settle.statements[dependency].key).second) {
            emitSettled(settle, dependency, stack, covered);
        }
    }
    for (const int32_t companion : line.companions) {
        assert(settle.statements[companion].round >= 0
            && "emitSettled: a closed subproof's premise elements are derived");
        if (covered.insert(settle.statements[companion].key).second) {
            emitSettled(settle, companion, stack, covered);
        }
    }
}

/// @brief Write the degraded chapter of a statement the history does not
///        derive.
///
/// @details
/// The statement's first recorded line is written anyway (a `broadcast` or
/// `externally provided theorem` line writes nothing), its dependencies
/// cited as the walk cites them (`citesAtOwnScope`, else lifted), and each
/// dependency not yet `covered` follows: a settled one through its
/// derivation, any other degraded in turn. The verifier flags such a
/// chapter.
///
/// The walk's conclusion is written with the first line the walk read for
/// it (`WalkStatement::lines`): its lines end at the first one citing the
/// chapter's theorem, recorded when the theorem came back as a rule
/// (D-715), and `hypothesis` lines and inadmissible `theorem` lines are no
/// lines of it. So a line from that cut on is never written, and a
/// conclusion with no line before the cut asserts.
///
/// @param mb      The block whose history is read.
/// @param settle  The walk's settle, consulted for settled statements.
/// @param key     The statement, at the scope it is read at.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant A statement without records that is not a marker asserts; so
///            does a walk's conclusion without a line before its own
///            theorem came back.
/// @see settleChapter, emitSettled, citesAtOwnScope.
void ProofReconstructor::emitDegraded(Memory& mb, const ChapterSettle& settle,
    const ExpressionWithValidity& key,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    const auto found = settle.ids.find(key);
    assert(found != settle.ids.end() && "emitDegraded: the walk read the statement");
    if (settle.statements[found->second].round >= 0) {
        emitSettled(settle, found->second, stack, covered);
        return;
    }
    int64_t pk = 0;
    const bool interned = lookupOriginKey(mb.originInterner, key.original,
                                          key.validityName, pk);
    assert(interned && "emitDegraded: the statement holds origin records");
    const int32_t oid = mb.exprOriginMap.lookup(pk);
    assert(oid != 0 && mb.exprOriginMap.runLen(oid) > 0
        && "emitDegraded: the statement holds origin records");
    // The walk's conclusion (index 0) is written with the first line the walk
    // read for it, never with a line from its own theorem's return on (D-715).
    const WalkStatement& statement = settle.statements[found->second];
    std::size_t record = 0;
    if (found->second == 0) {
        assert(!statement.lines.empty()
            && "emitDegraded: the conclusion has no line recorded before its own theorem came back (D-715)");
        record = static_cast<std::size_t>(statement.lines.front().record);
    }
    const std::vector<IdOrigin> records = mb.exprOriginMap.recordsAt(oid);
    assert(record < records.size() && "emitDegraded: the chosen line is one of the statement's records");
    const std::pair<std::string, std::vector<ExpressionWithValidity>> front =
        decodeOrigin(records[record], mb.originInterner);
    if (front.first == "broadcast" || front.first == "externally provided theorem") return;
    // `hypothesis` provenance is internal-only and never reaches a chapter.
    assert(front.first != "hypothesis"
        && "buildStack: internal-only hypothesis origin reached chapter emission");
    std::vector<ExpressionWithValidity> dependencies;
    dependencies.reserve(front.second.size());
    std::vector<std::string> row{ key.original, key.validityName, front.first };
    const bool pinImplicationProductScope = (front.first == "implication")
        && implicationLiftsAllDepsAboveProduct(mb, key, front.second);
    for (std::size_t k = 0; k < front.second.size(); ++k) {
        const ExpressionWithValidity& dependency = front.second[k];
        const bool keepOwnScope = citesAtOwnScope(front.first, key, front.second, k)
            || (pinImplicationProductScope && dependency.validityName == key.validityName);
        dependencies.push_back(keepOwnScope ? dependency
            : liftToShallowestOriginAncestor(mb, dependency));
        row.push_back(dependencies.back().original);
        row.push_back(dependencies.back().validityName);
    }
    stack.push_back(std::move(row));
    for (const ExpressionWithValidity& dependency : dependencies) {
        if (covered.insert(dependency).second) {
            emitDegraded(mb, settle, dependency, stack, covered);
        }
    }
}

/// @brief One chapter walk in one block, with the switch into the
///        conclusion's own contradiction block.
///
/// @details
/// The conclusion is read at its shallowest origin-bearing scope and the
/// block's history settled (`settleChapter`). A settled conclusion is
/// written out. Otherwise, when a `__contradiction__` twin assumed the
/// conclusion's negation (the first one on the block's ancestor chain,
/// other than the block itself) and holds a record for it, the walk runs
/// in the twin instead: the reductio of the chapter's own conclusion
/// (D-51). Only the conclusion switches; a dependency is always justified
/// in the block of its walk. Without a twin, a conclusion without records
/// asserts and one without a derivation gets the degraded chapter.
///
/// @param memoryBlock  The block whose history justifies @p proved.
/// @param proved       The walk's conclusion.
/// @param deeperScopes Whether dependencies may be cited at deeper scopes.
/// @param stack        Receives the rows; empty on entry.
/// @param covered      Receives the statements given a row.
/// @return True when the rows are an acyclic derivation of the conclusion.
/// @see buildStack, buildChapterStack.
bool ProofReconstructor::walkBlock(Memory& memoryBlock, const ExpressionWithValidity& proved,
    bool deeperScopes,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    assert(!proved.original.empty() && "walkBlock: the conclusion is an expression");
    memoryBlock.ensureLoadedForRead(lbdeload::kDeloadDirectory);
    const ExpressionWithValidity conclusion = liftToShallowestOriginAncestor(memoryBlock, proved);
    ChapterSettle settle;
    settleChapter(memoryBlock, conclusion, deeperScopes, settle);
    // The conclusion's own row is the chapter's first; no row repeats it.
    covered.insert(conclusion);
    if (settle.statements[0].round >= 0) {
        emitSettled(settle, 0, stack, covered);
        return true;
    }

    // The reductio of the walk's own conclusion (D-51): the contradiction
    // block that assumed its negation holds the record — either polarity, a
    // negated head proved by a verbatim positive-seed block or a positive
    // head proved by a complement block (I-165).
    const std::string negated = conclusion.original[0] == '!'
        ? conclusion.original.substr(1)
        : "!" + conclusion.original;
    const std::string contraKey = "__contradiction__" + negated;
    Memory* twin = nullptr;
    for (Memory* anc = &memoryBlock; anc != nullptr && twin == nullptr; anc = anc->parentMemory) {
        twin = simpleMapStore.findChild(anc, contraKey);
    }
    if (twin != nullptr && twin != &memoryBlock && contradictionLbHoldsRecord(*twin, conclusion)) {
        const ExpressionWithValidity twinConclusion = liftToShallowestOriginAncestor(*twin, conclusion);
        ChapterSettle twinSettle;
        settleChapter(*twin, twinConclusion, deeperScopes, twinSettle);
        covered.insert(twinConclusion);
        if (twinSettle.statements[0].round >= 0) {
            emitSettled(twinSettle, 0, stack, covered);
            return true;
        }
        emitDegraded(*twin, twinSettle, twinConclusion, stack, covered);
        return false;
    }

    int64_t pk = 0;
    int32_t oid = 0;
    if (lookupOriginKey(memoryBlock.originInterner, conclusion.original,
                        conclusion.validityName, pk)) {
        oid = memoryBlock.exprOriginMap.lookup(pk);
    }
    if (oid == 0 || memoryBlock.exprOriginMap.runLen(oid) == 0) {
        std::cerr << "[buildStack] no origin for: " << conclusion.original
                  << " | validity=" << conclusion.validityName
                  << " | exprKey=" << memoryBlock.exprKey() << "\n";
        std::cerr << "[buildStack] theorem: " << exportCurrentChapterTheorem << "\n";
        std::cerr << "[buildStack] LB chain:";
        for (const Memory* p = &memoryBlock; p != nullptr; p = p->parentMemory) {
            std::cerr << " <- " << p->exprKey();
        }
        std::cerr << "\n";
        assert(false && "buildStack: no origin found");
    }
    emitDegraded(memoryBlock, settle, conclusion, stack, covered);
    return false;
}

/// @brief Emit one chapter's rows for `proved` from this block's history,
///        each dependency at its shallowest origin-bearing scope.
///
/// @details
/// The shallowest-scope walk of `walkBlock`: the block's statements are
/// settled bottom-up and the conclusion written out along the chosen lines,
/// with the switch into the conclusion's own contradiction block and the
/// degraded chapter when nothing derives it.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The expression / validity to justify; read at its
///                    shallowest origin-bearing scope.
/// @param stack       Receives the chapter rows.
/// @param covered     Receives the statements given a row, so each
///                    `(expression, scope)` appears once.
/// @return True when an acyclic derivation was emitted; false for the
///         degraded chapter.
/// @see walkBlock, buildChapterStack.
bool ProofReconstructor::buildStack(Memory& memoryBlock,
    const ExpressionWithValidity& proved,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    return walkBlock(memoryBlock, proved, /*deeperScopes=*/false, stack, covered);
}


/// @brief Order expressions by descending proof-stack size.
/// @details Sorts index/value pairs and projects the original expressions in that order; mismatched lengths retain the existing invalid-argument failure.
/// @param expressions Expressions to order.
/// @param values Corresponding proof-stack sizes.
/// @return Expressions in descending size order.
std::vector<ExpressionWithValidity> ProofReconstructor::sortByValuesDesc(const std::vector<ExpressionWithValidity>& expressions,
    const std::vector<int>& values) {

    if (expressions.size() != values.size()) {
        throw std::invalid_argument("expressions and values must have the same size");
    }

    // Create pairs of (Value, OriginalIndex)
    std::vector<std::pair<int, std::size_t>> pairs;
    pairs.reserve(expressions.size());
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        pairs.push_back(std::make_pair(values[i], i));
    }

    // Sort descending by value
    std::sort(pairs.begin(), pairs.end(),
        [](const std::pair<int, std::size_t>& a, const std::pair<int, std::size_t>& b) {
            return a.first > b.first;
        });

    // Reconstruct the sorted vector
    std::vector<ExpressionWithValidity> result;
    result.reserve(expressions.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        result.push_back(expressions[pairs[i].second]);
    }

    return result;
}
/// @brief Forget every chapter goal for a new export.
/// @details Clears the thread-local set of chapter goals at the export boundary.
/// @return No value.
void ProofReconstructor::clearChapterGoals() {
    g_chapterGoals.clear();
}

/// @brief Clear per-block reconstruction caches held by this reconstructor.
/// @details Releases every entry of the bounded multi-block
/// `subproofPremiseCache_` map so no stale block snapshot outlives an export
/// pass or test run.
/// @return No value.
void ProofReconstructor::clearCaches() {
    subproofPremiseCache_.clear();
    subproofPremiseGridEpoch_ = simpleMapStore.clearEpoch();
}

/// @brief Split a validity name into zero-copy ancestor spans and record its
///        OR-branch and contradiction barrier indices.
///
/// @details Shared scope-prefix parser for `liftToShallowestOriginAncestor`,
/// `originScopeAlternatives`, and `settleChapter`'s per-walk scope cache.
/// Always emits `"main"` at index 0; splits subsequent `_boundary_` segments
/// only when @p validity begins with `"main_boundary_"`, matching the exact
/// historical barrier rules (`orint_`, `ordis_`, and `contradiction_`, stripped
/// via `ScopeSyntax::stripSubproofPrefixView`). Returned spans alias
/// @p validity bytes and require @p validity to outlive them.
///
/// @param validity               Scope validity text to split.
/// @param ancestorsOut           Cleared and filled with prefix spans, shallowest first.
/// @param orBarrierOut           Set to the deepest OR-branch ancestor index, or `0` if none.
/// @param contradictionIdxsOut   Cleared and filled with contradiction-scope ancestor indices.
/// @return No value.
/// @see liftToShallowestOriginAncestor, originScopeAlternatives, settleChapter.
void ProofReconstructor::parseScopeLiftSpans(StrSpan validity,
                                             std::vector<StrSpan>& ancestorsOut,
                                             std::size_t& orBarrierOut,
                                             std::vector<std::size_t>& contradictionIdxsOut) {
    static constexpr char kSep[] = "_boundary_";
    static constexpr int32_t kSepLen = static_cast<int32_t>(sizeof(kSep) - 1);
    static constexpr char kOrint[] = "orint_";
    static constexpr int32_t kOrintLen = static_cast<int32_t>(sizeof(kOrint) - 1);
    static constexpr char kOrdis[] = "ordis_";
    static constexpr int32_t kOrdisLen = static_cast<int32_t>(sizeof(kOrdis) - 1);
    static constexpr int32_t kContraLen =
        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1);
    ancestorsOut.clear();
    contradictionIdxsOut.clear();
    orBarrierOut = 0;
    ancestorsOut.emplace_back("main", 4);
    const std::string_view sv(validity.ptr, static_cast<std::size_t>(validity.len));
    if (sv.size() > 4
        && sv.compare(0, 4, "main") == 0
        && sv.size() >= 4 + static_cast<std::size_t>(kSepLen)
        && sv.compare(4, static_cast<std::size_t>(kSepLen), kSep) == 0) {
        std::size_t pos = 4 + static_cast<std::size_t>(kSepLen);
        while (pos <= sv.size()) {
            const std::size_t next = sv.find(kSep, pos, static_cast<std::size_t>(kSepLen));
            if (next == std::string_view::npos) {
                ancestorsOut.emplace_back(validity.ptr, validity.len);
                break;
            }
            ancestorsOut.emplace_back(validity.ptr, static_cast<int32_t>(next));
            pos = next + static_cast<std::size_t>(kSepLen);
        }
    }
    for (std::size_t i = 1; i < ancestorsOut.size(); ++i) {
        const int32_t payloadStart = ancestorsOut[i - 1].len + kSepLen;
        if (payloadStart >= ancestorsOut[i].len) continue;
        const StrSpan bare = gl::ScopeSyntax::stripSubproofPrefixView(
            StrSpan(ancestorsOut[i].ptr + payloadStart, ancestorsOut[i].len - payloadStart));
        if ((bare.len >= kOrintLen && std::memcmp(bare.ptr, kOrint, static_cast<std::size_t>(kOrintLen)) == 0)
            || (bare.len >= kOrdisLen && std::memcmp(bare.ptr, kOrdis, static_cast<std::size_t>(kOrdisLen)) == 0)) {
            orBarrierOut = i;
        }
        if (bare.len > kContraLen
            && std::memcmp(bare.ptr, gl::ScopeSyntax::kContradictionScopePrefix,
                           static_cast<std::size_t>(kContraLen)) == 0) {
            contradictionIdxsOut.push_back(i);
        }
    }
}

/// @brief Zero-copy `OriginTag` peer of `citesAtOwnScope` for `settleChapter`.
///
/// @details Mirrors `citesAtOwnScope` identically without allocating tag or
/// dependency strings: `zoomIn`, `inductionScope`, `intScope`, `expansion`, and
/// `expansionForIntegration` keep all dependencies at their own scope;
/// `orDisintegration` and `orConvergence` keep index 0; `compilation` with one
/// dependency keeps index 0 when its validity equals @p prodVal; `contradiction` with
/// two dependencies keeps index 0 only when its validity equals
/// `<prodVal>_boundary_contradiction_<prodExpr>`.
///
/// @param tag       Origin tag of the recorded line.
/// @param prodExpr  Derived statement expression span.
/// @param prodVal   Derived statement validity span.
/// @param depPks    Packed `(exprId, valId)` dependency keys.
/// @param depCount  Number of entries in @p depPks.
/// @param index     Position in `[0, depCount)` to test.
/// @param oi        Owning read-only origin interner.
/// @return `true` iff dependency @p index stays at its recorded scope.
/// @invariant @p depPks != nullptr and @p index < @p depCount (asserted).
/// @see citesAtOwnScope, settleChapter.
bool ProofReconstructor::citesAtOwnScopeTag(OriginTag tag,
                                            StrSpan prodExpr,
                                            StrSpan prodVal,
                                            const int64_t* depPks,
                                            std::size_t depCount,
                                            std::size_t index,
                                            const ValueInterner& oi) {
    assert(depPks != nullptr && "citesAtOwnScopeTag: dependency key pointer must be non-null");
    assert(index < depCount && "citesAtOwnScopeTag: the dependency is one of the line's");
    if (tag == OriginTag::zoomIn || tag == OriginTag::inductionScope
        || tag == OriginTag::intScope || tag == OriginTag::expansion
        || tag == OriginTag::expansionForIntegration) {
        return true;
    }
    if ((tag == OriginTag::orDisintegration || tag == OriginTag::orConvergence) && index == 0) {
        return true;
    }
    if (tag == OriginTag::compilation && depCount == 1) {
        const int32_t depValId = static_cast<int32_t>(depPks[0] & 0xFFFFFFFFLL);
        ScratchArena& scratch = exportScratchArena();
        ScratchScope frame(scratch);
        const StrSpan depVal = readOriginSpan(oi, depValId, scratch);
        return depVal.len == prodVal.len
            && (prodVal.len == 0
                || std::memcmp(depVal.ptr, prodVal.ptr, static_cast<std::size_t>(prodVal.len)) == 0);
    }
    if (tag != OriginTag::contradiction || depCount != 2 || index != 0) return false;
    static constexpr char kBoundary[] = "_boundary_";
    static constexpr int32_t kBoundaryLen = static_cast<int32_t>(sizeof(kBoundary) - 1);
    static constexpr int32_t kContraLen =
        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1);
    const int32_t depValId = static_cast<int32_t>(depPks[0] & 0xFFFFFFFFLL);
    ScratchArena& scratch = exportScratchArena();
    ScratchScope frame(scratch);
    const StrSpan depVal = readOriginSpan(oi, depValId, scratch);
    const int32_t expectedLen = prodVal.len + kBoundaryLen + kContraLen + prodExpr.len;
    if (depVal.len != expectedLen) return false;
    return (prodVal.len == 0
            || std::memcmp(depVal.ptr, prodVal.ptr, static_cast<std::size_t>(prodVal.len)) == 0)
        && std::memcmp(depVal.ptr + prodVal.len, kBoundary, static_cast<std::size_t>(kBoundaryLen)) == 0
        && std::memcmp(depVal.ptr + prodVal.len + kBoundaryLen,
                       gl::ScopeSyntax::kContradictionScopePrefix,
                       static_cast<std::size_t>(kContraLen)) == 0
        && (prodExpr.len == 0
            || std::memcmp(depVal.ptr + prodVal.len + kBoundaryLen + kContraLen,
                           prodExpr.ptr, static_cast<std::size_t>(prodExpr.len)) == 0);
}

/// @brief Find the shallowest origin scope allowed by the lift barriers.
/// @details Uses the existing origin lookup. Two barriers bound the lift: an
/// OR-branch scope (`orint_` / `ordis_`), which keeps every statement inside
/// its conditional branch, and a contradiction scope, which keeps a statement
/// recorded at it or below it (its assumption and everything it derived)
/// inside the scope, so a proof by contradiction is cited as it derived its
/// contradiction. The deepest contradiction scope on the path that holds a
/// record of the statement sets that floor; a statement recorded only above
/// every contradiction scope lifts as before. The deeper of the two barriers
/// wins.
/// @param mb Logical block containing the origin records.
/// @param v Expression and initial validity.
/// @return The existing expression with its selected validity.
ExpressionWithValidity ProofReconstructor::liftToShallowestOriginAncestor(
        const Memory& mb,
        const ExpressionWithValidity& v) {
    if (v.validityName == "main") return v;
    const int32_t exprId = mb.originInterner.lookup(v.original);
    if (exprId == 0) return v;
    const int32_t valId = mb.originInterner.lookup(v.validityName);
    if (valId != 0) {
        const int64_t exactKey = packOriginKey(exprId, valId);
        const int32_t exactId = mb.exprOriginMap.lookup(exactKey);
        if (exactId != 0) {
            const int32_t exactRl = mb.exprOriginMap.runLen(exactId);
            std::vector<char> peekScratch;
            for (int32_t r = 0; r < exactRl; ++r) {
                int32_t rLen = 0;
                const char* rBytes = mb.exprOriginMap.peekRecordBytes(exactId, r, rLen, peekScratch);
                assert(rBytes != nullptr && rLen >= 5
                    && "liftToShallowestOriginAncestor: truncated origin record");
                if (static_cast<OriginTag>(static_cast<uint8_t>(rBytes[0])) == OriginTag::zoomIn) {
                    return v;
                }
            }
        }
    }
    std::vector<StrSpan> ancestors;
    ancestors.reserve(8);
    std::size_t minLift = 0;
    std::vector<std::size_t> contradictionScopes;
    parseScopeLiftSpans(StrSpan(v.validityName), ancestors, minLift, contradictionScopes);
    std::vector<char> recorded(ancestors.size(), 0);
    for (std::size_t i = 0; i < ancestors.size(); ++i) {
        const int32_t ancValId = mb.originInterner.lookup(ancestors[i]);
        if (ancValId == 0) continue;
        const int32_t oid = mb.exprOriginMap.lookup(packOriginKey(exprId, ancValId));
        recorded[i] = oid != 0 && mb.exprOriginMap.runLen(oid) > 0;
    }
    // A contradiction scope is a barrier for everything recorded in it. The
    // scope `contradiction_<P>` assumes the negation of P (its `task
    // formulation`) and derives its contradiction from that assumption; citing
    // an ancestor's copy of the assumption or of a statement the scope derived
    // would leave the proof by contradiction without its premise (D-561,
    // D-693). The deepest contradiction scope on
    // the path that holds a record of the statement, at the scope or below it,
    // is the floor; a statement recorded only above every contradiction scope
    // lifts as before.
    for (std::size_t c = contradictionScopes.size(); c-- > 0;) {
        const std::size_t scope = contradictionScopes[c];
        bool holds = false;
        for (std::size_t i = scope; i < ancestors.size() && !holds; ++i) holds = recorded[i] != 0;
        if (holds) {
            minLift = std::max(minLift, scope);
            break;
        }
    }
    for (std::size_t i = minLift; i < ancestors.size(); ++i) {
        if (recorded[i]) {
            return ExpressionWithValidity(
                v.original,
                std::string(ancestors[i].ptr, static_cast<std::size_t>(ancestors[i].len)));
        }
    }
    return v;
}

/// @brief Whether a recorded line cites one dependency at the dependency's
///        own scope instead of lifting it to its shallowest origin scope.
///
/// @details
/// A `zoom in`, `induction scope` or `int scope` line keeps the exact scope
/// of every dependency: the dependency is the same statement at another
/// scope, a goal deposited at an induction scope's root citing the goal at
/// the leaf (D-519) or a statement promoted from an int scope citing itself
/// at the scope (D-578), so lifting it would cite the row itself.
///
/// A scope-carrying contradiction line
/// (`GoalProcessor::dischargeContradictionScopes`) proves `P` at the parent
/// of the reductio scope `<parent>_boundary_contradiction_P` and cites first
/// the statement found at that scope, then its negation. The first citation
/// names the scope the row refutes, so it keeps that scope even when an
/// ancestor derives the same statement too (a contradictory parent): lifted,
/// the row would cite no scope, a layout `verifier.check_contradiction`
/// rejects.
///
/// An `or disintegration` or `or convergence` line cites the cohort's OR
/// expression at the cohort's parent scope as its first dependency (`index == 0`).
/// When that same OR expression also holds an origin record at `main` or
/// another ancestor, lifting `index == 0` above the cohort parent violates
/// `verifier.check_or_disintegration` (`branch_ns == rest[1] + "_boundary_ordis_..."`)
/// and `verifier.check_or_convergence` (`line.namespace == rest[1]`), so that
/// first citation keeps its recorded cohort-parent scope. An `expansion` or
/// `expansion for integration` line keeps the compact's recorded scope to
/// match `verifier.check_expansion` and
/// `verifier.check_expansion_for_integration` (`line.namespace == rest[1]`).
/// Every remaining citation lifts (I-39); a statement recorded inside the
/// scope keeps it through the scope's lift barrier as well (D-561, D-693).
///
/// A single-dependency `compilation` line whose dependency is recorded at
/// @p product's own scope keeps that scope because `verifier.check_compilation`
/// and the Lean renderer require `line.namespace == dep.namespace`.
///
/// @param tag          The line's origin tag.
/// @param product      The statement the line derives, at the scope its
///                     records are read at.
/// @param dependencies The line's dependencies, in recorded order.
/// @param index        Position in @p dependencies of the dependency asked
///                     about.
/// @return True when the dependency is cited at its own scope.
/// @invariant @p index is a position in @p dependencies (asserted).
/// @see settleChapter, emitDegraded, liftToShallowestOriginAncestor,
///      implicationLiftsAllDepsAboveProduct.
bool ProofReconstructor::citesAtOwnScope(const std::string& tag,
        const ExpressionWithValidity& product,
        const std::vector<ExpressionWithValidity>& dependencies,
        std::size_t index) {
    assert(index < dependencies.size() && "citesAtOwnScope: the dependency is one of the line's");
    if (tag == "zoom in" || tag == "induction scope" || tag == "int scope"
        || tag == "expansion" || tag == "expansion for integration") return true;
    if ((tag == "or disintegration" || tag == "or convergence") && index == 0) return true;
    if (tag == "compilation"
        && dependencies.size() == 1
        && dependencies[0].validityName == product.validityName) return true;
    if (tag != "contradiction" || dependencies.size() != 2 || index != 0) return false;
    return dependencies[0].validityName == product.validityName + "_boundary_"
        + ScopeSyntax::kContradictionScopePrefix + product.original;
}

/// @brief Whether lifting every `implication` dependency leaves a non-`main`
///        product deeper than every lifted constituent.
///
/// @details
/// An `implication` row satisfies `I-38` (`verifier.check_implication`:
/// `result_ns` must equal one constituent namespace `impl_ns` or `premise_nss`).
/// When the product lives at a non-`main` scope `S` and its recorded origin line
/// had at least one constituent at `S`, lifting every constituent independently
/// can move every `S`-recorded constituent to `main` if those expressions also
/// carry records at `main`. When that happens, all lifted constituents sit strictly
/// above `S` and fail `check_implication`.
///
/// @param mb           Logical block holding the origin records used to compute
///                     shallowest origin ancestors.
/// @param product      Derived statement of the `implication` line, at its scope.
/// @param dependencies Recorded dependencies of the `implication` line.
/// @return True iff @p product is not at `"main"`, at least one dependency sits at
///         @p product's scope, and every dependency at @p product's scope lifts
///         to a scope distinct from @p product's scope.
/// @invariant Read-only on @p mb; preserves all records when @p product is at `"main"`.
/// @see settleChapter, emitDegraded, citesAtOwnScope, liftToShallowestOriginAncestor.
bool ProofReconstructor::implicationLiftsAllDepsAboveProduct(const Memory& mb,
        const ExpressionWithValidity& product,
        const std::vector<ExpressionWithValidity>& dependencies) {
    if (product.validityName == "main") return false;
    bool hasProductScopeDep = false;
    for (const ExpressionWithValidity& dependency : dependencies) {
        if (dependency.validityName == product.validityName) {
            hasProductScopeDep = true;
            if (liftToShallowestOriginAncestor(mb, dependency).validityName == product.validityName) {
                return false;
            }
        }
    }
    return hasProductScopeDep;
}

/// @brief List every scope at which an expression carries origin records,
///        from the shallowest permitted ancestor down to its own scope.
///
/// @details
/// The first entry is the scope `liftToShallowestOriginAncestor` selects:
/// the shallowest of `main` and the `_boundary_` prefixes of
/// `v.validityName` whose `(expression, scope)` key holds an origin record,
/// at or below the lift barriers; `v` itself for an exact `zoom in` record or
/// an expression without records. The deeper prefixes, ending with the full
/// validity, follow in order whenever their own key holds a record. A first
/// entry equal to `v` leaves nothing deeper.
///
/// Only the deeper-scope walk of `buildChapterStack` reads the deeper
/// entries: a statement derived at main through the very implication a
/// subproof is proving can still be cited inside that subproof through its
/// own records.
///
/// @param mb Logical block holding the origin records.
/// @param v  Expression and the scope its citing record names.
/// @return The origin-bearing scopes, shallowest first; never empty.
/// @see liftToShallowestOriginAncestor, buildChapterStack.
std::vector<ExpressionWithValidity> ProofReconstructor::originScopeAlternatives(
        const Memory& mb,
        const ExpressionWithValidity& v) {
    std::vector<ExpressionWithValidity> scopes{ liftToShallowestOriginAncestor(mb, v) };
    // Continue the ancestor split below the shallowest scope. That scope is
    // at or below the lift barriers, so every deeper prefix is too.
    const std::string& s = v.validityName;
    const std::size_t shallowest = scopes.front().validityName.size();
    if (shallowest >= s.size()) return scopes;
    const int32_t exprId = mb.originInterner.lookup(v.original);
    if (exprId == 0) return scopes;
    std::vector<StrSpan> ancestors;
    std::size_t unusedOr = 0;
    std::vector<std::size_t> unusedContra;
    parseScopeLiftSpans(StrSpan(s), ancestors, unusedOr, unusedContra);
    for (std::size_t i = 1; i < ancestors.size(); ++i) {
        if (static_cast<std::size_t>(ancestors[i].len) <= shallowest) continue;
        const int32_t ancValId = mb.originInterner.lookup(ancestors[i]);
        if (ancValId == 0) continue;
        const int32_t oid = mb.exprOriginMap.lookup(packOriginKey(exprId, ancValId));
        if (oid != 0 && mb.exprOriginMap.runLen(oid) > 0) {
            scopes.emplace_back(
                v.original,
                std::string(ancestors[i].ptr, static_cast<std::size_t>(ancestors[i].len)));
        }
    }
    return scopes;
}

/// @brief List the premise elements of the subproof opening a closing record
///        cites, read from the block's history.
///
/// @details
/// Opening an implication subproof records each premise of its template as a
/// `premise element` at the subproof's scope, with the template as its
/// dependency (`ImplicationSubproofs::openImplicationSubproof`); the
/// template's conclusion is the subproof's goal. A chapter that closes the
/// subproof (`validity name`, citing that goal at the subproof's scope)
/// states the opening even when the goal is derived without the assumption:
/// the subproof's context is defined by it, and the verifier's
/// `check_validity_name` and the Lean certificate read the template from it.
/// A scope closed and opened again under fresh names keeps every opening's
/// history at the same scope name, so only the premise elements whose
/// template concludes in the cited goal belong to the closed opening. They
/// are found by a scan of the block's origin map for keys at the goal's
/// scope, in key order (the order the opening recorded them).
///
/// @param mb                Logical block whose history holds the subproof.
/// @param closedGoal        The goal the closing record cites, at the subproof's
///                          scope.
/// @param closedTemplateOut Optional output receiving the closed opening's
///                          `<template>_integration_goal` key.
/// @return The closed opening's premise elements, in recording order; never
///         empty.
/// @invariant A closed subproof assumed at least one premise element in the
///            block that records its closing, and one template of that scope
///            concludes in the closed goal; otherwise the call asserts.
/// @see settleChapter, emitSettled.
/// @brief Inspect one `exprOriginMap` key id and append it to @p premises if
///        it carries a `premiseElement` record whose template concludes in
///        @p closedGoal.
///
/// @details Shared per-key body for both the uncached scan
/// (`subproofPremiseElements`) and the scope-indexed cache
/// (`subproofPremiseElementsCached`), asserting the single-template and
/// `_integration_goal` suffix invariants identically across both paths.
/// @param mb             Logical block owning `exprOriginMap` and `originInterner`.
/// @param id             Positive key id inside `mb.exprOriginMap`.
/// @param scope          Subproof scope name matching @p closedGoal.validityName.
/// @param closedGoal     Closed subproof goal being matched against template heads.
/// @param closedTemplate Running matched `<template>_integration_goal` key; updated
///                       on the first match and asserted equal on later matches.
/// @param premises       Output vector receiving matching premise elements in key order.
/// @return No value.
/// @invariant Any `premiseElement` record has exactly one `_integration_goal`
///            dependency, and at most one template of the scope concludes in
///            @p closedGoal (asserted).
/// @see subproofPremiseElements, subproofPremiseElementsCached.
void ProofReconstructor::collectSubproofPremiseFromKeyId(
        const Memory& mb,
        int32_t id,
        const std::string& scope,
        const ExpressionWithValidity& closedGoal,
        std::string& closedTemplate,
        std::vector<ExpressionWithValidity>& premises) {
    static const std::string kGoalSuffix = "_integration_goal";
    const int64_t pk = mb.exprOriginMap.decodeKey(id);
    const int32_t runLen = mb.exprOriginMap.runLen(id);
    ScratchArena& scratch = exportScratchArena();
    std::vector<char> peekScratch;
    for (int32_t j = 0; j < runLen; ++j) {
        ScratchScope frame(scratch);
        int32_t recLen = 0;
        const char* bytes = mb.exprOriginMap.peekRecordBytes(id, j, recLen, peekScratch);
        assert(bytes != nullptr && recLen >= 1
            && "collectSubproofPremiseFromKeyId: truncated origin record");
        if (static_cast<OriginTag>(static_cast<uint8_t>(bytes[0])) != OriginTag::premiseElement) {
            continue;
        }
        const IdOriginBlobView view = viewIdOriginBlob(bytes, recLen);
        assert(view.depN == 1
            && "subproofPremiseElements: a premise element cites its template");
        StrSpan templateGoalSpan;
        StrSpan templateScopeSpan;
        readOriginKey(idOriginDepAt(view, 0), mb.originInterner,
                      templateGoalSpan, templateScopeSpan, scratch);
        assert(templateGoalSpan.len > static_cast<int32_t>(kGoalSuffix.size())
            && std::memcmp(templateGoalSpan.ptr + templateGoalSpan.len - kGoalSuffix.size(),
                           kGoalSuffix.data(), kGoalSuffix.size()) == 0
            && "subproofPremiseElements: a premise element's template is an integration goal");
        const StrSpan implication(
            templateGoalSpan.ptr,
            templateGoalSpan.len - static_cast<int32_t>(kGoalSuffix.size()));
        StrSpan head;
        ce::disintegrateImplicationSpans(implication, head,
            [](StrSpan, const StrSpan*, int32_t) {});
        if (!equalSpans(head, StrSpan(closedGoal.original))) continue;
        assert((closedTemplate.empty() || equalSpans(StrSpan(closedTemplate), templateGoalSpan))
            && "subproofPremiseElements: one template of the scope concludes in the closed goal");
        if (closedTemplate.empty()) {
            closedTemplate.assign(templateGoalSpan.ptr, static_cast<std::size_t>(templateGoalSpan.len));
        }
        StrSpan exprSpan;
        StrSpan scopeSpan;
        readOriginKey(pk, mb.originInterner, exprSpan, scopeSpan, scratch);
        premises.emplace_back(
            std::string(exprSpan.ptr, static_cast<std::size_t>(exprSpan.len)), scope);
        break;
    }
}

std::vector<ExpressionWithValidity> ProofReconstructor::subproofPremiseElements(
        const Memory& mb,
        const ExpressionWithValidity& closedGoal,
        std::string* closedTemplateOut) {
    const std::string& scope = closedGoal.validityName;
    const int32_t scopeId = mb.originInterner.lookup(scope);
    assert(scopeId != 0 && "subproofPremiseElements: the subproof scope holds history");
    std::vector<ExpressionWithValidity> premises;
    std::string closedTemplate;
    const int32_t keyCount = mb.exprOriginMap.count();
    for (int32_t id = 1; id <= keyCount; ++id) {
        const int64_t pk = mb.exprOriginMap.decodeKey(id);
        if (static_cast<int32_t>(static_cast<uint32_t>(pk & 0xFFFFFFFFLL)) != scopeId) continue;
        collectSubproofPremiseFromKeyId(mb, id, scope, closedGoal, closedTemplate, premises);
    }
    assert(!premises.empty()
        && "subproofPremiseElements: a closed subproof assumed its premise elements");
    if (closedTemplateOut != nullptr) *closedTemplateOut = closedTemplate;
    return premises;
}

/// @brief Return the closed opening's premise elements using a bounded
///        multi-block index mapping scope ids to `premiseElement` key ids.
///
/// @details Keeps up to `kMaxSubproofPremiseCacheBlocks` block snapshots keyed
/// by block pointer in `subproofPremiseCache_`, clearing the map whenever
/// `simpleMapStore.clearEpoch()` advances or when the map reaches capacity
/// before inserting a new block. Rebuilds a block's entry in one zero-copy pass
/// over `mb.exprOriginMap` whenever `deloadOrdinal`, `writeEpoch()`, key count,
/// or `originInterner.internedCount()` changes. Delegates each candidate id to
/// `collectSubproofPremiseFromKeyId` for identical semantics and assertions.
/// @param mb                Logical block whose history holds the subproof.
/// @param closedGoal        The goal the closing record cites, at the subproof's scope.
/// @param closedTemplateOut Optional output receiving the closed opening's
///                          `<template>_integration_goal` key.
/// @return The closed opening's premise elements, in recording order; never empty.
/// @invariant Matches `subproofPremiseElements` identically; asserts non-empty
///            result and valid interned scope. Single-threaded proof export only
///            (reads and updates mutable `subproofPremiseCache_`).
/// @see subproofPremiseElements, collectSubproofPremiseFromKeyId, settleChapter, clearCaches.
std::vector<ExpressionWithValidity> ProofReconstructor::subproofPremiseElementsCached(
        const Memory& mb,
        const ExpressionWithValidity& closedGoal,
        std::string* closedTemplateOut) const {
    const std::uint64_t gridEpoch = simpleMapStore.clearEpoch();
    if (subproofPremiseGridEpoch_ != gridEpoch) {
        subproofPremiseCache_.clear();
        subproofPremiseGridEpoch_ = gridEpoch;
    }
    const uint64_t epoch = mb.exprOriginMap.inner().writeEpoch();
    const int32_t keyCount = mb.exprOriginMap.count();
    const int32_t internerCount = mb.originInterner.internedCount();
    auto cacheIt = subproofPremiseCache_.find(&mb);
    if (cacheIt == subproofPremiseCache_.end()) {
        if (subproofPremiseCache_.size() >= kMaxSubproofPremiseCacheBlocks) {
            subproofPremiseCache_.clear();
        }
        cacheIt = subproofPremiseCache_.emplace(&mb, SubproofPremiseCacheEntry{}).first;
    }
    SubproofPremiseCacheEntry& entry = cacheIt->second;
    if (entry.deloadOrdinal != mb.deloadOrdinal
        || entry.writeEpoch != epoch
        || entry.originKeyCount != keyCount
        || entry.internerCount != internerCount) {
        entry.idsByScope.clear();
        std::vector<char> peekScratch;
        for (int32_t id = 1; id <= keyCount; ++id) {
            const int32_t runLen = mb.exprOriginMap.runLen(id);
            bool hasPremiseElement = false;
            for (int32_t j = 0; j < runLen; ++j) {
                int32_t recLen = 0;
                const char* bytes = mb.exprOriginMap.peekRecordBytes(id, j, recLen, peekScratch);
                assert(bytes != nullptr && recLen >= 5
                    && "subproofPremiseElementsCached: truncated origin record");
                if (static_cast<OriginTag>(static_cast<uint8_t>(bytes[0])) == OriginTag::premiseElement) {
                    hasPremiseElement = true;
                    break;
                }
            }
            if (hasPremiseElement) {
                const int64_t pk = mb.exprOriginMap.decodeKey(id);
                const int32_t keyScopeId =
                    static_cast<int32_t>(static_cast<uint32_t>(pk & 0xFFFFFFFFLL));
                entry.idsByScope[keyScopeId].push_back(id);
            }
        }
        entry.deloadOrdinal = mb.deloadOrdinal;
        entry.writeEpoch = epoch;
        entry.originKeyCount = keyCount;
        entry.internerCount = internerCount;
    }
    const std::string& scope = closedGoal.validityName;
    const int32_t scopeId = mb.originInterner.lookup(scope);
    assert(scopeId != 0 && "subproofPremiseElementsCached: the subproof scope holds history");
    const auto it = entry.idsByScope.find(scopeId);
    assert(it != entry.idsByScope.end()
        && "subproofPremiseElementsCached: a closed subproof assumed its premise elements");
    std::vector<ExpressionWithValidity> premises;
    std::string closedTemplate;
    for (int32_t id : it->second) {
        collectSubproofPremiseFromKeyId(mb, id, scope, closedGoal, closedTemplate, premises);
    }
    assert(!premises.empty()
        && "subproofPremiseElementsCached: a closed subproof assumed its premise elements");
    if (closedTemplateOut != nullptr) *closedTemplateOut = closedTemplate;
    return premises;
}

thread_local std::set<ExpressionWithValidity> ProofReconstructor::g_chapterGoals;
/// @brief Mark a chapter goal for the walk that follows.
/// @details A chapter goal is never justified inside its own chapter, so
/// no line citing it is chosen.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
void ProofReconstructor::enterChapterGoal(const ExpressionWithValidity& goal) { g_chapterGoals.insert(goal); }
/// @brief Remove the chapter goal after its walk.
/// @details The export driver removes the same marker after the top-level walk.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
void ProofReconstructor::leaveChapterGoal(const ExpressionWithValidity& goal) { g_chapterGoals.erase(goal); }

/// @brief Emit one chapter's rows for `proved`: the shallowest-scope walk,
///        and a deeper-scope walk only when that one derives nothing.
///
/// @details
/// The first walk is `buildStack`: each dependency cited at its shallowest
/// origin-bearing scope (I-39). When it derives the conclusion, its rows
/// are the chapter.
///
/// Otherwise the walk is repeated with deeper scopes: a dependency may then
/// be cited at a deeper scope that holds its own records
/// (`originScopeAlternatives`). A statement that also holds at main,
/// derived there only through the implication a subproof is proving, is
/// then cited inside the subproof, where its own record derives it. Every
/// cited row is an origin record, so nothing is invented. A derivation
/// from the retry replaces the chapter; otherwise the first walk's
/// degraded rows stay.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The chapter's head expression and validity.
/// @param stack       Receives the chapter rows; empty on entry.
/// @param covered     Receives the covered nodes of the emitted walk; empty
///                    on entry.
/// @return True when the emitted chapter is an acyclic derivation.
///
/// @invariant A chapter the first walk derives is identical to the
///            `buildStack` chapter.
/// @see buildStack, walkBlock, originScopeAlternatives.
bool ProofReconstructor::buildChapterStack(Memory& memoryBlock,
    const ExpressionWithValidity& proved,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    assert(stack.empty() && covered.empty());
    if (walkBlock(memoryBlock, proved, /*deeperScopes=*/false, stack, covered)) return true;
    std::vector<std::vector<std::string>> retryStack;
    std::set<ExpressionWithValidity> retryCovered;
    if (!walkBlock(memoryBlock, proved, /*deeperScopes=*/true, retryStack, retryCovered)) return false;
    stack.swap(retryStack);
    covered.swap(retryCovered);
    return true;
}

}
