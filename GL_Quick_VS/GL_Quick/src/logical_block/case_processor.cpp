/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../compiler/definition_expansion.hpp"
#include "case_processor.hpp"
#include "demand_built_rules.hpp"
#include "integration_processor.hpp"
#include "phase3_rule_scan_helpers.hpp"
#include "proof_history.hpp"
namespace gl {
/// @brief Bind inputs for case processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param anchorInfo Borrowed ce::AnchorInfo interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
CaseProcessor::CaseProcessor(AdmissionPolicy& admissionPolicy, const ce::AnchorInfo& anchorInfo, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, CaseLedger& caseLedger, EquivalenceQueries& equivalenceQueries, ProofHistory& proofHistory) : admissionPolicy(admissionPolicy), anchorInfo(anchorInfo), canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), definitions(definitions), parameters(parameters), caseLedger(caseLedger), equivalenceQueries(equivalenceQueries), proofHistory(proofHistory) {}

/// @brief Count statements beneath one exact parent/signature OR cohort or
///        OR-integration family.
///
/// @details Counts every statement whose scope is a branch of the cohort or a
/// case of the family, `<parent>_boundary_ordis_<signature>_(...)` or
/// `<parent>_boundary_orint_<signature>_(...)` by @p kind, or a scope nested
/// below one. Equal-looking signatures under other parents and goal-qualified
/// main families (`<goal>_subproof_orint_...`) never match the prefix. The
/// scan is read-only and uses no interner mint.
/// @param body Owning resident block.
/// @param parent Parent validity text.
/// @param signature Original OR signature.
/// @param kind `Disintegration` for an `_ordis_` cohort, `Integration` for an
///        `_orint_` family; `NotOrScope` asserts.
/// @return Statement count of the branches or cases and their nested scopes.
/// @see retireDuplicateOrCohorts; retireDuplicateOrIntegrationFamilies;
///      retireDuplicateOrSources.
int32_t CaseProcessor::orCohortStatementCount(const Memory& body,
    StrSpan parent, StrSpan signature, OrScopeKind kind) const {
    assert(kind != OrScopeKind::NotOrScope
           && "orCohortStatementCount: an OR scope kind is required");
    const StrSpan boundary = kind == OrScopeKind::Integration
        ? StrSpan("_boundary_orint_", 16) : StrSpan("_boundary_ordis_", 16);
    int32_t count = 0;
    for (int32_t i = 0; i < body.intEncodedStatements.size(); ++i) {
        const StrSpan scope = body.nameMap.decodeView(body.intEncodedStatements[i].validityId);
        const int32_t prefix = parent.len + boundary.len;
        if (scope.len <= prefix + signature.len + 1) continue;
        if (equalSpans(StrSpan(scope.ptr, parent.len), parent)
            && equalSpans(StrSpan(scope.ptr + parent.len, boundary.len), boundary)
            && equalSpans(StrSpan(scope.ptr + prefix, signature.len), signature)
            && scope.ptr[prefix + signature.len] == '_') ++count;
    }
    return count;
}

/// @brief Tally statement counts for all `_ordis_` cohorts in one pass over `intEncodedStatements`.
///
/// @details
/// Aggregates `body.intEncodedStatements` by `validityId` first (pure integer loop,
/// zero string decoding), then walks each unique scope's `NameMap::parentOf` chain
/// and credits every ancestor whose raw final boundary segment begins with `"ordis_"`
/// (excluding `<goal>_subproof_ordis_...` payloads, matching `orCohortStatementCount`
/// exactly) and whose signature is already interned in `body.lbStateInterner`.
/// The output map is keyed by `packInt32Pair(parentId, sigStateId)`.
///
/// @param body      Owning resident block.
/// @param gArena    General-tier scratch arena hosting temporary maps (caller owns frame).
/// @param outCounts Output map populated with non-zero `(parentId, sigStateId) -> count` entries.
/// @return Nothing.
/// @invariant Zero heap allocation; read-only on @p body; exact match with
///            `orCohortStatementCount(..., OrScopeKind::Disintegration)` for every interned cohort.
/// @see orCohortStatementCount, retireHeldOrCohorts.
void CaseProcessor::buildOrDisintegrationStatementCounts(const Memory& body, ScratchArena& gArena,
    ColdHashMap<PodKeyStore<int64_t>, int32_t>& outCounts) const {
    const int32_t stmtN = body.intEncodedStatements.size();
    if (stmtN == 0) return;

    const ArenaOffset mark = gArena.cursor();
    DirtyState dirty = DirtyState::Clean;
    ColdHashMap<PodKeyStore<NameId>, int32_t> vidCounts(&gArena, &dirty);
    vidCounts.resetToFresh();
    for (int32_t i = 0; i < stmtN; ++i) {
        const NameId vid = body.intEncodedStatements[i].validityId;
        const int32_t slot = vidCounts.lookup(vid);
        if (slot != 0) vidCounts.setValueAt(slot, vidCounts.valueAt(slot) + 1);
        else vidCounts.insert(vid, 1);
    }

    const int32_t vidN = vidCounts.count();
    for (int32_t r = 1; r <= vidN; ++r) {
        const NameId vid = vidCounts.keyAt(r);
        const int32_t cnt = vidCounts.valueAt(r);
        for (NameId cur = vid; cur != 0; cur = body.nameMap.parentOf(cur)) {
            if (body.nameMap.stackEmpty(cur)) continue;
            // Match orCohortStatementCount's exact "<parent>_boundary_ordis_<sig>_" prefix:
            // inspect the raw boundary component so goal-qualified "<goal>_subproof_ordis_..."
            // segments are excluded identically.
            const StrSpan rawBack = body.nameMap.decodeSubView(body.nameMap.stackBack(cur));
            if (rawBack.len <= 8 || !equalSpans(StrSpan(rawBack.ptr, 6), StrSpan("ordis_", 6))) {
                continue;
            }
            int32_t sep = -1;
            for (int32_t i = 6; i + 1 < rawBack.len; ++i) {
                if (rawBack.ptr[i] == '_' && rawBack.ptr[i + 1] == '(') {
                    sep = i;
                    break;
                }
            }
            if (sep < 0) continue;
            const StrSpan sigSpan(rawBack.ptr + 6, sep - 6);
            const int32_t sigId = body.lbStateInterner.lookup(sigSpan);
            if (sigId == 0) continue;
            const NameId parentId = body.nameMap.parentOf(cur);
            assert(parentId != 0
                && "buildOrDisintegrationStatementCounts: _ordis_ scope has a parent");
            const int64_t key = packInt32Pair(parentId, sigId);
            const int32_t slot = outCounts.lookup(key);
            if (slot != 0) outCounts.setValueAt(slot, outCounts.valueAt(slot) + cnt);
            else outCounts.insert(key, cnt);
        }
    }
    vidCounts.release();
    gArena.popTo(mark);
}

/// @brief Capture the transient input-version stamp for `retireHeldOrCohorts`.
///
/// @details Reads every container write epoch (including `intToBeProved` and
/// `closedOrGoalLevels`), equivalence-class version, and scalar flag
/// (including `goalPending`) consumed by `retireHeldOrCohorts`,
/// `commonOrCaseAt`, and `orDisjunctTrueAt`.
///
/// @param body Owning resident block.
/// @return Populated `Memory::RetireHeldOrStamp` with `valid == true`.
/// @invariant Pure read; zero heap allocation.
/// @see retireHeldOrCohorts, Memory::RetireHeldOrStamp.
Memory::RetireHeldOrStamp CaseProcessor::captureRetireHeldOrStamp(const Memory& body) const {
    return Memory::RetireHeldOrStamp{
        true,
        parameters.skip_eq_classes,
        body.goalPending,
        body.orLiveBranches.writeEpoch(),
        body.orDisjunctCount.writeEpoch(),
        body.orPendingBranches.inner().writeEpoch(),
        body.frozenOrBranches.writeEpoch(),
        body.orRetiredDisjuncts.inner().writeEpoch(),
        body.pendingWipeScopes.writeEpoch(),
        body.intValidityNamesToFilter.writeEpoch(),
        body.lbMemory.forcedOrCohorts.writeEpoch(),
        body.lbMemory.experimentOrCohorts.writeEpoch(),
        body.canonicalEquivalenceClassesMap.inner().writeEpoch(),
        body.intKnownStatements.inner().writeEpoch(),
        body.intWeakVariables.writeEpoch(),
        body.intToBeProved.inner().writeEpoch(),
        body.lbMemory.closedOrGoalLevels.inner().writeEpoch(),
        body.lbMemory.canonicalUses.version,
        body.twinCohortId,
    };
}

/// @brief Slow-path ancestor scan for an `_ordis_` disjunct refutation whose
///        stored known row is non-canonical under the scope's current classes.
///
/// @details
/// Called by `drainDeadOrBranches` only when the O(1) `findOrDisjunctRefutation`
/// fast path returns zero — for example, when an equivalence class gained a
/// smaller representative between staging and draining, leaving the previously
/// matched `intKnownStatements` row under the old spelling. Walks `a` upward
/// from @p startScopeId to `NameMap::MAIN_ID`; for each scope carrying a
/// non-empty canonical class bucket, canonicalizes @p disjNeg at `a` and scans
/// `intEncodedStatements` for a known row at `a` or an ancestor with the same
/// polarity, core head, and canonical form at `a`, keeping the shallowest
/// matching scope `a` (and shallowest owning row `sourceScopeId`).
///
/// @param body         Owning logical block carrying `nameMap`,
///                     `intEncodedStatements`, `intKnownStatements`, and
///                     `canonicalEquivalenceClassesMap`.
/// @param disjNeg      Negation of the `_ordis_` branch's asserted disjunct.
/// @param startScopeId Starting scope for the ancestor walk (the branch scope).
/// @return Matching `OrDisjunctRefutation` with `canonicalized == true`, or
///         zero-initialized result on miss.
/// @invariant Non-minting (`NameMap::lookup` only), zero-heap, and thread-safe
///            over per-worker scratch arenas.
/// @see OrDisjunctRefutation, findOrDisjunctRefutation, drainDeadOrBranches.
CaseProcessor::OrDisjunctRefutation CaseProcessor::findEquivalentOrDisjunctRefutation(
    Memory& body, StrSpan disjNeg, NameId startScopeId) const {
    OrDisjunctRefutation hit{};
    if (parameters.skip_eq_classes
        || disjNeg.len == 0
        || canonicalizer.isEquality(disjNeg)
        || canonicalizer.isNegatedEquality(disjNeg)) {
        return hit;
    }
    const bool negated = disjNeg.ptr[0] == '!';
    const StrSpan negHead = extractExpressionSpan(disjNeg);
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& tmpArena = scratchArenas().forSlot(slot);

    for (NameId a = startScopeId; a != 0; a = body.nameMap.parentOf(a)) {
        const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(a);
        if (bucket != 0 && body.canonicalEquivalenceClassesMap.runLen(bucket) > 0) {
            ScratchScope aScope(tmpArena);
            const StrSpan aView = body.nameMap.decodeView(a);
            const ScratchString aCopy = ScratchString::copyFrom(tmpArena, aView.ptr, aView.len);
            int32_t dummyN = 0;
            const CanonicalForm targetCf = canonicalizer.canonicalFormAtScope(
                disjNeg, StrSpan(aCopy), body, tmpArena,
                nullptr, dummyN, 0,
                /*rewriteEqualities=*/false,
                /*collectEvidence=*/false,
                /*collectLevels=*/false,
                /*rejectKnownDeposit=*/false);
            const StrSpan targetText = targetCf.changed ? targetCf.text : disjNeg;
            NameId bestExprId = 0;
            NameId bestSrcScope = 0;
            int32_t bestSrcDepth = -1;
            for (int32_t r = 0; r < body.intEncodedStatements.size(); ++r) {
                const IntEncodedExpr& row = body.intEncodedStatements[r];
                if (body.intKnownStatements.find(
                        StatementKey{ row.originalId, row.validityId }) == nullptr) {
                    continue;
                }
                const NameId s = row.validityId;
                if (s != a && !body.nameMap.isStrictAncestor(s, a)) continue;
                const int32_t sDepth = body.nameMap.ancLen(s);
                if (bestSrcScope != 0 && sDepth >= bestSrcDepth) continue;
                const StrSpan rowText = body.nameMap.decodeView(row.originalId);
                if (rowText.len == 0 || (rowText.ptr[0] == '!') != negated) continue;
                if (!equalSpans(extractExpressionSpan(rowText), negHead)) continue;
                ScratchScope rowScope(tmpArena);
                const CanonicalForm rowCf = canonicalizer.canonicalFormAtScope(
                    rowText, StrSpan(aCopy), body, tmpArena,
                    nullptr, dummyN, 0,
                    /*rewriteEqualities=*/false,
                    /*collectEvidence=*/false,
                    /*collectLevels=*/false,
                    /*rejectKnownDeposit=*/false);
                const StrSpan rowCanon = rowCf.changed ? rowCf.text : rowText;
                if (equalSpans(rowCanon, targetText)) {
                    bestExprId = row.originalId;
                    bestSrcScope = s;
                    bestSrcDepth = sDepth;
                    if (sDepth == 0) break;
                }
            }
            if (bestSrcScope != 0) {
                hit = OrDisjunctRefutation{ a, bestExprId, bestSrcScope, true };
            }
        }
        if (a == NameMap::MAIN_ID) break;
    }
    return hit;
}

/// @brief End-of-burst drain of the dead OR-branch inbox — retire every
///        `_ordis_` branch whose asserted disjunct is refuted, shrink
///        its cohort's bookkeeping, and re-check convergence at the
///        reduced disjunct count.
///
/// @details
/// `ordisMerge`'s dead-branch probe stages a branch scope's NameMap vid
/// on `Memory::pendingDeadOrBranches` when the branch's asserted
/// disjunct has its negation `known` at the branch scope or one of its
/// ancestors — a refuted assumption makes every fact the branch
/// derives ex falso, so the branch only burns runtime and memory and
/// blocks its cohort's convergence forever. This drain — running
/// under the owning worker claim at standard-processing completion, after
/// `drainDisprovedGoals` (so cohorts retired wholesale by a goal
/// disproof are gone first) and immediately BEFORE the
/// `pendingWipeScopes` drain so the branch wipes land in the same
/// call — retires each staged branch:
///
/// 1. the branch scope is queued on `pendingWipeScopes` and inserted
///    into `intValidityNamesToFilter`, so the radical subtree wipe
///    removes its statements and no future deposit revives it (a
///    filtered scope also never re-stages — the `ordisMerge` probe and
///    `refutedOrBranchAtOrAbove` both skip it — and the drain asserts that
///    a staged branch is not one its cohort already retired, I-172);
/// 2. the cohort's `orDisjunctCount` drops by the number of its dead
///    branches; ZERO survivors retires the cohort wholesale — the
///    count row leaves the container and every bookkeeping run of the
///    cohort empties in step 3 (a fully-refuted disjunction implies a
///    joint contradiction at the disjunction's scope, which the
///    parent-scope K mutual-exclusion rules and the contradiction
///    machinery surface: primed reductio discharge; the
///    vacuous-premise flag plus the global-theorem reversion for a
///    normal LB at main; and for a cohort under a deeper
///    hypothetical scope of a normal LB, nothing at the LB level —
///    the refuted disjunction only proves that scope's assumption
///    unsatisfiable, the enclosing clause is vacuously true, and the
///    LB and its theorems stay valid);
/// 3. every `orBookkeeping` row of the cohort loses the dead branches'
///    disjunct entries (a run holding only dead entries leaves the
///    container) — required for soundness: a stale dead entry would
///    let the reduced count fire a convergence no surviving branch
///    ever derived;
/// 4. convergence is re-checked: a surviving row whose run already
///    reaches the reduced count re-fires through `ordisMerge` (the
///    canonical promotion path — parent-scope emission via
///    `sameIterationInternalMail`, `or convergence` history citing the
///    surviving branches, per-branch collapse of the converged copy),
///    deposited from the row's first surviving case with that case's
///    current level row or, for a frozen case, the levels saved at its
///    freeze. A row that converged before re-fires too: convergence keeps
///    every case's level row. The first survivor has one of the two
///    rows (asserted, I-291).
///
/// A staged branch whose cohort has no `orDisjunctCount` row is a
/// defined skip: the cohort was retired wholesale by this same seam's
/// `drainDisprovedGoals` (its parent scope lies in a disproof-wiped
/// subtree, which covers the branch scope too).
///
/// Branch-subtree `exprOriginMap` history is KEPT (I-44 preserve rule):
/// earlier full-cohort convergences cite dead-branch derivations as
/// `or convergence` ingredients, and the chapter walker must still
/// resolve them.
///
/// @param memoryBlock The LB whose inbox is drained (its containers
///                    are resident — the drain runs inside the LB's
///                    own burst).
/// @invariant Deterministic: staged vids process in decoded-name
///            byte-lex order; every erase predicate and the rebuilt
///            run contents are pure functions of container content.
/// @see Memory::pendingDeadOrBranches, ordisMerge, mintOrCohortId,
///      Memory::orBookkeeping, Memory::orDisjunctCount.
void CaseProcessor::drainDeadOrBranches(Memory& body) {
    const int32_t seedN = body.pendingDeadOrBranches.count();
    if (seedN == 0) return;
    // Quiescence (D-194): the retirement eradicates state; flag the mutation
    // directly rather than relying on a count diff.
    body.mutatedThisBurst = true;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sScope(sArena);

    // Snapshot the staged vids, reset the inbox (a re-fired ordisMerge below
    // runs its probe against a fresh container), sort by decoded scope name
    // (the pendingWipeScopes drain idiom: the pod set dedups and the NameMap
    // is injective, so the sort is tie-free — I-84).
    NameId* vids = reinterpret_cast<NameId*>(gArena.resolve(
        gArena.alloc(seedN * static_cast<int32_t>(sizeof(NameId)),
                     alignof(NameId))));
    for (int32_t i = 1; i <= seedN; ++i)
        vids[i - 1] = body.pendingDeadOrBranches.decode(i);
    body.pendingDeadOrBranches.resetToFresh();
    std::sort(vids, vids + seedN, [&](NameId a, NameId b) {
        return compareSpans(body.nameMap.decodeView(a),
                            body.nameMap.decodeView(b)) < 0;
    });

    // ---- 1. per-seed: wipe queue + cohort/disjunct ledger ----
    DirtyState ledgerDirty = DirtyState::Clean;
    PagedVector<int32_t> deadCohortIds(&gArena, &ledgerDirty);   // per seed
    PagedVector<int32_t> deadDjIds(&gArena, &ledgerDirty);       // per seed
    for (int32_t si = 0; si < seedN; ++si) {
        const NameId vid = vids[si];
        StrSpan orSigV, branchBodyV;
        const OrScopeKind kind = gl::ScopeSyntax::classifyOrScopeView(body.nameMap, vid,
                                                     orSigV, branchBodyV);
        assert(kind == OrScopeKind::Disintegration
            && "pendingDeadOrBranches vid must be an _ordis_ branch scope");
        (void)kind;
        const StrSpan vName = body.nameMap.decodeView(vid);
        assert(!body.nameMap.stackEmpty(vid));
        const int32_t payloadLen = body.nameMap.decodeSubView(
            body.nameMap.stackBack(vid)).len;
        const StrSpan parentV(vName.ptr,
            vName.len - static_cast<int32_t>(NameMap::BOUNDARY_LEN)
                - payloadLen);
        const int32_t cohortId = mintOrCohortId(body.lbStateInterner,
            body.lbStateInterner.encode(parentV),
            body.lbStateInterner.encode(orSigV));
        if (body.orDisjunctCount.lookup(cohortId) == 0) continue;
        // Defined skip above: the cohort was retired wholesale by this same
        // seam's drainDisprovedGoals — its parent scope lies in a
        // disproof-wiped subtree, which covers this branch scope too.
        body.pendingWipeScopes.mint(vid);
        body.intValidityNamesToFilter.mint(vid);
        const int32_t deadDjId = body.lbStateInterner.encode(branchBodyV);
        // Each branch retires once (I-172): a staged branch is never one its
        // cohort already retired — a second retirement would drop the count
        // again and empty it while a branch still lives.
        {
            const int32_t retiredRow = body.orRetiredDisjuncts.lookup(cohortId);
            if (retiredRow != 0) {
                for (int32_t j = 0; j < body.orRetiredDisjuncts.runLen(retiredRow); ++j) {
                    assert(Codec<LbStatePairKey>::decode(
                               body.orRetiredDisjuncts.valueAt(retiredRow, j)).high != deadDjId
                        && "drainDeadOrBranches: an OR branch is retired at most once");
                }
            }
        }
        deadCohortIds.push_back(cohortId);
        deadDjIds.push_back(deadDjId);

        // Sequenced release: a retired live branch RESOLVES its cohort — if
        // branches are still pending, stage the cohort for the release drain
        // that runs right after this one (drainPendingOrReleases).
        if (body.orPendingBranches.lookup(cohortId) != 0)
            body.pendingOrReleases.mint(cohortId);

        // Record the retired disjunct with the SHALLOWEST scope where its
        // negation holds (literally or up to that scope's complete classes) —
        // the reductio ingredient a later reduced-cohort `or convergence` row
        // cites for this branch. Preferring the shallowest hit cites the fact
        // where it genuinely lives (typically main) rather than a branch-local
        // `equality1` echo derived inside the dead branch.
        {
            const StrSpan disjNeg = negateOrCaseAssumption(branchBodyV, sArena);
            OrDisjunctRefutation hit = findOrDisjunctRefutation(
                body, disjNeg, vid, /*shallowest=*/true);
            if (hit.scopeId == 0) {
                hit = findEquivalentOrDisjunctRefutation(body, disjNeg, vid);
            }
            assert(hit.scopeId != 0
                && "staged dead branch lost its refutation record");
            const NameId negId = body.nameMap.encode(disjNeg);
            const int32_t refutLevels = body.intStatementLevelsMap.lookup(
                StatementKey{ hit.knownExprId, hit.sourceScopeId });
            assert(refutLevels != 0
                && "a known refutation carries derivation levels");
            int levels[256];
            int32_t levelCount = coldIntRunAt(
                body.intStatementLevelsMap, refutLevels, levels, 256);
            if (hit.canonicalized) {
                const StrSpan aView = body.nameMap.decodeView(hit.scopeId);
                const ScratchString aCopy = ScratchString::copyFrom(sArena, aView.ptr, aView.len);
                const StrSpan knownView = body.nameMap.decodeView(hit.knownExprId);
                const ScratchString knownCopy =
                    ScratchString::copyFrom(sArena, knownView.ptr, knownView.len);
                const StrSpan srcView = body.nameMap.decodeView(hit.sourceScopeId);
                const ScratchString srcCopy =
                    ScratchString::copyFrom(sArena, srcView.ptr, srcView.len);
                const auto isFlatBracketAtom = [](StrSpan elem) -> bool {
                    if (elem.len < 4 || elem.ptr[elem.len - 1] != ')') return false;
                    const int32_t start = (elem.ptr[0] == '!') ? 2 : 1;
                    if (start >= elem.len || elem.ptr[start - 1] != '(') return false;
                    int32_t openBracket = -1;
                    for (int32_t i = start; i < elem.len - 2; ++i) {
                        const char ch = elem.ptr[i];
                        if (ch == '(' || ch == ')') return false;
                        if (ch == '[') {
                            if (openBracket >= 0) return false;
                            openBracket = i;
                        } else if (ch == ']') {
                            return false;
                        }
                    }
                    return openBracket > start && elem.ptr[elem.len - 2] == ']';
                };
                int32_t cfDummyN = 0;
                const CanonicalForm cf = canonicalizer.canonicalFormAtScope(
                    disjNeg, StrSpan(aCopy), body, sArena,
                    nullptr, cfDummyN, 0,
                    /*rewriteEqualities=*/false,
                    /*collectEvidence=*/false,
                    /*collectLevels=*/false,
                    /*rejectKnownDeposit=*/false);
                const auto ensureRefutationHistory = [&](auto&& writeBridge) {
                    if (!parameters.trackHistory) return;
                    if (proofHistory.originRowExists(body, disjNeg, StrSpan(aCopy))) {
                        proofHistory.copyOriginRowsToMailOut(
                            body, disjNeg, StrSpan(aCopy), maxOriginsCap());
                    } else {
                        writeBridge();
                    }
                };
                const bool directCanonical = cf.changed && equalSpans(cf.text, StrSpan(knownCopy));
                if (directCanonical) {
                    const CanonicalForm cfEv = canonicalizer.canonicalFormAtScope(
                        disjNeg, StrSpan(aCopy), body, sArena,
                        levels, levelCount, 256,
                        /*rewriteEqualities=*/false,
                        /*collectEvidence=*/true,
                        /*collectLevels=*/true,
                        /*rejectKnownDeposit=*/false);
                    assert(cfEv.changed
                        && "drainDeadOrBranches: canonical refutation stopped canonicalizing");
                    ensureRefutationHistory([&]() {
                        proofHistory.writeCanonicalEqualityBridge(
                            body, disjNeg, hit.scopeId,
                            StrSpan(knownCopy), StrSpan(srcCopy),
                            cfEv.eqJust, cfEv.eqN);
                    });
                } else if (isFlatBracketAtom(disjNeg) && isFlatBracketAtom(StrSpan(knownCopy))) {
                    // Equivalence classes grew after the known spelling was written:
                    // collect exact differing-pair levels (with strict head, arity,
                    // and shared-class checks) and write a single-step equality1
                    // bridge directly from knownCopy to disjNeg.
                    levelCount = stripNegativeLevelsInPlace(levels, levelCount, false);
                    const StrSpan knownSpan(knownCopy);
                    StrSpan srcArgs[ExecutionParameters::MAX_ARITY];
                    StrSpan dstArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t argN = getArgsSpans(knownSpan, srcArgs, ExecutionParameters::MAX_ARITY);
                    assert(argN == getArgsSpans(disjNeg, dstArgs, ExecutionParameters::MAX_ARITY)
                        && "drainDeadOrBranches: matched flat refutation differs in arity");
                    int32_t head = 0;
                    while (head < disjNeg.len && disjNeg.ptr[head] != '[') ++head;
                    assert(head < disjNeg.len && head < knownSpan.len
                        && std::memcmp(disjNeg.ptr, knownSpan.ptr, static_cast<std::size_t>(head + 1)) == 0
                        && "drainDeadOrBranches: canonical refutation head mismatch");
                    const int32_t bucketId = body.canonicalEquivalenceClassesMap.lookup(hit.scopeId);
                    assert(bucketId != 0 && "drainDeadOrBranches: no class view at hit scope");
                    int32_t diffN = 0;
                    for (int32_t j = 0; j < argN; ++j) {
                        if (equalSpans(srcArgs[j], dstArgs[j])) continue;
                        const NameId fromId = body.nameMap.lookup(srcArgs[j]);
                        const NameId toId = body.nameMap.lookup(dstArgs[j]);
                        assert(fromId != 0 && toId != 0
                            && "drainDeadOrBranches: differing refutation argument is not interned");
                        mergePairClassLevels(body, bucketId, fromId, toId, gArena, levels, levelCount);
                        ++diffN;
                    }
                    assert(diffN > 0 && "drainDeadOrBranches: canonical refutation equals raw negation");
                    levelCount = stripNegativeLevelsInPlace(levels, levelCount, /*keepNonDerivedFallback=*/true);
                    ensureRefutationHistory([&]() {
                        proofHistory.writeEqualityBridge(
                            body, disjNeg, hit.scopeId,
                            StrSpan(knownCopy), StrSpan(srcCopy));
                    });
                } else {
                    const CanonicalForm cfDisj = canonicalizer.canonicalFormAtScope(
                        disjNeg, StrSpan(aCopy), body, sArena,
                        levels, levelCount, 256,
                        /*rewriteEqualities=*/false,
                        /*collectEvidence=*/true,
                        /*collectLevels=*/true,
                        /*rejectKnownDeposit=*/false);
                    const CanonicalForm cfKnown = canonicalizer.canonicalFormAtScope(
                        StrSpan(knownCopy), StrSpan(aCopy), body, sArena,
                        levels, levelCount, 256,
                        /*rewriteEqualities=*/false,
                        /*collectEvidence=*/true,
                        /*collectLevels=*/true,
                        /*rejectKnownDeposit=*/false);
                    const StrSpan canonSpan = cfDisj.changed ? cfDisj.text : disjNeg;
                    const StrSpan knownCanon = cfKnown.changed ? cfKnown.text : StrSpan(knownCopy);
                    assert(equalSpans(canonSpan, knownCanon)
                        && "drainDeadOrBranches: canonical refutation disagrees with matched spelling");
                    ensureRefutationHistory([&]() {
                        if (cfKnown.changed
                            && (!cfDisj.changed
                                || !proofHistory.originRowExists(body, canonSpan, StrSpan(aCopy)))) {
                            StrSpan mirrored[ExecutionParameters::MAX_ARITY];
                            for (int32_t j = 0; j < cfKnown.eqN; ++j) {
                                const StrSpan e = cfKnown.eqJust[j];
                                int32_t comma = -1;
                                for (int32_t i = 3; i < e.len - 2; ++i) {
                                    if (e.ptr[i] == ',') { comma = i; break; }
                                }
                                assert(comma > 3
                                    && "drainDeadOrBranches: canonical justifier missing comma");
                                const StrSpan a(e.ptr + 3, comma - 3);
                                const StrSpan b(e.ptr + comma + 1, e.len - 2 - (comma + 1));
                                mirrored[j] = formatBinaryEqualityScratch(sArena, b, a, /*negated=*/false);
                            }
                            proofHistory.writeCanonicalEqualityBridge(
                                body, canonSpan, hit.scopeId,
                                StrSpan(knownCopy), StrSpan(srcCopy),
                                mirrored, cfKnown.eqN);
                        }
                        if (cfDisj.changed) {
                            proofHistory.writeCanonicalEqualityBridge(
                                body, disjNeg, hit.scopeId,
                                canonSpan, StrSpan(aCopy),
                                cfDisj.eqJust, cfDisj.eqN);
                        }
                    });
                }
            }
            body.orRetiredDisjuncts.insertSorted(cohortId,
                packInt32Pair(deadDjId, hit.scopeId));
            // Every later convergence of the cohort depends on this
            // refutation: its levels are saved under the retired case's own
            // scope, which outlives the case's wipe and leaves with the
            // cohort's parent (D-470).
            body.lbMemory.closedOrGoalLevels.assignSet(
                StatementKey{ negId, vid }, levels, levelCount);
        }
    }
    const int32_t deadN = deadCohortIds.size();
    if (deadN == 0) { gArena.popTo(gMark); return; }

    const auto isDeadCohort = [&](int32_t cid) -> bool {
        for (int32_t i = 0; i < deadN; ++i)
            if (deadCohortIds[i] == cid) return true;
        return false;
    };
    const auto isDeadDj = [&](int32_t cid, int32_t dj) -> bool {
        for (int32_t i = 0; i < deadN; ++i)
            if (deadCohortIds[i] == cid && deadDjIds[i] == dj) return true;
        return false;
    };

    // ---- 2. shrink each cohort's structural count ----
    // Zero survivors retires the cohort wholesale (count row erased); the
    // joint contradiction the fully-refuted disjunction implies is owned by
    // the K rules + contradiction machinery, never by branch retirement.
    for (int32_t i = 0; i < deadN; ++i) {
        const int32_t cid = deadCohortIds[i];
        bool firstOfCohort = true;
        for (int32_t j = 0; j < i; ++j)
            if (deadCohortIds[j] == cid) { firstOfCohort = false; break; }
        if (!firstOfCohort) continue;
        int32_t cohortDead = 0;
        for (int32_t j = 0; j < deadN; ++j)
            if (deadCohortIds[j] == cid) ++cohortDead;
        const int32_t cntRow = body.orDisjunctCount.lookup(cid);
        assert(cntRow != 0);
        const int oldCount = body.orDisjunctCount.valueAt(cntRow);
        const int newCount = oldCount - cohortDead;
        assert(newCount >= 0
            && "dead-branch retirement decremented an _ordis_ cohort below zero");
        if (newCount == 0) {
            // Every disjunct refuted: the disjunction's scope holds a joint
            // contradiction. The cohort retires wholesale — the count row
            // leaves the container here, and every bookkeeping run of the
            // cohort empties in the surgery below (all entries are dead).
            // The contradiction itself surfaces through the pre-existing
            // machinery: the parent-scope K mutual-exclusion rules hold all
            // the refutations, fire the last disjunct as a fact, and the
            // resulting statement/negation pair drives the primed discharge
            // (a reductio LB) or the vacuous-premise flag + global-theorem
            // reversion (a normal LB at main).
            body.orDisjunctCount.erase(cid);
            // Wholesale retirement also drops the cohort's pending queue —
            // nothing may release into a fully-refuted cohort. (A sequenced
            // cohort reaches zero survivors only after every branch was
            // released, so this is normally a no-op; the guard covers the
            // disproof-drain overlap.)
            body.orPendingBranches.eraseSetIf(
                [&](int32_t k) { return k == cid; });
            body.orPendingLevels.eraseSetIf(
                [&](int32_t k) { return k == cid; });
        } else {
            body.orDisjunctCount.setValueAt(cntRow, newCount);
        }
    }

    // ---- 3. orBookkeeping surgery: drop dead disjunct entries ----
    // Snapshot every row of a dead cohort (key + surviving run), erase them
    // all, reinsert the rows that keep at least one survivor. Required for
    // soundness: a stale dead entry inflates the run length against the
    // reduced count, so a later test could fire a convergence no surviving
    // branch ever derived.
    PagedVector<LbStatePairKey> rowKeys(&gArena, &ledgerDirty);
    PagedVector<int32_t> rowStarts(&gArena, &ledgerDirty);
    PagedVector<int32_t> rowSurvivors(&gArena, &ledgerDirty);
    const int32_t obN = body.orBookkeeping.count();
    for (int32_t id = 1; id <= obN; ++id) {
        const LbStatePairKey key = Codec<LbStatePairKey>::decode(
            body.orBookkeeping.keyAt(id));
        const int32_t cid = static_cast<int32_t>(key.low);
        if (!isDeadCohort(cid)) continue;
        rowKeys.push_back(key);
        rowStarts.push_back(rowSurvivors.size());
        const int32_t rl = body.orBookkeeping.runLen(id);
        for (int32_t j = 0; j < rl; ++j) {
            const int32_t dj = body.orBookkeeping.valueAt(id, j);
            if (!isDeadDj(cid, dj)) rowSurvivors.push_back(dj);
        }
    }
    rowStarts.push_back(rowSurvivors.size());
    body.orBookkeeping.eraseSetIf([&](const LbStatePairKey& k) {
        return isDeadCohort(static_cast<int32_t>(k.low));
    });
    for (int32_t r = 0; r < rowKeys.size(); ++r) {
        for (int32_t j = rowStarts[r]; j < rowStarts[r + 1]; ++j) {
            body.orBookkeeping.insertSorted(rowKeys[r], rowSurvivors[j],
                DecodedIdLess{ &body.lbStateInterner });
        }
    }

    // ---- 4. convergence re-check at the reduced count ----
    // A surviving row whose run already reaches the new count re-fires
    // through ordisMerge — the canonical promotion path — from its first
    // surviving case. This includes a row that converged before: convergence
    // keeps every case's level row. The deposit spans (expression + rebuilt
    // branch validity) alias lbStateInterner cold bytes and the string-scratch
    // arena respectively, both stable across the re-fire's mints. The first
    // survivor's levels are its current level row; a frozen case, wiped, has
    // its levels saved at the freeze for every expression it booked; an
    // equality-supported booking has the row written when it was booked.
    for (int32_t r = 0; r < rowKeys.size(); ++r) {
        const int32_t survN = rowStarts[r + 1] - rowStarts[r];
        if (survN == 0) continue;
        const int32_t cid = static_cast<int32_t>(rowKeys[r].low);
        const int* cnt = body.orDisjunctCount.find(cid);
        assert(cnt != nullptr);
        if (survN < *cnt) continue;
        const StrSpan exprV = body.lbStateInterner.decodeView(
            static_cast<int32_t>(rowKeys[r].high));
        const LbStatePairKey cohort =
            decodeOrCohortIds(body.lbStateInterner, cid);
        const StrSpan parentV = body.lbStateInterner.decodeView(cohort.high);
        const StrSpan sigV = body.lbStateInterner.decodeView(cohort.low);
        const StrSpan djV = body.lbStateInterner.decodeView(
            rowSurvivors[rowStarts[r]]);
        const StrSpan branchV = formatFullOrdisBranchValidityScratch(
            sArena, parentV, sigV, djV);
        const int32_t lvlsId = lookupStatementLevels(
            body.intStatementLevelsMap, body.nameMap, exprV, branchV);
        const NameId exprId = body.nameMap.lookup(exprV);
        const NameId branchId = body.nameMap.lookup(branchV);
        const int32_t savedLevelsId = lvlsId == 0
            ? body.lbMemory.closedOrGoalLevels.lookup(StatementKey{ exprId, branchId })
            : 0;
        assert((lvlsId != 0 || savedLevelsId != 0)
            && "I-291: the first surviving case of a re-checked OR row has a current or a saved level row");
        int lvRun[256];
        const int32_t lvN = lvlsId != 0
            ? coldIntRunAt(body.intStatementLevelsMap, lvlsId, lvRun, 256)
            : coldIntRunAt(body.lbMemory.closedOrGoalLevels, savedLevelsId, lvRun, 256);
        ordisMerge(exprV, branchV, lvRun, lvN, body);
    }
    gArena.popTo(gMark);
}

/// @brief End-of-burst retirement of duplicate or cohorts — when a
///        class merge makes two OPEN cohorts at one parent equi
///        variants of each other, keep the most advanced and retire
///        the rest (the or-uniqueness gate's merge-seam companion).
///
/// @details
/// The deposit-door gate stops NEW duplicates; cohorts opened
/// BEFORE their signatures became class-equal both keep running.
/// This drain walks the `processedOrLedger` (a snapshot — the
/// clears below restructure it): per scope with two or more
/// recorded ors, each spelling is canonicalized under the scope's
/// complete class bucket (`canonicalFormAtScope`, the gate's own test)
/// and grouped; a group holding two or more OPEN cohorts (an
/// `orDisjunctCount` row via the non-minting `lbStateInterner`
/// recovery) is a duplicate case split. The KEEPER is the cohort
/// with the most statements already registered under its
/// `_ordis_` branch scopes (one pass over `intEncodedStatements`,
/// prefix match on `<parent>_boundary_ordis_<sig>_(`), ties to the
/// byte-lex-smaller signature — deterministic. Every loser is
/// retired: its LIVE branches (still in `orLiveBranches`) are
/// queued on `pendingWipeScopes` and leave the live registry (the
/// freeze sweep runs after this drain and never sees them), its
/// scheduling rows leave (`orDisjunctCount`, `orPendingBranches`,
/// `orPendingLevels`, `orStarterPick` — a stale `pendingOrReleases`
/// staging is the release drain's defined skip on the missing
/// count row), and its ledger row is cleared so a re-deposit of
/// that spelling suppresses against the keeper. FROZEN branches,
/// `orBookkeeping` runs, `orRetiredDisjuncts` and every history
/// line are KEPT — a frozen branch's derivations are load-bearing
/// (I-206), and with the count row gone the loser can never
/// converge. Retired work re-derives under the keeper when needed
/// (the maintainer-accepted trade-off). Parked-only duplicates
/// need no handling here: the ordis park hooks rewrite and re-mail
/// them, and the door's gate makes the re-file passive.
///
/// Runs in `standardProcessing` between `drainDeadOrBranches` and
/// `freezeResolvedOrBranches`; the queued wipes land in this same
/// burst's `pendingWipeScopes` drain. Heap-free (Rule 28): the
/// ledger snapshot and canonical texts ride the gen-scratch and
/// string tiers, reclaimed at exit. Mints nothing into any
/// interner (canonicalization, recovery probes and the wipe-queue
/// staging are all non-minting), so held `decodeView` spans stay
/// valid throughout (I-3).
///
/// @param body The LB whose ledger is swept (containers resident —
///             the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant Scopes and group members process in ledger snapshot
///            order (deterministic single-threaded insert order);
///            the keeper is a pure function of container content.
/// @invariant Never retires a cohort that is the only open one in
///            its equi group.
/// @see orEquiRepresentativeRecorded — the deposit-side gate;
///      drainPendingOrReleases — the defined skips the retirement
///      relies on; Memory::processedOrLedger.
void CaseProcessor::retireDuplicateOrCohorts(Memory& body) {
    const int32_t scopeN = body.processedOrLedger.count();
    if (scopeN == 0 || body.orDisjunctCount.count() < 2) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();

    // Ledger snapshot (gen-scratch page tier): scopes with fewer than two
    // recorded ors can hold no duplicate and are skipped at the source.
    struct LedgerScopeRow { NameId vid; int32_t start; int32_t n; };
    DirtyState snapDirty = DirtyState::Clean;
    PagedVector<int64_t> entryPool(&gArena, &snapDirty);
    PagedVector<LedgerScopeRow> scopeRows(&gArena, &snapDirty);
    for (int32_t id = 1; id <= scopeN; ++id) {
        const int32_t n = body.processedOrLedger.runLen(id);
        if (n < 2) continue;
        const LedgerScopeRow row{ body.processedOrLedger.decodeKey(id),
                                  static_cast<int32_t>(entryPool.size()), n };
        for (int32_t j = 0; j < n; ++j)
            entryPool.push_back(body.processedOrLedger.valueAt(id, j));
        scopeRows.push_back(row);
    }

    for (int32_t si = 0; si < static_cast<int32_t>(scopeRows.size()); ++si) {
        const LedgerScopeRow& sr = scopeRows[static_cast<std::size_t>(si)];
        const StrSpan vName = body.nameMap.decodeView(sr.vid);
        // Non-minting cohort recovery: an uninterned parent means no
        // cohort ever opened at this scope — nothing to retire.
        const int32_t parentId = body.lbStateInterner.lookup(vName);
        if (parentId == 0) continue;

        // Equal canonical ids are contiguous in `entryPool[sr.start .. sr.start + sr.n)`
        // because every `processedOrLedger` writer stores rows sorted by
        // `packInt32Pair(canonId, origId)` (`canonId > 0`). Singleton runs need
        // no interner, cohort, or census lookup.
        ScratchScope scopeStrScope(sArena);
        const ArenaOffset scopeMark = gArena.cursor();
        const auto allocRun = [&](int32_t bytes, int32_t align) -> char* {
            return gArena.resolve(gArena.alloc(bytes, align));
        };
        struct OpenCandidate {
            NameId entryId;
            int32_t cohortId;
            StrSpan text;
            int32_t score;
        };

        for (int32_t runBegin = 0; runBegin < sr.n;) {
            const NameId runCanon = gl::CaseLedger::ledgerCanonicalId(
                entryPool[static_cast<std::size_t>(sr.start + runBegin)]);
            int32_t runEnd = runBegin + 1;
            while (runEnd < sr.n
                && gl::CaseLedger::ledgerCanonicalId(
                    entryPool[static_cast<std::size_t>(sr.start + runEnd)]) == runCanon) {
                ++runEnd;
            }
            assert(runEnd == sr.n
                || gl::CaseLedger::ledgerCanonicalId(
                    entryPool[static_cast<std::size_t>(sr.start + runEnd)]) > runCanon);

            const int32_t runLen = runEnd - runBegin;
            runBegin = runEnd;
            if (runLen < 2) continue;

            const ArenaOffset runMark = gArena.cursor();
            OpenCandidate* open = reinterpret_cast<OpenCandidate*>(allocRun(
                runLen * static_cast<int32_t>(sizeof(OpenCandidate)),
                static_cast<int32_t>(alignof(OpenCandidate))));
            int32_t openN = 0;
            for (int32_t j = runEnd - runLen; j < runEnd; ++j) {
                const int64_t e = entryPool[static_cast<std::size_t>(sr.start + j)];
                const NameId eid = gl::CaseLedger::ledgerOriginalId(e);
                const StrSpan txt = body.nameMap.decodeView(eid);
                const int32_t cid = lookupOrCohortId(body.lbStateInterner,
                    parentId, body.lbStateInterner.lookup(txt));
                if (cid != 0 && body.orDisjunctCount.lookup(cid) != 0) {
                    open[openN++] = OpenCandidate{ eid, cid, txt, 0 };
                }
            }
            if (openN < 2) {
                gArena.popTo(runMark);
                continue;
            }

            // Census: statements already registered under each open
            // member's `_ordis_` branch scopes (prefix
            // `<parent>_boundary_ordis_<sig>_(`, which every branch scope
            // and branch descendant extends).
            // Keeper: most branch statements; ties to the byte-lex
            // smaller signature (deterministic).
            int32_t keep = 0;
            for (int32_t i = 0; i < openN; ++i) {
                open[i].score = orCohortStatementCount(body, vName, open[i].text,
                                                       OrScopeKind::Disintegration);
                if (i > 0 && ranksBeforeOrCohort(open[i].score, open[i].text,
                                                 open[keep].score, open[keep].text)) {
                    keep = i;
                }
            }

            for (int32_t i = 0; i < openN; ++i) {
                if (i == keep) continue;
                const int32_t loserCid = open[i].cohortId;
                // Live branches of the loser leave the live registry NOW
                // (the freeze sweep runs after this drain) and their
                // subtrees ride this burst's wipe drain. Frozen branches,
                // orBookkeeping runs and every history line stay.
                const int32_t liveN = body.orLiveBranches.count();
                for (int32_t li = 1; li <= liveN; ++li) {
                    const NameId bvid = body.orLiveBranches.decode(li);
                    StrSpan orSigV, branchBodyV;
                    if (gl::ScopeSyntax::classifyOrScopeView(body.nameMap, bvid,
                                            orSigV, branchBodyV)
                            != OrScopeKind::Disintegration) continue;
                    if (body.nameMap.parentOf(bvid) != sr.vid) continue;
                    if (!equalSpans(orSigV, open[i].text)) continue;
                    body.pendingWipeScopes.mint(bvid);
                }
                body.orLiveBranches.eraseIf([&](const NameId& v) {
                    return body.pendingWipeScopes.lookup(v) != 0;
                });
                // Scheduling rows leave; a stale pendingOrReleases
                // staging is the release drain's defined skip on the
                // missing count row.
                body.orDisjunctCount.eraseIf(
                    [loserCid](int32_t cid) { return cid == loserCid; });
                body.orPendingBranches.eraseSet(loserCid);
                body.orPendingLevels.eraseSet(loserCid);
                body.orStarterPick.erase(loserCid);
                caseLedger.clearProcessedOr(body, open[i].entryId, sr.vid);
                body.mutatedThisBurst = true;
            }
            gArena.popTo(runMark);
        }
        gArena.popTo(scopeMark);
    }
    gArena.popTo(gMark);
}

/// @brief End-of-burst retirement of duplicate OR-integration families —
///        of two open families under one parent whose ORs became
///        class-equal after both opened, the one with the most statements
///        survives (D-550).
///
/// @details
/// To integrate an OR at a parent scope, Case OR of
/// `prepareIntegrationCore2` opens one case scope per disjunct,
/// `<parent>_boundary_orint_<signature>_(<disjunct>)`, which assumes the
/// other disjuncts false and holds its own disjunct as goal. The cases of
/// one parent and one signature form a family; the first case that reaches
/// its goal emits the OR at the parent and `cleanUpOrIntegrationBranches`
/// wipes the family. The opening's prepared-template gate is class-aware,
/// so two families of class-equal ORs coexist only when the equality
/// arrived after both opened; both would then search to the end.
///
/// Candidates are the case scopes that hold a goal row in `intToBeProved`
/// (an open case always does: its goal leaves only with the family), whose
/// payload is bare (`orint_` first; a goal-qualified main family
/// `<goal>_subproof_orint_...` follows its goal's lifecycle, as D-414 keeps
/// goal-driven subproofs), and which are neither wiped nor queued, itself
/// or through an ancestor. Families of one parent whose signatures have the
/// same canonical form there (`canonicalFormAtScope`, text only) form one
/// group. The KEEPER has the most statements in its cases and every scope
/// nested below them (`orCohortStatementCount`, `Integration`); ties go to
/// the byte-lex smaller signature. Every case scope of every other member
/// is queued on `pendingWipeScopes`, so this burst's wipe drain removes it
/// with its nested scopes. `cleanUpOrIntegrationBranches` is not used: on
/// main it would also take goal-qualified families of the same signature.
///
/// The parent's prepared key stays, so a retired family never reopens, and
/// the wipe adds its scopes to `intValidityNamesToFilter`, so it is never
/// queued again. Proof history is untouched (I-44). Whatever the retired
/// family had derived re-derives under the keeper, whose OR every
/// class-equal consumer matches through the classes (I-254).
///
/// Runs in `standardProcessing` immediately after
/// `retireSettledImplicationSubproofs`, before the wipe drain. Heap-free
/// (Rule 28): the case and family runs ride the gen-scratch page tier and
/// the canonical texts the string tier, reclaimed at exit. Mints nothing
/// into any interner, so the held `decodeView` signature spans stay valid
/// (I-3).
///
/// @param body The LB whose open OR-integration families are swept
///             (containers resident — the sweep runs inside the LB's own
///             burst).
/// @return (void)
/// @invariant The retired set is a pure function of container content
///            (I-84): grouping and keeper choice sort by parent id,
///            canonical text and signature bytes.
/// @invariant Never retires the only open family of its group.
/// @see orCohortStatementCount; cleanUpOrIntegrationBranches;
///      retireDuplicateOrCohorts — the `_ordis_` twin;
///      ImplicationSubproofs::retireSettledImplicationSubproofs — the
///      implication-subproof twin.
void CaseProcessor::retireDuplicateOrIntegrationFamilies(Memory& body) {
    const int32_t goalN = body.intToBeProved.count();
    if (goalN < 2) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sweepStrings(sArena);

    // Open bare OR-integration case scopes, one row per goal row. The
    // signature span aliases the NameMap sub-table; nothing below mints.
    struct CaseRow { NameId scope; NameId parent; StrSpan signature; };
    DirtyState dirty = DirtyState::Clean;
    PagedVector<CaseRow> cases(&gArena, &dirty);
    for (int32_t g = 1; g <= goalN; ++g) {
        const NameId scope = body.intToBeProved.decodeKey(g).validity;
        StrSpan signature, wrapped;
        if (!isBareOrIntegrationScope(body.nameMap, scope, signature, wrapped)) continue;
        if (scopeClosedOrQueued(body, scope)) continue;
        cases.push_back(CaseRow{ scope, body.nameMap.parentOf(scope), signature });
    }
    const int32_t caseN = cases.size();
    if (caseN < 2) { gArena.popTo(gMark); return; }

    const auto allocInts = [&](int32_t n) {
        return reinterpret_cast<int32_t*>(gArena.resolve(gArena.alloc(
            n * static_cast<int32_t>(sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)))));
    };
    // Case rows sorted by (parent, signature, scope); equal scopes are the
    // several goal rows of one case and collapse to one.
    int32_t* caseOrder = allocInts(caseN);
    for (int32_t i = 0; i < caseN; ++i) caseOrder[i] = i;
    std::sort(caseOrder, caseOrder + caseN, [&](int32_t x, int32_t y) {
        const CaseRow& l = cases[x];
        const CaseRow& r = cases[y];
        if (l.parent != r.parent) return l.parent < r.parent;
        const int c = compareSpans(l.signature, r.signature);
        if (c != 0) return c < 0;
        return l.scope < r.scope;
    });

    // Families: runs of equal (parent, signature) in the case order.
    struct Family { NameId parent; StrSpan signature; StrSpan canonical; int32_t first; int32_t end; };
    PagedVector<Family> families(&gArena, &dirty);
    for (int32_t start = 0; start < caseN;) {
        int32_t end = start + 1;
        while (end < caseN && cases[caseOrder[end]].parent == cases[caseOrder[start]].parent
               && equalSpans(cases[caseOrder[end]].signature, cases[caseOrder[start]].signature))
            ++end;
        const CaseRow& lead = cases[caseOrder[start]];
        families.push_back(Family{ lead.parent, lead.signature, StrSpan(), start, end });
        start = end;
    }
    const int32_t familyN = families.size();
    bool sharedParent = false;
    for (int32_t f = 1; f < familyN && !sharedParent; ++f)
        sharedParent = families[f].parent == families[f - 1].parent;
    if (!sharedParent) { gArena.popTo(gMark); return; }

    for (int32_t f = 0; f < familyN; ++f) {
        Family family = families[f];
        int32_t noLevels = 0;
        family.canonical = canonicalizer.canonicalFormAtScope(family.signature,
            body.nameMap.decodeView(family.parent), body, sArena, nullptr, noLevels, 0,
            /*rewriteEqualities=*/false, /*collectEvidence=*/false).text;
        families.setAt(f, family);
    }
    // Families sorted by (parent, canonical, signature): a group is a run of
    // equal (parent, canonical), its first member the byte-lex smallest.
    int32_t* familyOrder = allocInts(familyN);
    for (int32_t f = 0; f < familyN; ++f) familyOrder[f] = f;
    std::sort(familyOrder, familyOrder + familyN, [&](int32_t x, int32_t y) {
        const Family& l = families[x];
        const Family& r = families[y];
        if (l.parent != r.parent) return l.parent < r.parent;
        const int c = compareSpans(l.canonical, r.canonical);
        if (c != 0) return c < 0;
        return compareSpans(l.signature, r.signature) < 0;
    });
    for (int32_t start = 0; start < familyN;) {
        int32_t end = start + 1;
        while (end < familyN && families[familyOrder[end]].parent == families[familyOrder[start]].parent
               && equalSpans(families[familyOrder[end]].canonical, families[familyOrder[start]].canonical))
            ++end;
        if (end - start >= 2) {
            const StrSpan parentName = body.nameMap.decodeView(families[familyOrder[start]].parent);
            int32_t keep = start;
            int32_t keepScore = orCohortStatementCount(body, parentName,
                families[familyOrder[start]].signature, OrScopeKind::Integration);
            for (int32_t k = start + 1; k < end; ++k) {
                const int32_t score = orCohortStatementCount(body, parentName,
                    families[familyOrder[k]].signature, OrScopeKind::Integration);
                if (score > keepScore) { keep = k; keepScore = score; }
            }
            for (int32_t k = start; k < end; ++k) {
                if (k == keep) continue;
                RT_SCOPE_HERE("RETIRE_DUPLICATE_OR_INTEGRATION_FAMILY_HIT");
                const Family& loser = families[familyOrder[k]];
                // A case holding several goal rows repeats; mint is find-or-mint.
                for (int32_t c = loser.first; c < loser.end; ++c)
                    body.pendingWipeScopes.mint(cases[caseOrder[c]].scope);
            }
        }
        start = end;
    }
    gArena.popTo(gMark);
}

/// @brief Whether one OR disjunct is refuted at a scope: it is false
///        there, so a case that must prove it can close only by becoming
///        contradictory (D-789).
///
/// @details
/// True when the disjunct's negation is known at @p scopeId or an
/// ancestor — literally or up to the complete classes of @p scopeId
/// (`elementKnownAtOrAbove` on the negated text, built by
/// `DefinitionExpansion::negateScratch`: a leading `!` is dropped,
/// otherwise one is added) — or when the disjunct is a positive
/// conjunction (an `and`-category compact, named or numbered) one of whose
/// flattened elements is refuted by the same test, e.g. `(and23[0,n,r,p])`
/// = (0 = n ∧ r = p) under a known `!(=[0,n])`. The mirror of
/// `orDisjunctTrueAt`, which needs every element; one refuted element
/// refutes the conjunction. A negated disjunct is refuted only through its
/// own positive row.
///
/// @param clean   Clean (u_-stripped) disjunct text on caller-owned
///                storage.
/// @param scopeId Minted scope where the disjunct is tested.
/// @param mb      Owning block, its classes and known-statement store.
/// @param depth   Conjunction nesting depth of this call (0 at the top;
///                bounded by `MAX_INSTRUCTION_ELEMENTS`).
/// @return True iff the disjunct is refuted at @p scopeId or an ancestor.
/// @invariant Creates no proof row and mints nothing in the NameMap; only
///            `elementKnownAtOrAbove`'s arena-backed derived comparison
///            indexes are synchronized. Delegates directly to
///            `EquivalenceQueries::orDisjunctRefutedAt`.
/// @see EquivalenceQueries::orDisjunctRefutedAt, orDisjunctTrueAt,
///      elementKnownAtOrAbove, retireRefutedOrIntegrationCases.
bool CaseProcessor::orDisjunctRefutedAt(StrSpan clean, NameId scopeId, Memory& mb,
                                        int32_t depth) {
    return equivalenceQueries.orDisjunctRefutedAt(this->definitions, clean, scopeId, mb, depth);
}

/// @brief Retire every open OR-integration case whose head is refuted at
///        its parent scope (D-789).
///
/// @details
/// An `_orint_` case of the OR `D_1 ∨ … ∨ D_K` assumes the other disjuncts
/// false and has its own disjunct `D_k` (the wrapped payload `_((D_k))`)
/// as its goal. When `D_k` is refuted at the case's parent scope or above
/// (`orDisjunctRefutedAt`: its negation is known there, or one element of
/// a positive conjunction `D_k` is refuted), the case can prove `D_k` only
/// by deriving a contradiction from its assumptions and the parent's facts.
/// That contradiction means the parent proves one of the other disjuncts,
/// and the sibling case of that disjunct, whose extra assumption `!D_k` the
/// parent already proves, reaches the same goal without the detour. The
/// refuted case can only add scopes: under its false goal the integration
/// of the goal's definition spawns subproofs and nested cases that cannot
/// succeed (ENT2 row E4: two cases assuming 0 = n held 13,360 of 124,269
/// step-block statements at burst 12).
///
/// Candidates are the case scopes that hold a goal row in `intToBeProved`
/// with a bare payload (`orint_` first, as in
/// `retireDuplicateOrIntegrationFamilies`), neither wiped nor queued,
/// itself or through an ancestor. The refutation is tested at the parent,
/// never at the case itself: a refutation derived inside the case may
/// depend on the case's own assumptions, and then the case is the reductio
/// of the whole OR. A retired case is queued on `pendingWipeScopes`; the
/// wipe drain removes it with its nested scopes and filters it, so it never
/// receives a deposit again. The siblings stay open, the parent's prepared
/// key stays, so the family never reopens, and nothing is proved or
/// refuted: the wipe abandons search only, and history is kept (I-44). A
/// later `cleanUpOrIntegrationBranches` of a winning sibling may queue the
/// retired case again; the wipe drain takes repeated and already-filtered
/// roots. A block primed for contradiction is skipped: there the parent is
/// meant to be inconsistent.
///
/// Runs in `standardProcessing` immediately before
/// `retireDuplicateOrIntegrationFamilies`, before the wipe drain.
/// Heap-free (Rule 28): the negated texts ride the string scratch tier
/// inside `orDisjunctRefutedAt`. Mints nothing into any interner, so the
/// held `decodeView` payload spans stay valid (I-3).
///
/// @param body The LB whose open OR-integration cases are swept
///             (containers resident — the sweep runs inside the LB's own
///             burst).
/// @return (void)
/// @invariant The retired set is a pure function of container content
///            (I-84); a scope already closed or queued is skipped.
/// @see orDisjunctRefutedAt, retireDuplicateOrIntegrationFamilies,
///      cleanUpOrIntegrationBranches, retireRefutedGoalSubproofs.
void CaseProcessor::retireRefutedOrIntegrationCases(Memory& body) {
    if (body.primedForContradiction) return;
    const int32_t goalN = body.intToBeProved.count();
    for (int32_t g = 1; g <= goalN; ++g) {
        const NameId scope = body.intToBeProved.decodeKey(g).validity;
        StrSpan signature, wrapped;
        if (!isBareOrIntegrationScope(body.nameMap, scope, signature, wrapped)) continue;
        if (scopeClosedOrQueued(body, scope)) continue;
        const NameId parentId = body.nameMap.parentOf(scope);
        assert(parentId != 0 && "retireRefutedOrIntegrationCases: an _orint_ case has a parent");
        if (!orDisjunctRefutedAt(unwrapOrDisjunctSpan(wrapped), parentId, body))
            continue;
        RT_SCOPE_HERE("RETIRE_REFUTED_OR_INTEGRATION_CASE_HIT");
        body.pendingWipeScopes.mint(scope);
    }
}

/// @brief Retire every open OR cohort one of whose still-open
///        disjuncts has come to hold at the cohort's parent scope
///        (D-438, the retire-later half).
///
/// @details
/// The deposit-side gate in `consumeOrLeavesCohort` opens no case
/// split for an OR whose disjunct already holds; this sweep covers a
/// disjunct that comes to hold after its cohort opened. The
/// still-open disjuncts of a cohort are the disjuncts of its live
/// branches (one per cohort, except while a branch that reached a goal
/// waits for its freeze, I-174) and its queued disjuncts
/// (`orPendingBranches`); each is tested with `orDisjunctTrueAt` at
/// the cohort's parent scope. The branch of a disjunct that holds is
/// the parent scope itself, so the cohort can no longer conclude
/// anything the parent does not prove by itself.
///
/// A satisfied cohort is retired exactly like a duplicate loser in
/// `retireDuplicateOrCohorts`, through `retireOrCohortSet`: its live
/// branch is queued on `pendingWipeScopes` and leaves `orLiveBranches`,
/// and its scheduling rows leave (`orDisjunctCount`, `orPendingBranches`,
/// `orPendingLevels`, `orStarterPick`; a stale `pendingOrReleases`
/// staging is the release drain's defined skip on the missing count
/// row). Frozen branches, `orBookkeeping` runs, `orRetiredDisjuncts`
/// and every history line are kept. The processed-or ledger row
/// stays, so a re-deposit of the OR at that scope stays suppressed.
///
/// Runs in `standardProcessing` after `retireDuplicateOrCohorts` and
/// before `freezeResolvedOrBranches`, `retireHeldOrCohorts` and
/// `drainPendingOrReleases`, so a retired cohort is neither evaluated
/// nor released and its wipes land in this same call's
/// `pendingWipeScopes` drain. Heap-free (Rule 28): the satisfied-cohort
/// set rides the gen-scratch page tier, reclaimed at exit. Mints
/// nothing into the NameMap or the `lbStateInterner`, so held
/// `decodeView` spans stay valid (I-3).
///
/// @param body The LB whose open cohorts are swept (containers
///             resident — the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant Only cohorts with a still-open disjunct that holds at
///            the parent scope are retired, except `experimentOrCohorts`
///            and `twinCohortId` (whose starter case scope holds the
///            twin demands, D-588, D-589); the decision is a pure
///            function of container content (I-84).
/// @see orDisjunctTrueAt, consumeOrLeavesCohort,
///      retireDuplicateOrCohorts, retireOrCohortSet,
///      drainPendingOrReleases.
void CaseProcessor::retireSatisfiedOrCohorts(Memory& body) {
    const int32_t liveN = body.orLiveBranches.count();
    const int32_t pendingRowN = body.orPendingBranches.count();
    if (liveN == 0 && pendingRowN == 0) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<int32_t>> satisfied(&gArena, &dirty);
    satisfied.resetToFresh();

    // Whether a queued disjunct of the cohort holds at its parent scope.
    const auto pendingHolds = [&](int32_t cohortId, NameId parentId) -> bool {
        const int32_t pRow = body.orPendingBranches.lookup(cohortId);
        if (pRow == 0) return false;
        const int32_t n = body.orPendingBranches.runLen(pRow);
        for (int32_t j = 0; j < n; ++j) {
            const StrSpan w = body.lbStateInterner.decodeView(
                body.orPendingBranches.valueAt(pRow, j));
            if (orDisjunctTrueAt(unwrapOrDisjunctSpan(w), parentId, body))
                return true;
        }
        return false;
    };

    // ---- 1. live branches: the live disjunct and the queued ones ----
    for (int32_t li = 1; li <= liveN; ++li) {
        const NameId vid = body.orLiveBranches.decode(li);
        // A retired or wipe-closed branch is the freeze sweep's defined drop.
        if (body.intValidityNamesToFilter.lookup(vid) != 0) continue;
        StrSpan liveSignature, liveDisjunct;
        const int32_t cohortId = liveOrCaseCohort(body, vid, liveSignature, liveDisjunct);
        assert(cohortId != 0 && "a live ordis branch has an interned cohort");
        // Defined skip: the cohort was retired wholesale by this seam's
        // drainDisprovedGoals; its parent lies in a disproof-wiped subtree,
        // which covers this branch too.
        if (body.orDisjunctCount.lookup(cohortId) == 0) continue;
        // A twin experiment's cohort takes no part (it releases only its
        // starter case; the twin demands read its case scope, D-588, D-589).
        if (isExperimentOrTwinCohort(body, cohortId)) continue;
        if (satisfied.lookup(cohortId) != 0) continue;
        const NameId parentId = body.nameMap.parentOf(vid);
        if (orDisjunctTrueAt(liveDisjunct, parentId, body)
            || pendingHolds(cohortId, parentId)) {
            satisfied.mint(cohortId);
        }
    }

    // ---- 2. queued cohorts without a live branch ----
    for (int32_t id = 1; id <= pendingRowN; ++id) {
        const int32_t cohortId = body.orPendingBranches.decodeKey(id);
        if (satisfied.lookup(cohortId) != 0) continue;
        // Defined skip: a cohort retired wholesale (count row gone).
        if (body.orDisjunctCount.lookup(cohortId) == 0) continue;
        // A twin experiment's cohort takes no part (D-588, D-589).
        if (isExperimentOrTwinCohort(body, cohortId)) continue;
        const LbStatePairKey cohort =
            decodeOrCohortIds(body.lbStateInterner, cohortId);
        const NameId parentId = body.nameMap.lookup(
            body.lbStateInterner.decodeView(static_cast<int32_t>(cohort.high)));
        assert(parentId != 0 && "ordis cohort parent scope must be interned");
        // Defined skip: a filtered parent belongs to a retired region.
        if (body.intValidityNamesToFilter.lookup(parentId) != 0) continue;
        if (pendingHolds(cohortId, parentId)) satisfied.mint(cohortId);
    }

    // ---- 3. retire (the retireDuplicateOrCohorts loser steps) ----
    if (satisfied.count() > 0) retireOrCohortSet(body, satisfied);
    satisfied.release();
    gArena.popTo(gMark);
}

/// @brief The cohort of one live `_ordis_` case, with its signature and
///        its assumption.
///
/// @details
/// Classifies the case scope (it must be an `_ordis_` scope with a
/// wrapped `(disjunct)` payload and a parent, asserted) and recovers the
/// cohort id from the interned parent text and signature without
/// minting (`lookupOrCohortId`). The out-spans alias the NameMap's
/// sub-table bytes and stay valid until the next mint into the NameMap
/// (I-3).
///
/// @param body          Owning resident block.
/// @param vid           A case scope of `orLiveBranches`.
/// @param signatureOut  Receives the OR signature of the case scope.
/// @param disjunctOut   Receives the case's assumption, unwrapped.
/// @return The cohort id, never 0 (asserted): a case scope exists only
///         for an opened cohort, whose parent and signature were
///         interned when it opened.
/// @see retireSatisfiedOrCohorts, retireHeldOrCohorts, retireOrCohortSet.
int32_t CaseProcessor::liveOrCaseCohort(Memory& body, NameId vid,
    StrSpan& signatureOut, StrSpan& disjunctOut) {
    StrSpan branchBodyV;
    const OrScopeKind kind = gl::ScopeSyntax::classifyOrScopeView(body.nameMap, vid,
                                                 signatureOut, branchBodyV);
    assert(kind == OrScopeKind::Disintegration
        && "orLiveBranches vid must be an _ordis_ branch scope");
    (void)kind;
    disjunctOut = unwrapOrDisjunctSpan(branchBodyV);
    const NameId parentId = body.nameMap.parentOf(vid);
    assert(parentId != 0 && "an _ordis_ branch scope has a cohort parent");
    const int32_t cohortId = lookupOrCohortId(body.lbStateInterner,
        body.lbStateInterner.lookup(body.nameMap.decodeView(parentId)),
        body.lbStateInterner.lookup(signatureOut));
    assert(cohortId != 0 && "a live ordis case belongs to an interned cohort");
    return cohortId;
}

/// @brief Retire a set of open OR cohorts with the steps shared by
///        `retireSatisfiedOrCohorts` and `retireHeldOrCohorts`.
///
/// @details
/// Every live case of a cohort in @p retired that is not filtered is
/// queued on `pendingWipeScopes`; every case queued there leaves
/// `orLiveBranches`; the cohorts' `orDisjunctCount`,
/// `orPendingBranches`, `orPendingLevels` and `orStarterPick` rows leave
/// (a stale `pendingOrReleases` staging is the release drain's defined
/// skip on the missing count row); the block is marked mutated. The
/// processed-or ledger row, frozen cases, `orBookkeeping` runs,
/// `orRetiredDisjuncts` and every history line stay.
///
/// @param body    Owning resident block.
/// @param retired The cohort ids to retire; not empty (asserted).
/// @return (void)
/// @invariant Mints nothing into the NameMap or the `lbStateInterner`.
/// @see retireSatisfiedOrCohorts, retireHeldOrCohorts,
///      retireDuplicateOrCohorts.
void CaseProcessor::retireOrCohortSet(Memory& body,
    ColdHashSet<PodKeyStore<int32_t>>& retired) {
    assert(retired.count() > 0 && "retireOrCohortSet: a cohort to retire");
    const int32_t liveN = body.orLiveBranches.count();
    for (int32_t li = 1; li <= liveN; ++li) {
        const NameId vid = body.orLiveBranches.decode(li);
        if (body.intValidityNamesToFilter.lookup(vid) != 0) continue;
        StrSpan liveSignature, liveDisjunct;
        if (retired.lookup(liveOrCaseCohort(body, vid, liveSignature, liveDisjunct)) != 0)
            body.pendingWipeScopes.mint(vid);
    }
    body.orLiveBranches.eraseIf([&](const NameId& v) {
        return body.pendingWipeScopes.lookup(v) != 0;
    });
    body.orDisjunctCount.eraseIf([&](int32_t cid) {
        return retired.lookup(cid) != 0;
    });
    body.orPendingBranches.eraseSetIf([&](int32_t cid) {
        return retired.lookup(cid) != 0;
    });
    body.orPendingLevels.eraseSetIf([&](int32_t cid) {
        return retired.lookup(cid) != 0;
    });
    for (int32_t k = 1; k <= retired.count(); ++k)
        body.orStarterPick.erase(retired.decode(k));
    body.mutatedThisBurst = true;
}

/// @brief Retire open OR cohorts subsumed by another open cohort of the
///        same parent — single-live-case held cohorts (D-1125),
///        complete-live partition-refining cohorts (D-1197), and goal-complete
///        held cohorts (D-1263).
///
/// @details
/// Two cases of different ORs at one parent can be one case: "q = 0",
/// "q <= 0" and "0 divides q" differ at the parent, but each case scope
/// derives q = 0 within a few bursts and then repeats the work of the
/// others. A case scope Sx that holds the assumption ay of another live
/// case knows everything Sy can derive from the parent and ay, so the
/// work of Sy is not needed.
///
/// Runs in `standardProcessing` directly after `freezeResolvedOrBranches`
/// and before `drainPendingOrReleases`: a case the freeze sweep has just
/// frozen has left `orLiveBranches` and keeps its result; the retired
/// cohorts' wipes land in this same call's wipe drain, and the release
/// drain skips them (no count row).
///
/// Part 1 (D-1125) inspects open cohorts with exactly one live case in
/// `orLiveBranches` whose scope and ancestors are not closing. In D-331's
/// order (most statements under their case scopes, ties to the byte-lex
/// smaller signature), each still-open X retires every other still-open
/// non-forced Y of the same parent when Y's live assumption holds at X's
/// live case scope (`orDisjunctTrueAt`) and both cohorts' other-leaves
/// keys are equal at the parent.
///
/// Part 2 (D-1197) handles multi-branch
/// twin partitions (such as `z=1 | z=p` versus `f=1 | f=p` for prime `p`)
/// whose other leaves are not syntactically identical at the parent. Among
/// remaining non-closing open cohorts of each parent (excluding cohorts
/// retired by Part 1, experiment cohorts, and the twin cohort), a cohort X
/// is `completeLive` when it has at least one live case, zero pending
/// branches, and zero frozen branches. In D-331 order per parent, Pass 2a
/// lets each still-open `completeLive` X retire every other still-open
/// non-forced Y with at least one non-retired disjunct whenever for every
/// live case scope `vid` of X there exists a non-retired disjunct `D` of Y
/// (live, pending, or frozen, unwrapped) such that `orDisjunctTrueAt(D, vid, body)`
/// holds. Because every branch of X strengthens some branch of Y and X has
/// no unopened or frozen cases, Y can never add a conclusion that X does
/// not already cover.
///
/// Part 2b (D-1263) extends Part 2 to
/// keepers whose completed branches are frozen: when `!body.goalPending` and
/// the parent's innermost goal scope (`StatementKnowledge::innermostGoalScope`)
/// has at least one open goal (not `ancestorKnown` at the parent), a cohort
/// X is `goalComplete` when it has at least one live case, zero pending
/// branches, at least one frozen branch, and every frozen branch of X holds a
/// `closedOrGoalLevels` row for every open goal at that goal scope. Directly
/// after Pass 2a in the same D-331 order per parent, each still-open
/// `goalComplete` X retires every other still-open non-forced,
/// non-`completeLive`, non-`readyToClose` cohort Y with at least one
/// non-retired disjunct (skipping any `readyToClose` cohort with zero live
/// cases whose frozen branches cover every open goal and whose pending
/// disjuncts all match a completed common case at the parent, so
/// `drainPendingOrReleases` can close Y via `reuseOrCase`) when:
/// 1. Forward coverage: for every live case scope `vid` of X there exists a
///    non-retired disjunct `D` of Y such that `orDisjunctTrueAt(D, vid, body)`
///    holds.
/// 2. No-unfrozen-tail safety: for every non-frozen non-retired disjunct `D`
///    of Y, either `orDisjunctTrueAt(D, vid, body)` holds for some live case
///    scope `vid` of X, or `commonOrCaseAt(body, y.parentId, D, true) != 0`.
///
/// Retired cohorts from all parts leave through `retireOrCohortSet` and
/// then have every parked record removed from `rejectedMapOrdis2` via
/// `removeParkedOrRecords` so no wake can reopen them.
///
/// Heap-free (Rule 28): candidates, keys, partition lists and the retired
/// set ride the gen-scratch tiers, canonical texts the string tier, all
/// reclaimed at exit. Mints nothing into the NameMap or the
/// `lbStateInterner`, so held `decodeView` spans stay valid (I-3).
///
/// @param body The LB whose open cohorts are swept (containers
///             resident — the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant Only a cohort subsumed by another open cohort of the same
///            parent (via Part 1 or Part 2) is retired; the decision is a
///            pure function of container content and never depends on an
///            id order (I-84). A forced cohort may retire others but is
///            never retired.
/// @see orDisjunctTrueAt, commonOrCaseAt, orCohortStatementCount,
///      retireDuplicateOrCohorts, retireSatisfiedOrCohorts,
///      retireOrCohortSet, removeParkedOrRecords, freezeResolvedOrBranches.
void CaseProcessor::retireHeldOrCohorts(Memory& body) {
    const int32_t liveN = body.orLiveBranches.count();
    if (liveN == 0) return;
    if (body.pendingDeadOrBranches.count() == 0
        && body.retireHeldOrStamp == captureRetireHeldOrStamp(body)) {
        return;
    }

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sScope(sArena);

    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<int32_t>> held(&gArena, &dirty);
    held.resetToFresh();

    // Lazy single-pass cohort statement counts (built at most once across Parts 1 & 2).
    bool cohortCountsBuilt = false;
    ColdHashMap<PodKeyStore<int64_t>, int32_t> cohortStmtCounts(&gArena, &dirty);
    cohortStmtCounts.resetToFresh();
    const auto lookupCohortStatements = [&](NameId parentId, int32_t sigStateId) -> int32_t {
        if (!cohortCountsBuilt) {
            buildOrDisintegrationStatementCounts(body, gArena, cohortStmtCounts);
            cohortCountsBuilt = true;
        }
        assert(sigStateId != 0
            && "retireHeldOrCohorts: cohort signature must be interned");
        const int32_t* cnt = cohortStmtCounts.find(packInt32Pair(parentId, sigStateId));
        return cnt != nullptr ? *cnt : 0;
    };

    // Lazy single-pass frozen-branch index keyed by (parentId, sigStateId) (shared by Parts 1 & 2).
    struct FrozenNode { NameId vid; StrSpan payload; int32_t next; };
    bool frozenIndexBuilt = false;
    ColdHashMap<PodKeyStore<int64_t>, int32_t> frozenHeads(&gArena, &dirty);
    frozenHeads.resetToFresh();
    PagedVector<FrozenNode> frozenNodes(&gArena, &dirty);
    const auto ensureFrozenIndex = [&]() {
        if (frozenIndexBuilt) return;
        frozenIndexBuilt = true;
        const int32_t frozenTotal = body.frozenOrBranches.count();
        for (int32_t f = 1; f <= frozenTotal; ++f) {
            const NameId frozen = body.frozenOrBranches.decode(f);
            const NameId fParent = body.nameMap.parentOf(frozen);
            StrSpan frozenSignature, frozenPayload;
            const OrScopeKind frozenKind = gl::ScopeSyntax::classifyOrScopeView(
                body.nameMap, frozen, frozenSignature, frozenPayload);
            assert(frozenKind == OrScopeKind::Disintegration
                && "frozenOrBranches holds _ordis_ case scopes only");
            (void)frozenKind;
            const int32_t sigId = body.lbStateInterner.lookup(frozenSignature);
            if (sigId == 0) continue;
            const int64_t fKey = packInt32Pair(fParent, sigId);
            const int32_t slot = frozenHeads.lookup(fKey);
            const int32_t nodeIdx = frozenNodes.size();
            const int32_t prevHead = slot != 0 ? frozenHeads.valueAt(slot) : -1;
            frozenNodes.push_back(FrozenNode{ frozen, frozenPayload, prevHead });
            if (slot != 0) frozenHeads.setValueAt(slot, nodeIdx);
            else frozenHeads.insert(fKey, nodeIdx);
        }
    };

    // ---- Part 1: single-live-case held-cohort sweep (D-1125) ----
    // The spans alias the NameMap sub-table; nothing below mints into it.
    struct HeldCandidate {
        NameId vid;
        NameId parent;
        int32_t cohortId;
        int32_t sigStateId;
        StrSpan signature;
        StrSpan disjunct;
        int32_t statements;
        const StrSpan* key;
        int32_t keyN;
        bool forced;
        bool retired;
    };
    HeldCandidate* cand = nullptr;
    int32_t candN = 0;
    if (liveN >= 2) {
        cand = allocScratchArray<HeldCandidate>(gArena, liveN);
        for (int32_t li = 1; li <= liveN; ++li) {
            const NameId vid = body.orLiveBranches.decode(li);
            // The freeze sweep, directly before, erased every frozen and every
            // filtered case from the registry; drainDeadOrBranches emptied the
            // dead-case inbox earlier in this call and nothing since stages one.
            assert(body.intValidityNamesToFilter.lookup(vid) == 0
                && body.frozenOrBranches.lookup(vid) == 0
                && body.pendingDeadOrBranches.lookup(vid) == 0
                && "retireHeldOrCohorts: runs on the registry freezeResolvedOrBranches compacted");
            // Skip: the case or an ancestor is queued for the wipe in this call,
            // for example under a root drainDisprovedGoals wiped; such live cases
            // stay registered until the wipe drain.
            if (scopeClosedOrQueued(body, vid)) continue;
            StrSpan signature, disjunct;
            const int32_t cohortId = liveOrCaseCohort(body, vid, signature, disjunct);
            // Every path that erases a count row takes the cohort's live cases
            // out first, filters them, or wipes an ancestor (skipped above).
            assert(body.orDisjunctCount.lookup(cohortId) != 0
                && "retireHeldOrCohorts: a live case outside a closing scope has an open cohort");
            // A twin experiment's cohort takes no part (it releases only its
            // starter case; the twin demands read its case scope).
            if (isExperimentOrTwinCohort(body, cohortId)) continue;
            const bool forced = body.lbMemory.forcedOrCohorts.lookup(cohortId) != 0;
            const int32_t sigStateId = body.lbStateInterner.lookup(signature);
            cand[candN++] = HeldCandidate{ vid, body.nameMap.parentOf(vid), cohortId, sigStateId,
                                           signature, disjunct, 0, nullptr, 0, forced, false };
        }
        if (candN >= 2) {
            // A cohort takes part only while it has exactly one live case.
            bool* single = allocScratchArray<bool>(gArena, candN);
            for (int32_t i = 0; i < candN; ++i) {
                int32_t cases = 0;
                for (int32_t j = 0; j < candN; ++j)
                    if (cand[j].cohortId == cand[i].cohortId) ++cases;
                single[i] = cases == 1;
            }

            // The other-leaves key of a candidate: the canonical texts at the
            // parent of its queued, frozen and retired disjuncts, sorted.
            const auto buildKey = [&](HeldCandidate& c, StrSpan parentText) {
                const int32_t pendingRow = body.orPendingBranches.lookup(c.cohortId);
                const int32_t pendingN = pendingRow == 0 ? 0 : body.orPendingBranches.runLen(pendingRow);
                ensureFrozenIndex();
                int32_t frozenHead = -1;
                int32_t frozenN = 0;
                assert(c.sigStateId != 0
                    && "retireHeldOrCohorts: cohort signature must be interned");
                const int32_t* headPtr = frozenHeads.find(packInt32Pair(c.parent, c.sigStateId));
                if (headPtr != nullptr) {
                    frozenHead = *headPtr;
                    for (int32_t fn = frozenHead; fn >= 0; fn = frozenNodes[fn].next) ++frozenN;
                }
                const int32_t retiredRow = body.orRetiredDisjuncts.lookup(c.cohortId);
                const int32_t retiredN = retiredRow == 0 ? 0 : body.orRetiredDisjuncts.runLen(retiredRow);
                StrSpan* key = allocScratchArray<StrSpan>(gArena, pendingN + frozenN + retiredN);
                int32_t keyN = 0;
                int32_t noLevels = 0;
                const auto addLeaf = [&](StrSpan wrapped) {
                    key[keyN++] = canonicalizer.canonicalFormAtScope(
                        unwrapOrDisjunctSpan(wrapped), parentText, body, sArena,
                        nullptr, noLevels, 0, true, false).text;
                };
                for (int32_t j = 0; j < pendingN; ++j)
                    addLeaf(body.lbStateInterner.decodeView(body.orPendingBranches.valueAt(pendingRow, j)));
                for (int32_t fn = frozenHead; fn >= 0; fn = frozenNodes[fn].next)
                    addLeaf(frozenNodes[fn].payload);
                for (int32_t j = 0; j < retiredN; ++j) {
                    const LbStatePairKey record = Codec<LbStatePairKey>::decode(
                        body.orRetiredDisjuncts.valueAt(retiredRow, j));
                    addLeaf(body.lbStateInterner.decodeView(static_cast<int32_t>(record.high)));
                }
                assert(keyN == pendingN + frozenN + retiredN);
                std::sort(key, key + keyN, [](const StrSpan& a, const StrSpan& b) {
                    return compareSpans(a, b) < 0;
                });
                c.key = key;
                c.keyN = keyN;
            };
            const auto sameKey = [](const HeldCandidate& a, const HeldCandidate& b) {
                if (a.keyN != b.keyN) return false;
                for (int32_t k = 0; k < a.keyN; ++k)
                    if (!equalSpans(a.key[k], b.key[k])) return false;
                return true;
            };

            // Per parent: D-331's order, then each open X retires subsumed Y.
            bool* grouped = allocScratchArray<bool>(gArena, candN, /*zero=*/true);
            int32_t* group = allocScratchArray<int32_t>(gArena, candN);
            for (int32_t i = 0; i < candN; ++i) {
                if (!single[i] || grouped[i]) continue;
                int32_t groupN = 0;
                for (int32_t j = i; j < candN; ++j) {
                    if (!single[j] || cand[j].parent != cand[i].parent) continue;
                    grouped[j] = true;
                    group[groupN++] = j;
                }
                if (groupN < 2) continue;
                const StrSpan parentText = body.nameMap.decodeView(cand[i].parent);
                for (int32_t g = 0; g < groupN; ++g) {
                    HeldCandidate& c = cand[group[g]];
                    c.statements = lookupCohortStatements(c.parent, c.sigStateId);
                    buildKey(c, parentText);
                }
                std::sort(group, group + groupN, [&](int32_t a, int32_t b) {
                    return ranksBeforeOrCohort(cand[a].statements, cand[a].signature,
                                               cand[b].statements, cand[b].signature);
                });
                for (int32_t gx = 0; gx < groupN; ++gx) {
                    const HeldCandidate& x = cand[group[gx]];
                    if (x.retired) continue;
                    for (int32_t gy = 0; gy < groupN; ++gy) {
                        HeldCandidate& y = cand[group[gy]];
                        // A forced cohort may retire others but is never retired.
                        if (gy == gx || y.retired || y.forced) continue;
                        assert(y.cohortId != x.cohortId
                            && "retireHeldOrCohorts: a group holds one case per cohort");
                        if (!sameKey(x, y)) continue;
                        if (!orDisjunctTrueAt(y.disjunct, x.vid, body)) continue;
                        y.retired = true;
                        held.mint(y.cohortId);
                    }
                }
            }
        }
    }

    // ---- Part 2: complete-cohort partition-refinement sweep (D-1197) and
    //              goal-complete held-cohort sweep (D-1263) ----
    struct PartCohort {
        int32_t cid;
        NameId parentId;
        int32_t sigStateId;
        StrSpan signature;
        int32_t liveHead;
        int32_t liveCount;
        int32_t disjHead;
        int32_t disjCount;
        int32_t pendingN;
        int32_t frozenN;
        int32_t statements;
        bool closing;
        bool forced;
        bool completeLive;
        bool goalComplete;
        bool readyToClose;
        bool retired;
    };
    struct LiveNode { NameId vid; int32_t next; };
    struct DisjNode { StrSpan disj; bool isFrozen; int32_t next; };
    PartCohort* part = nullptr;
    int32_t partN = 0;
    const int32_t openN = body.orDisjunctCount.count();
    if (openN >= 2) {
        part = allocScratchArray<PartCohort>(gArena, openN);
        ColdHashMap<PodKeyStore<int32_t>, int32_t> cidToPart(&gArena, &dirty);
        cidToPart.resetToFresh();
        for (int32_t row = 1; row <= openN; ++row) {
            const int32_t cid = body.orDisjunctCount.keyAt(row);
            if (held.lookup(cid) != 0) continue;
            if (isExperimentOrTwinCohort(body, cid)) continue;
            const LbStatePairKey pair = decodeOrCohortIds(body.lbStateInterner, cid);
            const NameId parentId = body.nameMap.lookup(
                body.lbStateInterner.decodeView(static_cast<int32_t>(pair.high)));
            assert(parentId != 0
                && "retireHeldOrCohorts: open cohort parent scope must be interned");
            if (scopeClosedOrQueued(body, parentId)) continue;
            const int32_t sigStateId = static_cast<int32_t>(pair.low);
            const StrSpan signature = body.lbStateInterner.decodeView(sigStateId);
            const bool forced = body.lbMemory.forcedOrCohorts.lookup(cid) != 0;
            cidToPart.insert(cid, partN);
            part[partN++] = PartCohort{
                cid, parentId, sigStateId, signature, -1, 0, -1, 0, 0, 0, 0,
                false, forced, false, false, false, false
            };
        }
        if (partN >= 2) {
            PagedVector<LiveNode> liveNodes(&gArena, &dirty);
            PagedVector<DisjNode> disjNodes(&gArena, &dirty);
            PagedVector<NameId> openGoals(&gArena, &dirty);
            const auto addDisj = [&](PartCohort& c, StrSpan unwrapped, bool isFrozen) {
                const int32_t idx = disjNodes.size();
                disjNodes.push_back(DisjNode{ unwrapped, isFrozen, c.disjHead });
                c.disjHead = idx;
                ++c.disjCount;
            };
            for (int32_t li = 1; li <= liveN; ++li) {
                const NameId vid = body.orLiveBranches.decode(li);
                assert(body.intValidityNamesToFilter.lookup(vid) == 0
                    && body.frozenOrBranches.lookup(vid) == 0
                    && body.pendingDeadOrBranches.lookup(vid) == 0
                    && "retireHeldOrCohorts: runs on the registry freezeResolvedOrBranches compacted");
                StrSpan signature, disjunct;
                const int32_t cid = liveOrCaseCohort(body, vid, signature, disjunct);
                const int32_t* idxPtr = cidToPart.find(cid);
                if (idxPtr == nullptr) continue;
                PartCohort& c = part[*idxPtr];
                if (scopeClosedOrQueued(body, vid)) {
                    c.closing = true;
                    continue;
                }
                const int32_t lidx = liveNodes.size();
                liveNodes.push_back(LiveNode{ vid, c.liveHead });
                c.liveHead = lidx;
                ++c.liveCount;
                addDisj(c, disjunct, /*isFrozen=*/false);
            }
            // Reuse the shared frozen-branch index keyed by (parentId, sigStateId).
            ensureFrozenIndex();
            for (int32_t i = 0; i < partN; ++i) {
                PartCohort& c = part[i];
                if (c.closing) continue;
                assert(c.sigStateId != 0
                    && "retireHeldOrCohorts: cohort signature must be interned");
                const int32_t* headPtr = frozenHeads.find(packInt32Pair(c.parentId, c.sigStateId));
                if (headPtr != nullptr) {
                    for (int32_t fn = *headPtr; fn >= 0; fn = frozenNodes[fn].next) {
                        const StrSpan frozenPayload = frozenNodes[fn].payload;
                        assert(frozenPayload.len >= 2 && frozenPayload.ptr[0] == '('
                            && frozenPayload.ptr[frozenPayload.len - 1] == ')'
                            && "retireHeldOrCohorts: a frozen leaf is a wrapped (disjunct)");
                        addDisj(c, StrSpan(frozenPayload.ptr + 1, frozenPayload.len - 2), /*isFrozen=*/true);
                        ++c.frozenN;
                    }
                }
                const int32_t pendingRow = body.orPendingBranches.lookup(c.cid);
                const int32_t pendingN = pendingRow == 0 ? 0 : body.orPendingBranches.runLen(pendingRow);
                for (int32_t j = 0; j < pendingN; ++j) {
                    const StrSpan wrapped = body.lbStateInterner.decodeView(
                        body.orPendingBranches.valueAt(pendingRow, j));
                    addDisj(c, unwrapOrDisjunctSpan(wrapped), /*isFrozen=*/false);
                }
                c.pendingN = pendingN;
                c.completeLive = (c.liveCount > 0 && c.pendingN == 0 && c.frozenN == 0);
            }

            bool* pGrouped = allocScratchArray<bool>(gArena, partN, /*zero=*/true);
            int32_t* pGroup = allocScratchArray<int32_t>(gArena, partN);
            for (int32_t i = 0; i < partN; ++i) {
                if (part[i].closing || pGrouped[i]) continue;
                int32_t groupN = 0;
                bool anyComplete = false;
                const NameId parentId = part[i].parentId;
                for (int32_t j = i; j < partN; ++j) {
                    if (part[j].closing || part[j].parentId != parentId) continue;
                    pGrouped[j] = true;
                    pGroup[groupN++] = j;
                    if (part[j].completeLive) anyComplete = true;
                }
                if (groupN < 2) continue;

                // Identify goal-complete keepers (pendingN == 0 && liveCount > 0 && frozenN > 0).
                bool anyGoalComplete = false;
                openGoals.clear();
                if (!body.goalPending) {
                    const NameId goalScope = StatementKnowledge::innermostGoalScope(body, parentId);
                    if (goalScope != 0) {
                        const int32_t goalCount = body.intToBeProved.count();
                        for (int32_t gi = 1; gi <= goalCount; ++gi) {
                            const StatementKey goal = body.intToBeProved.decodeKey(gi);
                            if (goal.validity != goalScope) continue;
                            if (!StatementKnowledge::ancestorKnown(body, goal.orig, parentId, /*includeSelf=*/true))
                                openGoals.push_back(goal.orig);
                        }
                    }
                }
                const auto isAllFrozenGoalComplete = [&](const PartCohort& c) -> bool {
                    if (c.frozenN == 0) return true;
                    const int32_t* headPtr = frozenHeads.find(packInt32Pair(c.parentId, c.sigStateId));
                    assert(headPtr != nullptr
                        && "retireHeldOrCohorts: a cohort with frozenN > 0 has a frozen-branch list");
                    for (int32_t fn = *headPtr; fn >= 0; fn = frozenNodes[fn].next) {
                        const NameId frozenVid = frozenNodes[fn].vid;
                        for (int32_t og = 0; og < openGoals.size(); ++og) {
                            if (body.lbMemory.closedOrGoalLevels.lookup(
                                    StatementKey{ openGoals[og], frozenVid }) == 0) {
                                return false;
                            }
                        }
                    }
                    return true;
                };
                if (!openGoals.empty()) {
                    for (int32_t g = 0; g < groupN; ++g) {
                        PartCohort& c = part[pGroup[g]];
                        if (c.liveCount <= 0 || c.pendingN != 0 || c.frozenN <= 0) continue;
                        if (isAllFrozenGoalComplete(c)) {
                            c.goalComplete = true;
                            anyGoalComplete = true;
                        }
                    }
                }
                if (!anyComplete && !anyGoalComplete) continue;

                for (int32_t g = 0; g < groupN; ++g) {
                    PartCohort& c = part[pGroup[g]];
                    c.statements = lookupCohortStatements(c.parentId, c.sigStateId);
                }
                std::sort(pGroup, pGroup + groupN, [&](int32_t a, int32_t b) {
                    return ranksBeforeOrCohort(part[a].statements, part[a].signature,
                                               part[b].statements, part[b].signature);
                });
                // Pass 2a (D-1197): complete-live keepers.
                for (int32_t gx = 0; gx < groupN; ++gx) {
                    const PartCohort& x = part[pGroup[gx]];
                    if (x.retired || !x.completeLive) continue;
                    for (int32_t gy = 0; gy < groupN; ++gy) {
                        PartCohort& y = part[pGroup[gy]];
                        if (gy == gx || y.retired || y.forced || y.disjCount == 0) continue;
                        assert(y.cid != x.cid
                            && "retireHeldOrCohorts: a partition group holds one entry per cohort");
                        bool allCovered = true;
                        for (int32_t l = x.liveHead; l >= 0 && allCovered; l = liveNodes[l].next) {
                            const NameId vid = liveNodes[l].vid;
                            bool covered = false;
                            for (int32_t d = y.disjHead; d >= 0 && !covered; d = disjNodes[d].next)
                                covered = orDisjunctTrueAt(disjNodes[d].disj, vid, body);
                            if (!covered) allCovered = false;
                        }
                        if (allCovered) {
                            y.retired = true;
                            held.mint(y.cid);
                        }
                    }
                }
                // Pass 2b (D-1263): goal-complete keepers.
                if (anyGoalComplete) {
                    for (int32_t g = 0; g < groupN; ++g) {
                        PartCohort& c = part[pGroup[g]];
                        if (c.retired || c.forced || c.completeLive
                            || c.liveCount != 0 || c.disjCount == 0) {
                            continue;
                        }
                        if (!isAllFrozenGoalComplete(c)) continue;
                        int32_t pendingChecked = 0;
                        bool allPendingReusable = true;
                        for (int32_t d = c.disjHead; d >= 0; d = disjNodes[d].next) {
                            if (disjNodes[d].isFrozen) continue;
                            ++pendingChecked;
                            if (allPendingReusable
                                && commonOrCaseAt(body, c.parentId, disjNodes[d].disj, /*completed=*/true) == 0) {
                                allPendingReusable = false;
                            }
                        }
                        assert(pendingChecked == c.pendingN
                            && "retireHeldOrCohorts: liveCount == 0 cohort non-frozen disjuncts must match pendingN");
                        if (allPendingReusable) c.readyToClose = true;
                    }
                    assert(!disjNodes.empty()
                        && "retireHeldOrCohorts: a group with a goalComplete cohort has disjunct nodes");
                    uint64_t* disjCoveredEpoch = allocScratchArray<uint64_t>(
                        gArena, disjNodes.size(), /*zero=*/true);
                    uint64_t pairEpoch = 0;
                    for (int32_t gx = 0; gx < groupN; ++gx) {
                        const PartCohort& x = part[pGroup[gx]];
                        if (x.retired || !x.goalComplete) continue;
                        for (int32_t gy = 0; gy < groupN; ++gy) {
                            PartCohort& y = part[pGroup[gy]];
                            if (gy == gx || y.retired || y.forced || y.completeLive
                                || y.readyToClose || y.disjCount == 0) {
                                continue;
                            }
                            assert(y.cid != x.cid
                                && "retireHeldOrCohorts: a partition group holds one entry per cohort");
                            ++pairEpoch;
                            bool allCovered = true;
                            for (int32_t l = x.liveHead; l >= 0 && allCovered; l = liveNodes[l].next) {
                                const NameId vid = liveNodes[l].vid;
                                bool covered = false;
                                for (int32_t d = y.disjHead; d >= 0; d = disjNodes[d].next) {
                                    if (covered && (disjNodes[d].isFrozen || disjCoveredEpoch[d] == pairEpoch))
                                        continue;
                                    if (orDisjunctTrueAt(disjNodes[d].disj, vid, body)) {
                                        covered = true;
                                        disjCoveredEpoch[d] = pairEpoch;
                                    }
                                }
                                if (!covered) allCovered = false;
                            }
                            if (!allCovered) continue;
                            bool safe = true;
                            for (int32_t d = y.disjHead; d >= 0 && safe; d = disjNodes[d].next) {
                                if (disjNodes[d].isFrozen || disjCoveredEpoch[d] == pairEpoch) continue;
                                if (commonOrCaseAt(body, y.parentId, disjNodes[d].disj, /*completed=*/true) == 0)
                                    safe = false;
                            }
                            if (safe) {
                                y.retired = true;
                                held.mint(y.cid);
                            }
                        }
                    }
                }
            }
        }
        cidToPart.release();
    }

    // ---- Step 3: retire (the retireSatisfiedOrCohorts steps), then remove the
    //              retired ORs' parked records so that no wake reopens them ----
    if (held.count() > 0) {
        body.retireHeldOrStamp.valid = false;
        retireOrCohortSet(body, held);
        for (int32_t i = 0; i < candN; ++i)
            if (cand[i].retired) removeParkedOrRecords(body, cand[i].parent, cand[i].signature);
        for (int32_t i = 0; i < partN; ++i)
            if (part[i].retired) removeParkedOrRecords(body, part[i].parentId, part[i].signature);
    } else if (body.pendingDeadOrBranches.count() == 0) {
        body.retireHeldOrStamp = captureRetireHeldOrStamp(body);
    }
    frozenHeads.release();
    cohortStmtCounts.release();
    held.release();
    gArena.popTo(gMark);
}

/// @brief Remove every parked record of one OR at one parent scope from
///        `rejectedMapOrdis2`, under any key.
///
/// @details
/// A parked OR is filed under each eligible disjunct's key at its scope
/// (`consumeOrLeavesCohort`); a wake erases only the woken key and
/// re-deposits the OR after clearing its processed-or ledger row
/// (`RejectedSourceReplay::revisitRejectedOrdis2`), and a class merge that
/// rewrites a parked copy clears the row too. Called by
/// `retireHeldOrCohorts` for each cohort it retires, so that no remaining
/// record can open the retired OR again. Each key of @p parent loses, by
/// `HashMap::eraseBlobFromRun`, the records whose OR statement is
/// @p signature; a key left empty is erased (`eraseBlobIf`), a key that
/// keeps other records is reported to `canonicalUses.ordis2Sources`. An OR
/// that was never parked (its text not in the `valueInterner`) has no
/// record: nothing to remove.
///
/// @param body      Owning resident block.
/// @param parent    The cohort's parent scope (NameMap id).
/// @param signature The OR's clean signature text, the parked statement.
/// @return (void)
/// @invariant Mints nothing; touches only `rejectedMapOrdis2` and its
///            source index.
/// @see retireHeldOrCohorts, consumeOrLeavesCohort,
///      RejectedSourceReplay::revisitRejectedOrdis2.
void CaseProcessor::removeParkedOrRecords(Memory& body, NameId parent,
    StrSpan signature) {
    auto& parked = body.overallHashMemory.rejectedMapOrdis2;
    if (parked.empty()) return;
    const int32_t statementId = body.valueInterner.lookup(signature);
    if (statementId == 0) return;
    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    DirtyState dirty = DirtyState::Clean;
    TypedColdSet<int64_t> emptied(&gArena, &dirty);
    const int32_t keyN = parked.count();
    for (int32_t id = 1; id <= keyN; ++id) {
        const int64_t key = parked.decodeKey(id);
        if (Codec<StatementKey>::decode(key).validity != parent) continue;
        bool removed = false;
        for (int32_t j = parked.runLen(id); j-- > 0; ) {
            const ArenaOffset recordMark = gArena.cursor();
            int32_t length = 0;
            const char* bytes = parked.peekRecordBytes(id, j, length, gArena);
            const bool match =
                RejectedOrdisValueBlobView(bytes, length).orStatementId() == statementId;
            gArena.popTo(recordMark);
            if (!match) continue;
            parked.inner().eraseBlobFromRun(id, j);
            removed = true;
        }
        if (!removed) continue;
        if (parked.runLen(id) == 0) emptied.mint(key);
        else body.lbMemory.canonicalUses.ordis2Sources.changed(key);
    }
    if (emptied.count() > 0)
        parked.eraseBlobIf([&emptied](int64_t k) { return emptied.contains(k); });
    emptied.release();
    gArena.popTo(gMark);
}

/// @brief Retire every implication subproof one of whose live OR cases
///        holds the negation of a goal of the subproof
///        (D-549).
///
/// @details
/// A live case serves the goals of its innermost goal scope
/// (`StatementKnowledge::innermostGoalScope`). When that scope is a
/// numbered implication subproof (its payload, bare or behind a
/// `<goal>_subproof_` prefix, is `(implication...)`) and the exact
/// negation of one of its goals is known at the case or above, the case
/// can reach that goal only by becoming contradictory: its cohort
/// cannot converge, so the subproof cannot close. The subproof scope is
/// queued on `pendingWipeScopes`, as `retireEqualInputImplicationSubproofs`
/// does, and its live cases leave `orLiveBranches`, as
/// `retireDuplicateOrCohorts` drops a loser's live branch, so the freeze
/// sweep never evaluates them. The prepared key survives, so the subproof
/// does not reopen. Nothing is proved or refuted: the wipe abandons search
/// only, and history is kept. Main's goals, integration subproofs and
/// OR-integration scopes are never retired here. A block primed for
/// contradiction is skipped: there the parent is meant to be inconsistent.
///
/// Runs in `standardProcessing` after `retireSatisfiedOrCohorts` and
/// before `freezeResolvedOrBranches`; the wipes land in this same call's
/// `pendingWipeScopes` drain. Heap-free (Rule 28): the retired-scope run
/// rides the gen-scratch page tier and the negated goal texts the string
/// tier, both reclaimed at exit. Mints nothing.
///
/// @param body The LB whose live cases are swept (containers resident —
///             the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant The decision is a pure function of container content
///            (I-84); a scope already closed or queued is skipped.
/// @see StatementKnowledge::innermostGoalScope,
///      ImplicationSubproofs::retireEqualInputImplicationSubproofs,
///      retireDuplicateOrCohorts, freezeResolvedOrBranches.
void CaseProcessor::retireRefutedGoalSubproofs(Memory& body) {
    if (body.primedForContradiction) return;
    const int32_t liveN = body.orLiveBranches.count();
    if (liveN == 0 || body.intToBeProved.empty()) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sScope(sArena);

    DirtyState dirty = DirtyState::Clean;
    PagedVector<NameId> retired(&gArena, &dirty);
    for (int32_t li = 1; li <= liveN; ++li) {
        const NameId vid = body.orLiveBranches.decode(li);
        if (body.frozenOrBranches.lookup(vid) != 0
            || body.pendingDeadOrBranches.lookup(vid) != 0
            || scopeClosedOrQueued(body, vid)) continue;
        const NameId goalScope = StatementKnowledge::innermostGoalScope(body, vid);
        if (goalScope == 0 || body.nameMap.stackEmpty(goalScope)) continue;
        const StrSpan bare = ScopeSyntax::stripSubproofPrefixView(
            body.nameMap.decodeSubView(body.nameMap.stackBack(goalScope)));
        if (!startsWithSpan(bare, "(implication", 12)) continue;
        bool refuted = false;
        for (int32_t g = 1; g <= body.intToBeProved.count() && !refuted; ++g) {
            const StatementKey goal = body.intToBeProved.decodeKey(g);
            if (goal.validity != goalScope) continue;
            ScratchScope negationScope(sArena);
            const StrSpan negation = gl::DefinitionExpansion::negateScratch(sArena,
                body.nameMap.decodeView(goal.orig));
            const NameId negationId = body.nameMap.lookup(negation);
            refuted = negationId != 0
                && StatementKnowledge::ancestorKnown(body, negationId, vid, /*includeSelf=*/true);
        }
        if (!refuted) continue;
        RT_SCOPE_HERE("RETIRE_REFUTED_GOAL_SUBPROOF_HIT");
        body.pendingWipeScopes.mint(goalScope);
        retired.push_back(goalScope);
    }
    if (!retired.empty()) {
        body.orLiveBranches.eraseIf([&](const NameId& v) {
            for (int32_t r = 0; r < retired.size(); ++r)
                if (body.nameMap.isStrictAncestor(retired[r], v)) return true;
            return false;
        });
    }
    gArena.popTo(gMark);
}

/// @brief Test whether this block has work that can require OR cases.
///
/// @details
/// Explicit goals retain their usual eligibility. An active primed
/// contradiction block also has proof work even without explicit goals;
/// its obligation is discharged by a registered main-scope contradiction.
/// A conjecture's goal block has proof work while its last premise is
/// seeded, before its goal is registered (`Memory::goalPending`,
/// D-495).
///
/// @param body The resident logical block whose proof state is inspected.
/// @return True for explicit goals, a pending conjecture goal, or an active
///         primed contradiction block.
/// @invariant Does not allocate or change proof, history or scheduling state.
/// @see consumeOrLeavesCohort, drainPendingOrReleases.
bool CaseProcessor::hasOrProofWork(const Memory& body) const {
    return !body.intToBeProved.empty()
        || body.goalPending
        || (body.isActive && body.primedForContradiction);
}

/// @brief Test whether an OR branch covers every goal of its innermost goal
///        scope.
///
/// @details
/// Relevant goals are those of the deepest goal-holding scope on the branch's
/// chain (`StatementKnowledge::innermostGoalScope`, D-549);
/// goals further up are shadowed, and goals in sibling and descendant scopes
/// do not participate. Each relevant goal must be known at the branch or
/// above, or supported up to equality at the branch. A chain without any goal
/// remains unresolved in an active primed contradiction block, whose main owns
/// the contradiction as its implicit goal; otherwise it qualifies.
///
/// @param body The resident logical block whose registries are read.
/// @param branchId A minted OR-disintegration branch root.
/// @return True when no relevant goal remains unknown.
/// @invariant The predicate neither mints names nor reads proof history.
/// @see ancestorKnown, innermostGoalScope, collectPhase3IgnoredOrRoots,
///      freezeResolvedOrBranches.
bool CaseProcessor::orBranchGoalsResolved(const Memory& body,
                                              NameId branchId) {
    StrSpan signature, disjunct;
    assert(gl::ScopeSyntax::classifyOrScopeView(body.nameMap, branchId, signature, disjunct)
            == OrScopeKind::Disintegration
        && "branch resolution requires an OR-disintegration root");
    const NameId goalScope = gl::StatementKnowledge::innermostGoalScope(body, branchId);
    if (goalScope == 0) return !body.primedForContradiction || !body.isActive;
    for (int32_t goalIndex = 1; goalIndex <= body.intToBeProved.count();
         ++goalIndex) {
        const StatementKey goal = body.intToBeProved.decodeKey(goalIndex);
        if (goal.validity != goalScope) continue;
        if (!gl::StatementKnowledge::ancestorKnown(body, goal.orig, branchId, /*includeSelf=*/true)
            && body.lbMemory.orSupportFacts.lookup(StatementKey{ goal.orig, branchId }) == 0)
            return false;
    }
    return true;
}

/// @brief Snapshot the OR roots eligible for Phase 3 inference exclusion.
///
/// @details
/// Walk existing scope identifiers, including roots whose seeds are still
/// queued. The result is fixed before any Phase 3 inference runs; descendants
/// are covered by the later ancestry test without extending this root set.
///
/// @param body The resident logical block, read without mutation.
/// @param roots An initially empty arena-backed output set.
/// @return Nothing.
/// @invariant No goal, branch marker, name or wipe queue is changed.
/// @see orBranchGoalsResolved, Memory::phase3IgnoresScope.
void CaseProcessor::collectPhase3IgnoredOrRoots(const Memory& body,
    ColdHashSet<PodKeyStore<NameId>>& roots) {
    assert(roots.empty() && "Phase 3 root snapshot must start empty");
    const int32_t nameCount = body.nameMap.nameCount();
    for (NameId scope = 1; scope <= nameCount; ++scope) {
        if (body.nameMap.parentOf(scope) == 0) continue;
        if (body.intValidityNamesToFilter.lookup(scope) != 0) continue;
        StrSpan signature, disjunct;
        if (gl::ScopeSyntax::classifyOrScopeView(body.nameMap, scope, signature, disjunct)
                != OrScopeKind::Disintegration) continue;
        if (orBranchGoalsResolved(body, scope)) roots.mint(scope);
    }
}

/// @brief Queue resolved OR-disintegration branches for subtree wipeout.
///
/// @details
/// Evaluate every live branch against the goals of its innermost goal scope,
/// the deepest goal-holding scope on its chain (D-549). A
/// goal must be known at the branch or above; shadowed and unrelated goals are
/// ignored and a chain without goals qualifies outside an active primed
/// contradiction block. The resolved marker and pending wipe queue are updated
/// after the read-only predicate completes.
///
/// The ordered end-of-burst wipe removes runtime state throughout each queued
/// subtree, preserving convergence bookkeeping, cohort counts and history.
/// Before the wipe, the derivation levels of every expression a frozen case
/// has booked in its cohort (`orBookkeeping`), goal or not, converged or not,
/// are saved into `closedOrGoalLevels` under (expression, case scope): every
/// later convergence of the cohort that counts the case, and the reduced-count
/// re-check, read them (I-291, D-922). A
/// booking with equality support already has its saved row and keeps it. The
/// bookings of all cases frozen by one call are found in one walk over
/// `orBookkeeping`. Parent-chain goals close through the ordinary convergence
/// deposit path.
///
/// @param body The resident logical block whose live branches are evaluated.
/// @return Nothing.
/// @invariant The predicate reads statement membership, never origin history.
/// @invariant No runtime registry is erased while the goal snapshot is scanned.
/// @invariant Every booked expression of a frozen case has a current or a
///            saved level row (asserted).
/// @see Memory::wipeSubtree, Memory::pendingWipeScopes, ancestorKnown, ordisMerge.
void CaseProcessor::freezeResolvedOrBranches(Memory& body) {
    const int32_t liveN = body.orLiveBranches.count();
    if (liveN == 0) return;
    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    // The cases this call freezes: cohort, disjunct and case scope, in step.
    DirtyState frozenDirty = DirtyState::Clean;
    PagedVector<int32_t> frozenCohorts(&gArena, &frozenDirty);
    PagedVector<int32_t> frozenDisjuncts(&gArena, &frozenDirty);
    PagedVector<NameId> frozenScopes(&gArena, &frozenDirty);
    for (int32_t li = 1; li <= liveN; ++li) {
        const NameId vid = body.orLiveBranches.decode(li);
        // A retired or wipe-closed branch never receives a deposit again:
        // dropped by the compaction below, never evaluated.
        if (body.intValidityNamesToFilter.lookup(vid) != 0) continue;
        assert(body.frozenOrBranches.lookup(vid) == 0
            && "a frozen branch must not be live");
        StrSpan orSigV, branchBodyV;
        const OrScopeKind kind = gl::ScopeSyntax::classifyOrScopeView(body.nameMap, vid,
                                                     orSigV, branchBodyV);
        assert(kind == OrScopeKind::Disintegration
            && "orLiveBranches vid must be an _ordis_ branch scope");
        (void)kind;
        const NameId chainStart = body.nameMap.parentOf(vid);
        assert(chainStart != 0
            && "an _ordis_ branch scope has a cohort parent");
        if (orBranchGoalsResolved(body, vid)) {
            // Non-minting lookups: a case with no booking yet matches no
            // `orBookkeeping` row in the walk below.
            const int32_t parentStateId = body.lbStateInterner.lookup(
                body.nameMap.decodeView(chainStart));
            const int32_t signatureId = body.lbStateInterner.lookup(orSigV);
            frozenCohorts.push_back(lookupOrCohortId(
                body.lbStateInterner, parentStateId, signatureId));
            frozenDisjuncts.push_back(body.lbStateInterner.lookup(branchBodyV));
            frozenScopes.push_back(vid);
            body.frozenOrBranches.mint(vid);
            body.pendingWipeScopes.mint(vid);
        }
    }
    // Save the levels of every expression a case frozen above has booked in
    // its cohort, in one walk over the bookings. A row books an expression for
    // a case when its key holds the case's cohort and its run the case's
    // disjunct. An equality-supported booking has no statement at the case;
    // its saved row, written when it was booked, stays.
    const int32_t frozenN = frozenScopes.size();
    const int32_t bookedN = frozenN == 0 ? 0 : body.orBookkeeping.count();
    for (int32_t row = 1; row <= bookedN; ++row) {
        const LbStatePairKey booking = Codec<LbStatePairKey>::decode(
            body.orBookkeeping.keyAt(row));
        const int32_t cohortId = static_cast<int32_t>(booking.low);
        NameId expressionId = 0;
        for (int32_t f = 0; f < frozenN; ++f) {
            if (frozenCohorts[f] != cohortId) continue;
            bool contributed = false;
            for (int32_t j = 0; j < body.orBookkeeping.runLen(row); ++j) {
                if (body.orBookkeeping.valueAt(row, j) == frozenDisjuncts[f])
                    contributed = true;
            }
            if (!contributed) continue;
            if (expressionId == 0) {
                expressionId = body.nameMap.lookup(body.lbStateInterner.decodeView(
                    static_cast<int32_t>(booking.high)));
                assert(expressionId != 0
                    && "a booked OR contribution is an interned statement");
            }
            const StatementKey key{ expressionId, frozenScopes[f] };
            const int32_t levelRow = body.lbMemory.orSupportFacts.lookup(key) != 0
                ? 0 : body.intStatementLevelsMap.lookup(key);
            assert((levelRow != 0 || body.lbMemory.closedOrGoalLevels.lookup(key) != 0)
                && "I-291: every booked expression of a frozen OR case has a current or a saved level row");
            if (levelRow == 0) continue;
            int levels[256];
            const int32_t count = coldIntRunAt(
                body.intStatementLevelsMap, levelRow, levels, 256);
            body.lbMemory.closedOrGoalLevels.assignSet(key, levels, count);
        }
    }
    body.orLiveBranches.eraseIf([&](const NameId& v) {
        return body.frozenOrBranches.lookup(v) != 0
            || body.intValidityNamesToFilter.lookup(v) != 0;
    });
    gArena.popTo(gMark);
}


/// @brief Test whether an explicit induction ancestor still awaits its hypothesis.
///
/// @details A settled tree keeps its winning scopes, so scope syntax alone is
/// insufficient. Unopened OR queues wait until the existing settlement drain
/// records the firing; ordinary scopes and an induction block's main stay open.
/// Encountering an `_if_` hypothesis-firing fence (`ScopeSyntax::isIfScope`) on
/// the upward walk proves the enclosing induction hypothesis already fired on
/// this branch, so OR splits inside that `_if_` scope (and its descendants,
/// such as positive-product contradiction scopes) are no longer blocked by the
/// outer induction tree; although I-380 currently forbids opening `_is_` below
/// `_if_`, the upward walk naturally checks child scopes before reaching `_if_`
/// and would still block any unsettled inner `_is_` scope.
/// @param body Resident owning block.
/// @param parent Minted parent of the proposed case.
/// @return True while an unsettled induction scope sits between @p parent and the nearest `_if_` firing fence (or root).
/// @invariant Reads runtime settlement state, never proof history.
/// @see Memory::settleInductionTrees, drainPendingOrReleases, ScopeSyntax::isIfScope.
bool CaseProcessor::orSplitBlockedByInduction(const Memory& body, NameId parent) const {
    assert(parent != 0);
    for (NameId scope = parent; scope != 0; scope = body.nameMap.parentOf(scope)) {
        if (ScopeSyntax::isIfScope(body.nameMap, scope)) return false;
        if (ScopeSyntax::isInductionScope(body.nameMap, scope)
            && !body.inductionTreeSettled(scope)) return true;
    }
    return false;
}

/// @brief Whether one of an OR leaf's matched demands is a missing expression
///        of the block's induction hypothesis.
///
/// @details
/// The route-(c) probe of `consumeOrLeavesCohort` matches a leaf against the
/// ordis2 demand keys of the OR's scope. A key holds one record per demanding
/// rule; a record whose source is an induction hypothesis rule of the block
/// (`Memory::isInductionHypothesisRule`) is the hypothesis's missing
/// expression (D-575). A cohort opened by such a demand is
/// released below an unsettled induction scope, the I-328 exemption that lets
/// the hypothesis fire in its case. The records are read in place, heap-free.
///
/// @param mb    The block owning the demand map.
/// @param keys  The matched demand keys, each present in `admissionMapOrdis2`
///              (asserted).
/// @param arena The per-slot page-tier scratch arena for record reads.
/// @return `true` iff some record of some key has a hypothesis rule as source.
/// @invariant Pure read; mints nothing.
/// @see consumeOrLeavesCohort, drainPendingOrReleases,
///      AdmissionMemory::fileHypothesisOrDemand.
bool CaseProcessor::inductionHypothesisDemanded(const Memory& mb, const PagedVector<int64_t>& keys,
    ScratchArena& arena) {
    const auto& demands = mb.overallHashMemory.admissionMapOrdis2;
    for (int32_t k = 0; k < keys.size(); ++k) {
        const int32_t id = demands.lookup(keys[k]);
        assert(id != 0 && "inductionHypothesisDemanded: a matched demand key is in the demand map");
        for (int32_t r = 0; r < demands.runLen(id); ++r) {
            ScratchScope frame(arena);
            int32_t length = 0;
            const char* bytes = demands.peekRecordBytes(id, r, length, arena);
            if (mb.isInductionHypothesisRule(AdmissionOrdis2ValueBlobView(bytes, length).sourceImplId()))
                return true;
        }
    }
    return false;
}

/// @brief Whether the block's induction hypothesis demands one ground
///        disjunct text at one scope.
///
/// @details
/// The exact demand key of the text at the scope is looked up without
/// minting: a text or scope never interned, or a key without records in
/// `admissionMapOrdis2`, has no demand, a defined answer. Otherwise the
/// key's records are read as `inductionHypothesisDemanded` reads them. Route
/// (c) (`consumeOrLeavesCohort`), waking a parked free disjunction
/// (`RejectedSourceReplay::revisitRejectedOrdis2`), and building or
/// re-offering deferred `OrHead` instances
/// (`RejectedSourceReplay::buildDemandedOrCaseInstances`,
/// `RejectedSourceReplay::buildWaitingInstances`) all accept either
/// `inductionHypothesisDemanded` / `inductionHypothesisDemandedAt` or
/// `goalRuleDemanded` / `goalRuleDemandedAt` (D-727,
/// D-1224), while `hypothesisDemandHit`
/// (I-328, D-575) stays strictly induction-hypothesis-only.
///
/// @param mb           The block owning the demand map.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @param arena        The per-slot page-tier scratch arena for the key list
///                     and the record reads.
/// @return `true` iff the key exists and one of its records has a hypothesis
///         rule of the block as source.
/// @invariant Pure read; mints nothing.
/// @see inductionHypothesisDemanded,
///      goalRuleDemanded,
///      goalRuleDemandedAt,
///      RejectedSourceReplay::buildDemandedOrCaseInstances,
///      RejectedSourceReplay::buildWaitingInstances,
///      RejectedSourceReplay::revisitRejectedOrdis2.
bool CaseProcessor::inductionHypothesisDemandedAt(const Memory& mb, StrSpan groundText, StrSpan validityName,
    ScratchArena& arena) {
    int64_t demandKey = 0;
    if (!lookupTemplateKey(mb.templateInterner, mb.nameMap, groundText, validityName, demandKey)) return false;
    if (mb.overallHashMemory.admissionMapOrdis2.lookup(demandKey) == 0) return false;
    ScratchScope frame(arena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> keys(&arena, &dirty);
    keys.push_back(demandKey);
    return inductionHypothesisDemanded(mb, keys, arena);
}

/// @brief Whether a rule concluding an open goal of the block demands any of
///        the matched demand keys in `admissionMapOrdis2`.
///
/// @details
/// Iterates every matched demand key returned by canonical template lookup
/// against `admissionMapOrdis2`, asserts that the key is present in the demand
/// map, decodes its ground disjunct text and scope, and delegates to
/// `goalRuleDemandedAt`. Route (c) (`consumeOrLeavesCohort`) asks this after
/// `inductionHypothesisDemanded` misses so that a free disjunction opens for
/// an open-goal rule demand without widening the induction-hypothesis release
/// exemption (`hypothesisDemandHit`, I-328, D-575) and without opening for
/// ordinary non-goal demands (D-1224).
///
/// @param mb    The block owning the demand map, open goals, and statements.
/// @param keys  The matched demand keys, each present in `admissionMapOrdis2`
///              (asserted).
/// @param arena The per-slot page-tier scratch arena for record reads and head
///              copies.
/// @return `true` iff some matched demand key satisfies `goalRuleDemandedAt`.
/// @invariant Pure read; mints nothing; heap-free; non-recursive.
/// @see goalRuleDemandedAt, inductionHypothesisDemanded, consumeOrLeavesCohort.
bool CaseProcessor::goalRuleDemanded(const Memory& mb, const PagedVector<int64_t>& keys,
    ScratchArena& arena) {
    for (int32_t k = 0; k < keys.size(); ++k) {
        const int32_t id = mb.overallHashMemory.admissionMapOrdis2.lookup(keys[k]);
        assert(id != 0 && "goalRuleDemanded: a matched demand key is in the demand map");
        (void)id;
        const StatementKey sk = Codec<StatementKey>::decode(keys[k]);
        if (goalRuleDemandedAt(mb, mb.templateInterner.decodeView(sk.orig),
                mb.nameMap.decodeView(sk.validity), arena)) {
            return true;
        }
    }
    return false;
}

/// @brief Whether a rule that concludes a goal of the block demands one
///        ground disjunct text at one scope.
///
/// @details
/// D-751. The exact demand key of the
/// text at the scope is looked up without minting, as
/// `inductionHypothesisDemandedAt` looks it up: a text or scope never
/// interned, or a key without records in `admissionMapOrdis2`, has no
/// demand, a defined answer. Otherwise each record's source rule is read
/// from the rule interner and taken apart into its premises (every premise
/// of the chain, the anchor premise included, in chain order) and its head.
/// The head is read in one of two ways.
///
/// As spelled, for a head whose every argument has the `u_` prefix: with
/// the prefixes removed, the head is the statement the rule concludes. The
/// demand is a goal's demand when that statement is a goal of the block
/// (`intToBeProved`) at the demand scope or one of its ancestors.
///
/// As an instance, for a head that holds a rule variable (an argument
/// without the `u_` prefix), such as the head of a theorem of the store
/// (D-1056); such a head is never read
/// as spelled, since a variable's number can equal a name of the block. The
/// demand is a goal's demand when the rule has one instance, one value for
/// each of its rule variables, in which
/// 1. one premise with the demand's sign and operator is the demand text
///    (the demanded premise);
/// 2. the head is a goal of the block at the demand scope or one of its
///    ancestors;
/// 3. every other premise, the anchor premise included, is a statement
///    known at the demand scope or one of its ancestors: an entry of
///    `intEncodedStatements` with the premise's operator, sign and arguments
///    (`argFullId`) whose scope is on that chain and whose row is in
///    `intKnownStatements`. A positive equality whose two arguments have one
///    value holds without a statement (x = x; the join keeps no such row).
///
/// The demanded premise is bound to the demand and the head, read under that
/// binding, to each goal by text (`IntegrationProcessor::bindRuleHeadToTarget`;
/// each bound variable is written `u_<value>`, `replaceKeysScratch`). The
/// other premises are read under both bindings and matched against the known
/// statements by a backtracking search over name ids: next the premise with
/// the fewest open variables (the first in chain order on a tie); a positive
/// equality with one open side may also give that side the other side's
/// value; a positive equality between two open variables waits until a
/// premise binds one of them, and when only such equalities are left, one
/// common value satisfies them all. A premise that is no flat atom, or that
/// names an operator or a fixed name the block never interned, has no known
/// instance.
///
/// Either way the rule that would prove the goal waits for the disjunct. Gated
/// OR rules' case builds (`RejectedSourceReplay::buildGatedOrCaseInstances`,
/// D-751), registered OR-head case builds and re-offers
/// (`RejectedSourceReplay::buildDemandedOrCaseInstances`,
/// `RejectedSourceReplay::buildWaitingInstances`), and free-disjunction
/// opening and waking (`consumeOrLeavesCohort` via `goalRuleDemanded`, and
/// `RejectedSourceReplay::revisitRejectedOrdis2`,
/// D-1224) all take such a demand;
/// `hypothesisDemandHit` (I-328, D-575) stays strictly
/// induction-hypothesis-only.
///
/// @param mb           The block owning the demand map, the goals and the
///                     statements.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @param arena        The per-slot page-tier scratch arena for the record
///                     reads and the head copies; the bound texts ride the
///                     slot's string-tier scratch arena.
/// @return `true` iff the key exists and one of its records has a source
///         rule whose head, as spelled, is a goal of the block on the demand
///         scope's chain, or a source rule with an instance as above.
/// @invariant Pure read; mints nothing; heap-free (stack arrays and the
///            slot's scratch arenas, every use inside a `ScratchScope`).
/// @see inductionHypothesisDemandedAt,
///      goalRuleDemanded,
///      IntegrationProcessor::bindRuleHeadToTarget,
///      RejectedSourceReplay::buildGatedOrCaseInstances,
///      RejectedSourceReplay::buildDemandedOrCaseInstances,
///      RejectedSourceReplay::buildWaitingInstances,
///      RejectedSourceReplay::revisitRejectedOrdis2.
bool CaseProcessor::goalRuleDemandedAt(const Memory& mb, StrSpan groundText, StrSpan validityName,
    ScratchArena& arena) {
    int64_t demandKey = 0;
    if (!lookupTemplateKey(mb.templateInterner, mb.nameMap, groundText, validityName, demandKey)) return false;
    const auto& demands = mb.overallHashMemory.admissionMapOrdis2;
    const int32_t id = demands.lookup(demandKey);
    if (id == 0) return false;
    const NameId scope = mb.nameMap.lookup(validityName);
    assert(scope != 0 && "goalRuleDemandedAt: a demand key's scope is interned");
    const int32_t chainN = mb.nameMap.ancLen(scope);
    constexpr int32_t kArity = ExecutionParameters::MAX_ARITY;
    constexpr int32_t kPremiseCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
    constexpr int32_t kVariableCap = ExecutionParameters::MAX_TYPED_VARIABLES;
    const bool demandNegated = groundText.ptr[0] == '!';
    const StrSpan demandOperator = extractExpressionSpan(groundText);
    StrSpan demandArgs[kArity];
    const int32_t demandArgN = getArgsSpans(groundText, demandArgs, kArity);
    ScratchArena& strings = workerStringScratch();
    const auto onChain = [&](NameId validity) -> bool {
        for (int32_t k = 0; k < chainN; ++k)
            if (mb.nameMap.ancAt(scope, k) == validity) return true;
        return false;
    };

    // The premises other than the demanded one compiled into `codes`:
    // non-equality operators must be interned; equality premises may have
    // predId == 0 when `"="` was never interned (tracked in `isEq`).
    // Variables live in `variables[0..variableN)` with values in `values`.
    Phase3CompiledAtom codes[kPremiseCap];
    bool isEq[kPremiseCap]{};
    bool matched[kPremiseCap]{};
    int32_t codeN = 0;
    StrSpan variables[kVariableCap + kArity];
    NameId values[kVariableCap]{};
    int32_t variableN = 0;
    const auto resolveArg = [&](const Phase3CompiledAtom& code, int32_t a) -> NameId {
        return code.argVar[a] < 0
            ? static_cast<NameId>(code.argFixed[a])
            : values[code.argVar[a]];
    };
    const auto readOtherPremises = [&](const StrSpan* premises, int32_t premiseN, int32_t demanded,
        const StrReplacement* pairs, int32_t pairN) -> bool {
        codeN = 0;
        variableN = 0;
        for (int32_t q = 0; q < premiseN; ++q) {
            if (q == demanded) continue;
            const ScratchString boundText = replaceKeysScratch(strings, premises[q], pairs, pairN);
            const StrSpan text(boundText);
            const bool negated = text.ptr[0] == '!';
            const StrSpan body = negated ? StrSpan(text.ptr + 1, text.len - 1) : text;
            if (body.len < 3 || body.ptr[0] != '('
                || std::memchr(body.ptr + 1, '(', static_cast<std::size_t>(body.len - 1)) != nullptr)
                return false;
            const StrSpan op = extractExpressionSpan(body);
            StrSpan args[kArity];
            const int32_t argN = getArgsSpans(body, args, kArity);
            const bool equality = !negated && equalSpans(op, StrSpan("=", 1));
            assert((!equality || argN == 2) && "goalRuleDemandedAt: an equality premise with another arity");
            if (equality && equalSpans(args[0], args[1])) continue;
            Phase3CompiledAtom code{};
            if (argN == 0) {
                const NameId opId = mb.nameMap.lookup(op);
                if (opId == 0) return false;
                code.predId = opId;
                code.arity = 0;
                code.negated = negated;
            } else {
                const auto internPred = [&](StrSpan tok) -> int32_t {
                    const NameId id = mb.nameMap.lookup(tok);
                    return (id == 0 && equality) ? -1 : static_cast<int32_t>(id);
                };
                const auto internFixed = [&](StrSpan tok) -> int32_t {
                    return static_cast<int32_t>(mb.nameMap.lookup(tok));
                };
                const int32_t varsBefore = variableN;
                const bool ok = phase3CompileAtom(body, negated, variables, variableN,
                    kVariableCap + kArity, internPred, internFixed, code);
                assert(variableN <= kVariableCap
                    && "goalRuleDemandedAt: a source rule exceeds the variable bound");
                if (!ok) {
                    return false;
                }
                for (int32_t v = varsBefore; v < variableN; ++v) values[v] = 0;
                if (code.predId < 0) code.predId = 0;
            }
            codes[codeN] = code;
            isEq[codeN] = equality;
            matched[codeN++] = false;
        }
        return true;
    };
    // Iterative backtracking search (D-1011: no recursion) using an explicit
    // undo stack over `values` so reflexive equality, one-bound equality (falling
    // back to statements only when `shared`), two-open equality skip, and the
    // `!shared` cut match the original semantics exactly.
    const auto search = [&](int32_t remainingAtStart) -> bool {
        struct Frame {
            int32_t pick;
            bool shared;
            bool scanStatements;
            int32_t statement;
            int32_t savedBindTop;
        };
        Frame frames[kPremiseCap + 1]{};
        int16_t bindStack[kVariableCap]{};
        int32_t bindTop = 0;
        const auto unbindTo = [&](int32_t mark) {
            while (bindTop > mark) values[bindStack[--bindTop]] = 0;
        };
        int32_t top = 0;
        int32_t remaining = remainingAtStart;
        bool entering = true;
        while (true) {
            if (entering) {
                if (remaining == 0) return true;
                int32_t pick = -1;
                int32_t pickOpen = kArity + 1;
                for (int32_t c = 0; c < codeN; ++c) {
                    if (matched[c]) continue;
                    const Phase3CompiledAtom& code = codes[c];
                    int32_t open = 0;
                    for (int32_t a = 0; a < code.arity; ++a) {
                        if (resolveArg(code, a) != 0) continue;
                        bool earlier = false;
                        for (int32_t b = 0; b < a && !earlier; ++b)
                            earlier = code.argVar[b] >= 0 && code.argVar[b] == code.argVar[a];
                        if (!earlier) ++open;
                    }
                    if (isEq[c] && open == 2) continue;
                    if (open < pickOpen) {
                        pick = c;
                        pickOpen = open;
                    }
                }
                if (pick < 0) return true;
                const Phase3CompiledAtom& code = codes[pick];
                bool shared = false;
                for (int32_t a = 0; a < code.arity && !shared; ++a) {
                    if (resolveArg(code, a) != 0) continue;
                    const int16_t varIdx = code.argVar[a];
                    for (int32_t c = 0; c < codeN && !shared; ++c) {
                        if (c == pick || matched[c]) continue;
                        for (int32_t b = 0; b < codes[c].arity && !shared; ++b)
                            shared = codes[c].argVar[b] == varIdx;
                    }
                }
                Frame& f = frames[top];
                f.pick = pick;
                f.shared = shared;
                f.scanStatements = true;
                f.statement = -1;
                f.savedBindTop = bindTop;
                matched[pick] = true;
                if (isEq[pick]) {
                    const NameId left = resolveArg(code, 0);
                    const NameId right = resolveArg(code, 1);
                    if (left != 0 && left == right) {
                        f.scanStatements = false;
                        assert(top + 1 <= kPremiseCap
                            && "goalRuleDemandedAt: the search deeper than the premise bound");
                        ++top;
                        --remaining;
                        continue;
                    }
                    if (left == 0 || right == 0) {
                        const int16_t v = code.argVar[left == 0 ? 0 : 1];
                        values[v] = (left == 0) ? right : left;
                        assert(bindTop < kVariableCap
                            && "goalRuleDemandedAt: variable bind stack overflow");
                        bindStack[bindTop++] = v;
                        assert(top + 1 <= kPremiseCap
                            && "goalRuleDemandedAt: the search deeper than the premise bound");
                        ++top;
                        --remaining;
                        continue;
                    }
                }
                entering = false;
            }
            Frame& f = frames[top];
            bool descended = false;
            if (f.scanStatements) {
                const Phase3CompiledAtom& code = codes[f.pick];
                for (++f.statement; f.statement < mb.intEncodedStatements.size(); ++f.statement) {
                    const IntEncodedExpr& s = mb.intEncodedStatements[f.statement];
                    if (s.nameId != static_cast<NameId>(code.predId)
                        || (s.negation != 0) != code.negated) continue;
                    assert(s.arity == code.arity
                        && "goalRuleDemandedAt: a statement of the premise's operator with another arity");
                    if (!onChain(s.validityId)
                        || mb.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr)
                        continue;
                    const int32_t mark = bindTop;
                    bool fits = true;
                    for (int32_t a = 0; a < code.arity && fits; ++a) {
                        const NameId value = resolveArg(code, a);
                        if (value != 0) {
                            fits = (s.argFullId[a] == value);
                        } else {
                            const int16_t v = code.argVar[a];
                            values[v] = s.argFullId[a];
                            assert(bindTop < kVariableCap
                                && "goalRuleDemandedAt: variable bind stack overflow");
                            bindStack[bindTop++] = v;
                        }
                    }
                    if (fits) {
                        assert(top + 1 <= kPremiseCap
                            && "goalRuleDemandedAt: the search deeper than the premise bound");
                        ++top;
                        --remaining;
                        entering = true;
                        descended = true;
                        break;
                    }
                    unbindTo(mark);
                }
            }
            if (descended) continue;
            unbindTo(f.savedBindTop);
            matched[f.pick] = false;
            if (top == 0) return false;
            --top;
            ++remaining;
            unbindTo(frames[top].savedBindTop);
            if (!frames[top].shared) frames[top].scanStatements = false;
        }
    };

    for (int32_t r = 0; r < demands.runLen(id); ++r) {
        ScratchScope frame(arena);
        int32_t length = 0;
        const char* bytes = demands.peekRecordBytes(id, r, length, arena);
        const int32_t source = AdmissionOrdis2ValueBlobView(bytes, length).sourceImplId();
        assert(source != 0 && "goalRuleDemandedAt: a demand record names its source rule");
        StrSpan premises[kPremiseCap];
        int32_t premiseN = 0;
        StrSpan head;
        ce::disintegrateImplicationSpans(mb.ruleInterner.decodeView(source), head,
            [&](StrSpan premise, const StrSpan*, int32_t) {
                assert(premiseN < kPremiseCap && "goalRuleDemandedAt: a source rule exceeds the premise bound");
                premises[premiseN++] = premise;
            });
        StrSpan headArgs[kArity];
        const int32_t headArgN = getArgsSpans(head, headArgs, kArity);
        bool ruleVariable = false;
        for (int32_t a = 0; a < headArgN && !ruleVariable; ++a)
            ruleVariable = !startsWithSpan(headArgs[a], "u_", 2);
        if (!ruleVariable) {
            // A head spelled in the block's names is the statement the rule
            // concludes.
            const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(arena, head);
            const NameId headId = mb.nameMap.lookup(StrSpan(clean));
            if (headId == 0) continue;
            for (int32_t k = 0; k < chainN; ++k) {
                if (mb.intToBeProved.lookup(packStatementKey(headId, mb.nameMap.ancAt(scope, k))) == 0)
                    continue;
                if (equalSpans(StrSpan(clean), groundText)) continue;
                return true;
            }
            continue;
        }
        // A head with a rule variable needs one instance of the rule: a
        // premise of the demand's shape is the demand, the head is a goal on
        // the chain, every other premise is known on the chain.
        for (int32_t p = 0; p < premiseN; ++p) {
            const StrSpan premise = premises[p];
            if ((premise.ptr[0] == '!') != demandNegated || !equalSpans(extractExpressionSpan(premise), demandOperator))
                continue;
            StrSpan premiseArgs[kArity];
            const int32_t premiseArgN = getArgsSpans(premise, premiseArgs, kArity);
            assert(premiseArgN == demandArgN && "goalRuleDemandedAt: a premise of the demand's operator with another arity");
            ScratchScope bindFrame(strings);
            // The demand's binding, then the goal's binding of the head
            // variables it left open.
            StrReplacement pairs[2 * kArity];
            int32_t bindN = 0;
            StrSpan open;
            if (!IntegrationProcessor::bindRuleHeadToTarget(premiseArgs, premiseArgN, demandArgs, demandArgN, -1,
                    /*targetUPrefixed=*/false, strings, pairs, bindN, open))
                continue;
            const ScratchString boundHead = replaceKeysScratch(strings, head, pairs, bindN);
            const StrSpan bound(boundHead);
            const bool boundNegated = bound.ptr[0] == '!';
            const StrSpan boundOperator = extractExpressionSpan(bound);
            StrSpan boundArgs[kArity];
            const int32_t boundArgN = getArgsSpans(bound, boundArgs, kArity);
            for (int32_t g = 1; g <= mb.intToBeProved.count(); ++g) {
                const StatementKey goalKey = Codec<StatementKey>::decode(mb.intToBeProved.keyAt(g));
                if (!onChain(goalKey.validity)) continue;
                const StrSpan goal = mb.nameMap.decodeView(goalKey.orig);
                if (equalSpans(goal, groundText)) continue;
                if ((goal.ptr[0] == '!') != boundNegated || !equalSpans(extractExpressionSpan(goal), boundOperator))
                    continue;
                StrSpan goalArgs[kArity];
                const int32_t goalArgN = getArgsSpans(goal, goalArgs, kArity);
                assert(goalArgN == boundArgN && "goalRuleDemandedAt: a goal of the head's operator with another arity");
                ScratchScope fitFrame(strings);
                int32_t fitN = 0;
                if (!IntegrationProcessor::bindRuleHeadToTarget(boundArgs, boundArgN, goalArgs, goalArgN, -1,
                        /*targetUPrefixed=*/false, strings, pairs + bindN, fitN, open))
                    continue;
                if (readOtherPremises(premises, premiseN, p, pairs, bindN + fitN) && search(codeN))
                    return true;
            }
        }
    }
    return false;
}

/// @brief Find an existing execution of a case at exactly the requested scope.
///
/// @details Compare assumptions using only the parent's visible equalities.
/// Live executions include queued seeds. Completed executions qualify only
/// when saved results cover the still-unknown goals of the innermost goal
/// scope on the common parent chain (D-549).
/// Ties use decoded scope order. Wiped parents and retiring live cases cannot
/// supply work; a completed case may survive its own runtime wipe.
/// @param body Resident owning block.
/// @param parent Minted common parent scope.
/// @param assumption Unwrapped case expression.
/// @param completed Select completed cases instead of live executions.
/// @return Matching case scope, or zero for a defined cache miss.
/// @invariant No sibling or child equality can identify two cases.
/// @see freezeResolvedOrBranches, reuseOrCase.
NameId CaseProcessor::commonOrCaseAt(Memory& body, NameId parent,
    StrSpan assumption, bool completed) {
    ScratchArena& arena = workerStringScratch();
    ScratchScope scratch(arena);
    assert(parent != 0);
    if (scopeClosedOrQueued(body, parent)) return 0;
    const StrSpan parentText = body.nameMap.decodeView(parent);
    int32_t noLevels = 0;
    const CanonicalForm wanted = canonicalizer.canonicalFormAtScope(
        assumption, parentText, body, arena, nullptr, noLevels, 0, true, false);
    const auto& cases = completed ? body.frozenOrBranches : body.orLiveBranches;
    NameId selected = 0;
    for (int32_t i = 1; i <= cases.count(); ++i) {
        const NameId candidate = cases.decode(i);
        if (body.nameMap.parentOf(candidate) != parent) continue;
        if (!completed && (body.frozenOrBranches.lookup(candidate) != 0
            || body.intValidityNamesToFilter.lookup(candidate) != 0
            || body.pendingDeadOrBranches.lookup(candidate) != 0
            || body.pendingWipeScopes.lookup(candidate) != 0)) continue;
        StrSpan signature, wrapped;
        assert(ScopeSyntax::classifyOrScopeView(body.nameMap, candidate, signature, wrapped)
            == OrScopeKind::Disintegration);
        ScratchScope candidateScratch(arena);
        const CanonicalForm existing = canonicalizer.canonicalFormAtScope(
            unwrapOrDisjunctSpan(wrapped), parentText, body,
            arena, nullptr, noLevels, 0, true, false);
        if (!equalSpans(wanted.text, existing.text)) continue;
        bool covered = true;
        if (completed) {
            // The goals a completed case resolved on: the innermost goal
            // scope of the common parent's chain (D-549).
            const NameId goalScope = StatementKnowledge::innermostGoalScope(body, parent);
            for (int32_t g = 1; g <= body.intToBeProved.count(); ++g) {
                const StatementKey goal = body.intToBeProved.decodeKey(g);
                if (goal.validity != goalScope) continue;
                if (StatementKnowledge::ancestorKnown(body, goal.orig, parent, true)) continue;
                if (body.lbMemory.closedOrGoalLevels.lookup(StatementKey{ goal.orig, candidate }) == 0)
                    covered = false;
            }
        }
        if (covered && (selected == 0 || compareSpans(body.nameMap.decodeView(candidate),
            body.nameMap.decodeView(selected)) < 0)) selected = candidate;
    }
    return selected;
}


/// @brief Collect exactly the parent equalities that identify two case assumptions.
///
/// @details A differing argument contributes the directed equality from the
/// destination argument to the source argument, together with that pair's
/// recorded derivation levels. Equal argument positions contribute nothing.
/// Repeated pairs are deduplicated. All evidence comes from the common parent's
/// complete class view; no history is read and no interner is minted.
/// @param body Resident owning block.
/// @param source Source case scope.
/// @param target Destination case at the same parent, with an equal assumption.
/// @param arena String arena retaining output equality text for the caller.
/// @param equalities Caller output buffer for directed equality expressions.
/// @param capacity Number of entries available in the output buffer.
/// @param levels Caller level buffer, ascending and unique, with capacity 256.
/// @param levelCount Current level count, extended by only the used equalities.
/// @return Number of directed equalities; zero for identical assumptions.
/// @invariant Unchanged arguments never add premise credit.
/// @see commonOrCaseAt, copySharedOrCaseHistory, reuseOrCase.
int32_t CaseProcessor::collectSharedOrCaseEqualities(Memory& body, NameId source,
    NameId target, ScratchArena& arena, StrSpan* equalities, int32_t capacity,
    int* levels, int32_t& levelCount) {
    const NameId parent = body.nameMap.parentOf(source);
    assert(parent != 0 && parent == body.nameMap.parentOf(target));
    StrSpan signature, sourceWrapped, targetWrapped;
    assert(ScopeSyntax::classifyOrScopeView(body.nameMap, source, signature, sourceWrapped)
        == OrScopeKind::Disintegration);
    assert(ScopeSyntax::classifyOrScopeView(body.nameMap, target, signature, targetWrapped)
        == OrScopeKind::Disintegration);
    const StrSpan sourceAssumption = unwrapOrDisjunctSpan(sourceWrapped);
    const StrSpan targetAssumption = unwrapOrDisjunctSpan(targetWrapped);
    if (equalSpans(sourceAssumption, targetAssumption)) return 0;
    assert(equalSpans(extractExpressionSpan(sourceAssumption), extractExpressionSpan(targetAssumption)));
    assert((sourceAssumption.ptr[0] == '!') == (targetAssumption.ptr[0] == '!'));
    StrSpan sourceArgs[ExecutionParameters::MAX_ARITY], targetArgs[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(sourceAssumption, sourceArgs, ExecutionParameters::MAX_ARITY);
    assert(count == getArgsSpans(targetAssumption, targetArgs, ExecutionParameters::MAX_ARITY));
    const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(parent);
    assert(bucket != 0 && "different shared assumptions require parent equality evidence");
    ScratchArena& general = workerGenScratch();
    ScratchScope scratch(general);
    NameId fromIds[ExecutionParameters::MAX_ARITY], toIds[ExecutionParameters::MAX_ARITY];
    int32_t used = 0;
    for (int32_t j = 0; j < count; ++j) {
        if (equalSpans(sourceArgs[j], targetArgs[j])) continue;
        const NameId from = body.nameMap.lookup(targetArgs[j]);
        const NameId to = body.nameMap.lookup(sourceArgs[j]);
        assert(from != 0 && to != 0);
        bool repeated = false;
        for (int32_t k = 0; k < used; ++k)
            repeated = repeated || (fromIds[k] == from && toIds[k] == to);
        if (repeated) continue;
        mergePairClassLevels(body, bucket, from, to, general, levels, levelCount);
        assert(used < capacity && used < ExecutionParameters::MAX_ARITY);
        equalities[used] = formatBinaryEqualityScratch(arena, targetArgs[j], sourceArgs[j], /*negated=*/false);
        fromIds[used] = from; toIds[used] = to; ++used;
    }
    assert(used > 0);
    return used;
}

/// @brief Write a cohort's own proof history for a reused case derivation.
///
/// @details Copy, from the completed source's scoped history, the rows the
/// reused goal results depend on, with one structural prefix substitution.
/// The roots are the results `reuseOrCase` hands the destination: each current
/// goal of the parent's innermost goal scope that the parent does not know, at
/// the source scope, with its support fact and support equalities when they
/// lie under the source. Every row of a reached key is copied and every
/// dependency under the source is followed; a row no supplied result depends
/// on documents nothing for the destination and is not copied
/// (D-883). Parent evidence remains at its
/// original scope. Replace the source case assumption by the destination
/// cohort's own OR source and, for parent-equal assumptions, an explicit
/// equality bridge. This function writes documentation only; no inference or
/// scheduling reads its results.
/// @param body Resident block containing both named cases.
/// @param source Completed case scope.
/// @param target Destination cohort's case scope, at the same parent.
/// @return Nothing.
/// @invariant Every exported case retains the existing verifier contract: the
///            destination holds the complete derivation of every result it
///            supplies.
/// @see reuseOrCase, ProofHistory::findEqualityCiteScope.
void CaseProcessor::copySharedOrCaseHistory(Memory& body, NameId source, NameId target) {
    assert(source != target && body.nameMap.parentOf(source) == body.nameMap.parentOf(target));
    ScratchArena& arena = workerStringScratch();
    ScratchArena& general = workerGenScratch();
    ScratchScope scratch(arena);
    ScratchScope generalScratch(general);
    const auto hold = [&](StrSpan text) {
        return StrSpan(ScratchString::copyFrom(arena, text.ptr, text.len));
    };
    const StrSpan sourceText = hold(body.nameMap.decodeView(source));
    const StrSpan targetText = hold(body.nameMap.decodeView(target));
    const StrSpan parent = hold(body.nameMap.decodeView(body.nameMap.parentOf(source)));
    StrSpan sourceSignature, sourceWrapped, targetSignature, targetWrapped;
    assert(ScopeSyntax::classifyOrScopeView(body.nameMap, source, sourceSignature, sourceWrapped)
        == OrScopeKind::Disintegration);
    assert(ScopeSyntax::classifyOrScopeView(body.nameMap, target, targetSignature, targetWrapped)
        == OrScopeKind::Disintegration);
    sourceSignature = hold(sourceSignature); sourceWrapped = hold(sourceWrapped);
    targetSignature = hold(targetSignature); targetWrapped = hold(targetWrapped);
    const StrSpan sourceAssumption = unwrapOrDisjunctSpan(sourceWrapped);
    const StrSpan targetAssumption = unwrapOrDisjunctSpan(targetWrapped);
    const auto underSource = [&](StrSpan scope) {
        return equalSpans(scope, sourceText) || (scope.len > sourceText.len
            && std::memcmp(scope.ptr, sourceText.ptr, sourceText.len) == 0
            && startsWithSpan(StrSpan(scope.ptr + sourceText.len, scope.len - sourceText.len),
                "_boundary_", 10));
    };
    const auto remap = [&](StrSpan scope) {
        if (!underSource(scope)) return scope;
        const int32_t length = targetText.len + scope.len - sourceText.len;
        char* bytes = arena.allocBytes(length);
        std::memcpy(bytes, targetText.ptr, targetText.len);
        std::memcpy(bytes + targetText.len, scope.ptr + sourceText.len, scope.len - sourceText.len);
        return StrSpan(bytes, length);
    };
    const int cap = maxOriginsCap();
    // The goal closure: the history keys under the source that the reused
    // results depend on (D-883). Both containers
    // live on the general scratch arena until the function returns.
    DirtyState closureDirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<int64_t>> closure(&general, &closureDirty);
    closure.resetToFresh();
    PagedVector<int64_t> frontier(&general, &closureDirty);
    // A key without history (a goal reached only through its support fact)
    // adds nothing to the closure.
    const auto reach = [&](int64_t key) {
        if (body.exprOriginMap.lookup(key) == 0 || closure.lookup(key) != 0) return;
        closure.mint(key);
        frontier.push_back(key);
    };
    const auto reachStatement = [&](NameId expression, NameId scope) {
        const StrSpan scopeText = body.nameMap.decodeView(scope);
        if (!underSource(scopeText)) return;
        const int32_t expressionId = body.originInterner.lookup(body.nameMap.decodeView(expression));
        const int32_t scopeId = body.originInterner.lookup(scopeText);
        if (expressionId != 0 && scopeId != 0) reach(packOriginKey(expressionId, scopeId));
    };
    const NameId parentId = body.nameMap.parentOf(source);
    const NameId goalScope = StatementKnowledge::innermostGoalScope(body, parentId);
    const int32_t goalCount = body.intToBeProved.count();
    for (int32_t g = 1; g <= goalCount; ++g) {
        const StatementKey goal = body.intToBeProved.decodeKey(g);
        if (goal.validity != goalScope) continue;
        if (StatementKnowledge::ancestorKnown(body, goal.orig, parentId, true)) continue;
        reachStatement(goal.orig, source);
        const StatementKey from{ goal.orig, source };
        const int64_t* support = body.lbMemory.orSupportFacts.find(from);
        if (support == nullptr) continue;
        const StatementKey fact = Codec<StatementKey>::decode(*support);
        reachStatement(fact.orig, fact.validity);
        const int32_t equalities = body.lbMemory.orSupportEqualities.lookup(from);
        const int32_t equalityN = equalities != 0 ? body.lbMemory.orSupportEqualities.runLen(equalities) : 0;
        for (int32_t j = 0; j < equalityN; ++j) {
            const StatementKey eq = Codec<StatementKey>::decode(
                body.lbMemory.orSupportEqualities.valueAt(equalities, j));
            reachStatement(eq.orig, eq.validity);
        }
    }
    for (int32_t i = 0; i < frontier.size(); ++i) {
        const int32_t row = body.exprOriginMap.lookup(frontier[i]);
        const int32_t lineCount = body.exprOriginMap.runLen(row);
        for (int32_t line = 0; line < lineCount; ++line) {
            int32_t length = 0;
            const char* bytes = body.exprOriginMap.peekRecordBytes(row, line, length, general);
            char saved[ExecutionParameters::kMaxOriginBlobBytes];
            assert(length <= static_cast<int32_t>(sizeof(saved)));
            std::memcpy(saved, bytes, length);
            const IdOriginBlobView origin = viewIdOriginBlob(saved, length);
            for (int32_t j = 0; j < origin.depN; ++j) {
                ScratchScope dependencyScratch(arena);
                const int64_t dependency = idOriginDepAt(origin, j);
                const int32_t scopeId = static_cast<int32_t>(dependency & 0xFFFFFFFFLL);
                // The origin interner packs key prefixes: only a caller-owned copy is readable.
                if (underSource(body.originInterner.copyView(scopeId, arena))) reach(dependency);
            }
        }
    }
    const int32_t originalCount = body.exprOriginMap.count();
    for (int32_t row = 1; row <= originalCount; ++row) {
        if (closure.lookup(body.exprOriginMap.decodeKey(row)) == 0) continue;
        ScratchScope rowScratch(arena);
        StrSpan expression, validity;
        decodeOriginKeyCopy(body.exprOriginMap.decodeKey(row), body.originInterner,
            expression, validity, arena);
        assert(underSource(validity) && "the goal closure holds only keys under the source case");
        const StrSpan destination = remap(validity);
        const int32_t lineCount = body.exprOriginMap.runLen(row);
        for (int32_t line = 0; line < lineCount; ++line) {
            ScratchScope lineScratch(arena);
            int32_t length = 0;
            const char* bytes = body.exprOriginMap.peekRecordBytes(row, line, length, general);
            char saved[ExecutionParameters::kMaxOriginBlobBytes];
            assert(length <= static_cast<int32_t>(sizeof(saved)));
            std::memcpy(saved, bytes, length);
            const IdOriginBlobView origin = viewIdOriginBlob(saved, length);
            if (equalSpans(validity, sourceText)
                && static_cast<OriginTag>(origin.tag) == OriginTag::orDisintegration) {
                assert(equalSpans(expression, sourceAssumption));
                continue;
            }
            OriginDep dependencies[ExecutionParameters::kMaxOriginDeps];
            assert(origin.depN <= ExecutionParameters::kMaxOriginDeps);
            for (int32_t j = 0; j < origin.depN; ++j) {
                StrSpan text, scope;
                decodeOriginKeyCopy(idOriginDepAt(origin, j), body.originInterner,
                    text, scope, arena);
                dependencies[j] = { text, remap(scope) };
            }
            addOriginEncoded(body.exprOriginMap, body.originInterner, expression,
                destination, static_cast<OriginTag>(origin.tag), dependencies, origin.depN, cap);
        }
    }
    const OriginDep seed{ targetSignature, parent };
    addOriginEncoded(body.exprOriginMap, body.originInterner, targetAssumption,
        targetText, OriginTag::orDisintegration, &seed, 1, cap);
    if (!equalSpans(sourceAssumption, targetAssumption)) {
        int levels[256]; int32_t count = 0;
        StrSpan equalities[ExecutionParameters::kMaxOriginDeps - 1];
        const int32_t equalityCount = collectSharedOrCaseEqualities(body, source, target,
            arena, equalities, ExecutionParameters::kMaxOriginDeps - 1, levels, count);
        OriginDep dependencies[ExecutionParameters::kMaxOriginDeps];
        dependencies[0] = { targetAssumption, targetText };
        for (int32_t j = 0; j < equalityCount; ++j) {
            const StrSpan cite = proofHistory.findEqualityCiteScope(body, equalities[j], parent);
            dependencies[j + 1] = { equalities[j], hold(cite) };
        }
        addOriginEncoded(body.exprOriginMap, body.originInterner, sourceAssumption,
            targetText, OriginTag::equality1, dependencies, equalityCount + 1, cap);
    }
}

/// @brief Reuse a completed case without creating a second runtime subtree.
///
/// @details Save the destination's goal contributions and derivation levels,
/// including the parent equalities identifying the case. The destination
/// cohort adds its own OR-source levels only at convergence.
/// Equality-supported goals retain their actual fact and equality evidence.
/// Each contribution enters ordinary cohort convergence; the destination is
/// frozen before booking so it can never become a live inference branch.
/// @param body Resident owning block.
/// @param source Completed execution at the common parent.
/// @param target Newly named destination case at that same parent.
/// @return Nothing.
/// @invariant Reuse never imports a sibling assumption or reads history to prove a goal.
/// @see copySharedOrCaseHistory, commonOrCaseAt, ordisMerge.
void CaseProcessor::reuseOrCase(Memory& body, NameId source, NameId target) {
    assert(source != target && body.frozenOrBranches.lookup(source) != 0);
    const NameId parent = body.nameMap.parentOf(source);
    assert(parent == body.nameMap.parentOf(target));
    ScratchArena& arena = workerStringScratch();
    ScratchScope scratch(arena);
    const auto hold = [&](StrSpan text) {
        return StrSpan(ScratchString::copyFrom(arena, text.ptr, text.len));
    };
    const StrSpan sourceText = hold(body.nameMap.decodeView(source));
    const StrSpan targetText = hold(body.nameMap.decodeView(target));
    const StrSpan parentText = hold(body.nameMap.decodeView(parent));
    const auto remapScope = [&](NameId scope) {
        if (!body.nameMap.ancContains(scope, source)) return scope;
        const StrSpan text = body.nameMap.decodeView(scope);
        const int32_t length = targetText.len + text.len - sourceText.len;
        char* buffer = arena.allocBytes(length);
        std::memcpy(buffer, targetText.ptr, targetText.len);
        std::memcpy(buffer + targetText.len, text.ptr + sourceText.len, text.len - sourceText.len);
        return body.nameMap.encode(StrSpan(buffer, length));
    };
    int sharedLevels[256]; int32_t sharedCount = 0;
    StrSpan equalities[ExecutionParameters::kMaxOriginDeps - 1];
    collectSharedOrCaseEqualities(body, source, target, arena, equalities,
        ExecutionParameters::kMaxOriginDeps - 1, sharedLevels, sharedCount);
    if (parameters.trackHistory) copySharedOrCaseHistory(body, source, target);
    body.frozenOrBranches.mint(target);
    body.pendingWipeScopes.mint(target);
    const int32_t goalCount = body.intToBeProved.count();
    // The goals the completed source resolved on (D-549).
    const NameId goalScope = StatementKnowledge::innermostGoalScope(body, parent);
    for (int32_t g = 1; g <= goalCount; ++g) {
        const StatementKey goal = body.intToBeProved.decodeKey(g);
        if (goal.validity != goalScope) continue;
        if (StatementKnowledge::ancestorKnown(body, goal.orig, parent, true)) continue;
        const StatementKey from{ goal.orig, source }, to{ goal.orig, target };
        const int32_t saved = body.lbMemory.closedOrGoalLevels.lookup(from);
        assert(saved != 0 && "completed shared case must cover every outstanding chain goal");
        int levels[256]; int32_t count = 0;
        for (int32_t j = 0; j < sharedCount; ++j)
            if (sharedLevels[j] >= 0) count = insertLevelSorted(levels, count, sharedLevels[j], 256);
        for (int32_t j = 0; j < body.lbMemory.closedOrGoalLevels.runLen(saved); ++j) {
            const int level = body.lbMemory.closedOrGoalLevels.valueAt(saved, j);
            if (level >= 0) count = insertLevelSorted(levels, count, level, 256);
        }
        if (count == 0) levels[count++] = -1;
        body.lbMemory.closedOrGoalLevels.assignSet(to, levels, count);
        const int64_t* support = body.lbMemory.orSupportFacts.find(from);
        if (support != nullptr) {
            const StatementKey fact = Codec<StatementKey>::decode(*support);
            const NameId scope = remapScope(fact.validity);
            body.lbMemory.orSupportFacts.upsert(to, packStatementKey(fact.orig, scope));
            // The bridging equalities exist only for the history row; a block
            // proving without history booked none.
            const int32_t equalities = parameters.trackHistory
                ? body.lbMemory.orSupportEqualities.lookup(from) : 0;
            assert((equalities != 0) == parameters.trackHistory);
            const int32_t n = parameters.trackHistory
                ? body.lbMemory.orSupportEqualities.runLen(equalities) : 0;
            for (int32_t j = 0; j < n; ++j) {
                const StatementKey eq = Codec<StatementKey>::decode(
                    body.lbMemory.orSupportEqualities.valueAt(equalities, j));
                const NameId at = remapScope(eq.validity);
                body.lbMemory.orSupportEqualities.insertSorted(to, packStatementKey(eq.orig, at),
                    [&](int64_t a, int64_t b) {
                        const StatementKey x = Codec<StatementKey>::decode(a), y = Codec<StatementKey>::decode(b);
                        const int order = compareSpans(body.nameMap.decodeView(x.orig), body.nameMap.decodeView(y.orig));
                        return order != 0 ? order < 0 : compareSpans(body.nameMap.decodeView(x.validity), body.nameMap.decodeView(y.validity)) < 0;
                    });
            }
        }
        const StrSpan expression = hold(body.nameMap.decodeView(goal.orig));
        ordisMerge(expression, targetText, levels, count, body);
    }
}

/// @brief Join the table facts of one scope that share a variable into
///        one table, before any of them releases a case.
///
/// @details
/// Collects the staged cohorts whose source is a finite table fact with
/// every case still pending, groups those of one parent scope that share an
/// argument outside the block's anchor arguments, and handles each group of
/// two or more: the group key is built, its registry entry read; without an
/// entry the key is requested and the cohorts are staged again; with the
/// entry "no join" the cohorts are left to the drain; with a needed
/// inequality still unknown the cohorts are staged again; when the joined
/// table is, text for text, one of the group's own tables, nothing is
/// deposited, that table keeps its pending cases, its level rows and its
/// entry in @p cids, and only the other tables lose their pending cases
/// (D-923); otherwise the joined table is
/// deposited through `sameIterationInternalMail` with the unconditional
/// case-split signal, its levels and its `table join` history row, and the
/// group's cohorts lose their pending cases (D-807).
///
/// @param body    The block whose release inbox is drained.
/// @param cids    The staged cohort ids in drain order; handled entries
///                become 0, except the entry of a table that is its group's
///                join.
/// @param stagedN Number of staged cohorts.
/// @param sArena  The drain's string scratch arena.
/// @return The number of joined tables deposited (a group whose join is one
///         of its own tables deposits none).
/// @invariant Heap-free: candidates, arguments, keys and dependency lists
///            live in stack arrays, copied texts on @p sArena.
/// @see drainPendingOrReleases, StructuralCompiler::buildTableJoin.
int32_t CaseProcessor::joinTableCohorts(Memory& body, int32_t* cids, int32_t stagedN, ScratchArena& sArena) {
    struct Candidate { int32_t index; int32_t cid; int32_t parentKey; NameId parentId; StrSpan signature; int32_t group; };
    Candidate candidates[kMaxTableJoinCandidates];
    int32_t candidateN = 0;
    for (int32_t ci = 0; ci < stagedN && candidateN < kMaxTableJoinCandidates; ++ci) {
        const int32_t cid = cids[ci];
        if (cid == 0) continue;
        const int32_t countRow = body.orDisjunctCount.lookup(cid);
        if (countRow == 0) continue;
        const int32_t pendingRow = body.orPendingBranches.lookup(cid);
        if (pendingRow == 0) continue;
        // A cohort that released a case keeps its own case split.
        if (body.orPendingBranches.runLen(pendingRow) != body.orDisjunctCount.valueAt(countRow)) continue;
        const LbStatePairKey cohort = decodeOrCohortIds(body.lbStateInterner, cid);
        const StrSpan signatureView = body.lbStateInterner.decodeView(static_cast<int32_t>(cohort.low));
        if (!definitions.staticImage().isFiniteTable(signatureView)) continue;
        const StrSpan parentView = body.lbStateInterner.decodeView(static_cast<int32_t>(cohort.high));
        const NameId parentId = body.nameMap.lookup(parentView);
        assert(parentId != 0 && "joinTableCohorts: a cohort's parent scope is interned");
        if (isScopeFilteredOrPendingWipeAncestor(body, parentId)) continue;
        const ScratchString signature = ScratchString::copyFrom(sArena, signatureView.ptr, signatureView.len);
        candidates[candidateN] = Candidate{ ci, cid, static_cast<int32_t>(cohort.high), parentId, StrSpan(signature), candidateN };
        ++candidateN;
    }
    if (candidateN < 2) return 0;

    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    const int32_t anchorArgN = collectAnchorArgs(body, anchorArgs, ExecutionParameters::MAX_ARITY);
    const auto isAnchor = [&](const StrSpan& name) {
        for (int32_t i = 0; i < anchorArgN; ++i) if (equalSpans(anchorArgs[i], name)) return true;
        return false;
    };
    // Groups: candidates of one parent scope that share a non-anchor
    // argument, closed transitively (the smallest candidate number names
    // the group).
    for (bool changed = true; changed;) {
        changed = false;
        for (int32_t a = 0; a < candidateN; ++a) for (int32_t b = a + 1; b < candidateN; ++b) {
            if (candidates[a].group == candidates[b].group || candidates[a].parentKey != candidates[b].parentKey) continue;
            StrSpan argsA[ExecutionParameters::MAX_ARITY], argsB[ExecutionParameters::MAX_ARITY];
            const int32_t nA = getArgsSpans(candidates[a].signature, argsA, ExecutionParameters::MAX_ARITY);
            const int32_t nB = getArgsSpans(candidates[b].signature, argsB, ExecutionParameters::MAX_ARITY);
            bool shared = false;
            for (int32_t i = 0; i < nA && !shared; ++i) {
                if (isAnchor(argsA[i])) continue;
                for (int32_t j = 0; j < nB && !shared; ++j) shared = equalSpans(argsA[i], argsB[j]);
            }
            if (!shared) continue;
            const int32_t low = std::min(candidates[a].group, candidates[b].group);
            const int32_t high = std::max(candidates[a].group, candidates[b].group);
            for (int32_t c = 0; c < candidateN; ++c) if (candidates[c].group == high) candidates[c].group = low;
            changed = true;
        }
    }

    const int historyCap = maxOriginsCap();
    int32_t joinedN = 0;
    for (int32_t group = 0; group < candidateN; ++group) {
        int32_t members[kMaxTableJoinCandidates];
        int32_t memberN = 0;
        for (int32_t c = 0; c < candidateN; ++c) if (candidates[c].group == group) members[memberN++] = c;
        if (memberN < 2) continue;
        std::sort(members, members + memberN, [&](int32_t a, int32_t b) {
            return compareSpans(candidates[a].signature, candidates[b].signature) < 0;
        });
        const auto hold = [&]() {
            for (int32_t m = 0; m < memberN; ++m) {
                body.pendingOrReleases.mint(candidates[members[m]].cid);
                cids[candidates[members[m]].index] = 0;
            }
        };

        // 1. The key: tables in text order, arguments numbered by first
        //    appearance, then the anchor numbers.
        StrSpan names[kMaxTableJoinArguments];
        int32_t nameN = 0;
        char key[CompiledDefinitionRegistry::kMaxTableJoinKeyBytes];
        int32_t keyLen = 0;
        const auto put = [&](const char* bytes, int32_t n) {
            assert(keyLen + n <= CompiledDefinitionRegistry::kMaxTableJoinKeyBytes
                && "joinTableCohorts: a table-join key longer than kMaxTableJoinKeyBytes");
            std::memcpy(key + keyLen, bytes, static_cast<std::size_t>(n));
            keyLen += n;
        };
        for (int32_t m = 0; m < memberN; ++m) {
            const StrSpan signature = candidates[members[m]].signature;
            const StrSpan op = extractExpressionSpan(signature);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(signature, args, ExecutionParameters::MAX_ARITY);
            put("(", 1); put(op.ptr, op.len); put("[", 1);
            for (int32_t i = 0; i < argN; ++i) {
                int32_t number = 0;
                for (int32_t k = 0; k < nameN && number == 0; ++k) if (equalSpans(names[k], args[i])) number = k + 1;
                if (number == 0) {
                    assert(nameN < kMaxTableJoinArguments
                        && "joinTableCohorts: a group of tables with more than kMaxTableJoinArguments arguments");
                    names[nameN++] = args[i];
                    number = nameN;
                }
                char digits[16];
                if (i > 0) put(",", 1);
                put(digits, writeDecimalDigits(digits, number));
            }
            put("])", 2);
        }
        put("|", 1);
        bool firstAnchor = true;
        for (int32_t k = 0; k < nameN; ++k) {
            if (!isAnchor(names[k])) continue;
            char digits[16];
            if (!firstAnchor) put(",", 1);
            put(digits, writeDecimalDigits(digits, k + 1));
            firstAnchor = false;
        }
        const StrSpan keySpan(key, keyLen);

        // 2. to 4. The entry decides: ask and wait, leave alone, wait for an
        //    inequality, or join.
        const StaticTableJoinEntry* entry = definitions.staticImage().tableJoin(keySpan);
        if (entry == nullptr) {
            definitions.requestTableJoin(keySpan);
            hold();
            continue;
        }
        if (entry->compact.empty()) continue;
        assert(entry->arity == nameN && "joinTableCohorts: the entry's argument count is the key's");

        const NameId parentId = candidates[members[0]].parentId;
        const auto knowingScope = [&](NameId expression) -> NameId {
            const int32_t depth = body.nameMap.ancLen(parentId);
            for (int32_t k = 0; k < depth; ++k) {
                const NameId scope = body.nameMap.ancAt(parentId, k);
                if (body.intKnownStatements.find(StatementKey{ expression, scope }) != nullptr) return scope;
            }
            return 0;
        };
        constexpr int32_t kMaxDependencies = kMaxTableJoinCandidates + 16;
        NameId depExpression[kMaxDependencies];
        NameId depScope[kMaxDependencies];
        int32_t depN = 0;
        bool licensed = true;
        for (int32_t m = 0; m < memberN; ++m) {
            const NameId expression = body.nameMap.lookup(candidates[members[m]].signature);
            const NameId scope = expression != 0 ? knowingScope(expression) : 0;
            assert(scope != 0 && "joinTableCohorts: a cohort's table is known at its parent scope or above");
            depExpression[depN] = expression; depScope[depN] = scope; ++depN;
        }
        assert(static_cast<int32_t>(entry->needed.size()) <= 16
            && "joinTableCohorts: a join needs more than sixteen inequalities");
        for (const StaticIntPair& pair : entry->needed) {
            const StrSpan sides[2] = { names[pair.first - 1], names[pair.second - 1] };
            NameId scope = 0, expression = 0;
            for (int32_t order = 0; order < 2 && scope == 0; ++order) {
                const StrSpan left = sides[order], right = sides[1 - order];
                const StrSpan inequality = formatBinaryEqualityScratch(sArena, left, right, /*negated=*/true);
                expression = body.nameMap.lookup(inequality);
                scope = expression != 0 ? knowingScope(expression) : 0;
            }
            if (scope == 0) { licensed = false; break; }
            depExpression[depN] = expression; depScope[depN] = scope; ++depN;
        }
        if (!licensed) {
            hold();
            continue;
        }

        // 5. The joined table: the entry's compact with the group's
        //    arguments for the placeholders tj<number>.
        const StrSpan pattern(entry->compact);
        int32_t joinedLen = 0;
        char* joinedBytes = nullptr;
        for (int32_t pass = 0; pass < 2; ++pass) {
            if (pass == 1) joinedBytes = sArena.allocBytes(joinedLen);
            int32_t at = 0;
            for (int32_t i = 0; i < pattern.len;) {
                const bool boundary = i > 0 && (pattern[i - 1] == '[' || pattern[i - 1] == ',');
                if (boundary && i + 2 < pattern.len && pattern[i] == 't' && pattern[i + 1] == 'j'
                    && pattern[i + 2] >= '0' && pattern[i + 2] <= '9') {
                    int32_t number = 0;
                    i += 2;
                    while (i < pattern.len && pattern[i] >= '0' && pattern[i] <= '9') number = number * 10 + (pattern[i++] - '0');
                    assert(number >= 1 && number <= nameN && "joinTableCohorts: a placeholder outside the key's arguments");
                    const StrSpan name = names[number - 1];
                    if (joinedBytes != nullptr) std::memcpy(joinedBytes + at, name.ptr, static_cast<std::size_t>(name.len));
                    at += name.len;
                } else {
                    if (joinedBytes != nullptr) joinedBytes[at] = pattern[i];
                    ++at; ++i;
                }
            }
            if (pass == 0) joinedLen = at;
            assert(at == joinedLen && "joinTableCohorts: the joined table fills its buffer exactly");
        }
        const StrSpan joined(joinedBytes, joinedLen);

        // The group's tables other than member `keep` (-1: none) never
        // release a case: their pending cases and level rows leave, their
        // count rows stay, so a later deposit of such a table opens no new
        // cohort.
        const auto retire = [&](int32_t keep) {
            body.mutatedThisBurst = true;
            for (int32_t m = 0; m < memberN; ++m) {
                if (m == keep) continue;
                const int32_t cid = candidates[members[m]].cid;
                body.orPendingBranches.eraseSet(cid);
                body.orPendingLevels.eraseSet(cid);
                cids[candidates[members[m]].index] = 0;
            }
        };
        // A join that is, text for text, one of the group's own tables is
        // that table: nothing is deposited (it is already a statement, and a
        // known statement opens no cohort), and it keeps its pending cases,
        // its level rows and its entry in cids, so it releases its case in
        // this drain.
        int32_t kept = -1;
        for (int32_t m = 0; m < memberN && kept < 0; ++m)
            if (equalSpans(joined, candidates[members[m]].signature)) kept = m;
        if (kept >= 0) {
            retire(kept);
            continue;
        }

        const StrSpan parentView = body.nameMap.decodeView(parentId);
        const ScratchString parentName = ScratchString::copyFrom(sArena, parentView.ptr, parentView.len);

        // Levels: the union over the dependencies; the non-derived tier -1
        // stays only when no dependency has a real level.
        int levels[256];
        int32_t levelN = 0;
        OriginDep deps[kMaxDependencies];
        for (int32_t d = 0; d < depN; ++d) {
            const StrSpan expressionView = body.nameMap.decodeView(depExpression[d]);
            const ScratchString expression = ScratchString::copyFrom(sArena, expressionView.ptr, expressionView.len);
            const StrSpan scopeView = body.nameMap.decodeView(depScope[d]);
            const ScratchString scope = ScratchString::copyFrom(sArena, scopeView.ptr, scopeView.len);
            deps[d] = OriginDep{ StrSpan(expression), StrSpan(scope) };
            const int32_t levelsId = lookupStatementLevels(body.intStatementLevelsMap, body.nameMap,
                StrSpan(expression), StrSpan(scope));
            assert(levelsId != 0 && "joinTableCohorts: a known statement has a levels row");
            int run[256];
            const int32_t runN = coldIntRunAt(body.intStatementLevelsMap, levelsId, run, 256);
            for (int32_t r = 0; r < runN; ++r) {
                levelN = insertLevelSorted(levels, levelN, run[r], 256);
            }
        }
        assert(levelN >= 1 && "joinTableCohorts: the joined table has a levels row");
        levelN = stripNegativeLevelsInPlace(levels, levelN, /*keepNonDerivedFallback=*/true);

        insertInternalStatement(body.sameIterationInternalMail, body.nameMap, joined, StrSpan(parentName),
            levels, levelN);
        setInternalDisintegrationSignal(body.sameIterationInternalMail, body.nameMap, joined,
            StrSpan(parentName), /*dnd=*/false, /*aod=*/true, /*iteration=*/-1);
        if (parameters.trackHistory) {
            addOriginEncoded(body.exprOriginMap, body.originInterner, joined, StrSpan(parentName),
                OriginTag::tableJoin, deps, depN, historyCap);
            body.addMailOutOrigin(joined, StrSpan(parentName), OriginTag::tableJoin, deps, depN, historyCap);
            addInternalMailOrigin(body.sameIterationInternalMail, body.originInterner, joined,
                StrSpan(parentName), OriginTag::tableJoin, deps, depN, historyCap);
        }
        retire(-1);
        ++joinedN;
    }
    return joinedN;
}

/// @brief End-of-burst release drain of the sequenced
        ///        or-disintegration cohorts — mint the next pending branch of
        ///        every cohort whose live branch resolved this burst.
        ///
        /// @details
        /// Consumes `Memory::pendingOrReleases` (staged by the cohort
        /// bootstrap in `disintegrateExprCore2` — the INITIAL release, since
        /// the bootstrap itself may not touch the mail channel being
        /// drained around it; by `ordisMerge`'s goal probe when a
        /// branch-scope deposit matches a `toBeProved` goal on the branch's
        /// parent chain; and by `drainDeadOrBranches` when a live branch
        /// retires refuted). Per staged cohort, in decoded cohort-identity
        /// order (parent bytes, then signature bytes — I-84):
        ///
        /// 1. **Defined skips.** No `orDisjunctCount` row (the cohort retired
        ///    wholesale — a stale staging), no `orPendingBranches` row
        ///    (nothing left to release), or the cohort's parent scope sits in
        ///    `intValidityNamesToFilter` (a retired region — the queue is
        ///    left untouched).
        /// 2. **Wait or reuse.** An unfired induction ancestor parks the
        ///    release, except for a cohort in `LbMemory::hypothesisOrCohorts`
        ///    (opened by the induction hypothesis's missing expression,
        ///    D-575), whose cases release beneath it.
        ///    Any live same-parent case contained in the remaining
        ///    cohort blocks the whole cohort, irrespective of rank. Completed
        ///    shared cases contribute their saved results and own scoped proof.
        /// 3. **Rank.** The pending disjuncts are re-ranked by
        ///    `pickTopOrDisjunct` over their clean forms plus the LB's anchor
        ///    arguments (`collectAnchorArgs`) — the release order is a pure
        ///    function of the remaining set, never stored.
        /// 4. **Release.** The top-ranked disjunct's branch scope name
        ///    `<parent>_boundary_ordis_<orSig>_(<disjunct>)` is built on the
        ///    string tier; the seed statement plus its `or disintegration`
        ///    origin ride `sameIterationInternalMail` (the `ordisMerge`
        ///    promotion channel) as a level-free hypothetical assumption;
        ///    `orPendingLevels` supplies this cohort's source levels at convergence, so the next absorb runs the seed through
        ///    the full kernel pipeline — a compound disjunct decomposes there
        ///    like any deposited statement.
        /// 5. **Queue update.** The released disjunct leaves
        ///    `orPendingBranches` (erase + reinsert through the canonical
        ///    doors); `orPendingLevels` stays until the cohort retires.
        ///    One release or reuse per staged cohort per burst.
        ///
        /// Runs in `standardProcessing` between `drainDeadOrBranches` (so a
        /// refuted live branch releases its successor in the same burst) and
        /// the `pendingWipeScopes` drain. Heap-free (Rule 28): the cohort
        /// snapshot rides the gen-scratch tier, the branch-validity strings
        /// the string tier, both reclaimed at exit.
        ///
        /// @param memoryBlock The LB whose release inbox is drained (its
        ///                    containers are resident — the drain runs inside
        ///                    the LB's own burst).
        /// @invariant A block without explicit goals or active contradiction
        ///            work releases nothing; its staging drops.
        /// @invariant At most one branch is released per cohort per burst;
        ///            the staged-cohort processing order and the released
        ///            disjunct are pure functions of container content.
        /// @see Memory::pendingOrReleases, Memory::orPendingBranches,
        ///      Memory::orPendingLevels, pickTopOrDisjunct,
        ///      collectAnchorArgs, ordisMerge, drainDeadOrBranches.
void CaseProcessor::drainPendingOrReleases(Memory& body) {
    const int32_t stagedN = body.pendingOrReleases.count();
    if (stagedN == 0) return;
    // Active contradiction blocks can advance cases without explicit goals.
    // Other blocks without proof work discard the release staging.
    if (!hasOrProofWork(body)) {
        body.pendingOrReleases.resetToFresh();
        return;
    }

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sScope(sArena);

    // Snapshot + reset (the pendingDeadOrBranches idiom), then sort by the
    // decoded cohort identity — parent bytes, then signature bytes. The pod
    // set dedups and the cohort id is injective over the (parent, orSig)
    // pair, so the sort is tie-free (I-84).
    int32_t* cids = reinterpret_cast<int32_t*>(gArena.resolve(
        gArena.alloc(stagedN * static_cast<int32_t>(sizeof(int32_t)),
                     alignof(int32_t))));
    for (int32_t i = 1; i <= stagedN; ++i)
        cids[i - 1] = body.pendingOrReleases.decode(i);
    body.pendingOrReleases.resetToFresh();
    std::sort(cids, cids + stagedN, [&](int32_t a, int32_t b) {
        const LbStatePairKey ca = decodeOrCohortIds(body.lbStateInterner, a);
        const LbStatePairKey cb = decodeOrCohortIds(body.lbStateInterner, b);
        const int c = compareSpans(
            body.lbStateInterner.decodeView(static_cast<int32_t>(ca.high)),
            body.lbStateInterner.decodeView(static_cast<int32_t>(cb.high)));
        if (c != 0) return c < 0;
        return compareSpans(
            body.lbStateInterner.decodeView(static_cast<int32_t>(ca.low)),
            body.lbStateInterner.decodeView(static_cast<int32_t>(cb.low)))
            < 0;
    });

    // Table facts of one scope that share a variable are joined into one
    // table before any of them releases a case
    // (D-807); a handled cohort's entry becomes 0.
    joinTableCohorts(body, cids, stagedN, sArena);

    // The queue rewrites of the released cohorts are recorded here and applied
    // after the loop: ONE compaction of orPendingBranches per drain
    // instead of one per release — the whole-map
    // eraseSetIf (a full survivor slide plus an index rebuild) was the drain's
    // cost. The result is the sequential one byte for byte: every released key
    // is erased, then re-minted at the end of the key column in release order
    // with the same sorted inserts, and no cohort of this drain reads another
    // cohort's row in between.
    // Page-tier records (a drain can stage thousands of cohorts — the D1
    // negated-head block — so no single byte-bump run may size by the count).
    struct ReleasedCohort { int32_t cid; int32_t survivorStart; int32_t survivorCount; };
    DirtyState drainDirty = DirtyState::Clean;
    PagedVector<ReleasedCohort> released(&gArena, &drainDirty);
    PagedVector<int32_t> survivors(&gArena, &drainDirty);

    for (int32_t ci = 0; ci < stagedN; ++ci) {
        const int32_t cid = cids[ci];
        // A cohort the table join handled (joined or staged again).
        if (cid == 0) continue;
        // Defined skips: the cohort retired wholesale (count row gone — a
        // stale staging), or nothing is pending.
        if (body.orDisjunctCount.lookup(cid) == 0) continue;
        const int32_t pRow = body.orPendingBranches.lookup(cid);
        if (pRow == 0) continue;
        const LbStatePairKey cohort =
            decodeOrCohortIds(body.lbStateInterner, cid);
        const StrSpan parentV = body.lbStateInterner.decodeView(
            static_cast<int32_t>(cohort.high));
        const StrSpan sigV = body.lbStateInterner.decodeView(
            static_cast<int32_t>(cohort.low));
        // A filtered parent scope belongs to a retired region — the seed
        // deposit would be refused there; leave the queue untouched.
        const NameId parentVid = body.nameMap.lookup(parentV);
        assert(parentVid != 0
            && "ordis cohort parent scope must be interned");
        if (isScopeFilteredOrPendingWipeAncestor(body, parentVid)) continue;
        // A cohort opened by the induction hypothesis's missing expression is
        // exempt: its cases carry what the hypothesis needs to fire, the one
        // event that settles the tree (D-575).
        if (body.lbMemory.hypothesisOrCohorts.lookup(cid) == 0
            && orSplitBlockedByInduction(body, parentVid)) {
            body.pendingOrReleases.mint(cid);
            continue;
        }

        // Rank the pending disjuncts over their clean forms and pick the
        // release. The wrapped payload bodies come off the queue run in
        // decoded-lex storage order; ids are captured before the rebuild.
        const int32_t pendN = body.orPendingBranches.runLen(pRow);
        assert(pendN >= 1
            && pendN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "ordis pending run exceeds the flattened-leaf cap");
        int32_t djIds[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        StrSpan cleanSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        for (int32_t j = 0; j < pendN; ++j) {
            djIds[j] = body.orPendingBranches.valueAt(pRow, j);
            const StrSpan w = body.lbStateInterner.decodeView(djIds[j]);
            cleanSpans[j] = unwrapOrDisjunctSpan(w);
        }
        // A zero block's case-experiment cohort releases its one case and no
        // other: once that case is refuted, the OR's exclusion derives the
        // other disjunct at the parent (D-588).
        const bool experiment = body.lbMemory.experimentOrCohorts.lookup(cid) != 0;
        int32_t experimentId = 0;
        if (experiment) {
            const int32_t* starter = body.orStarterPick.find(cid);
            if (starter == nullptr) continue;
            experimentId = *starter;
            bool stillPending = false;
            for (int32_t j = 0; j < pendN; ++j)
                stillPending = stillPending || djIds[j] == experimentId;
            if (!stillPending) {
                body.orStarterPick.erase(cid);
                continue;
            }
        }
        // A shared live case blocks the entire cohort before ranking or
        // consuming its starter. Completed shared cases are reused first.
        bool sharedLive = false;
        NameId sharedSource = 0;
        int32_t sharedIndex = -1;
        for (int32_t j = 0; j < pendN; ++j) {
            if (experiment && djIds[j] != experimentId) continue;
            if (commonOrCaseAt(body, parentVid, cleanSpans[j], false) != 0) {
                sharedLive = true;
                break;
            }
            const NameId finished = commonOrCaseAt(body, parentVid, cleanSpans[j], true);
            if (finished != 0 && sharedSource == 0) {
                sharedSource = finished;
                sharedIndex = j;
            }
        }
        if (sharedLive) {
            body.pendingOrReleases.mint(cid);
            continue;
        }
        StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
        const int32_t anchorArgN = collectAnchorArgs(
            body, anchorArgs, ExecutionParameters::MAX_ARITY);
        int32_t top =
            sharedSource != 0 ? sharedIndex
                : pickTopOrDisjunct(cleanSpans, pendN, anchorArgs, anchorArgN);
        // Route-(a) starter override, ONE-SHOT: a cohort opened by the
        // demand probe releases its ADMITTED disjunct first — the demand
        // names which branch carries the relevance. The row is erased on
        // consumption (later releases rank as usual); a recorded starter no
        // longer pending (already released or retired) falls back to the
        // ranking — a defined skip, not a failure.
        bool starterRelease = false;
        {
            const int32_t* starterPayload = body.orStarterPick.find(cid);
            if (starterPayload != nullptr && sharedSource == 0) {
                const int32_t starterId = *starterPayload;
                body.orStarterPick.erase(cid);
                for (int32_t j = 0; j < pendN; ++j) {
                    if (djIds[j] == starterId) {
                        top = j;
                        starterRelease = true;
                        break;
                    }
                }
            }
        }
        const StrSpan wrappedTop = body.lbStateInterner.decodeView(djIds[top]);

        // No OR case opens inside an integration trial scope or the
        // usefulness scope (D-481, D-521).
        assert(!gl::ScopeSyntax::atOrBelowRestrictedScope(body.nameMap, body.nameMap.lookup(parentV))
            && "drainPendingOrReleases: no OR case opens inside a restricted scope");
        // Branch validity "<parent>_boundary_ordis_<orSig>_(<disjunct>)" on
        // the string tier, explicit-length.
        ScratchScope relScope(sArena);
        const StrSpan branchV = formatFullOrdisBranchValidityScratch(
            sArena, parentV, sigV, wrappedTop);

        // A case is a hypothetical assumption. Its OR source contributes
        // levels only when the cohort converges, so the conditional proof
        // can be shared without inheriting a different cohort's premises.
        const int assumptionLevels[] = { -1 };

        // Quiescence (D-194): the release creates work for the next absorb.
        body.mutatedThisBurst = true;
        const NameId branchId = body.nameMap.encode(branchV);
        const StrSpan negation = negateOrCaseAssumption(wrappedTop, sArena);
        const OrDisjunctRefutation relHit = findOrDisjunctRefutation(
            body, negation, parentVid, /*shallowest=*/false);
        const bool refuted = relHit.scopeId != 0;
        if (refuted) {
            // The existing retirement drain records the parent refutation
            // and reduces the cohort without executing the refuted case.
            body.pendingDeadOrBranches.mint(branchId);
        } else if (sharedSource != 0) {
            reuseOrCase(body, sharedSource, branchId);
            body.pendingOrReleases.mint(cid);
        } else {
            insertInternalStatement(body.sameIterationInternalMail, body.nameMap,
                cleanSpans[top], branchV, assumptionLevels, 1);
            // The case of a cohort opened from a conjecture premise's or fired
            // induction hypothesis's OR is disintegrated with `force_`
            // witnesses (D-527).
            if (body.lbMemory.forcedOrCohorts.lookup(cid) != 0)
                setInternalDisintegrationSignal(body.sameIterationInternalMail, body.nameMap,
                    cleanSpans[top], branchV, /*dnd=*/false, /*aod=*/false, /*iteration=*/-1,
                    /*rh=*/false, /*orSource=*/false, /*forced=*/true);
            if (parameters.trackHistory) {
                const OriginDep relDeps[1] = { { sigV, parentV } };
                addInternalMailOrigin(body.sameIterationInternalMail,
                    body.originInterner, cleanSpans[top], branchV,
                    OriginTag::orDisintegration, relDeps, 1, maxOriginsCap());
            }
            // Reserve the execution before the seed is absorbed, so later
            // cohorts in this same drain see the live common case.
            body.orLiveBranches.mint(branchId);
            // The weak step block's twin cohort releases its successor case
            // first, a base-case block's experiment cohort that case only;
            // the second twin goal or the partner's value demands are filed
            // in that case's scope (D-589,
            // D-588).
            assert((!experiment || body.twinExperiment == TwinExperiment::successorCase)
                && "drainPendingOrReleases: an experiment cohort belongs to a base-case block");
            if (starterRelease && (cid == body.twinCohortId || experiment)) {
                assert(body.twinCaseScopeId == 0
                    && "drainPendingOrReleases: the twin cohort releases its successor case once");
                body.twinCaseScopeId = branchId;
            }
        }

        // The released disjunct leaves the queue: record the survivors; the
        // run is rebuilt without it after the loop (one compaction per drain).
        // The OR-source levels survive until this cohort retires.
        released.push_back(ReleasedCohort{ cid, survivors.size(), pendN - 1 });
        for (int32_t j = 0; j < pendN; ++j) {
            if (j == top) continue;
            survivors.push_back(djIds[j]);
        }
    }

    const int32_t releasedN = released.size();
    if (releasedN > 0) {
        RT_SCOPE_HERE("DRAIN_OR_QUEUE_REWRITE");
        // Membership set for the queue compaction (the release
        // order stays in `released`).
        ColdHashSet<PodKeyStore<int32_t>> releasedSet(&gArena, &drainDirty);
        releasedSet.resetToFresh();
        for (int32_t r = 0; r < releasedN; ++r) {
            releasedSet.mint(released[r].cid);
        }
        body.orPendingBranches.eraseSetIf([&](int32_t k) {
            return releasedSet.lookup(k) != 0;
        });
        for (int32_t r = 0; r < releasedN; ++r) {
            const ReleasedCohort rc = released[r];
            for (int32_t j = 0; j < rc.survivorCount; ++j) {
                body.orPendingBranches.insertSorted(rc.cid,
                    survivors[rc.survivorStart + j],
                    DecodedIdLess{ &body.lbStateInterner });
            }
        }
        releasedSet.release();
    }
    released.clear();
    survivors.clear();
    gArena.popTo(gMark);
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)


/// @brief Queue every sibling branch of one proved OR-integration cohort for
///        radical subtree cleanup.
///
/// @details
/// Selects only validity scopes that classify as OR integration, carry the
/// exact outer signature @p orExprSig, and have @p parentValidityId as their
/// direct NameMap parent. The victims are synchronously filtered for the rest
/// of the current burst and queued for the end-of-burst `Memory::wipeSubtree`
/// drain. Because parent validity participates in selection, equal OR
/// signatures at another stack position remain live.
///
/// The scan stores ids on the request-generation scratch page tier and mints
/// no NameMap entries, preserving the caller-owned signature span and every
/// classify-view slice throughout both loops.
///
/// @param orExprSig Outer compiled OR signature shared by the cohort.
/// @param parentValidityId Exact direct parent of the proving goal scope.
/// @param mb Owning logic-block memory.
/// @return Nothing.
/// @invariant Every queued victim is a direct child of
///            @p parentValidityId and belongs to @p orExprSig.
/// @see Memory::wipeSubtree, ScopeSyntax::classifyOrScopeView.
void CaseProcessor::cleanUpOrIntegrationBranches(
    StrSpan orExprSig,
    NameId parentValidityId,
    Memory& mb) {
    const NameMap& nm = mb.nameMap;
    assert(parentValidityId != 0
           && parentValidityId <= nm.nameCount()
           && "cleanUpOrIntegrationBranches: invalid parent validity id");

    // The victim validity ids ride a PagedVector on the per-slot gen-scratch
    // PAGE tier (I-138), freed by ~PagedVector
    // at return.
    ScratchArena& gArena = workerGenScratch();
    DirtyState victimDirty = DirtyState::Clean;
    PagedVector<NameId> victimIds(&gArena, &victimDirty);

    StrSpan orExprOutV;
    StrSpan bodyOutV;

    // Scan every validity id (skip slot 0 = invalid, slot 1 = MAIN). Store
    // only the id; the victim's decoded scope name is re-derived at the use
    // site below via nm.decodeView + a non-minting lookup that round-trips to
    // the same id. No NameMap mint occurs anywhere in this function —
    // classifyOrScopeView takes a const NameMap& and the loop-2 mints target
    // pendingWipeScopes / intValidityNamesToFilter, not the NameMap — which
    // is doubly load-bearing now: it keeps the parameter span AND the
    // classify twin's sub-table out-spans valid across both loops (I-3;
    // orExprOutV is consumed by equalSpans in the SAME iteration, and
    // bodyOutV — like the discarded bodyOut before it — is never read; on
    // a non-Integration return the outs stay untouched, so a stale span
    // from a previous iteration exists but is never read, identical to the
    // string form's stale content).
    const int32_t nameHighWater = nm.nameCount();
    for (NameId id = 2; id <= nameHighWater; ++id) {
        if (gl::ScopeSyntax::classifyOrScopeView(nm, id, orExprOutV, bodyOutV)
                == OrScopeKind::Integration
            && nm.parentOf(id) == parentValidityId
            && equalSpans(orExprOutV, orExprSig)) {
            victimIds.push_back(id);
        }
    }

    for (int32_t i = 0; i < victimIds.size(); ++i) {
        const NameId id = victimIds[i];

        // D-72: defer the radical sweep to
        // end-of-burst drainage by performElemPhase3 —
        // immediate wipe would invalidate the kernel's in-flight
        // sortedNew loop iteration (the convergence path runs inside
        // that loop).
        {
            // Re-derive the decoded scope name from the stored id; no
            // NameMap mint occurs before this lookup, so the span is valid.
            const StrSpan vname = nm.decodeView(id);
            const NameId wipeVid = mb.nameMap.lookup(vname);
            assert(wipeVid != 0);
            mb.pendingWipeScopes.mint(wipeVid);
        }

        // D-73 (sibling-site parity):
        // parity with the same closure-time logic at the NotOrScope
        // branch of addExprToMemoryBlock.
        // Without these synchronous inserts the sortedNew loop
        // continues to admit rule-fires whose consensus scope is a
        // descendant of the victim _orint_ branch for the remainder of
        // the current burst: the ancestor-walk gate
        // (HashRuleEvaluator::prepareFiringPremises) sees an empty
        // intValidityNamesToFilter for every ancestor of the victim id
        // until end-of-burst wipeSubtree's belt-and-suspenders step 11
        // populates the filters. The intervening rule-fires burn
        // sortedNew budget, mint counters, and routing-side hash work
        // inside the about-to-be-wiped subtree, and prevent the
        // post-convergence closure of the enclosing implication.
        // Filter from the moment of OR convergence; the wipe still
        // drains at end-of-burst for radical descendant cleanup.
        mb.intValidityNamesToFilter.mint(id);
    }
}

/// @brief Open or park one case-split leaf cohort.
/// @details Ordered flattened leaves share one parent-scope identity.
/// Proof work, depth, demand, and disintegration permission control cases;
/// an OR with a disjunct that already holds at the scope (`orDisjunctTrueAt`)
/// neither opens a case split nor parks (D-438). The depth is the number of
/// `_ordis_` case scopes on the scope's ancestry; `_orint_` branches do not
/// count (D-458). A source is a positive category-or
/// entity, or a negated conjunction deposited as an integration premise,
/// whose leaves are its complemented conjuncts and which always carries
/// route-(b) permission (D-460). A cohort opened through a demand whose
/// source is an induction hypothesis rule (`inductionHypothesisDemanded`) is
/// recorded in `LbMemory::hypothesisOrCohorts`: its cases are exempt from the
/// I-328 release block below an unsettled induction scope
/// (D-575). A free disjunction also opens through route (c) when a matched
/// demand satisfies `goalRuleDemanded`, without marking
/// `LbMemory::hypothesisOrCohorts`
/// (D-1224).
/// Exclusion is handled separately by finalized source registration and
/// the on-demand evaluator; this consumer installs no exclusion rules.
/// @param expr Deposited OR expression for history.
/// @param entSignature Instantiated source signature with u-prefixed
///        arguments: an OR compact, or the negated conjunction.
/// @param orLeaves Ordered disjunct spans at their true polarity.
/// @param orLeafN Number of flattened disjuncts.
/// @param currentStatement Collected OR key.
/// @param memoryBlock Owning block.
/// @param collected Disintegration product sink.
/// @param validityName Parent scope.
/// @param trackHistoryLocal History permission.
/// @param allowOrDisintegration Unconditional case-opening signal.
/// @param orSeedLevels Ordered seed levels.
/// @param orSeedLevelCount Number of seed levels.
/// @param allowOrProbe Real-deposit demand-probe permission.
/// @param negatedConjunction The source is a negated conjunction integration
///        premise; false for a category-or entity.
/// @param forcedAssumptions The OR came from a conjecture premise (in place or
///        on a flag-6 arrival) or a fired induction hypothesis (`recursionHead`):
///        a freshly opened cohort is recorded in `LbMemory::forcedOrCohorts`, so
///        each released case is disintegrated with `force_` witnesses (D-527).
/// @param sArena Caller string scratch.
/// @param instructions Caller instruction context.
/// @param iteration Caller witness iteration.
/// @param newVarMap Caller witness map.
/// @param parentWitness Caller parent witness.
/// @param witnessMeta Caller witness metadata.
/// @return Void.
/// @invariant Only category-or entities and route-(b) negated conjunction
///            premises enter this consumer; all writes are block-local.
/// @see registerOrImplicationSource, evaluateOrImplication, flattenOrLeaves.
void CaseProcessor::consumeOrLeavesCohort(StrSpan expr,
    StrSpan entSignature,
    const StrSpan* orLeaves, int32_t orLeafN,
    StrSpan currentStatement,
    Memory& memoryBlock,
    CollectedArena& collected,
    StrSpan validityName,
    bool trackHistoryLocal,
    bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount,
    bool allowOrProbe,
    bool negatedConjunction,
    bool forcedAssumptions,
    ScratchArena& sArena,
    WorkInstruction& instructions,
    int iteration,
    NewVarStore& newVarMap,
    StrSpan parentWitness,
    WitnessMetaStore* witnessMeta,
    int32_t experimentLeaf) {
    assert((experimentLeaf < 0 || (experimentLeaf < orLeafN && allowOrDisintegration))
        && "consumeOrLeavesCohort: a case experiment names one of the leaves and opens like route (b)");
    // OR nesting depth: the `_ordis_` case scopes on the scope's NameMap
    // ancestry, the scope itself included. `_orint_` integration branches and
    // every other scope kind do not count, so `max_or_depth` limits case-split
    // nesting only (D-458).
    int currentOrDepth = 0;
    {
        const NameId scopeId = memoryBlock.nameMap.lookup(validityName);
        assert(scopeId != 0 && "consumeOrLeavesCohort: the OR scope is interned");
        for (NameId v = scopeId; v != 0 && v != NameMap::MAIN_ID;
             v = memoryBlock.nameMap.parentOf(v)) {
            if (gl::ScopeSyntax::isPositiveContradictionScope(memoryBlock.nameMap, v))
                break;
            StrSpan orExprView, branchBodyView;
            if (gl::ScopeSyntax::classifyOrScopeView(memoryBlock.nameMap, v, orExprView, branchBodyView)
                    == OrScopeKind::Disintegration) {
                ++currentOrDepth;
            }
        }
    }

    // Case history preserves the expanded OR independently of the
    // on-demand exclusion evaluator. Only case scopes use the depth gate.
    const StrSpan entCategory("or", 2);
    const ScratchString expandedOrSignature = gl::DefinitionExpansion::expandSignature(
        entCategory, entSignature, orLeaves, orLeafN, sArena);
    if (parameters.trackHistory && trackHistoryLocal) {
        const int expCap = maxOriginsCap();
        const ScratchString exprClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(expr));
        const OriginDep expDeps[1] = { { StrSpan(exprClean), StrSpan(validityName) } };
        addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
            StrSpan(expandedOrSignature), StrSpan(validityName),
            OriginTag::expansion, expDeps, 1, expCap);
        memoryBlock.addMailOutOrigin(StrSpan(expandedOrSignature),
            StrSpan(validityName), OriginTag::expansion, expDeps, 1, expCap);
    }

    // Exclusion processing is registered from the finalized OR statement.
    // This consumer only controls case opening and parking. A negated
    // conjunction enters only as a forced integration premise.
    assert((!negatedConjunction || allowOrDisintegration)
        && "consumeOrLeavesCohort: a negated conjunction source is a route-(b) integration premise");
    if (currentOrDepth < parameters.max_or_depth) {
        // 2. Cohort opening. Route (b): allowOrDisintegration — the firing
        //    rule is a product of disintegration (the threaded D-32
        //    signal), or the deposit is an integration premise
        //    (D-460); such sources open
        //    unconditionally. Route (c): a clean leaf is a whole-compound
        //    admissionMapOrdis2 demand. Neither route: the cohort PARKS in
        //    rejectedMapOrdis2 and revives by mail. Probe and park run
        //    only for real deposits (allowOrProbe); the hypothetical path
        //    neither opens nor parks. The explosion protection is BOTH the
        //    demand filter and the sequenced one-branch-at-a-time release
        //    below.

        // Clean leaf forms, computed once for probe / park / bootstrap
        // (byte-identical to the former per-leaf strip in the mint
        // block; multiple spans under the enclosing scope).
        ScratchString cleanHold[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        StrSpan cleanLeaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        for (int32_t i = 0; i < orLeafN; ++i) {
            cleanHold[i] = gl::DefinitionExpansion::removeUPrefixScratch(sArena, orLeaves[i]);
            cleanLeaves[i] = StrSpan(cleanHold[i]);
        }

        const bool routeB = allowOrDisintegration;
        // Route (c) — ordis2 demand (D-267):
        // per-leaf GROUND probe of admissionMapOrdis2 ONLY (never the
        // algebra map — the compact-only branch-seed property depends on
        // this path writing/reading no admission entry). A demand key's
        // template half is a ground premise text, so the clean leaf is the
        // exact probe (ground-to-ground byte equality through the template
        // interner). Non-minting. Placed BEFORE the park in this chain, so
        // the demand-first arrival order opens without ever parking.
        bool demandHit = false;
        bool hypothesisDemandHit = false;
        bool leafDemand[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS] = {};
        ScratchArena& demandArena = workerGenScratch();
        DirtyState demandDirty = DirtyState::Clean;
        if (!routeB && allowOrProbe
            && !memoryBlock.overallHashMemory.admissionMapOrdis2.empty()) {
            // A free disjunction, an instance of a typed OR theorem, holds for
            // every choice of its variables and says nothing about the
            // block's values: only an induction hypothesis demand (D-727) or
            // an open-goal rule demand (D-1224)
            // for a disjunct opens it.
            const bool freeDisjunction = DemandBuiltRuleRegistry::instance().isFreeDisjunction(
                entSignature, memoryBlock, &definitions);
            for (int32_t i = 0; i < orLeafN; ++i) {
                PagedVector<int64_t> matchedDemands(&demandArena, &demandDirty);
                const NameId target = memoryBlock.nameMap.lookup(validityName);
                canonicalTemplates.matchingCanonicalTemplates(memoryBlock, memoryBlock.overallHashMemory.admissionMapOrdis2,
                    memoryBlock.lbMemory.canonicalUses.ordis2Matches, cleanLeaves[i], target, target,
                    matchedDemands, demandArena);
                if (!matchedDemands.empty()) {
                    // "Really missing" gate at branch creation
                    // (D-358): a demanded
                    // leaf already known at this scope or an ancestor is a
                    // satisfied demand — the fact the rule waited for
                    // exists, the full rule fires on it — so it opens
                    // nothing; its stale entry is consumed here. Shared
                    // ancestorKnown predicate, non-minting lookups (an
                    // un-interned leaf text cannot be known).
                    const NameId leafOrigId =
                        memoryBlock.nameMap.lookup(cleanLeaves[i]);
                    const NameId leafValId =
                        memoryBlock.nameMap.lookup(validityName);
                    if (leafOrigId != 0 && leafValId != 0
                        && gl::StatementKnowledge::ancestorKnown(memoryBlock, leafOrigId, leafValId,
                                         /*includeSelf=*/true)) {
                        memoryBlock.overallHashMemory.admissionMapOrdis2
                            .eraseBlobIf([&](int64_t key) {
                                for (int32_t j = 0; j < matchedDemands.size(); ++j)
                                    if (key == matchedDemands[j]) return true;
                                return false;
                            });
                        continue;
                    }
                    // The induction hypothesis's missing expression marks the
                    // cohort for release below an unsettled induction scope
                    // (I-328 exemption, D-575). An open-goal rule demand also
                    // opens a free disjunction without setting that exemption
                    // (D-1224); any other
                    // rule's demand leaves a free disjunction to park.
                    const bool hypothesisDemand =
                        inductionHypothesisDemanded(memoryBlock, matchedDemands, demandArena);
                    if (freeDisjunction && !hypothesisDemand
                        && !goalRuleDemanded(memoryBlock, matchedDemands, demandArena)) continue;
                    leafDemand[i] = true;
                    demandHit = true;
                    hypothesisDemandHit = hypothesisDemandHit || hypothesisDemand;
                }
            }
        }
        // Explicit goals and active primed contradiction blocks can require
        // cases. Flat rules remain unconditional when no proof work remains.
        const bool hasProofWork = hasOrProofWork(memoryBlock);
        // Satisfied-OR gate (D-438): a disjunct that
        // already holds at this scope makes the case split useless — its
        // branch equals this scope, so convergence could only conclude what
        // the scope already proves. Such an OR opens no case split by any
        // route and is not parked either: a disjunct that holds keeps holding
        // (a scope's facts only accumulate and its classes only merge), so a
        // parked satisfied OR could never open. The probes above keep their
        // own consumption behavior.
        bool orSatisfied = false;
        if (hasProofWork
            && (routeB || demandHit
                || (allowOrProbe && !parameters.compressor_mode && !markersLost(parameters)))) {
            const NameId orScopeId = memoryBlock.nameMap.lookup(validityName);
            assert(orScopeId != 0
                && "satisfied-OR gate: the OR's scope must be interned");
            for (int32_t i = 0; i < orLeafN && !orSatisfied; ++i)
                orSatisfied = orDisjunctTrueAt(cleanLeaves[i], orScopeId, memoryBlock);
        }
        // Algebra product-template matches do not authorize case creation.
        const bool orAdmitted = hasProofWork && !orSatisfied && (routeB || demandHit);
        if (orAdmitted) {
            // 3. Cohort identity + bootstrap guard. Equal signatures
            //    under different parents are independent case splits
            //    (I-167). An existing count row means this exact cohort
            //    is already scheduled (its branches live, pending,
            //    retired, or converged) — a re-deposit of the same or
            //    statement must NOT re-mint branch scopes or reset the
            //    release sequence; the K mutual-exclusion implications
            //    above were still (re-)emitted.
            const ScratchString orSignature = gl::DefinitionExpansion::removeUPrefixScratch(sArena, entSignature);  // e.g. "(or3[1,2,3])"
            const int32_t orParentId =
                memoryBlock.lbStateInterner.encode(validityName);
            const int32_t orSigId =
                memoryBlock.lbStateInterner.encode(StrSpan(orSignature));
            const int32_t orCohortId = mintOrCohortId(
                memoryBlock.lbStateInterner, orParentId, orSigId);
            if (memoryBlock.orDisjunctCount.lookup(orCohortId) == 0) {
                // Fresh cohort: register the FULL structural leaf count
                // (convergence semantics unchanged — dead-branch
                // retirement shrinks it in place, D-242), queue EVERY
                // leaf, and stage the cohort for release. The bootstrap
                // mints NO branch and sends NO mail: this code runs
                // inside standardProcessing's internal-mail drain, and
                // the drain's step-3 clear would wipe a seed inserted
                // into the channel being drained. The end-of-burst
                // drainPendingOrReleases — which runs AFTER that clear —
                // performs the first release exactly like every later
                // one (top-ranked disjunct, seed + origin on
                // sameIterationInternalMail, absorbed next step).
                memoryBlock.orDisjunctCount.insert(orCohortId, orLeafN);
                // A cohort of a conjecture premise's or fired induction hypothesis's
                // OR releases its cases as assumptions disintegrated with `force_`
                // witnesses (D-527).
                if (forcedAssumptions)
                    memoryBlock.lbMemory.forcedOrCohorts.mint(orCohortId);
                // A cohort opened by the induction hypothesis's missing
                // expression releases every case below an unsettled induction
                // scope: the hypothesis can fire only in its case, and only a
                // firing settles the tree (I-328 exemption,
                // D-575).
                if (hypothesisDemandHit)
                    memoryBlock.lbMemory.hypothesisOrCohorts.mint(orCohortId);

                // Route (c) starter: the demand names WHICH branch carries the
                // relevance — the matched disjunct opens first (ties among
                // several matched fall to the standing ranking). Recorded as
                // a one-shot side row consumed by drainPendingOrReleases;
                // route (b) writes no row and starts at the top of the ranking.
                int32_t starterLeafIx = -1;
                if (!routeB) {
                    assert(demandHit && "non-routeB cohort must open via route (c) demandHit");
                    const bool* pick = leafDemand;
                    StrSpan admitted[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    int32_t admittedLeaf[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    int32_t admittedN = 0;
                    for (int32_t i = 0; i < orLeafN; ++i) {
                        if (pick[i]) {
                            admitted[admittedN] = cleanLeaves[i];
                            admittedLeaf[admittedN] = i;
                            ++admittedN;
                        }
                    }
                    assert(admittedN > 0
                        && "route (c) cohort opened without a matched "
                           "disjunct");
                    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t anchorArgN = collectAnchorArgs(
                        memoryBlock, anchorArgs,
                        ExecutionParameters::MAX_ARITY);
                    starterLeafIx = admittedLeaf[pickTopOrDisjunct(
                        admitted, admittedN, anchorArgs, anchorArgN)];
                }
                // A twin block's case experiment releases the successor case
                // first (D-588). A zero
                // block's cohort releases no other case. The weak step block's
                // cohort follows the ordinary order, so its zero case is
                // released once the successor case is resolved or retired;
                // the block records the cohort to find the successor case's
                // scope at its release.
                if (experimentLeaf >= 0) {
                    starterLeafIx = experimentLeaf;
                    if (memoryBlock.twinExperiment == TwinExperiment::successorCase) {
                        memoryBlock.lbMemory.experimentOrCohorts.mint(orCohortId);
                    } else {
                        assert(memoryBlock.twinExperiment == TwinExperiment::successorThenZero
                            && (memoryBlock.twinCohortId == 0 || memoryBlock.twinCohortId == orCohortId)
                            && "consumeOrLeavesCohort: a weak step block opens one twin cohort");
                        memoryBlock.twinCohortId = orCohortId;
                    }
                }

                // Opening a case split does not prove its demanded leaf.
                // Keep the shared demand for other eligible OR sources;
                // the probe removes it only when the fact is already known.
                // The cohort guard above prevents duplicate scheduling.

                // Queue each leaf in the wrapped payload-body form (the
                // orBookkeeping id convention). The clean strings ride
                // the enclosing scope's byte-bump tier (fresh-string
                // recipe: multiple spans under one scope).
                for (int32_t i = 0; i < orLeafN; ++i) {
                    const StrSpan cleanSpan = cleanLeaves[i];
                    const int32_t wLen = cleanSpan.len + 2;
                    char* wBuf = sArena.allocBytes(wLen);
                    wBuf[0] = '(';
                    if (cleanSpan.len > 0)
                        std::memcpy(wBuf + 1, cleanSpan.ptr,
                            static_cast<size_t>(cleanSpan.len));
                    wBuf[wLen - 1] = ')';
                    const int32_t wrappedId = memoryBlock.lbStateInterner
                        .encode(StrSpan(wBuf, wLen));
                    memoryBlock.orPendingBranches.insertSorted(orCohortId,
                        wrappedId,
                        DecodedIdLess{ &memoryBlock.lbStateInterner });
                    if (i == starterLeafIx) {
                        memoryBlock.orStarterPick.upsert(orCohortId,
                                                         wrappedId);
                    }
                }
                for (int32_t l = 0; l < orSeedLevelCount; ++l) {
                    memoryBlock.orPendingLevels.insertSorted(orCohortId,
                        orSeedLevels[l],
                        [](int32_t a, int32_t b) { return a < b; });
                }
                memoryBlock.pendingOrReleases.mint(orCohortId);
            }
        } else if (hasProofWork && allowOrProbe && !orSatisfied
                   && !parameters.compressor_mode && !markersLost(parameters)) {
            // 4. PARK (D-267): file the cohort in `rejectedMapOrdis2` under
            //    each ELIGIBLE disjunct's clean GROUND text (polarity verbatim,
            //    I-175 — a negated compound files WITH its '!', because
            //    A15-family demands are minted negated) at this validity;
            //    `drainAdmissionKeysOrdis2` wakes this index.
            const ScratchString orSignature =
                gl::DefinitionExpansion::removeUPrefixScratch(sArena, entSignature);
            const int32_t parkStmtId =
                memoryBlock.valueInterner.encode(StrSpan(orSignature));
            ScratchArena& parkArena = workerGenScratch();
            for (int32_t i = 0; i < orLeafN; ++i) {
                if (!admissionPolicy.ordis2KeyEligible(cleanLeaves[i])) continue;
                const int64_t park2Pk = mintTemplateKey(
                    memoryBlock.templateInterner, memoryBlock.nameMap,
                    cleanLeaves[i], validityName);
                const int32_t previousParkId = memoryBlock.overallHashMemory.rejectedMapOrdis2.lookup(park2Pk);
                    const int32_t previousParkCount = previousParkId == 0 ? 0 : memoryBlock.overallHashMemory.rejectedMapOrdis2.runLen(previousParkId);
                    insertRejectedOrdisIdsBlob(
                    memoryBlock.overallHashMemory.rejectedMapOrdis2,
                    park2Pk, parkStmtId,
                    orSeedLevels, orSeedLevelCount,
                    memoryBlock.valueInterner, parkArena);
                    if (memoryBlock.overallHashMemory.rejectedMapOrdis2.runLen(memoryBlock.overallHashMemory.rejectedMapOrdis2.lookup(park2Pk)) != previousParkCount)
                        memoryBlock.lbMemory.canonicalUses.ordis2Sources.changed(park2Pk);
            }
        }
        // else: hypothetical-disintegration path — neither open nor park.
    }
    // else: max OR depth reached — K mutual-exclusion implications emitted above, no branch opening
}

/// @brief The leaf a twin block's case experiment releases first from an
///        OR, or -1 (D-588).
///
/// @details
/// A block armed for a case experiment (`Memory::twinExperiment`) opens the
/// zero-or-successor OR of its twin partner l at `main`: an OR of exactly two
/// leaves, the positive equality of l and the anchor's zero
/// (`Memory::twinZeroId`, either order), and a positive existence whose
/// compiled body holds `in2[w, l, s]` for its witness w and the anchor's
/// successor s (`Memory::twinSuccessorId`); FTA's `or1`, `inSequence[N,l,s]`
/// or `l = 0`. Both armed kinds release the existence leaf first: the weak
/// step block follows it with the zero leaf in the ordinary order, a zero
/// block releases nothing else. Any other OR, scope or block gives -1.
///
/// @param mb           The block whose OR is deposited.
/// @param orLeaves     The OR's flattened leaves, true polarity, `u_` form.
/// @param orLeafN      Number of leaves.
/// @param validityName The OR's scope.
/// @param sArena       String scratch for the cleaned and instantiated texts.
/// @return The index of the leaf to release, or -1.
/// @invariant Mints nothing; reads the compiled configuration and the block's
///            NameMap only.
/// @see consumeOrLeavesCohort, drainPendingOrReleases,
///      AdmissionMemory::updateAdmissionMap (arms the step block).
int32_t CaseProcessor::twinExperimentLeaf(const Memory& mb, const StrSpan* orLeaves, int32_t orLeafN,
    StrSpan validityName, ScratchArena& sArena) const {
    if (mb.twinExperiment == TwinExperiment::none) return -1;
    if (orLeafN != 2 || !equalSpans(validityName, StrSpan("main", 4))) return -1;
    assert(mb.twinPartnerId != 0 && mb.twinZeroId != 0 && mb.twinSuccessorId != 0
        && "twinExperimentLeaf: an armed block records its partner, zero and successor");
    const StrSpan partner = mb.nameMap.decodeView(mb.twinPartnerId);
    const StrSpan zero = mb.nameMap.decodeView(mb.twinZeroId);
    const StrSpan successor = mb.nameMap.decodeView(mb.twinSuccessorId);

    ScratchScope frame(sArena);
    int32_t zeroLeaf = -1;
    int32_t successorLeaf = -1;
    for (int32_t i = 0; i < orLeafN; ++i) {
        const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, orLeaves[i]);
        const StrSpan leaf(clean);
        if (leaf.len == 0 || leaf.ptr[0] == '!') continue;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(leaf, args, ExecutionParameters::MAX_ARITY);
        if (canonicalizer.isEquality(leaf)) {
            assert(argN == 2 && "twinExperimentLeaf: an equality has two arguments");
            if ((equalSpans(args[0], partner) && equalSpans(args[1], zero))
                || (equalSpans(args[0], zero) && equalSpans(args[1], partner)))
                zeroLeaf = i;
            continue;
        }
        // The existence leaf: its compiled body instantiated in u_ form, so
        // the witness is the only token without the prefix.
        const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(extractExpressionSpan(leaf));
        if (le == nullptr || le->category != EntityCategory::Existence) continue;
        StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
        const int32_t sigN = getArgsSpans(le->signature, sigArgs, ExecutionParameters::MAX_ARITY);
        StrSpan instArgs[ExecutionParameters::MAX_ARITY];
        const int32_t instN = getArgsSpans(orLeaves[i], instArgs, ExecutionParameters::MAX_ARITY);
        assert(sigN == instN && "twinExperimentLeaf: an existence instance has its definition's arity");
        StrReplacement pairs[ExecutionParameters::MAX_ARITY];
        for (int32_t a = 0; a < sigN; ++a) {
            pairs[a].key = sigArgs[a];
            pairs[a].value = instArgs[a];
        }
        ScratchString bodyHold[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        StrSpan body[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t bodyN = 0;
        for (const StrSpan element : le->elements) {
            assert(bodyN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "twinExperimentLeaf: an existence body exceeds the element cap");
            bodyHold[bodyN] = replaceKeysScratch(sArena, element, pairs, sigN);
            body[bodyN] = StrSpan(bodyHold[bodyN]);
            ++bodyN;
        }
        StrSpan witnesses[ExecutionParameters::MAX_ARITY];
        const int32_t witnessN = gl::DefinitionExpansion::listLastRemovedArgsLE(
            StrSpan("existence", 9), body, bodyN, witnesses, ExecutionParameters::MAX_ARITY);
        if (witnessN != 1) continue;
        for (int32_t b = 0; b < bodyN; ++b) {
            if (!equalSpans(extractExpressionSpan(body[b]), StrSpan("in2", 3))) continue;
            StrSpan in2Args[ExecutionParameters::MAX_ARITY];
            const int32_t in2N = getArgsSpans(body[b], in2Args, ExecutionParameters::MAX_ARITY);
            if (in2N != 3 || !equalSpans(in2Args[0], witnesses[0])) continue;
            const StrSpan output = startsWithSpan(in2Args[1], "u_", 2)
                ? StrSpan(in2Args[1].ptr + 2, in2Args[1].len - 2) : in2Args[1];
            const StrSpan function = startsWithSpan(in2Args[2], "u_", 2)
                ? StrSpan(in2Args[2].ptr + 2, in2Args[2].len - 2) : in2Args[2];
            if (equalSpans(output, partner) && equalSpans(function, successor)) successorLeaf = i;
        }
    }
    if (zeroLeaf < 0 || successorLeaf < 0) return -1;
    return successorLeaf;
}
}
