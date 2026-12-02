/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/theorem_store.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../logical_block/if_scope_identity.hpp"
#include "../logical_block/hypothesis_firing_gate.hpp"
#include "hash_rule_evaluator.hpp"
#include "../logical_block/demand_built_rules.hpp"
#include "../proof/worker_context.hpp"
#include "../memory_infra/paged_sorted_ordinals.hpp"
#include "../memory_infra/arena_stack.hpp"
#include "../logical_block/bracket_opening_processor.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include <optional>
namespace gl {

/// @brief Bind HashRuleEvaluator inputs.
/// @details Binds the existing inputs without performing proof work or moving storage.
/// @param parameters Existing parameters interface or settings.
/// @param definitions Existing definitions interface or settings.
/// @param admissionPolicy Existing admissionPolicy interface or settings.
/// @param blockIdentity Existing blockIdentity interface or settings.
/// @param ifScopeIdentity The `_if_` scope identity the firing drain refuses
///        a repeated hypothesis instance with (D-724).
/// @param bracketOpening The bracket opening the firing drain asks whether a
///        bracket lemma's head is forced (D-881).
/// @return None; construction binds the supplied references.
HashRuleEvaluator::HashRuleEvaluator(const ProverParameters& parameters, const CompiledDefinitionRegistry& definitions, AdmissionPolicy& admissionPolicy, const LogicBlockIdentity& blockIdentity, const IfScopeIdentity& ifScopeIdentity, BracketOpeningProcessor& bracketOpening) : parameters(parameters), definitions(definitions), admissionPolicy(admissionPolicy), blockIdentity(blockIdentity), ifScopeIdentity(ifScopeIdentity), bracketOpening(bracketOpening) {}

/// @brief Check one premise set against the firing gates and gather what
///        every rule record fired on it reads.
///
/// @details
/// The prelude of a firing of the join engine's complete bindings
/// (`JoinFiring`).
/// The premises' scopes are folded into one
/// consensus scope with the firing join (`ScopeSyntax::joinFactScopes`; a
/// contradiction scope sees the `_if_` scopes of itself and its
/// ancestors, D-732); a `_hypo_` consensus admits only anchor premises from
/// other scopes; a consensus under a closed scope
/// (`intValidityNamesToFilter`) does not fire. On the premises that pass,
/// the purity flag (no algebraic argument outside the products of
/// recursion), the witness-generation stamp (one past the premises' largest
/// iteration) and the sorted level run of the premises are gathered into
/// @p fp. The premises' sealed texts for a head record's origin are made
/// later, on the first head record (`sealFiringPremises`).
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param premises    The premises, one pointer per premise; a statement
///                    may stand for two premises.
/// @param count       How many premises there are (1 to
///                    `FiringPremises::kMaxPremises`).
/// @param genArena    The slot's gen-scratch arena: the level run is
///                    allocated there, only when the gates pass.
/// @param fp          Receives the premises and what the gates derive.
/// @return True when the premises may fire; false when a gate rejects them
///         (nothing allocated then).
/// @see fireRuleRecord, sealFiringPremises.
bool HashRuleEvaluator::prepareFiringPremises(const Memory& memoryBlock,
        const IntEncodedExpr* const* premises, int32_t count,
        ScratchArena& genArena, FiringPremises& fp) const {
        assert(count >= 1 && count <= FiringPremises::kMaxPremises
            && "prepareFiringPremises: premise count outside the firing bounds");
        const NameMap& nm = memoryBlock.nameMap;
        const NameId reqCount = static_cast<NameId>(count);
        // 1. Validity check using int fields
        const NameId mainValidityId = NameMap::MAIN_ID;
        NameId consensusValidityId = mainValidityId;
        // The premises' scopes fold in their order with the firing join: a
        // contradiction scope sees the `_if_` scopes of itself and its
        // ancestors (D-732).
        for (NameId i = 0; i < reqCount; ++i) {
            const NameId vid = premises[i]->validityId;
            if (!gl::ScopeSyntax::joinFactScopes(nm, consensusValidityId, vid,
                                                 consensusValidityId)) {
                return false;
            }
        }

        // Zero-copy view over the cold name bytes — stable for the whole
        // call (the read-only burst never mints, and the LB is resident).
        // The few string-keyed consumers materialize where needed.
        const StrSpan validityView = nm.decodeView(consensusValidityId);

        if (containsSpan(validityView, StrSpan("_hypo_", 6))) {
            for (NameId i = 0; i < reqCount; ++i) {
                if (premises[i]->validityId != consensusValidityId) {
                    if (!premises[i]->isAnchor) {
                        return false;
                    }
                }
            }
        }

        // Filter scan via int ancestor-walk, mirroring Site H at
        // prover.cpp::addExprToMemoryBlockKernel. An exact-match
        // lookup would catch only the closing scope itself —
        // rule-fires whose consensus scope is a descendant
        // (e.g. _boundary_orint_* / _boundary_ordis_*) must bounce
        // too. Walking ancestorsOf[consensusValidityId] catches the
        // whole implication subtree from the moment the closure
        // inserts the int id into intValidityNamesToFilter.
        for (int32_t ancK = 0, ancN = nm.ancLen(consensusValidityId);
             ancK < ancN; ++ancK) {
            const NameId anc = nm.ancAt(consensusValidityId, ancK);
            if (memoryBlock.intValidityNamesToFilter.contains(anc)) return false;
        }
        // A premise seen through the contradiction view lies in an `_if_`
        // scope beside this chain, but its parent is on it; an `_if_` scope
        // is closed only with its parent's subtree (D-732).

        // 2. productsOfRecursion check using int fields
        int algebraicCounter = 0;
        const auto& prodRecIds = memoryBlock.overallHashMemory.productsOfRecursionIds;
        for (NameId i = 0; i < reqCount; ++i) {
            const IntEncodedExpr& ex = *premises[i];
            for (NameId a = 0; a < ex.arity; ++a) {
                if (ex.argIteration[a] > -1) {
                    if (!prodRecIds.contains(ex.argFullId[a])) {
                        algebraicCounter++;
                    }
                }
            }
        }
        const bool pure = (algebraicCounter == 0);
        // The witness-generation stamp of a head fired on these premises:
        // one past the largest iteration among them (-1 when none has one).
        int32_t maxIteration = -1;
        for (NameId i = 0; i < reqCount; ++i)
            if (premises[i]->maxIteration > maxIteration) maxIteration = premises[i]->maxIteration;

        // The premises' level runs through the packed-key index, sorted and
        // without repeats, in one gen-scratch int buffer; a fired record adds
        // its rule's own levels on top. Allocated only once every gate passed.
        int32_t levelLvIds[FiringPremises::kMaxPremises];
        int combinedRawN = 0;
        for (NameId i = 0; i < reqCount; ++i) {
            // A premise the join binds by reflexivity (no statement id) has
            // no levels (D-864); the hash engine never
            // passes one.
            levelLvIds[i] = premises[i]->originalId == 0 ? 0 : memoryBlock.intStatementLevelsMap.lookup(
                packStatementKey(premises[i]->originalId,
                                 premises[i]->validityId));
            if (levelLvIds[i] != 0)
                combinedRawN += memoryBlock.intStatementLevelsMap.runLen(levelLvIds[i]);
        }
        int* combinedBuf = nullptr;
        int combinedCount = 0;
        if (combinedRawN > 0) {
            combinedBuf = reinterpret_cast<int*>(genArena.resolve(
                genArena.alloc(combinedRawN * static_cast<int32_t>(sizeof(int)),
                               static_cast<int32_t>(alignof(int)))));
            int w = 0;
            for (NameId i = 0; i < reqCount; ++i) {
                if (levelLvIds[i] == 0) continue;
                const int32_t rl = memoryBlock.intStatementLevelsMap.runLen(levelLvIds[i]);
                for (int32_t j = 0; j < rl; ++j) {
                    const int lv = memoryBlock.intStatementLevelsMap.valueAt(levelLvIds[i], j);
                    // The {-1} non-derived tier is transparent to level
                    // accounting: it never enters a derivation union.
                    if (lv < 0) continue;
                    combinedBuf[w++] = lv;
                }
            }
            std::sort(combinedBuf, combinedBuf + w);
            combinedCount = static_cast<int>(
                std::unique(combinedBuf, combinedBuf + w) - combinedBuf);
        }

        for (NameId i = 0; i < reqCount; ++i) fp.premise[i] = premises[i];
        fp.count = count;
        fp.consensusValidityId = consensusValidityId;
        fp.validityView = validityView;
        fp.pure = pure;
        fp.iteration = maxIteration + 1;
        fp.combinedLevels = combinedBuf;
        fp.combinedCount = combinedCount;
        fp.premisesSealed = false;
        fp.sealedCount = 0;
        return true;
    }

/// @brief Seal the premises' texts onto a task's pages in the origin order
///        of a head record.
///
/// @details
/// The origin of a head record cites the rule, then the premises sorted by
/// their decoded text and then their decoded scope (the former per-hit
/// index R4). A premise that stands for two rule premises is cited twice.
/// Made once per premise set, on its first head record: most premise sets
/// fire no head, and sealed bytes never rewind.
///
/// @param memoryBlock The firing block (its name map decodes the texts).
/// @param fp          The premise set; its sealed texts are filled.
/// @param sealedPages The task's page set the texts are sealed onto.
void HashRuleEvaluator::sealFiringPremises(const Memory& memoryBlock, FiringPremises& fp,
        SealedPageSet& sealedPages) {
        assert(!fp.premisesSealed && "sealFiringPremises: the premises are sealed already");
        const NameMap& nm = memoryBlock.nameMap;
        // A premise the join binds by reflexivity has no statement id: its
        // text `(=[v,v])` is written from its argument
        // (D-864). Every other premise reads its
        // statement's text.
        const unsigned slot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : scratchArenas().slotCount() - 1;
        ScratchArena& strings = scratchArenas().forSlot(slot);
        ScratchScope textFrame(strings);
        StrSpan texts[FiringPremises::kMaxPremises];
        for (int32_t i = 0; i < fp.count; ++i) {
            const IntEncodedExpr* pe = fp.premise[i];
            if (pe->originalId != 0) {
                texts[i] = nm.decodeView(pe->originalId);
                continue;
            }
            assert(pe->arity == 2 && pe->negation == 0 && pe->argFullId[0] == pe->argFullId[1]
                && "sealFiringPremises: a premise without a statement holds by reflexivity");
            const StrSpan name = nm.decodeView(pe->nameId);
            const StrSpan value = nm.decodeView(pe->argFullId[0]);
            const int32_t length = 1 + name.len + 1 + value.len + 1 + value.len + 2;
            char* bytes = strings.allocBytes(length);
            int32_t at = 0;
            bytes[at++] = '(';
            std::memcpy(bytes + at, name.ptr, static_cast<std::size_t>(name.len)); at += name.len;
            bytes[at++] = '[';
            std::memcpy(bytes + at, value.ptr, static_cast<std::size_t>(value.len)); at += value.len;
            bytes[at++] = ',';
            std::memcpy(bytes + at, value.ptr, static_cast<std::size_t>(value.len)); at += value.len;
            bytes[at++] = ']';
            bytes[at++] = ')';
            assert(at == length);
            texts[i] = StrSpan(bytes, length);
        }
        int32_t order[FiringPremises::kMaxPremises];
        for (int32_t i = 0; i < fp.count; ++i) order[i] = i;
        std::sort(order, order + fp.count, [&](int32_t a, int32_t b) {
            const int c = compareSpans(texts[a], texts[b]);
            if (c != 0) return c < 0;
            return compareSpans(nm.decodeView(fp.premise[a]->validityId),
                                nm.decodeView(fp.premise[b]->validityId)) < 0;
        });
        for (int32_t i = 0; i < fp.count; ++i) {
            const int32_t premise = order[i];
            // A join binding's row is sealed once per block burst and shared
            // by every later record that cites it
            // (D-874); a premise read by
            // reflexivity has no row and is sealed each time.
            SealedExpressionWithValidity* cell = nullptr;
            if (fp.citations != nullptr && fp.citations->rowOf[premise] >= 0) {
                cell = &fp.citations->rows[fp.citations->rowOf[premise]];
                if (!cell->original.empty()) {
                    fp.sealed[i] = *cell;
                    continue;
                }
            }
            const IntEncodedExpr* pe = fp.premise[premise];
            const StrSpan text = texts[premise];
            const StrSpan scope = nm.decodeView(pe->validityId);
            fp.sealed[i] = SealedExpressionWithValidity{
                SealedString::copyFrom(sealedPages, text.ptr, text.len),
                SealedString::copyFrom(sealedPages, scope.ptr, scope.len) };
            if (cell != nullptr) *cell = fp.sealed[i];
        }
        fp.sealedCount = fp.count;
        fp.premisesSealed = true;
    }

/// @brief Whether a fired head the block already knows is still recorded
///        when the join drops known heads.
///
/// @details
/// The join of a main batch drops a binding whose head the block knows at
/// the head's scope or an ancestor (`join_drop_known_heads`): its record
/// adds no statement and no disintegration signal, only one more history
/// line of a known fact (D-796). These known heads are kept: the head of an
/// induction-hypothesis rule (its products are admitted demand-free,
/// D-356), a firing of a
/// gated OR copy (the finalize deposits its head at the gate's scope,
/// D-797), and a head that ends the block's burst: at `main`, the block's
/// sole remaining goal, or a head whose negation is known at `main` in a
/// primed or recursion block (the reasons of `burstDeactivates`).
///
/// @param memoryBlock   The firing block (read-only, phase 2).
/// @param head          The fired head's text.
/// @param headId        The head's name id in the block, 0 when the block
///                      knows the head without holding its name.
/// @param scopeId       The scope the head is fired at.
/// @param recursionHead The rule is an induction-hypothesis rule of the
///                      block.
/// @param ruleText      The fired rule's text as installed.
/// @param scratchArena  The worker's scratch arena, for the negated head's
///                      bytes (released on return).
/// @return True when the record is kept; false when it is dropped.
/// @invariant Mutates nothing; never mints in the `NameMap`; a compressor
///            batch keeps every derivation (asserted).
/// @see fireRuleRecord, burstDeactivates.
bool HashRuleEvaluator::knownHeadKept(const Memory& memoryBlock, StrSpan head, NameId headId,
        NameId scopeId, bool recursionHead, StrSpan ruleText, ScratchArena& scratchArena) const {
    assert(!parameters.compressor_mode && "knownHeadKept: a compressor batch keeps every derivation");
    if (recursionHead) return true;
    const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
    if (gatedRegistry.hasCopies() && gatedRegistry.find(ruleText) >= 0) return true;
    if (scopeId != NameMap::MAIN_ID) return false;
    if (memoryBlock.intToBeProved.count() == 1
        && memoryBlock.intToBeProved.lookup(packStatementKey(headId, NameMap::MAIN_ID)) != 0)
        return true;
    if (!memoryBlock.primedForContradiction && !memoryBlock.isPartOfRecursion) return false;
    ScratchScope negationScope(scratchArena);
    const NameId negationId =
        memoryBlock.nameMap.lookup(gl::DefinitionExpansion::negateScratch(scratchArena, head));
    return memoryBlock.intKnownStatements.find(StatementKey{ negationId, NameMap::MAIN_ID }) != nullptr;
}

/// @brief Fire one rule record on one premise set: write its head, marker or
///        demand record onto the task's pages, or nothing when a gate of
///        the record rejects it.
///
/// @details
/// The record half of a firing: the join rule record of a complete
/// binding. The head template is instantiated through @p brPairs (the
/// decimal of each variable to its name) and stripped of `u_`; the deposit
/// scope joins the consensus with the rule's scope (I-38) and bounces on a
/// closed scope. A demand record (D-267) needs pure premises unless it is an
/// integration or goal demand, a really missing ground premise (D-358) and
/// witnesses within the iteration cap (I-171). A head record carries the
/// level run, the origin (the rule, then the sealed premises), the
/// disintegration decision (D-241, D-29), the induction-hypothesis mark
/// (D-356), the OR-disintegration permission (D-32, I-184) and whether the
/// head is known already (Site F, I-56). A marker record needs pure premises
/// unless it is a goal demand (D-574) and carries the staged admission
/// value (keys, remaining arguments, the marker's bare arguments).
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param fp          The premise set (`prepareFiringPremises`); its
///                    sealed texts are made on the first head record.
/// @param lmv         The rule record's data.
/// @param ruleIn      The interner of the record's ids: the block's, or the
///                    theorem store's for a store rule.
/// @param fromStore   The record is a theorem store rule (D-663).
/// @param brPairs     Per variable, its decimal and its name.
/// @param numNormVars How many variables @p brPairs holds.
/// @param coreId      The worker's scratch slot.
/// @param sealedPages The task's page set the record is appended to.
/// @see prepareFiringPremises, applyFiringRecords.
void HashRuleEvaluator::fireRuleRecord(const Memory& memoryBlock, FiringPremises& fp,
        const LmvBlobView& lmv, const ValueInterner& ruleIn, bool fromStore,
        const StrReplacement* brPairs, NameId numNormVars, unsigned coreId,
        SealedPageSet& sealedPages) {
        const NameMap& nm = memoryBlock.nameMap;
        const auto seal = [&sealedPages](const StrSpan& s) {
            return SealedString::copyFrom(sealedPages, s.ptr, s.len);
        };
        ScratchArena& scratchArena = scratchArenas().forSlot(coreId);
        ScratchArena& genArena = genScratchArenas().forSlot(coreId);
        const NameId consensusValidityId = fp.consensusValidityId;
        const StrSpan validityView = fp.validityView;
        const bool pure = fp.pure;
        const int* const combinedBuf = fp.combinedLevels;
        const int combinedCount = fp.combinedCount;
        const int iteration = fp.iteration;

        // A store rule cited in the block: its copy text's id in the block's
        // rule interner, minted at the arrival (non-minting lookup here).
        const auto blockRuleIdOfStoreRule = [&](const ValueInterner& storeRules, int32_t storeId) {
            const int32_t id = memoryBlock.ruleInterner.lookup(storeRules.decodeView(storeId));
            assert(id != 0
                && "fireRuleRecord: a store rule's copy text was never minted in the block");
            return id;
        };
        // A closed theorem's rule is never one of the block's induction
        // implications (they carry the induction variable); asserted by text.
        const auto storeRuleIsInductionHypothesis = [&](const ValueInterner& storeRules, int32_t storeId) {
            const StrSpan text = storeRules.decodeView(storeId);
            assert((memoryBlock.recursionAuxyImplId == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionAuxyImplId), text))
                && (memoryBlock.recursionProductImplId == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionProductImplId), text))
                && (memoryBlock.recursionPartnerImplIds[0] == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[0]), text))
                && (memoryBlock.recursionPartnerImplIds[1] == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[1]), text))
                && (memoryBlock.recursionPartnerImplIds[2] == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[2]), text))
                && (memoryBlock.recursionPartnerImplIds[3] == 0
                    || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[3]), text))
                && "fireRuleRecord: a store rule is an induction implication");
            (void)text;
            return false;
        };

        // Per-value hot window: the replace/strip intermediate dies
        // with this iteration. rplExpr2 materializes once — it
        // escapes into the FiringRecord and feeds the string-keyed
        // probes (record fields move to sealed pages in the handoff
        // step).
        ScratchScope valueScope(scratchArena);
        const ScratchString rplScratch1 = replaceKeysScratch(
            scratchArena, ruleIn.decodeView(lmv.valueId()),
            brPairs, numNormVars);
        const ScratchString rplScratch2 =
            replaceUSubstringsScratch(scratchArena, StrSpan(rplScratch1));

        // Cross-scope validity check (D-55): comparability, not
        // strict equality — a rule registered at an ancestor scope
        // of the consensus (e.g. K mutual-exclusion implications at
        // the OR's parent scope, fact at an OR-introduction subproof
        // descendant) is a legitimate firing. Mirrors the
        // request-generation-side rule documented in
        // `02_hash_engine.md` §Locality semantics.
        // The rule's scope id was minted at install and rides on
        // the LMV — no per-firing lookup (D-116's read-only burst
        // is preserved; this is not even a read of the NameMap).
        const NameId lmvVid = lmv.validityId();
        assert((!fromStore || lmvVid == NameMap::MAIN_ID)
            && "fireRuleRecord: a store rule lives at main");
        // I-38: the deposit scope is the join over ALL
        // constituents — the premises AND the rule. A rule deeper
        // than the premise consensus (e.g. a K rule of an
        // or-statement living at a branch scope, fired on main
        // facts) deposits at the RULE's scope: its knowledge is
        // conditioned on that branch context and must never leak
        // into the shallower consensus. A rule in an `_if_` scope
        // the consensus sees through a contradiction scope deposits
        // at the consensus (D-732). Shared by the
        // head-record and marker-staging branches below.
        NameId hitValidityId = 0;
        if (!gl::ScopeSyntax::joinFactScopes(nm, consensusValidityId, lmvVid,
                                             hitValidityId)) {
            return;
        }
        const StrSpan hitValidityView =
            (hitValidityId == consensusValidityId)
                ? validityView : nm.decodeView(hitValidityId);
        // The record's scope: a join record at `main` shares one sealed
        // copy per burst (D-874); every other
        // record seals its own.
        const auto sealScope = [&]() -> SealedString {
            if (fp.citations == nullptr || hitValidityId != NameMap::MAIN_ID) return seal(hitValidityView);
            if (fp.citations->mainScope.empty()) fp.citations->mainScope = seal(hitValidityView);
            return fp.citations->mainScope;
        };
        if (hitValidityId != consensusValidityId) {
            // The closed-scope wipe filter ran on the consensus
            // ancestors only (per-request); a deeper deposit
            // target must bounce on the same filter.
            bool hitFiltered = false;
            for (int32_t ancK = 0,
                 ancN = nm.ancLen(hitValidityId);
                 ancK < ancN; ++ancK) {
                if (memoryBlock.intValidityNamesToFilter.contains(
                        nm.ancAt(hitValidityId, ancK))) {
                    hitFiltered = true;
                    break;
                }
            }
            if (hitFiltered) return;
        }

        if (lmv.ordis2Demand()) {
            // Demand branch (D-267): the
            // rule matched everything except its qualifying slot,
            // and rplScratch2 IS the ground missing premise (every
            // value token was subkey-bound at install; unchangeable
            // u_ args grounded by the u_-strip above). Stage a
            // demand record — an OWN kind, neither head nor marker
            // (maintainer decision 2026-08-10: no marker anywhere
            // in the ordis2 machinery): checked FIRST so neither
            // sibling branch ever processes a demand LMV. Nothing
            // of the marker / admission machinery is touched (no
            // admv, no sawMarker path). Ordinary demands require
            // pure premises in every scope, including OR branches.
            // Integration demands are exempt from the purity gate
            // (maintainer decision 2026-08-24,
            // D-357): a goal's
            // integration rule is matched by the goal's own
            // hypothesis-chain witnesses (int_/it_ products the
            // recursion head unpacks without enrolling them as
            // products of recursion), so the impurity that guards
            // general rules against algebra-iteration churn would
            // silence exactly the near-miss the demand exists for.
            const bool integrationDemand =
                lmv.justification() == RuleJustification::integration;
            // A near-miss of a goal's flat integration rule is a
            // goal's demand too: exempt the same way, and it goes
            // to the goal-driven rule search, not to the OR-demand
            // map (D-574).
            const bool goalNearMiss =
                lmv.justification() == RuleJustification::goalDemand;
            if (!pure && !integrationDemand && !goalNearMiss) {
                return;
            }

            // "Really missing" gate (maintainer decision
            // 2026-08-24, D-358):
            // a demand names a premise the rule is waiting for; a
            // ground text already known at the deposit scope or an
            // ancestor is not missing — the full rule fires on the
            // same facts — so no demand is staged. The shared
            // ancestorKnown predicate (Site F semantics), non-minting
            // span lookup; intKnownStatements is burst-fixed, so the
            // verdict is the same here as at apply time.
            {
                const NameId knownOrigId =
                    memoryBlock.nameMap.lookup(StrSpan(rplScratch2));
                if (knownOrigId != 0
                    && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownOrigId, hitValidityId,
                                     /*includeSelf=*/true)) {
                    return;
                }
            }

            // I-171 mirror (maintainer-approved 2026-08-10): a
            // demand whose ground text carries witnesses beyond the
            // per-batch generation cap is not staged — the
            // admission side gates depth the same way, and without
            // this every deeper it_ generation would mint a fresh
            // distinct demand key (the RMW dedup collapses only
            // exact repeats).
            if (admissionPolicy.extractMaxIterationNumber(StrSpan(rplScratch2))
                > parameters.maxIterationNumberVariable) {
                return;
            }

            // Combined level run (request premises + rule levels),
            // sorted-unique — the head branch's computation.
            SealedSpan<int> levelsSpan;
            {
                const int Ln = lmv.levelCount();
                const int total = combinedCount + Ln;
                if (total > 0) {
                    int* tmp = reinterpret_cast<int*>(genArena.resolve(
                        genArena.alloc(
                            total * static_cast<int32_t>(sizeof(int)),
                            static_cast<int32_t>(alignof(int)))));
                    int w = 0;
                    for (int c = 0; c < combinedCount; ++c) tmp[w++] = combinedBuf[c];
                    for (int32_t li = 0; li < lmv.levelCount(); ++li)
                        tmp[w++] = lmv.levelAt(li);
                    std::sort(tmp, tmp + w);
                    const int uniq = static_cast<int>(
                        std::unique(tmp, tmp + w) - tmp);
                    levelsSpan = SealedSpan<int>::copyFrom(sealedPages, tmp, uniq);
                }
            }

            FiringRecord rec;
            rec.isOrdis2Demand = true;
            rec.isGoalNearMiss = goalNearMiss;
            rec.rplExpr2 = seal(StrSpan(rplScratch2));
            rec.validityName = sealScope();
            rec.levels = levelsSpan;
            // A demand cites its rule in the block's interner: a
            // store rule's copy text was minted there at its arrival.
            rec.demandSourceImplId = fromStore
                ? blockRuleIdOfStoreRule(ruleIn, lmv.originalImplicationId())
                : lmv.originalImplicationId();
            rec.joinChunk = fp.joinChunk;
            sealedPages.appendRecord(rec);
        }
        else if (!lmv.isMarker()) {
            // A join batch does not record a head the block knows at `main`
            // (as a statement of its own, or as an anchor fact it reads from
            // the shared store): the binding is one more derivation of a
            // known fact, with no statement and no disintegration signal to
            // add (D-872). `main` is an ancestor of
            // every scope, so the head is known wherever it would be put.
            if (fp.skipKnownHead) {
                const NameId headId = memoryBlock.nameMap.lookup(StrSpan(rplScratch2));
                if (headId != 0
                    && gl::StatementKnowledge::ancestorKnown(memoryBlock, headId, NameMap::MAIN_ID,
                                                             /*includeSelf=*/true))
                    return;
                if (memoryBlock.readsSharedFacts
                    && gl::sharedFactStore().factOfText(StrSpan(rplScratch2)) >= 0)
                    return;
            }
            // Site F mirror — gate the deposit on the same already-known
            // ancestor-scan addExprToMemoryBlock runs at entry: a head
            // already known at any ancestor scope records no fresh
            // statement and no disintegration signal, only its history
            // line (I-56). intKnownStatements is burst-fixed, so the
            // result is the same whether computed here or at apply time;
            // it is carried in the record. Compressor mode keeps multiples.
            bool alreadyKnown = false;
            NameId knownHeadId = 0;
            if (!parameters.compressor_mode) {
                // Non-minting lookups (parallel read-only LB,
                // D-116). The consensus validity is already an id.
                // rplExpr2 (the fired head) may
                // not be interned yet -> 0, which is never a key in
                // intKnownStatements, so the scan correctly reports
                // not-already-known without minting the head here (it is
                // interned later at deposit time in applyFiringRecords).
                // Span probe over the value-scratch bytes — the
                // NameMap span lookup overload is non-minting, so no
                // per-firing heap std::string on this hot path. The
                // scan is the shared `ancestorKnown` predicate (the
                // single definition of the Site F contract).
                knownHeadId = memoryBlock.nameMap.lookup(StrSpan(rplScratch2));
                const NameId valId  = hitValidityId;
                alreadyKnown = knownHeadId != 0
                    && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownHeadId, valId,
                                     /*includeSelf=*/true);
                // A block that reads shared anchor facts knows what the
                // anchor block knows without holding a row of it: a head
                // that is an anchor fact adds no statement here either, as
                // when the fact's mailed copy was a row of this block
                // (D-868).
                if (!alreadyKnown && memoryBlock.readsSharedFacts)
                    alreadyKnown = gl::sharedFactStore().factOfText(StrSpan(rplScratch2)) >= 0;
            }
            // The join of a main batch does not record a head the block knows
            // at the head's scope or an ancestor (D-796): one more derivation
            // of a known fact, with no statement and no disintegration signal
            // to add. Some known heads are kept (`knownHeadKept`,
            // D-903).
            if (fp.dropKnownHead && alreadyKnown) {
                const bool recursionHead = fromStore
                    ? storeRuleIsInductionHypothesis(ruleIn, lmv.originalImplicationId())
                    : memoryBlock.isInductionHypothesisRule(lmv.originalImplicationId());
                if (!knownHeadKept(memoryBlock, StrSpan(rplScratch2), knownHeadId, hitValidityId,
                                   recursionHead, ruleIn.decodeView(lmv.originalImplicationId()),
                                   scratchArena))
                    return;
            }
            // Per-firing level set: the request's combinedLevels plus
            // this rule's own levels, sorted-unique on the gen-scratch
            // byte-bump tier, then sealed onto the page set as the
            // record's level span (the former std::set<int>).
            SealedSpan<int> levelsSpan;
            {
                const int Ln = lmv.levelCount();
                const int total = combinedCount + Ln;
                if (total > 0) {
                    int* tmp = reinterpret_cast<int*>(genArena.resolve(
                        genArena.alloc(
                            total * static_cast<int32_t>(sizeof(int)),
                            static_cast<int32_t>(alignof(int)))));
                    int w = 0;
                    for (int c = 0; c < combinedCount; ++c) tmp[w++] = combinedBuf[c];
                    for (int32_t li = 0; li < lmv.levelCount(); ++li) {
                        // Rule level sets are empty-or-real by
                        // construction (I-51 mail contract; local
                        // installs carry derivation levels) — the
                        // {-1} statement tier never reaches them.
                        assert(lmv.levelAt(li) >= 0
                            && "rule level set carries the non-derived tier");
                        tmp[w++] = lmv.levelAt(li);
                    }
                    std::sort(tmp, tmp + w);
                    const int uniq = static_cast<int>(
                        std::unique(tmp, tmp + w) - tmp);
                    levelsSpan = SealedSpan<int>::copyFrom(sealedPages, tmp, uniq);
                }
            }

            // Origin tail goes straight onto the sealed pages at the
            // record fill below: the implication source, then the
            // hit's sorted premises (sealed once per hit, lazily).
            if (!fp.premisesSealed) sealFiringPremises(memoryBlock, fp, sealedPages);

            // Rule-intrinsic half of the disintegration decision:
            // derived once at install (integration justification /
            // or-intro shape => not allowed,
            // D-241). The D-29
            // clauses below are the firing-context half and can only
            // further restrict.
            bool doNotDisintegrate = !lmv.disintegrationAllowed();
            // D-29 two-part disintegration gate (only active when
            // incubator_mode && !ban_disintegration — the SE2 /
            // FTA-rung-1 combination):
            //   (1) anchor LB: ALWAYS block disintegration (anchor never
            //       disintegrates in this mode — its job is broadcast +
            //       handle external rules without local fan-out).
            //   (2) non-anchor LB: block disintegration unless at least
            //       one matched premise is in this LB's
            //       intLocalEncodedStatementsSet (i.e. the rule was
            //       triggered at least partly by THIS LB's own derivation
            //       work, not solely by anchor / external-rule inputs;
            //       incubator-derived theorem rules no longer reach a
            //       non-anchor LB at all -- the root's log has one
            //       reader, D-332 --
            //       so here the external inputs are the pool lemmas).
            // Without (1) the prover crashed at burst 2 / ~4570 exprs.
            // Without (2) the prover crashed at burst 3 / ~7686 exprs.
            // Both clauses are load-bearing.
            // Pre-D-29 the prover crashed with NameMap exhaustion (cap
            // 16384) at prover.hpp:807 — fold/sequence/etc. external
            // rules from the prior IncubatorGauss batch fanning out
            // across local (in[X, N]) rows.
            if (parameters.incubator_mode && !parameters.ban_disintegration && !doNotDisintegrate) {
                // The shared zero-allocation anchor-LB predicate
                // (exprKey starts with "(" + anchor name).
                if (blockIdentity.isAnchorLb(memoryBlock)) {
                    doNotDisintegrate = true;
                } else {
                    // O(1) packed probes on the premises' int rows —
                    // an exists-check, so premise order is irrelevant.
                    bool hasLocalPremise = false;
                    for (int32_t i = 0; i < fp.count; ++i) {
                        if (memoryBlock.intLocalEncodedStatementsSet.contains(
                                packStatementKey(fp.premise[i]->originalId,
                                                 fp.premise[i]->validityId))) {
                            hasLocalPremise = true;
                            break;
                        }
                    }
                    if (!hasLocalPremise) doNotDisintegrate = true;
                }
            }



            // Capture the head deposit. applyFiringRecords sorts the
            // burst's records into canonical order and applies them:
            // the history line into sameIterationInternalMail's
            // exprOriginMap and, when the head is not already known,
            // the statement and its disintegrationSignals. Capturing instead of depositing
            // inline makes the cap-bounded addOrigin selection and the
            // disintegrationSignals last-write partition-independent —
            // the property the LB split relies on.
            // See D-117.
            {
                FiringRecord rec;
                rec.isMarker = false;
                rec.rplExpr2 = seal(StrSpan(rplScratch2));
                // A join record shares the scope `main`, the tag and the
                // rule's citation with every record of the burst
                // (D-874).
                rec.validityName = sealScope();
                rec.levels = levelsSpan;
                if (fp.citations != nullptr) {
                    if (fp.citations->implicationTag.empty())
                        fp.citations->implicationTag = seal(StrSpan("implication", 11));
                    rec.originTag = fp.citations->implicationTag;
                } else {
                    rec.originTag = seal(StrSpan("implication", 11));
                }
                // Origin run: the implication source, then the hit's
                // sorted premises — assembled in a stack buffer
                // (bounded by the request's premise count) and sealed
                // onto the page set as one span.
                SealedExpressionWithValidity originBuf[
                    1 + ExecutionParameters::MAX_EXPRESSIONS + 2];
                if (fp.citations != nullptr && !fp.citations->rule.original.empty()) {
                    originBuf[0] = fp.citations->rule;
                } else {
                    originBuf[0] = SealedExpressionWithValidity{
                        seal(ruleIn.decodeView(lmv.originalImplicationId())),
                        seal(nm.decodeView(lmv.validityId())) };
                    if (fp.citations != nullptr) fp.citations->rule = originBuf[0];
                }
                for (int pi = 0; pi < fp.sealedCount; ++pi)
                    originBuf[1 + pi] = fp.sealed[pi];
                rec.originDeps =
                    SealedSpan<SealedExpressionWithValidity>::copyFrom(
                        sealedPages, originBuf, 1 + fp.sealedCount);
                rec.doNotDisintegrate = doNotDisintegrate;
                // The induction implication's head is the induction
                // hypothesis: its disintegration products are admitted
                // demand-free (D-356).
                // Identity = the rule's producer implication id against
                // the block's installed induction implications (none
                // outside recursion step blocks).
                rec.recursionHead = fromStore
                    ? storeRuleIsInductionHypothesis(ruleIn, lmv.originalImplicationId())
                    : memoryBlock.isInductionHypothesisRule(lmv.originalImplicationId());
                // Park-first (I-184):
                // a single-exclusion rule IS a disintegration product,
                // but its fired reduced-or head must not open a cohort
                // via route (b) — allowOrProbe stays untouched, so the
                // head parks in rejectedMapOrdis and opens only from
                // the compound-demand map.
                rec.allowOrDisintegration =
                    lmv.productOfDisintegration()
                    && !lmv.subsetExclusion();
                rec.alreadyKnown = alreadyKnown;
                rec.iteration = iteration;
                rec.joinChunk = fp.joinChunk;
                sealedPages.appendRecord(rec);
            }
        }
        else {
            // Algebraic premises cannot demand another construction.
            // The same purity guard applies inside OR branches. A
            // goal-driven marked-head implication is exempt: a goal
            // installed it for the missing output of one operator
            // premise (D-574).
            if (!pure
                && lmv.justification() != RuleJustification::goalDemand) {
                return;
            }

            StagedAdmissionValue admv;
            {
                // Replaced key elements in rule order: each stripped
                // result is sealed onto the page set, the view array
                // assembled in a gen-scratch buffer, then sealed as the
                // staged value's key span.
                const int kn = lmv.keyIdCount();
                if (kn > 0) {
                    SealedString* keyBuf = reinterpret_cast<SealedString*>(
                        genArena.resolve(genArena.alloc(
                            kn * static_cast<int32_t>(sizeof(SealedString)),
                            static_cast<int32_t>(alignof(SealedString)))));
                    for (int k = 0; k < kn; ++k) {
                        ScratchScope keyScope(scratchArena);
                        const ScratchString tmp = replaceKeysScratch(
                            scratchArena, ruleIn.decodeView(lmv.keyIdAt(k)),
                            brPairs, numNormVars);
                        keyBuf[k] = seal(StrSpan(replaceUSubstringsScratch(
                            scratchArena, StrSpan(tmp))));
                    }
                    admv.key = SealedSpan<SealedString>::copyFrom(
                        sealedPages, keyBuf, kn);
                }
            }

            // Remaining args: zero-copy views over the cold bytes
            // (stable while resident), sort + dedupe by content,
            // seal in lex order — the former
            // decodeValueVectorToSet set, flattened.
            {
                // Remaining args: decode the views into a gen-scratch
                // span buffer, sort + dedupe by content, seal the
                // unique run onto the page set in lex order (the former
                // decodeValueVectorToSet set, flattened).
                const int rn = lmv.remainingCount();
                if (rn > 0 && fp.citations != nullptr && fp.citations->remainingSealed) {
                    // The rule's sorted remaining arguments are sealed once
                    // per rule and burst of a join
                    // (D-874).
                    admv.remainingArgsSorted = fp.citations->remaining;
                } else if (rn > 0) {
                    StrSpan* remSpans = reinterpret_cast<StrSpan*>(
                        genArena.resolve(genArena.alloc(
                            rn * static_cast<int32_t>(sizeof(StrSpan)),
                            static_cast<int32_t>(alignof(StrSpan)))));
                    for (int ri = 0; ri < rn; ++ri)
                        remSpans[ri] = ruleIn.decodeView(lmv.remainingArgIdAt(ri));
                    std::sort(remSpans, remSpans + rn,
                        [](const StrSpan& a, const StrSpan& b) {
                            return compareSpans(a, b) < 0;
                        });
                    SealedString* remBuf = reinterpret_cast<SealedString*>(
                        genArena.resolve(genArena.alloc(
                            rn * static_cast<int32_t>(sizeof(SealedString)),
                            static_cast<int32_t>(alignof(SealedString)))));
                    int uniq = 0;
                    for (int ri = 0; ri < rn; ++ri) {
                        if (ri == 0
                            || !equalSpans(remSpans[ri], remSpans[ri - 1]))
                            remBuf[uniq++] = seal(remSpans[ri]);
                    }
                    admv.remainingArgsSorted =
                        SealedSpan<SealedString>::copyFrom(
                            sealedPages, remBuf, uniq);
                    if (fp.citations != nullptr) {
                        fp.citations->remaining = admv.remainingArgsSorted;
                        fp.citations->remainingSealed = true;
                    }
                }
            }
            admv.standardMaxAdmissionDepth = parameters.maxIterationNumberVariable;
            admv.standardMaxSecondaryNumber = parameters.standardMaxSecondaryNumber;
            admv.flag = false;
            // The ordis-route tag travels rule -> staged value -> the
            // drained admission blob; a plain uint8 copy, no interner
            // touch (the frozen mint sequence is untouched).
            admv.ordisOnly = lmv.ordisOnly();

            // The templateInterner probe and the compiledExpressions
            // read below run span-native — the probe on the existing
            // (StrSpan, StrSpan) lookupTemplateKey overload and the
            // category read through the compiledEntity reader fence
            // (I-137). No per-row std::string is
            // materialized on this hot capture edge.

            // Zero-copy arg slicing, then sort + dedupe the
            // non-marker args in place — the former
            // std::set<std::string> as a flat sorted-unique sequence
            // (same lex order, same dedup, "marker" never lands).
            StrSpan argSpans[ExecutionParameters::MAX_ARITY];
            const int32_t argCount = getArgsSpans(
                StrSpan(rplScratch2), argSpans,
                ExecutionParameters::MAX_ARITY);
            const StrSpan markerSpan("marker", 6);
            StrSpan bareArgs[ExecutionParameters::MAX_ARITY];
            int32_t bareCount = 0;
            bool sawMarker = false;
            for (int32_t ai = 0; ai < argCount; ++ai) {
                if (equalSpans(argSpans[ai], markerSpan)) {
                    sawMarker = true;
                    continue;
                }
                bareArgs[bareCount++] = argSpans[ai];
            }
            assert(sawMarker && "marker rule head lost its marker");
            (void)sawMarker;
            std::sort(bareArgs, bareArgs + bareCount,
                [](const StrSpan& a, const StrSpan& b) {
                    return compareSpans(a, b) < 0;
                });
            int32_t uniqueArgCount = 0;
            for (int32_t ai = 0; ai < bareCount; ++ai) {
                if (ai == 0
                    || !equalSpans(bareArgs[ai], bareArgs[ai - 1])) {
                    bareArgs[uniqueArgCount++] = bareArgs[ai];
                }
            }

            const LogicalEntity* markerEntity =
                definitions.compiledEntity(extractExpressionSpan(StrSpan(rplScratch2)));
            assert(markerEntity && "marker rule head core expression must be compiled");

            // Capture the marker deposit. applyFiringRecords replays it
            // in canonical order: deferredIntegrationPreps (the
            // integration-template registration) and admissionKeysAlgebra (the algebra-
            // admissionMap staging drained by drainAdmissionKeysAlgebra in
            // firing order). Capturing keeps the staged-vector drain order
            // partition-independent. See D-117.
            {
                FiringRecord rec;
                rec.isMarker = true;
                rec.rplExpr2 = seal(StrSpan(rplScratch2));
                rec.validityName = sealScope();
                // The fired copy: the deferred preparation of the
                // missing premise serves the goal of the copy's
                // integration rule (D-777);
                // a store rule's copy is cited by its block id, as a
                // demand cites it.
                rec.demandSourceImplId = fromStore
                    ? blockRuleIdOfStoreRule(ruleIn, lmv.originalImplicationId())
                    : lmv.originalImplicationId();
                // Bare args are bounded by MAX_ARITY, so seal them
                // through a stack buffer onto the page set as one span.
                SealedString markerArgsBuf[ExecutionParameters::MAX_ARITY];
                for (int32_t ai = 0; ai < uniqueArgCount; ++ai)
                    markerArgsBuf[ai] = seal(bareArgs[ai]);
                rec.markerArgsSorted = SealedSpan<SealedString>::copyFrom(
                    sealedPages, markerArgsBuf, uniqueArgCount);
                rec.admv = admv;
                rec.joinChunk = fp.joinChunk;
                sealedPages.appendRecord(rec);
            }
        }
    }

/// @brief Canonically order one hashburst's firing records when needed,
        ///        then apply their deposits to the LB.
        ///
        /// @details
        /// Consumer of the `FiringRecord`s of one block's Phase 2 — written by
        /// `fireRuleRecord` (the join) — handed in as the LB's sealed part sets in part order, each
        /// carrying its records on its own record chain
        /// (`SealedPageSet::forEachRecord`, append order). Sorting before
        /// applying makes the cap-bounded `addOrigin`
        /// selection, the per-head `disintegrationSignals` last-write, and the
        /// `admissionKeysAlgebra` / `deferredIntegrationPreps` drain order a
        /// function of the firing SET rather than the request-generation ORDER —
        /// the determinism the LB split depends on (a partition of the rules
        /// reproduces the same merged deposits). The sort is a pointer INDEX
        /// permutation over the chains' stable payload addresses under the same
        /// strict total content order (I-77): a strict-total-order sort has a
        /// unique output sequence and content-identical duplicates are
        /// byte-indistinguishable in the deposit stream, so the index sort's
        /// deposit sequence is byte-identical to the former in-place record
        /// sort regardless of input permutation and sort algorithm. Head
        /// records deposit, when not already known,
        /// `sameIterationInternalMail.statements` + `.exprOriginMap` +
        /// `.disintegrationSignals`. Marker records feed `deferredIntegrationPreps`,
        /// `admissionKeysAlgebra`. In a strong step block, a head fired by a
        /// strong-step copy cites the copy's original rule
        /// (`DemandBuiltRuleRegistry::citedRule`, D-628).
        ///
        /// @param memoryBlock LB whose containers receive the deposits.
        /// @param parts     The LB's sealed part sets in part order; each set's
        ///                  record chain is read in append order (never
        ///                  mutated).
        /// @param partCount Number of part sets (`>= 0`; 0 deposits nothing).
        /// @param lastJoinChunk The last chunk of the join's enumeration whose
        ///                  records are applied: a record with a higher
        ///                  `FiringRecord::joinChunk` is left out. The finalize
        ///                  of a block the join stopped early passes the stop
        ///                  line's chunk, so the applied records are those of
        ///                  the unsplit block whichever part fired them; every
        ///                  other caller keeps the default (every record).
        /// @see `fireRuleRecord` — the records' producer.
        /// @see `FiringRecord` — the record shape.
        /// @see `D-117`.
void HashRuleEvaluator::applyFiringRecords(Memory& memoryBlock,
        SealedPageSet* const* parts, int32_t partCount,
        int32_t lastJoinChunk) {
        // This finalize worker's slot + gen-scratch arena frame (the house
        // slot idiom): the record-pointer list and the sort index below are
        // per-call scratch, reclaimed by the single-exit popTo. The deposit
        // doors write LB-arena cold containers, interners, and heap staging
        // vectors — never this slot's gen arena — so the frame is LIFO-safe.
        const unsigned slot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : genScratchArenas().slotCount() - 1;
        ScratchArena& gArena = genScratchArenas().forSlot(slot);
        const ArenaOffset mark = gArena.cursor();

        // Collect the records' stable payload addresses part by part (part
        // order), each chain in append order — exactly the concatenation
        // sequence the former per-task-vector merge produced.
        DirtyState refsDirty = DirtyState::Clean;
        PagedVector<const FiringRecord*> refs(&gArena, &refsDirty);
        {
            RT_SCOPE_HERE("FIN_COLLECT_RECORDS");
            for (int32_t p = 0; p < partCount; ++p) {
                parts[p]->forEachRecord<FiringRecord>([&](const FiringRecord& r) {
                    // A record of a chunk after the stop line's was fired
                    // by a part that had not yet seen the line.
                    if (r.joinChunk > lastJoinChunk) return;
                    refs.push_back(&r);
                });
            }
            RT_NOTE_ITERATIONS_HERE(refs.size());
        }

        const int32_t total = refs.size();
        const auto recordLess =
                [&memoryBlock](const FiringRecord& a, const FiringRecord& b) -> bool {
                // Sealed views compare by content (compareSpans ==
                // std::string byte order), so the canonical order is
                // byte-identical to the former string-member sort.
                int c = compareSpans(StrSpan(a.rplExpr2), StrSpan(b.rplExpr2));
                if (c != 0) return c < 0;
                c = compareSpans(StrSpan(a.validityName), StrSpan(b.validityName));
                if (c != 0) return c < 0;
                if (a.isMarker != b.isMarker) return a.isMarker < b.isMarker; // head before marker
                // Demand records are an OWN kind (isMarker false — no
                // marker anywhere in the ordis2 machinery); the
                // discriminator separates them from heads at equal
                // (rplExpr2, validity), then they order on (levels,
                // decoded source rule) — content compares only (I-84),
                // completing the strict total order for the kind (I-77).
                if (a.isOrdis2Demand != b.isOrdis2Demand)
                    return a.isOrdis2Demand < b.isOrdis2Demand;
                if (a.isOrdis2Demand) {
                    const int32_t na = a.levels.size();
                    const int32_t nb = b.levels.size();
                    const int32_t mn = na < nb ? na : nb;
                    for (int32_t i = 0; i < mn; ++i) {
                        if (a.levels[i] != b.levels[i])
                            return a.levels[i] < b.levels[i];
                    }
                    if (na != nb) return na < nb;
                    if (a.demandSourceImplId != b.demandSourceImplId) {
                        const int cs = compareSpans(
                            memoryBlock.ruleInterner.decodeView(
                                a.demandSourceImplId),
                            memoryBlock.ruleInterner.decodeView(
                                b.demandSourceImplId));
                        assert(cs != 0
                            && "distinct rule ids decode to equal bytes — "
                               "interner injectivity broken");
                        return cs < 0;
                    }
                    // An ordinary and a near-miss demand of one rule and
                    // slot differ only in their kind (D-574).
                    return a.isGoalNearMiss < b.isGoalNearMiss;
                }
                if (!a.isMarker) {
                    c = compareSpans(StrSpan(a.originTag), StrSpan(b.originTag));
                    if (c != 0) return c < 0;
                    if (a.originDeps.size() != b.originDeps.size())
                        return a.originDeps.size() < b.originDeps.size();
                    for (int32_t i = 0; i < a.originDeps.size(); ++i) {
                        c = compareSpans(StrSpan(a.originDeps[i].original),
                                         StrSpan(b.originDeps[i].original));
                        if (c != 0) return c < 0;
                        c = compareSpans(StrSpan(a.originDeps[i].validityName),
                                         StrSpan(b.originDeps[i].validityName));
                        if (c != 0) return c < 0;
                    }
                    {
                        // Sorted-unique int spans compare lexicographically —
                        // byte-identical to the former std::set<int> order.
                        const int32_t na = a.levels.size();
                        const int32_t nb = b.levels.size();
                        const int32_t mn = na < nb ? na : nb;
                        for (int32_t i = 0; i < mn; ++i) {
                            if (a.levels[i] != b.levels[i])
                                return a.levels[i] < b.levels[i];
                        }
                        if (na != nb) return na < nb;
                    }
                    if (a.doNotDisintegrate != b.doNotDisintegrate)
                        return a.doNotDisintegrate < b.doNotDisintegrate;
                    if (a.allowOrDisintegration != b.allowOrDisintegration)
                        return a.allowOrDisintegration < b.allowOrDisintegration;
                    if (a.alreadyKnown != b.alreadyKnown) return a.alreadyKnown < b.alreadyKnown;
                    return false;
                }
                // Element-wise lex over the sealed vectors — exactly the
                // former std::vector<std::string> / std::set<std::string>
                // lexicographical orderings on the same content.
                const auto lexLess3 = [](const SealedSpan<SealedString>& x,
                                         const SealedSpan<SealedString>& y) -> int {
                    const int32_t n = x.size() < y.size() ? x.size() : y.size();
                    for (int32_t i = 0; i < n; ++i) {
                        const int e = compareSpans(StrSpan(x[i]), StrSpan(y[i]));
                        if (e != 0) return e;
                    }
                    if (x.size() != y.size())
                        return x.size() < y.size() ? -1 : 1;
                    return 0;
                };
                c = lexLess3(a.admv.key, b.admv.key);
                if (c != 0) return c < 0;
                c = lexLess3(a.markerArgsSorted, b.markerArgsSorted);
                if (c != 0) return c < 0;
                c = lexLess3(a.admv.remainingArgsSorted,
                             b.admv.remainingArgsSorted);
                if (c != 0) return c < 0;
                // Content-equal markers of two copies: the copy decides the
                // goal the missing premise serves; ordered by decoded rule
                // text (D-777).
                assert(a.demandSourceImplId > 0 && b.demandSourceImplId > 0
                    && "applyFiringRecords: a marker record without its copy");
                if (a.demandSourceImplId != b.demandSourceImplId) {
                    const int cs = compareSpans(
                        memoryBlock.ruleInterner.decodeView(a.demandSourceImplId),
                        memoryBlock.ruleInterner.decodeView(b.demandSourceImplId));
                    assert(cs != 0
                        && "distinct rule ids decode to equal bytes — "
                           "interner injectivity broken");
                    return cs < 0;
                }
                return false;
            };
#if RT_MEASUREMENT
        // The whole sort runs in the constructor of `sorted`; the scope closes
        // right after it. `iter` = the records sorted.
        std::optional<gl::rt_tracker::RTScopeHere> sortScope;
        sortScope.emplace("FIN_SORT_RECORDS");
        RT_NOTE_ITERATIONS_HERE(total);
#endif
        PagedSortedOrdinals sorted(gArena, total,
            [&refs, &recordLess](int32_t left, int32_t right) {
                return recordLess(*refs[left], *refs[right]);
            }, ExecutionParameters::kFiringRecordSortChunk);
#if RT_MEASUREMENT
        sortScope.reset();
#endif

        const int maxOrigins = parameters.compressor_mode
            ? parameters.compressor_max_origins_per_expr
            : parameters.max_origin_per_expr;
        // Strong-step copies live in strong step blocks only.
        const DemandBuiltRuleRegistry& copyRegistry = DemandBuiltRuleRegistry::instance();
        const bool citeCopyOriginals = memoryBlock.strongStepBlock && copyRegistry.hasCopies();
        // Gated OR copies of eager OR-headed theorem rules
        // (D-728).
        const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
        const bool gatedCopies = gatedRegistry.hasCopies();
        // Bracket lemmas, whose heads may be forced
        // (D-881).
        const bool bracketLemmas = BracketLemmaRegistry::instance().count() > 0;

        // The block's open `_if_` scopes, listed at the first hypothesis
        // firing that would open one and extended by the scopes this drain
        // opens (D-724).
        DirtyState openIfDirty = DirtyState::Clean;
        PagedVector<NameId> openIfScopes(&gArena, &openIfDirty);
        bool openIfScopesListed = false;

        // The deposit loop, `iter` = records; it closes after the arena pop
        // below, before the scratch containers' destructors. Each record's
        // time goes to the section of its kind, one clock read per record
        // boundary (hits = records of the kind; a head kind's `iter` = heads
        // that deposited a statement).
        RT_SCOPE_HERE("FIN_DEPOSIT_LOOP");
        RT_NOTE_ITERATIONS_HERE(total);
        RT_RECORD_KINDS(recordKinds);
        for (int32_t ri = 0; ri < total; ++ri) {
            const FiringRecord& rec = *refs[sorted.next()];
            if (rec.isOrdis2Demand) {
                // Demand deposits — an OWN kind, checked FIRST (neither
                // head nor marker; maintainer decision 2026-08-10). They
                // ride their own staging vector (sealed views;
                // performElemPhase2 clears post-drain like the sibling
                // vectors). No admission / marker container is touched
                // here.
                RT_RECORD_KIND(recordKinds, "FIN_STAGE_ORDIS2_DEMAND");
                memoryBlock.admissionKeysOrdis2.push_back(
                    Ordis2DemandRecord{ rec.rplExpr2, rec.validityName,
                                        rec.demandSourceImplId,
                                        rec.levels, rec.isGoalNearMiss });
            } else if (!rec.isMarker) {
                // Sealed views feed the span doors directly — no head-record
                // materialization at this deposit boundary; the doors intern
                // the bytes into the LB's NameMap (statements / signals) and
                // originInterner (origins). Single-threaded drain, so
                // minting is legal. The spans alias the sealed page set,
                // stable until the post-drain sweep frees it (I-3).
                const StrSpan expr(rec.rplExpr2);
                StrSpan validity(rec.validityName);
                // An induction hypothesis firing publishes in a scope of its
                // own, `<firing scope>_boundary_if_<matched premises>`, never
                // in the firing scope; at or below an `_if_` scope it does
                // not fire at all (D-723). A head
                // already known at the firing scope or above keeps its
                // history line there.
                const unsigned ifSlot = (gl::WorkerContext::coreId() >= 0)
                    ? static_cast<unsigned>(gl::WorkerContext::coreId())
                    : scratchArenas().slotCount() - 1;
                ScratchArena& ifArena = scratchArenas().forSlot(ifSlot);
                ScratchScope ifFrame(ifArena);
                ScratchString ifValidity;
                bool partnerMergedFiring = false;
                if (rec.recursionHead) {
                    RT_RECORD_KIND(recordKinds, "FIN_HYPOTHESIS_HEAD");
                    const NameId firingScope = memoryBlock.nameMap.encode(validity);
                    if (gl::ScopeSyntax::atOrBelowIfScope(memoryBlock.nameMap, firingScope)) continue;
                    // Nor does it fire on a constituent a contradiction scope
                    // sees in an `_if_` scope: what one firing publishes is
                    // never the input of the next (D-732).
                    bool seesIfFact = false;
                    for (int32_t i = 0; i < rec.originDeps.size(); ++i) {
                        const NameId depScope = memoryBlock.nameMap.lookup(
                            StrSpan(rec.originDeps[i].validityName));
                        assert(depScope > 0
                            && "applyFiringRecords: a firing constituent's scope is minted");
                        if (gl::ScopeSyntax::atOrBelowIfScope(memoryBlock.nameMap, depScope)) {
                            seesIfFact = true;
                            break;
                        }
                    }
                    if (seesIfFact) continue;
                    // A strong hypothesis stands only at its allowed instances:
                    // the bound value `rec` or a caught value, a variable typed
                    // alone at its own value or at the copy of n
                    // (D-742).
                    if (memoryBlock.strongStepBlock) {
                        const int32_t depN = rec.originDeps.size();
                        StrSpan gatePremises[ExecutionParameters::MAX_EXPRESSIONS + 2];
                        for (int32_t i = 1; i < depN; ++i)
                            gatePremises[i - 1] = StrSpan(rec.originDeps[i].original);
                        const StrSpan rule(rec.originDeps[0].original);
                        const bool product = memoryBlock.recursionProductImplId != 0
                            && equalSpans(rule, memoryBlock.ruleInterner.decodeView(memoryBlock.recursionProductImplId));
                        const NameId chainId = product
                            ? memoryBlock.inductionProductChainId : memoryBlock.inductionDoubleChainId;
                        const StrSpan chain = chainId != 0 ? memoryBlock.nameMap.decodeView(chainId) : StrSpan();
                        for (const int32_t partnerId : memoryBlock.recursionPartnerImplIds)
                            partnerMergedFiring = partnerMergedFiring || (partnerId != 0
                                && equalSpans(rule, memoryBlock.ruleInterner.decodeView(partnerId)));
                        if (!HypothesisFiringGate::allowed(rule, product, gatePremises, depN - 1, expr,
                                validity, chain, partnerMergedFiring))
                            continue;
                    }
                    if (!rec.alreadyKnown) {
                        const int32_t depN = rec.originDeps.size();
                        assert(depN >= 2 && depN <= 1 + ExecutionParameters::MAX_EXPRESSIONS + 2
                            && "applyFiringRecords: a hypothesis firing cites its rule and its premises");
                        StrSpan premises[ExecutionParameters::MAX_EXPRESSIONS + 2];
                        for (int32_t i = 1; i < depN; ++i)
                            premises[i - 1] = StrSpan(rec.originDeps[i].original);
                        const ScratchString payload =
                            gl::ScopeSyntax::ifScopePayloadScratch(ifArena, premises, depN - 1, expr);
                        // One `_if_` scope per hypothesis instance: a firing
                        // identical to an open `_if_` scope of its firing scope,
                        // up to the classes there, publishes nothing
                        // (D-724).
                        if (!openIfScopesListed) {
                            IfScopeIdentity::collectOpenIfScopes(memoryBlock, openIfScopes);
                            openIfScopesListed = true;
                        }
                        if (ifScopeIdentity.hasIdenticalOpenIfScope(memoryBlock, firingScope,
                                StrSpan(payload), openIfScopes))
                            continue;
                        const int32_t namesBefore = memoryBlock.nameMap.nameCount();
                        const NameId ifScope = memoryBlock.nameMap.encodePush(firingScope, StrSpan(payload));
                        if (memoryBlock.nameMap.nameCount() != namesBefore)
                            openIfScopes.push_back(ifScope);
                        // Owned copy: the deposits below mint the NameMap (I-3).
                        const StrSpan ifView = memoryBlock.nameMap.decodeView(ifScope);
                        ifValidity = ScratchString::copyFrom(ifArena, ifView.ptr, ifView.len);
                        validity = StrSpan(ifValidity);
                    }
                }
                // D-728: a
                // gated OR copy's firing is its original rule's firing on the
                // other premises. The gate, the fact that refutes a disjunct,
                // only decides that the copy fires: it is the premise equal to
                // the gate template grounded over the fired head, and it
                // leaves the history and the levels. The levels are the other
                // premises' runs and the rule's own (its carrier's), as a
                // demand-side build counts them.
                const int32_t gatedEntry = gatedCopies
                    ? gatedRegistry.find(StrSpan(rec.originDeps[0].original)) : -1;
#if RT_MEASUREMENT
                // A hypothesis head took its kind at the gates above.
                if (!rec.recursionHead)
                    recordKinds.next(gatedEntry >= 0 ? "FIN_GATED_OR_COPY_HEAD" : "FIN_PLAIN_HEAD");
#endif
                int32_t gateDep = -1;
                int gatedLevels[1024];
                int gatedLevelN = 0;
                bool alreadyKnown = rec.alreadyKnown;
                if (gatedEntry >= 0) {
                    assert(!rec.recursionHead && "applyFiringRecords: a gated OR copy is no hypothesis rule");
                    char ground[kDemandBuiltTextCap];
                    const int32_t groundLength = groundOrParameters(gatedRegistry.gateSpan(gatedEntry), expr,
                        ground, kDemandBuiltTextCap);
                    const StrSpan groundGate(ground, groundLength);
                    const int32_t depN = rec.originDeps.size();
                    for (int32_t i = 1; i < depN && gateDep < 0; ++i)
                        if (equalSpans(StrSpan(rec.originDeps[i].original), groundGate)) gateDep = i;
                    assert(gateDep > 0 && "applyFiringRecords: a gated OR copy's firing holds its gate premise");
                    const auto addRun = [&](NameId id, NameId scope) {
                        const int32_t run = memoryBlock.intStatementLevelsMap.lookup(packStatementKey(id, scope));
                        if (run == 0) return;
                        for (int32_t j = 0; j < memoryBlock.intStatementLevelsMap.runLen(run); ++j) {
                            const int level = memoryBlock.intStatementLevelsMap.valueAt(run, j);
                            if (level < 0) continue;
                            assert(gatedLevelN < 1024 && "applyFiringRecords: gated level run exceeds its capacity");
                            gatedLevels[gatedLevelN++] = level;
                        }
                    };
                    for (int32_t i = 1; i < depN; ++i) {
                        if (i == gateDep) continue;
                        const NameId id = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[i].original));
                        const NameId scope = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[i].validityName));
                        assert(id != 0 && scope != 0 && "applyFiringRecords: a gated copy's premise is minted");
                        addRun(id, scope);
                    }
                    const NameId carrierId = memoryBlock.nameMap.lookup(gatedRegistry.carrierSpan(gatedEntry));
                    const NameId ruleScope = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[0].validityName));
                    assert(carrierId != 0 && ruleScope != 0
                        && "applyFiringRecords: the block knows a gated copy's carrier");
                    addRun(carrierId, ruleScope);
                    std::sort(gatedLevels, gatedLevels + gatedLevelN);
                    gatedLevelN = static_cast<int>(std::unique(gatedLevels, gatedLevels + gatedLevelN) - gatedLevels);
                    // The head goes where the original rule's firing on the
                    // other premises puts it, the scope its history row cites
                    // (D-752); whether it is known
                    // is read at that scope (intKnownStatements is
                    // burst-fixed, so this equals the producer's own probe).
                    NameId constituentScopes[1 + ExecutionParameters::MAX_EXPRESSIONS + 2];
                    assert(depN <= 1 + ExecutionParameters::MAX_EXPRESSIONS + 2
                        && "applyFiringRecords: a gated firing's constituents exceed the producer's bound");
                    for (int32_t i = 0; i < depN; ++i) {
                        constituentScopes[i] = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[i].validityName));
                        assert(constituentScopes[i] != 0
                            && "applyFiringRecords: a gated firing's constituent scope is minted");
                    }
                    const NameId hitScope = memoryBlock.nameMap.lookup(validity);
                    assert(hitScope != 0 && "applyFiringRecords: a gated firing's hit scope is minted");
                    const NameId depositScope = gl::StatementKnowledge::gatedDepositScope(
                        memoryBlock.nameMap, constituentScopes, depN, gateDep, hitScope);
                    if (depositScope != hitScope) {
                        const StrSpan depositView = memoryBlock.nameMap.decodeView(depositScope);
                        ifValidity = ScratchString::copyFrom(ifArena, depositView.ptr, depositView.len);
                        validity = StrSpan(ifValidity);
                        const NameId headId = memoryBlock.nameMap.lookup(expr);
                        alreadyKnown = !parameters.compressor_mode && headId != 0
                            && gl::StatementKnowledge::ancestorKnown(memoryBlock, headId, depositScope,
                                                                     /*includeSelf=*/true);
                    }
                }
                // A head already known at the hit's scope or an ancestor
                // scope adds no statement and no disintegration signal. The
                // firing is still a derivation of that fact and records its
                // history line like every other firing, within the per-key
                // cap (I-56).
                if (!alreadyKnown) {
                    RT_NOTE_ITERATIONS_HERE(1);
                    if (gatedEntry >= 0)
                        insertInternalStatement(memoryBlock.sameIterationInternalMail,
                                                memoryBlock.nameMap, expr, validity,
                                                gatedLevels, gatedLevelN);
                    else
                        insertInternalStatement(memoryBlock.sameIterationInternalMail,
                                                memoryBlock.nameMap, expr, validity,
                                                rec.levels.begin(), rec.levels.size());
                }
                if (parameters.trackHistory) {
                    const OriginTag tag =
                        originTagFromString(StrSpan(rec.originTag));
                    // The capacity mirrors the PRODUCER's own staging
                    // bound (fireRuleRecord assembles
                    // originBuf[1 + MAX_EXPRESSIONS + 2] before sealing);
                    // the assert pins that the consumer's bound tracks
                    // the producer's (Rule 19).
                    OriginDep depsBuf[1 + ExecutionParameters::MAX_EXPRESSIONS + 2];
                    const int32_t depN = rec.originDeps.size();
                    assert(depN <= 1 + ExecutionParameters::MAX_EXPRESSIONS + 2
                        && "originDeps exceed the producer's own staging bound");
                    int32_t historyN = 0;
                    for (int32_t i = 0; i < depN; ++i) {
                        if (i == gateDep) continue;
                        depsBuf[historyN++] = OriginDep{
                            StrSpan(rec.originDeps[i].original),
                            StrSpan(rec.originDeps[i].validityName) };
                    }
                    if (gatedEntry >= 0) depsBuf[0].original = gatedRegistry.originalSpan(gatedEntry);
                    // A strong-step copy's firing cites the original
                    // theorem with the same premises: the history shows
                    // an ordinary firing of the theorem, never the copy
                    // (D-628). The producer (`fireRuleRecord`) cites the
                    // installed text; this is its one consumer.
                    if (citeCopyOriginals)
                        depsBuf[0].original = copyRegistry.citedRule(depsBuf[0].original);
                    // A partner-merged hypothesis's firing is the strong
                    // hypothesis's instance at partner = n: the history cites
                    // the strong hypothesis with the same premises
                    // (D-737).
                    if (partnerMergedFiring)
                        depsBuf[0].original = memoryBlock.ruleInterner.decodeView(memoryBlock.recursionAuxyImplId);
                    addInternalMailOrigin(memoryBlock.sameIterationInternalMail,
                                  memoryBlock.originInterner,
                                  expr, validity, tag, depsBuf, historyN,
                                  maxOrigins);
                }
                if (!alreadyKnown) {
                    // A bracket lemma's head at the `main` of a direct proof
                    // rides the internal mail with the forced flag, so the
                    // absorb of this burst opens it with `force_` witnesses
                    // (D-881).
                    const bool forced = bracketLemmas && bracketOpening.forceBracketHead(memoryBlock, rec, expr);
                    setInternalDisintegrationSignal(
                        memoryBlock.sameIterationInternalMail,
                        memoryBlock.nameMap, expr, validity,
                        rec.doNotDisintegrate, rec.allowOrDisintegration,
                        rec.iteration, rec.recursionHead, /*orSource=*/false, forced);
                }
            } else {
                // A catch gate rule's firing is a permission for its
                // catchers, never an algebra demand or an integration
                // preparation (D-880).
                if (memoryBlock.lbMemory.catchGateKeys.lookup(rec.demandSourceImplId) != 0) {
                    RT_RECORD_KIND(recordKinds, "FIN_STAGE_MARKER");
                    memoryBlock.catchPermissionRecords.push_back(
                        CatchPermissionRecord{ rec.rplExpr2, rec.validityName, rec.demandSourceImplId });
                    continue;
                }
                // Marker deposits stay sealed end-to-end: the staging
                // vectors carry the views, the drains materialize at their
                // mint points, and performElemPhase2 clears the vectors
                // post-drain — before the post-join sweep frees the pages.
                RT_RECORD_KIND(recordKinds, "FIN_STAGE_MARKER");
                memoryBlock.deferredIntegrationPreps.push_back(
                    DeferredIntegrationPrep{ rec.rplExpr2, rec.markerArgsSorted,
                                             rec.validityName, rec.demandSourceImplId });
                memoryBlock.admissionKeysAlgebra.push_back(
                    AdmissionKeyAlgebraRecord{
                        SealedExpressionWithValidity{ rec.rplExpr2,
                                                      rec.validityName },
                        rec.admv });
            }
        }
        // Reclaim the index + the refs list's byte-bump footprint; refs's
        // page-tier pages are freed by its destructor (independent tier).
        gArena.popTo(mark);
    }
}
