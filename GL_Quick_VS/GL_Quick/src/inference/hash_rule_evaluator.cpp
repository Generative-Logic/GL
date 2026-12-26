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
#include "../memory_infra/arena_stack.hpp"
#include "../logical_block/bracket_opening_processor.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include <algorithm>
#include <optional>
#include <type_traits>
#ifdef _MSC_VER
#include <intrin.h>
#endif
namespace gl {

namespace {

    /// @brief Count trailing zero bits in a nonzero 64-bit level bitmask.
    /// @details Unpacks ascending level indices from `FiringPremises::levelMask` without loops over empty bits.
    /// @param x Nonzero 64-bit bitmask.
    /// @return Lowest set bit index in `[0, 63]`.
    inline int ctz64LevelMask(uint64_t x) noexcept {
        assert(x != 0 && "ctz64LevelMask: mask must be nonzero");
#ifdef _MSC_VER
        unsigned long idx = 0;
        _BitScanForward64(&idx, x);
        return static_cast<int>(idx);
#else
        return __builtin_ctzll(x);
#endif
    }

    /// @brief Encode a sorted-unique non-negative level array into a 64-bit bitmask when all levels fit in `[0, 63]`.
    /// @details Returns `false` if any level is `>= 64` so callers fall back to `levelsLexLess`.
    /// @param lvPtr Level array (may be null iff @p lvN == 0).
    /// @param lvN   Number of levels.
    /// @param maskOut Receives the encoded bitmask on success (`0` on overflow).
    /// @return True iff every level lies in `[0, 63]`.
    inline bool packLevelMask(const int* lvPtr, int32_t lvN, uint64_t& maskOut) noexcept {
        uint64_t m = 0;
        for (int32_t i = 0; i < lvN; ++i) {
            const int lv = lvPtr[i];
            assert(lv >= 0 && "packLevelMask: negative level in sorted run");
            if (lv >= 64) { maskOut = 0; return false; }
            m |= (uint64_t{ 1 } << lv);
        }
        maskOut = m;
        return true;
    }

    /// @brief Fixed-capacity transient byte-key serializer backed by a scratch arena.
    struct ByteKeyBuilder {
        char* buf = nullptr;
        int32_t at = 0;
        int32_t cap = 0;

        ByteKeyBuilder(ScratchArena& arena, int32_t capacity)
            : buf(arena.allocBytes(capacity)), cap(capacity) {}

        void putBytes(const void* src, int32_t bytes) {
            assert(bytes >= 0 && at + bytes <= cap);
            if (bytes > 0) std::memcpy(buf + at, src, static_cast<std::size_t>(bytes));
            at += bytes;
        }
        template <typename T>
        void putPod(const T& v) {
            putBytes(&v, static_cast<int32_t>(sizeof(T)));
        }
        void putSpanWithLen(const StrSpan& s) {
            putPod(s.len);
            putBytes(s.ptr, s.len);
        }
        StrSpan view() const {
            assert(at == cap && "ByteKeyBuilder: exact capacity mismatch");
            return StrSpan(buf, at);
        }
    };

    /// @brief Stream firing records across part sets in ascending `joinChunk` order.
    /// @details Traverses part buffers in monotonically non-decreasing `joinChunk`
    ///          order, asserting per-stream monotonicity and cross-part chunk
    ///          disjointness (`I-406`). Zero heap allocation.
    /// @param parts         Array of sealed part page sets.
    /// @param partCount     Number of valid entries in @p parts.
    /// @param lastJoinChunk Exclusive upper doom-line chunk filter (`<= lastJoinChunk`).
    /// @param gArena        Worker's gen-scratch arena for multi-part cursor state.
    /// @param fn            Callback invoked in deterministic chunk order for each record.
    /// @return Nothing.
    template <typename Callback>
    void forEachRecordInChunkOrder(SealedPageSet* const* parts, int32_t partCount,
                                   int32_t lastJoinChunk, ScratchArena& gArena,
                                   Callback&& fn) {
        if (partCount <= 0) return;
        if (partCount == 1) {
            int32_t prevChunk = INT32_MIN;
            parts[0]->forEachRecord<FiringRecord>([&](const FiringRecord& r) {
                assert(r.joinChunk >= prevChunk
                    && "forEachRecordInChunkOrder: joinChunk must be monotonically non-decreasing");
                prevChunk = r.joinChunk;
                if (r.joinChunk <= lastJoinChunk) fn(r);
            });
            return;
        }
        struct PartStream {
            SealedRecordCursor<FiringRecord> cursor;
            const FiringRecord* cur = nullptr;
            int32_t prevChunk = INT32_MIN;
            explicit PartStream(const SealedPageSet& s) : cursor(s) {}
        };
        static_assert(std::is_trivially_destructible<PartStream>::value,
            "PartStream rides genArena without destructors");
        const ArenaOffset streamMark = gArena.cursor();
        PartStream* streams = HashRuleEvaluator::allocArenaArray<PartStream>(gArena, partCount);
        const auto advanceStream = [lastJoinChunk](PartStream& st) {
            const FiringRecord* r = st.cursor.next();
            while (r != nullptr) {
                assert(r->joinChunk >= st.prevChunk
                    && "forEachRecordInChunkOrder: part joinChunk went backwards");
                st.prevChunk = r->joinChunk;
                if (r->joinChunk <= lastJoinChunk) break;
                r = st.cursor.next();
            }
            st.cur = r;
        };
        for (int32_t p = 0; p < partCount; ++p) {
            new (&streams[p]) PartStream(*parts[p]);
            advanceStream(streams[p]);
        }
        for (;;) {
            int32_t bestP = -1;
            int32_t bestChunk = INT32_MAX;
            for (int32_t p = 0; p < partCount; ++p) {
                if (streams[p].cur != nullptr && (bestP < 0 || streams[p].cur->joinChunk < bestChunk)) {
                    bestP = p;
                    bestChunk = streams[p].cur->joinChunk;
                }
            }
            if (bestP < 0) break;
            for (int32_t q = bestP + 1; q < partCount; ++q) {
                assert((streams[q].cur == nullptr || streams[q].cur->joinChunk != bestChunk)
                    && "forEachRecordInChunkOrder: duplicate joinChunk owned by multiple parts");
            }
            while (streams[bestP].cur != nullptr && streams[bestP].cur->joinChunk == bestChunk) {
                fn(*streams[bestP].cur);
                advanceStream(streams[bestP]);
            }
        }
        gArena.popTo(streamMark);
    }

} // namespace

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
/// negated-compound contradiction scope sees the `_if_` scopes of itself and
/// its ancestors, D-732); a consensus under a closed scope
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
///                    allocated there, only when the gates pass and @p eagerLevels is true.
/// @param fp          Receives the premises and what the gates derive.
/// @param eagerLevels True to compute `fp.combinedLevels` immediately; false to defer
///                    `intStatementLevelsMap` lookups to `ensureFiringLevels`.
/// @return True when the premises may fire; false when a gate rejects them
///         (nothing allocated then).
/// @see fireRuleRecord, ensureFiringLevels, sealFiringPremises.
bool HashRuleEvaluator::prepareFiringPremises(const Memory& memoryBlock,
        const IntEncodedExpr* const* premises, int32_t count,
        ScratchArena& genArena, FiringPremises& fp, bool eagerLevels) const {
        assert(count >= 1 && count <= FiringPremises::kMaxPremises
            && "prepareFiringPremises: premise count outside the firing bounds");
        const NameMap& nm = memoryBlock.nameMap;
        const NameId reqCount = static_cast<NameId>(count);
        // 1. Validity check using int fields
        const NameId mainValidityId = NameMap::MAIN_ID;
        NameId consensusValidityId = mainValidityId;
        // The premises' scopes fold in their order with the firing join: a
        // negated-compound contradiction scope sees the `_if_` scopes of itself
        // and its ancestors (D-732).
        for (NameId i = 0; i < reqCount; ++i) {
            const NameId vid = premises[i]->validityId;
            if (!gl::ScopeSyntax::joinFactScopes(nm, consensusValidityId, vid,
                                                 consensusValidityId,
                                                 memoryBlock.stepHeadContradictionScope)) {
                return false;
            }
        }

        // Zero-copy view over the cold name bytes — stable for the whole
        // call (the read-only burst never mints, and the LB is resident).
        // The few string-keyed consumers materialize where needed.
        const StrSpan validityView = nm.decodeView(consensusValidityId);

        // Filter scan via int ancestor-walk, mirroring Site H at
        // prover.cpp::addExprToMemoryBlockKernel. An exact-match
        // lookup would catch only the closing scope itself —
        // rule-fires whose consensus scope is a descendant
        // (e.g. _boundary_orint_* / _boundary_ordis_*) must bounce
        // too. Walking ancestorsOf[consensusValidityId] catches the
        // whole implication subtree from the moment the closure
        // inserts the int id into intValidityNamesToFilter.
        if (isScopeFiltered(memoryBlock, consensusValidityId)) return false;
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

        for (NameId i = 0; i < reqCount; ++i) fp.premise[i] = premises[i];
        fp.count = count;
        fp.consensusValidityId = consensusValidityId;
        fp.validityView = validityView;
        fp.pure = pure;
        fp.iteration = maxIteration + 1;
        fp.combinedLevels = nullptr;
        fp.combinedCount = 0;
        fp.levelMask = 0;
        fp.ruleLevelMask = 0;
        fp.levelMaskReady = false;
        fp.ruleLevelMaskReady = false;
        fp.hasLocalPremiseKnown = false;
        fp.hasLocalPremise = false;
        fp.levelsReady = false;
        fp.premisesSealed = false;
        fp.sealedCount = 0;
        if (eagerLevels) ensureFiringLevels(memoryBlock, genArena, fp);
        return true;
    }

/// @brief Populate @p fp from premises already verified by join-side scope and
///        purity checks, storing a precomputed 64-bit premise level bitmask when
///        all premise levels lie in `[0, 63]`.
///
/// @details
/// Stores `(levelMask, levelMaskReady)` without eagerly unpacking into `levelMaskBuf`
/// so bindings rejected before level use pay zero unpacking cost.
///
/// @param memoryBlock         The firing block (read-only, Phase 2).
/// @param premises            Verified premise pointers (`1..FiringPremises::kMaxPremises`).
/// @param count               Number of premises.
/// @param consensusValidityId Pre-validated consensus scope identifier.
/// @param pure                Precomputed purity verdict across all premises.
/// @param maxIteration        Maximum `maxIteration` across all premises (`-1` if none).
/// @param fp                  Receives the populated `FiringPremises`.
/// @param levelMask           64-bit bitmask of non-negative premise levels in `[0, 63]`.
/// @param levelMaskReady      True iff all premise levels fit in @p levelMask.
/// @return Nothing.
/// @see prepareFiringPremises, ensureFiringLevels.
void HashRuleEvaluator::populateVerifiedFiringPremises(const Memory& memoryBlock,
        const IntEncodedExpr* const* premises, int32_t count,
        NameId consensusValidityId, bool pure, int32_t maxIteration,
        FiringPremises& fp, uint64_t levelMask, bool levelMaskReady) {
        assert(count >= 1 && count <= FiringPremises::kMaxPremises
            && "populateVerifiedFiringPremises: premise count outside the firing bounds");
        assert(consensusValidityId > 0
            && "populateVerifiedFiringPremises: consensus scope id must be minted");
        for (int32_t i = 0; i < count; ++i) fp.premise[i] = premises[i];
        fp.count = count;
        fp.consensusValidityId = consensusValidityId;
        fp.validityView = memoryBlock.nameMap.decodeView(consensusValidityId);
        fp.pure = pure;
        fp.iteration = maxIteration + 1;
        fp.levelMask = levelMask;
        fp.ruleLevelMask = 0;
        fp.levelMaskReady = levelMaskReady;
        fp.ruleLevelMaskReady = false;
        fp.hasLocalPremiseKnown = false;
        fp.hasLocalPremise = false;
        fp.combinedLevels = nullptr;
        fp.combinedCount = 0;
        fp.levelsReady = (levelMaskReady && levelMask == 0);
        fp.premisesSealed = false;
        fp.sealedCount = 0;
    }

/// @brief Materialize the deduplicated sorted union of premise derivation levels on @p fp.
/// @details Unpacks `fp.levelMask` directly into `fp.levelMaskBuf` when `fp.levelMaskReady`
///          is true (zero `intStatementLevelsMap` lookups and zero arena allocation);
///          otherwise scans `intStatementLevelsMap` for each premise with a nonzero `originalId`.
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param genArena    The slot's gen-scratch arena receiving `fp.combinedLevels`.
/// @param fp          Premise set previously populated by `prepareFiringPremises`.
/// @return Nothing.
void HashRuleEvaluator::ensureFiringLevels(const Memory& memoryBlock,
        ScratchArena& genArena, FiringPremises& fp) {
        if (fp.levelsReady) return;
        if (fp.levelMaskReady) {
            uint64_t m = fp.levelMask;
            int n = 0;
            while (m != 0) {
                fp.levelMaskBuf[n++] = ctz64LevelMask(m);
                m &= (m - 1);
            }
            fp.combinedLevels = (n > 0) ? fp.levelMaskBuf : nullptr;
            fp.combinedCount = n;
            fp.levelsReady = true;
            return;
        }
        const int32_t reqCount = fp.count;
        int32_t levelLvIds[FiringPremises::kMaxPremises];
        int combinedRawN = 0;
        for (int32_t i = 0; i < reqCount; ++i) {
            // A premise the join binds by reflexivity (no statement id) has
            // no levels (D-864); the hash engine never
            // passes one.
            levelLvIds[i] = fp.premise[i]->originalId == 0 ? 0 : memoryBlock.intStatementLevelsMap.lookup(
                packStatementKey(fp.premise[i]->originalId,
                                 fp.premise[i]->validityId));
            if (levelLvIds[i] != 0)
                combinedRawN += memoryBlock.intStatementLevelsMap.runLen(levelLvIds[i]);
        }
        int* combinedBuf = nullptr;
        int combinedCount = 0;
        if (combinedRawN > 0) {
            int w = 0;
            // Rewind genArena if every premise level turns out to be -1.
            const ArenaOffset lvlMark = genArena.cursor();
            combinedBuf = allocArenaArray<int>(genArena, combinedRawN);
            for (int32_t i = 0; i < reqCount; ++i) {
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
            combinedCount = sortAndUniqueLevels(combinedBuf, w);
            if (combinedCount == 0) {
                genArena.popTo(lvlMark);
                combinedBuf = nullptr;
            }
        }
        fp.combinedLevels = combinedBuf;
        fp.combinedCount = combinedCount;
        fp.levelsReady = true;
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
        if (fp.count == 1 && fp.citations != nullptr && fp.citations->rowOf[0] >= 0) {
            const SealedExpressionWithValidity& cell = fp.citations->rows[fp.citations->rowOf[0]];
            if (!cell.original.empty()) {
                fp.sealed[0] = cell;
                fp.sealedCount = 1;
                fp.premisesSealed = true;
                return;
            }
        }
        const NameMap& nm = memoryBlock.nameMap;
        // A premise the join binds by reflexivity has no statement id: its
        // text `(=[v,v])` is written from its argument
        // (D-864). Every other premise reads its
        // statement's text.
        ScratchArena& strings = workerStringScratch();
        ScratchScope textFrame(strings);
        StrSpan texts[FiringPremises::kMaxPremises];
        for (int32_t i = 0; i < fp.count; ++i) {
            if (fp.citations != nullptr && fp.citations->rowOf[i] >= 0) {
                const SealedExpressionWithValidity& cell = fp.citations->rows[fp.citations->rowOf[i]];
                if (!cell.original.empty()) {
                    texts[i] = StrSpan(cell.original);
                    continue;
                }
            }
            const IntEncodedExpr* pe = fp.premise[i];
            if (pe->originalId != 0) {
                texts[i] = nm.decodeView(pe->originalId);
                continue;
            }
            texts[i] = formatReflexiveEqualityScratch(strings, nm, *pe);
        }
        int32_t order[FiringPremises::kMaxPremises];
        for (int32_t i = 0; i < fp.count; ++i) order[i] = i;
        if (fp.count >= 2) {
            const auto premiseLess = [&](int32_t a, int32_t b) -> bool {
                const IntEncodedExpr* pa = fp.premise[a];
                const IntEncodedExpr* pb = fp.premise[b];
                if (pa->originalId == 0 || pb->originalId == 0 || pa->originalId != pb->originalId) {
                    const int c = compareSpans(texts[a], texts[b]);
                    if (c != 0) return c < 0;
                }
                if (pa->validityId == pb->validityId) return false;
                return compareSpans(nm.decodeView(pa->validityId),
                                    nm.decodeView(pb->validityId)) < 0;
            };
            if (fp.count == 2) {
                if (premiseLess(1, 0)) std::swap(order[0], order[1]);
            } else {
                for (int32_t i = 1; i < fp.count; ++i) {
                    const int32_t key = order[i];
                    int32_t j = i - 1;
                    while (j >= 0 && premiseLess(key, order[j])) {
                        order[j + 1] = order[j];
                        --j;
                    }
                    order[j + 1] = key;
                }
            }
        }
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

/// @brief Check whether firing @p head at @p scopeId deactivates the logical block at `main`.
/// @details Returns true when @p scopeId is `main` and either @p checkSoleGoal is enabled
///          and @p head matches the sole remaining `intToBeProved` goal, or the block is
///          primed for contradiction or part of recursion and the negation of @p head is
///          already known at `main`. Guards `negationId != 0` before probing
///          `intKnownStatements`. Resolves `workerStringScratch()` lazily only when the
///          negation probe runs and @p scratchArena is null. Defined out of line to keep
///          unwind state out of `fireRuleRecord`'s hot frame.
/// @param memoryBlock Logical block inspected read-only.
/// @param head Fired head text.
/// @param headId Pre-looked-up head identifier, or `0` when absent or not looked up.
/// @param scopeId Deposit scope identifier.
/// @param scratchArena Optional worker string scratch arena for negation formatting (`nullptr` resolves lazily).
/// @param checkSoleGoal True to check the sole-remaining-goal deactivation reason.
/// @param lookupMissingGoalHeadId True to look up @p head when @p headId is `0` inside the sole-goal check.
/// @return True iff @p head triggers deactivation at `main`.
/// @invariant Read-only; never mints in `memoryBlock.nameMap`.
bool HashRuleEvaluator::headDeactivatesAtMain(
    const Memory& memoryBlock, StrSpan head, NameId headId, NameId scopeId,
    ScratchArena* scratchArena, bool checkSoleGoal, bool lookupMissingGoalHeadId) {
    if (scopeId != NameMap::MAIN_ID) return false;
    if (checkSoleGoal && memoryBlock.intToBeProved.count() == 1) {
        const NameId goalHeadId = (headId != 0 || !lookupMissingGoalHeadId)
            ? headId : memoryBlock.nameMap.lookup(head);
        if (goalHeadId != 0
            && memoryBlock.intToBeProved.lookup(packStatementKey(goalHeadId, NameMap::MAIN_ID)) != 0) {
            return true;
        }
    }
    if (!memoryBlock.primedForContradiction && !memoryBlock.isPartOfRecursion) return false;
    ScratchArena& arena = (scratchArena != nullptr) ? *scratchArena : workerStringScratch();
    ScratchScope negationScope(arena);
    const NameId negationId =
        memoryBlock.nameMap.lookup(gl::DefinitionExpansion::negateScratch(arena, head));
    return negationId != 0
        && memoryBlock.intKnownStatements.find(StatementKey{ negationId, NameMap::MAIN_ID }) != nullptr;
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
    return headDeactivatesAtMain(memoryBlock, head, headId, scopeId, &scratchArena);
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
/// (D-356), the OR-disintegration permission (D-32, I-184), whether the
/// head is known already (Site F, I-56) and whether it is a positive
/// existence a block primed for contradiction fired by one of its own rules
/// in an incubator batch that disintegrates, which the drain forces open
/// (D-917). A marker record needs pure premises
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
/// @param localRule    The record is one of the block's own rules (a record of
///                     the block's store in the pool of the local or the new
///                     local rules, whatever pool fires the binding).
/// @param prebuiltHead Optional pre-instantiated flat head text on the caller's
///                     scratch arena for plain heads and flat `ordis2Demand` rules
///                     (`len > 0` skips template key substitution and `u_` stripping).
/// @see prepareFiringPremises, ensureFiringLevels, applyFiringRecords.
void HashRuleEvaluator::fireRuleRecord(const Memory& memoryBlock, FiringPremises& fp,
        const LmvBlobView& lmv, const ValueInterner& ruleIn, bool fromStore,
        const StrReplacement* brPairs, NameId numNormVars, unsigned coreId,
        SealedPageSet& sealedPages, bool localRule, StrSpan prebuiltHead) {
        const NameMap& nm = memoryBlock.nameMap;
        const auto seal = [&sealedPages](const StrSpan& s) {
            return SealedString::copyFrom(sealedPages, s.ptr, s.len);
        };
        ScratchArena& scratchArena = scratchArenas().forSlot(coreId);
        ScratchArena& genArena = genScratchArenas().forSlot(coreId);
        const NameId consensusValidityId = fp.consensusValidityId;
        const StrSpan validityView = fp.validityView;
        const bool pure = fp.pure;
        const int iteration = fp.iteration;

        // Per-value hot window: the replace/strip intermediate dies
        // with this iteration. rplExpr2 materializes once — it
        // escapes into the FiringRecord and feeds the string-keyed
        // probes (record fields move to sealed pages in the handoff
        // step).
        ScratchScope valueScope(scratchArena);
        StrSpan rplExprSpan = prebuiltHead;
        if (rplExprSpan.len == 0) {
            rplExprSpan = instantiateTemplateScratch(
                scratchArena, ruleIn.decodeView(lmv.valueId()), brPairs, numNormVars);
        } else {
            assert((lmv.ordis2Demand() || !lmv.isMarker())
                && "fireRuleRecord: prebuiltHead is only valid for head and demand rules");
        }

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
        // the consensus sees through a negated-compound contradiction scope
        // deposits at the consensus (D-732). Shared by the
        // head-record and marker-staging branches below.
        NameId hitValidityId = 0;
        if (fp.prebuiltHitValidityId != 0) {
            hitValidityId = fp.prebuiltHitValidityId;
        } else if (!gl::ScopeSyntax::joinFactScopes(nm, consensusValidityId, lmvVid,
                                                    hitValidityId, memoryBlock.stepHeadContradictionScope)) {
            return;
        }
        StrSpan hitValidityView =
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
        if (fp.prebuiltHitValidityId == 0 && hitValidityId != consensusValidityId
            && isScopeFiltered(memoryBlock, hitValidityId)) {
            return;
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
            // A one-shot catcher of goal back tracking is treated exactly
            // like a goal near-miss: exempt from the purity gate, under the
            // same known gate and generation cap; its record names the
            // catcher (identity text and install scope). A catcher belongs to
            // its scope: a firing deposited at another scope is no firing of
            // the catcher and stages nothing, so it wakes nothing and does
            // not spend the catcher.
            const bool goalBacktrack =
                lmv.justification() == RuleJustification::goalBacktrack;
            if (goalBacktrack && hitValidityId != lmvVid) return;
            if (!pure && !integrationDemand && !goalNearMiss && !goalBacktrack) {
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
                    memoryBlock.nameMap.lookup(rplExprSpan);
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
            if (admissionPolicy.extractMaxIterationNumber(rplExprSpan)
                > parameters.maxIterationNumberVariable) {
                return;
            }

            // Combined level run (request premises + rule levels), sorted-unique.
            // Fast path when premise and rule levels fit in 64-bit bitmasks.
            const ArenaOffset lvMark = genArena.cursor();
            int lvStackBuf[64];
            const int* lvPtr = nullptr;
            int lvN = 0;
            bool usedMaskUnion = false;
            if (fp.levelMaskReady) {
                uint64_t totalMask = fp.levelMask;
                bool fits = true;
                if (fp.ruleLevelMaskReady) {
                    totalMask |= fp.ruleLevelMask;
                } else {
                    for (int32_t li = 0; li < lmv.levelCount(); ++li) {
                        const int lv = lmv.levelAt(li);
                        assert(lv >= 0 && "demand rule level set carries the non-derived tier");
                        if (lv >= 64) { fits = false; break; }
                        totalMask |= (uint64_t{ 1 } << lv);
                    }
                }
                if (fits) {
                    usedMaskUnion = true;
                    uint64_t m = totalMask;
                    while (m != 0) {
                        lvStackBuf[lvN++] = ctz64LevelMask(m);
                        m &= (m - 1);
                    }
                    lvPtr = (lvN > 0) ? lvStackBuf : nullptr;
                }
            }
            if (!usedMaskUnion) {
                if (!fp.levelsReady) ensureFiringLevels(memoryBlock, genArena, fp);
                lvPtr = fp.combinedLevels;
                lvN = fp.combinedCount;
                if (lmv.levelCount() > 0) {
                    const int Ln = lmv.levelCount();
                    const int total = fp.combinedCount + Ln;
                    int* tmp = reinterpret_cast<int*>(genArena.resolve(
                        genArena.alloc(
                            total * static_cast<int32_t>(sizeof(int)),
                            static_cast<int32_t>(alignof(int)))));
                    int w = 0;
                    for (int c = 0; c < fp.combinedCount; ++c) tmp[w++] = fp.combinedLevels[c];
                    for (int32_t li = 0; li < lmv.levelCount(); ++li)
                        tmp[w++] = lmv.levelAt(li);
                    std::sort(tmp, tmp + w);
                    lvN = static_cast<int>(std::unique(tmp, tmp + w) - tmp);
                    lvPtr = tmp;
                }
            }
            // A demand cites its rule in the block's interner: a
            // store rule's copy text was minted there at its arrival.
            const int32_t demandSourceId = resolveBlockRuleId(
                memoryBlock, parameters, ruleIn, fromStore, lmv.originalImplicationId());
            if (fp.chunkDedup != nullptr) {
                fp.chunkDedup->beginChunk(fp.joinChunk);
                ScratchScope dkScope(scratchArena);
                const StrSpan expr = rplExprSpan;
                const int32_t cap = goalNearMiss
                    ? (5 + expr.len)
                    : (goalBacktrack
                        ? (13 + expr.len)
                        : (13 + lvN * static_cast<int32_t>(sizeof(int32_t)) + expr.len));
                ByteKeyBuilder kb(scratchArena, cap);
                kb.putPod(static_cast<uint8_t>(goalNearMiss ? 1 : (goalBacktrack ? 2 : 0)));
                kb.putPod(hitValidityId);
                if (goalBacktrack) {
                    kb.putPod(demandSourceId);
                    kb.putPod(lmvVid);
                } else if (!goalNearMiss) {
                    kb.putPod(demandSourceId);
                    kb.putPod(static_cast<int32_t>(lvN));
                    for (int32_t li = 0; li < lvN; ++li)
                        kb.putPod(static_cast<int32_t>(lvPtr[li]));
                }
                kb.putBytes(expr.ptr, expr.len);
                const StrSpan key = kb.view();
                const int32_t prevCount = fp.chunkDedup->demandKeys.count();
                if (fp.chunkDedup->demandKeys.mint(key) <= prevCount) {
                    genArena.popTo(lvMark);
                    return;
                }
            }
            const SealedSpan<int> levelsSpan = (lvN > 0)
                ? SealedSpan<int>::copyFrom(sealedPages, lvPtr, lvN)
                : SealedSpan<int>();
            genArena.popTo(lvMark);

            FiringRecord rec;
            rec.isOrdis2Demand = true;
            rec.isGoalNearMiss = goalNearMiss;
            rec.isGoalBacktrack = goalBacktrack;
            rec.catcherScopeId = goalBacktrack ? lmvVid : 0;
            rec.rplExpr2 = seal(rplExprSpan);
            rec.validityName = sealScope();
            rec.levels = levelsSpan;
            rec.demandSourceImplId = demandSourceId;
            rec.joinChunk = fp.joinChunk;
            sealedPages.appendRecord(rec);
        }
        else if (!lmv.isMarker()) {
            const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
            int32_t gatedEntry = fp.gatedEntry;
            bool isBracketRule = fp.isBracketRule;
            if (gatedEntry == -2) {
                const StrSpan origRule = ruleIn.decodeView(lmv.originalImplicationId());
                gatedEntry = gatedRegistry.hasCopies() ? gatedRegistry.find(origRule) : -1;
                const BracketLemmaRegistry& br = BracketLemmaRegistry::instance();
                isBracketRule = br.count() > 0 && br.find(origRule) >= 0;
            }
            const auto buildAndDedupChunkHead = [&](NameId scopeId, StrSpan head,
                                                    bool totalMaskReady, uint64_t totalMask,
                                                    const int* lvPtr, int lvN,
                                                    bool dnd, bool aod, bool forced,
                                                    bool skipDedup, bool allowInPlace,
                                                    SealedSpan<int>& levelsSpanOut,
                                                    int32_t& entryIdxOut,
                                                    FiringRecord*& upgradeRecOut,
                                                    bool& mergedDndOut, bool& mergedAodOut,
                                                    bool& mergedForcedOut, int32_t& mergedItOut) -> bool {
                entryIdxOut = -1;
                upgradeRecOut = nullptr;
                mergedDndOut = dnd;
                mergedAodOut = aod;
                mergedForcedOut = forced;
                mergedItOut = iteration;
                int maskBuf[64];
                bool unpackedMask = !totalMaskReady;
                const auto ensureLvArray = [&]() {
                    if (unpackedMask) return;
                    uint64_t m = totalMask;
                    int n = 0;
                    while (m != 0) {
                        maskBuf[n++] = ctz64LevelMask(m);
                        m &= (m - 1);
                    }
                    lvPtr = (n > 0) ? maskBuf : nullptr;
                    lvN = n;
                    unpackedMask = true;
                };
                if (fp.chunkDedup == nullptr || skipDedup) {
                    ensureLvArray();
                    levelsSpanOut = (lvN > 0)
                        ? SealedSpan<int>::copyFrom(sealedPages, lvPtr, lvN)
                        : SealedSpan<int>();
                    return true;
                }
                fp.chunkDedup->beginChunk(fp.joinChunk);
                ScratchScope hkScope(scratchArena);
                ByteKeyBuilder kb(scratchArena, static_cast<int32_t>(sizeof(NameId)) + head.len);
                kb.putPod(scopeId);
                kb.putBytes(head.ptr, head.len);
                const StrSpan key = kb.view();
                ColdHashSet<BytesKeyStore>& keys = allowInPlace
                    ? fp.chunkDedup->headKeys : fp.chunkDedup->gatedHeadKeys;
                PagedVector<ChunkHeadEntry>& entries = allowInPlace
                    ? fp.chunkDedup->headEntries : fp.chunkDedup->gatedHeadEntries;
                const int32_t prevCount = keys.count();
                const int32_t id = keys.mint(key);
                if (id <= prevCount) {
                    ChunkHeadEntry e = entries[id - 1];
                    if (allowInPlace) {
                        assert(e.recordPtr != nullptr
                            && "buildAndDedupChunkHead: plain-head entry missing mutable record pointer");
                        assert(e.chunk <= fp.joinChunk
                            && "buildAndDedupChunkHead: plain-head entry chunk ahead of current chunk");
                        fp.lastPlainHeadEntryIdx = id - 1;
                    }
                    bool betterLevels = false;
                    if (totalMaskReady && e.bestLevelMaskValid) {
                        betterLevels = levelMaskLexLess(totalMask, e.bestLevelMask);
                    } else {
                        ensureLvArray();
                        betterLevels = levelsLexLess(lvPtr, lvN, e.bestLevels.begin(), e.bestLevels.size());
                    }
                    const bool betterIt = iteration >= 0 && (e.bestIteration < 0 || iteration < e.bestIteration);
                    const bool betterDnd = !dnd && e.bestDnd;
                    const bool betterAod = aod && !e.bestAod;
                    const bool betterForced = forced && !e.bestForced;
                    if (!betterLevels && !betterIt && !betterDnd && !betterAod && !betterForced)
                        return false;
                    if (betterLevels) {
                        ensureLvArray();
                        levelsSpanOut = (lvN > 0)
                            ? SealedSpan<int>::copyFrom(sealedPages, lvPtr, lvN)
                            : SealedSpan<int>();
                        e.bestLevels = levelsSpanOut;
                        if (totalMaskReady) {
                            e.bestLevelMask = totalMask;
                            e.bestLevelMaskValid = true;
                        } else {
                            e.bestLevelMaskValid = packLevelMask(lvPtr, lvN, e.bestLevelMask);
                        }
                    } else {
                        levelsSpanOut = e.bestLevels;
                    }
                    if (betterIt) e.bestIteration = iteration;
                    e.bestDnd = e.bestDnd && dnd;
                    e.bestAod = e.bestAod || aod;
                    e.bestForced = e.bestForced || forced;
                    mergedDndOut = e.bestDnd;
                    mergedAodOut = e.bestAod;
                    mergedForcedOut = e.bestForced;
                    mergedItOut = e.bestIteration;
                    if (allowInPlace) {
                        assert(e.recordPtr != nullptr
                            && "buildAndDedupChunkHead: plain-head entry missing mutable record pointer");
                        if (e.chunk == fp.joinChunk) {
                            entries.setAt(id - 1, e);
                            e.recordPtr->doNotDisintegrate = e.bestDnd;
                            e.recordPtr->allowOrDisintegration = e.bestAod;
                            e.recordPtr->forceExistence = e.bestForced;
                            if (betterIt) e.recordPtr->iteration = e.bestIteration;
                            if (!betterLevels) return false;
                            e.recordPtr->levels = e.bestLevels;
                            upgradeRecOut = e.recordPtr;
                            return true;
                        }
                        // Cross-chunk upgrade: never mutate an earlier chunk's FiringRecord (I-406).
                        if (!betterLevels) {
                            FiringRecord rec = *e.recordPtr;
                            rec.joinChunk = fp.joinChunk;
                            rec.doNotDisintegrate = e.bestDnd;
                            rec.allowOrDisintegration = e.bestAod;
                            rec.forceExistence = e.bestForced;
                            rec.iteration = e.bestIteration;
                            FiringRecord& stored = sealedPages.appendRecordMutable(rec);
                            e.chunk = fp.joinChunk;
                            e.recordPtr = &stored;
                            entries.setAt(id - 1, e);
                            return false;
                        }
                        e.chunk = fp.joinChunk;
                        e.recordPtr = nullptr;
                        entries.setAt(id - 1, e);
                        entryIdxOut = id - 1;
                        return true;
                    }
                    entries.setAt(id - 1, e);
                    if (!betterLevels) {
                        ensureLvArray();
                        levelsSpanOut = (lvN > 0)
                            ? SealedSpan<int>::copyFrom(sealedPages, lvPtr, lvN)
                            : SealedSpan<int>();
                    }
                    return true;
                }
                ensureLvArray();
                levelsSpanOut = (lvN > 0)
                    ? SealedSpan<int>::copyFrom(sealedPages, lvPtr, lvN)
                    : SealedSpan<int>();
                assert(id == entries.size() + 1);
                uint64_t initMask = totalMask;
                const bool initMaskValid = totalMaskReady
                    ? true : packLevelMask(lvPtr, lvN, initMask);
                entries.push_back(ChunkHeadEntry{
                    levelsSpanOut, initMask, iteration, fp.joinChunk, nullptr,
                    initMaskValid, dnd, aod, forced });
                if (allowInPlace) entryIdxOut = id - 1;
                return true;
            };
            const auto computeDoNotDisintegrate = [&]() -> bool {
                bool dnd = !lmv.disintegrationAllowed();
                if (parameters.incubator_mode && !parameters.ban_disintegration && !dnd) {
                    if (blockIdentity.isAnchorLb(memoryBlock)) {
                        dnd = true;
                    } else if (fp.hasLocalPremiseKnown) {
                        if (!(localRule || fp.hasLocalPremise)) dnd = true;
                    } else {
                        bool hasLocalPremise = localRule;
                        for (int32_t i = 0; i < fp.count; ++i) {
                            if (memoryBlock.intLocalEncodedStatementsSet.contains(
                                    packStatementKey(fp.premise[i]->originalId,
                                                     fp.premise[i]->validityId))) {
                                hasLocalPremise = true;
                                break;
                            }
                        }
                        if (!hasLocalPremise) dnd = true;
                    }
                }
                return dnd;
            };
            const auto computeForceExistence = [&](bool knownNow) -> bool {
                if (!(parameters.incubator_mode && memoryBlock.primedForContradiction
                      && !blockIdentity.isAnchorLb(memoryBlock) && localRule && !knownNow
                      && lmv.disintegrationAllowed()))
                    return false;
                const StrSpan head = rplExprSpan;
                if (!parameters.ban_disintegration && head.len > 0 && head.ptr[0] == '(') {
                    const StaticLogicalEntity* headEntity = definitions.staticImage().compiledEntity(extractExpressionSpan(head));
                    return headEntity != nullptr && headEntity->category == EntityCategory::Existence;
                }
                if (head.len >= 2 && head.ptr[0] == '!' && head.ptr[1] == '(') {
                    const StaticLogicalEntity* headEntity =
                        definitions.staticImage().compiledEntity(extractExpressionSpan(StrSpan(head.ptr + 1, head.len - 1)));
                    return headEntity != nullptr && headEntity->category == EntityCategory::Implication;
                }
                return false;
            };

            if (gatedEntry >= 0) {
                const bool recursionHead = isRuleInductionHypothesis(
                    memoryBlock, ruleIn, fromStore, lmv.originalImplicationId());
                assert(!recursionHead && "fireRuleRecord: a gated OR copy is no hypothesis rule");
                (void)recursionHead;
                const StrSpan head = rplExprSpan;
                const NameId knownHeadId = parameters.compressor_mode ? 0 : nm.lookup(head);
                if (!parameters.compressor_mode && (fp.skipKnownHead || fp.dropKnownHead)) {
                    const bool knownAtMain =
                        (knownHeadId != 0
                            && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownHeadId, NameMap::MAIN_ID, true))
                        || (memoryBlock.readsSharedFacts && gl::sharedFactStore().factOfText(head) >= 0);
                    if (knownAtMain) {
                        if (fp.skipKnownHead) return;
                        if (fp.dropKnownHead && !headDeactivatesAtMain(memoryBlock, head, knownHeadId, NameMap::MAIN_ID, &scratchArena)) return;
                    }
                }
                char ground[kDemandBuiltTextCap];
                const int32_t groundLen = groundOrParameters(
                    gatedRegistry.gateSpan(gatedEntry), head, ground, kDemandBuiltTextCap);
                const StrSpan groundGate(ground, groundLen);
                int32_t gatePremiseIdx = -1;
                StrSpan bestGateScope;
                for (int32_t p = 0; p < fp.count; ++p) {
                    const IntEncodedExpr* pe = fp.premise[p];
                    bool match = false;
                    if (pe->originalId != 0) {
                        match = equalSpans(nm.decodeView(pe->originalId), groundGate);
                    } else if (pe->arity == 2 && pe->negation == 0 && pe->argFullId[0] == pe->argFullId[1]) {
                        ScratchScope eqScope(scratchArena);
                        match = equalSpans(formatReflexiveEqualityScratch(scratchArena, nm, *pe), groundGate);
                    }
                    if (!match) continue;
                    const StrSpan pScope = nm.decodeView(pe->validityId);
                    if (gatePremiseIdx < 0 || compareSpans(pScope, bestGateScope) < 0) {
                        gatePremiseIdx = p;
                        bestGateScope = pScope;
                    }
                }
                assert(gatePremiseIdx >= 0 && "fireRuleRecord: a gated OR copy's firing holds its gate premise");
                NameId constituentScopes[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
                const int32_t depN = 1 + fp.count;
                assert(depN <= 1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2
                    && "fireRuleRecord: a gated firing's constituents exceed the storage cap of a rule");
                constituentScopes[0] = lmvVid;
                for (int32_t p = 0; p < fp.count; ++p)
                    constituentScopes[1 + p] = fp.premise[p]->validityId;
                const NameId depositScope = gl::StatementKnowledge::gatedDepositScope(
                    nm, constituentScopes, depN, 1 + gatePremiseIdx, hitValidityId);
                hitValidityId = depositScope;
                hitValidityView = nm.decodeView(depositScope);

                bool alreadyKnown = false;
                if (!parameters.compressor_mode) {
                    alreadyKnown =
                        (knownHeadId != 0
                            && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownHeadId, depositScope, true))
                        || (memoryBlock.readsSharedFacts && gl::sharedFactStore().factOfText(head) >= 0);
                    if (fp.dropKnownHead && alreadyKnown
                        && !headDeactivatesAtMain(memoryBlock, head, knownHeadId, depositScope, &scratchArena))
                        return;
                }

                int gatedLevels[1024];
                int gatedLevelN = 0;
                for (int32_t p = 0; p < fp.count; ++p) {
                    if (p == gatePremiseIdx) continue;
                    appendNonNegativeLevels(memoryBlock, fp.premise[p]->originalId,
                        fp.premise[p]->validityId, gatedLevels, gatedLevelN, 1024);
                }
                const NameId carrierId = nm.lookup(gatedRegistry.carrierSpan(gatedEntry));
                assert(carrierId != 0 && lmvVid != 0
                    && "fireRuleRecord: the block knows a gated copy's carrier");
                appendNonNegativeLevels(memoryBlock, carrierId, lmvVid, gatedLevels, gatedLevelN, 1024);
                gatedLevelN = sortAndUniqueLevels(gatedLevels, gatedLevelN);

                const bool doNotDisintegrate = computeDoNotDisintegrate();
                const bool allowOrDisintegration =
                    lmv.productOfDisintegration() && !lmv.subsetExclusion();
                const bool forceExistence = computeForceExistence(alreadyKnown);
                assert((!forceExistence || !doNotDisintegrate)
                    && "fireRuleRecord: a forced existence of a primed block's own rule disintegrates");

                SealedSpan<int> levelsSpan;
                int32_t gatedEntryIdx = -1;
                FiringRecord* gatedUpgrade = nullptr;
                bool gatedMergedDnd = doNotDisintegrate;
                bool gatedMergedAod = allowOrDisintegration;
                bool gatedMergedForced = forceExistence;
                int32_t gatedMergedIt = iteration;
                if (!buildAndDedupChunkHead(hitValidityId, head, false, 0, gatedLevels, gatedLevelN,
                        doNotDisintegrate, allowOrDisintegration, forceExistence,
                        alreadyKnown || isBracketRule, /*allowInPlace=*/false,
                        levelsSpan, gatedEntryIdx, gatedUpgrade,
                        gatedMergedDnd, gatedMergedAod, gatedMergedForced, gatedMergedIt))
                    return;

                if (!fp.premisesSealed) sealFiringPremises(memoryBlock, fp, sealedPages);

                FiringRecord rec;
                populateHeadFiringRecord(fp, sealedPages, head, hitValidityView, levelsSpan,
                    doNotDisintegrate, false, allowOrDisintegration, alreadyKnown, forceExistence,
                    iteration, isBracketRule, hitValidityId, knownHeadId, rec);
                SealedExpressionWithValidity originBuf[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
                originBuf[0] = sealRuleCitation(
                    fp, sealedPages, gatedRegistry.originalSpan(gatedEntry), nm.decodeView(lmvVid));
                int32_t historyN = 1;
                bool skippedGate = false;
                for (int pi = 0; pi < fp.sealedCount; ++pi) {
                    if (!skippedGate && equalSpans(StrSpan(fp.sealed[pi].original), groundGate)) {
                        skippedGate = true;
                        continue;
                    }
                    originBuf[historyN++] = fp.sealed[pi];
                }
                assert(skippedGate && "fireRuleRecord: sealed premises missed gated OR gate premise");
                rec.originDeps = SealedSpan<SealedExpressionWithValidity>::copyFrom(
                    sealedPages, originBuf, historyN);
                sealedPages.appendRecord(rec);
                return;
            }

            // Plain / hypothesis / bracket head branch.
            const StrSpan headSpan = rplExprSpan;
            assert((!fp.prebuiltHeadIdKnown || prebuiltHead.len > 0)
                && "fireRuleRecord: prebuiltHeadIdKnown requires a prebuiltHead");
            const NameId knownHeadId = (fp.skipKnownHead || !parameters.compressor_mode)
                ? (fp.prebuiltHeadIdKnown ? fp.prebuiltHeadId : nm.lookup(headSpan)) : 0;
            bool checkedSharedStore = false;
            bool inSharedStore = false;
            bool alreadyKnown = false;
            if (fp.prebuiltKnownChecked) {
                assert(!parameters.compressor_mode && prebuiltHead.len > 0
                    && "fireRuleRecord: prebuiltKnownChecked requires non-compressor prebuiltHead");
                alreadyKnown = fp.prebuiltAlreadyKnown;
            } else {
                if (fp.skipKnownHead) {
                    if (knownHeadId != 0
                        && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownHeadId, NameMap::MAIN_ID,
                                                                 /*includeSelf=*/true))
                        return;
                    if (memoryBlock.readsSharedFacts) {
                        checkedSharedStore = true;
                        inSharedStore = gl::sharedFactStore().factOfText(headSpan) >= 0;
                        if (inSharedStore) return;
                    }
                }
                if (!parameters.compressor_mode) {
                    if (fp.skipKnownHead && hitValidityId == NameMap::MAIN_ID) {
                        alreadyKnown = false;
                    } else {
                        alreadyKnown = knownHeadId != 0
                            && gl::StatementKnowledge::ancestorKnown(memoryBlock, knownHeadId, hitValidityId,
                                             /*includeSelf=*/true);
                        if (!alreadyKnown && memoryBlock.readsSharedFacts) {
                            alreadyKnown = checkedSharedStore
                                ? inSharedStore
                                : (gl::sharedFactStore().factOfText(headSpan) >= 0);
                        }
                    }
                }
            }
            const bool recursionHead = isRuleInductionHypothesis(
                memoryBlock, ruleIn, fromStore, lmv.originalImplicationId());
            if (fp.dropKnownHead && alreadyKnown) {
                if (!knownHeadKept(memoryBlock, headSpan, knownHeadId, hitValidityId,
                                   recursionHead, ruleIn.decodeView(lmv.originalImplicationId()),
                                   scratchArena))
                    return;
            } else if (!parameters.compressor_mode && alreadyKnown && !recursionHead && !isBracketRule) {
                if (!parameters.trackHistory
                    || (parameters.max_origin_per_expr == 1
                        && !(headSpan.len >= 3 && headSpan.ptr[0] == '('
                             && headSpan.ptr[1] == '=' && headSpan.ptr[2] == '['))) {
                    if (!headDeactivatesAtMain(memoryBlock, headSpan, knownHeadId, hitValidityId, &scratchArena)) {
                        if (!parameters.trackHistory) return;
                        if (hasSingleNonEqOrigin(memoryBlock, headSpan, hitValidityView)) return;
                    }
                }
            }

            // Finalize keeps only the first depositHeadOrigin per (orig, scope)
            // for already-known heads, so deduplicate duplicates monotonically
            // across ascending chunks before computing levels or sealing premises (I-406 invariant).
            if (alreadyKnown && !recursionHead && !isBracketRule && fp.chunkDedup != nullptr) {
                fp.chunkDedup->beginChunk(fp.joinChunk);
                ScratchScope kkScope(scratchArena);
                ByteKeyBuilder kb(scratchArena, static_cast<int32_t>(sizeof(NameId)) + headSpan.len);
                kb.putPod(hitValidityId);
                kb.putBytes(headSpan.ptr, headSpan.len);
                const StrSpan key = kb.view();
                const int32_t prevCount = fp.chunkDedup->knownHeadKeys.count();
                if (fp.chunkDedup->knownHeadKeys.mint(key) <= prevCount) return;
            }

            const ArenaOffset lvMark = genArena.cursor();
            const int* lvPtr = nullptr;
            int lvN = 0;
            uint64_t totalMask = 0;
            bool totalMaskReady = false;
            if (fp.levelMaskReady) {
                totalMask = fp.levelMask;
                if (fp.ruleLevelMaskReady) {
                    totalMask |= fp.ruleLevelMask;
                    totalMaskReady = true;
                } else {
                    bool fits = true;
                    for (int32_t li = 0; li < lmv.levelCount(); ++li) {
                        const int lv = lmv.levelAt(li);
                        assert(lv >= 0 && "rule level set carries the non-derived tier");
                        if (lv >= 64) { fits = false; break; }
                        totalMask |= (uint64_t{ 1 } << lv);
                    }
                    totalMaskReady = fits;
                }
            }
            if (!totalMaskReady) {
                if (!fp.levelsReady) ensureFiringLevels(memoryBlock, genArena, fp);
                lvPtr = fp.combinedLevels;
                lvN = fp.combinedCount;
                if (lmv.levelCount() > 0) {
                    const int Ln = lmv.levelCount();
                    const int total = fp.combinedCount + Ln;
                    int* tmp = reinterpret_cast<int*>(genArena.resolve(
                        genArena.alloc(
                            total * static_cast<int32_t>(sizeof(int)),
                            static_cast<int32_t>(alignof(int)))));
                    int w = 0;
                    for (int c = 0; c < fp.combinedCount; ++c) tmp[w++] = fp.combinedLevels[c];
                    for (int32_t li = 0; li < lmv.levelCount(); ++li) {
                        assert(lmv.levelAt(li) >= 0
                            && "rule level set carries the non-derived tier");
                        tmp[w++] = lmv.levelAt(li);
                    }
                    std::sort(tmp, tmp + w);
                    lvN = static_cast<int>(std::unique(tmp, tmp + w) - tmp);
                    lvPtr = tmp;
                }
            }

            const bool doNotDisintegrate = computeDoNotDisintegrate();
            const bool forceExistence = computeForceExistence(alreadyKnown);
            assert((!forceExistence || !doNotDisintegrate)
                && "fireRuleRecord: a forced existence of a primed block's own rule disintegrates");
            const bool allowOrDisintegration =
                lmv.productOfDisintegration() && !lmv.subsetExclusion();

            SealedSpan<int> levelsSpan;
            int32_t chunkEntryIdx = -1;
            FiringRecord* upgradeRec = nullptr;
            bool recDnd = doNotDisintegrate;
            bool recAod = allowOrDisintegration;
            bool recForced = forceExistence;
            int32_t recIt = iteration;
            bool keep = false;
            {
                RT_SCOPE_HERE("HRE_DEDUP_CHUNK");
                keep = buildAndDedupChunkHead(hitValidityId, headSpan, totalMaskReady, totalMask,
                    lvPtr, lvN, doNotDisintegrate, allowOrDisintegration, forceExistence,
                    alreadyKnown || recursionHead || isBracketRule,
                    /*allowInPlace=*/!alreadyKnown && !recursionHead && !isBracketRule,
                    levelsSpan, chunkEntryIdx, upgradeRec,
                    recDnd, recAod, recForced, recIt);
            }
            genArena.popTo(lvMark);
            if (!keep) return;

            const bool needOrigin = parameters.trackHistory || recursionHead || isBracketRule;
            {
                RT_SCOPE_HERE("HRE_SEAL_RECORD");
                if (needOrigin && !fp.premisesSealed) sealFiringPremises(memoryBlock, fp, sealedPages);
                if (upgradeRec != nullptr) {
                    if (needOrigin) {
                        SealedExpressionWithValidity originBuf[
                            1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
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
                        upgradeRec->originDeps =
                            SealedSpan<SealedExpressionWithValidity>::copyFrom(
                                sealedPages, originBuf, 1 + fp.sealedCount);
                    }
                    return;
                }

                {
                    FiringRecord rec;
                    rec.isMarker = false;
                    rec.rplExpr2 = seal(headSpan);
                    rec.validityName = sealScope();
                    rec.levels = levelsSpan;
                    if (fp.citations != nullptr) {
                        if (fp.citations->implicationTag.empty())
                            fp.citations->implicationTag = seal(StrSpan("implication", 11));
                        rec.originTag = fp.citations->implicationTag;
                    } else {
                        rec.originTag = seal(StrSpan("implication", 11));
                    }
                    if (needOrigin) {
                        SealedExpressionWithValidity originBuf[
                            1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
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
                    }
                    rec.doNotDisintegrate = recDnd;
                    rec.recursionHead = recursionHead;
                    rec.allowOrDisintegration = recAod;
                    rec.alreadyKnown = alreadyKnown;
                    rec.forceExistence = recForced;
                    rec.iteration = recIt;
                    rec.joinChunk = fp.joinChunk;
                    rec.gatedChecked = true;
                    rec.isBracketHead = isBracketRule;
                    rec.validityId = hitValidityId;
                    rec.knownHeadId = knownHeadId;
                    FiringRecord& stored = sealedPages.appendRecordMutable(rec);
                    if (chunkEntryIdx >= 0) {
                        ChunkHeadEntry e = fp.chunkDedup->headEntries[chunkEntryIdx];
                        e.recordPtr = &stored;
                        fp.chunkDedup->headEntries.setAt(chunkEntryIdx, e);
                        fp.lastPlainHeadEntryIdx = chunkEntryIdx;
                    }
                }
            }
        }
        else {
            assert(lmv.justification() != RuleJustification::goalBacktrack
                && "fireRuleRecord: a goal back tracking catcher is a demand rule, never a marker");
            if (!pure && lmv.justification() != RuleJustification::goalDemand) {
                return;
            }
            const int32_t demandSourceId = resolveBlockRuleId(
                memoryBlock, parameters, ruleIn, fromStore, lmv.originalImplicationId());
            const int kn = lmv.keyIdCount();
            StrSpan keySpans[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            assert(kn <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            // Keep transient replaced key texts on scratchArena until after within-chunk dedup.
            for (int k = 0; k < kn; ++k) {
                keySpans[k] = instantiateTemplateScratch(
                    scratchArena, ruleIn.decodeView(lmv.keyIdAt(k)), brPairs, numNormVars);
            }

            const ArenaOffset remMark = genArena.cursor();
            const int rn = lmv.remainingCount();
            StrSpan* remSpans = nullptr;
            int remUniq = 0;
            bool useCitationRemaining = false;
            if (rn > 0 && fp.citations != nullptr && fp.citations->remainingSealed) {
                useCitationRemaining = true;
            } else if (rn > 0) {
                remSpans = allocArenaArray<StrSpan>(genArena, rn);
                for (int ri = 0; ri < rn; ++ri)
                    remSpans[ri] = ruleIn.decodeView(lmv.remainingArgIdAt(ri));
                remUniq = gl::sortUniqueSpans(remSpans, rn);
            }

            if (fp.chunkDedup != nullptr) {
                fp.chunkDedup->beginChunk(fp.joinChunk);
                ScratchScope mkScope(scratchArena);
                const StrSpan expr = rplExprSpan;
                const int32_t remCount = useCitationRemaining ? fp.citations->remaining.size() : remUniq;
                int32_t cap = 4 + 4 + 4 + expr.len + 4 + 4;
                for (int k = 0; k < kn; ++k) cap += 4 + keySpans[k].len;
                for (int ri = 0; ri < remCount; ++ri) {
                    const StrSpan rs = useCitationRemaining
                        ? StrSpan(fp.citations->remaining[ri]) : remSpans[ri];
                    cap += 4 + rs.len;
                }
                ByteKeyBuilder kb(scratchArena, cap);
                kb.putPod(hitValidityId);
                kb.putPod(demandSourceId);
                kb.putSpanWithLen(expr);
                kb.putPod(static_cast<int32_t>(kn));
                for (int k = 0; k < kn; ++k) kb.putSpanWithLen(keySpans[k]);
                kb.putPod(static_cast<int32_t>(remCount));
                for (int ri = 0; ri < remCount; ++ri) {
                    const StrSpan rs = useCitationRemaining
                        ? StrSpan(fp.citations->remaining[ri]) : remSpans[ri];
                    kb.putSpanWithLen(rs);
                }
                const StrSpan key = kb.view();
                const int32_t prevCount = fp.chunkDedup->markerKeys.count();
                if (fp.chunkDedup->markerKeys.mint(key) <= prevCount) {
                    genArena.popTo(remMark);
                    return;
                }
            }

            StagedAdmissionValue admv;
            if (kn > 0) {
                SealedString* keyBuf = allocArenaArray<SealedString>(genArena, kn);
                for (int k = 0; k < kn; ++k) keyBuf[k] = seal(keySpans[k]);
                admv.key = SealedSpan<SealedString>::copyFrom(
                    sealedPages, keyBuf, kn);
            }
            if (useCitationRemaining) {
                admv.remainingArgsSorted = fp.citations->remaining;
            } else if (remUniq > 0) {
                SealedString* remBuf = allocArenaArray<SealedString>(genArena, remUniq);
                for (int ri = 0; ri < remUniq; ++ri) remBuf[ri] = seal(remSpans[ri]);
                admv.remainingArgsSorted =
                    SealedSpan<SealedString>::copyFrom(
                        sealedPages, remBuf, remUniq);
                if (fp.citations != nullptr) {
                    fp.citations->remaining = admv.remainingArgsSorted;
                    fp.citations->remainingSealed = true;
                }
            }
            genArena.popTo(remMark);

            admv.standardMaxAdmissionDepth = parameters.maxIterationNumberVariable;
            admv.standardMaxSecondaryNumber = parameters.standardMaxSecondaryNumber;
            admv.flag = false;

            StrSpan argSpans[ExecutionParameters::MAX_ARITY];
            const int32_t argCount = getArgsSpans(
                rplExprSpan, argSpans,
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
            const int32_t uniqueArgCount = gl::sortUniqueSpans(bareArgs, bareCount);

            const StaticLogicalEntity* markerEntity =
                definitions.staticImage().compiledEntity(extractExpressionSpan(rplExprSpan));
            assert(markerEntity && "marker rule head core expression must be compiled");

            {
                FiringRecord rec;
                rec.isMarker = true;
                rec.rplExpr2 = seal(rplExprSpan);
                rec.validityName = sealScope();
                rec.demandSourceImplId = demandSourceId;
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

/// @brief Merge one hashburst's firing records in deterministic `joinChunk` order
///        with burst deduplication, then apply their deposits to the LB.
///
/// @details
/// Consumer of the `FiringRecord`s of one block's Phase 2 — written by
/// `fireRuleRecord` (the join) — handed in as the LB's sealed part sets. Each part
/// owns disjoint ascending `FiringRecord::joinChunk` intervals (`I-406`), so
/// `forEachRecordInChunkOrder` streams records across parts without sorting in
/// `O(C * P + N)` time; bracket-lemma head records are canonically sorted.
/// Head, marker, and demand records are deduplicated per burst across chunks,
/// induction hypothesis firings are dropped at or below `_if_` scopes or
/// positive-product contradiction scopes, while head records deposit
/// `sameIterationInternalMail.statements` + `.exprOriginMap` +
/// `.disintegrationSignals` and markers feed `deferredIntegrationPreps` /
/// `admissionKeysAlgebra`.
///
/// @param memoryBlock   LB whose containers receive the deposits.
/// @param parts         The LB's sealed part sets; each part owns disjoint monotonic `joinChunk`s.
/// @param partCount     Number of part sets (`>= 0`; 0 deposits nothing).
/// @param lastJoinChunk Cut-off chunk when a doom line triggered (`INT32_MAX` otherwise).
/// @return Nothing.
/// @see `fireRuleRecord`, `forEachRecordInChunkOrder`, `FiringRecord`.
void HashRuleEvaluator::applyFiringRecords(Memory& memoryBlock,
        SealedPageSet* const* parts, int32_t partCount,
        int32_t lastJoinChunk) {
        if (partCount <= 0) return;
        ScratchArena& gArena = workerGenScratch();
        ScratchArena& keyArena = workerStringScratch();
        ScratchArena& ifArena = keyArena;
        const ArenaOffset mark = gArena.cursor();

        const int maxOrigins = parameters.compressor_mode
            ? parameters.compressor_max_origins_per_expr
            : parameters.max_origin_per_expr;
        const bool dedupPlainHeads = !parameters.compressor_mode;
        const DemandBuiltRuleRegistry& copyRegistry = DemandBuiltRuleRegistry::instance();
        const bool citeCopyOriginals = memoryBlock.strongStepBlock && copyRegistry.hasCopies();
        const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
        const bool gatedCopies = gatedRegistry.hasCopies();
        const BracketLemmaRegistry& bracketRegistry = BracketLemmaRegistry::instance();
        const bool bracketLemmas = bracketRegistry.count() > 0;

        {
            struct HeadWinner {
                const FiringRecord* rep;
                NameId origId;
                NameId valId;
                bool dnd;
                bool aod;
                bool forced;
                bool impliedRefusable;
                int32_t iteration;
            };
            DirtyState dedupDirty = DirtyState::Clean;
            PagedVector<NameId> openIfScopes(&gArena, &dedupDirty);
            bool openIfScopesListed = false;
            ColdHashSet<PodKeyStore<int64_t>> headKeys(&gArena, &dedupDirty);
            PagedVector<HeadWinner> headWinners(&gArena, &dedupDirty);
            PagedVector<const FiringRecord*> bracketRecs(&gArena, &dedupDirty);
            ColdHashSet<PodKeyStore<int64_t>> knownHeadKeys(&gArena, &dedupDirty);
            std::optional<ColdHashSet<BytesKeyStore>> unmintedKnownHeadKeys;
            ColdHashSet<BytesKeyStore> markerPrepKeys(&gArena, &dedupDirty);
            ColdHashSet<BytesKeyStore> markerAlgKeys(&gArena, &dedupDirty);
            ColdHashSet<BytesKeyStore> catchKeys(&gArena, &dedupDirty);
            ColdHashSet<BytesKeyStore> demandKeys(&gArena, &dedupDirty);

            const auto depositHeadOrigin = [&](const FiringRecord& rec, StrSpan expr, StrSpan validity,
                                               int32_t gateDep, int32_t gatedEntry,
                                               bool partnerMergedFiring) {
                const OriginTag tag = originTagFromString(StrSpan(rec.originTag));
                OriginDep depsBuf[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
                const int32_t depN = rec.originDeps.size();
                assert(depN <= 1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2
                    && "originDeps exceed the storage cap of a rule");
                int32_t historyN = 0;
                for (int32_t i = 0; i < depN; ++i) {
                    if (i == gateDep) continue;
                    depsBuf[historyN++] = OriginDep{
                        StrSpan(rec.originDeps[i].original),
                        StrSpan(rec.originDeps[i].validityName) };
                }
                if (gatedEntry >= 0) depsBuf[0].original = gatedRegistry.originalSpan(gatedEntry);
                if (citeCopyOriginals)
                    depsBuf[0].original = copyRegistry.citedRule(depsBuf[0].original);
                if (partnerMergedFiring)
                    depsBuf[0].original = memoryBlock.ruleInterner.decodeView(memoryBlock.recursionAuxyImplId);
                addInternalMailOrigin(memoryBlock.sameIterationInternalMail,
                              memoryBlock.originInterner,
                              expr, validity, tag, depsBuf, historyN,
                              maxOrigins);
            };

            RT_SCOPE_HERE("FIN_DEPOSIT_LOOP");
            RT_RECORD_KINDS(recordKinds);
            const auto resolveDemandSourceId = [&](int32_t rawId) -> int32_t {
                if (rawId >= 0) return rawId;
                assert(memoryBlock.theoremStore != nullptr && memoryBlock.theoremStoreStream != nullptr
                    && "applyFiringRecords: negative demandSourceImplId requires a bound theorem store");
                const Memory* sb = memoryBlock.theoremStore->storeBlock(*memoryBlock.theoremStoreStream);
                assert(sb != nullptr && "applyFiringRecords: missing stream store block");
                return memoryBlock.ruleInterner.encode(sb->ruleInterner.decodeView(-rawId));
            };
            int64_t appliedCount = 0;
            forEachRecordInChunkOrder(parts, partCount, lastJoinChunk, gArena, [&](const FiringRecord& rec) {
                ++appliedCount;
                if (rec.isOrdis2Demand) {
                    RT_RECORD_KIND(recordKinds, "FIN_STAGE_ORDIS2_DEMAND");
                    const int32_t demandSourceImplId = resolveDemandSourceId(rec.demandSourceImplId);
                    const StrSpan expr(rec.rplExpr2), validity(rec.validityName);
                    ScratchScope kScope(keyArena);
                    const int32_t lvN = rec.levels.size();
                    const int32_t cap = rec.isGoalNearMiss
                        ? (5 + validity.len + expr.len)
                        : (rec.isGoalBacktrack
                            ? (13 + validity.len + expr.len)
                            : (13 + validity.len + lvN * static_cast<int32_t>(sizeof(int32_t)) + expr.len));
                    ByteKeyBuilder kb(keyArena, cap);
                    kb.putPod(static_cast<uint8_t>(rec.isGoalNearMiss ? 1 : (rec.isGoalBacktrack ? 2 : 0)));
                    kb.putSpanWithLen(validity);
                    if (rec.isGoalBacktrack) {
                        // One record per catcher and missing premise: the
                        // drain judges each catcher by all its records.
                        kb.putPod(demandSourceImplId);
                        kb.putPod(rec.catcherScopeId);
                    } else if (!rec.isGoalNearMiss) {
                        kb.putPod(demandSourceImplId);
                        kb.putPod(lvN);
                        for (int32_t li = 0; li < lvN; ++li)
                            kb.putPod(static_cast<int32_t>(rec.levels[li]));
                    }
                    kb.putBytes(expr.ptr, expr.len);
                    const StrSpan key = kb.view();
                    if (demandKeys.contains(key)) return;
                    demandKeys.mint(key);
                    memoryBlock.admissionKeysOrdis2.push_back(
                        Ordis2DemandRecord{ rec.rplExpr2, rec.validityName,
                                            demandSourceImplId,
                                            rec.levels, rec.isGoalNearMiss,
                                            rec.isGoalBacktrack, rec.catcherScopeId });
                    return;
                }
                if (rec.isMarker) {
                    const int32_t demandSourceImplId = resolveDemandSourceId(rec.demandSourceImplId);
                    const StrSpan expr(rec.rplExpr2), validity(rec.validityName);
                    if (memoryBlock.lbMemory.catchGateKeys.lookup(demandSourceImplId) != 0) {
                        RT_RECORD_KIND(recordKinds, "FIN_STAGE_MARKER");
                        if (!mintScopedRuleDedupKey(keyArena, catchKeys, validity, demandSourceImplId, expr)) return;
                        memoryBlock.catchPermissionRecords.push_back(
                            CatchPermissionRecord{ rec.rplExpr2, rec.validityName, demandSourceImplId });
                        return;
                    }
                    RT_RECORD_KIND(recordKinds, "FIN_STAGE_MARKER");
                    {
                        assert(demandSourceImplId > 0
                            && "applyFiringRecords: a marker record without its copy");
                        if (mintScopedRuleDedupKey(keyArena, markerPrepKeys, validity, demandSourceImplId, expr)) {
                            memoryBlock.deferredIntegrationPreps.push_back(
                                DeferredIntegrationPrep{ rec.rplExpr2, rec.markerArgsSorted,
                                                         rec.validityName, demandSourceImplId });
                        }
                    }
                    {
                        ScratchScope kScope(keyArena);
                        const int32_t kc = rec.admv.key.size();
                        const int32_t rc = rec.admv.remainingArgsSorted.size();
                        int32_t cap = 4 + validity.len + 4 + expr.len + 4 + 4;
                        for (int32_t i = 0; i < kc; ++i) cap += 4 + rec.admv.key[i].size();
                        for (int32_t i = 0; i < rc; ++i) cap += 4 + rec.admv.remainingArgsSorted[i].size();
                        ByteKeyBuilder kb(keyArena, cap);
                        kb.putSpanWithLen(validity);
                        kb.putSpanWithLen(expr);
                        kb.putPod(kc);
                        for (int32_t i = 0; i < kc; ++i) kb.putSpanWithLen(StrSpan(rec.admv.key[i]));
                        kb.putPod(rc);
                        for (int32_t i = 0; i < rc; ++i)
                            kb.putSpanWithLen(StrSpan(rec.admv.remainingArgsSorted[i]));
                        const StrSpan algKey = kb.view();
                        if (!markerAlgKeys.contains(algKey)) {
                            markerAlgKeys.mint(algKey);
                            memoryBlock.admissionKeysAlgebra.push_back(
                                AdmissionKeyAlgebraRecord{
                                    SealedExpressionWithValidity{ rec.rplExpr2, rec.validityName },
                                    rec.admv });
                        }
                    }
                    return;
                }

                // Head record.
                const int32_t gatedEntry = (gatedCopies && !rec.gatedChecked)
                    ? gatedRegistry.find(StrSpan(rec.originDeps[0].original))
                    : -1;
                const bool isBracket = bracketLemmas
                    && (rec.gatedChecked
                        ? rec.isBracketHead
                        : (bracketRegistry.find(StrSpan(rec.originDeps[0].original)) >= 0));
                if (isBracket && !rec.recursionHead && gatedEntry < 0) {
                    bracketRecs.push_back(&rec);
                    return;
                }

                if (!dedupPlainHeads || rec.recursionHead || gatedEntry >= 0) {
                    const StrSpan expr(rec.rplExpr2);
                    StrSpan validity(rec.validityName);
                    ScratchScope ifFrame(ifArena);
                    ScratchString ifValidity;
                    bool partnerMergedFiring = false;
                    if (rec.recursionHead) {
                        RT_RECORD_KIND(recordKinds, "FIN_HYPOTHESIS_HEAD");
                        const NameId firingScope = memoryBlock.nameMap.encode(validity);
                        if (gl::ScopeSyntax::inductionScopeForbiddenAt(memoryBlock.nameMap, firingScope,
                                memoryBlock.stepHeadContradictionScope)) {
                            return;
                        }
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
                        if (seesIfFact) return;
                        if (memoryBlock.strongStepBlock) {
                            const int32_t depN = rec.originDeps.size();
                            assert(depN >= 2 && depN <= 1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2
                                && "applyFiringRecords: a hypothesis firing cites its rule and at most the storage cap of premises");
                            StrSpan gatePremises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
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
                            // The strong hypothesis stands only at `rec`, at a
                            // premise's forced witness or at a caught pair; a
                            // refused firing publishes nothing (D-742,
                            // D-1024).
                            if (!HypothesisFiringGate::allowed(rule, product, gatePremises, depN - 1, expr,
                                    validity, chain, partnerMergedFiring, memoryBlock.level))
                                return;
                        }
                        if (!rec.alreadyKnown) {
                            const int32_t depN = rec.originDeps.size();
                            assert(depN >= 2 && depN <= 1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2
                                && "applyFiringRecords: a hypothesis firing cites its rule and its premises");
                            StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
                            for (int32_t i = 1; i < depN; ++i)
                                premises[i - 1] = StrSpan(rec.originDeps[i].original);
                            const ScratchString payload =
                                gl::ScopeSyntax::ifScopePayloadScratch(ifArena, premises, depN - 1, expr);
                            if (!openIfScopesListed) {
                                IfScopeIdentity::collectOpenIfScopes(memoryBlock, openIfScopes);
                                openIfScopesListed = true;
                            }
                            if (ifScopeIdentity.hasIdenticalOpenIfScope(memoryBlock, firingScope,
                                    StrSpan(payload), openIfScopes))
                                return;
                            const int32_t namesBefore = memoryBlock.nameMap.nameCount();
                            const NameId ifScope = memoryBlock.nameMap.encodePush(firingScope, StrSpan(payload));
                            if (memoryBlock.nameMap.nameCount() != namesBefore)
                                openIfScopes.push_back(ifScope);
                            const StrSpan ifView = memoryBlock.nameMap.decodeView(ifScope);
                            ifValidity = ScratchString::copyFrom(ifArena, ifView.ptr, ifView.len);
                            validity = StrSpan(ifValidity);
                        }
                    }
#if RT_MEASUREMENT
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
                        for (int32_t i = 1; i < depN; ++i) {
                            if (i == gateDep) continue;
                            const NameId id = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[i].original));
                            const NameId scope = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[i].validityName));
                            assert(id != 0 && scope != 0 && "applyFiringRecords: a gated copy's premise is minted");
                            appendNonNegativeLevels(memoryBlock, id, scope, gatedLevels, gatedLevelN, 1024);
                        }
                        const NameId carrierId = memoryBlock.nameMap.lookup(gatedRegistry.carrierSpan(gatedEntry));
                        const NameId ruleScope = memoryBlock.nameMap.lookup(StrSpan(rec.originDeps[0].validityName));
                        assert(carrierId != 0 && ruleScope != 0
                            && "applyFiringRecords: the block knows a gated copy's carrier");
                        appendNonNegativeLevels(memoryBlock, carrierId, ruleScope, gatedLevels, gatedLevelN, 1024);
                        gatedLevelN = sortAndUniqueLevels(gatedLevels, gatedLevelN);
                        NameId constituentScopes[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2];
                        assert(depN <= 1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2
                            && "applyFiringRecords: a gated firing's constituents exceed the storage cap of a rule");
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
                    if (!alreadyKnown) {
                        RT_NOTE_ITERATIONS_HERE(1);
                        insertInternalStatement(memoryBlock.sameIterationInternalMail,
                                                memoryBlock.nameMap, expr, validity,
                                                gatedEntry >= 0 ? gatedLevels : rec.levels.begin(),
                                                gatedEntry >= 0 ? gatedLevelN : rec.levels.size());
                    }
                    if (parameters.trackHistory)
                        depositHeadOrigin(rec, expr, validity, gateDep, gatedEntry, partnerMergedFiring);
                    if (!alreadyKnown) {
                        const bool checkBracket = !rec.gatedChecked || rec.isBracketHead;
                        const bool forced = (bracketLemmas && checkBracket
                            && bracketOpening.forceBracketHead(memoryBlock, rec, expr))
                            || rec.forceExistence;
                        emitInternalHeadSignal(memoryBlock, rec, expr, validity, forced);
                    }
                    return;
                }

                // Plain head fast path under !compressor_mode.
                RT_RECORD_KIND(recordKinds, "FIN_PLAIN_HEAD");
                const StrSpan expr(rec.rplExpr2), validity(rec.validityName);
                if (rec.alreadyKnown) {
                    RT_RECORD_KIND(recordKinds, "FIN_PLAIN_KNOWN");
                    if (!parameters.trackHistory) return;
                    if (!parameters.compressor_mode && maxOrigins == 1
                        && hasSingleNonEqOrigin(memoryBlock, expr, validity)) {
                        return;
                    }
                    const NameId origId = rec.knownHeadId != 0
                        ? rec.knownHeadId : memoryBlock.nameMap.lookup(expr);
                    const NameId knownValId = rec.validityId != 0
                        ? rec.validityId : memoryBlock.nameMap.lookup(validity);
                    if (origId != 0 && knownValId != 0) {
                        const int64_t knownKey = packStatementKey(origId, knownValId);
                        if (!knownHeadKeys.contains(knownKey)) {
                            knownHeadKeys.mint(knownKey);
                            depositHeadOrigin(rec, expr, validity, -1, -1, false);
                        }
                    } else {
                        ScratchScope kScope(keyArena);
                        ByteKeyBuilder kb(keyArena, 4 + validity.len + expr.len);
                        kb.putSpanWithLen(validity);
                        kb.putBytes(expr.ptr, expr.len);
                        const StrSpan key = kb.view();
                        if (!unmintedKnownHeadKeys.has_value())
                            unmintedKnownHeadKeys.emplace(&gArena, &dedupDirty);
                        if (!unmintedKnownHeadKeys->contains(key)) {
                            unmintedKnownHeadKeys->mint(key);
                            depositHeadOrigin(rec, expr, validity, -1, -1, false);
                        }
                    }
                    return;
                }
                const NameId valId = rec.validityId != 0
                    ? rec.validityId : memoryBlock.nameMap.encode(validity);
                RT_RECORD_KIND(recordKinds, "FIN_PLAIN_UNKNOWN_DEDUP");
                const NameId origId = rec.knownHeadId != 0
                    ? rec.knownHeadId : memoryBlock.nameMap.encode(expr);
                const int64_t headKey = packStatementKey(origId, valId);
                const bool impliedRefusable =
                    equalSpans(StrSpan(rec.originTag), StrSpan("implication", 11));
                const int32_t prevHeadCount = headKeys.count();
                const int32_t id = headKeys.mint(headKey);
                if (id > prevHeadCount) {
                    assert(id == headWinners.size() + 1);
                    headWinners.push_back(HeadWinner{
                        &rec, origId, valId, rec.doNotDisintegrate, rec.allowOrDisintegration,
                        rec.forceExistence, impliedRefusable, rec.iteration });
                } else {
                    HeadWinner w = headWinners[id - 1];
                    w.dnd = w.dnd && rec.doNotDisintegrate;
                    w.aod = w.aod || rec.allowOrDisintegration;
                    w.forced = w.forced || rec.forceExistence;
                    w.impliedRefusable = w.impliedRefusable || impliedRefusable;
                    if (rec.iteration >= 0 && (w.iteration < 0 || rec.iteration < w.iteration))
                        w.iteration = rec.iteration;
                    if (levelsLexLess(rec.levels.begin(), rec.levels.size(),
                                      w.rep->levels.begin(), w.rep->levels.size()))
                        w.rep = &rec;
                    headWinners.setAt(id - 1, w);
                }
            });

            // Deposit deduplicated plain head winners in first-seen chunk order.
            for (int32_t i = 0; i < headWinners.size(); ++i) {
                const HeadWinner w = headWinners[i];
                const FiringRecord& rec = *w.rep;
                const StrSpan expr(rec.rplExpr2), validity(rec.validityName);
                RT_RECORD_KIND(recordKinds, "FIN_PLAIN_DEPOSIT");
                RT_NOTE_ITERATIONS_HERE(1);
                memoryBlock.sameIterationInternalMail.insertStatement(
                    w.origId, w.valId, rec.levels.begin(), rec.levels.size());
                if (parameters.trackHistory)
                    depositHeadOrigin(rec, expr, validity, -1, -1, false);
                memoryBlock.sameIterationInternalMail.setDisintegrationSignal(
                    packOriginKey(w.origId, w.valId),
                    w.dnd, w.aod, w.iteration, /*rh=*/false, /*orSource=*/false, -1, w.forced, w.impliedRefusable);
            }
            if (bracketRecs.size() > 0) {
                const int32_t bn = bracketRecs.size();
                const ArenaOffset brMark = gArena.cursor();
                const FiringRecord** sortedBrackets = allocArenaArray<const FiringRecord*>(gArena, bn);
                for (int32_t bi = 0; bi < bn; ++bi) sortedBrackets[bi] = bracketRecs[bi];
                std::sort(sortedBrackets, sortedBrackets + bn,
                    [](const FiringRecord* ap, const FiringRecord* bp) -> bool {
                        const FiringRecord& a = *ap;
                        const FiringRecord& b = *bp;
                        int c = compareSpans(StrSpan(a.rplExpr2), StrSpan(b.rplExpr2));
                        if (c != 0) return c < 0;
                        c = compareSpans(StrSpan(a.validityName), StrSpan(b.validityName));
                        if (c != 0) return c < 0;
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
                        if (levelsLexLess(a.levels.begin(), a.levels.size(),
                                          b.levels.begin(), b.levels.size()))
                            return true;
                        if (levelsLexLess(b.levels.begin(), b.levels.size(),
                                          a.levels.begin(), a.levels.size()))
                            return false;
                        if (a.doNotDisintegrate != b.doNotDisintegrate)
                            return a.doNotDisintegrate < b.doNotDisintegrate;
                        if (a.allowOrDisintegration != b.allowOrDisintegration)
                            return a.allowOrDisintegration < b.allowOrDisintegration;
                        if (a.alreadyKnown != b.alreadyKnown)
                            return a.alreadyKnown < b.alreadyKnown;
                        if (a.forceExistence != b.forceExistence)
                            return a.forceExistence < b.forceExistence;
                        return false;
                    });
                for (int32_t bi = 0; bi < bn; ++bi) {
                    const FiringRecord& rec = *sortedBrackets[bi];
                    const StrSpan expr(rec.rplExpr2), validity(rec.validityName);
                    RT_RECORD_KIND(recordKinds, "FIN_PLAIN_HEAD");
                    if (!rec.alreadyKnown) {
                        RT_NOTE_ITERATIONS_HERE(1);
                        insertInternalStatement(memoryBlock.sameIterationInternalMail,
                                                memoryBlock.nameMap, expr, validity,
                                                rec.levels.begin(), rec.levels.size());
                    }
                    if (parameters.trackHistory)
                        depositHeadOrigin(rec, expr, validity, -1, -1, false);
                    if (!rec.alreadyKnown) {
                        const bool forced = bracketOpening.forceBracketHead(memoryBlock, rec, expr)
                            || rec.forceExistence;
                        emitInternalHeadSignal(memoryBlock, rec, expr, validity, forced);
                    }
                }
                gArena.popTo(brMark);
            }
            RT_NOTE_ITERATIONS_HERE(appliedCount);
        }
        gArena.popTo(mark);
    }
}
