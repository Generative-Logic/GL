/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "shared_fact_intake.hpp"

#include "canonicalizer.hpp"
#include "statement_knowledge.hpp"
#include "theorem_store.hpp"
#include "../infra/rt_tracker.hpp"
#include "../proof/worker_context.hpp"

#include <algorithm>
#include <cstring>

namespace gl {

namespace {

    /// @brief An array of @p count cells on a scratch arena.
    ///
    /// @tparam T The trivially copyable cell type.
    /// @param arena The scratch arena.
    /// @param count How many cells (one more is reserved, so 0 is legal).
    /// @return The first cell; the caller initializes the cells.
    template <class T>
    T* scratchCells(ScratchArena& arena, int32_t count) {
        return reinterpret_cast<T*>(arena.resolve(arena.alloc(
            (count + 1) * static_cast<int32_t>(sizeof(T)), static_cast<int32_t>(alignof(T)))));
    }

    /// @brief One name a block's classes rewrite, in the shared name space.
    struct NameRewrite {
        NameId member;
        NameId representative;
    };

    /// @brief Rewrite the arguments of a row by a block's class rewrites.
    ///
    /// @param row      The row; its arguments are replaced in place.
    /// @param rewrites The rewrites.
    /// @param count    How many rewrites there are.
    /// @return Nothing.
    void canonicalRow(JoinRow& row, const NameRewrite* rewrites, int32_t count) {
        for (int32_t a = 0; a < row.arity; ++a)
            for (int32_t i = 0; i < count; ++i)
                if (row.arg[a] == rewrites[i].member) { row.arg[a] = rewrites[i].representative; break; }
    }

    /// @brief Flag of a row the block's last intake did not read (beside
    ///        `JoinFiring::kRowLocal` in the intake's row flags).
    constexpr uint8_t kRowUnseen = 0x40;

    /// @brief Fetch the frozen `SharedStoreRuleIndex` for @p storeBlock.
    ///
    /// @details Strict lookup with zero lazy rebuilding or host allocation:
    ///          `SharedFactStore::prepareStoreRuleIndex` must have prepared the
    ///          index at the single-threaded barrier before Phase 1 runs.
    /// @param store      Process-wide shared fact store (read-only).
    /// @param storeBlock Resident theorem-store block.
    /// @return Non-null pointer to an up-to-date store rule index.
    /// @invariant Asserts when no up-to-date index exists for @p storeBlock.
    const SharedStoreRuleIndex* resolveStoreRuleIndex(const SharedFactStore& store, const Memory& storeBlock) {
        const SharedStoreRuleIndex* idx = store.findStoreRuleIndex(storeBlock);
        assert(idx != nullptr
            && "SharedFactIntake: store rule index must be prepared before phase 1");
        return idx;
    }

    /// @brief The visitor of the intake's join: marks the facts of every
    ///        complete binding.
    ///
    /// @details
    /// The chain is the block's own rows (indices below `ownCount`), the
    /// store's rows (the next `factCount` indices) and the rewritten rows.
    /// The seed rows are the block's local rows and the rewritten rows: the
    /// canonical form of a fact under the block's classes is a row of the
    /// block's own (I-217). `accept` keeps the premises before the seed
    /// premise off the seed rows, so a binding is found once, at its first
    /// premise on a seed row, and refuses a store row whose fact the block
    /// reads in canonical form (`replaced`): that fact stands in the
    /// rewritten rows. It also tracks `hasLocal[depth]` and
    /// `hasUnwantedFact[depth]` along the search and prunes at the last premise
    /// (`depth == premiseCount - 1`) whenever `needLocal` lacks a local/rewritten
    /// row or no matched fact is still unmarked in `wanted`. `complete` marks
    /// the fact of every premise that is no own row via `markWanted`.
    ///
    /// A search on what the last intake did not read seeds each premise on
    /// the block's unseen rows (`seedFlag` is `kRowUnseen`; the premises
    /// before the seed premise stay off the unseen rows) and then on the
    /// store's newer facts (`seedOnNewFacts`, the facts from `newFactFrom`).
    /// For a rule that is not local (`needLocal`) it counts a binding only
    /// when one of its own rows is a local row: those are the bindings the
    /// whole search finds that hold an unseen row or a newer fact.
    struct IntakeJoin {
        const uint8_t* ownFlags = nullptr;
        int32_t ownCount = 0;
        const JoinRow* factRows = nullptr;
        int32_t factCount = 0;
        const JoinRow* rewrittenRows = nullptr;
        const uint8_t* skipFact = nullptr;      ///< per fact: read in canonical form or already in own rows (nullptr: none)
        const uint8_t* skipRewritten = nullptr; ///< per rewritten row: already covered by a local own row (nullptr: none)
        uint8_t* wanted = nullptr;
        int32_t* wantedList = nullptr;          ///< dense list of marked fact indices
        int32_t* wantedCount = nullptr;         ///< length of `wantedList`
        int32_t premiseCount = 0;
        int32_t seedPremise = -1;
        uint8_t seedFlag = JoinFiring::kRowLocal;   ///< the flag of the seed rows
        bool onUnseen = false;                      ///< reading incremental unseen/newFact seeds under unchanged rewrites
        bool needLocal = false;                     ///< count only a binding with a local/rewritten seed row
        bool seedOnNewFacts = false;                ///< the seed rows are the store's newer facts
        int32_t newFactFrom = 0;                    ///< the first fact the last intake had not read
        const int32_t* factSliceIds = nullptr;      ///< per fact index: slice id in `factTable.predSlices` (-1 if non-flat)
        int32_t* sliceUnwanted = nullptr;           ///< per slice id: remaining facts with `wanted == 0 && skipFact == 0`
        const bool* matched = nullptr;              ///< per premise matched flags owned by `joinRule`
        int32_t premiseSliceId[FiringPremises::kMaxPremises] = {};
        bool allowSlicePrune = false;               ///< true when `rewrittenCount == 0` and `factTable.predSlices` exists
        bool hasLocal[FiringPremises::kMaxPremises + 1] = {};
        bool hasUnwantedFact[FiringPremises::kMaxPremises + 1] = {};

        /// @brief Mark shared fact @p f as wanted and record it once in `wantedList`.
        ///
        /// @details Ensures `wantedList` contains each marked shared fact at most
        ///          once while maintaining O(1) membership lookup in `wanted` and
        ///          decrementing `sliceUnwanted` when `skipFact[f] == 0`.
        /// @param f Shared fact index.
        /// @return Nothing.
        GL_FORCEINLINE void markWanted(int32_t f) const {
            if (wanted[f] == 0) {
                wanted[f] = 1;
                wantedList[(*wantedCount)++] = f;
                if (sliceUnwanted != nullptr && (skipFact == nullptr || skipFact[f] == 0)) {
                    const int32_t sid = factSliceIds[f];
                    if (sid >= 0) {
                        assert(sliceUnwanted[sid] > 0
                            && "IntakeJoin::markWanted: sliceUnwanted underflow");
                        --sliceUnwanted[sid];
                    }
                }
            }
        }

        /// @brief Check whether @p row may fill @p premise at @p depth and prune
        ///        complete bindings that add no new wanted fact or lack `needLocal`.
        ///
        /// @details Enforces seed ordering, skips masked facts/rewritten rows,
        ///          and updates `hasLocal[depth + 1]` and `hasUnwantedFact[depth + 1]`.
        /// @param premise Premise index being matched.
        /// @param row     Chain index (or `kJoinReflexiveRow`).
        /// @param depth   Count of premises already matched before @p premise.
        /// @return True to descend deeper.
        bool accept(int32_t premise, int32_t row, int32_t depth) {
            bool rowIsLocal = false;
            bool rowIsUnwantedFact = false;
            if (row == kJoinReflexiveRow) {
                // Reflexive equality adds neither a local row nor a shared fact.
            } else if (row < ownCount) {
                if (!(premise > seedPremise || seedOnNewFacts || (ownFlags[row] & seedFlag) == 0))
                    return false;
                rowIsLocal = (ownFlags[row] & JoinFiring::kRowLocal) != 0;
            } else if (row < ownCount + factCount) {
                const int32_t src = factRows[row - ownCount].source;
                if (skipFact != nullptr && skipFact[src] != 0) return false;
                // Seeded on the newer facts: the premises before the seed
                // premise stay off them, so a binding is found once per pass.
                if (seedOnNewFacts && premise < seedPremise && src >= newFactFrom) return false;
                rowIsUnwantedFact = (wanted[src] == 0);
            } else {
                const int32_t rwIdx = row - ownCount - factCount;
                if (skipRewritten != nullptr && skipRewritten[rwIdx] != 0) return false;
                if (!onUnseen) {
                    if (premise <= seedPremise) return false;
                } else if (seedOnNewFacts && premise < seedPremise
                    && rewrittenRows[rwIdx].source >= newFactFrom) {
                    return false;
                }
                rowIsLocal = true;
                rowIsUnwantedFact = (wanted[rewrittenRows[rwIdx].source] == 0);
            }
            const bool nextLocal = hasLocal[depth] || rowIsLocal;
            const bool nextUnwanted = hasUnwantedFact[depth] || rowIsUnwantedFact;
            if (depth == premiseCount - 1) {
                if ((needLocal && !nextLocal) || !nextUnwanted) return false;
            } else if (!nextUnwanted && allowSlicePrune) {
                bool anyFutureSlice = false;
                for (int32_t k = 0; k < premiseCount; ++k) {
                    if (k == premise || matched[k]) continue;
                    const int32_t sid = premiseSliceId[k];
                    if (sid >= 0 && sliceUnwanted[sid] > 0) {
                        anyFutureSlice = true;
                        break;
                    }
                }
                if (!anyFutureSlice) return false;
            }
            hasLocal[depth + 1] = nextLocal;
            hasUnwantedFact[depth + 1] = nextUnwanted;
            return true;
        }

        /// @brief Deliver every shared fact in a surviving complete binding.
        ///
        /// @details Iterates matched premises and calls `markWanted` on each
        ///          store or rewritten fact row when `needLocal` holds.
        /// @param binding Variable values bound across the rule (unused).
        /// @param rowOf   Matched chain index per premise.
        /// @return Always true (keep searching).
        bool complete(const NameId* binding, const int32_t* rowOf) {
            (void)binding;
            if (needLocal) {
                bool local = false;
                for (int32_t q = 0; q < premiseCount && !local; ++q) {
                    const int32_t row = rowOf[q];
                    if (row == kJoinReflexiveRow) continue;
                    local = row < ownCount
                        ? (ownFlags[row] & JoinFiring::kRowLocal) != 0
                        : row >= ownCount + factCount;
                }
                if (!local) return true;
            }
            for (int32_t q = 0; q < premiseCount; ++q) {
                const int32_t row = rowOf[q];
                if (row == kJoinReflexiveRow || row < ownCount) continue;
                const int32_t fact = row < ownCount + factCount
                    ? factRows[row - ownCount].source
                    : rewrittenRows[row - ownCount - factCount].source;
                markWanted(fact);
            }
            return true;
        }
    };

} // namespace

/// @brief Format a flat atom row in the shared name space onto @p arena.
///
/// @details Produces `(name[a1,...,an])` (with leading `'!'` when negated). Positive
///          identifiers resolve from @p sharedNames; negative identifiers resolve from
///          @p names at `-id`.
///
/// @param row         Flat atom row (arity at least 1).
/// @param sharedNames Mail string table for shared identifiers.
/// @param names       Owning block name map for block-local identifiers.
/// @param arena       Scratch arena receiving the formatted text.
/// @return Formatted span residing on @p arena.
/// @invariant Asserts formatted output fits the allocated buffer; zero heap.
StrSpan SharedFactIntake::rowText(const JoinRow& row, const ColdStringTable& sharedNames,
                                  const NameMap& names, ScratchArena& arena) {
    int32_t length = decodeSharedOrBlockName(row.nameId, sharedNames, names).len + row.arity + 4;
    for (int32_t a = 0; a < row.arity; ++a)
        length += decodeSharedOrBlockName(row.arg[a], sharedNames, names).len;
    char* text = arena.resolve(arena.alloc(length, 1));
    int32_t at = 0;
    const auto put = [&](const StrSpan& part) {
        std::memcpy(text + at, part.ptr, static_cast<std::size_t>(part.len));
        at += part.len;
    };
    if (row.negation != 0) text[at++] = '!';
    text[at++] = '(';
    put(decodeSharedOrBlockName(row.nameId, sharedNames, names));
    text[at++] = '[';
    for (int32_t a = 0; a < row.arity; ++a) {
        if (a > 0) text[at++] = ',';
        put(decodeSharedOrBlockName(row.arg[a], sharedNames, names));
    }
    text[at++] = ']';
    text[at++] = ')';
    assert(at <= length && "rowText: the text outgrew its buffer");
    return StrSpan(text, at);
}

/// @brief Probe @p store for a complementary OR-leaf refuter or its mirrored negated equality.
///
/// @details Checks exact text lookup first, then formats and probes `!(=[b,a])` on
///          @p genArena (rewound) when @p complement is `!(=[a,b])` with distinct sides.
///
/// @param store      Frozen shared fact store.
/// @param complement Complementary refuter statement text.
/// @param genArena   Worker general-tier scratch arena for mirrored negated equalities.
/// @return Matching fact index, or `-1` when absent.
/// @invariant Restores @p genArena cursor on mirrored lookup; zero heap.
int32_t SharedFactIntake::lookupOrComplementFact(const SharedFactStore& store,
                                                 const StrSpan& complement, ScratchArena& genArena) {
    const int32_t direct = store.factOfText(complement);
    if (direct >= 0) return direct;
    int32_t negation = 0;
    int32_t argCount = 0;
    StrSpan pred;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (!SharedFactStore::flatAtom(complement, negation, pred, args, argCount)) return -1;
    if (negation != 1 || pred.len != 1 || pred.ptr[0] != '=' || argCount != 2
        || equalSpans(args[0], args[1])) {
        return -1;
    }
    const ArenaOffset textMark = genArena.cursor();
    const StrSpan mirroredText = formatNegatedEqualityScratch(genArena, args[1], args[0]);
    const int32_t mirrored = store.factOfText(mirroredText);
    genArena.popTo(textMark);
    return mirrored;
}

/// @brief Resolve the active non-shadow theorem-store block read by @p body.
///
/// @details Queries `body.theoremStore->cumulativeSide(body)` when a theorem store is
///          attached and returns the underlying store block only when the cumulative side
///          is active and not in shadow mode. Asserts the store block exists and reads
///          `JoinRuleStore::kPoolAll`.
///
/// @param body Reader logic block whose theorem-store attachment is inspected.
/// @return Resident theorem-store block pointer, or `nullptr` when inactive or shadowed.
/// @invariant Asserts active non-shadow sides resolve to a non-null `kPoolAll` store block.
const Memory* SharedFactIntake::resolveActiveStoreBlock(const Memory& body) {
    const StoreSide side = body.theoremStore != nullptr ? body.theoremStore->cumulativeSide(body)
                                                        : StoreSide{};
    const Memory* const storeBlock = side.active() && !side.shadow
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    assert((storeBlock != nullptr || !side.active() || side.shadow)
        && "SharedFactIntake::resolveActiveStoreBlock: an active store side has a store block");
    assert((storeBlock == nullptr || side.pool == JoinRuleStore::kPoolAll)
        && "SharedFactIntake::resolveActiveStoreBlock: store block reads kPoolAll");
    return storeBlock;
}

/// @brief Bind the intake to the batch's parameters, canonicalizer and mail
///        log.
///
/// @details
/// The intake keeps no state of its own between blocks.
///
/// @param parameters    The prover parameters (iteration cap of the rows).
/// @param canonicalizer The door's representative rule, read for the block's
///                      classes.
/// @param mailLog       The batch's mail log, which holds the facts' blobs.
SharedFactIntake::SharedFactIntake(const ProverParameters& parameters,
                                   const Canonicalizer& canonicalizer, MailLog& mailLog)
    : parameters(parameters), canonicalizer(canonicalizer), mailLog(mailLog) {}

/// @brief Deliver the anchor facts one block needs into its inbox.
///
/// @details
/// Called in phase 1 after the mail pull and before the absorb, under the
/// block's worker claim. In order:
/// 1. the block's rows as the join reads them (known, within the iteration
///    cap, outside frozen OR branches, used as a premise, no `(=[x,x])`),
///    translated into the shared name space (a name the mail string table
///    does not hold becomes the negative of its block id) and sorted;
/// 2. the names the block's classes at `main` rewrite, read from its positive
///    equalities with the door's representative rule, and the rewritten rows
///    of every plain fact naming one of them (`SharedFact::kind`): the block
///    reads such a fact in canonical form only, as the deposit door would
///    store it. A negated equality whose two sides the classes make one name
///    is taken in: it contradicts the class. An anchor row is read as stated;
/// 3. the facts that negate a known statement, by text and by canonical row,
///    and every pair of facts that negate each other in the block's
///    canonical forms;
/// 4. the facts that are goals of the block, and the facts that refute a
///    leaf of an active on-demand OR source (`body.orImplications`);
/// 5. the facts of every complete binding of a rule the block reads: its own
///    rules and the theorem store's cumulative rules. A local rule is joined
///    unseeded, every other rule once per premise with that premise on a seed
///    row: a local row of the block or a rewritten row, which the block holds
///    as a row of its own (I-217). A rule none of whose premises carries a
///    predicate of a seed row is not read (`joinMarkSeedPredicates`);
/// 6. the delivery: every marked fact the block does not know yet is decoded
///    from its blob into `body.mailIn`. A fact is known by its text at
///    `main` or by its row among the block's rows; a fact the block reads in
///    canonical form by that form's row or text.
/// Sets `body.sharedFactsSeen` to the store's fact count and
/// `body.sharedStoreRulesSeen` to the theorem store's rule count. A block
/// that is as its last intake saw it (@p unchanged) with no newer facts or
/// store rules short-circuits with zero deliveries.
///
/// @param body      The block (`readsSharedFacts`, asserted).
/// @param coreId    The worker's scratch slot.
/// @param unchanged Whether the block is as its last intake saw it.
/// @return How many facts were delivered.
/// @invariant The store is not written during the call (parallel phase);
///            only this block's inbox is.
/// @see SharedFactStore, joinDescend.
int32_t SharedFactIntake::run(Memory& body, unsigned coreId, bool unchanged) {
    assert(body.readsSharedFacts && "SharedFactIntake::run: the block does not read shared anchor facts");
    assert(!body.theoremStoreBlock && "SharedFactIntake::run: a theorem store block never runs intake");
    SharedFactStore& store = sharedFactStore();
    const int32_t factTotal = store.count();
    const int32_t factsBefore = body.sharedFactsSeen;
    const Memory* const ruleStoreBlock = body.theoremStore != nullptr
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    const int32_t storeRuleCount = ruleStoreBlock != nullptr ? ruleStoreBlock->joinRules.rules.size() : 0;
    const uint64_t storeRulesClearEpoch = ruleStoreBlock != nullptr ? ruleStoreBlock->joinRules.clearEpoch : 0;
    const bool storeRulesReset = storeRulesClearEpoch != body.lbMemory.sharedStoreRulesClearEpoch;
    const int32_t rulesBefore = storeRulesReset ? 0 : body.sharedStoreRulesSeen;
    body.sharedFactsSeen = factTotal;
    body.sharedStoreRulesSeen = storeRuleCount;
    body.lbMemory.sharedStoreRulesClearEpoch = storeRulesClearEpoch;
    if (factTotal == 0) return 0;
    if (unchanged && !storeRulesReset && storeRuleCount == rulesBefore && factTotal == factsBefore) {
        store.newFactIntakes.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    store.fullIntakes.fetch_add(1, std::memory_order_relaxed);

    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();
    const NameMap& names = body.nameMap;
    const ColdStringTable& sharedNames = mailInterner();
    LbMemory& lm = body.lbMemory;
    const int32_t nameCount = names.nameCount();
    const int32_t blockNameCap = nameCount + 1;
    NameId* sharedOfBlock = scratchCells<NameId>(genArena, blockNameCap);
    const int32_t cachedLen = lm.sharedNameCache.size();
    const int32_t internerCount = sharedNames.count();
    const uint32_t internerEpoch = sharedNames.insertEpoch();
    const uint32_t nameEpoch = lm.nameStrings.insertEpoch();
    const bool namesValid = cachedLen > 0
        && cachedLen <= blockNameCap
        && lm.sharedNameCacheNameCount >= 0
        && nameCount >= lm.sharedNameCacheNameCount
        && (nameEpoch - lm.sharedNameCacheNameEpoch)
            == static_cast<uint32_t>(nameCount - lm.sharedNameCacheNameCount);
    const bool internerExact = namesValid
        && lm.sharedNameCacheInternerCount >= 0
        && lm.sharedNameCacheInternerEpoch == internerEpoch
        && lm.sharedNameCacheInternerCount == internerCount;
    const bool internerAppendOnly = namesValid
        && !internerExact
        && lm.sharedNameCacheInternerCount >= 0
        && internerCount >= lm.sharedNameCacheInternerCount
        && (internerEpoch - lm.sharedNameCacheInternerEpoch)
            == static_cast<uint32_t>(internerCount - lm.sharedNameCacheInternerCount);
    bool cacheDirty = false;
    bool clearedNeg = false;
    bool prefixDirty = false;
    bool fullReset = false;
    if (internerExact || internerAppendOnly) {
        lm.sharedNameCache.copyRunTo(0, cachedLen, sharedOfBlock);
        if (blockNameCap > cachedLen) {
            std::memset(sharedOfBlock + cachedLen, 0,
                static_cast<std::size_t>(blockNameCap - cachedLen) * sizeof(NameId));
        }
        if (internerAppendOnly) {
            for (int32_t i = 0; i < cachedLen; ++i) {
                if (sharedOfBlock[i] < 0) {
                    sharedOfBlock[i] = 0;
                    clearedNeg = true;
                    prefixDirty = true;
                }
            }
        }
    } else {
        std::memset(sharedOfBlock, 0, static_cast<std::size_t>(blockNameCap) * sizeof(NameId));
        fullReset = true;
    }
    const auto sharedName = [&](NameId id) -> NameId {
        assert(id > 0 && id < blockNameCap && "SharedFactIntake::run: block name id out of range");
        NameId cached = sharedOfBlock[id];
        if (cached != 0) return cached;
        const int32_t shared = sharedNames.lookup(names.decodeView(id));
        cached = shared != 0 ? static_cast<NameId>(shared) : -id;
        sharedOfBlock[id] = cached;
        cacheDirty = true;
        if (!fullReset && id < cachedLen) prefixDirty = true;
        return cached;
    };

    // 1. The block's rows, in the shared name space.
    RT_SCOPE_HERE("INTAKE_SEARCH");
    const int32_t statementCount = body.intEncodedStatements.size();
    JoinRow* translated = scratchCells<JoinRow>(genArena, statementCount);
    uint8_t* translatedFlags = scratchCells<uint8_t>(genArena, statementCount);
    // Per-statement known status cached from Step 1 for Step 3 and 3b: 0 unchecked, 1 unknown, 2 known.
    uint8_t* knownFlag = scratchCells<uint8_t>(genArena, statementCount);
    std::memset(knownFlag, 0, static_cast<std::size_t>(statementCount));
    int32_t ownCount = 0;
    int32_t localRowCount = 0;
    const NameId equalityId = names.lookup(StrSpan("=", 1));
    uint8_t* predPremiseMask = scratchCells<uint8_t>(genArena, blockNameCap);
    std::memset(predPremiseMask, 0, static_cast<std::size_t>(blockNameCap));
    {
        const auto& usedCores = lm.usedAsPremiseCorePairs;
        for (int32_t u = 1; u <= usedCores.count(); ++u) {
            const uint64_t packed = static_cast<uint64_t>(usedCores.keyAt(u));
            const NameId pred = static_cast<NameId>(static_cast<uint32_t>(packed >> 32));
            const int32_t pol = static_cast<int32_t>(static_cast<uint32_t>(packed));
            assert(pred > 0 && pred < blockNameCap
                && "SharedFactIntake::run: usedAsPremiseCorePairs predicate out of range");
            predPremiseMask[pred] |= (pol != 0 ? uint8_t{2} : uint8_t{1});
        }
        if (equalityId != 0) predPremiseMask[equalityId] = uint8_t{3};

        const int32_t localCount = body.intLocalEncodedStatements.size();
        const bool hasLocalStatements = localCount > 0;
        int64_t* localKeys = hasLocalStatements ? scratchCells<int64_t>(genArena, localCount) : nullptr;
        for (int32_t j = 0; j < localCount; ++j) {
            localKeys[j] = packStatementKey(body.intLocalEncodedStatements[j].originalId,
                                            body.intLocalEncodedStatements[j].validityId);
        }
        const bool localSorted = localCount > 16;
        if (localSorted) std::sort(localKeys, localKeys + localCount);
        const auto isLocalStatement = [&](int64_t key) -> bool {
            if (!hasLocalStatements) return false;
            if (localSorted) return std::binary_search(localKeys, localKeys + localCount, key);
            for (int32_t j = 0; j < localCount; ++j)
                if (localKeys[j] == key) return true;
            return false;
        };
        const bool anyFrozen = !body.frozenOrBranches.empty();
        for (int32_t i = 0; i < statementCount; ++i) {
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.maxIteration > parameters.maxIterationNumberVariable) continue;
            if (anyFrozen && isScopeFrozenInBlock(body, s.validityId)) continue;
            const bool isKnown = body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) != nullptr;
            knownFlag[i] = isKnown ? uint8_t{2} : uint8_t{1};
            if (!isKnown) continue;
            if (!s.isAnchor && (predPremiseMask[s.nameId] & (s.negation != 0 ? uint8_t{2} : uint8_t{1})) == 0)
                continue;
            assert(s.arity >= 0 && s.arity <= ExecutionParameters::MAX_ARITY);
            if (equalityId != 0 && s.nameId == equalityId && s.negation == 0 && s.arity == 2
                && s.argFullId[0] == s.argFullId[1]) continue;
            JoinRow row;
            row.nameId = sharedName(s.nameId);
            row.negation = s.negation;
            row.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) row.arg[k] = sharedName(s.argFullId[k]);
            row.source = i;
            const bool isLocal = isLocalStatement(packStatementKey(s.originalId, s.validityId));
            if (isLocal) ++localRowCount;
            translatedFlags[ownCount] = isLocal ? JoinFiring::kRowLocal : static_cast<uint8_t>(0);
            translated[ownCount++] = row;
        }
    }
    int32_t* order = scratchCells<int32_t>(genArena, ownCount);
    for (int32_t r = 0; r < ownCount; ++r) order[r] = r;
    std::sort(order, order + ownCount, [&](int32_t a, int32_t b) {
        return JoinRowTable::rowLess(translated[a], translated[b]);
    });
    JoinRow* own = scratchCells<JoinRow>(genArena, ownCount);
    uint8_t* ownFlags = scratchCells<uint8_t>(genArena, ownCount);
    for (int32_t r = 0; r < ownCount; ++r) {
        own[r] = translated[order[r]];
        ownFlags[r] = translatedFlags[order[r]];
    }
    int64_t* ownPredNeg = scratchCells<int64_t>(genArena, ownCount);
    const int32_t ownPredNegCount = collectUniquePredNegKeys(own, ownCount, ownPredNeg);
    const auto ownHasPredNeg = [&](NameId pred, int32_t neg) -> bool {
        return std::binary_search(ownPredNeg, ownPredNeg + ownPredNegCount,
                                  packPredNegKey(pred, neg));
    };

    // 2. The names the block's classes at main rewrite, and the rewritten
    // rows of the facts that name one of them.
    const NameId sharedEqId = equalityId != 0 ? sharedName(equalityId) : 0;
    NameRewrite* rewrites = scratchCells<NameRewrite>(genArena, 2 * ownCount);
    int32_t rewriteCount = 0;
    if (equalityId != 0 && ownHasPredNeg(sharedEqId, 0)) {
        for (int32_t r = 0; r < ownCount; ++r) {
            const IntEncodedExpr& s = body.intEncodedStatements[own[r].source];
            if (s.nameId != equalityId || s.negation != 0 || s.arity != 2
                || s.validityId != NameMap::MAIN_ID) continue;
            for (int32_t a = 0; a < 2; ++a) {
                const NameId member = s.argFullId[a];
                const NameId representative =
                    canonicalizer.representativeAt(body, member, NameMap::MAIN_ID, genArena);
                if (representative == 0 || representative == member) continue;
                const NameId sharedMember = sharedName(member);
                bool listed = false;
                for (int32_t i = 0; i < rewriteCount; ++i)
                    listed = listed || rewrites[i].member == sharedMember;
                if (!listed) rewrites[rewriteCount++] = NameRewrite{ sharedMember, sharedName(representative) };
            }
        }
    }
    if (rewriteCount > 1) {
        std::sort(rewrites, rewrites + rewriteCount, [](const NameRewrite& a, const NameRewrite& b) {
            return a.member != b.member ? a.member < b.member : a.representative < b.representative;
        });
    }
    uint64_t* packedRewrites = rewriteCount > 0 ? scratchCells<uint64_t>(genArena, rewriteCount) : nullptr;
    for (int32_t i = 0; i < rewriteCount; ++i) {
        packedRewrites[i] =
            (static_cast<uint64_t>(static_cast<uint32_t>(rewrites[i].member)) << 32)
            | static_cast<uint64_t>(static_cast<uint32_t>(rewrites[i].representative));
    }
    bool rewritesUnchanged = body.sharedIntakeRowsKept
        && lm.sharedIntakeRewritesValid
        && lm.sharedIntakeRewrites.size() == rewriteCount;
    if (rewritesUnchanged && rewriteCount > 0) {
        uint64_t* prevRewrites = scratchCells<uint64_t>(genArena, rewriteCount);
        lm.sharedIntakeRewrites.copyRunTo(0, rewriteCount, prevRewrites);
        rewritesUnchanged = std::memcmp(prevRewrites, packedRewrites,
            static_cast<std::size_t>(rewriteCount) * sizeof(uint64_t)) == 0;
    }

    uint8_t* wanted = scratchCells<uint8_t>(genArena, factTotal);
    std::memset(wanted, 0, static_cast<std::size_t>(factTotal));
    int32_t* wantedList = scratchCells<int32_t>(genArena, factTotal);
    int32_t wantedCount = 0;
    const auto markWanted = [&](int32_t f) {
        if (wanted[f] == 0) {
            wanted[f] = 1;
            wantedList[wantedCount++] = f;
        }
    };
    const auto markRowsLike = [&](const JoinRowTable& table, const JoinRow& probe,
                                  int32_t prefixLen, const uint8_t* skipMask,
                                  int32_t extraAlsoMark) {
        const std::pair<int32_t, int32_t> range = table.rowsLike(probe, prefixLen);
        for (int32_t r = range.first; r < range.second; ++r) {
            const int32_t fi = table.rows[r].source;
            if (skipMask != nullptr && skipMask[fi] != 0) continue;
            markWanted(fi);
            if (extraAlsoMark >= 0) markWanted(extraAlsoMark);
        }
    };
    JoinRow* rewritten = nullptr;
    int32_t rewrittenCount = 0;
    uint8_t* replaced = nullptr;
    if (rewriteCount > 0) {
        uint8_t* named = scratchCells<uint8_t>(genArena, factTotal);
        std::memset(named, 0, static_cast<std::size_t>(factTotal));
        int32_t* namedList = scratchCells<int32_t>(genArena, factTotal);
        int32_t namedCount = 0;
        for (int32_t i = 0; i < rewriteCount; ++i) {
            int32_t listCount = 0;
            const int32_t* list = store.factsNaming(rewrites[i].member, listCount);
            for (int32_t j = 0; j < listCount; ++j) {
                const int32_t fj = list[j];
                if (named[fj] == 0) {
                    named[fj] = 1;
                    namedList[namedCount++] = fj;
                }
            }
        }
        rewritten = scratchCells<JoinRow>(genArena, namedCount);
        replaced = named;
        for (int32_t ni = 0; ni < namedCount; ++ni) {
            const int32_t f = namedList[ni];
            const SharedFact& fact = store.fact(f);
            named[f] = 0;
            if (fact.kind == SharedFact::kStated) continue;
            JoinRow row = fact.row;
            canonicalRow(row, rewrites, rewriteCount);
            row.source = f;
            if (fact.kind == SharedFact::kDisequality) {
                // The door leaves a negated equality as stated; one whose
                // sides the block's classes make one name contradicts them.
                assert(row.arity == 2 && "SharedFactIntake::run: a negated equality has two sides");
                if (row.arg[0] == row.arg[1]) markWanted(f);
                continue;
            }
            named[f] = 1;
            rewritten[rewrittenCount++] = row;
        }
        std::sort(rewritten, rewritten + rewrittenCount, JoinRowTable::rowLess);
    }

    // The rows the last intake did not read. The block keeps the keys of the
    // rows its last rule search read and the sorted class-rewrite snapshot;
    // while both are unchanged, a binding is new only when it holds a row that
    // search did not read or a fact the store took in since (D-869).
    PagedVector<int64_t>& seenKeys = lm.sharedIntakeRowKeys;
    const bool unseenOnly = rewritesUnchanged;
    if (!body.sharedIntakeRowsKept) store.wholeForNoRows.fetch_add(1, std::memory_order_relaxed);
    else if (!rewritesUnchanged) store.wholeForClasses.fetch_add(1, std::memory_order_relaxed);
    const int32_t seenCount = unseenOnly ? seenKeys.size() : 0;
    int64_t* prevKeys = unseenOnly && seenCount > 0 ? scratchCells<int64_t>(genArena, seenCount) : nullptr;
    if (prevKeys != nullptr) seenKeys.copyRunTo(0, seenCount, prevKeys);
    int64_t* rowKeys = scratchCells<int64_t>(genArena, ownCount);
    int32_t unseenCount = 0;
    for (int32_t r = 0; r < ownCount; ++r) {
        const IntEncodedExpr& s = body.intEncodedStatements[own[r].source];
        rowKeys[r] = packStatementKey(s.originalId, s.validityId);
        if (!unseenOnly) continue;
        if (prevKeys == nullptr || !std::binary_search(prevKeys, prevKeys + seenCount, rowKeys[r])) {
            ownFlags[r] |= kRowUnseen;
            ++unseenCount;
        }
    }
    std::sort(rowKeys, rowKeys + ownCount);
    const bool sameSeenKeys = unseenOnly && ownCount == seenCount
        && (ownCount == 0 || std::memcmp(prevKeys, rowKeys, static_cast<std::size_t>(ownCount) * sizeof(int64_t)) == 0);
    if (!sameSeenKeys) {
        seenKeys.clear();
        if (ownCount > 0) seenKeys.appendRun(rowKeys, ownCount);
    }
    if (!rewritesUnchanged) {
        lm.sharedIntakeRewrites.clear();
        if (rewriteCount > 0) lm.sharedIntakeRewrites.appendRun(packedRewrites, rewriteCount);
        lm.sharedIntakeRewritesValid = true;
        lm.sharedIntakeRewritesRawDirty = true;
    }
    body.sharedIntakeRowsKept = true;

    JoinRowTable ownTable;
    ownTable.rows = own;
    ownTable.rowCount = ownCount;
    ownTable.reflexiveNameId = sharedEqId;
    JoinRowTable factTable;
    factTable.rows = store.sortedRows();
    factTable.rowCount = store.sortedCount();
    factTable.base = ownCount;
    factTable.orders = store.orders();
    factTable.orderCount = store.orderCount();
    factTable.predSlices = store.predSlices().slots != nullptr ? &store.predSlices() : nullptr;
    factTable.arg0Index = store.arg0Index().slots != nullptr ? &store.arg0Index() : nullptr;
    JoinRowTable rewrittenTable;
    rewrittenTable.rows = rewritten;
    rewrittenTable.rowCount = rewrittenCount;
    rewrittenTable.base = ownCount + factTable.rowCount;
    ownTable.next = &factTable;
    if (rewrittenCount > 0) factTable.next = &rewrittenTable;

    // 3. The facts that negate a known statement of the block.
    RT_NOTE_ITERATIONS_HERE(ownCount + rewrittenCount);
    uint8_t* probedOrig = scratchCells<uint8_t>(genArena, blockNameCap);
    std::memset(probedOrig, 0, static_cast<std::size_t>(blockNameCap));
    for (int32_t i = 0; i < statementCount; ++i) {
        if (knownFlag[i] == uint8_t{1}) continue;
        const IntEncodedExpr& s = body.intEncodedStatements[i];
        assert(s.originalId > 0 && s.originalId < blockNameCap
            && "SharedFactIntake::run: originalId out of range");
        if (probedOrig[s.originalId] != 0) continue;
        if (knownFlag[i] == uint8_t{0}
            && body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr)
            continue;
        probedOrig[s.originalId] = 1;
        const int32_t oppNeg = s.negation != 0 ? 0 : 1;
        const bool nonFlatPossible =
            oppNeg != 0 ? store.hasNonFlatNegatedFacts() : store.hasNonFlatPositiveFacts();
        NameId sp = 0;
        bool flatOppPossible = false;
        if (s.arity > 0) {
            sp = sharedName(s.nameId);
            flatOppPossible = sp > 0 && store.hasFactPredNeg(sp, oppNeg);
            if (!nonFlatPossible && !flatOppPossible) continue;
        }
        bool needTextProbe = true;
        if (!nonFlatPossible && s.arity > 0) {
            needTextProbe = flatOppPossible;
            for (int32_t k = 0; k < s.arity && needTextProbe; ++k)
                needTextProbe = sharedName(s.argId[k]) > 0;
        }
        if (needTextProbe) {
            const StrSpan text = names.decodeView(s.originalId);
            if (text.len > 0) {
                const int32_t direct = lookupComplementText(text, genArena,
                    [&](StrSpan negatedText) { return store.factOfText(negatedText); });
                if (direct >= 0) markWanted(direct);
            }
        }
        if (rewrittenCount > 0 && s.arity > 0 && flatOppPossible) {
            JoinRow probe;
            probe.nameId = sp;
            probe.negation = oppNeg;
            probe.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) probe.arg[k] = sharedName(s.argFullId[k]);
            canonicalRow(probe, rewrites, rewriteCount);
            markRowsLike(rewrittenTable, probe, probe.arity, nullptr, -1);
        }
    }
    // Two facts that negate each other once the block's classes rewrite one
    // of them: the block held both, one as a row of its own.
    for (int32_t r = 0; r < rewrittenCount; ++r) {
        JoinRow probe = rewritten[r];
        probe.negation = probe.negation != 0 ? 0 : 1;
        markRowsLike(factTable, probe, probe.arity, replaced, rewritten[r].source);
        markRowsLike(rewrittenTable, probe, probe.arity, nullptr, rewritten[r].source);
    }
    // 3b. In a primed incubator contradiction block, deliver opposite-polarity
    // store facts differing at a single non-store argument slot so equality
    // contraposition can derive `!(=[x, c])`.
    if (parameters.incubator_mode && body.primedForContradiction) {
        const auto isStoreArg = [&](NameId sharedId) {
            int32_t count = 0;
            return sharedId > 0 && store.factsNaming(sharedId, count) != nullptr;
        };
        const bool anyFrozen = !body.frozenOrBranches.empty();
        NameId emptyBinding[ExecutionParameters::MAX_KEY_SLOTS] = {};
        for (int32_t i = 0; i < statementCount; ++i) {
            if (knownFlag[i] == uint8_t{1}) continue;
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.isAnchor != 0 || s.arity <= 0 || (equalityId != 0 && s.nameId == equalityId))
                continue;
            if (body.phase3IgnoresScope(s.validityId)) continue;
            if (anyFrozen && isScopeFrozenInBlock(body, s.validityId)) continue;
            if (knownFlag[i] == uint8_t{0}
                && body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr)
                continue;
            const NameId sharedPred = sharedName(s.nameId);
            const int32_t oppNeg = s.negation != 0 ? 0 : 1;
            if (sharedPred <= 0 || !store.hasFactPredNeg(sharedPred, oppNeg)) continue;

            JoinRow canon;
            canon.nameId = sharedPred;
            canon.negation = s.negation;
            canon.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) canon.arg[k] = sharedName(s.argFullId[k]);
            if (rewriteCount > 0 && s.validityId == NameMap::MAIN_ID)
                canonicalRow(canon, rewrites, rewriteCount);

            int32_t diffPos = -1;
            int32_t nonStoreCount = 0;
            for (int32_t k = 0; k < s.arity; ++k) {
                if (!isStoreArg(canon.arg[k])) {
                    diffPos = k;
                    ++nonStoreCount;
                    if (nonStoreCount > 1) break;
                }
            }
            if (nonStoreCount != 1) continue;

            JoinAtom atom{};
            atom.nameId = sharedPred;
            atom.negation = oppNeg;
            atom.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) {
                if (k == diffPos) {
                    atom.variable[k] = 0;
                } else {
                    atom.variable[k] = -1;
                    atom.fixedId[k] = canon.arg[k];
                }
            }
            const StrSpan localArgSpan = decodeSharedOrBlockName(canon.arg[diffPos], sharedNames, names);

            const auto scanCandidates = [&](const JoinRowTable& table, bool skipReplaced) {
                const JoinCandidates cand = table.bestCandidates(atom, emptyBinding);
                for (int32_t idx = cand.first; idx < cand.last; ++idx) {
                    const JoinRow& factRow = table.rows[cand.row(idx)];
                    const int32_t factIndex = factRow.source;
                    if (wanted[factIndex] != 0) continue;
                    if (store.fact(factIndex).kind != SharedFact::kPlain) continue;
                    if (skipReplaced && replaced != nullptr && replaced[factIndex] != 0) continue;
                    bool prefixMatch = true;
                    for (int32_t k = 0; k < s.arity; ++k) {
                        if (k != diffPos && factRow.arg[k] != canon.arg[k]) {
                            prefixMatch = false;
                            break;
                        }
                    }
                    if (!prefixMatch) continue;
                    const StrSpan storeArgSpan = decodeSharedOrBlockName(factRow.arg[diffPos], sharedNames, names);
                    if (equalSpans(localArgSpan, storeArgSpan)) continue;
                    const StrSpan posArgSpan = s.negation == 0 ? localArgSpan : storeArgSpan;
                    const StrSpan negArgSpan = s.negation == 0 ? storeArgSpan : localArgSpan;
                    const ArenaOffset ineqMark = genArena.cursor();
                    const StrSpan inequalityText = formatNegatedEqualityScratch(genArena, posArgSpan, negArgSpan);
                    const NameId ineqId = names.lookup(inequalityText);
                    genArena.popTo(ineqMark);
                    if (ineqId != 0
                        && gl::StatementKnowledge::ancestorKnown(body, ineqId, s.validityId, true)) {
                        continue;
                    }
                    markWanted(factIndex);
                }
            };
            scanCandidates(factTable, true);
            if (rewrittenCount > 0) scanCandidates(rewrittenTable, false);
        }
    }

    // 4. The facts that are goals of the block.
    for (int32_t g = 1; g <= body.intToBeProved.count(); ++g) {
        const int32_t goal = store.factOfText(names.decodeView(body.intToBeProved.decodeKey(g).orig));
        if (goal >= 0) markWanted(goal);
    }
    // 4b. The facts that refute a leaf of an active on-demand OR source.
    for (int32_t sourceIndex = 1; sourceIndex <= body.orImplications.sources.count(); ++sourceIndex) {
        OrImplicationSource source{};
        if (!isLiveActiveOrSource(body, sourceIndex, source)) continue;
        for (int32_t leafOffset = 0; leafOffset < source.leafCount; ++leafOffset) {
            const StrSpan comp = names.decodeView(
                body.orImplications.leaves[source.leafStart + leafOffset].complementId);
            const int32_t direct = lookupOrComplementFact(store, comp, genArena);
            if (direct >= 0) markWanted(direct);
            if (rewriteCount == 0) continue;

            int32_t neg = 0;
            int32_t argCount = 0;
            StrSpan pred;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            if (!SharedFactStore::flatAtom(comp, neg, pred, args, argCount)) continue;
            const int32_t shPred = sharedNames.lookup(pred);
            if (shPred == 0) continue;

            JoinRow probe;
            probe.nameId = static_cast<NameId>(shPred);
            probe.negation = neg;
            probe.arity = argCount;
            for (int32_t a = 0; a < argCount; ++a) {
                const int32_t shArg = sharedNames.lookup(args[a]);
                if (shArg != 0) {
                    probe.arg[a] = static_cast<NameId>(shArg);
                } else {
                    const NameId loc = names.lookup(args[a]);
                    probe.arg[a] = loc != 0 ? -loc : SharedFactStore::kNoName;
                }
            }
            canonicalRow(probe, rewrites, rewriteCount);

            markRowsLike(factTable, probe, probe.arity, replaced, -1);
            if (rewrittenCount > 0) {
                markRowsLike(rewrittenTable, probe, probe.arity, nullptr, -1);
            }
            if (neg == 1 && pred.len == 1 && pred.ptr[0] == '=' && argCount == 2) {
                const ArenaOffset altMark = genArena.cursor();
                NameId* alts[2] = {
                    scratchCells<NameId>(genArena, 1 + rewriteCount),
                    scratchCells<NameId>(genArena, 1 + rewriteCount)
                };
                int32_t altCount[2] = { 1, 1 };
                alts[0][0] = probe.arg[0];
                alts[1][0] = probe.arg[1];
                for (int32_t ri = 0; ri < rewriteCount; ++ri) {
                    for (int32_t side = 0; side < 2; ++side) {
                        if (rewrites[ri].representative == probe.arg[side]) {
                            alts[side][altCount[side]++] = rewrites[ri].member;
                        }
                    }
                }
                JoinRow eqProbe;
                eqProbe.nameId = probe.nameId;
                eqProbe.negation = 1;
                eqProbe.arity = 2;
                const auto markEqPair = [&](NameId a0, NameId a1) {
                    eqProbe.arg[0] = a0;
                    eqProbe.arg[1] = a1;
                    markRowsLike(factTable, eqProbe, 2, nullptr, -1);
                };
                for (int32_t li = 0; li < altCount[0]; ++li) {
                    const NameId la = alts[0][li];
                    if (la <= 0) continue;
                    for (int32_t ri = 0; ri < altCount[1]; ++ri) {
                        const NameId ra = alts[1][ri];
                        if (ra <= 0) continue;
                        markEqPair(la, ra);
                        if (la != ra) markEqPair(ra, la);
                    }
                }
                genArena.popTo(altMark);
            }
        }
    }

    // 5. The facts of every complete binding of a rule the block reads.
    const JoinRuleStore& ownRules = body.joinRules;
    // O(1) epoch check replacing the O(N) hash scan over ownRules.rules: an
    // older rule is joined on unseen rows only while no older rule changed its
    // `(alive, local)` state (`JoinRuleStore::existingStateChangeEpoch`).
    const int32_t ownRulesBefore = body.sharedOwnRulesSeen;
    const int32_t ownRuleCount = ownRules.rules.size();
    const uint64_t ownRulesEpoch = ownRules.existingStateChangeEpoch;
    const bool olderOwnRulesOnUnseen = unseenOnly && ownRuleCount >= ownRulesBefore
        && ownRulesEpoch == body.sharedOwnRulesHash;
    body.sharedOwnRulesSeen = ownRuleCount;
    body.sharedOwnRulesHash = ownRulesEpoch;
    if (unseenOnly) store.unseenRowIntakes.fetch_add(1, std::memory_order_relaxed);
    const bool ownOnUnseen = olderOwnRulesOnUnseen;

    const Memory* const storeBlock = resolveActiveStoreBlock(body);
    const bool hasActiveStore = storeBlock != nullptr && storeBlock->joinRules.rules.size() > 0;
    const bool olderStoreRulesOnUnseen = unseenOnly && !storeRulesReset && storeRuleCount >= rulesBefore;

    const bool anySeed = localRowCount > 0 || rewrittenCount > 0;
    const bool mayHaveNewSeed = unseenCount > 0 || (unseenOnly && factTotal > factsBefore);
    const bool needOwnRules = ownRuleCount > 0
        && !(ownOnUnseen && ownRuleCount == ownRulesBefore && !mayHaveNewSeed);
    const bool needStoreRules = hasActiveStore && anySeed
        && !(olderStoreRulesOnUnseen && storeRuleCount == rulesBefore && !mayHaveNewSeed);

    int64_t rulesRead = 0;
    {
        RT_SCOPE_HERE("INTAKE_RULES");
        if (needOwnRules || needStoreRules) {
            JoinBlockRows ownRows;
            ownRows.rows = own;
            ownRows.count = ownCount;
            ownRows.flags = ownFlags;
            bool ownOrdersBuilt = false;
            bool rwOrdersBuilt = false;
            const auto ensureOwnOrders = [&]() {
                if (ownOrdersBuilt) return;
                ownOrdersBuilt = true;
                JoinFiring::prepareOrders(ownRows, genArena);
                ownTable.orders = ownRows.orders;
                ownTable.orderCount = ownRows.orderCount;
                ownTable.orderSkipRange = JoinFiring::kJoinOrderSkipRange;
            };
            const auto ensureRewrittenOrders = [&]() {
                if (rwOrdersBuilt || rewrittenCount == 0) return;
                rwOrdersBuilt = true;
                JoinBlockRows rwRows{ rewritten, rewrittenCount, nullptr };
                JoinFiring::prepareOrders(rwRows, genArena);
                rewrittenTable.orders = rwRows.orders;
                rewrittenTable.orderCount = rwRows.orderCount;
                rewrittenTable.orderSkipRange = JoinFiring::kJoinOrderSkipRange;
            };

            int32_t seedCount = 0;
            const JoinRow* seeds = JoinFiring::seedRows(ownRows, JoinFiring::kRowLocal, genArena, seedCount);
            assert(seedCount == localRowCount
                && "SharedFactIntake::run: localRowCount does not match seedTable rowCount");
            JoinRowTable seedTable;
            seedTable.rows = seeds;
            seedTable.rowCount = seedCount;

            // Separate Step-5 join masks keeping `replaced` unchanged for Step 6:
            // skip store rows already held as own rows, and skip rewritten rows already
            // covered by a local own row (`seedTable`).
            uint8_t* skipFact = scratchCells<uint8_t>(genArena, factTotal);
            if (replaced != nullptr) {
                std::memcpy(skipFact, replaced, static_cast<std::size_t>(factTotal));
            } else {
                std::memset(skipFact, 0, static_cast<std::size_t>(factTotal));
            }
            {
                int32_t factCursor = 0;
                NameId skipPrevPred = 0;
                int32_t skipPrevNeg = -1;
                bool skipPredPresent = false;
                for (int32_t r = 0; r < ownCount && factCursor < factTable.rowCount; ++r) {
                    const JoinRow& ownRow = own[r];
                    if (ownRow.nameId <= 0) continue;
                    if (ownRow.nameId != skipPrevPred || ownRow.negation != skipPrevNeg) {
                        skipPrevPred = ownRow.nameId;
                        skipPrevNeg = ownRow.negation;
                        skipPredPresent = store.hasFactPredNeg(skipPrevPred, skipPrevNeg);
                    }
                    if (!skipPredPresent) continue;
                    bool allSharedArgs = true;
                    for (int32_t a = 0; a < ownRow.arity; ++a) {
                        if (ownRow.arg[a] <= 0) { allSharedArgs = false; break; }
                    }
                    if (!allSharedArgs) continue;
                    if (JoinRowTable::comparePrefix(factTable.rows[factCursor], ownRow, ownRow.arity) < 0) {
                        const JoinRow* const end = factTable.rows + factTable.rowCount;
                        const JoinRow* const it = std::lower_bound(
                            factTable.rows + factCursor, end, ownRow,
                            [](const JoinRow& row, const JoinRow& key) {
                                return JoinRowTable::comparePrefix(row, key, key.arity) < 0;
                            });
                        factCursor = static_cast<int32_t>(it - factTable.rows);
                    }
                    while (factCursor < factTable.rowCount
                        && JoinRowTable::sameContent(factTable.rows[factCursor], ownRow)) {
                        skipFact[factTable.rows[factCursor].source] = 1;
                        ++factCursor;
                    }
                }
            }
            uint8_t* skipRewritten = nullptr;
            if (rewrittenCount > 0) {
                skipRewritten = scratchCells<uint8_t>(genArena, rewrittenCount);
                for (int32_t r = 0; r < rewrittenCount; ++r) {
                    skipRewritten[r] = seedTable.holds(rewritten[r]) ? uint8_t{1} : uint8_t{0};
                }
            }

            // The rows the last intake did not read, as a seed table of their own.
            int32_t unseenSeedCount = 0;
            const JoinRow* unseenSeeds = unseenOnly
                ? JoinFiring::seedRows(ownRows, kRowUnseen, genArena, unseenSeedCount) : nullptr;
            assert(unseenSeedCount == unseenCount
                && "SharedFactIntake::run: the unseen rows and their seed table differ");
            JoinRowTable unseenTable;
            unseenTable.rows = unseenSeeds;
            unseenTable.rowCount = unseenSeedCount;
            // The facts the store took in since the last intake, as seed rows in
            // `JoinRowTable::rowLess` order; a seed row's `source` is its index in the chain.
            int32_t newFactSeedCount = 0;
            JoinRow* newFactSeeds = nullptr;
            if (unseenOnly && factTotal > factsBefore) {
                const int32_t newFactCount = factTotal - factsBefore;
                newFactSeeds = scratchCells<JoinRow>(genArena, newFactCount);
                const JoinRow* const end = factTable.rows + factTable.rowCount;
                for (int32_t f = factsBefore; f < factTotal; ++f) {
                    if (skipFact[f] != 0) continue;
                    const SharedFact& fact = store.fact(f);
                    if (fact.row.nameId == 0) continue;
                    const JoinRow* it = std::lower_bound(
                        factTable.rows, end, fact.row, JoinRowTable::rowLess);
                    assert(it < end && it->source == f
                        && "SharedFactIntake::run: flat newer fact missing from sorted fact rows");
                    newFactSeeds[newFactSeedCount] = *it;
                    newFactSeeds[newFactSeedCount].source =
                        factTable.base + static_cast<int32_t>(it - factTable.rows);
                    ++newFactSeedCount;
                }
                if (rewrittenCount > 0) {
                    for (int32_t r = 0; r < rewrittenCount; ++r) {
                        if (rewritten[r].source < factsBefore || skipRewritten[r] != 0) continue;
                        assert(newFactSeedCount < newFactCount
                            && "SharedFactIntake::run: more newer rows than newer facts");
                        newFactSeeds[newFactSeedCount] = rewritten[r];
                        newFactSeeds[newFactSeedCount].source = rewrittenTable.base + r;
                        ++newFactSeedCount;
                    }
                }
                if (newFactSeedCount > 1) {
                    std::sort(newFactSeeds, newFactSeeds + newFactSeedCount, JoinRowTable::rowLess);
                }
            }
            JoinRowTable newFactTable;
            newFactTable.rows = newFactSeeds;
            newFactTable.rowCount = newFactSeedCount;
            const bool anyNewSeed = unseenSeedCount > 0 || newFactSeedCount > 0;

            IntakeJoin join;
            join.ownFlags = ownFlags;
            join.ownCount = ownCount;
            join.factRows = factTable.rows;
            join.factCount = factTable.rowCount;
            join.rewrittenRows = rewritten;
            join.skipFact = skipFact;
            join.skipRewritten = skipRewritten;
            join.wanted = wanted;
            join.wantedList = wantedList;
            join.wantedCount = &wantedCount;
            join.newFactFrom = factsBefore;

            const JoinPredSliceTable* const factPredSlices = factTable.predSlices;
            const int32_t factSliceCount = factPredSlices != nullptr ? factPredSlices->sliceCount : 0;
            const int32_t* const factSliceIds = store.factSliceIds();
            assert((factSliceCount == 0 || factSliceIds != nullptr)
                && "SharedFactIntake::run: non-empty slice table requires factSliceIds");
            int32_t* const sliceUnwanted = factSliceCount > 0
                ? scratchCells<int32_t>(genArena, factSliceCount) : nullptr;
            for (int32_t s = 0; s < factSliceCount; ++s) sliceUnwanted[s] = store.sliceRowCount(s);
            if (factSliceCount > 0) {
                for (int32_t f = 0; f < factTotal; ++f) {
                    if (wanted[f] != 0 || skipFact[f] != 0) {
                        const int32_t sid = factSliceIds[f];
                        if (sid >= 0) {
                            assert(sliceUnwanted[sid] > 0
                                && "SharedFactIntake::run: sliceUnwanted underflow at init");
                            --sliceUnwanted[sid];
                        }
                    }
                }
            }
            join.factSliceIds = factSliceIds;
            join.sliceUnwanted = sliceUnwanted;
            join.allowSlicePrune = (rewrittenCount == 0 && factPredSlices != nullptr);

            const auto unbind = [&](NameId* binding, const int32_t* bound, int32_t boundCount) {
                for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
            };

            // Join one rule. `unseeded`: a local rule, whose bindings need no seed
            // row. `onUnseen`: a rule the last intake read under unchanged classes;
            // only its bindings with an unseen row or a newer fact are searched.
            const auto joinRule = [&](const JoinAtom* premises, int32_t premiseCount, bool unseeded, bool onUnseen) {
                for (int32_t p = 0; p < premiseCount; ++p) {
                    const JoinPredSliceSlot* sl = factPredSlices != nullptr
                        ? factPredSlices->find(premises[p].nameId, premises[p].negation, premises[p].arity)
                        : nullptr;
                    join.premiseSliceId[p] = sl != nullptr ? sl->sliceId : -1;
                }
                if (rewrittenCount == 0 && factPredSlices != nullptr) {
                    bool anyUnwanted = false;
                    for (int32_t p = 0; p < premiseCount; ++p) {
                        const int32_t sid = join.premiseSliceId[p];
                        if (sid >= 0 && sliceUnwanted[sid] > 0) {
                            anyUnwanted = true;
                            break;
                        }
                    }
                    if (!anyUnwanted) return;
                }
                ensureOwnOrders();
                if (rewrittenCount > 0) ensureRewrittenOrders();
                NameId binding[ExecutionParameters::MAX_KEY_SLOTS];
                std::memset(binding, 0, sizeof(binding));
                bool matched[FiringPremises::kMaxPremises] = {};
                int32_t rowOf[FiringPremises::kMaxPremises];
                join.matched = matched;
                join.premiseCount = premiseCount;
                join.seedFlag = onUnseen ? kRowUnseen : JoinFiring::kRowLocal;
                join.onUnseen = onUnseen;
                join.needLocal = onUnseen && !unseeded;
                if (unseeded && !onUnseen) {
                    join.seedPremise = -1;
                    join.hasLocal[0] = false;
                    join.hasUnwantedFact[0] = false;
                    joinDescend(ownTable, premises, premiseCount, 0, matched, binding, rowOf, join);
                    join.matched = nullptr;
                    return;
                }
                // One pass per premise and seed set: the block's local rows (a seed
                // row's `source` is its index among the own rows), then the
                // rewritten rows (their index in the chain); on unseen rows, those.
                const auto seedFrom = [&](int32_t p, const JoinRowTable& table, bool ownSeeds) {
                    const std::pair<int32_t, int32_t> range = table.candidates(premises[p], binding);
                    for (int32_t r = range.first; r < range.second; ++r) {
                        const int32_t chainRow = ownSeeds ? table.rows[r].source : table.base + r;
                        if (!ownSeeds && skipRewritten != nullptr && skipRewritten[r] != 0) continue;
                        bool seedLocal = false;
                        bool seedUnwanted = false;
                        if (chainRow < ownCount) {
                            seedLocal = (ownFlags[chainRow] & JoinFiring::kRowLocal) != 0;
                        } else if (chainRow < ownCount + factTable.rowCount) {
                            const int32_t f = factTable.rows[chainRow - ownCount].source;
                            seedUnwanted = (wanted[f] == 0);
                        } else {
                            seedLocal = true;
                            const int32_t f = rewrittenTable.rows[chainRow - ownCount - factTable.rowCount].source;
                            seedUnwanted = (wanted[f] == 0);
                        }
                        if (premiseCount == 1 && ((join.needLocal && !seedLocal) || !seedUnwanted)) continue;
                        int32_t bound[ExecutionParameters::MAX_ARITY];
                        int32_t boundCount = 0;
                        if (!joinBindAtom(premises[p], table.rows[r], binding, bound, boundCount)) continue;
                        matched[p] = true;
                        rowOf[p] = chainRow;
                        join.hasLocal[1] = seedLocal;
                        join.hasUnwantedFact[1] = seedUnwanted;
                        joinDescend(ownTable, premises, premiseCount, 1, matched, binding, rowOf, join);
                        matched[p] = false;
                        unbind(binding, bound, boundCount);
                    }
                };
                for (int32_t p = 0; p < premiseCount; ++p) {
                    join.seedPremise = p;
                    if (onUnseen) {
                        seedFrom(p, unseenTable, true);
                        if (newFactSeedCount > 0) {
                            join.seedOnNewFacts = true;
                            seedFrom(p, newFactTable, true);
                            join.seedOnNewFacts = false;
                        }
                        continue;
                    }
                    seedFrom(p, seedTable, true);
                    if (rewrittenCount > 0) seedFrom(p, rewrittenTable, false);
                }
                join.matched = nullptr;
            };

            const auto forEachDistinctPredNeg = [](const JoinRow* rows, int32_t count, auto&& fn) {
                NameId prevPred = 0;
                int32_t prevNeg = -1;
                for (int32_t i = 0; i < count; ++i) {
                    const NameId pred = rows[i].nameId;
                    const int32_t neg = rows[i].negation;
                    if (pred == prevPred && neg == prevNeg) continue;
                    prevPred = pred;
                    prevNeg = neg;
                    fn(pred, neg);
                }
            };
            struct CandRuleSet {
                uint8_t* marks = nullptr;
                int32_t* list = nullptr;
                int32_t count = 0;
                uint8_t pushMode = 0; // 0: prev==0, 1: newly bit 2, 2: newly both 1|2
                void init(ScratchArena& arena, int32_t n, uint8_t mode) {
                    marks = scratchCells<uint8_t>(arena, n);
                    std::memset(marks, 0, static_cast<std::size_t>(n));
                    list = scratchCells<int32_t>(arena, n);
                    count = 0;
                    pushMode = mode;
                }
                void add(int32_t ri, uint8_t addBits) {
                    const uint8_t prev = marks[ri];
                    const uint8_t next = static_cast<uint8_t>(prev | addBits);
                    if (next == prev) return;
                    marks[ri] = next;
                    const bool push = (pushMode == 0) ? (prev == 0)
                        : (pushMode == 1) ? ((prev & 2u) == 0 && (next & 2u) != 0)
                        : ((prev & 3u) != 3u && (next & 3u) == 3u);
                    if (push) list[count++] = ri;
                }
            };
            const auto markSeedSets = [&](CandRuleSet& cr, bool unseenPhase, auto&& emitForPredNeg) {
                const auto markRows = [&](const JoinRow* rows, int32_t n, uint8_t bit) {
                    forEachDistinctPredNeg(rows, n, [&](NameId pred, int32_t neg) {
                        emitForPredNeg(cr, pred, neg, bit);
                    });
                };
                if (anySeed) {
                    markRows(seeds, seedCount, uint8_t{1});
                    markRows(rewritten, rewrittenCount, uint8_t{1});
                }
                if (unseenPhase && anyNewSeed) {
                    markRows(unseenSeeds, unseenSeedCount, uint8_t{2});
                    markRows(newFactSeeds, newFactSeedCount, uint8_t{2});
                }
            };
            JoinAtom premises[FiringPremises::kMaxPremises];
            if (needOwnRules && !(ownOnUnseen && ownRuleCount == ownRulesBefore && !anyNewSeed)) {
                OwnJoinRuleIndex& ownIdx = lm.ownJoinRuleIndex;
                ownIdx.sync(ownRules);
                CandRuleSet ownCands;
                ownCands.init(genArena, ownRuleCount,
                    (ownOnUnseen && ownRuleCount == ownRulesBefore) ? uint8_t{1} : uint8_t{0});
                markSeedSets(ownCands, ownOnUnseen, [&](CandRuleSet& cr, NameId pred, int32_t neg, uint8_t bit) {
                    const NameId blockPred = pred < 0 ? -pred : names.lookup(sharedNames.view(pred));
                    if (blockPred == 0) return;
                    ownIdx.forEachRule(OwnJoinRuleIndex::packPredNeg(blockPred, neg),
                        [&](int32_t ri) { cr.add(ri, bit); });
                });
                if (ownOnUnseen) {
                    for (int32_t ri = ownRulesBefore; ri < ownRuleCount; ++ri) {
                        if ((ownRules.rules[ri].pools & (JoinRuleStore::kPoolLocal | JoinRuleStore::kPoolNewLocal)) != 0) {
                            ownCands.add(ri, uint8_t{4});
                        }
                    }
                } else {
                    const PagedVector<int32_t>& localRules = ownIdx.localRules();
                    for (int32_t li = 0; li < localRules.size(); ++li) {
                        ownCands.add(localRules[li], uint8_t{4});
                    }
                }
                std::sort(ownCands.list, ownCands.list + ownCands.count);
                for (int32_t ci = 0; ci < ownCands.count; ++ci) {
                    const int32_t i = ownCands.list[ci];
                    const JoinRuleRecord record = ownRules.rules[i];
                    if (!ownRules.alive(record)) continue;
                    assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
                        && "SharedFactIntake::run: premise count outside the firing bounds");
                    const bool local = ownRules.inPool(record, JoinRuleStore::kPoolLocal)
                        || ownRules.inPool(record, JoinRuleStore::kPoolNewLocal);
                    if (!local && record.premiseCount == 1 && rewrittenCount == 0) continue;
                    const bool onUnseen = ownOnUnseen && i < ownRulesBefore;
                    const uint8_t bits = ownCands.marks[i];
                    if (onUnseen && (bits & uint8_t{2}) == 0) continue;
                    if (!local && (bits & uint8_t{1}) == 0) continue;
                    ownRules.copyPremises(record, premises);
                    bool anyInFacts = false;
                    bool possible = true;
                    for (int32_t p = 0; p < record.premiseCount; ++p) {
                        JoinAtom& atom = premises[p];
                        atom.nameId = sharedName(atom.nameId);
                        if (atom.nameId > 0 && store.hasFactPredNeg(atom.nameId, atom.negation)) {
                            anyInFacts = true;
                        } else if (!(sharedEqId != 0 && atom.nameId == sharedEqId && atom.negation == 0 && atom.arity == 2)
                                   && !ownHasPredNeg(atom.nameId, atom.negation)) {
                            possible = false;
                            break;
                        }
                        if (!translateAtomFixedArgs(atom, sharedName)) {
                            possible = false;
                            break;
                        }
                    }
                    if (!anyInFacts || !possible) continue;
                    ++rulesRead;
                    joinRule(premises, record.premiseCount, local, onUnseen);
                }
            }
            if (needStoreRules && !(olderStoreRulesOnUnseen && storeRuleCount == rulesBefore && !anyNewSeed)) {
                const JoinRuleStore& storeRules = storeBlock->joinRules;
                const NameMap& storeNames = storeBlock->nameMap;
                const SharedStoreRuleIndex* storeIdx = resolveStoreRuleIndex(store, *storeBlock);
                if (storeIdx->rulesCount > 0) {
                    CandRuleSet storeCands;
                    storeCands.init(genArena, storeIdx->rulesCount,
                        (olderStoreRulesOnUnseen && storeRuleCount == rulesBefore) ? uint8_t{2} : uint8_t{0});
                    bool hasNegAll = false;
                    bool hasNegNew = false;
                    markSeedSets(storeCands, olderStoreRulesOnUnseen,
                        [&](CandRuleSet& cr, NameId pred, int32_t neg, uint8_t bit) {
                            if (pred < 0) {
                                if (bit == uint8_t{1}) hasNegAll = true;
                                else hasNegNew = true;
                                return;
                            }
                            const int32_t* postings = nullptr;
                            int32_t postingCount = 0;
                            storeIdx->postingsFor(pred, neg, postings, postingCount);
                            for (int32_t pi = 0; pi < postingCount; ++pi) cr.add(postings[pi], bit);
                        });
                    if (storeIdx->unsharedPredRulesCount > 0 && (hasNegAll || hasNegNew)) {
                        const auto collectNegPreds = [&](const JoinRow* rows, int32_t count,
                                                         int64_t*& out, int32_t& outCount) {
                            int32_t negEnd = 0;
                            while (negEnd < count && rows[negEnd].nameId < 0) ++negEnd;
                            out = scratchCells<int64_t>(genArena, negEnd);
                            outCount = collectUniquePredNegKeys(rows, negEnd, out);
                        };
                        int64_t* allNegPreds = nullptr;
                        int32_t allNegCount = 0;
                        int64_t* newNegPreds = nullptr;
                        int32_t newNegCount = 0;
                        if (hasNegAll) collectNegPreds(seeds, seedCount, allNegPreds, allNegCount);
                        if (hasNegNew) collectNegPreds(unseenSeeds, unseenSeedCount, newNegPreds, newNegCount);

                        for (int32_t ui = 0; ui < storeIdx->unsharedPredRulesCount; ++ui) {
                            const int32_t ri = storeIdx->unsharedPredRules[ui];
                            const PretranslatedStoreRule& r = storeIdx->rules[ri];
                            const JoinRuleRecord& rec = storeRules.rules[r.originalIndex];
                            uint8_t addBits = 0;
                            for (int32_t p = 0; p < r.premiseCount; ++p) {
                                if (storeIdx->atoms[r.firstAtom + p].nameId != 0) continue;
                                const JoinAtom& origAtom = storeRules.atoms[rec.firstAtom + p];
                                const NameId ownPred = names.lookup(storeNames.decodeView(origAtom.nameId));
                                if (ownPred == 0) continue;
                                const int64_t key = packPredNegKey(-ownPred, origAtom.negation);
                                if (allNegCount > 0 && std::binary_search(allNegPreds, allNegPreds + allNegCount, key)) {
                                    addBits |= 1u;
                                }
                                if (newNegCount > 0 && std::binary_search(newNegPreds, newNegPreds + newNegCount, key)) {
                                    addBits |= 2u;
                                }
                            }
                            if (addBits != 0) storeCands.add(ri, addBits);
                        }
                    }
                    std::sort(storeCands.list, storeCands.list + storeCands.count);
                    const auto storeName = [&](NameId id) -> NameId {
                        const StrSpan text = storeNames.decodeView(id);
                        const int32_t shared = sharedNames.lookup(text);
                        if (shared != 0) return static_cast<NameId>(shared);
                        const NameId ownId = names.lookup(text);
                        return ownId != 0 ? -ownId : SharedFactStore::kNoName;
                    };
                    for (int32_t ci = 0; ci < storeCands.count; ++ci) {
                        const int32_t ri = storeCands.list[ci];
                        const PretranslatedStoreRule& r = storeIdx->rules[ri];
                        if (r.premiseCount == 1 && rewrittenCount == 0) continue;
                        const uint8_t bits = storeCands.marks[ri];
                        const bool onUnseen = olderStoreRulesOnUnseen && r.originalIndex < rulesBefore;
                        if (onUnseen ? ((bits & 3u) != 3u) : ((bits & 1u) == 0)) continue;

                        const JoinAtom* rulePremises = nullptr;
                        bool ok = true;
                        if (r.hasUnsharedPremise == 0) {
                            rulePremises = storeIdx->atoms + r.firstAtom;
                        } else {
                            const JoinRuleRecord& record = storeRules.rules[r.originalIndex];
                            assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
                                && "SharedFactIntake::run: premise count outside the firing bounds");
                            storeRules.copyPremises(record, premises);
                            for (int32_t p = 0; p < record.premiseCount; ++p) {
                                JoinAtom& atom = premises[p];
                                atom.nameId = storeName(atom.nameId);
                                if (atom.nameId == SharedFactStore::kNoName
                                    || !translateAtomFixedArgs(atom, storeName)) {
                                    ok = false;
                                    break;
                                }
                            }
                            rulePremises = premises;
                        }
                        if (!ok) continue;
                        uint64_t mask = r.nonFactPremiseMask;
                        for (int32_t p = 0; mask != 0; ++p, mask >>= 1) {
                            if ((mask & 1u) != 0
                                && !ownHasPredNeg(rulePremises[p].nameId, rulePremises[p].negation)) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) continue;
                        ++rulesRead;
                        joinRule(rulePremises, r.premiseCount, false, onUnseen);
                    }
                }
            }
        }
    }
    // Whether the block does not know a fact yet: not by its text at main, not
    // by its row among the block's rows, and for a fact read in canonical
    // form not by that form's row or text.
    const auto unknownToBlock = [&](int32_t f) -> bool {
        const SharedFact& fact = store.fact(f);
        if (knownStatementAtMain(body, sharedNames.view(fact.textId))) return false;
        if (fact.row.nameId != 0) {
            JoinRow row = fact.row;
            const bool canonicalForm = replaced != nullptr && replaced[f] != 0;
            if (canonicalForm) canonicalRow(row, rewrites, rewriteCount);
            if (ownTable.holds(row)) return false;
            if (canonicalForm) {
                const ArenaOffset textMark = genArena.cursor();
                const bool canonicalKnown = knownStatementAtMain(
                    body, rowText(row, sharedNames, names, genArena));
                genArena.popTo(textMark);
                if (canonicalKnown) return false;
            }
        }
        return true;
    };

    // 6. Deliver every marked fact the block does not know yet.
    RT_NOTE_ITERATIONS_HERE(rulesRead);
    RT_SCOPE_HERE("INTAKE_DELIVER");
    if (wantedCount > 1) std::sort(wantedList, wantedList + wantedCount);
    int32_t delivered = 0;
    for (int32_t wi = 0; wi < wantedCount; ++wi) {
        const int32_t f = wantedList[wi];
        assert(wanted[f] != 0 && "SharedFactIntake::run: wantedList entry missing from wanted mask");
        if (!unknownToBlock(f)) continue;
        const SharedFact& fact = store.fact(f);
        body.mailIn.ensureArena();
        mailLog.readBlobInto(fact.blobChunk, fact.blobStart, fact.blobLen, body.mailIn);
        ++delivered;
    }
    RT_NOTE_ITERATIONS_HERE(delivered);
    if (delivered > 0) store.intakes.fetch_add(delivered, std::memory_order_relaxed);
    if (fullReset) {
        lm.sharedNameCache.resetKeepingPages();
        lm.sharedNameCache.appendRun(sharedOfBlock, blockNameCap);
        lm.sharedNameCacheRawDirty = true;
    } else if (cacheDirty || clearedNeg) {
        if (prefixDirty) {
            const int32_t updateLen = cachedLen < blockNameCap ? cachedLen : blockNameCap;
            lm.sharedNameCache.writeRunAt(0, sharedOfBlock, updateLen);
        }
        if (blockNameCap > cachedLen) {
            lm.sharedNameCache.appendRun(sharedOfBlock + cachedLen, blockNameCap - cachedLen);
        }
        lm.sharedNameCacheRawDirty = true;
    }
    if (fullReset || cacheDirty || clearedNeg || internerAppendOnly) {
        lm.sharedNameCacheInternerCount = internerCount;
        lm.sharedNameCacheInternerEpoch = internerEpoch;
        lm.sharedNameCacheNameCount = nameCount;
        lm.sharedNameCacheNameEpoch = nameEpoch;
    }
    genArena.popTo(mark);
    return delivered;
}

} // namespace gl
