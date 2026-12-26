/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "shared_fact_store.hpp"

#include "../compiler/compiled_definition_registry.hpp"

#include <cstring>
#include <limits>
#include <type_traits>

namespace gl {

namespace {

/// @brief Allocate @p count zero-initialized elements of trivially-copyable @p T
///        from @p arena with 32-bit byte-size overflow checking.
/// @details Asserts non-negative element count and 32-bit byte-size bounds,
///          allocates aligned storage via `LbArena::alloc`, resolves it once,
///          and zero-fills the slice via `std::memset`. Returns `nullptr` for zero count.
/// @tparam T Trivially-copyable element type with `alignof(T) <= 16`.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param count Number of elements to allocate (`>= 0`).
/// @return Pointer to zeroed elements, or `nullptr` when `count == 0`.
template <typename T>
T* allocArenaArray(LbArena& arena, int32_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
        "allocArenaArray elements must be trivially copyable");
    static_assert(alignof(T) <= 16,
        "allocArenaArray alignment must fit LbArena::alloc");
    assert(count >= 0 && "allocArenaArray: negative element count");
    if (count == 0) return nullptr;
    const int64_t bytes64 = static_cast<int64_t>(count) * static_cast<int64_t>(sizeof(T));
    assert(bytes64 <= std::numeric_limits<int32_t>::max()
        && "allocArenaArray: allocation exceeds int32 bytes");
    const ArenaOffset off = arena.alloc(
        static_cast<int32_t>(bytes64), static_cast<int32_t>(alignof(T)));
    T* const ptr = reinterpret_cast<T*>(arena.resolve(off));
    std::memset(ptr, 0, static_cast<std::size_t>(bytes64));
    return ptr;
}

} // anonymous namespace

/// @brief The process's shared fact store.
///
/// @details
/// One store per process, like the mail string table: every batch runs in its
/// own process and resets the store before its grid is built. Touches the
/// static, LB, and run pools first so C++ reverse-order teardown destroys the
/// store while every pool is still alive.
///
/// @return The store.
SharedFactStore& sharedFactStore() {
    (void)staticMemory();
    (void)lbMemory();
    (void)runMemory();
    static SharedFactStore store;
    return store;
}

/// @brief Total pool blocks currently held by all read-side arenas.
/// @details Sums the live block counts across `factDataArena_`,
///          `sortedIndexArena_`, and every cached `SharedStoreRuleIndex::arena`
///          entry so tests and telemetry can verify complete release on `reset()`.
/// @return Sum of blocks held by `factDataArena_`, `sortedIndexArena_`,
///         and every cached `SharedStoreRuleIndex::arena` (0 after `reset()`).
int64_t SharedFactStore::readSideBlocksHeld() const {
    int64_t total = factDataArena_.blocksHeld() + sortedIndexArena_.blocksHeld();
    for (int32_t i = 0; i < storeRuleIndexCount_; ++i) {
        total += storeRuleIndexes_[i].arena.blocksHeld();
    }
    return total;
}

/// @brief Empty the store and switch it off.
///
/// @details
/// Called where a batch's mail log is cleared, before its grid is built.
/// Drops every fact, table and history line and the counters.
///
/// @return Nothing.
/// @invariant Single-threaded.
void SharedFactStore::reset() {
    active_ = false;
    facts_.clear();
    factOfTextId_.clear();
    factDataArena_.releaseAll();
    factDataDirty_ = DirtyState::Clean;

    sorted_ = nullptr;
    sortedCount_ = 0;
    predSliceSlots_ = nullptr;
    predSlices_ = JoinPredSliceTable{};
    arg0Slots_ = nullptr;
    arg0Index_ = JoinArgRangeTable{};
    factSliceId_ = nullptr;
    factSliceIdCount_ = 0;
    sliceRowCount_ = nullptr;
    sliceRowCountLen_ = 0;
    orderCount_ = 0;
    for (int32_t o = 0; o < kMaxOrderCount; ++o) {
        orderIndex_[o] = nullptr;
        orderArgSlots_[o] = nullptr;
        orders_[o] = JoinRowOrder{};
    }
    factsOfNameStart_ = nullptr;
    factsOfNameCap_ = 0;
    factsOfNameEntries_ = nullptr;
    factsOfNameEntriesCount_ = 0;
    factPredNegPresent_ = nullptr;
    factPredNegCount_ = 0;
    sortedIndexArena_.releaseAll();

    history_.clear();
    mailed_.clear();
    intakes.store(0, std::memory_order_relaxed);
    fullIntakes.store(0, std::memory_order_relaxed);
    newFactIntakes.store(0, std::memory_order_relaxed);
    unseenRowIntakes.store(0, std::memory_order_relaxed);
    wholeForNoRows.store(0, std::memory_order_relaxed);
    wholeForClasses.store(0, std::memory_order_relaxed);
    keptStatements = 0;
    hasNonFlatPos_ = false;
    hasNonFlatNeg_ = false;
    ++rebuildVersion_;
    for (int32_t i = 0; i < storeRuleIndexCount_; ++i) {
        storeRuleIndexes_[i].storeBlock = nullptr;
        storeRuleIndexes_[i].clear();
    }
    storeRuleIndexCount_ = 0;
}

/// @brief The fact with a given text.
///
/// @details
/// Looks the text up in the mail string table without minting and maps its id
/// to the fact. Reads only; safe from the parallel phases, where the table is
/// frozen.
///
/// @param text The statement text, with its `!` when negated.
/// @return The fact's index, or -1 when no fact has that text.
int32_t SharedFactStore::factOfText(const StrSpan& text) const {
    const int32_t textId = mailInterner().lookup(text);
    if (textId <= 0 || textId >= factOfTextId_.size()) return -1;
    return factOfTextId_[textId] - 1;
}

/// @brief The facts that name a given argument.
///
/// @param name  A name's id in the mail string table.
/// @param count Receives how many facts name it.
/// @return The fact indices in ascending order (nullptr when none); a fact
///         naming it twice is listed once.
const int32_t* SharedFactStore::factsNaming(NameId name, int32_t& count) const {
    count = 0;
    if (name <= 0 || name >= factsOfNameCap_) return nullptr;
    const int32_t begin = factsOfNameStart_[name];
    const int32_t end = factsOfNameStart_[name + 1];
    if (end <= begin) return nullptr;
    count = end - begin;
    return factsOfNameEntries_ + begin;
}

/// @brief Split a text into the parts of a flat atom.
///
/// @details
/// A flat atom is `(name[a1,...,an])` or `!(name[a1,...,an])` with one to
/// `MAX_ARITY` arguments, none of them empty and none holding a bracket, a
/// parenthesis or `!`. Every other text (a conjunction, a nested term) is no
/// flat atom. The spans point into @p text.
///
/// @param text     The statement text.
/// @param negation Receives 1 for a negated atom, else 0.
/// @param name     Receives the predicate name.
/// @param args     Receives the arguments (`MAX_ARITY` cells).
/// @param argCount Receives the argument count.
/// @return True when @p text is a flat atom; the outputs are then set,
///         otherwise undefined.
/// @invariant Pure.
bool SharedFactStore::flatAtom(const StrSpan& text, int32_t& negation, StrSpan& name,
                               StrSpan* args, int32_t& argCount) {
    StrSpan atom = text;
    negation = 0;
    if (atom.len > 0 && atom.ptr[0] == '!') {
        negation = 1;
        atom = StrSpan(atom.ptr + 1, atom.len - 1);
    }
    // The shortest flat atom is "(n[a])".
    if (atom.len < 6 || atom.ptr[0] != '(' || atom.ptr[atom.len - 1] != ')'
        || atom.ptr[atom.len - 2] != ']') return false;
    int32_t open = -1;
    for (int32_t i = 1; i < atom.len - 2; ++i) {
        const char c = atom.ptr[i];
        if (c == '[') { open = i; break; }
        if (c == '(' || c == ')' || c == ']' || c == ',' || c == '!') return false;
    }
    if (open < 2) return false;
    name = StrSpan(atom.ptr + 1, open - 1);
    const int32_t end = atom.len - 2;
    argCount = 0;
    int32_t start = open + 1;
    for (int32_t p = start; p <= end; ++p) {
        if (p == end || atom.ptr[p] == ',') {
            if (p == start || argCount == ExecutionParameters::MAX_ARITY) return false;
            args[argCount++] = StrSpan(atom.ptr + start, p - start);
            start = p + 1;
            continue;
        }
        const char c = atom.ptr[p];
        if (c == '(' || c == ')' || c == '[' || c == ']' || c == '!') return false;
    }
    return argCount > 0;
}

/// @brief Add one statement as a fact.
///
/// @details
/// A text the store already holds keeps its first entry. Otherwise the fact
/// gets the next index, its text id, its row when the text is a flat atom
/// (predicate and arguments minted into the mail string table), one posting
/// per distinct argument, and its detached blob: the statement with its
/// levels and the history it rests on.
///
/// @param key    The statement and its scope (`main`).
/// @param levels The statement's levels.
/// @param flag   The statement's packed relay flag, nullptr for none.
/// @param log    The mail log that receives the fact's blob.
/// @return Nothing.
void SharedFactStore::addFact(const ExpressionWithValidity& key, const std::set<int>& levels,
                              const int32_t* flag, MailLog& log) {
    const StrSpan text(key.original.data(), static_cast<int32_t>(key.original.size()));
    const int32_t textId = mailInterner().intern(text);
    assert(textId > 0 && "SharedFactStore::addFact: the mail string table mints positive ids");
    if (textId < factOfTextId_.size() && factOfTextId_[textId] != 0) return;

    const int32_t index = count();
    SharedFact fact;
    fact.textId = textId;
    fact.row.source = index;
    int32_t negation = 0;
    int32_t argCount = 0;
    StrSpan name;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (flatAtom(text, negation, name, args, argCount)) {
        fact.row.nameId = mailInterner().intern(name);
        if (name.len == 1 && name.ptr[0] == '=')
            fact.kind = negation != 0 ? SharedFact::kDisequality : SharedFact::kStated;
        else
            fact.kind = startsWithSpan(name, "Anchor", 6) ? SharedFact::kStated : SharedFact::kPlain;
        fact.row.negation = negation;
        fact.row.arity = argCount;
        for (int32_t k = 0; k < argCount; ++k) fact.row.arg[k] = mailInterner().intern(args[k]);
    }

    Mail one;
    one.statements.insert(std::make_pair(key, levels));
    collectHistory(key, one, /*oneDerivation=*/true);
    std::vector<char> bytes = Codec<Mail>::serialize(one);
    if (flag != nullptr) setMailBlobStatementFlags(bytes, MailStatementFlags{ { key, *flag } });
    const BlobRef blob = log.appendDetachedBlob(bytes);
    fact.blobChunk = blob.chunk;
    fact.blobStart = blob.start;
    fact.blobLen = blob.len;

    // Serializing the blob minted the history's texts, so the text id table
    // is sized afterwards.
    while (factOfTextId_.size() <= textId) factOfTextId_.push_back(0);
    factOfTextId_.setAt(textId, index + 1);
    facts_.push_back(fact);
}

/// @brief Copy the history a statement rests on into a batch.
///
/// @details
/// Walks from @p root through the dependencies of the recorded history
/// lines. Every expression reached contributes all its lines; the walk does
/// not continue through a mailed statement, whose own delivery carried its
/// history, and ends at an expression without lines (a premise). Lines
/// already in @p out are not repeated.
///
/// @param root The statement.
/// @param out  The batch whose history map receives the lines.
/// @return Nothing.
void SharedFactStore::collectHistory(const ExpressionWithValidity& root, Mail& out,
                                     bool oneDerivation) const {
    std::vector<ExpressionWithValidity> open{ root };
    std::set<ExpressionWithValidity> seen{ root };
    while (!open.empty()) {
        const ExpressionWithValidity key = open.back();
        open.pop_back();
        const auto recorded = history_.find(key);
        if (recorded == history_.end()) continue;
        std::vector<OriginLine>& lines = out.exprOriginMap[key];
        for (const OriginLine& line : recorded->second) {
            if (std::find(lines.begin(), lines.end(), line) == lines.end()) lines.push_back(line);
            for (const ExpressionWithValidity& dependency : line.second) {
                if (mailed_.count(dependency) != 0) continue;
                if (seen.insert(dependency).second) open.push_back(dependency);
            }
            // One derivation: the first line recorded for the expression,
            // which rests only on expressions that existed before it.
            if (oneDerivation) break;
        }
    }
}

/// @brief Rebuild the sorted row table from the facts.
///
/// @details
/// The table holds the row of every fact that is a flat atom, sorted by
/// `JoinRowTable::rowLess`; the fact index in `source` makes the order total.
///
/// @return Nothing.
void SharedFactStore::rebuildSorted() {
    sorted_ = nullptr;
    sortedCount_ = 0;
    predSliceSlots_ = nullptr;
    predSlices_ = JoinPredSliceTable{};
    arg0Slots_ = nullptr;
    arg0Index_ = JoinArgRangeTable{};
    factSliceId_ = nullptr;
    factSliceIdCount_ = 0;
    sliceRowCount_ = nullptr;
    sliceRowCountLen_ = 0;
    orderCount_ = 0;
    for (int32_t o = 0; o < kMaxOrderCount; ++o) {
        orderIndex_[o] = nullptr;
        orderArgSlots_[o] = nullptr;
        orders_[o] = JoinRowOrder{};
    }
    factsOfNameStart_ = nullptr;
    factsOfNameCap_ = 0;
    factsOfNameEntries_ = nullptr;
    factsOfNameEntriesCount_ = 0;
    factPredNegPresent_ = nullptr;
    factPredNegCount_ = 0;
    sortedIndexArena_.releaseAll();

    const int32_t factCount = facts_.size();
    int32_t flatCount = 0;
    NameId maxArg = 0;
    for (int32_t fi = 0; fi < factCount; ++fi) {
        const SharedFact& fact = facts_[fi];
        if (fact.row.nameId != 0) {
            ++flatCount;
            for (int32_t k = 0; k < fact.row.arity; ++k) {
                if (fact.row.arg[k] > maxArg) maxArg = fact.row.arg[k];
            }
        }
    }

    sorted_ = allocArenaArray<JoinRow>(sortedIndexArena_, flatCount);
    sortedCount_ = flatCount;
    int32_t writeRow = 0;
    for (int32_t fi = 0; fi < factCount; ++fi) {
        const SharedFact& fact = facts_[fi];
        if (fact.row.nameId != 0) sorted_[writeRow++] = fact.row;
    }
    assert(writeRow == flatCount);
    if (flatCount > 1) {
        std::sort(sorted_, sorted_ + flatCount, JoinRowTable::rowLess);
    }

    // Two-pass flat CSR `factsOfNameStart_` / `factsOfNameEntries_` (ascending
    // fact index order with within-fact argument deduplication).
    if (maxArg > 0) {
        factsOfNameCap_ = maxArg + 1;
        factsOfNameStart_ = allocArenaArray<int32_t>(sortedIndexArena_, maxArg + 2);
        for (int32_t fi = 0; fi < factCount; ++fi) {
            const SharedFact& fact = facts_[fi];
            if (fact.row.nameId == 0) continue;
            for (int32_t k = 0; k < fact.row.arity; ++k) {
                const NameId argument = fact.row.arg[k];
                bool repeated = false;
                for (int32_t j = 0; j < k; ++j) repeated = repeated || fact.row.arg[j] == argument;
                if (!repeated && argument > 0) {
                    ++factsOfNameStart_[argument + 1];
                }
            }
        }
        for (int32_t id = 0; id <= maxArg; ++id) {
            factsOfNameStart_[id + 1] += factsOfNameStart_[id];
        }
        const int32_t totalEntries = factsOfNameStart_[maxArg + 1];
        factsOfNameEntries_ = allocArenaArray<int32_t>(sortedIndexArena_, totalEntries);
        factsOfNameEntriesCount_ = totalEntries;
        std::vector<int32_t> writePos(
            factsOfNameStart_, factsOfNameStart_ + static_cast<std::size_t>(maxArg + 2));
        for (int32_t fi = 0; fi < factCount; ++fi) {
            const SharedFact& fact = facts_[fi];
            if (fact.row.nameId == 0) continue;
            for (int32_t k = 0; k < fact.row.arity; ++k) {
                const NameId argument = fact.row.arg[k];
                bool repeated = false;
                for (int32_t j = 0; j < k; ++j) repeated = repeated || fact.row.arg[j] == argument;
                if (!repeated && argument > 0) {
                    factsOfNameEntries_[writePos[static_cast<std::size_t>(argument)]++] = fi;
                }
            }
        }
    }

    // Predicate slice table, argument-0 range table, and O(1)-indexed further sort
    // orders for every argument position 1 .. MAX_ARITY - 1 reached by at least one
    // multi-row predicate slice (single-row anchor slices skip unnecessary sorting).
    const int32_t rowCount = sortedCount_;
    factSliceId_ = allocArenaArray<int32_t>(sortedIndexArena_, factCount);
    factSliceIdCount_ = factCount;
    for (int32_t fi = 0; fi < factCount; ++fi) factSliceId_[fi] = -1;

    if (rowCount > 0) {
        int32_t sliceCount = 0;
        for (int32_t r = 0; r < rowCount; ) {
            const JoinRow& rep = sorted_[r];
            int32_t rEnd = r + 1;
            while (rEnd < rowCount
                   && sorted_[rEnd].nameId == rep.nameId
                   && sorted_[rEnd].negation == rep.negation
                   && sorted_[rEnd].arity == rep.arity) {
                ++rEnd;
            }
            ++sliceCount;
            r = rEnd;
        }
        int32_t sliceCap = 16;
        while (sliceCap < sliceCount * 2) sliceCap <<= 1;
        predSliceSlots_ = allocArenaArray<JoinPredSliceSlot>(sortedIndexArena_, sliceCap);
        const int32_t sliceMask = sliceCap - 1;
        sliceRowCount_ = allocArenaArray<int32_t>(sortedIndexArena_, sliceCount);
        sliceRowCountLen_ = sliceCount;

        int32_t reachingAll[ExecutionParameters::MAX_ARITY] = {};
        int32_t reachingMultiRow[ExecutionParameters::MAX_ARITY] = {};
        int32_t arg0RunCount = 0;
        int32_t sliceId = 0;
        for (int32_t r = 0; r < rowCount; ) {
            const JoinRow& rep = sorted_[r];
            assert(rep.nameId > 0 && "SharedFactStore::rebuildSorted: sorted row predicate id must be positive");
            int32_t rEnd = r + 1;
            while (rEnd < rowCount
                   && sorted_[rEnd].nameId == rep.nameId
                   && sorted_[rEnd].negation == rep.negation
                   && sorted_[rEnd].arity == rep.arity) {
                ++rEnd;
            }
            const uint64_t sk = JoinPredSliceTable::packKey(rep.nameId, rep.negation, rep.arity);
            int32_t sPos = static_cast<int32_t>(JoinPredSliceTable::mixKey(sk) & static_cast<uint64_t>(sliceMask));
            while (predSliceSlots_[sPos].key != 0) sPos = (sPos + 1) & sliceMask;
            predSliceSlots_[sPos] = JoinPredSliceSlot{ sk, r, rEnd, sliceId };
            const int32_t sliceLen = rEnd - r;
            sliceRowCount_[sliceId] = sliceLen;
            for (int32_t k = r; k < rEnd; ++k) {
                const int32_t src = sorted_[k].source;
                assert(src >= 0 && src < factSliceIdCount_
                    && "SharedFactStore::rebuildSorted: fact source out of range");
                factSliceId_[src] = sliceId;
            }
            for (int32_t p = 1; p < rep.arity; ++p) {
                reachingAll[p] += sliceLen;
                if (sliceLen > 1) reachingMultiRow[p] += sliceLen;
            }
            if (rep.arity >= 1) {
                for (int32_t k = r; k < rEnd; ) {
                    const NameId val = sorted_[k].arg[0];
                    assert(val > 0 && "SharedFactStore::rebuildSorted: shared arg[0] must be positive");
                    int32_t kEnd = k + 1;
                    while (kEnd < rEnd && sorted_[kEnd].arg[0] == val) ++kEnd;
                    ++arg0RunCount;
                    k = kEnd;
                }
            }
            ++sliceId;
            r = rEnd;
        }
        predSlices_.slots = predSliceSlots_;
        predSlices_.mask = sliceMask;
        predSlices_.sliceCount = sliceId;

        if (arg0RunCount > 0) {
            int32_t arg0Cap = 16;
            while (arg0Cap < arg0RunCount * 2) arg0Cap <<= 1;
            arg0Slots_ = allocArenaArray<JoinArgRangeSlot>(sortedIndexArena_, arg0Cap);
            const int32_t arg0Mask = arg0Cap - 1;
            for (int32_t r = 0, sId = 0; r < rowCount; ++sId) {
                const JoinRow& rep = sorted_[r];
                const int32_t rEnd = r + sliceRowCount_[sId];
                if (rep.arity >= 1) {
                    for (int32_t k = r; k < rEnd; ) {
                        const NameId val = sorted_[k].arg[0];
                        int32_t kEnd = k + 1;
                        while (kEnd < rEnd && sorted_[kEnd].arg[0] == val) ++kEnd;
                        const uint64_t ak = JoinArgRangeTable::packKey(sId, val);
                        int32_t aPos = static_cast<int32_t>(
                            JoinPredSliceTable::mixKey(ak) & static_cast<uint64_t>(arg0Mask));
                        while (arg0Slots_[aPos].key != 0) aPos = (aPos + 1) & arg0Mask;
                        arg0Slots_[aPos] = JoinArgRangeSlot{ ak, k, kEnd };
                        k = kEnd;
                    }
                }
                r = rEnd;
            }
            arg0Index_.slots = arg0Slots_;
            arg0Index_.mask = arg0Mask;
        }

        for (int32_t pos = 1; pos < ExecutionParameters::MAX_ARITY; ++pos) {
            if (reachingMultiRow[pos] == 0) continue;
            const int32_t o = orderCount_++;
            orderIndex_[o] = allocArenaArray<int32_t>(sortedIndexArena_, rowCount);
            int32_t argCap = 16;
            while (argCap < reachingAll[pos] * 2) argCap <<= 1;
            orderArgSlots_[o] = allocArenaArray<JoinArgRangeSlot>(sortedIndexArena_, argCap);
            buildJoinRowOrder(sorted_, rowCount, pos, orderIndex_[o],
                              &predSlices_, orderArgSlots_[o], argCap - 1);
            orders_[o] = JoinRowOrder{ pos, orderIndex_[o], true,
                                       orderArgSlots_[o], argCap - 1 };
        }
    }
    ++rebuildVersion_;
    const ColdStringTable& sharedNames = mailInterner();
    const int64_t expectedSlots64 = (static_cast<int64_t>(sharedNames.count()) + 1) * 2;
    assert(expectedSlots64 <= std::numeric_limits<int32_t>::max()
        && "SharedFactStore::rebuildSorted: factPredNegPresent size exceeds int32");
    factPredNegCount_ = static_cast<int32_t>(expectedSlots64);
    factPredNegPresent_ = allocArenaArray<uint8_t>(sortedIndexArena_, factPredNegCount_);
    hasNonFlatPos_ = false;
    hasNonFlatNeg_ = false;
    for (int32_t fi = 0; fi < factCount; ++fi) {
        const SharedFact& fact = facts_[fi];
        if (fact.row.nameId > 0) {
            const int64_t slot =
                (static_cast<int64_t>(fact.row.nameId) << 1)
                | (fact.row.negation != 0 ? 1 : 0);
            assert(slot < factPredNegCount_
                && "SharedFactStore::rebuildSorted: fact predicate id exceeds mailInterner count");
            factPredNegPresent_[slot] = 1;
        } else {
            const StrSpan text = sharedNames.view(fact.textId);
            if (text.len > 0 && text.ptr[0] == '!') hasNonFlatNeg_ = true;
            else hasNonFlatPos_ = true;
        }
    }
}

/// @brief Build or refresh the frozen store-rule index for @p storeBlock.
///
/// @details Scans `storeBlock.joinRules` (`JoinRuleStore::kPoolAll`), caches each
/// rule store name into `mailInterner()` once, and pre-translates every rule that touches at
/// least one flat `(predicate, negation)` in `facts_` along with its CSR
/// predicate-polarity posting lists.
///
/// @param storeBlock Resident theorem-store block whose `joinRules` are indexed.
/// @return Nothing.
/// @invariant Single-threaded seam only (`reset` clears all cached indexes).
void SharedFactStore::prepareStoreRuleIndex(const Memory& storeBlock) {
    const JoinRuleStore& storeRules = storeBlock.joinRules;
    const NameMap& storeNames = storeBlock.nameMap;
    const ColdStringTable& sharedNames = mailInterner();
    const int32_t ruleCount = storeRules.rules.size();
    const uint64_t ruleVer = storeRules.mutationVersion;
    const int32_t internerCount = sharedNames.count();
    const int32_t factCount = count();

    SharedStoreRuleIndex* target = nullptr;
    for (int32_t i = 0; i < storeRuleIndexCount_; ++i) {
        SharedStoreRuleIndex& existing = storeRuleIndexes_[i];
        if (existing.storeBlock == &storeBlock) {
            if (existing.ruleCount == ruleCount
                && existing.ruleMutationVersion == ruleVer
                && existing.mailInternerCount == internerCount
                && existing.factCount == factCount
                && existing.factRebuildVersion == rebuildVersion_) {
                return;
            }
            target = &existing;
            break;
        }
    }
    if (target == nullptr) {
        assert(storeRuleIndexCount_ < kMaxStoreRuleIndexes
            && "SharedFactStore::prepareStoreRuleIndex: kMaxStoreRuleIndexes exceeded");
        target = &storeRuleIndexes_[storeRuleIndexCount_++];
        target->storeBlock = &storeBlock;
    }

    SharedStoreRuleIndex& idx = *target;
    idx.clear();
    idx.storeBlock = &storeBlock;
    idx.ruleCount = ruleCount;
    idx.ruleMutationVersion = ruleVer;
    idx.mailInternerCount = internerCount;
    idx.factCount = factCount;
    idx.factRebuildVersion = rebuildVersion_;

    const std::size_t totalSlots = (static_cast<std::size_t>(internerCount) + 1u) * 2u;
    std::vector<PretranslatedStoreRule> stageRules;
    std::vector<JoinAtom> stageAtoms;
    std::vector<int32_t> stageUnshared;

    const int32_t eqId = sharedNames.lookup(StrSpan("=", 1));
    const NameId sharedEqId = eqId > 0 ? static_cast<NameId>(eqId) : 0;

    // Cache each store name's translation into `mailInterner()` (`-1` = uncached, `0` = absent).
    std::vector<NameId> storeToShared(static_cast<std::size_t>(storeNames.nameCount()) + 1u, -1);
    const auto toShared = [&](NameId sid) -> NameId {
        if (sid <= 0) return 0;
        const std::size_t u = static_cast<std::size_t>(sid);
        assert(u < storeToShared.size()
            && "SharedFactStore::prepareStoreRuleIndex: store NameId out of range");
        NameId cached = storeToShared[u];
        if (cached != -1) return cached;
        const int32_t looked = sharedNames.lookup(storeNames.decodeView(sid));
        cached = (looked > 0) ? static_cast<NameId>(looked) : 0;
        storeToShared[u] = cached;
        return cached;
    };

    std::vector<std::pair<std::size_t, int32_t>> rawPostings;
    JoinAtom localAtoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    std::size_t ruleSlots[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];

    for (int32_t i = 0; i < ruleCount; ++i) {
        const JoinRuleRecord& record = storeRules.rules[i];
        if (!storeRules.inPool(record, JoinRuleStore::kPoolAll)) continue;
        assert(record.premiseCount >= 1
            && record.premiseCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "SharedFactStore::prepareStoreRuleIndex: premise count outside bounds");

        storeRules.copyPremises(record, localAtoms);
        bool hasSharedFactPremise = false;
        bool hasUnsharedPremise = false;
        bool hasUnsharedPred = false;
        uint64_t nonFactMask = 0;
        int32_t ruleSlotCount = 0;

        for (int32_t p = 0; p < record.premiseCount; ++p) {
            JoinAtom& atom = localAtoms[p];
            const NameId origPred = atom.nameId;
            const NameId sp = toShared(origPred);
            atom.nameId = sp;

            if (sp == 0) {
                hasUnsharedPremise = true;
                hasUnsharedPred = true;
            } else if (hasFactPredNeg(sp, atom.negation)) {
                hasSharedFactPremise = true;
            }

            for (int32_t a = 0; a < atom.arity; ++a) {
                if (atom.variable[a] >= 0) continue;
                const NameId sf = toShared(atom.fixedId[a]);
                atom.fixedId[a] = sf;
                if (sf == 0) hasUnsharedPremise = true;
            }

            const bool inFacts = sp > 0 && hasFactPredNeg(sp, atom.negation);
            const bool isReflEq = atom.negation == 0 && atom.arity == 2
                && (sharedEqId > 0
                    ? (sp == sharedEqId)
                    : (sp == 0 && origPred > 0
                       && equalSpans(storeNames.decodeView(origPred), StrSpan("=", 1))));
            if (!inFacts && !isReflEq)
                nonFactMask |= (uint64_t(1) << p);

            if (sp > 0) {
                const std::size_t slot =
                    (static_cast<std::size_t>(sp) << 1) | (atom.negation != 0 ? 1u : 0u);
                assert(slot < totalSlots
                    && "SharedFactStore::prepareStoreRuleIndex: posting slot exceeds mailInterner count");
                bool seen = false;
                for (int32_t s = 0; s < ruleSlotCount; ++s) {
                    if (ruleSlots[s] == slot) { seen = true; break; }
                }
                if (!seen) ruleSlots[ruleSlotCount++] = slot;
            }
        }

        if (!hasSharedFactPremise) continue;

        const int32_t ri = static_cast<int32_t>(stageRules.size());
        PretranslatedStoreRule entry;
        entry.originalIndex = i;
        entry.firstAtom = static_cast<int32_t>(stageAtoms.size());
        entry.premiseCount = record.premiseCount;
        entry.hasUnsharedPremise = hasUnsharedPremise ? 1u : 0u;
        entry.nonFactPremiseMask = nonFactMask;
        stageRules.push_back(entry);
        for (int32_t p = 0; p < record.premiseCount; ++p)
            stageAtoms.push_back(localAtoms[p]);
        if (hasUnsharedPred) stageUnshared.push_back(ri);
        for (int32_t s = 0; s < ruleSlotCount; ++s)
            rawPostings.emplace_back(ruleSlots[s], ri);
    }

    std::vector<int32_t> stageOffsets(totalSlots + 1u, 0);
    for (const auto& posting : rawPostings)
        ++stageOffsets[posting.first + 1u];
    for (std::size_t s = 0; s < totalSlots; ++s)
        stageOffsets[s + 1u] += stageOffsets[s];
    std::vector<int32_t> writePos = stageOffsets;
    std::vector<int32_t> stagePostingIds(rawPostings.size());
    for (const auto& posting : rawPostings)
        stagePostingIds[static_cast<std::size_t>(writePos[posting.first]++)] = posting.second;

    const auto copyToArena = [&](auto*& dst, int32_t& dstCount, const auto& src) {
        using Elem = typename std::decay_t<decltype(src)>::value_type;
        assert(src.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
        dstCount = static_cast<int32_t>(src.size());
        dst = allocArenaArray<Elem>(idx.arena, dstCount);
        if (dstCount > 0) {
            std::memcpy(dst, src.data(), static_cast<std::size_t>(dstCount) * sizeof(Elem));
        }
    };
    copyToArena(idx.rules, idx.rulesCount, stageRules);
    copyToArena(idx.atoms, idx.atomsCount, stageAtoms);
    copyToArena(idx.postingOffsets, idx.postingOffsetsCount, stageOffsets);
    copyToArena(idx.postingRuleIds, idx.postingRuleIdsCount, stagePostingIds);
    copyToArena(idx.unsharedPredRules, idx.unsharedPredRulesCount, stageUnshared);
}

/// @brief Look up an up-to-date frozen store-rule index for @p storeBlock.
///
/// @param storeBlock Resident theorem-store block.
/// @return Pointer to fresh index, or `nullptr` if absent or stale.
/// @invariant Thread-safe read during parallel Phase 1 after `prepareStoreRuleIndex`.
const SharedStoreRuleIndex* SharedFactStore::findStoreRuleIndex(const Memory& storeBlock) const {
    const int32_t ruleCount = storeBlock.joinRules.rules.size();
    const uint64_t ruleVer = storeBlock.joinRules.mutationVersion;
    const int32_t internerCount = mailInterner().count();
    const int32_t factCount = count();
    for (int32_t i = 0; i < storeRuleIndexCount_; ++i) {
        const SharedStoreRuleIndex& idx = storeRuleIndexes_[i];
        if (idx.storeBlock == &storeBlock) {
            if (idx.ruleCount == ruleCount
                && idx.ruleMutationVersion == ruleVer
                && idx.mailInternerCount == internerCount
                && idx.factCount == factCount
                && idx.factRebuildVersion == rebuildVersion_) {
                return &idx;
            }
            return nullptr;
        }
    }
    return nullptr;
}

/// @brief Read the relay flags of a serialized mail batch.
///
/// @details
/// Walks the blob's layout (statements, history, flags; every field a 32-bit
/// value) to its flag section and decodes each flagged statement through the
/// mail string table. The blob is consumed to its last byte (asserted).
///
/// @param blob A serialized batch (`Codec<Mail>::serialize`).
/// @return The flagged statements with their packed values.
/// @invariant Reads only.
/// @see setMailBlobStatementFlags.
MailStatementFlags mailBlobStatementFlags(const std::vector<char>& blob) {
    std::size_t at = 0;
    const auto next = [&]() {
        assert(at + sizeof(int32_t) <= blob.size() && "mailBlobStatementFlags: blob shorter than its layout");
        int32_t value = 0;
        std::memcpy(&value, blob.data() + at, sizeof(int32_t));
        at += sizeof(int32_t);
        return value;
    };
    const auto skip = [&](int32_t fields) {
        assert(fields >= 0 && "mailBlobStatementFlags: a negative count");
        at += static_cast<std::size_t>(fields) * sizeof(int32_t);
    };
    const int32_t statements = next();
    for (int32_t i = 0; i < statements; ++i) {
        skip(2);
        skip(next());
    }
    const int32_t histories = next();
    for (int32_t i = 0; i < histories; ++i) {
        skip(2);
        const int32_t lines = next();
        for (int32_t j = 0; j < lines; ++j) {
            skip(1);
            skip(2 * next());
        }
    }
    MailStatementFlags flags;
    const int32_t flagCount = next();
    for (int32_t f = 0; f < flagCount; ++f) {
        const int32_t expression = next();
        const int32_t scope = next();
        const int32_t packed = next();
        flags[ExpressionWithValidity(mailInterner().decodeString(expression),
                                     mailInterner().decodeString(scope))] = packed;
    }
    assert(at == blob.size() && "mailBlobStatementFlags: blob longer than its layout");
    return flags;
}

/// @brief Write the relay flags into a serialized mail batch that has none.
///
/// @details
/// A batch serialized from a heap `Mail` ends with an empty flag section
/// (asserted). The section is replaced by @p flags: the count, then per flag
/// the statement's and the scope's ids in the mail string table and the
/// packed value.
///
/// @param blob  The serialized batch; rewritten in place.
/// @param flags The flags to write (may be empty: the blob is unchanged).
/// @return Nothing.
/// @invariant Single-threaded seam (mints into the mail string table).
/// @see mailBlobStatementFlags.
void setMailBlobStatementFlags(std::vector<char>& blob, const MailStatementFlags& flags) {
    assert(blob.size() >= sizeof(int32_t) && "setMailBlobStatementFlags: a blob holds its flag count");
    int32_t count = 0;
    std::memcpy(&count, blob.data() + blob.size() - sizeof(int32_t), sizeof(int32_t));
    assert(count == 0 && "setMailBlobStatementFlags: the blob has no flags yet");
    if (flags.empty()) return;
    blob.resize(blob.size() - sizeof(int32_t));
    const auto put = [&blob](int32_t value) {
        const char* bytes = reinterpret_cast<const char*>(&value);
        blob.insert(blob.end(), bytes, bytes + sizeof(int32_t));
    };
    put(static_cast<int32_t>(flags.size()));
    for (const auto& flag : flags) {
        put(mailInterner().intern(StrSpan(flag.first.original.data(),
                                          static_cast<int32_t>(flag.first.original.size()))));
        put(mailInterner().intern(StrSpan(flag.first.validityName.data(),
                                          static_cast<int32_t>(flag.first.validityName.size()))));
        put(flag.second);
    }
}

/// @brief Whether a statement of the anchor block's mail stays ordinary mail
///        in a batch with shared anchor facts.
///
/// @details
/// Two kinds stay mail, because their arrival does work in the receiving
/// block that no later intake could repeat on demand: a positive statement of
/// an implication (the carrier a block installs its rule from) and a positive
/// equality (the block builds its class from it). Everything else is a fact.
///
/// @param key         The statement and its scope.
/// @param definitions The batch's compiled definitions.
/// @return True when the statement stays mail.
/// @invariant Pure.
bool anchorStatementStaysMailed(const ExpressionWithValidity& key,
                                const CompiledDefinitionRegistry& definitions) {
    const std::string& text = key.original;
    if (text.empty() || text[0] != '(') return false;
    const StrSpan name = extractExpressionSpan(StrSpan(text.data(), static_cast<int32_t>(text.size())));
    if (name.len == 0) return false;
    if (name.len == 1 && name.ptr[0] == '=') return true;
    const LogicalEntity* entity = definitions.compiledEntity(name);
    return entity != nullptr && entity->category == "implication";
}

/// @brief Commit the anchor block's outgoing mail in a batch with shared
///        anchor facts.
///
/// @details
/// Decodes the anchor's mailbox, moves its facts into the store
/// (`SharedFactStore::divert`) and commits what stays mail as the anchor's
/// batch; nothing is committed when nothing stays. The caller holds the
/// anchor's claim and clears the mailbox afterwards, as for every other
/// block. The relay flags of the mailbox's statements travel on: a fact's
/// flag in its blob, the flags of what stays mail in the committed batch.
///
/// @param anchor      The anchor block, resident and claimed.
/// @param log         The batch's mail log.
/// @param definitions The batch's compiled definitions.
/// @return Nothing.
/// @invariant Single-threaded seam.
/// @see SharedFactStore::divert, MailLog::commit.
void commitAnchorMailThroughStore(Memory& anchor, MailLog& log,
                                  const CompiledDefinitionRegistry& definitions) {
    SharedFactStore& store = sharedFactStore();
    assert(store.active() && "commitAnchorMailThroughStore: the batch does not share its anchor facts");
    const std::vector<char> bytes = Codec<Mail>::serialize(anchor.mailOut, anchor.mailOutInterner);
    const Mail all = Codec<Mail>::deserialize(bytes.data(), static_cast<int32_t>(bytes.size()));
    const MailStatementFlags flags = mailBlobStatementFlags(bytes);
    const Mail kept = store.divert(all, flags, log, [&definitions](const ExpressionWithValidity& key) {
        return anchorStatementStaysMailed(key, definitions);
    });
    if (kept.statements.empty() && kept.exprOriginMap.empty()) return;
    MailStatementFlags keptFlags;
    for (const auto& statement : kept.statements) {
        const auto flag = flags.find(statement.first);
        if (flag != flags.end()) keptFlags.insert(*flag);
    }
    std::vector<char> keptBytes = Codec<Mail>::serialize(kept);
    setMailBlobStatementFlags(keptBytes, keptFlags);
    log.commitBlob(&anchor, keptBytes);
}

} // namespace gl
