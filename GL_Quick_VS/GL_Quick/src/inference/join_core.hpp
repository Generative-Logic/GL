/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../parameters.hpp"
#include "../infra/rt_tracker.hpp"
#include "../memory_infra/global_memory_manager.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <utility>

namespace gl {

    /// @brief Count trailing zero bits in a nonzero 32-bit bitmask.
    ///
    /// @details Uses compiler intrinsics so bitmask iteration over unmatched premises
    ///          visits set bits in strictly ascending premise index order.
    ///
    /// @param x Nonzero 32-bit bitmask (asserted).
    /// @return Zero-based index of the least significant set bit (`0..31`).
    /// @invariant Pure; no allocation.
    inline int32_t joinCtz32(uint32_t x) noexcept {
        assert(x != 0 && "joinCtz32: mask must be nonzero");
#ifdef _MSC_VER
        unsigned long idx = 0;
        _BitScanForward(&idx, x);
        return static_cast<int32_t>(idx);
#else
        return __builtin_ctz(x);
#endif
    }

    /// @brief One atom of a rule as the join reads it: a premise or a head,
    ///        `(name[args])` or its negation.
    ///
    /// @details
    /// Every argument is either a variable of the rule or a fixed name.
    /// `variable[k]` is the variable's number, counted from 0, or -1 for a
    /// fixed name; `fixedId[k]` is then the name's id in the rows' name map,
    /// 0 when the rows' name map does not hold the name (no row carries id 0,
    /// so such an atom matches no row).
    struct JoinAtom {
        NameId nameId{ 0 };
        int32_t negation{ 0 };
        int32_t arity{ 0 };
        int32_t variable[ExecutionParameters::MAX_ARITY]{};
        NameId fixedId[ExecutionParameters::MAX_ARITY]{};
    };

    /// @brief One row of a joined table: predicate, negation, arity, argument
    ///        name ids and the caller's index of the row's origin.
    ///
    /// @details
    /// `source` is the position of the row's statement in the caller's own
    /// list (the counterexample filter sets it to 0). It breaks ties between
    /// rows of equal content, so a sort by `JoinRowTable::rowLess` is a total
    /// order whenever the sources are distinct.
    struct JoinRow {
        NameId nameId{ 0 };
        int32_t negation{ 0 };
        int32_t arity{ 0 };
        NameId arg[ExecutionParameters::MAX_ARITY]{};
        int32_t source{ 0 };
    };

    /// @brief One slot of an open-addressed table mapping `(nameId, negation, arity)`
    ///        to a contiguous slice of `JoinRow` entries.
    struct JoinPredSliceSlot {
        /// Packed nonzero `(nameId, negation, arity)`; `0` = empty.
        uint64_t key = 0;
        /// Inclusive start row index.
        int32_t first = 0;
        /// Exclusive end row index.
        int32_t last = 0;
        /// Zero-based dense slice identifier.
        int32_t sliceId = 0;
        /// Bitmask of non-`_if_` scope indices (`0..63`) present in `[first, last)` (`~0ULL` if untracked).
        uint64_t nonIfScopeMask = ~uint64_t{ 0 };
    };

    /// @brief Open-addressed O(1) lookup table from `(nameId, negation, arity)` to
    ///        its contiguous row range `[first, last)`.
    struct JoinPredSliceTable {
        const JoinPredSliceSlot* slots = nullptr;
        int32_t mask = 0;
        int32_t sliceCount = 0;

        /// @brief Mix a 64-bit lookup key using SplitMix64 finalizer constants.
        /// @details Distributes sequential integer keys uniformly over power-of-two slots.
        /// @param x Input 64-bit key.
        /// @return Mixed 64-bit hash value.
        static uint64_t mixKey(uint64_t x) noexcept {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ULL;
            x ^= x >> 33;
            return x;
        }

        /// @brief Pack `(nameId, negation, arity)` into a guaranteed nonzero 64-bit key.
        /// @details Places `nameId` (`>= 1`) above bit 17 so empty slot `0` never collides.
        /// @param nameId   Predicate `NameId` (`>= 1`).
        /// @param negation Nonzero when negated.
        /// @param arity    Argument count in `[0, MAX_ARITY]`.
        /// @return Packed nonzero 64-bit slice key.
        static uint64_t packKey(NameId nameId, int32_t negation, int32_t arity) noexcept {
            assert(nameId > 0 && arity >= 0 && arity <= ExecutionParameters::MAX_ARITY);
            return (static_cast<uint64_t>(static_cast<uint32_t>(nameId)) << 17)
                | (static_cast<uint64_t>(negation != 0 ? 1u : 0u) << 16)
                | static_cast<uint64_t>(arity);
        }

        /// @brief Look up the contiguous slice `[first, last)` for `(nameId, negation, arity)`.
        /// @details Returns `nullptr` when the table is absent, inputs are out of range, or
        ///          no rows exist for that triple.
        /// @param nameId   Predicate `NameId`.
        /// @param negation Polarity (`0` positive, nonzero negated).
        /// @param arity    Atom arity.
        /// @return Pointer to matching `JoinPredSliceSlot`, or `nullptr`.
        const JoinPredSliceSlot* find(NameId nameId, int32_t negation, int32_t arity) const noexcept {
            if (slots == nullptr || nameId <= 0 || arity < 0 || arity > ExecutionParameters::MAX_ARITY)
                return nullptr;
            const uint64_t k = packKey(nameId, negation, arity);
            int32_t pos = static_cast<int32_t>(mixKey(k) & static_cast<uint64_t>(mask));
            while (slots[pos].key != 0) {
                if (slots[pos].key == k) return &slots[pos];
                pos = (pos + 1) & mask;
            }
            return nullptr;
        }
    };

    /// @brief One slot of an open-addressed table mapping `(sliceId, argVal)` to `[first, last)`.
    struct JoinArgRangeSlot {
        /// Packed nonzero `(uint64_t(sliceId + 1) << 32) | uint32_t(argVal)`.
        uint64_t key = 0;
        /// Inclusive start index within the row or order array.
        int32_t first = 0;
        /// Exclusive end index within the row or order array.
        int32_t last = 0;
        /// Bitmask of non-`_if_` scope indices (`0..63`) present in `[first, last)` (`~0ULL` if untracked).
        uint64_t nonIfScopeMask = ~uint64_t{ 0 };
    };

    /// @brief Open-addressed O(1) lookup table from `(sliceId, argVal)` to `[first, last)`.
    struct JoinArgRangeTable {
        const JoinArgRangeSlot* slots = nullptr;
        int32_t mask = 0;

        /// @brief Pack `(sliceId, argVal)` into a nonzero 64-bit lookup key.
        /// @details Biases `sliceId` by `+1` so slot `0` remains uniquely empty.
        /// @param sliceId Zero-based predicate slice identifier.
        /// @param argVal  Argument `NameId`.
        /// @return Packed nonzero 64-bit key.
        static uint64_t packKey(int32_t sliceId, NameId argVal) noexcept {
            assert(sliceId >= 0);
            return (static_cast<uint64_t>(static_cast<uint32_t>(sliceId) + 1u) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(argVal));
        }

        /// @brief Look up the `JoinArgRangeSlot` for `(sliceId, argVal)`.
        /// @details Returns `nullptr` when the table is absent, `argVal <= 0`, or the key is not present.
        /// @param sliceId Zero-based predicate slice identifier.
        /// @param argVal  Argument `NameId`.
        /// @return Pointer to matching `JoinArgRangeSlot`, or `nullptr`.
        const JoinArgRangeSlot* findSlot(int32_t sliceId, NameId argVal) const noexcept {
            if (slots == nullptr || argVal <= 0) return nullptr;
            const uint64_t k = packKey(sliceId, argVal);
            int32_t pos = static_cast<int32_t>(JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(mask));
            while (slots[pos].key != 0) {
                if (slots[pos].key == k) return &slots[pos];
                pos = (pos + 1) & mask;
            }
            return nullptr;
        }

        /// @brief Look up `[first, last)` for `(sliceId, argVal)`.
        /// @details Returns `{0, 0}` when absent or `argVal <= 0`.
        /// @param sliceId Zero-based predicate slice identifier.
        /// @param argVal  Argument `NameId`.
        /// @return Half-open range `{first, last}` (empty `{0, 0}` on miss).
        std::pair<int32_t, int32_t> find(int32_t sliceId, NameId argVal) const noexcept {
            const JoinArgRangeSlot* sl = findSlot(sliceId, argVal);
            return sl != nullptr ? std::pair<int32_t, int32_t>{ sl->first, sl->last }
                                 : std::pair<int32_t, int32_t>{ 0, 0 };
        }
    };

    /// @brief One slot of an exact-row open-addressed hash table over `JoinRow` content runs.
    struct JoinExactRowSlot {
        /// Nonzero content hash; `0` = empty slot.
        uint64_t hash = 0;
        /// Inclusive start row index with this exact content.
        int32_t first = 0;
        /// Exclusive end row index with this exact content.
        int32_t last = 0;
    };

    /// @brief One more sort order of a table's rows: by predicate, negation,
    ///        arity and one argument.
    ///
    /// @details
    /// `index` lists the row numbers of the table's `rows`, sorted by
    /// predicate, negation, arity, the argument at `position`, then the row
    /// number. When `argSlots` is non-null, building the order also populates
    /// an O(1) `(sliceId, arg[position]) -> [first, last)` index into `index`.
    struct JoinRowOrder {
        int32_t position = 0;
        int32_t* index = nullptr;
        mutable bool built = true;
        JoinArgRangeSlot* argSlots = nullptr;
        int32_t argMask = 0;
    };

    /// @brief Count or index contiguous nonzero argument runs across sorted predicate slices.
    ///
    /// @details Walks predicate slices in order and groups adjacent rows sharing the same
    ///          `arg[position]` inside each slice. When @p WriteSlots is true, writes each
    ///          nonzero run `[r, rEnd)` into the open-addressed @p argSlots table.
    ///
    /// @tparam Indexed    True to read `rows[index[r]]`; false to read `rows[r]` directly.
    /// @tparam WriteSlots True to populate @p argSlots; false to count nonzero runs only.
    /// @param rows        Table rows sorted by predicate slice (and by `arg[0]` when unindexed).
    /// @param index       Optional row permutation array when @p Indexed is true.
    /// @param rowCount    Total number of rows (`>= 0`).
    /// @param position    Argument position in `[0, MAX_ARITY)`.
    /// @param slices      Precomputed predicate slice table matching @p rows.
    /// @param argSlots    Caller-cleared open-addressed slot buffer when @p WriteSlots is true.
    /// @param argMask     Power-of-two mask (`capacity - 1`) when @p WriteSlots is true.
    /// @return Number of contiguous nonzero `arg[position]` runs encountered.
    /// @invariant Zero heap allocation; asserts preconditions on entry.
    /// @see buildJoinRowOrder, JoinArgRangeTable.
    template <bool Indexed, bool WriteSlots>
    inline int32_t scanJoinArgRangeRuns(const JoinRow* rows, const int32_t* index, int32_t rowCount,
                                        int32_t position, const JoinPredSliceTable& slices,
                                        JoinArgRangeSlot* argSlots, int32_t argMask) {
        assert(rowCount >= 0 && "scanJoinArgRangeRuns: rowCount must be non-negative");
        assert(position >= 0 && position < ExecutionParameters::MAX_ARITY
            && "scanJoinArgRangeRuns: position outside MAX_ARITY");
        assert((rowCount == 0 || rows != nullptr) && "scanJoinArgRangeRuns: rows required");
        assert((!Indexed || rowCount == 0 || index != nullptr)
            && "scanJoinArgRangeRuns: permutation index required");
        assert((!WriteSlots || (argSlots != nullptr && argMask > 0 && ((argMask + 1) & argMask) == 0))
            && "scanJoinArgRangeRuns: argMask must be power-of-two minus one");
        assert((rowCount == 0 || slices.slots != nullptr)
            && "scanJoinArgRangeRuns: slice table required for non-empty rows");
        int32_t runCount = 0;
        for (int32_t sliceFirst = 0; sliceFirst < rowCount; ) {
            const JoinRow& representative = Indexed ? rows[index[sliceFirst]] : rows[sliceFirst];
            const JoinPredSliceSlot* sliceSlot = slices.find(
                representative.nameId, representative.negation, representative.arity);
            assert(sliceSlot != nullptr && sliceSlot->first == sliceFirst
                && "scanJoinArgRangeRuns: slice table mismatch");
            const int32_t sliceLast = sliceSlot->last;
            if (representative.arity > position) {
                for (int32_t runStart = sliceFirst; runStart < sliceLast; ) {
                    const NameId argumentValue = (Indexed ? rows[index[runStart]] : rows[runStart]).arg[position];
                    int32_t runEnd = runStart + 1;
                    while (runEnd < sliceLast
                           && (Indexed ? rows[index[runEnd]] : rows[runEnd]).arg[position] == argumentValue) {
                        ++runEnd;
                    }
                    if (argumentValue > 0) {
                        ++runCount;
                        if constexpr (WriteSlots) {
                            const uint64_t packedKey = JoinArgRangeTable::packKey(sliceSlot->sliceId, argumentValue);
                            int32_t slotPosition = static_cast<int32_t>(
                                JoinPredSliceTable::mixKey(packedKey) & static_cast<uint64_t>(argMask));
                            while (argSlots[slotPosition].key != 0) slotPosition = (slotPosition + 1) & argMask;
                            argSlots[slotPosition] = JoinArgRangeSlot{ packedKey, runStart, runEnd };
                        }
                    }
                    runStart = runEnd;
                }
            }
            sliceFirst = sliceLast;
        }
        return runCount;
    }

    /// @brief Binary-search a half-open range for all elements comparing equal to zero.
    ///
    /// @details Executes lower-bound (`compare(mid) < 0`) followed by upper-bound
    ///          (`compare(mid) <= 0`) starting from the lower bound so both loops
    ///          remain strictly in-register and inline on hot join lookups.
    ///
    /// @tparam Compare Callable `int(int32_t)` returning negative, zero, or positive.
    /// @param low      Inclusive start index.
    /// @param high     Exclusive end index (`high >= low`).
    /// @param compare  Three-way comparison against the target key.
    /// @return Half-open range `{first, last}` of matching indices.
    /// @invariant Pure; zero allocation.
    template <class Compare>
    GL_FORCEINLINE std::pair<int32_t, int32_t> joinEqualRange(int32_t low, int32_t high, Compare&& compare) {
        const int32_t searchEnd = high;
        while (low < high) {
            const int32_t mid = low + (high - low) / 2;
            if (compare(mid) < 0) low = mid + 1;
            else high = mid;
        }
        const int32_t first = low;
        high = searchEnd;
        while (low < high) {
            const int32_t mid = low + (high - low) / 2;
            if (compare(mid) <= 0) low = mid + 1;
            else high = mid;
        }
        return { first, low };
    }

    /// @brief Build one further sort order of a table's rows: by predicate,
    ///        negation, arity and the argument at one position, and optionally
    ///        populate its O(1) argument-range index.
    ///
    /// @details
    /// Fills @p index with row numbers `0..rowCount - 1`, sorted by predicate,
    /// negation, arity, `arg[position]`, then row index. When @p argSlots and
    /// @p slices are both non-null, clears @p argSlots and populates contiguous
    /// `[r, rEnd)` ranges per `(sliceId, arg[position])` in one linear pass.
    ///
    /// @param rows         The table's rows.
    /// @param rowCount     Row count (`>= 0`).
    /// @param position     Argument position (`0 <= position < MAX_ARITY`).
    /// @param index        Caller-allocated output permutation array of length @p rowCount.
    /// @param slices       Optional predicate slice table for building @p argSlots.
    /// @param argSlots     Optional pre-allocated O(1) slot buffer (`argMask + 1` slots).
    /// @param argMask      Power-of-two mask `size - 1` when @p argSlots is provided.
    /// @param rowNonIfIdx  Optional per-row non-`_if_` scope index array for 64-bit scope masks.
    /// @param scopeCount   Number of distinct scopes in @p rowNonIfIdx (`<= 64` enables masks).
    /// @return Nothing.
    /// @see JoinRowOrder, JoinRowTable::bestCandidates.
    inline void buildJoinRowOrder(const JoinRow* rows, int32_t rowCount, int32_t position, int32_t* index,
                                  const JoinPredSliceTable* slices, JoinArgRangeSlot* argSlots,
                                  int32_t argMask, const int16_t* rowNonIfIdx = nullptr,
                                  int32_t scopeCount = 0) {
        assert(rowCount >= 0 && "buildJoinRowOrder: the row count is a count");
        assert(position >= 0 && position < ExecutionParameters::MAX_ARITY
            && "buildJoinRowOrder: the position is an argument position");
        for (int32_t r = 0; r < rowCount; ++r) index[r] = r;
        std::sort(index, index + rowCount, [rows, position](int32_t left, int32_t right) {
            const JoinRow& a = rows[left];
            const JoinRow& b = rows[right];
            if (a.nameId != b.nameId) return a.nameId < b.nameId;
            if (a.negation != b.negation) return a.negation < b.negation;
            if (a.arity != b.arity) return a.arity < b.arity;
            if (a.arg[position] != b.arg[position]) return a.arg[position] < b.arg[position];
            return left < right;
        });
        if (argSlots != nullptr && slices != nullptr) {
            assert(argMask > 0 && ((argMask + 1) & argMask) == 0
                && "buildJoinRowOrder: argMask must be power-of-two minus one");
            std::memset(argSlots, 0, static_cast<std::size_t>(argMask + 1) * sizeof(JoinArgRangeSlot));
            const bool trackScopes = (rowNonIfIdx != nullptr && scopeCount > 0 && scopeCount <= 64);
            for (int32_t sFirst = 0; sFirst < rowCount; ) {
                const JoinRow& rep = rows[index[sFirst]];
                const JoinPredSliceSlot* sl = slices->find(rep.nameId, rep.negation, rep.arity);
                assert(sl != nullptr && sl->first == sFirst && "buildJoinRowOrder: slice table mismatch");
                const int32_t sLast = sl->last;
                if (rep.arity > position) {
                    for (int32_t r = sFirst; r < sLast; ) {
                        const NameId val = rows[index[r]].arg[position];
                        int32_t rEnd = r + 1;
                        while (rEnd < sLast && rows[index[rEnd]].arg[position] == val) ++rEnd;
                        if (val > 0) {
                            uint64_t scopeMask = ~uint64_t{ 0 };
                            if (trackScopes) {
                                scopeMask = 0;
                                for (int32_t j = r; j < rEnd; ++j) {
                                    const int16_t sIdx = rowNonIfIdx[index[j]];
                                    assert(sIdx >= 0 && sIdx < scopeCount
                                        && "buildJoinRowOrder: rowNonIfIdx out of scope range");
                                    scopeMask |= (uint64_t{ 1 } << sIdx);
                                }
                            }
                            const uint64_t k = JoinArgRangeTable::packKey(sl->sliceId, val);
                            int32_t pos = static_cast<int32_t>(
                                JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(argMask));
                            while (argSlots[pos].key != 0) pos = (pos + 1) & argMask;
                            argSlots[pos] = JoinArgRangeSlot{ k, r, rEnd, scopeMask };
                        }
                        r = rEnd;
                    }
                }
                sFirst = sLast;
            }
        }
    }

    /// @brief Build one further sort order of a table's rows without an argument index.
    ///
    /// @details Four-argument convenience wrapper preserving existing callers; forwards to
    ///          the indexed `buildJoinRowOrder` overload with null `slices` / `argSlots`.
    ///
    /// @param rows     The table's rows (read only; nullptr allowed when @p rowCount is 0).
    /// @param rowCount How many rows there are (`>= 0`, asserted).
    /// @param position The argument position the order reads (0 to `MAX_ARITY - 1`, asserted).
    /// @param index    Receives the sorted row numbers; room for @p rowCount entries.
    /// @return Nothing.
    /// @invariant Writes @p index only.
    /// @see JoinRowOrder, JoinRowTable::bestCandidates.
    inline void buildJoinRowOrder(const JoinRow* rows, int32_t rowCount, int32_t position, int32_t* index) {
        buildJoinRowOrder(rows, rowCount, position, index, nullptr, nullptr, 0);
    }

    /// @brief The candidate rows of one atom in one table: a range of row
    ///        numbers, or a range of an order's index.
    ///
    /// @details
    /// With `index` nullptr the candidates are the rows `first` to
    /// `last - 1`; otherwise the rows `index[first]` to `index[last - 1]`.
    struct JoinCandidates {
        const int32_t* index = nullptr;
        int32_t first = 0;
        int32_t last = 0;
        uint64_t scopeMask = ~uint64_t{ 0 };

        /// @brief How many candidates there are.
        /// @return The count.
        int32_t size() const { return last - first; }

        /// @brief The row number of one candidate.
        /// @param i A position from `first` to `last - 1`.
        /// @return The row's number in the table's `rows`.
        int32_t row(int32_t i) const { return index != nullptr ? index[i] : i; }
    };

    /// @brief A sorted array of rows that a join reads.
    ///
    /// @details
    /// The rows are sorted by `rowLess`: predicate, negation, arity, the
    /// arguments, then the source. The candidates of an atom whose leading
    /// arguments are known (fixed names or variables already bound) are then
    /// one index range, found by binary search (`rowsLike`). The table does
    /// not own the rows; the caller keeps them alive and sorted while the
    /// table is used. Reading is allocation-free. It is thread-safe when
    /// every further order is prebuilt; a table with prepared orders sorts
    /// them as it reads and is read by one thread (`JoinRowOrder`).
    struct JoinRowTable {
        const JoinRow* rows = nullptr;
        int32_t rowCount = 0;
        /// The predicate whose positive two-argument atoms hold by
        /// reflexivity when both arguments take one name (the prover's `=`,
        /// D-864); 0 for a table without reflexive
        /// atoms, such as the counterexample filter's fact rows.
        NameId reflexiveNameId = 0;
        /// The next table of a chain, nullptr for the last one. A join over a
        /// chain (`joinDescend`) reads the rows of every table of it as one
        /// row set; each table stays sorted by itself. The block join and the
        /// counterexample filter read one table; the shared-fact intake chains
        /// a block's own rows with the shared anchor facts
        /// (D-868).
        const JoinRowTable* next = nullptr;
        /// The index the visitor of `joinDescend` receives for this table's
        /// first row: a row `r` of this table is reported as `base + r`. The
        /// caller numbers the tables of a chain without overlap.
        int32_t base = 0;
        /// Further sort orders of the rows (`JoinRowOrder`), nullptr for a
        /// table read through its own order alone. A large table whose atoms
        /// often know a later argument but not the first, such as the shared
        /// anchor facts or a block's join rows (`JoinFiring::prepareOrders`),
        /// brings one order per such argument position.
        const JoinRowOrder* orders = nullptr;
        int32_t orderCount = 0;
        /// The largest candidate range of the table's own order that
        /// `bestCandidates` reads as it is, without consulting a further
        /// order. 1 reads every larger range through the orders; a block's
        /// join table, whose orders are sorted when first read, takes
        /// `JoinFiring::kJoinOrderSkipRange`.
        int32_t orderSkipRange = 1;
        /// Optional O(1) slice table over `(nameId, negation, arity)`.
        const JoinPredSliceTable* predSlices = nullptr;
        /// Optional O(1) argument-0 range table over `(sliceId, arg[0])`.
        const JoinArgRangeTable* arg0Index = nullptr;
        /// Optional per-row non-`_if_` scope index array for lazy order-index scope masks.
        const int16_t* rowNonIfIdx = nullptr;
        /// Distinct scope count for `rowNonIfIdx` (`<= 64` enables 64-bit scope-mask pruning).
        int32_t scopeCount = 0;

        /// @brief Compare a row with a probe over predicate, negation, arity
        ///        and the probe's first arguments.
        ///
        /// @details
        /// The source is not compared: a probe describes content only.
        ///
        /// @param row    A row of the table.
        /// @param probe  The values compared with.
        /// @param prefix How many leading arguments of @p probe count.
        /// @return Negative, zero or positive as @p row sorts before, within
        ///         or after the rows that begin like @p probe.
        static int comparePrefix(const JoinRow& row, const JoinRow& probe, int32_t prefix) {
            if (row.nameId != probe.nameId) return row.nameId < probe.nameId ? -1 : 1;
            if (row.negation != probe.negation) return row.negation < probe.negation ? -1 : 1;
            if (row.arity != probe.arity) return row.arity < probe.arity ? -1 : 1;
            for (int32_t k = 0; k < prefix; ++k)
                if (row.arg[k] != probe.arg[k]) return row.arg[k] < probe.arg[k] ? -1 : 1;
            return 0;
        }

        /// @brief Strict weak order of rows: content, then source.
        ///
        /// @details
        /// Content is predicate, negation, arity and every argument; two rows
        /// of equal content are ordered by their source.
        ///
        /// @param left  First row.
        /// @param right Second row.
        /// @return True when @p left sorts before @p right.
        static bool rowLess(const JoinRow& left, const JoinRow& right) {
            const int order = comparePrefix(left, right, right.arity);
            if (order != 0) return order < 0;
            return left.source < right.source;
        }

        /// @brief Whether two rows have equal content (sources not compared).
        ///
        /// @param left  First row.
        /// @param right Second row.
        /// @return True when predicate, negation, arity and arguments agree.
        static bool sameContent(const JoinRow& left, const JoinRow& right) {
            return left.arity == right.arity && comparePrefix(left, right, right.arity) == 0;
        }

        /// @brief Populate a probe row with @p atom's leading known arguments.
        ///
        /// @details Copies predicate, negation, and arity into @p probe and stops at the
        ///          first unbound variable slot. Fixed names with id `0` stay inside the prefix
        ///          so lookups return an empty range.
        ///
        /// @param atom    Atom being probed.
        /// @param binding Current variable bindings (`0` marks unbound).
        /// @param probe   Receives the probe header and known prefix arguments.
        /// @return Length of the known leading argument prefix.
        /// @invariant Pure; writes @p probe only.
        static GL_FORCEINLINE int32_t buildAtomPrefixProbe(const JoinAtom& atom, const NameId* binding,
                                                                JoinRow& probe) noexcept {
            probe.nameId = atom.nameId;
            probe.negation = atom.negation;
            probe.arity = atom.arity;
            int32_t prefix = 0;
            for (; prefix < atom.arity; ++prefix) {
                const int32_t variable = atom.variable[prefix];
                const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[prefix];
                if (variable >= 0 && value == 0) break;
                probe.arg[prefix] = value;
            }
            return prefix;
        }

        /// @brief Binary-search a subrange `[low, high)` for rows matching @p probe over @p prefix arguments.
        ///
        /// @details Delegates directly to `joinEqualRange` over `comparePrefix`, keeping both
        ///          binary-search loops inline and allocation-free on caller-supplied bounds.
        ///
        /// @param probe  Probe predicate, negation, arity, and leading arguments.
        /// @param prefix Number of leading arguments compared.
        /// @param low    Inclusive start row index.
        /// @param high   Exclusive end row index.
        /// @return Half-open range `{first, last}` of matching rows.
        /// @invariant Pure; reads `rows` only.
        GL_FORCEINLINE std::pair<int32_t, int32_t> rowsLikeInRange(const JoinRow& probe, int32_t prefix,
                                                                        int32_t low, int32_t high) const noexcept {
            return joinEqualRange(low, high, [&](int32_t mid) {
                return comparePrefix(rows[mid], probe, prefix);
            });
        }

        /// @brief Narrow a probe range using an already-found predicate slice and optional `arg0Index`.
        ///
        /// @details When @p sliceSlot is non-null, returns immediately for `prefix == 0` and
        ///          consults `arg0Index` for `prefix >= 1` (`prefix == 1` returns directly;
        ///          longer prefixes binary-search inside the `arg0` range).
        ///
        /// @param probe      Probe predicate, negation, arity, and leading arguments.
        /// @param prefix     Number of leading arguments compared.
        /// @param sliceSlot  Matching predicate slice slot, or `nullptr` when unindexed.
        /// @param sliceFirst Inclusive start index when unindexed.
        /// @param sliceLast  Exclusive end index when unindexed.
        /// @return Half-open range `{first, last}` of matching rows.
        /// @invariant Pure; reads table indexes and `rows` only.
        GL_FORCEINLINE std::pair<int32_t, int32_t> rowsLikeInSlice(const JoinRow& probe, int32_t prefix,
                                                                        const JoinPredSliceSlot* sliceSlot,
                                                                        int32_t sliceFirst,
                                                                        int32_t sliceLast) const noexcept {
            int32_t low = sliceFirst;
            int32_t high = sliceLast;
            if (sliceSlot != nullptr) {
                if (prefix == 0) return { low, high };
                if (arg0Index != nullptr && probe.arity >= 1 && prefix >= 1) {
                    const std::pair<int32_t, int32_t> arg0Range = arg0Index->find(sliceSlot->sliceId, probe.arg[0]);
                    if (arg0Range.first >= arg0Range.second) return { 0, 0 };
                    low = arg0Range.first;
                    high = arg0Range.second;
                    if (prefix == 1) return { low, high };
                }
            }
            return rowsLikeInRange(probe, prefix, low, high);
        }

        /// @brief Compare one indexed row against `(atom, value)` at @p position.
        ///
        /// @details Performs a lexicographical three-way comparison over predicate id, negation flag,
        ///          arity, and the argument stored at @p position so secondary-order binary searches
        ///          match `buildJoinRowOrder`'s sorting contract.
        ///
        /// @param row      Candidate row from `rows[order.index[at]]`.
        /// @param atom     Target atom (predicate, negation, arity).
        /// @param position Argument position indexed by the further order.
        /// @param value    Known target argument value at @p position.
        /// @return Negative, zero, or positive as @p row sorts before, at, or after target.
        /// @invariant Pure.
        static GL_FORCEINLINE int compareOrderRow(const JoinRow& row, const JoinAtom& atom,
                                                       int32_t position, NameId value) noexcept {
            if (row.nameId != atom.nameId) return row.nameId < atom.nameId ? -1 : 1;
            if (row.negation != atom.negation) return row.negation < atom.negation ? -1 : 1;
            if (row.arity != atom.arity) return row.arity < atom.arity ? -1 : 1;
            const NameId argument = row.arg[position];
            if (argument != value) return argument < value ? -1 : 1;
            return 0;
        }

        /// @brief The rows that begin like a probe.
        ///
        /// @param probe  Predicate, negation, arity and leading arguments.
        /// @param prefix How many leading arguments of @p probe count; 0 for
        ///               every row of the predicate, negation and arity.
        /// @return The half-open index range of those rows in `rows`.
        std::pair<int32_t, int32_t> rowsLike(const JoinRow& probe, int32_t prefix) const {
            if (predSlices != nullptr) {
                const JoinPredSliceSlot* sliceSlot = predSlices->find(probe.nameId, probe.negation, probe.arity);
                if (sliceSlot == nullptr) return { 0, 0 };
                return rowsLikeInSlice(probe, prefix, sliceSlot, sliceSlot->first, sliceSlot->last);
            }
            return rowsLikeInRange(probe, prefix, 0, rowCount);
        }

        /// @brief Whether the table holds a row of the given content.
        ///
        /// @param row The content to look for (its source is ignored).
        /// @return True when some row has that content.
        bool holds(const JoinRow& row) const {
            const std::pair<int32_t, int32_t> range = rowsLike(row, row.arity);
            return range.first < range.second;
        }

        /// @brief The candidate rows of an atom under the bindings so far.
        ///
        /// @details
        /// The atom's leading arguments that are fixed names or bound
        /// variables narrow the rows of its predicate to one range; the first
        /// unbound variable ends the known prefix. A fixed name the rows' name
        /// map does not hold has id 0, below every row's id, so the range is
        /// then empty, as it must be.
        ///
        /// @param atom    The atom.
        /// @param binding The variables' values so far (0: not bound).
        /// @return The half-open index range of the candidates.
        std::pair<int32_t, int32_t> candidates(const JoinAtom& atom, const NameId* binding) const {
            JoinRow probe;
            const int32_t prefix = buildAtomPrefixProbe(atom, binding, probe);
            return rowsLike(probe, prefix);
        }

        /// @brief Compare a row's argument slice against known prefix arguments.
        ///
        /// @details Assumes the caller has already constrained the search range to a
        ///          single `(nameId, negation, arity)` predicate slice (and optionally
        ///          to `arg[0] == prefixArgs[0]` when @p startK is `1`), avoiding repeated
        ///          header comparisons during binary search.
        ///
        /// @param row        Row within the predicate slice.
        /// @param prefixArgs Leading known argument identifiers (`0..prefix - 1` valid).
        /// @param startK     First argument position to compare (`0` or `1`).
        /// @param prefix     Exclusive end argument position to compare.
        /// @return Negative, zero, or positive as @p row sorts before, within, or after @p prefixArgs.
        /// @invariant Pure; reads @p row and @p prefixArgs only.
        static int compareArgs(const JoinRow& row, const NameId* prefixArgs,
                               int32_t startK, int32_t prefix) noexcept {
            for (int32_t k = startK; k < prefix; ++k) {
                if (row.arg[k] != prefixArgs[k]) return row.arg[k] < prefixArgs[k] ? -1 : 1;
            }
            return 0;
        }

        /// @brief Narrow a pre-resolved predicate slice by an atom's leading known arguments.
        ///
        /// @details Avoids re-probing `predSlices` and avoids zero-initializing a full
        ///          `JoinRow` probe. Uses `arg0Index` when present for `prefix >= 1`,
        ///          checks slice/range endpoints in O(1), and skips the upper-bound binary
        ///          search on misses and unique hits.
        ///
        /// @param atom    The atom to narrow.
        /// @param binding Current variable bindings (`0`: unbound).
        /// @param sl      Pre-resolved predicate slice slot, or `nullptr` when absent.
        /// @return Half-open candidate row range `{first, last}` (`{0, 0}` when empty).
        /// @invariant Pure; reads the table, slice slot, and binding only.
        /// @see bestCandidatesWithSlice, compareArgs.
        std::pair<int32_t, int32_t> candidatesWithSlice(const JoinAtom& atom, const NameId* binding,
                                                        const JoinPredSliceSlot* sl) const noexcept {
            if (sl == nullptr || sl->first >= sl->last) return { 0, 0 };
            NameId prefixArgs[ExecutionParameters::MAX_ARITY];
            int32_t prefix = 0;
            for (; prefix < atom.arity; ++prefix) {
                const int32_t variable = atom.variable[prefix];
                const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[prefix];
                if (variable >= 0 && value == 0) break;
                prefixArgs[prefix] = value;
            }
            if (prefix == 0) return { sl->first, sl->last };
            int32_t low = sl->first;
            int32_t high = sl->last;
            int32_t startK = 0;
            if (arg0Index != nullptr && arg0Index->slots != nullptr && atom.arity >= 1) {
                const std::pair<int32_t, int32_t> r0 = arg0Index->find(sl->sliceId, prefixArgs[0]);
                if (r0.first >= r0.second) return { 0, 0 };
                if (prefix == 1) return r0;
                low = r0.first;
                high = r0.second;
                startK = 1;
            }
            const int cmpFirst = compareArgs(rows[low], prefixArgs, startK, prefix);
            if (cmpFirst > 0) return { 0, 0 };
            const int cmpLast = compareArgs(rows[high - 1], prefixArgs, startK, prefix);
            if (cmpLast < 0) return { 0, 0 };
            if (cmpFirst == 0 && cmpLast == 0) return { low, high };
            const int32_t searchEnd = high;
            while (low < high) {
                const int32_t mid = low + (high - low) / 2;
                if (compareArgs(rows[mid], prefixArgs, startK, prefix) < 0) low = mid + 1;
                else high = mid;
            }
            const int32_t first = low;
            if (first == searchEnd || compareArgs(rows[first], prefixArgs, startK, prefix) != 0)
                return { 0, 0 };
            if (first + 1 == searchEnd || compareArgs(rows[first + 1], prefixArgs, startK, prefix) != 0)
                return { first, first + 1 };
            low = first + 2;
            high = searchEnd;
            while (low < high) {
                const int32_t mid = low + (high - low) / 2;
                if (compareArgs(rows[mid], prefixArgs, startK, prefix) <= 0) low = mid + 1;
                else high = mid;
            }
            return { first, low };
        }

        /// @brief The fewest candidate rows of an atom using an optional pre-resolved predicate slice.
        ///
        /// @details When `predSlices` carries slots, resolves @p sl only if @p sliceKnown is false
        ///          and narrows the table's own order via `candidatesWithSlice`, skipping the
        ///          further orders on empty ranges or ranges of at most `orderSkipRange`. Falls
        ///          back to `rowsLike` when `predSlices` is absent. Whether a further order is
        ///          read still depends only on the table, the atom, and the binding (I-406, D-902).
        ///
        /// @param atom       The atom.
        /// @param binding    The variables' values so far (`0`: not bound).
        /// @param sl         Pre-resolved predicate slice slot (read when @p sliceKnown is true).
        /// @param sliceKnown       True when @p sl was already resolved against `predSlices`.
        /// @param allowedNonIfMask Optional 64-bit bitmask of non-`_if_` scope indices compatible
        ///                         with the current join prefix (`~0ULL` disables scope pruning).
        /// @return The narrowest candidate set found (empty if incompatible with @p allowedNonIfMask).
        /// @invariant Reads the table and binding; writes only `index` and `built` of a prepared order it reads.
        /// @see bestCandidates, candidatesWithSlice.
        JoinCandidates bestCandidatesWithSlice(const JoinAtom& atom, const NameId* binding,
                                               const JoinPredSliceSlot* sl, bool sliceKnown,
                                               uint64_t allowedNonIfMask = ~uint64_t{ 0 }) const {
            int32_t sliceFirst = 0;
            int32_t sliceLast = rowCount;
            const bool haveSlices = (predSlices != nullptr && predSlices->slots != nullptr);
            int32_t prefix = 0;
            JoinCandidates best;
            if (haveSlices) {
                if (!sliceKnown) sl = predSlices->find(atom.nameId, atom.negation, atom.arity);
                if (sl == nullptr || (sl->nonIfScopeMask & allowedNonIfMask) == 0)
                    return JoinCandidates{};
                sliceFirst = sl->first;
                sliceLast = sl->last;
                best.scopeMask = sl->nonIfScopeMask;
                NameId prefixArgs[ExecutionParameters::MAX_ARITY];
                for (; prefix < atom.arity; ++prefix) {
                    const int32_t variable = atom.variable[prefix];
                    const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[prefix];
                    if (variable >= 0 && value == 0) break;
                    prefixArgs[prefix] = value;
                }
                if (prefix == 0) {
                    best.first = sliceFirst;
                    best.last = sliceLast;
                } else if (arg0Index != nullptr && arg0Index->slots != nullptr && atom.arity >= 1) {
                    const JoinArgRangeSlot* slot0 = arg0Index->findSlot(sl->sliceId, prefixArgs[0]);
                    if (slot0 == nullptr || (slot0->nonIfScopeMask & allowedNonIfMask) == 0)
                        return JoinCandidates{};
                    best.scopeMask = slot0->nonIfScopeMask;
                    if (prefix == 1) {
                        best.first = slot0->first;
                        best.last = slot0->last;
                    } else {
                        int32_t low = slot0->first;
                        int32_t high = slot0->last;
                        const int cmpFirst = compareArgs(rows[low], prefixArgs, 1, prefix);
                        if (cmpFirst > 0) return JoinCandidates{};
                        const int cmpLast = compareArgs(rows[high - 1], prefixArgs, 1, prefix);
                        if (cmpLast < 0) return JoinCandidates{};
                        if (cmpFirst == 0 && cmpLast == 0) {
                            best.first = low;
                            best.last = high;
                        } else {
                            const int32_t searchEnd = high;
                            while (low < high) {
                                const int32_t mid = low + (high - low) / 2;
                                if (compareArgs(rows[mid], prefixArgs, 1, prefix) < 0) low = mid + 1;
                                else high = mid;
                            }
                            const int32_t first = low;
                            if (first == searchEnd || compareArgs(rows[first], prefixArgs, 1, prefix) != 0)
                                return JoinCandidates{};
                            if (first + 1 == searchEnd || compareArgs(rows[first + 1], prefixArgs, 1, prefix) != 0) {
                                best.first = first;
                                best.last = first + 1;
                            } else {
                                low = first + 2;
                                high = searchEnd;
                                while (low < high) {
                                    const int32_t mid = low + (high - low) / 2;
                                    if (compareArgs(rows[mid], prefixArgs, 1, prefix) <= 0) low = mid + 1;
                                    else high = mid;
                                }
                                best.first = first;
                                best.last = low;
                            }
                        }
                    }
                } else {
                    const std::pair<int32_t, int32_t> own = candidatesWithSlice(atom, binding, sl);
                    best.first = own.first;
                    best.last = own.second;
                }
                if (best.first == best.last || orderCount == 0 || best.size() <= orderSkipRange)
                    return best;
            } else {
                JoinRow probe;
                probe.nameId = atom.nameId;
                probe.negation = atom.negation;
                probe.arity = atom.arity;
                for (; prefix < atom.arity; ++prefix) {
                    const int32_t variable = atom.variable[prefix];
                    const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[prefix];
                    if (variable >= 0 && value == 0) break;
                    probe.arg[prefix] = value;
                }
                const std::pair<int32_t, int32_t> own = rowsLike(probe, prefix);
                best.first = own.first;
                best.last = own.second;
                if (orderCount == 0 || best.size() <= orderSkipRange) return best;
            }
            for (int32_t o = 0; o < orderCount; ++o) {
                const JoinRowOrder& order = orders[o];
                if (order.position < prefix || order.position >= atom.arity) continue;
                const int32_t variable = atom.variable[order.position];
                const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[order.position];
                if (variable >= 0 && value == 0) continue;
                if (!order.built) {
                    RT_SCOPE_HERE("JOIN_SORT_ORDER");
                    buildJoinRowOrder(rows, rowCount, order.position, order.index,
                                      predSlices, order.argSlots, order.argMask,
                                      rowNonIfIdx, scopeCount);
                    order.built = true;
                }
                if (order.argSlots != nullptr && sl != nullptr) {
                    const JoinArgRangeSlot* slotO =
                        JoinArgRangeTable{ order.argSlots, order.argMask }.findSlot(sl->sliceId, value);
                    if (slotO == nullptr || (slotO->nonIfScopeMask & allowedNonIfMask) == 0)
                        return JoinCandidates{};
                    const uint64_t narrowedMask = best.scopeMask & slotO->nonIfScopeMask;
                    if ((narrowedMask & allowedNonIfMask) == 0) return JoinCandidates{};
                    best.scopeMask = narrowedMask;
                    if (slotO->last - slotO->first < best.size()) {
                        best.index = order.index;
                        best.first = slotO->first;
                        best.last = slotO->last;
                    }
                    continue;
                }
                const std::pair<int32_t, int32_t> orderedRange =
                    joinEqualRange(sliceFirst, sliceLast, [&](int32_t at) {
                        return compareOrderRow(rows[order.index[at]], atom, order.position, value);
                    });
                if (orderedRange.second - orderedRange.first < best.size()) {
                    best.index = order.index;
                    best.first = orderedRange.first;
                    best.last = orderedRange.second;
                }
            }
            return best;
        }

        /// @brief The fewest candidate rows of an atom under the bindings so
        ///        far, over the table's own order and its further orders.
        ///
        /// @details
        /// Forwards directly to `bestCandidatesWithSlice` without a pre-resolved
        /// slice slot.
        ///
        /// @param atom    The atom.
        /// @param binding          The variables' values so far (0: not bound).
        /// @param allowedNonIfMask Optional 64-bit bitmask of non-`_if_` scope indices compatible
        ///                         with the current join prefix (`~0ULL` disables scope pruning).
        /// @return The candidates (empty if incompatible with @p allowedNonIfMask).
        /// @invariant Reads the table and the binding; writes only the index
        ///            and the `built` flag of a prepared order it reads.
        /// @see JoinRowOrder, joinChainCandidates, bestCandidatesWithSlice.
        JoinCandidates bestCandidates(const JoinAtom& atom, const NameId* binding,
                                      uint64_t allowedNonIfMask = ~uint64_t{ 0 }) const {
            return bestCandidatesWithSlice(atom, binding, nullptr, false, allowedNonIfMask);
        }
    };

    /// @brief Open-addressed O(1) lookup table from exact `JoinRow` content to `[first, last)`.
    struct JoinExactRowTable {
        const JoinExactRowSlot* slots = nullptr;
        const JoinRow* rows = nullptr;
        int32_t mask = 0;

        /// @brief Hash a `JoinRow` by predicate, negation, arity, and arguments.
        /// @details Remaps zero to `1` so empty slot `0` stays distinct.
        /// @param r Row content to hash (`source` ignored).
        /// @return Guaranteed nonzero 64-bit hash value.
        static uint64_t hashRow(const JoinRow& r) noexcept {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(r.nameId)) << 32)
                ^ (static_cast<uint64_t>(r.negation != 0 ? 1u : 0u) << 16)
                ^ static_cast<uint64_t>(r.arity);
            h = JoinPredSliceTable::mixKey(h);
            for (int32_t a = 0; a < r.arity; ++a) {
                h = JoinPredSliceTable::mixKey(
                    h ^ static_cast<uint64_t>(static_cast<uint32_t>(r.arg[a])));
            }
            return h != 0 ? h : 1ULL;
        }

        /// @brief Look up `[first, last)` of rows with exact content matching @p probe.
        /// @details Verifies full content with `JoinRowTable::sameContent` against hash collisions.
        /// @param probe Row content to probe.
        /// @return Half-open range `{first, last}`, or `{0, 0}` when absent.
        std::pair<int32_t, int32_t> find(const JoinRow& probe) const noexcept {
            if (slots == nullptr || rows == nullptr || probe.nameId <= 0) return { 0, 0 };
            const uint64_t h = hashRow(probe);
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(mask));
            while (slots[pos].hash != 0) {
                if (slots[pos].hash == h && JoinRowTable::sameContent(rows[slots[pos].first], probe))
                    return { slots[pos].first, slots[pos].last };
                pos = (pos + 1) & mask;
            }
            return { 0, 0 };
        }
    };

    /// @brief The most tables one chain of `JoinRowTable` may hold.
    constexpr int32_t kMaxJoinTables = 3;

    /// @brief The candidate rows of one atom in every table of a chain.
    ///
    /// @details
    /// `range[k]` holds the candidates in the chain's k-th table
    /// (`JoinRowTable::bestCandidates`), empty for a table the chain does not
    /// have; `size` is the number of candidates over the whole chain.
    struct JoinChainCandidates {
        JoinCandidates range[kMaxJoinTables];
        int32_t size = 0;
    };

    /// @brief The candidate rows of an atom under the bindings so far, in
    ///        every table of a chain.
    ///
    /// @details
    /// Asks each table of the chain that starts at @p table for its fewest
    /// candidates (`JoinRowTable::bestCandidates`). A chain holds at most
    /// `kMaxJoinTables` tables (asserted).
    ///
    /// @param table            The first table of the chain.
    /// @param atom             The atom.
    /// @param binding          The variables' values so far (0: not bound).
    /// @param allowedNonIfMask Optional 64-bit scope-compatibility bitmask (`~0ULL` disables pruning).
    /// @return The ranges per table and their total size.
    /// @invariant Pure; reads the tables and the binding only.
    /// @see JoinRowTable::bestCandidates, joinDescend.
    inline JoinChainCandidates joinChainCandidates(const JoinRowTable& table, const JoinAtom& atom,
                                                   const NameId* binding,
                                                   uint64_t allowedNonIfMask = ~uint64_t{ 0 }) {
        JoinChainCandidates out;
        int32_t k = 0;
        for (const JoinRowTable* t = &table; t != nullptr; t = t->next, ++k) {
            assert(k < kMaxJoinTables && "joinChainCandidates: a chain holds at most kMaxJoinTables tables");
            out.range[k] = t->bestCandidates(atom, binding, allowedNonIfMask);
            out.size += out.range[k].size();
        }
        return out;
    }

    /// @brief The mark of a predicate that some seed row carries positively.
    constexpr uint8_t kJoinSeedPositive = 1;
    /// @brief The mark of a predicate that some seed row carries negated.
    constexpr uint8_t kJoinSeedNegated = 2;

    /// @brief Mark the predicates of a batch's seed rows in a rule store's
    ///        name space.
    ///
    /// @details
    /// A seeded join binds one premise of a rule to a seed row, so a rule
    /// whose premises carry no predicate of any seed row, with that row's
    /// negation, has no binding in the batch. The marks let the caller skip
    /// such a rule before it reads it (`joinPremiseSeeded`). @p translate maps
    /// a seed row's predicate id to its id in the rule store's name space and
    /// answers 0 for a predicate that name space does not hold. The seed rows
    /// are sorted, so a run of one predicate and negation is translated once.
    ///
    /// @tparam Translate Callable `NameId(NameId)`.
    /// @param seeds     The seed rows, sorted by `JoinRowTable::rowLess`.
    /// @param seedCount How many seed rows there are.
    /// @param translate Maps a seed predicate into the rule store's names.
    /// @param marks     One byte per name id of the rule store, zeroed by the
    ///                  caller; receives `kJoinSeedPositive` and
    ///                  `kJoinSeedNegated`. Marks of several seed sets may be
    ///                  gathered in one array.
    /// @param markCount The length of @p marks; every translated id is below
    ///                  it (asserted).
    /// @return Nothing.
    /// @invariant Writes @p marks only.
    /// @see joinPremiseSeeded.
    template <class Translate>
    void joinMarkSeedPredicates(const JoinRow* seeds, int32_t seedCount, Translate&& translate,
                                uint8_t* marks, int32_t markCount) {
        for (int32_t r = 0; r < seedCount; ++r) {
            if (r > 0 && seeds[r].nameId == seeds[r - 1].nameId
                && seeds[r].negation == seeds[r - 1].negation) continue;
            const NameId target = translate(seeds[r].nameId);
            if (target == 0) continue;
            assert(target > 0 && target < markCount
                && "joinMarkSeedPredicates: a translated predicate id outside the marks");
            marks[target] = static_cast<uint8_t>(
                marks[target] | (seeds[r].negation != 0 ? kJoinSeedNegated : kJoinSeedPositive));
        }
    }

    /// @brief Whether some seed row carries a premise's predicate and
    ///        negation.
    ///
    /// @param premise   A premise in the name space of the marks.
    /// @param marks     The marks of `joinMarkSeedPredicates`.
    /// @param markCount The length of @p marks (the premise's predicate id is
    ///                  below it, asserted).
    /// @return True when a seeded join may bind the premise to a seed row.
    /// @invariant Pure.
    /// @see joinMarkSeedPredicates.
    inline bool joinPremiseSeeded(const JoinAtom& premise, const uint8_t* marks, int32_t markCount) {
        assert(premise.nameId >= 0 && premise.nameId < markCount
            && "joinPremiseSeeded: a premise predicate id outside the marks");
        (void)markCount;
        return (marks[premise.nameId] & (premise.negation != 0 ? kJoinSeedNegated : kJoinSeedPositive)) != 0;
    }

    /// @brief The distinct-values rule of a restricted join, for one rule.
    ///
    /// @details
    /// A join that binds distinct values gives every variable of a rule a
    /// value that no other variable of the rule holds and that is none of the
    /// fixed names of the rule's premises, and gives no row to two premises.
    /// These are the bindings a request key of the hash engine can meet: the
    /// key numbers the names of a request by first appearance, so two
    /// variables never take one name and a variable never takes a name the
    /// rule fixes. `fixedNames` are the fixed names of the rule's premises in
    /// the rows' names (an id 0, a name the rows do not hold, equals no
    /// value); `variableCount` is how many variables the rule's premises
    /// number. A null pointer where a `JoinDistinct` is taken means the free
    /// join: two variables may take one value, a variable may take any name
    /// and one row may fill two premises.
    struct JoinDistinct {
        const NameId* fixedNames = nullptr;
        int32_t fixedCount = 0;
        int32_t variableCount = 0;
        uint64_t fixedBloom = ~uint64_t{ 0 };

        /// @brief Compute the 64-bit Bloom filter mask for one fixed or candidate `NameId`.
        ///
        /// @details Maps `value` modulo 64 onto a single bit so `joinValueIsNew` skips
        ///          linear scanning of `fixedNames` whenever the bit is clear.
        ///
        /// @param value Identifier to map.
        /// @return Single-bit 64-bit mask.
        /// @invariant Pure; no allocation.
        static uint64_t bloomBit(NameId value) noexcept {
            return uint64_t{ 1 } << (static_cast<uint32_t>(value) & 63u);
        }
    };

    /// @brief Whether a value is new for a rule under the distinct-values
    ///        rule.
    ///
    /// @details
    /// A value is new when no variable of the rule holds it and it is none
    /// of the fixed names of the rule's premises. The variables read are the
    /// rule's own, numbers 0 to `variableCount` - 1; an unbound variable
    /// holds 0, which is no value. Skips the `fixedNames` scan when
    /// `fixedCount == 0` or `fixedBloom` lacks `bloomBit(value)`.
    ///
    /// @param distinct The rule's fixed names, variable count, and Bloom mask.
    /// @param binding  The variables' values (0: not bound).
    /// @param value    The value a variable is about to take (nonzero,
    ///                 asserted).
    /// @return True when a variable of the rule may take the value.
    /// @invariant Pure; reads the binding and the fixed names only.
    /// @see JoinDistinct, joinBindAtom.
    inline bool joinValueIsNew(const JoinDistinct& distinct, const NameId* binding, NameId value) {
        assert(value != 0 && "joinValueIsNew: a row argument is a name");
        if (distinct.fixedCount > 0 && (distinct.fixedBloom & JoinDistinct::bloomBit(value)) != 0) {
            for (int32_t f = 0; f < distinct.fixedCount; ++f)
                if (distinct.fixedNames[f] == value) return false;
        }
        for (int32_t v = 0; v < distinct.variableCount; ++v)
            if (binding[v] == value) return false;
        return true;
    }

    /// @brief Whether another matched premise already holds a row.
    ///
    /// @details
    /// Under the distinct-values rule no row fills two premises. The premise
    /// being matched is left out: its own entry of @p rowOf is not yet valid.
    ///
    /// @param premiseCount How many premises the rule has.
    /// @param matched      Per premise, whether it is matched.
    /// @param rowOf        Per premise, the index of its row; valid for the
    ///                     matched premises.
    /// @param self         The premise being matched.
    /// @param row          The row offered to it.
    /// @return True when a matched premise other than @p self holds @p row.
    /// @invariant Pure.
    /// @see JoinDistinct, joinDescend.
    inline bool joinRowTaken(int32_t premiseCount, const bool* matched, const int32_t* rowOf,
                             int32_t self, int32_t row) {
        for (int32_t q = 0; q < premiseCount; ++q)
            if (q != self && matched[q] && rowOf[q] == row) return true;
        return false;
    }

    /// @brief Clear every variable recorded in @p bound and reset @p boundCount to zero.
    ///
    /// @details Restores `binding[bound[k]] = 0` for `0 <= k < boundCount` in place.
    ///
    /// @param binding    Variable binding array updated in place.
    /// @param bound      Variable indices bound by the current step.
    /// @param boundCount Number of active entries in @p bound; reset to `0`.
    /// @return Nothing.
    /// @invariant Zero allocation; inline hot-path primitive.
    GL_FORCEINLINE void joinUnbindVariables(NameId* binding, const int32_t* bound,
                                                 int32_t& boundCount) noexcept {
        for (int32_t index = 0; index < boundCount; ++index) binding[bound[index]] = 0;
        boundCount = 0;
    }

    /// @brief Test whether @p atom is a positive binary atom of @p table's reflexive predicate.
    ///
    /// @details Guards both reflexive candidate lookup and open-premise deferral so tables without
    ///          a reflexive predicate (`reflexiveNameId == 0`) or negated/non-binary atoms exit early.
    ///
    /// @param table Row table supplying `reflexiveNameId`.
    /// @param atom  Candidate premise atom.
    /// @return True when `table.reflexiveNameId != 0`, predicate matches, positive, and binary.
    /// @invariant Pure.
    GL_FORCEINLINE bool joinIsReflexiveEqualityAtom(const JoinRowTable& table, const JoinAtom& atom) noexcept {
        return table.reflexiveNameId != 0 && atom.nameId == table.reflexiveNameId
            && atom.negation == 0 && atom.arity == 2;
    }

    /// @brief Bind any unbound variable sides of a two-argument reflexive equality atom to @p reflexiveValue.
    ///
    /// @details Iterates both argument slots of @p atom, assigns @p reflexiveValue to every unbound
    ///          variable not already bound earlier in the loop, and records newly bound indices in
    ///          @p bound so callers restore them uniformly via `joinUnbindVariables`.
    ///
    /// @param atom           Positive binary equality atom.
    /// @param reflexiveValue Nonzero value taken by both sides.
    /// @param binding        Variable binding array updated in place.
    /// @param bound          Receives variable indices newly bound here.
    /// @param boundCount     Receives number of variables newly bound here.
    /// @return Nothing.
    /// @invariant Pure over caller-provided arrays; zero allocation.
    GL_FORCEINLINE void joinBindReflexiveSides(const JoinAtom& atom, NameId reflexiveValue,
                                                    NameId* binding, int32_t* bound,
                                                    int32_t& boundCount) noexcept {
        boundCount = 0;
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t variable = atom.variable[side];
            if (variable >= 0 && binding[variable] == 0) {
                binding[variable] = reflexiveValue;
                bound[boundCount++] = variable;
            }
        }
    }

    /// @brief Compare a candidate unmatched premise against the current best minimum-remaining-values choice.
    ///
    /// @details Prefers any non-open premise over an open reflexive premise, then smaller candidate count.
    ///
    /// @param chosen     Index of the current best premise (`< 0` when none chosen yet).
    /// @param chosenOpen Whether the current best premise is open reflexive.
    /// @param chosenSize Candidate count of the current best premise.
    /// @param open       Whether the candidate premise is open reflexive.
    /// @param size       Candidate count of the candidate premise.
    /// @return True when the candidate premise replaces the current best choice.
    /// @invariant Pure.
    GL_FORCEINLINE bool joinIsBetterPremiseChoice(int32_t chosen, bool chosenOpen, int32_t chosenSize,
                                                       bool open, int32_t size) noexcept {
        return chosen < 0 || (chosenOpen && !open) || (chosenOpen == open && size < chosenSize);
    }

    /// @brief Bind one atom to one row, if the row fits it.
    ///
    /// @details
    /// A row fits when every fixed name of the atom equals the row's argument
    /// at its slot and every bound variable's value equals the row's argument.
    /// The row's arguments at the atom's unbound variables are bound. In the
    /// free join (@p distinct null) two variables may take one value, and a
    /// variable may take any name. Under the distinct-values rule a row that
    /// would give a variable a value another variable of the rule holds, or
    /// a fixed name of the rule's premises, does not fit (`joinValueIsNew`).
    /// The variables bound here are listed in @p bound so that the caller can
    /// unbind them. On a mismatch everything bound so far is unbound again.
    /// The row's predicate, negation and arity are not compared: the caller
    /// takes the row from the atom's own range.
    ///
    /// @param atom       The atom.
    /// @param row        The row.
    /// @param binding    The variables' values (0: not bound); updated.
    /// @param bound      Receives the variables bound by this call.
    /// @param boundCount Receives how many variables were bound.
    /// @param distinct   The rule's distinct-values rule; null for the free
    ///                   join.
    /// @return True when the row fits; @p binding then holds its values.
    inline bool joinBindAtom(const JoinAtom& atom, const JoinRow& row, NameId* binding,
                             int32_t* bound, int32_t& boundCount,
                             const JoinDistinct* distinct = nullptr) {
        boundCount = 0;
        if (distinct != nullptr) {
            for (int32_t a = 0; a < atom.arity; ++a) {
                const int32_t variable = atom.variable[a];
                if (variable < 0) {
                    if (atom.fixedId[a] != row.arg[a]) return false;
                } else {
                    const NameId cur = binding[variable];
                    if (cur != 0 && cur != row.arg[a]) return false;
                }
            }
            for (int32_t a = 0; a < atom.arity; ++a) {
                const int32_t variable = atom.variable[a];
                if (variable < 0) continue;
                const NameId cur = binding[variable];
                if (cur == 0) {
                    if (!joinValueIsNew(*distinct, binding, row.arg[a])) {
                        for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                        boundCount = 0;
                        return false;
                    }
                    binding[variable] = row.arg[a];
                    bound[boundCount++] = variable;
                } else if (cur != row.arg[a]) {
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                    boundCount = 0;
                    return false;
                }
            }
            return true;
        }
        for (int32_t a = 0; a < atom.arity; ++a) {
            const int32_t variable = atom.variable[a];
            if (variable < 0) {
                if (atom.fixedId[a] != row.arg[a]) {
                    joinUnbindVariables(binding, bound, boundCount);
                    return false;
                }
            } else if (binding[variable] == 0) {
                binding[variable] = row.arg[a];
                bound[boundCount++] = variable;
            } else if (binding[variable] != row.arg[a]) {
                joinUnbindVariables(binding, bound, boundCount);
                return false;
            }
        }
        return true;
    }

    /// @brief The row an atom names under a binding.
    ///
    /// @details
    /// The row carries the atom's predicate, negation and arity. Each
    /// argument is the atom's fixed name there, or the value its variable
    /// holds in @p binding. An argument without a value, an unbound variable
    /// or a fixed name the rows' name map does not hold, is 0; no row carries
    /// id 0, so a table holds no row that has such an argument
    /// (`JoinRowTable::holds`). The row's `source` is 0. A caller asks with
    /// it whether a rule's head under a complete binding is a row, or, with
    /// the negation turned, whether its opposite is.
    ///
    /// @param atom    The atom.
    /// @param binding The variables' values (0: not bound); every variable
    ///                number of @p atom indexes it.
    /// @return The atom's row under the binding.
    /// @invariant Pure; reads the atom and the binding only.
    /// @see joinBindAtom, JoinRowTable::holds.
    inline JoinRow joinAtomRow(const JoinAtom& atom, const NameId* binding) {
        JoinRow row;
        row.nameId = atom.nameId;
        row.negation = atom.negation;
        row.arity = atom.arity;
        for (int32_t a = 0; a < atom.arity; ++a)
            row.arg[a] = atom.variable[a] >= 0 ? binding[atom.variable[a]] : atom.fixedId[a];
        return row;
    }

    /// @brief The row index that stands for a premise holding by reflexivity.
    ///
    /// @details
    /// `joinDescend` hands it to the visitor in place of a row index when a
    /// positive equality premise holds because both its arguments take one
    /// name (`joinReflexiveValue`); no row of the table carries it.
    constexpr int32_t kJoinReflexiveRow = -2;

    /// @brief Whether an atom can hold by reflexivity under the bindings, and
    ///        the name its two arguments then take.
    ///
    /// @details
    /// Only a positive two-argument atom of the table's reflexive predicate
    /// (`JoinRowTable::reflexiveNameId`) qualifies. Its arguments are read as
    /// a fixed name or a variable's value. Both known and equal: the atom
    /// holds at that name. One known: the other side, an unbound variable,
    /// takes the known name. Both unbound, both known but different, or a
    /// fixed name the rows' name map does not hold (id 0): no reflexive
    /// candidate. A table whose reflexive predicate is 0 has none.
    ///
    /// @param table   The rows (only `reflexiveNameId` is read).
    /// @param atom    The premise.
    /// @param binding The variables' values (0: not bound).
    /// @param value   Receives the name both arguments take.
    /// @return True when the atom has the reflexive candidate.
    /// @invariant Pure; reads the binding only.
    inline bool joinReflexiveValue(const JoinRowTable& table, const JoinAtom& atom,
                                   const NameId* binding, NameId& value) {
        if (!joinIsReflexiveEqualityAtom(table, atom)) return false;
        NameId side[2] = { 0, 0 };
        for (int32_t a = 0; a < 2; ++a) {
            if (atom.variable[a] < 0) {
                if (atom.fixedId[a] == 0) return false;
                side[a] = atom.fixedId[a];
            } else {
                side[a] = binding[atom.variable[a]];
            }
        }
        if (side[0] != 0 && side[1] != 0) {
            if (side[0] != side[1]) return false;
            value = side[0];
            return true;
        }
        if (side[0] == 0 && side[1] == 0) return false;
        value = side[0] != 0 ? side[0] : side[1];
        return true;
    }

    /// @brief Whether an atom may still hold by reflexivity once one of its
    ///        sides is bound.
    ///
    /// @details
    /// A positive two-argument atom of the table's reflexive predicate whose
    /// two arguments are unbound variables is open: no reflexive candidate
    /// exists yet (`joinReflexiveValue`), but one appears as soon as another
    /// premise binds one of its variables. `joinDescend` matches an open
    /// premise only when every unmatched premise is open, so that no
    /// reflexive binding is lost. A table whose reflexive predicate is 0 has
    /// no open atom.
    ///
    /// @param table   The rows (only `reflexiveNameId` is read).
    /// @param atom    The premise.
    /// @param binding The variables' values (0: not bound).
    /// @return True when the atom is open.
    /// @invariant Pure; reads the binding only.
    /// @see joinReflexiveValue, joinDescend.
    inline bool joinReflexiveOpen(const JoinRowTable& table, const JoinAtom& atom, const NameId* binding) {
        if (!joinIsReflexiveEqualityAtom(table, atom)) return false;
        return atom.variable[0] >= 0 && atom.variable[1] >= 0
            && binding[atom.variable[0]] == 0 && binding[atom.variable[1]] == 0;
    }

    /// @brief Compile-time trait detecting whether @p Visitor exposes `allowedScopeMaskAt(int32_t)`.
    /// @details Enables 64-bit scope-compatibility pruning in `JoinRowTable::bestCandidates`
    ///          without imposing extra methods on visitors that do not track scopes.
    /// @tparam Visitor Join visitor type.
    template <class Visitor, class = void>
    struct JoinVisitorHasScopeMask : std::false_type {};

    template <class Visitor>
    struct JoinVisitorHasScopeMask<
        Visitor, std::void_t<decltype(std::declval<const Visitor&>().allowedScopeMaskAt(int32_t{}))>>
        : std::true_type {};

    /// @brief Query @p visitor's 64-bit allowed non-`_if_` scope mask at depth @p curDone.
    /// @details Dispatches via `if constexpr` to `visitor.allowedScopeMaskAt(curDone)` when
    ///          available, or returns `~0ULL` when the visitor does not provide scope masks.
    /// @tparam Visitor Join visitor type.
    /// @param visitor Active join visitor.
    /// @param curDone Number of already-matched premises.
    /// @return 64-bit non-`_if_` scope compatibility bitmask (`~0ULL` = unrestricted).
    template <class Visitor>
    inline uint64_t joinVisitorAllowedScopeMask(const Visitor& visitor, int32_t curDone) noexcept {
        if constexpr (JoinVisitorHasScopeMask<Visitor>::value) {
            return visitor.allowedScopeMaskAt(curDone);
        } else {
            (void)visitor;
            (void)curDone;
            return ~uint64_t{ 0 };
        }
    }

    /// @brief Maximum premise count cached by `joinDescendSingleTable`.
    /// @details Limits the per-premise bitmask and candidate cache dimensions to
    ///          16 premises to keep the single-table descent frame compact.
    inline constexpr int32_t kJoinDescendCacheCap = 16;

    /// @brief Precompute per-premise unbound/referenced variable bitmasks for candidate-cache invalidation.
    ///
    /// @details Populates `premVarMask[k]` (variables `< 64`) and `premHasHighVar[k]` (variables `>= 64`)
    ///          once per rule so `joinDescendSingleTable` skips unchanged premises across tree levels.
    ///
    /// @param premises       Rule premises array.
    /// @param premiseCount   Number of premises (`<= kJoinDescendCacheCap`).
    /// @param premVarMask    Output bitmasks (`length >= premiseCount`).
    /// @param premHasHighVar Output high-variable flags (`length >= premiseCount`).
    /// @return Nothing.
    inline void joinBuildPremiseVarMasks(const JoinAtom* premises, int32_t premiseCount,
                                           uint64_t* premVarMask, bool* premHasHighVar) noexcept {
        assert(premiseCount >= 0 && premiseCount <= kJoinDescendCacheCap
            && "joinBuildPremiseVarMasks: premiseCount exceeds kJoinDescendCacheCap");
        for (int32_t k = 0; k < premiseCount; ++k) {
            uint64_t mask = 0;
            bool high = false;
            const JoinAtom& atom = premises[k];
            for (int32_t a = 0; a < atom.arity; ++a) {
                const int32_t v = atom.variable[a];
                if (v < 0) continue;
                if (v < 64) mask |= (uint64_t{ 1 } << v);
                else high = true;
            }
            premVarMask[k] = mask;
            premHasHighVar[k] = high;
        }
    }

    /// @brief Cached candidate range and reflexivity state for one premise at a search depth.
    ///
    /// @details Shared between rule-level `baseCandCache` in `joinRule`, `joinDescendTwoPremises`,
    ///          and `JoinSingleWorkspace::candCache` so disjoint premises avoid re-searching.
    struct JoinPremiseCandCache {
        JoinCandidates range;
        NameId reflexiveValue;
        uint8_t reflexive;
        uint8_t open;
    };

    /// @brief Reusable per-block scratch stack and candidate cache for single-table join descent.
    ///
    /// @details Allocated once per `firePreparedBlock` call instead of on every `joinDescendSingleTable`
    ///          entry. Leaves arrays uninitialized at rest; every slot read at depth `sp` is written
    ///          before use (either refreshed from `table` or copied from `baseCache` / `sp - 1`).
    struct JoinSingleWorkspace {
        /// @brief One backtracking frame of `joinDescendSingleTableWithWorkspace`.
        struct SingleFrame {
            int32_t chosen;
            JoinCandidates range;
            uint64_t allowedMask;
            bool chosenReflexive;
            NameId chosenValue;
            int32_t at;
            bool doingReflexive;
            int32_t bound[ExecutionParameters::MAX_ARITY];
            int32_t boundCount;
        };

        SingleFrame frames[kJoinDescendCacheCap];
        JoinPremiseCandCache candCache[kJoinDescendCacheCap][kJoinDescendCacheCap];

        /// @brief Construct an uninitialized single-table descent workspace.
        ///
        /// @details Deliberately skips zero-filling `frames` and `candCache` because each slot is
        ///          written before read along the active backtracking path.
        ///
        /// @invariant Zero allocation; caller ensures one workspace per concurrent join walk.
        JoinSingleWorkspace() noexcept {}
    };

    /// @brief Populate a `JoinPremiseCandCache` entry for one premise against a single row table.
    ///
    /// @details Combines `bestCandidatesWithSlice`, `joinReflexiveValue`, and `joinReflexiveOpen`
    ///          so callers share one consistent evaluation routine across pre-binding, two-premise
    ///          descent, and multi-premise backtracking.
    ///
    /// @param table            Single row table (`table.next == nullptr`).
    /// @param atom             Premise atom to evaluate.
    /// @param binding          Current variable bindings (`0`: unbound).
    /// @param sl               Pre-resolved predicate slice slot (read when @p sliceKnown is true).
    /// @param sliceKnown       True when @p sl was already looked up in `table.predSlices`.
    /// @param out              Receives the evaluated range, reflexivity flag, open flag, and reflexive value.
    /// @param allowedNonIfMask Optional 64-bit bitmask of non-`_if_` scope indices (`~0ULL` disables pruning).
    /// @return Nothing.
    /// @invariant Writes @p out only; reads @p table (may lazily sort a prepared order) and @p binding.
    /// @see JoinPremiseCandCache, JoinRowTable::bestCandidatesWithSlice.
    inline void joinEvalPremiseCache(const JoinRowTable& table, const JoinAtom& atom,
                                     const NameId* binding, const JoinPredSliceSlot* sl,
                                     bool sliceKnown, JoinPremiseCandCache& out,
                                     uint64_t allowedNonIfMask = ~uint64_t{ 0 }) {
        out.range = table.bestCandidatesWithSlice(atom, binding, sl, sliceKnown, allowedNonIfMask);
        NameId value = 0;
        out.reflexive = joinReflexiveValue(table, atom, binding, value) ? 1 : 0;
        out.open = joinReflexiveOpen(table, atom, binding) ? 1 : 0;
        out.reflexiveValue = value;
    }

    /// @brief Attempt one candidate row for the sole remaining unmatched premise and invoke @p visitor.
    ///
    /// @details Replaces a capturing lambda inside `joinDescendLastPremise` so release builds keep
    ///          the candidate check strictly inlined with zero outlined closure calls.
    ///
    /// @tparam Visitor     Visitor type providing `accept` and `complete`.
    /// @param atom         Sole remaining unmatched premise atom.
    /// @param part         Table supplying the candidate row.
    /// @param rowIndex     Row index inside @p part.
    /// @param premiseCount Total premises in the rule.
    /// @param chosen       Index of @p atom inside the rule.
    /// @param done         Number of already-matched premises.
    /// @param matched      Per-premise matched flags.
    /// @param binding      Current variable bindings; restored before return.
    /// @param rowOf        Matched row indices array.
    /// @param visitor      Receives `accept` and `complete` callbacks.
    /// @param distinct     Optional distinct-values constraint.
    /// @param allowedMask  Optional 64-bit non-`_if_` scope compatibility mask (`~0ULL` disables pruning).
    /// @return False when `visitor.complete` stopped the walk; true otherwise.
    /// @invariant Restores every variable bound by this candidate before returning.
    template <class Visitor>
    GL_FORCEINLINE bool joinTryLastPremiseRow(const JoinAtom& atom, const JoinRowTable* part,
                                                   int32_t rowIndex, int32_t premiseCount,
                                                   int32_t chosen, int32_t done, const bool* matched,
                                                   NameId* binding, int32_t* rowOf, Visitor& visitor,
                                                   const JoinDistinct* distinct,
                                                   uint64_t allowedMask = ~uint64_t{ 0 }) {
        if (part->rowNonIfIdx != nullptr && allowedMask != ~uint64_t{ 0 }
            && ((allowedMask >> part->rowNonIfIdx[rowIndex]) & 1ULL) == 0) {
            return true;
        }
        const int32_t globalRow = part->base + rowIndex;
        if (distinct != nullptr && joinRowTaken(premiseCount, matched, rowOf, chosen, globalRow)) {
            return true;
        }
        int32_t bound[ExecutionParameters::MAX_ARITY];
        int32_t boundCount = 0;
        if (!joinBindAtom(atom, part->rows[rowIndex], binding, bound, boundCount, distinct)) return true;
        bool goOn = true;
        if (visitor.accept(chosen, globalRow, done)) {
            rowOf[chosen] = globalRow;
            goOn = visitor.complete(binding, rowOf);
        }
        joinUnbindVariables(binding, bound, boundCount);
        return goOn;
    }

    /// @brief Match the single remaining unmatched premise without allocating stack frames or candidate caches.
    ///
    /// @details Fast path for `done + 1 == premiseCount` (1-premise unseeded rules and 2-premise
    ///          seeded rules). Directly iterates candidate rows for the sole unmatched premise and any
    ///          reflexive equality match without constructing `Frame` arrays or `candCache`. Reuses
    ///          @p baseCache when the premise's variables do not intersect `(baseDeltaMask, baseDeltaHigh)`
    ///          and forwards pre-resolved @p premSlices otherwise.
    ///
    /// @tparam Visitor       Visitor type providing `accept` and `complete`.
    /// @param table          Candidate rows for the rule's premises.
    /// @param premises       The rule's premises.
    /// @param premiseCount   The length of @p premises.
    /// @param done           Number of already-matched premises (`== premiseCount - 1`).
    /// @param matched        Per-premise matched flags.
    /// @param binding        Current variable bindings.
    /// @param rowOf          Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor        Receives `accept` and `complete` callbacks.
    /// @param distinct       Optional distinct-values constraint.
    /// @param baseCache      Optional rule-level candidate cache (`table.next == nullptr`).
    /// @param baseDeltaMask  Variables `< 64` bound since @p baseCache was populated.
    /// @param baseDeltaHigh  True when any variable `>= 64` was bound since @p baseCache.
    /// @param premSlices     Optional per-premise pre-resolved predicate slice slots.
    /// @param premVarMask    Optional per-premise low-variable bitmasks paired with @p premHasHighVar.
    /// @param premHasHighVar Optional per-premise flags for variables `>= 64`.
    /// @return False when the visitor stopped the walk, true otherwise.
    template <class Visitor>
    bool joinDescendLastPremise(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                                int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                                const JoinDistinct* distinct = nullptr,
                                const JoinPremiseCandCache* baseCache = nullptr,
                                uint64_t baseDeltaMask = ~uint64_t{ 0 },
                                bool baseDeltaHigh = true,
                                const JoinPredSliceSlot* const* premSlices = nullptr,
                                const uint64_t* premVarMask = nullptr,
                                const bool* premHasHighVar = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescendLastPremise: the distinct-values rule reads x = x from its rows, never by reflexivity");
        assert(done + 1 == premiseCount
            && "joinDescendLastPremise: requires exactly one unmatched premise");
        int32_t chosen = -1;
        for (int32_t k = 0; k < premiseCount; ++k) {
            if (!matched[k]) {
                chosen = k;
                break;
            }
        }
        assert(chosen >= 0 && "joinDescendLastPremise: no unmatched premise found");
        matched[chosen] = true;
        const JoinAtom& atom = premises[chosen];
        bool goOn = true;

        const uint64_t allowedMask = joinVisitorAllowedScopeMask(visitor, done);
        bool haveReflexive = false;
        NameId reflexiveValue = 0;
        if (table.next == nullptr) {
            const bool canReuse = (baseCache != nullptr && premVarMask != nullptr
                && premHasHighVar != nullptr
                && !(premHasHighVar[chosen] && baseDeltaHigh)
                && (premVarMask[chosen] & baseDeltaMask) == 0);
            JoinCandidates range;
            if (canReuse) {
                range = baseCache[chosen].range;
                if (range.first < range.last && (range.scopeMask & allowedMask) == 0) {
                    range.first = 0;
                    range.last = 0;
                    range.scopeMask = 0;
                }
                haveReflexive = baseCache[chosen].reflexive != 0;
                reflexiveValue = baseCache[chosen].reflexiveValue;
            } else {
                range = table.bestCandidatesWithSlice(
                    atom, binding, premSlices != nullptr ? premSlices[chosen] : nullptr,
                    premSlices != nullptr, allowedMask);
                haveReflexive = joinReflexiveValue(table, atom, binding, reflexiveValue);
            }
            for (int32_t at = range.first; at < range.last && goOn; ++at) {
                goOn = joinTryLastPremiseRow(atom, &table, range.row(at), premiseCount, chosen, done,
                                             matched, binding, rowOf, visitor, distinct, allowedMask);
            }
        } else {
            const JoinChainCandidates chain = joinChainCandidates(table, atom, binding, allowedMask);
            const JoinRowTable* part = &table;
            int32_t tableIndex = 0;
            while (part != nullptr && goOn) {
                const JoinCandidates range = chain.range[tableIndex];
                for (int32_t at = range.first; at < range.last && goOn; ++at) {
                    goOn = joinTryLastPremiseRow(atom, part, range.row(at), premiseCount, chosen, done,
                                                 matched, binding, rowOf, visitor, distinct, allowedMask);
                }
                part = part->next;
                ++tableIndex;
            }
            if (goOn) haveReflexive = joinReflexiveValue(table, atom, binding, reflexiveValue);
        }

        if (goOn && haveReflexive) {
            int32_t bound[2];
            int32_t boundCount = 0;
            joinBindReflexiveSides(atom, reflexiveValue, binding, bound, boundCount);
            if (visitor.accept(chosen, kJoinReflexiveRow, done)) {
                rowOf[chosen] = kJoinReflexiveRow;
                goOn = visitor.complete(binding, rowOf);
            }
            joinUnbindVariables(binding, bound, boundCount);
        }

        matched[chosen] = false;
        return goOn;
    }

    /// @brief Match exactly two remaining unmatched premises on a single row table without frame arrays.
    ///
    /// @details Evaluates the two unmatched premises (reusing @p baseCache entries when disjoint from
    ///          `(baseDeltaMask, baseDeltaHigh)`), picks the narrower non-open premise using the same
    ///          tie-break as `joinDescendSingleTableWithWorkspace`, and runs an inline two-level loop
    ///          reusing the second premise's candidate entry whenever the first premise binds no
    ///          variable referenced by the second.
    ///
    /// @tparam Visitor       Visitor type providing `accept` and `complete`.
    /// @param table          Single row table (`table.next == nullptr`, asserted).
    /// @param premises       The rule's premises.
    /// @param premiseCount   The length of @p premises (`<= kJoinDescendCacheCap`, asserted).
    /// @param done           Number of already-matched premises (`== premiseCount - 2`, asserted).
    /// @param matched        Per-premise matched flags; restored on return.
    /// @param binding        Current variable bindings; restored on return.
    /// @param rowOf          Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor        Receives `accept` and `complete` callbacks.
    /// @param distinct       Optional distinct-values constraint.
    /// @param baseCache      Optional rule-level candidate cache.
    /// @param baseDeltaMask  Variables `< 64` bound since @p baseCache was populated.
    /// @param baseDeltaHigh  True when any variable `>= 64` was bound since @p baseCache.
    /// @param premSlices     Optional per-premise pre-resolved predicate slice slots.
    /// @param premVarMask    Optional per-premise low-variable bitmasks.
    /// @param premHasHighVar Optional per-premise flags for variables `>= 64`.
    /// @return False when the visitor stopped the walk, true otherwise.
    /// @invariant Restores @p matched and @p binding on every exit path, including early stop.
    /// @see joinDescend, joinEvalPremiseCache.
    template <class Visitor>
    bool joinDescendTwoPremises(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                                int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                                const JoinDistinct* distinct = nullptr,
                                const JoinPremiseCandCache* baseCache = nullptr,
                                uint64_t baseDeltaMask = ~uint64_t{ 0 },
                                bool baseDeltaHigh = true,
                                const JoinPredSliceSlot* const* premSlices = nullptr,
                                const uint64_t* premVarMask = nullptr,
                                const bool* premHasHighVar = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescendTwoPremises: the distinct-values rule reads x = x from its rows, never by reflexivity");
        assert((premVarMask == nullptr) == (premHasHighVar == nullptr)
            && "joinDescendTwoPremises: precomputed masks and high flags must be paired");
        assert(table.next == nullptr && premiseCount <= kJoinDescendCacheCap
            && done >= 0 && done + 2 == premiseCount
            && "joinDescendTwoPremises: invalid preconditions");

        int32_t k0 = -1;
        int32_t k1 = -1;
        for (int32_t k = 0; k < premiseCount; ++k) {
            if (matched[k]) continue;
            if (k0 < 0) k0 = k;
            else { k1 = k; break; }
        }
        assert(k0 >= 0 && k1 > k0 && "joinDescendTwoPremises: requires exactly two unmatched premises");

        const bool haveBase = (baseCache != nullptr && premVarMask != nullptr && premHasHighVar != nullptr);
        const bool sliceKnown = (premSlices != nullptr);

        const uint64_t allowedMask0 = joinVisitorAllowedScopeMask(visitor, done);
        JoinPremiseCandCache c0;
        if (haveBase && !(premHasHighVar[k0] && baseDeltaHigh)
            && (premVarMask[k0] & baseDeltaMask) == 0) {
            c0 = baseCache[k0];
            if (c0.range.first < c0.range.last && (c0.range.scopeMask & allowedMask0) == 0) {
                c0.range.first = 0;
                c0.range.last = 0;
                c0.range.scopeMask = 0;
            }
        } else {
            joinEvalPremiseCache(table, premises[k0], binding, sliceKnown ? premSlices[k0] : nullptr,
                                 sliceKnown, c0, allowedMask0);
        }
        const int32_t size0 = c0.range.size() + (c0.reflexive ? 1 : 0);
        if (size0 == 0 && c0.open == 0) return true;

        JoinPremiseCandCache c1;
        if (haveBase && !(premHasHighVar[k1] && baseDeltaHigh)
            && (premVarMask[k1] & baseDeltaMask) == 0) {
            c1 = baseCache[k1];
            if (c1.range.first < c1.range.last && (c1.range.scopeMask & allowedMask0) == 0) {
                c1.range.first = 0;
                c1.range.last = 0;
                c1.range.scopeMask = 0;
            }
        } else {
            joinEvalPremiseCache(table, premises[k1], binding, sliceKnown ? premSlices[k1] : nullptr,
                                 sliceKnown, c1, allowedMask0);
        }
        const int32_t size1 = c1.range.size() + (c1.reflexive ? 1 : 0);
        if (size1 == 0 && c1.open == 0) return true;

        const bool open0 = c0.open != 0;
        const bool open1 = c1.open != 0;
        const bool pickSecond = (open0 && !open1) || (open0 == open1 && size1 < size0);
        const int32_t firstK = pickSecond ? k1 : k0;
        const int32_t secondK = pickSecond ? k0 : k1;
        const JoinPremiseCandCache& firstC = pickSecond ? c1 : c0;
        const JoinPremiseCandCache& secondC = pickSecond ? c0 : c1;
        const JoinAtom& firstAtom = premises[firstK];
        const JoinAtom& secondAtom = premises[secondK];
        const JoinPredSliceSlot* const secondSlice = sliceKnown ? premSlices[secondK] : nullptr;

        uint64_t secondMask = 0;
        bool secondHigh = false;
        if (premVarMask != nullptr) {
            secondMask = premVarMask[secondK];
            secondHigh = premHasHighVar[secondK];
        } else {
            for (int32_t a = 0; a < secondAtom.arity; ++a) {
                const int32_t v = secondAtom.variable[a];
                if (v < 0) continue;
                if (v < 64) secondMask |= (uint64_t{ 1 } << v);
                else secondHigh = true;
            }
        }

        matched[firstK] = true;
        bool goOn = true;

        const auto runSecond = [&](const int32_t* bound0, int32_t boundCount0) {
            bool secondDirty = false;
            if (boundCount0 > 0) {
                uint64_t deltaMask = 0;
                bool deltaHigh = false;
                for (int32_t b = 0; b < boundCount0; ++b) {
                    const int32_t bv = bound0[b];
                    if (bv < 64) deltaMask |= (uint64_t{ 1 } << bv);
                    else deltaHigh = true;
                }
                secondDirty = (secondHigh && deltaHigh) || (secondMask & deltaMask) != 0;
            }
            const uint64_t allowedMask1 = joinVisitorAllowedScopeMask(visitor, done + 1);
            JoinPremiseCandCache secondCur;
            if (secondDirty) {
                joinEvalPremiseCache(table, secondAtom, binding, secondSlice, sliceKnown, secondCur, allowedMask1);
            } else {
                secondCur = secondC;
                if (secondCur.range.first < secondCur.range.last
                    && (secondCur.range.scopeMask & allowedMask1) == 0) {
                    secondCur.range.first = 0;
                    secondCur.range.last = 0;
                    secondCur.range.scopeMask = 0;
                }
            }
            matched[secondK] = true;
            for (int32_t at1 = secondCur.range.first; at1 < secondCur.range.last && goOn; ++at1) {
                const int32_t r1 = secondCur.range.row(at1);
                if (table.rowNonIfIdx != nullptr && allowedMask1 != ~uint64_t{ 0 }
                    && ((allowedMask1 >> table.rowNonIfIdx[r1]) & 1ULL) == 0) {
                    continue;
                }
                if (distinct != nullptr
                    && joinRowTaken(premiseCount, matched, rowOf, secondK, table.base + r1)) {
                    continue;
                }
                int32_t bound1[ExecutionParameters::MAX_ARITY];
                int32_t boundCount1 = 0;
                if (!joinBindAtom(secondAtom, table.rows[r1], binding, bound1, boundCount1, distinct))
                    continue;
                if (visitor.accept(secondK, table.base + r1, done + 1)) {
                    rowOf[secondK] = table.base + r1;
                    goOn = visitor.complete(binding, rowOf);
                }
                for (int32_t b = 0; b < boundCount1; ++b) binding[bound1[b]] = 0;
            }
            if (goOn && secondCur.reflexive != 0) {
                int32_t bound1[2];
                int32_t boundCount1 = 0;
                for (int32_t a = 0; a < 2; ++a) {
                    const int32_t variable = secondAtom.variable[a];
                    if (variable >= 0 && binding[variable] == 0) {
                        binding[variable] = secondCur.reflexiveValue;
                        bound1[boundCount1++] = variable;
                    }
                }
                if (visitor.accept(secondK, kJoinReflexiveRow, done + 1)) {
                    rowOf[secondK] = kJoinReflexiveRow;
                    goOn = visitor.complete(binding, rowOf);
                }
                for (int32_t b = 0; b < boundCount1; ++b) binding[bound1[b]] = 0;
            }
            matched[secondK] = false;
        };

        for (int32_t at0 = firstC.range.first; at0 < firstC.range.last && goOn; ++at0) {
            const int32_t r0 = firstC.range.row(at0);
            if (table.rowNonIfIdx != nullptr && allowedMask0 != ~uint64_t{ 0 }
                && ((allowedMask0 >> table.rowNonIfIdx[r0]) & 1ULL) == 0) {
                continue;
            }
            if (distinct != nullptr
                && joinRowTaken(premiseCount, matched, rowOf, firstK, table.base + r0)) {
                continue;
            }
            int32_t bound0[ExecutionParameters::MAX_ARITY];
            int32_t boundCount0 = 0;
            if (!joinBindAtom(firstAtom, table.rows[r0], binding, bound0, boundCount0, distinct))
                continue;
            if (visitor.accept(firstK, table.base + r0, done)) {
                rowOf[firstK] = table.base + r0;
                runSecond(bound0, boundCount0);
            }
            for (int32_t b = 0; b < boundCount0; ++b) binding[bound0[b]] = 0;
        }
        if (goOn && firstC.reflexive != 0) {
            int32_t bound0[2];
            int32_t boundCount0 = 0;
            for (int32_t a = 0; a < 2; ++a) {
                const int32_t variable = firstAtom.variable[a];
                if (variable >= 0 && binding[variable] == 0) {
                    binding[variable] = firstC.reflexiveValue;
                    bound0[boundCount0++] = variable;
                }
            }
            if (visitor.accept(firstK, kJoinReflexiveRow, done)) {
                rowOf[firstK] = kJoinReflexiveRow;
                runSecond(bound0, boundCount0);
            }
            for (int32_t b = 0; b < boundCount0; ++b) binding[bound0[b]] = 0;
        }

        matched[firstK] = false;
        return goOn;
    }

    /// @brief Backtrack across `table` when it is a single row table and `premiseCount <= kCap`.
    ///
    /// @details Uses a compact `kCap`-deep `SingleFrame` stack and uninitialized-at-rest
    ///          `PremiseCandCache[kCap][kCap]` (each slot is written when `sp == 0` or copied/refreshed
    ///          from `sp - 1`). Instantiating `kCap = 8` keeps 4-to-8 premise joins below 2.5 KB of stack
    ///          (avoiding MSVC `__chkstk`), while `kCap = kJoinDescendCacheCap` covers up to 16 premises.
    ///          Marked `noinline` under MSVC so smaller-depth callers never pay this stack frame.
    ///
    /// @tparam kCap             Maximum premise count handled by this specialization (`8` or `16`).
    /// @tparam Visitor          Visitor type providing `accept` and `complete`.
    /// @param table             Single row table (`table.next == nullptr`).
    /// @param premises          The rule's premises.
    /// @param premiseCount      The length of @p premises (`<= kCap`).
    /// @param done              Number of already-matched premises (`< premiseCount - 1`).
    /// @param matched           Per-premise matched flags.
    /// @param binding           Current variable bindings.
    /// @param rowOf             Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor           Receives `accept` and `complete` callbacks.
    /// @param distinct          Optional distinct-values constraint.
    /// @param precomputedMasks  Optional rule-level precomputed low-variable bitmasks (`nullptr` computes locally).
    /// @param precomputedHigh   Optional rule-level high-variable flags (`nullptr` computes locally).
    /// @return False when the visitor stopped the walk, true otherwise.
    template <int32_t kCap, class Visitor>
#ifdef _MSC_VER
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    bool joinDescendSingleTableCap(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                                   int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                                   const JoinDistinct* distinct = nullptr,
                                   const uint64_t* precomputedMasks = nullptr,
                                   const bool* precomputedHigh = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescendSingleTableCap: the distinct-values rule reads x = x from its rows, never by reflexivity");
        assert((precomputedMasks == nullptr) == (precomputedHigh == nullptr)
            && "joinDescendSingleTableCap: precomputed masks and high flags must be paired");
        assert(table.next == nullptr && premiseCount <= kCap
            && done >= 0 && done + 1 < premiseCount
            && "joinDescendSingleTableCap: invalid single-table preconditions");

        struct SingleFrame {
            int32_t chosen;
            JoinCandidates range;
            uint64_t allowedMask;
            bool chosenReflexive;
            NameId chosenValue;
            int32_t at;
            bool doingReflexive;
            int32_t bound[ExecutionParameters::MAX_ARITY];
            int32_t boundCount;
        };
        struct PremiseCandCache {
            JoinCandidates range;
            NameId reflexiveValue;
            uint8_t reflexive;
            uint8_t open;
        };

        SingleFrame frames[kCap];
        uint64_t localVarMask[kCap];
        bool localHasHighVar[kCap];
        const uint64_t* premVarMask = precomputedMasks;
        const bool* premHasHighVar = precomputedHigh;
        if (premVarMask == nullptr || premHasHighVar == nullptr) {
            joinBuildPremiseVarMasks(premises, premiseCount, localVarMask, localHasHighVar);
            premVarMask = localVarMask;
            premHasHighVar = localHasHighVar;
        }
        PremiseCandCache candCache[kCap][kCap];

        int32_t sp = 0;
        bool goOn = true;
        bool initFrame = true;

        while (true) {
            if (initFrame) {
                int32_t chosen = -1;
                JoinCandidates chosenRange{};
                int32_t chosenSize = 0;
                bool chosenReflexive = false;
                bool chosenOpen = false;
                NameId chosenValue = 0;
                bool deadEnd = false;
                uint64_t deltaMask = 0;
                bool deltaHigh = false;
                if (sp > 0) {
                    const SingleFrame& prevF = frames[sp - 1];
                    for (int32_t b = 0; b < prevF.boundCount; ++b) {
                        const int32_t bv = prevF.bound[b];
                        if (bv < 64) deltaMask |= (uint64_t{ 1 } << bv);
                        else deltaHigh = true;
                    }
                }
                const uint64_t allowedMask = joinVisitorAllowedScopeMask(visitor, done + sp);
                for (int32_t k = 0; k < premiseCount; ++k) {
                    if (matched[k]) continue;
                    PremiseCandCache& entry = candCache[sp][k];
                    if (sp == 0 || (premHasHighVar[k] && deltaHigh)
                        || (premVarMask[k] & deltaMask) != 0) {
                        entry.range = table.bestCandidates(premises[k], binding, allowedMask);
                        NameId value = 0;
                        entry.reflexive = joinReflexiveValue(table, premises[k], binding, value) ? 1 : 0;
                        entry.open = joinReflexiveOpen(table, premises[k], binding) ? 1 : 0;
                        entry.reflexiveValue = value;
                    } else {
                        entry = candCache[sp - 1][k];
                        if (entry.range.first < entry.range.last
                            && (entry.range.scopeMask & allowedMask) == 0) {
                            entry.range.first = 0;
                            entry.range.last = 0;
                            entry.range.scopeMask = 0;
                        }
                    }
                    const int32_t size = entry.range.size() + (entry.reflexive ? 1 : 0);
                    if (size == 0 && !entry.open) {
                        deadEnd = true;
                        break;
                    }
                    const bool open = entry.open != 0;
                    if (joinIsBetterPremiseChoice(chosen, chosenOpen, chosenSize, open, size)) {
                        chosen = k;
                        chosenRange = entry.range;
                        chosenSize = size;
                        chosenReflexive = entry.reflexive != 0;
                        chosenOpen = open;
                        chosenValue = entry.reflexiveValue;
                    }
                }
                if (deadEnd) {
                    initFrame = false;
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                assert(chosen >= 0 && "joinDescendSingleTableCap: no unmatched premise below the premise count");
                matched[chosen] = true;
                SingleFrame& f = frames[sp];
                f.chosen = chosen;
                f.range = chosenRange;
                f.allowedMask = allowedMask;
                f.chosenReflexive = chosenReflexive;
                f.chosenValue = chosenValue;
                f.at = chosenRange.first;
                f.doingReflexive = false;
                f.boundCount = 0;
            } else {
                SingleFrame& f = frames[sp];
                joinUnbindVariables(binding, f.bound, f.boundCount);
                if (f.doingReflexive || !goOn) {
                    matched[f.chosen] = false;
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                ++f.at;
            }

            SingleFrame& f = frames[sp];
            const JoinAtom& atom = premises[f.chosen];
            const int32_t curDone = done + sp;
            bool descended = false;

            while (f.at < f.range.last && goOn) {
                const int32_t r = f.range.row(f.at);
                if (table.rowNonIfIdx != nullptr && f.allowedMask != ~uint64_t{ 0 }
                    && ((f.allowedMask >> table.rowNonIfIdx[r]) & 1ULL) == 0) {
                    ++f.at;
                    continue;
                }
                if (distinct != nullptr
                    && joinRowTaken(premiseCount, matched, rowOf, f.chosen, table.base + r)) {
                    ++f.at;
                    continue;
                }
                f.boundCount = 0;
                if (!joinBindAtom(atom, table.rows[r], binding, f.bound, f.boundCount, distinct)) {
                    ++f.at;
                    continue;
                }
                if (visitor.accept(f.chosen, table.base + r, curDone)) {
                    rowOf[f.chosen] = table.base + r;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                    } else {
                        ++sp;
                        initFrame = true;
                        descended = true;
                        break;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
                ++f.at;
            }
            if (descended) continue;

            if (f.chosenReflexive && goOn) {
                joinBindReflexiveSides(atom, f.chosenValue, binding, f.bound, f.boundCount);
                if (visitor.accept(f.chosen, kJoinReflexiveRow, curDone)) {
                    rowOf[f.chosen] = kJoinReflexiveRow;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                    } else {
                        f.doingReflexive = true;
                        ++sp;
                        initFrame = true;
                        continue;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
            }

            matched[f.chosen] = false;
            if (sp == 0) return goOn;
            --sp;
            initFrame = false;
        }
    }

    /// @brief Backtrack across a single row table using a caller-owned `JoinSingleWorkspace`.
    ///
    /// @details Keeps stack usage under 128 bytes (no per-call 8 KB stack frame), iterates unmatched
    ///          premises via `unmatchedMask` + `joinCtz32`, copies disjoint `sp == 0` entries from
    ///          @p baseCache when provided, passes pre-resolved @p premSlices to `joinEvalPremiseCache`,
    ///          and handles the final remaining premise (`curDone + 2 == premiseCount`) inline without
    ///          pushing another stack frame.
    ///
    /// @tparam Visitor          Visitor type providing `accept` and `complete`.
    /// @param table             Single row table (`table.next == nullptr`, asserted).
    /// @param premises          The rule's premises.
    /// @param premiseCount      The length of @p premises (`<= kJoinDescendCacheCap`, asserted).
    /// @param done              Number of already-matched premises (`< premiseCount - 1`, asserted).
    /// @param matched           Per-premise matched flags; restored on return.
    /// @param binding           Current variable bindings; restored on return.
    /// @param rowOf             Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor           Receives `accept` and `complete` callbacks.
    /// @param ws                Caller-owned reusable frame stack and candidate cache.
    /// @param distinct          Optional distinct-values constraint.
    /// @param precomputedMasks  Optional rule-level low-variable bitmasks (`nullptr` computes locally).
    /// @param precomputedHigh   Optional rule-level high-variable flags (`nullptr` computes locally).
    /// @param baseCache         Optional rule-level candidate cache for `sp == 0`.
    /// @param baseDeltaMask     Variables `< 64` bound since @p baseCache was populated.
    /// @param baseDeltaHigh     True when any variable `>= 64` was bound since @p baseCache.
    /// @param premSlices        Optional per-premise pre-resolved predicate slice slots.
    /// @return False when the visitor stopped the walk, true otherwise.
    /// @invariant Restores @p matched and @p binding on every exit path, including early stop.
    /// @see JoinSingleWorkspace, joinDescendSingleTable, joinDescend.
    template <class Visitor>
    bool joinDescendSingleTableWithWorkspace(const JoinRowTable& table, const JoinAtom* premises,
                                             int32_t premiseCount, int32_t done, bool* matched,
                                             NameId* binding, int32_t* rowOf, Visitor& visitor,
                                             JoinSingleWorkspace& ws,
                                             const JoinDistinct* distinct = nullptr,
                                             const uint64_t* precomputedMasks = nullptr,
                                             const bool* precomputedHigh = nullptr,
                                             const JoinPremiseCandCache* baseCache = nullptr,
                                             uint64_t baseDeltaMask = ~uint64_t{ 0 },
                                             bool baseDeltaHigh = true,
                                             const JoinPredSliceSlot* const* premSlices = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescendSingleTableWithWorkspace: the distinct-values rule reads x = x from its rows, never by reflexivity");
        assert((precomputedMasks == nullptr) == (precomputedHigh == nullptr)
            && "joinDescendSingleTableWithWorkspace: precomputed masks and high flags must be paired");
        assert(table.next == nullptr && premiseCount <= kJoinDescendCacheCap
            && done >= 0 && done + 1 < premiseCount
            && "joinDescendSingleTableWithWorkspace: invalid single-table preconditions");

        using SingleFrame = JoinSingleWorkspace::SingleFrame;
        uint64_t localVarMask[kJoinDescendCacheCap];
        bool localHasHighVar[kJoinDescendCacheCap];
        const uint64_t* premVarMask = precomputedMasks;
        const bool* premHasHighVar = precomputedHigh;
        if (premVarMask == nullptr || premHasHighVar == nullptr) {
            joinBuildPremiseVarMasks(premises, premiseCount, localVarMask, localHasHighVar);
            premVarMask = localVarMask;
            premHasHighVar = localHasHighVar;
        }
        const bool sliceKnown = (premSlices != nullptr);

        uint32_t unmatchedMask = 0;
        for (int32_t k = 0; k < premiseCount; ++k) {
            if (!matched[k]) unmatchedMask |= (uint32_t{ 1 } << k);
        }

        int32_t sp = 0;
        bool goOn = true;
        bool initFrame = true;

        while (true) {
            if (initFrame) {
                int32_t chosen = -1;
                JoinCandidates chosenRange{};
                int32_t chosenSize = 0;
                bool chosenReflexive = false;
                bool chosenOpen = false;
                NameId chosenValue = 0;
                bool deadEnd = false;
                uint64_t deltaMask = 0;
                bool deltaHigh = false;
                if (sp == 0) {
                    deltaMask = baseDeltaMask;
                    deltaHigh = baseDeltaHigh;
                } else {
                    const SingleFrame& prevF = ws.frames[sp - 1];
                    for (int32_t b = 0; b < prevF.boundCount; ++b) {
                        const int32_t bv = prevF.bound[b];
                        if (bv < 64) deltaMask |= (uint64_t{ 1 } << bv);
                        else deltaHigh = true;
                    }
                }
                const uint64_t allowedMask = joinVisitorAllowedScopeMask(visitor, done + sp);
                const bool hasPrevCache = (sp > 0 || baseCache != nullptr);
                uint32_t scan = unmatchedMask;
                while (scan != 0) {
                    const int32_t k = joinCtz32(scan);
                    scan &= (scan - 1);
                    JoinPremiseCandCache& entry = ws.candCache[sp][k];
                    if (!hasPrevCache || (premHasHighVar[k] && deltaHigh)
                        || (premVarMask[k] & deltaMask) != 0) {
                        joinEvalPremiseCache(table, premises[k], binding,
                                             sliceKnown ? premSlices[k] : nullptr, sliceKnown,
                                             entry, allowedMask);
                    } else {
                        entry = (sp == 0) ? baseCache[k] : ws.candCache[sp - 1][k];
                        if (entry.range.first < entry.range.last
                            && (entry.range.scopeMask & allowedMask) == 0) {
                            entry.range.first = 0;
                            entry.range.last = 0;
                            entry.range.scopeMask = 0;
                        }
                    }
                    const int32_t size = entry.range.size() + (entry.reflexive ? 1 : 0);
                    if (size == 0 && !entry.open) {
                        deadEnd = true;
                        break;
                    }
                    const bool open = entry.open != 0;
                    if (joinIsBetterPremiseChoice(chosen, chosenOpen, chosenSize, open, size)) {
                        chosen = k;
                        chosenRange = entry.range;
                        chosenSize = size;
                        chosenReflexive = entry.reflexive != 0;
                        chosenOpen = open;
                        chosenValue = entry.reflexiveValue;
                    }
                }
                if (deadEnd) {
                    initFrame = false;
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                assert(chosen >= 0 && "joinDescendSingleTableWithWorkspace: no unmatched premise below the premise count");
                matched[chosen] = true;
                unmatchedMask &= ~(uint32_t{ 1 } << chosen);
                SingleFrame& f = ws.frames[sp];
                f.chosen = chosen;
                f.range = chosenRange;
                f.allowedMask = allowedMask;
                f.chosenReflexive = chosenReflexive;
                f.chosenValue = chosenValue;
                f.at = chosenRange.first;
                f.doingReflexive = false;
                f.boundCount = 0;
            } else {
                SingleFrame& f = ws.frames[sp];
                joinUnbindVariables(binding, f.bound, f.boundCount);
                if (f.doingReflexive || !goOn) {
                    matched[f.chosen] = false;
                    unmatchedMask |= (uint32_t{ 1 } << f.chosen);
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                ++f.at;
            }

            SingleFrame& f = ws.frames[sp];
            const JoinAtom& atom = premises[f.chosen];
            const int32_t curDone = done + sp;
            bool descended = false;

            const auto runInlineLeaf = [&]() {
                assert(unmatchedMask != 0 && (unmatchedMask & (unmatchedMask - 1)) == 0
                    && "joinDescendSingleTableWithWorkspace: leaf expects one unmatched premise");
                const int32_t lastK = joinCtz32(unmatchedMask);
                bool lastDirty = false;
                if (f.boundCount > 0) {
                    uint64_t deltaMask = 0;
                    bool deltaHigh = false;
                    for (int32_t b = 0; b < f.boundCount; ++b) {
                        const int32_t bv = f.bound[b];
                        if (bv < 64) deltaMask |= (uint64_t{ 1 } << bv);
                        else deltaHigh = true;
                    }
                    lastDirty = (premHasHighVar[lastK] && deltaHigh)
                        || (premVarMask[lastK] & deltaMask) != 0;
                }
                const uint64_t allowedMaskLeaf = joinVisitorAllowedScopeMask(visitor, curDone + 1);
                JoinPremiseCandCache lastEntry;
                if (lastDirty) {
                    joinEvalPremiseCache(table, premises[lastK], binding,
                                         sliceKnown ? premSlices[lastK] : nullptr, sliceKnown,
                                         lastEntry, allowedMaskLeaf);
                } else {
                    lastEntry = ws.candCache[sp][lastK];
                    if (lastEntry.range.first < lastEntry.range.last
                        && (lastEntry.range.scopeMask & allowedMaskLeaf) == 0) {
                        lastEntry.range.first = 0;
                        lastEntry.range.last = 0;
                        lastEntry.range.scopeMask = 0;
                    }
                }
                if (lastEntry.range.first >= lastEntry.range.last && lastEntry.reflexive == 0)
                    return;
                const JoinAtom& lastAtom = premises[lastK];
                matched[lastK] = true;
                for (int32_t at = lastEntry.range.first; at < lastEntry.range.last && goOn; ++at) {
                    const int32_t r = lastEntry.range.row(at);
                    if (table.rowNonIfIdx != nullptr && allowedMaskLeaf != ~uint64_t{ 0 }
                        && ((allowedMaskLeaf >> table.rowNonIfIdx[r]) & 1ULL) == 0) {
                        continue;
                    }
                    if (distinct != nullptr
                        && joinRowTaken(premiseCount, matched, rowOf, lastK, table.base + r)) {
                        continue;
                    }
                    int32_t bound[ExecutionParameters::MAX_ARITY];
                    int32_t boundCount = 0;
                    if (!joinBindAtom(lastAtom, table.rows[r], binding, bound, boundCount, distinct))
                        continue;
                    if (visitor.accept(lastK, table.base + r, curDone + 1)) {
                        rowOf[lastK] = table.base + r;
                        goOn = visitor.complete(binding, rowOf);
                    }
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                }
                if (goOn && lastEntry.reflexive != 0) {
                    int32_t bound[2];
                    int32_t boundCount = 0;
                    for (int32_t a = 0; a < 2; ++a) {
                        const int32_t variable = lastAtom.variable[a];
                        if (variable >= 0 && binding[variable] == 0) {
                            binding[variable] = lastEntry.reflexiveValue;
                            bound[boundCount++] = variable;
                        }
                    }
                    if (visitor.accept(lastK, kJoinReflexiveRow, curDone + 1)) {
                        rowOf[lastK] = kJoinReflexiveRow;
                        goOn = visitor.complete(binding, rowOf);
                    }
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                }
                matched[lastK] = false;
            };

            while (f.at < f.range.last && goOn) {
                const int32_t r = f.range.row(f.at);
                if (table.rowNonIfIdx != nullptr && f.allowedMask != ~uint64_t{ 0 }
                    && ((f.allowedMask >> table.rowNonIfIdx[r]) & 1ULL) == 0) {
                    ++f.at;
                    continue;
                }
                if (distinct != nullptr
                    && joinRowTaken(premiseCount, matched, rowOf, f.chosen, table.base + r)) {
                    ++f.at;
                    continue;
                }
                f.boundCount = 0;
                if (!joinBindAtom(atom, table.rows[r], binding, f.bound, f.boundCount, distinct)) {
                    ++f.at;
                    continue;
                }
                if (visitor.accept(f.chosen, table.base + r, curDone)) {
                    rowOf[f.chosen] = table.base + r;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                    } else if (curDone + 2 == premiseCount) {
                        runInlineLeaf();
                    } else {
                        ++sp;
                        initFrame = true;
                        descended = true;
                        break;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
                ++f.at;
            }
            if (descended) continue;

            if (f.chosenReflexive && goOn) {
                joinBindReflexiveSides(atom, f.chosenValue, binding, f.bound, f.boundCount);
                if (visitor.accept(f.chosen, kJoinReflexiveRow, curDone)) {
                    rowOf[f.chosen] = kJoinReflexiveRow;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                        joinUnbindVariables(binding, f.bound, f.boundCount);
                    } else if (curDone + 2 == premiseCount) {
                        runInlineLeaf();
                        joinUnbindVariables(binding, f.bound, f.boundCount);
                    } else {
                        f.doingReflexive = true;
                        ++sp;
                        initFrame = true;
                        continue;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
            }

            matched[f.chosen] = false;
            unmatchedMask |= (uint32_t{ 1 } << f.chosen);
            if (sp == 0) return goOn;
            --sp;
            initFrame = false;
        }
    }

    /// @brief Backtrack across a single row table up to `kJoinDescendCacheCap` premises,
    ///        selecting the smallest frame capacity that fits @p premiseCount.
    ///
    /// @details
    /// Routes `premiseCount <= 8` to `joinDescendSingleTableCap<8>` (keeping stack frames
    /// below 2.5 KB without `__chkstk`) and `9..kJoinDescendCacheCap` to
    /// `joinDescendSingleTableCap<kJoinDescendCacheCap>`.
    ///
    /// @tparam Visitor          Visitor type providing `accept` and `complete`.
    /// @param table             Single row table (`table.next == nullptr`).
    /// @param premises          The rule's premises.
    /// @param premiseCount      The length of @p premises (`<= kJoinDescendCacheCap`).
    /// @param done              Number of already-matched premises (`< premiseCount - 1`).
    /// @param matched           Per-premise matched flags.
    /// @param binding           Current variable bindings.
    /// @param rowOf             Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor           Receives `accept` and `complete` callbacks.
    /// @param distinct          Optional distinct-values constraint.
    /// @param precomputedMasks  Optional rule-level precomputed low-variable bitmasks (`nullptr` computes locally).
    /// @param precomputedHigh   Optional rule-level high-variable flags (`nullptr` computes locally).
    /// @return False when the visitor stopped the walk, true otherwise.
    /// @see joinDescendSingleTableCap, joinDescend.
    template <class Visitor>
    bool joinDescendSingleTable(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                                int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                                const JoinDistinct* distinct = nullptr,
                                const uint64_t* precomputedMasks = nullptr,
                                const bool* precomputedHigh = nullptr) {
        if (premiseCount <= 8) {
            return joinDescendSingleTableCap<8>(table, premises, premiseCount, done,
                                                matched, binding, rowOf, visitor, distinct,
                                                precomputedMasks, precomputedHigh);
        }
        return joinDescendSingleTableCap<kJoinDescendCacheCap>(table, premises, premiseCount, done,
                                                               matched, binding, rowOf, visitor, distinct,
                                                               precomputedMasks, precomputedHigh);
    }

    /// @brief Backtrack across chained row tables or > `kJoinDescendCacheCap` premises.
    ///
    /// @details General multi-table iterative backtracking loop handling `table.next != nullptr`
    ///          chains and deep rules up to `MAX_ADMISSION_KEY_ELEMENTS` premises.
    ///
    /// @tparam Visitor     Visitor type providing `accept` and `complete`.
    /// @param table        Head of the row-table chain.
    /// @param premises     The rule's premises.
    /// @param premiseCount The length of @p premises.
    /// @param done         Number of already-matched premises (`< premiseCount - 1`).
    /// @param matched      Per-premise matched flags.
    /// @param binding      Current variable bindings.
    /// @param rowOf        Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor      Receives `accept` and `complete` callbacks.
    /// @param distinct     Optional distinct-values constraint.
    /// @return False when the visitor stopped the walk, true otherwise.
    template <class Visitor>
#ifdef _MSC_VER
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    bool joinDescendGeneral(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                            int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                            const JoinDistinct* distinct = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescendGeneral: the distinct-values rule reads x = x from its rows, never by reflexivity");
        struct Frame {
            int32_t chosen;
            JoinChainCandidates range;
            uint64_t allowedMask;
            bool chosenReflexive;
            NameId chosenValue;
            const JoinRowTable* part;
            int32_t tableIndex;
            int32_t at;
            int32_t last;
            bool doingReflexive;
            int32_t bound[ExecutionParameters::MAX_ARITY];
            int32_t boundCount;
        };

        Frame frames[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t sp = 0;
        bool goOn = true;
        bool initFrame = true;

        while (true) {
            if (initFrame) {
                int32_t chosen = -1;
                JoinChainCandidates range;
                int32_t chosenSize = 0;
                bool chosenReflexive = false;
                bool chosenOpen = false;
                NameId chosenValue = 0;
                bool deadEnd = false;
                const uint64_t allowedMask = joinVisitorAllowedScopeMask(visitor, done + sp);
                for (int32_t k = 0; k < premiseCount; ++k) {
                    if (matched[k]) continue;
                    const JoinChainCandidates own = joinChainCandidates(table, premises[k], binding, allowedMask);
                    NameId value = 0;
                    const bool reflexive = joinReflexiveValue(table, premises[k], binding, value);
                    const bool open = joinReflexiveOpen(table, premises[k], binding);
                    const int32_t size = own.size + (reflexive ? 1 : 0);
                    if (size == 0 && !open) {
                        deadEnd = true;
                        break;
                    }
                    if (joinIsBetterPremiseChoice(chosen, chosenOpen, chosenSize, open, size)) {
                        chosen = k;
                        range = own;
                        chosenSize = size;
                        chosenReflexive = reflexive;
                        chosenOpen = open;
                        chosenValue = value;
                    }
                }
                if (deadEnd) {
                    initFrame = false;
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                assert(chosen >= 0 && "joinDescendGeneral: no unmatched premise below the premise count");
                matched[chosen] = true;
                Frame& f = frames[sp];
                f.chosen = chosen;
                f.range = range;
                f.allowedMask = allowedMask;
                f.chosenReflexive = chosenReflexive;
                f.chosenValue = chosenValue;
                f.part = &table;
                f.tableIndex = 0;
                f.at = range.range[0].first;
                f.last = range.range[0].last;
                f.doingReflexive = false;
                f.boundCount = 0;
            } else {
                Frame& f = frames[sp];
                joinUnbindVariables(binding, f.bound, f.boundCount);
                if (f.doingReflexive || !goOn) {
                    matched[f.chosen] = false;
                    if (sp == 0) return goOn;
                    --sp;
                    continue;
                }
                ++f.at;
            }

            Frame& f = frames[sp];
            const JoinAtom& atom = premises[f.chosen];
            const int32_t curDone = done + sp;
            bool descended = false;

            while (f.part != nullptr && goOn) {
                while (f.part != nullptr && f.at >= f.last) {
                    f.part = f.part->next;
                    ++f.tableIndex;
                    if (f.part != nullptr) {
                        f.at = f.range.range[f.tableIndex].first;
                        f.last = f.range.range[f.tableIndex].last;
                    }
                }
                if (f.part == nullptr) break;
                const int32_t r = f.range.range[f.tableIndex].row(f.at);
                if (f.part->rowNonIfIdx != nullptr && f.allowedMask != ~uint64_t{ 0 }
                    && ((f.allowedMask >> f.part->rowNonIfIdx[r]) & 1ULL) == 0) {
                    ++f.at;
                    continue;
                }
                if (distinct != nullptr
                    && joinRowTaken(premiseCount, matched, rowOf, f.chosen, f.part->base + r)) {
                    ++f.at;
                    continue;
                }
                f.boundCount = 0;
                if (!joinBindAtom(atom, f.part->rows[r], binding, f.bound, f.boundCount, distinct)) {
                    ++f.at;
                    continue;
                }
                if (visitor.accept(f.chosen, f.part->base + r, curDone)) {
                    rowOf[f.chosen] = f.part->base + r;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                    } else {
                        ++sp;
                        initFrame = true;
                        descended = true;
                        break;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
                ++f.at;
            }
            if (descended) continue;

            if (f.chosenReflexive && goOn) {
                joinBindReflexiveSides(atom, f.chosenValue, binding, f.bound, f.boundCount);
                if (visitor.accept(f.chosen, kJoinReflexiveRow, curDone)) {
                    rowOf[f.chosen] = kJoinReflexiveRow;
                    if (curDone + 1 == premiseCount) {
                        goOn = visitor.complete(binding, rowOf);
                    } else {
                        f.doingReflexive = true;
                        ++sp;
                        initFrame = true;
                        continue;
                    }
                }
                joinUnbindVariables(binding, f.bound, f.boundCount);
            }

            matched[f.chosen] = false;
            if (sp == 0) return goOn;
            --sp;
            initFrame = false;
        }
    }

    /// @brief Extend the bindings over the premises not yet matched, depth
    ///        first.
    ///
    /// @details
    /// Dispatches `done + 1 == premiseCount` to `joinDescendLastPremise`,
    /// `done + 2 == premiseCount` single-table rules (`premiseCount <= kJoinDescendCacheCap`)
    /// to `joinDescendTwoPremises`, deeper single-table rules (`premiseCount <= kJoinDescendCacheCap`)
    /// to `joinDescendSingleTableWithWorkspace` (when @p workspace is provided) or
    /// `joinDescendSingleTableCap<8>` / `<kJoinDescendCacheCap>`, and chained or deeper
    /// rules to `joinDescendGeneral`.
    ///
    /// At every step the unmatched premise with the fewest candidate rows is
    /// taken; a premise without any candidate ends the branch. For every
    /// candidate that fits (`joinBindAtom`), the visitor is asked whether the
    /// row may stand there (`accept`), and the walk goes one step deeper.
    /// When every premise is matched, the visitor receives the complete
    /// binding (`complete`). The walk stops at once when either visitor call
    /// returns false. In the free join (@p distinct null) one row may fill two
    /// premises. Under the distinct-values rule (`JoinDistinct`) no row fills
    /// two premises, no two variables of the rule take one value and no
    /// variable takes a fixed name of the rule's premises; the table then
    /// has no reflexive predicate (asserted).
    ///
    /// A positive equality premise of the table's reflexive predicate has one
    /// candidate more when one of its sides is known (`joinReflexiveValue`):
    /// it holds by reflexivity, its unbound side takes the known name, and
    /// the visitor receives `kJoinReflexiveRow` in place of a row index. Such a
    /// premise with both sides unbound stays open (`joinReflexiveOpen`) until
    /// every remaining unmatched premise is open, then reads rows only.
    ///
    /// The table may be the first of a chain (`JoinRowTable::next`), and
    /// read-only/allocation-free backtracking runs on caller-provided arrays.
    ///
    /// @tparam Visitor          Visitor type providing `accept` and `complete`.
    /// @param table             Row table (or head of chained row tables).
    /// @param premises          The rule's premises.
    /// @param premiseCount      Number of premises.
    /// @param done              Number of premises already matched.
    /// @param matched           Per-premise matched flags; restored on return.
    /// @param binding           Variable bindings array (`0`: unbound); restored on return.
    /// @param rowOf             Matched row indices (`kJoinReflexiveRow` for reflexivity).
    /// @param visitor           Receives `accept` and `complete` callbacks.
    /// @param distinct          Optional distinct-values constraint.
    /// @param precomputedMasks  Optional rule-level low-variable masks from `joinBuildPremiseVarMasks`.
    /// @param precomputedHigh   Optional rule-level high-variable flags from `joinBuildPremiseVarMasks`.
    /// @param workspace         Optional reusable `JoinSingleWorkspace` for single-table descent.
    /// @param baseCache         Optional rule-level `JoinPremiseCandCache` for `sp == 0` reuse.
    /// @param baseDeltaMask     Variables `< 64` bound since @p baseCache was populated.
    /// @param baseDeltaHigh     True when any variable `>= 64` was bound since @p baseCache.
    /// @param premSlices        Optional per-premise pre-resolved predicate slice slots.
    /// @return False when the visitor stopped the walk, true otherwise.
    template <class Visitor>
    bool joinDescend(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                     int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                     const JoinDistinct* distinct = nullptr,
                     const uint64_t* precomputedMasks = nullptr,
                     const bool* precomputedHigh = nullptr,
                     JoinSingleWorkspace* workspace = nullptr,
                     const JoinPremiseCandCache* baseCache = nullptr,
                     uint64_t baseDeltaMask = ~uint64_t{ 0 },
                     bool baseDeltaHigh = true,
                     const JoinPredSliceSlot* const* premSlices = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescend: the distinct-values rule reads x = x from its rows, never by reflexivity");
        assert(done >= 0 && done <= premiseCount
            && "joinDescend: done count outside premiseCount");
        if (done == premiseCount) return visitor.complete(binding, rowOf);
        assert(premiseCount - done <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "joinDescend: premise depth exceeds MAX_ADMISSION_KEY_ELEMENTS");

        if (done + 1 == premiseCount) {
            return joinDescendLastPremise(table, premises, premiseCount, done,
                                          matched, binding, rowOf, visitor, distinct,
                                          baseCache, baseDeltaMask, baseDeltaHigh,
                                          premSlices, precomputedMasks, precomputedHigh);
        }
        if (done + 2 == premiseCount && table.next == nullptr && premiseCount <= kJoinDescendCacheCap) {
            return joinDescendTwoPremises(table, premises, premiseCount, done,
                                          matched, binding, rowOf, visitor, distinct,
                                          baseCache, baseDeltaMask, baseDeltaHigh,
                                          premSlices, precomputedMasks, precomputedHigh);
        }
        if (table.next == nullptr && premiseCount <= kJoinDescendCacheCap) {
            if (workspace != nullptr) {
                return joinDescendSingleTableWithWorkspace(table, premises, premiseCount, done,
                                                           matched, binding, rowOf, visitor, *workspace,
                                                           distinct, precomputedMasks, precomputedHigh,
                                                           baseCache, baseDeltaMask, baseDeltaHigh,
                                                           premSlices);
            }
            if (premiseCount <= 8) {
                return joinDescendSingleTableCap<8>(table, premises, premiseCount, done,
                                                    matched, binding, rowOf, visitor, distinct,
                                                    precomputedMasks, precomputedHigh);
            }
            return joinDescendSingleTable(table, premises, premiseCount, done,
                                          matched, binding, rowOf, visitor, distinct,
                                          precomputedMasks, precomputedHigh);
        }
        return joinDescendGeneral(table, premises, premiseCount, done,
                                  matched, binding, rowOf, visitor, distinct);
    }
}
