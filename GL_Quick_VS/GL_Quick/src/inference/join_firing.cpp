/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "join_firing.hpp"
#include "burst_stop_line.hpp"
#include "hash_request_generator.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/demand_built_rules.hpp"
#include "../logical_block/bracket_opening_processor.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../logical_block/unknown_value.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/shared_fact_store.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <memory>
#include <optional>
#include <type_traits>

namespace gl {

namespace {

    /// @brief Count trailing zero bits in a nonzero 64-bit bitset word.
    /// @details Uses compiler intrinsics to pop active candidate bits in ascending rule order.
    /// @param x Nonzero 64-bit mask word.
    /// @return Zero-based index of the least significant set bit.
    inline int32_t ctz64(uint64_t x) noexcept {
        assert(x != 0 && "ctz64: word must be nonzero");
#ifdef _MSC_VER
        unsigned long idx = 0;
        _BitScanForward64(&idx, x);
        return static_cast<int32_t>(idx);
#else
        return __builtin_ctzll(x);
#endif
    }

    /// @brief Classify and pre-parse a candidate flat rule head against @p names.
    /// @details Returns `0` when @p text is non-flat or a fixed token retains any
    ///          `"u_"` substring after stripping one leading `u_`, `1` when flat
    ///          and all names resolved in @p names (populating @p out), and `2`
    ///          when structurally flat but a predicate or fixed name is absent.
    /// @param text          Rule head template string.
    /// @param names         Name map used for non-minting resolution.
    /// @param variableCount Rule variable count.
    /// @param out           Receives parsed `JoinAtom` when return value is `1`.
    /// @return Parse status code (`0`, `1`, or `2`).
    uint8_t parseHeadAtomStatic(const StrSpan& text, const NameMap& names,
                                int32_t variableCount, JoinAtom& out) {
        out = JoinAtom{};
        int32_t negation = 0;
        int32_t argCount = 0;
        StrSpan name;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        if (!SharedFactStore::flatAtom(text, negation, name, args, argCount)) return 0;
        out.nameId = names.lookup(name);
        out.negation = negation;
        out.arity = argCount;
        bool missing = (out.nameId == 0);
        for (int32_t a = 0; a < argCount; ++a) {
            const StrSpan token = args[a];
            int32_t number = 0;
            bool decimal = token.len > 0 && token.len <= 9;
            for (int32_t i = 0; i < token.len && decimal; ++i) {
                decimal = token.ptr[i] >= '0' && token.ptr[i] <= '9';
                if (decimal) number = number * 10 + (token.ptr[i] - '0');
            }
            if (decimal && number >= 1 && number <= variableCount && token.ptr[0] != '0') {
                out.variable[a] = number - 1;
                continue;
            }
            StrSpan fixed = token;
            if (startsWithSpan(fixed, "u_", 2)) fixed = StrSpan(fixed.ptr + 2, fixed.len - 2);
            if (fixed.len == 0 || containsSpan(fixed, StrSpan("u_", 2))) {
                out = JoinAtom{};
                return 0;
            }
            out.variable[a] = -1;
            out.fixedId[a] = names.lookup(fixed);
            if (out.fixedId[a] == 0) missing = true;
        }
        if (missing) {
            out = JoinAtom{};
            return 2;
        }
        return 1;
    }

    /// @brief Collect the 64-bit bitmask of rule variable indices referenced as substitution tokens in @p text.
    ///
    /// @details Uses `forEachSubstitutionToken` (matching `replaceKeysScratch`'s exact `[`/`,` ... `]`/`,`
    ///          boundary rule) and sets bit `(number - 1)` for every 1-based decimal token in `[1, variableCount]`.
    ///          Returns `false` if any referenced variable index is `>= 64` so callers disable the 64-bit cache.
    ///
    /// @param text          Rule value or admission-key template text.
    /// @param variableCount Number of variables declared by the rule (`>= 0`).
    /// @param maskOut       Accumulated 64-bit bitmask of referenced 0-based variable indices (OR-updated).
    /// @return True iff every referenced variable index fits in `[0, 63]`.
    bool collectTemplateUsedVars(const StrSpan& text, int32_t variableCount, uint64_t& maskOut) noexcept {
        bool ok = true;
        forEachSubstitutionToken(text, [&](StrSpan tok) {
            if (!ok || tok.len <= 0 || tok.len > 9 || tok.ptr[0] == '0') return;
            int32_t number = 0;
            for (int32_t i = 0; i < tok.len; ++i) {
                const char c = tok.ptr[i];
                if (c < '0' || c > '9') return;
                number = number * 10 + (c - '0');
            }
            if (number >= 1 && number <= variableCount) {
                const int32_t v = number - 1;
                if (v >= 64) { ok = false; return; }
                maskOut |= (uint64_t{ 1 } << v);
            }
        });
        return ok;
    }

    /// @brief Build an open-addressed O(1) slice index over sorted `JoinRow` entries.
    /// @details Groups contiguous `(nameId, negation, arity)` runs into power-of-two slots on @p arena,
    ///          recording the 64-bit union of row non-`_if_` scope indices when `scopeCount <= 64`.
    /// @param rows        Sorted `JoinRow` array.
    /// @param count       Number of rows.
    /// @param arena       Scratch arena owning the allocated slots.
    /// @param rowNonIfIdx Optional per-row non-`_if_` scope indices (`nullptr` disables masks).
    /// @param scopeCount  Number of distinct scopes (`<= 64` enables 64-bit scope masks).
    /// @return Populated `JoinPredSliceTable` (empty when @p count is `0`).
    JoinPredSliceTable buildPredSliceTable(const JoinRow* rows, int32_t count, ScratchArena& arena,
                                           const int16_t* rowNonIfIdx = nullptr, int32_t scopeCount = 0) {
        JoinPredSliceTable out;
        if (count <= 0) return out;
        int32_t sliceCount = 0;
        for (int32_t rowIndex = 0; rowIndex < count; ) {
            ++sliceCount;
            rowIndex = JoinFiring::findPredicateSliceEnd(rows, count, rowIndex);
        }
        int32_t cap = 16;
        while (cap < sliceCount * 2) cap <<= 1;
        auto* slots = reinterpret_cast<JoinPredSliceSlot*>(arena.resolve(arena.alloc(
            cap * static_cast<int32_t>(sizeof(JoinPredSliceSlot)),
            static_cast<int32_t>(alignof(JoinPredSliceSlot)))));
        std::memset(slots, 0, static_cast<std::size_t>(cap) * sizeof(JoinPredSliceSlot));
        const int32_t mask = cap - 1;
        const bool trackScopes = (rowNonIfIdx != nullptr && scopeCount > 0 && scopeCount <= 64);
        int32_t sliceId = 0;
        for (int32_t r = 0; r < count; ) {
            const JoinRow& rep = rows[r];
            int32_t rEnd = r + 1;
            while (rEnd < count && rows[rEnd].nameId == rep.nameId
                   && rows[rEnd].negation == rep.negation
                   && rows[rEnd].arity == rep.arity) {
                ++rEnd;
            }
            uint64_t scopeMask = ~uint64_t{ 0 };
            if (trackScopes) {
                scopeMask = 0;
                for (int32_t j = r; j < rEnd; ++j) {
                    const int16_t sIdx = rowNonIfIdx[j];
                    assert(sIdx >= 0 && sIdx < scopeCount
                        && "buildPredSliceTable: rowNonIfIdx out of scope range");
                    scopeMask |= (uint64_t{ 1 } << sIdx);
                }
            }
            const uint64_t k = JoinPredSliceTable::packKey(rep.nameId, rep.negation, rep.arity);
            int32_t pos = static_cast<int32_t>(JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(mask));
            while (slots[pos].key != 0) pos = (pos + 1) & mask;
            slots[pos] = JoinPredSliceSlot{ k, r, rEnd, sliceId++, scopeMask };
            r = rEnd;
        }
        out.slots = slots;
        out.mask = mask;
        out.sliceCount = sliceId;
        return out;
    }

    /// @brief Build an open-addressed O(1) range index over `(sliceId, arg[0])`.
    /// @details Scans rows sorted by `JoinRowTable::rowLess` and indexes contiguous `arg[0] > 0` runs,
    ///          recording the 64-bit union of row non-`_if_` scope indices when `scopeCount <= 64`.
    /// @param rows        Sorted `JoinRow` array.
    /// @param count       Number of rows.
    /// @param slices      Prebuilt slice table matching @p rows.
    /// @param arena       Scratch arena owning the allocated slots.
    /// @param rowNonIfIdx Optional per-row non-`_if_` scope indices (`nullptr` disables masks).
    /// @param scopeCount  Number of distinct scopes (`<= 64` enables 64-bit scope masks).
    /// @return Populated `JoinArgRangeTable` (empty when no arity-`>= 1` rows exist).
    JoinArgRangeTable buildArg0Index(const JoinRow* rows, int32_t count,
                                     const JoinPredSliceTable& slices, ScratchArena& arena,
                                     const int16_t* rowNonIfIdx = nullptr, int32_t scopeCount = 0) {
        JoinArgRangeTable out;
        if (count <= 0 || slices.slots == nullptr) return out;
        const int32_t runCount = scanJoinArgRangeRuns<false, false>(
            rows, nullptr, count, 0, slices, nullptr, 0);
        if (runCount == 0) return out;
        int32_t cap = 16;
        while (cap < runCount * 2) cap <<= 1;
        auto* slots = reinterpret_cast<JoinArgRangeSlot*>(arena.resolve(arena.alloc(
            cap * static_cast<int32_t>(sizeof(JoinArgRangeSlot)),
            static_cast<int32_t>(alignof(JoinArgRangeSlot)))));
        std::memset(slots, 0, static_cast<std::size_t>(cap) * sizeof(JoinArgRangeSlot));
        const int32_t mask = cap - 1;
        const bool trackScopes = (rowNonIfIdx != nullptr && scopeCount > 0 && scopeCount <= 64);
        for (int32_t sFirst = 0; sFirst < count; ) {
            const JoinRow& rep = rows[sFirst];
            const JoinPredSliceSlot* sl = slices.find(rep.nameId, rep.negation, rep.arity);
            const int32_t sLast = sl->last;
            if (rep.arity >= 1) {
                for (int32_t r = sFirst; r < sLast; ) {
                    const NameId val = rows[r].arg[0];
                    int32_t rEnd = r + 1;
                    while (rEnd < sLast && rows[rEnd].arg[0] == val) ++rEnd;
                    if (val > 0) {
                        uint64_t scopeMask = ~uint64_t{ 0 };
                        if (trackScopes) {
                            scopeMask = 0;
                            for (int32_t j = r; j < rEnd; ++j) {
                                const int16_t sIdx = rowNonIfIdx[j];
                                assert(sIdx >= 0 && sIdx < scopeCount
                                    && "buildArg0Index: rowNonIfIdx out of scope range");
                                scopeMask |= (uint64_t{ 1 } << sIdx);
                            }
                        }
                        const uint64_t k = JoinArgRangeTable::packKey(sl->sliceId, val);
                        int32_t pos = static_cast<int32_t>(
                            JoinPredSliceTable::mixKey(k) & static_cast<uint64_t>(mask));
                        while (slots[pos].key != 0) pos = (pos + 1) & mask;
                        slots[pos] = JoinArgRangeSlot{ k, r, rEnd, scopeMask };
                    }
                    r = rEnd;
                }
            }
            sFirst = sLast;
        }
        out.slots = slots;
        out.mask = mask;
        return out;
    }

    /// @brief Build an open-addressed O(1) exact-row content table over sorted `JoinRow` entries.
    /// @details Collapses equal-content adjacent runs into single `[first, last)` ranges.
    /// @param rows  Sorted `JoinRow` array.
    /// @param count Number of rows.
    /// @param arena Scratch arena owning the allocated slots.
    /// @return Populated `JoinExactRowTable`.
    JoinExactRowTable buildExactRowTable(const JoinRow* rows, int32_t count, ScratchArena& arena) {
        JoinExactRowTable out;
        out.rows = rows;
        if (count <= 0) return out;
        int32_t uniqueCount = 0;
        for (int32_t rowIndex = 0; rowIndex < count; ) {
            ++uniqueCount;
            rowIndex = JoinFiring::findSameContentEnd(rows, count, rowIndex);
        }
        const int32_t capacity = JoinFiring::nextHashTableCapacity(uniqueCount);
        JoinExactRowSlot* slots = JoinFiring::allocZeroedScratchArray<JoinExactRowSlot>(arena, capacity);
        const int32_t mask = capacity - 1;
        for (int32_t rowIndex = 0; rowIndex < count; ) {
            const int32_t rowEnd = JoinFiring::findSameContentEnd(rows, count, rowIndex);
            const uint64_t rowHash = JoinExactRowTable::hashRow(rows[rowIndex]);
            int32_t position = static_cast<int32_t>(rowHash & static_cast<uint64_t>(mask));
            while (slots[position].hash != 0) position = (position + 1) & mask;
            slots[position] = JoinExactRowSlot{ rowHash, rowIndex, rowEnd };
            rowIndex = rowEnd;
        }
        out.slots = slots;
        out.mask = mask;
        return out;
    }

    /// @brief Precompute compact scope compatibility, ancestor, and gate flags for one block.
    /// @details Collects `MAIN_ID`, all live row scopes, all alive own-rule scopes, and
    ///          ancestor parents of `_if_` scopes so `joinFactScopes` stays closed inside the table.
    ///          Sets `out.overflow = true` if distinct scopes exceed `JoinScopeTable::kMaxFastScopes`.
    /// @param body  Block whose scopes and closed filters are indexed.
    /// @param rows  Sorted rows of the current burst.
    /// @param arena Scratch arena owning matrix and lookup allocations.
    /// @param out   Receives the initialized `JoinScopeTable`.
    /// @return Nothing.
    void buildScopeTable(const Memory& body, const JoinBlockRows& rows,
                         ScratchArena& arena, JoinScopeTable& out) {
        out = JoinScopeTable{};
        const NameMap& nm = body.nameMap;
        NameId tmpScopes[JoinScopeTable::kMaxFastScopes];
        int32_t S = 0;
        const auto addOne = [&](NameId s) {
            assert(s > 0 && "buildScopeTable: expected a minted validity id");
            for (int32_t i = 0; i < S; ++i) {
                if (tmpScopes[i] == s) return;
            }
            if (S >= JoinScopeTable::kMaxFastScopes) {
                out.overflow = true;
                return;
            }
            tmpScopes[S++] = s;
        };
        const auto addWithIfParents = [&](NameId s) {
            while (s > 0 && !out.overflow) {
                addOne(s);
                if (out.overflow || s == NameMap::MAIN_ID || !ScopeSyntax::isIfScope(nm, s)) break;
                s = nm.parentOf(s);
            }
        };
        addOne(NameMap::MAIN_ID);
        for (int32_t r = 0; r < rows.count && !out.overflow; ++r) {
            addWithIfParents(body.intEncodedStatements[rows.rows[r].source].validityId);
        }
        for (int32_t i = 0; i < body.joinRules.rules.size() && !out.overflow; ++i) {
            const JoinRuleRecord& rec = body.joinRules.rules[i];
            if (body.joinRules.alive(rec)) addWithIfParents(rec.validityId);
        }
        if (out.overflow) return;

        out.scopeCount = S;
        out.scopes = JoinFiring::allocScratchArray<NameId>(arena, S);
        out.joinMatrix = JoinFiring::allocScratchArray<int16_t>(arena, S * S);
        out.nonIfJoinMatrix = JoinFiring::allocScratchArray<int16_t>(arena, S * S);
        out.isAncMatrix = JoinFiring::allocScratchArray<uint8_t>(arena, S * S);
        out.nonIfOf = JoinFiring::allocScratchArray<int16_t>(arena, S);
        out.scopeFiltered = JoinFiring::allocScratchArray<uint8_t>(arena, S);
        out.scopeIsOrint = JoinFiring::allocScratchArray<uint8_t>(arena, S);

        const int32_t cap = JoinFiring::nextHashTableCapacity(S);
        out.mapSlots = JoinFiring::allocScratchArray<JoinScopeTable::MapSlot>(arena, cap);
        out.mapMask = cap - 1;
        for (int32_t p = 0; p < cap; ++p) out.mapSlots[p] = JoinScopeTable::MapSlot{};

        for (int32_t i = 0; i < S; ++i) {
            out.scopes[i] = tmpScopes[i];
            const uint64_t h = JoinPredSliceTable::mixKey(
                static_cast<uint64_t>(static_cast<uint32_t>(tmpScopes[i])));
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(out.mapMask));
            while (out.mapSlots[pos].scopeId != 0) pos = (pos + 1) & out.mapMask;
            out.mapSlots[pos] = JoinScopeTable::MapSlot{ tmpScopes[i], static_cast<int16_t>(i) };
        }

        const bool anyFilter = !body.intValidityNamesToFilter.empty();
        for (int32_t i = 0; i < S; ++i) {
            const NameId sid = out.scopes[i];
            NameId cur = sid;
            while (cur != NameMap::MAIN_ID && ScopeSyntax::isIfScope(nm, cur)) {
                out.hasAnyIfScope = true;
                cur = nm.parentOf(cur);
            }
            const int16_t nonIfIdx = out.findIdx(cur);
            assert(nonIfIdx >= 0 && "buildScopeTable: non-if projection missing from scope set");
            out.nonIfOf[i] = nonIfIdx;

            uint8_t filtered = 0;
            if (anyFilter) {
                for (int32_t ancK = 0, ancN = nm.ancLen(sid); ancK < ancN; ++ancK) {
                    if (body.intValidityNamesToFilter.contains(nm.ancAt(sid, ancK))) {
                        filtered = 1;
                        break;
                    }
                }
            }
            out.scopeFiltered[i] = filtered;
            const StrSpan view = nm.decodeView(sid);
            out.scopeIsOrint[i] = containsSpan(view, StrSpan("_orint_", 7)) ? 1 : 0;
        }

        for (int32_t a = 0; a < S; ++a) {
            const NameId sa = out.scopes[a];
            uint64_t compatMask = 0;
            for (int32_t b = 0; b < S; ++b) {
                const NameId sb = out.scopes[b];
                out.isAncMatrix[a * S + b] =
                    (nm.comparable(sa, sb) && nm.deeperOf(sa, sb) == sb) ? uint8_t{ 1 } : uint8_t{ 0 };
                const int16_t nonIfJoined = nm.comparable(sa, sb)
                    ? out.findIdx(nm.deeperOf(sa, sb)) : int16_t{ -1 };
                out.nonIfJoinMatrix[a * S + b] = nonIfJoined;
                if (S <= 64 && nonIfJoined >= 0 && out.scopeFiltered[nonIfJoined] == 0) {
                    compatMask |= (uint64_t{ 1 } << b);
                }
                NameId joined = 0;
                if (ScopeSyntax::joinFactScopes(nm, sa, sb, joined, body.stepHeadContradictionScope)) {
                    const int16_t jIdx = out.findIdx(joined);
                    assert(jIdx >= 0 && "buildScopeTable: joined scope missing from closed set");
                    out.joinMatrix[a * S + b] = jIdx;
                } else {
                    out.joinMatrix[a * S + b] = -1;
                }
            }
            if (S <= 64) out.nonIfCompatMask[a] = compatMask;
        }
    }

    /// @brief Preformatted 1-based decimal key spans `"1"`..`"256"` (`MAX_KEY_SLOTS`).
    ///
    /// @details Holds fixed ASCII representations in a contiguous table so
    ///          `BlockJoin::complete` builds variable-substitution `StrReplacement`
    ///          pairs with zero per-binding `std::snprintf` or scratch allocations.
    struct VarDecimalKeyTable {
        char buf[ExecutionParameters::MAX_KEY_SLOTS * 4];
        StrSpan keys[ExecutionParameters::MAX_KEY_SLOTS];

        /// @brief Populate the preformatted decimal strings `"1"`..`"256"`.
        ///
        /// @details Writes each 1-based decimal integer contiguously into `buf` and
        ///          binds `keys[i]` to the resulting slice for `0 <= i < MAX_KEY_SLOTS`.
        VarDecimalKeyTable() {
            int32_t at = 0;
            for (int32_t i = 0; i < ExecutionParameters::MAX_KEY_SLOTS; ++i) {
                const int32_t v = i + 1;
                const int32_t start = at;
                if (v >= 100) buf[at++] = static_cast<char>('0' + (v / 100));
                if (v >= 10) buf[at++] = static_cast<char>('0' + ((v / 10) % 10));
                buf[at++] = static_cast<char>('0' + (v % 10));
                keys[i] = StrSpan(buf + start, at - start);
            }
        }
    };

    /// @brief Return the process-wide preformatted decimal variable key table.
    ///
    /// @details Uses C++11 thread-safe function-local static initialization; read-only
    ///          for all concurrent workers during Phase 2 join evaluation.
    ///
    /// @return Immutable reference to the shared `VarDecimalKeyTable`.
    const VarDecimalKeyTable& varDecimalKeys() {
        static const VarDecimalKeyTable table;
        return table;
    }

    /// @brief Materialize a plain flat head atom directly from @p head and @p binding
    ///        onto @p scratchArena when no bound variable contains `"u_"`.
    ///
    /// @details Computes `(!)?(pred[arg0,...,arg_{n-1}])` in a single allocation without
    ///          running `replaceKeysScratch` + `replaceUSubstringsScratch`. Falls back to
    ///          `false` whenever any bound variable's text contains `"u_"` so `u_`-stripping
    ///          remains byte-for-byte identical to the template substitution path.
    ///
    /// @param head         Pre-parsed rule head (`JoinRuleView::head`, `headIsRow == true`).
    /// @param binding      Current complete variable binding.
    /// @param nm           Firing block's name map (read-only).
    /// @param scratchArena Caller's scratch arena receiving the formatted text.
    /// @param out          Receives the formatted text span on success.
    /// @param checkU       True to verify variable values do not contain `"u_"`.
    /// @return True when @p out was formatted; false to fall back to template replacement.
    bool tryFormatFlatHead(const JoinAtom& head, const NameId* binding, const NameMap& nm,
                           ScratchArena& scratchArena, StrSpan& out, bool checkU = true) {
        assert(head.nameId != 0 && "tryFormatFlatHead: head predicate must be valid");
        const StrSpan pred = nm.decodeView(head.nameId);
        StrSpan argSpans[ExecutionParameters::MAX_ARITY];
        int32_t totalArgLen = 0;
        for (int32_t a = 0; a < head.arity; ++a) {
            const NameId id = head.variable[a] >= 0 ? binding[head.variable[a]] : head.fixedId[a];
            assert(id != 0 && "tryFormatFlatHead: every head argument must be bound or fixed");
            const StrSpan span = nm.decodeView(id);
            if (checkU && head.variable[a] >= 0 && containsSpan(span, StrSpan("u_", 2))) return false;
            argSpans[a] = span;
            totalArgLen += span.len;
        }
        const bool neg = head.negation != 0;
        const int32_t len = (neg ? 1 : 0) + 1 + pred.len + 1
            + totalArgLen + (head.arity > 1 ? (head.arity - 1) : 0) + 2;
        char* buf = scratchArena.allocBytes(len);
        int32_t at = 0;
        if (neg) buf[at++] = '!';
        buf[at++] = '(';
        std::memcpy(buf + at, pred.ptr, static_cast<std::size_t>(pred.len));
        at += pred.len;
        buf[at++] = '[';
        for (int32_t a = 0; a < head.arity; ++a) {
            if (a > 0) buf[at++] = ',';
            const StrSpan& s = argSpans[a];
            if (s.len > 0) {
                std::memcpy(buf + at, s.ptr, static_cast<std::size_t>(s.len));
                at += s.len;
            }
        }
        buf[at++] = ']';
        buf[at++] = ')';
        assert(at == len && "tryFormatFlatHead: formatted length mismatch");
        out = StrSpan(buf, len);
        return true;
    }

    /// @brief One 64-byte slot in the monotonic per-part flat head cache.
    ///
    /// @details
    /// Acts as a zero-allocation read-through cache in front of monotonic
    /// `JoinChunkDedup::headKeys` / `headEntries` (and `JC_FORMAT_DROP` known-head
    /// drops) for flat head atoms up to arity `12` (`kArityCap = 12`, fitting one
    /// 64-byte cache line with `validityId == 0` as the empty sentinel).
    /// Retained monotonically across ascending chunks of one worker part; cross-chunk
    /// upgrades never mutate earlier-chunk `FiringRecord`s, preserving [I-406].
    struct FastHeadCacheSlot {
        static constexpr int32_t kArityCap = 12;
        static constexpr int32_t kDroppedKnownSentinel = -2;
        NameId validityId = 0;
        NameId nameId = 0;
        int32_t entryIdx = -1;
        uint16_t hash16 = 0;
        uint8_t negation = 0;
        uint8_t arity = 0;
        NameId arg[kArityCap]{};
    };
    static_assert(sizeof(FastHeadCacheSlot) == 64, "FastHeadCacheSlot fits one 64-byte cache line");

    /// @brief One 64-byte slot in the per-rule epoch-stamped binding cache for marker and demand rules.
    ///
    /// @details
    /// Deduplicates repeated firings of the same marker or demand rule with identical
    /// `(hitValidityId, levelMaskOrZero, binding[usedVars])` before formatting strings or
    /// entering `fireRuleRecord`. Reset in O(1) by incrementing `epoch` on every `joinRule` call.
    struct RuleBindingDedupSlot {
        static constexpr int32_t kVarCap = 8;
        uint64_t hash = 0;
        uint64_t levelMask = 0;
        uint32_t epoch = 0;
        NameId validityId = 0;
        NameId vals[kVarCap]{};
        uint8_t varCount = 0;
        uint8_t pad[7]{};
    };
    static_assert(sizeof(RuleBindingDedupSlot) == 64, "RuleBindingDedupSlot fits one 64-byte cache line");

    /// @brief Compute a 64-bit hash for `(validityId, levelMask, vals[0..varCount))`.
    /// @details Mixes deposit scope, level bitmask, arity, and bound variable values via SplitMix64.
    /// @param validityId Target deposit scope `NameId` (`> 0`).
    /// @param levelMask  64-bit level bitmask (or `0` when levels are not part of dedup identity).
    /// @param vals       Projected variable values (`varCount <= RuleBindingDedupSlot::kVarCap`).
    /// @param varCount   Number of projected variables.
    /// @return 64-bit hash value.
    inline uint64_t hashRuleBinding(NameId validityId, uint64_t levelMask,
                                    const NameId* vals, int32_t varCount) noexcept {
        assert(validityId > 0 && varCount >= 0 && varCount <= RuleBindingDedupSlot::kVarCap
            && "hashRuleBinding: invalid binding key");
        uint64_t h = JoinPredSliceTable::mixKey(
            (static_cast<uint64_t>(static_cast<uint32_t>(validityId)) << 8)
            ^ static_cast<uint64_t>(varCount));
        if (levelMask != 0) h = JoinPredSliceTable::mixKey(h ^ levelMask);
        for (int32_t i = 0; i < varCount; ++i) {
            h = JoinPredSliceTable::mixKey(h ^ static_cast<uint64_t>(static_cast<uint32_t>(vals[i])));
        }
        return h;
    }

    /// @brief Test whether @p slot matches `(h, epoch, validityId, levelMask, vals[0..varCount))`.
    /// @details Checks epoch and hash first before comparing scope, level mask, count, and values.
    /// @param slot       Candidate 64-byte cache line.
    /// @param h          Precomputed `hashRuleBinding(...)`.
    /// @param epoch      Active rule epoch.
    /// @param validityId Target deposit scope `NameId`.
    /// @param levelMask  64-bit level bitmask (or `0`).
    /// @param vals       Projected variable values.
    /// @param varCount   Number of projected variables.
    /// @return True iff @p slot holds this exact key in @p epoch.
    inline bool ruleBindingSlotMatches(const RuleBindingDedupSlot& slot, uint64_t h, uint32_t epoch,
                                       NameId validityId, uint64_t levelMask,
                                       const NameId* vals, int32_t varCount) noexcept {
        if (slot.epoch != epoch || slot.hash != h) return false;
        if (slot.validityId != validityId || slot.levelMask != levelMask
            || slot.varCount != static_cast<uint8_t>(varCount)) {
            return false;
        }
        for (int32_t i = 0; i < varCount; ++i) {
            if (slot.vals[i] != vals[i]) return false;
        }
        return true;
    }

    /// @brief Compute a 64-bit hash for `(validityId, probe)` in `FastHeadCacheSlot`.
    /// @details Mixes `validityId` with `JoinExactRowTable::hashRow(probe)` via SplitMix64.
    /// @param validityId Target deposit scope `NameId` (`> 0`).
    /// @param probe      Instantiated flat head atom (`arity <= FastHeadCacheSlot::kArityCap`).
    /// @return 64-bit hash value.
    inline uint64_t hashFastHead(NameId validityId, const JoinRow& probe) noexcept {
        assert(validityId > 0 && probe.nameId > 0
            && probe.arity >= 0 && probe.arity <= FastHeadCacheSlot::kArityCap
            && "hashFastHead: invalid head probe");
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(validityId)) << 32)
            ^ static_cast<uint64_t>(static_cast<uint32_t>(probe.nameId));
        h = JoinPredSliceTable::mixKey(h ^ (static_cast<uint64_t>(probe.negation != 0 ? 1u : 0u) << 8)
                                         ^ static_cast<uint64_t>(probe.arity));
        for (int32_t a = 0; a < probe.arity; ++a) {
            h = JoinPredSliceTable::mixKey(
                h ^ static_cast<uint64_t>(static_cast<uint32_t>(probe.arg[a])));
        }
        return h;
    }

    /// @brief Test whether @p slot matches `(h16, validityId, probe)` exactly.
    /// @details Checks scope, 16-bit tag, predicate, polarity, arity, and arguments.
    /// @param slot       Candidate 64-byte cache line.
    /// @param h16        Upper 16 bits of `hashFastHead(validityId, probe)`.
    /// @param validityId Target deposit scope `NameId` (`> 0`).
    /// @param probe      Instantiated flat head atom.
    /// @return True iff @p slot holds this exact `(scope, atom)` key.
    inline bool fastHeadSlotMatches(const FastHeadCacheSlot& slot, uint16_t h16,
                                    NameId validityId, const JoinRow& probe) noexcept {
        if (slot.validityId != validityId || slot.hash16 != h16 || slot.nameId != probe.nameId
            || slot.negation != static_cast<uint8_t>(probe.negation != 0 ? 1 : 0)
            || slot.arity != static_cast<uint8_t>(probe.arity)) {
            return false;
        }
        for (int32_t a = 0; a < probe.arity; ++a) {
            if (slot.arg[a] != probe.arg[a]) return false;
        }
        return true;
    }

    /// @brief Mix a 64-bit key into a well-distributed slot hash for temporary tables.
    ///
    /// @details Applies SplitMix64 finalizer bit-mixing so sequential `(originalId, validityId)`
    ///          statement keys distribute evenly in linear-probed scratch hash tables.
    ///
    /// @param key Packed 64-bit statement key.
    /// @return Mixed 64-bit hash value.
    uint64_t hashInt64Key(int64_t key) noexcept {
        uint64_t h = static_cast<uint64_t>(key);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    }

    /// @brief One block's join in one burst: what the binder's visitor and a
    ///        complete binding read.
    ///
    /// @details
    /// The visitor of `joinDescend`: `accept` keeps the premises before the
    /// seed premise off the seed set, `complete` fires a binding in the first
    /// pool of the burst whose novelty condition it meets and watches for a
    /// deactivating head.
    struct BlockJoin {
        const Memory& body;
        HashRuleEvaluator& evaluator;
        unsigned coreId;
        SealedPageSet& sealedPages;
        std::atomic<int64_t>& doomLine;
        ScratchArena& genArena;
        const JoinBlockRows& rows;
        JoinRowTable table;
        SealedRecordCursor<FiringRecord> cursor;
        int32_t currentPool = 0;     ///< the logical pool being joined
        int32_t completedPools = 0;  ///< the pools the current rule already joined this burst
        const JoinRuleView* rule = nullptr;
        int32_t seedPremise = -1;
        uint8_t seedMask = 0;
        JoinSingleWorkspace* singleWs = nullptr;
        int64_t rulesRead = 0;       ///< the rules read in the current batch (runtime tracker)
        bool stopped = false;
        // The numbered work of the block (JoinFiring::fireBlock): the steps
        // walked so far, the chunk this part holds, the chunk of the step
        // being fired, the block's shared claim counter, this part's place
        // among the block's parts and the rows its join tried.
        int64_t step = 0;
        int64_t heldChunk = -1;
        int64_t firedChunk = 0;
        std::atomic<int64_t>* chunkClaims = nullptr;
        int32_t ordinal = 0;
        int64_t work = 0;
        // A block fired as one part holds every chunk: its steps are
        // numbered, and it claims nothing and reads no stop line of others.
        bool wholeBlock = true;
        void (*onChunkAdvance)(void*) = nullptr;
        void* onChunkAdvanceCtx = nullptr;
        FiringPremises premises;
        JoinCitationCache citations;  ///< the burst's shared citations (D-874)
        // The restricted setting (ProverParameters::join_request_limits,
        // join_distinct_binding): a complete binding passes the hash
        // engine's request gates; every rule binds distinct values.
        const HashRequestGenerator* requestGates = nullptr;
        bool requestLimits = false;
        bool distinctBinding = false;
        const uint8_t* rowPredMarks = nullptr;   ///< per block NameId bitmask (`0x01`/`0x02`/`0x04`/`0x08`)
        int32_t rowPredMarkCount = 0;
        uint64_t ownPresentBloom = 0;
        const uint8_t* storeRowPredMarks = nullptr;
        int32_t storeRowPredMarkCount = 0;
        uint64_t storePresentBloom = 0;
        const uint64_t* storeEligiblePresent = nullptr;
        int32_t storeEligibleWordCount = 0;
        int32_t* storeToBlock = nullptr;         ///< per-worker lazy store->block NameId cache (-1 = uncached)
        int32_t storeToBlockCount = 0;
        bool unitGate = false;                   ///< some row of the block is a unit fact (JoinFiring::markUnitRows)
        int8_t ruleUniversal = -1;               ///< the current rule names anchor arguments only (-1: not asked)
        const JoinRowMeta* rowMeta = nullptr;
        const JoinScopeTable* scopeTable = nullptr;
        JoinExactRowTable exactRowIndex{};
        uint8_t* mainKnownDropSafe = nullptr;
        const char* cachedRuleData = nullptr;
        char ruleDataBuf[4096]{};
        int32_t maxLenHypoKey = 0;
        int32_t maxSec = 0;
        int32_t maxSecOrint = 0;
        const uint8_t* argHasU = nullptr;
        int32_t argHasUCount = 0;
        FastHeadCacheSlot* fastCacheSlots = nullptr;
        int32_t fastCacheMask = 0;
        RuleBindingDedupSlot* ruleDedupSlots = nullptr;
        int32_t ruleDedupMask = 0;
        uint32_t ruleDedupEpoch = 0;
        int32_t ruleUsedVars[RuleBindingDedupSlot::kVarCap]{};
        int32_t ruleUsedVarCount = 0;
        bool ruleDedupEligible = false;
        bool compressorMode = false;
        bool incubatorMode = false;
        bool banDisintegration = false;
        bool isAnchorBlock = false;
        bool anyPureRow = false;
        bool anyRowArgHasEmbeddedU = false;

        /// @brief Reset the per-rule 4-way binding cache in O(1) time for a new marker/demand rule.
        /// @details Increments `ruleDedupEpoch`, clearing storage only on 32-bit wraparound.
        /// @return Nothing.
        void beginRuleDedup() noexcept {
            ++ruleDedupEpoch;
            if (ruleDedupEpoch == 0) {
                std::memset(ruleDedupSlots, 0,
                    static_cast<std::size_t>(ruleDedupMask + 1) * sizeof(RuleBindingDedupSlot));
                ruleDedupEpoch = 1;
            }
        }

        /// @brief Probe the 4-way per-rule binding cache for `(validityId, levelMask, vals)`.
        /// @details Inspects up to four consecutive slots starting at `h & ruleDedupMask`.
        /// @param h          Precomputed `hashRuleBinding(...)`.
        /// @param validityId Target deposit scope `NameId`.
        /// @param levelMask  64-bit level bitmask (or `0`).
        /// @param vals       Projected variable values.
        /// @param varCount   Number of projected variables.
        /// @return True iff this exact binding key was already processed for the active rule.
        bool hasRuleBinding(uint64_t h, NameId validityId, uint64_t levelMask,
                            const NameId* vals, int32_t varCount) const noexcept {
            const int32_t base = static_cast<int32_t>(h & static_cast<uint64_t>(ruleDedupMask));
            for (int32_t p = 0; p < 4; ++p) {
                const RuleBindingDedupSlot& slot = ruleDedupSlots[(base + p) & ruleDedupMask];
                if (slot.epoch != ruleDedupEpoch) return false;
                if (ruleBindingSlotMatches(slot, h, ruleDedupEpoch, validityId, levelMask, vals, varCount))
                    return true;
            }
            return false;
        }

        /// @brief Insert `(validityId, levelMask, vals)` into the 4-way per-rule binding cache.
        /// @details Claims the first matching or expired slot in the 4-way set, or evicts slot 0.
        /// @param h          Precomputed `hashRuleBinding(...)`.
        /// @param validityId Target deposit scope `NameId`.
        /// @param levelMask  64-bit level bitmask (or `0`).
        /// @param vals       Projected variable values.
        /// @param varCount   Number of projected variables.
        /// @return Nothing.
        void storeRuleBinding(uint64_t h, NameId validityId, uint64_t levelMask,
                              const NameId* vals, int32_t varCount) noexcept {
            const int32_t base = static_cast<int32_t>(h & static_cast<uint64_t>(ruleDedupMask));
            int32_t target = base;
            for (int32_t p = 0; p < 4; ++p) {
                const int32_t pos = (base + p) & ruleDedupMask;
                const RuleBindingDedupSlot& slot = ruleDedupSlots[pos];
                if (slot.epoch != ruleDedupEpoch
                    || ruleBindingSlotMatches(slot, h, ruleDedupEpoch, validityId, levelMask, vals, varCount)) {
                    target = pos;
                    break;
                }
            }
            RuleBindingDedupSlot& dst = ruleDedupSlots[target];
            dst.hash = h;
            dst.levelMask = levelMask;
            dst.epoch = ruleDedupEpoch;
            dst.validityId = validityId;
            dst.varCount = static_cast<uint8_t>(varCount);
            for (int32_t i = 0; i < varCount; ++i) dst.vals[i] = vals[i];
        }

        /// @brief Return the 64-bit non-`_if_` scope compatibility bitmask at search depth @p curDone.
        /// @details Reads `scopeTable->nonIfCompatMask[depthState[curDone].nonIfScopeIdx]` when
        ///          `!scopeTable->overflow && scopeTable->scopeCount <= 64`, or `~0ULL` otherwise.
        /// @param curDone Number of already-matched premises (`0 <= curDone <= kMaxPremises`).
        /// @return 64-bit bitmask of non-`_if_` scope indices compatible with the current prefix.
        uint64_t allowedScopeMaskAt(int32_t curDone) const noexcept {
            if (scopeTable == nullptr || scopeTable->overflow
                || scopeTable->scopeCount <= 1 || scopeTable->scopeCount > 64) {
                return ~uint64_t{ 0 };
            }
            assert(curDone >= 0 && curDone <= FiringPremises::kMaxPremises
                && "BlockJoin::allowedScopeMaskAt: depth out of range");
            return scopeTable->nonIfCompatMask[depthState[curDone].nonIfScopeIdx];
        }

        /// @brief Probe the 4-way monotonic flat head cache for `(validityId, probe)`.
        /// @details Searches up to four consecutive slots from `h & fastCacheMask`.
        /// @param h          Precomputed `hashFastHead(validityId, probe)`.
        /// @param validityId Target deposit scope `NameId`.
        /// @param probe      Instantiated flat head atom (`arity <= FastHeadCacheSlot::kArityCap`).
        /// @return Cached entry index (`>= 0` for `headEntries`, `-2` for dropped known head), or `-1` on miss.
        int32_t findFastHead(uint64_t h, NameId validityId, const JoinRow& probe) const noexcept {
            const uint16_t h16 = static_cast<uint16_t>(h >> 48);
            const int32_t base = static_cast<int32_t>(h & static_cast<uint64_t>(fastCacheMask));
            for (int32_t p = 0; p < 4; ++p) {
                const FastHeadCacheSlot& slot = fastCacheSlots[(base + p) & fastCacheMask];
                if (slot.validityId == 0) return -1;
                if (fastHeadSlotMatches(slot, h16, validityId, probe)) return slot.entryIdx;
            }
            return -1;
        }

        /// @brief Insert or update `(validityId, probe) -> entryIdx` in the 4-way monotonic flat head cache.
        /// @details Claims the first matching or empty slot in the 4-slot neighborhood, or replaces
        ///          slot 0 deterministically when all four slots are occupied.
        /// @param h          Precomputed `hashFastHead(validityId, probe)`.
        /// @param validityId Target deposit scope `NameId` (`> 0`).
        /// @param probe      Instantiated flat head atom (`arity <= FastHeadCacheSlot::kArityCap`).
        /// @param entryIdx   `headEntries` index (`>= 0`) or `FastHeadCacheSlot::kDroppedKnownSentinel`.
        /// @return Nothing.
        void storeFastHead(uint64_t h, NameId validityId, const JoinRow& probe, int32_t entryIdx) noexcept {
            const uint16_t h16 = static_cast<uint16_t>(h >> 48);
            const int32_t base = static_cast<int32_t>(h & static_cast<uint64_t>(fastCacheMask));
            int32_t target = base;
            for (int32_t p = 0; p < 4; ++p) {
                const int32_t pos = (base + p) & fastCacheMask;
                const FastHeadCacheSlot& slot = fastCacheSlots[pos];
                if (slot.validityId == 0 || fastHeadSlotMatches(slot, h16, validityId, probe)) {
                    target = pos;
                    break;
                }
            }
            FastHeadCacheSlot& dst = fastCacheSlots[target];
            dst.validityId = validityId;
            dst.nameId = probe.nameId;
            dst.entryIdx = entryIdx;
            dst.hash16 = h16;
            dst.negation = static_cast<uint8_t>(probe.negation != 0 ? 1 : 0);
            dst.arity = static_cast<uint8_t>(probe.arity);
            for (int32_t a = 0; a < probe.arity; ++a) dst.arg[a] = probe.arg[a];
        }

        /// @brief Test whether any bound variable argument of @p head contains `"u_"`.
        ///
        /// @details Reads the block's precomputed `JoinPreparedBlock::argHasU` flags for
        ///          each variable slot of @p head so one `"u_"` argument elsewhere in the
        ///          block no longer disables `exactRowIndex` or forces `"u_"` scanning on
        ///          unrelated rules and bindings.
        ///
        /// @param head    Flat rule head atom.
        /// @param binding Complete variable bindings.
        /// @return True when any bound variable slot holds a `NameId` whose decoded text contains `"u_"`.
        bool headHasEmbeddedU(const JoinAtom& head, const NameId* binding) const noexcept {
            if (!anyRowArgHasEmbeddedU) return false;
            for (int32_t a = 0; a < head.arity; ++a) {
                if (head.variable[a] < 0) continue;
                const NameId id = binding[head.variable[a]];
                assert(id > 0 && id < argHasUCount
                    && "BlockJoin::headHasEmbeddedU: bound variable NameId out of range");
                if (argHasU[id] != uint8_t{ 1 }) return true;
            }
            return false;
        }

        /// @brief Verify that every bound variable slot of @p head is confirmed free of `"u_"`.
        ///
        /// @details Unlike `headHasEmbeddedU`, also verifies reflexive-bound names when
        ///          `table.reflexiveNameId != 0` by checking `argHasU[id] == 1` directly,
        ///          guaranteeing that `tryFormatFlatHead` is a 1-to-1 function of `(head, binding)`
        ///          without `"u_"` stripping.
        ///
        /// @param head    Flat rule head atom.
        /// @param binding Complete variable bindings.
        /// @return True iff every variable argument of @p head is verified free of `"u_"`.
        bool headArgsVerifiedNoU(const JoinAtom& head, const NameId* binding) const noexcept {
            if (!anyRowArgHasEmbeddedU && table.reflexiveNameId == 0) return true;
            if (argHasU == nullptr) return false;
            for (int32_t a = 0; a < head.arity; ++a) {
                if (head.variable[a] < 0) continue;
                const NameId id = binding[head.variable[a]];
                assert(id > 0 && id < argHasUCount
                    && "BlockJoin::headArgsVerifiedNoU: bound variable NameId out of range");
                if (argHasU[id] != uint8_t{ 1 }) return false;
            }
            return true;
        }

        /// @brief Monotone check matching `BlockJoin::complete`'s `completedPools` drop.
        /// @details Because `used` only grows by bitwise OR as premises match, any
        ///          subtree satisfying a completed pool's novelty predicate is
        ///          guaranteed to be discarded at `complete`.
        /// @param used Union of `rows.flags` across premises matched so far.
        /// @return True when every completion of this prefix is already covered.
        bool completedPoolsPrune(uint8_t used) const noexcept {
            if ((completedPools & JoinRuleStore::kPoolMailed) != 0
                && (used & JoinFiring::kRowLocal) != 0) {
                return true;
            }
            if ((completedPools & JoinRuleStore::kPoolAll) != 0
                && ((used & JoinFiring::kRowNewLocal) != 0
                    || ((used & JoinFiring::kRowMail) != 0 && (used & JoinFiring::kRowLocal) != 0))) {
                return true;
            }
            if ((completedPools & JoinRuleStore::kPoolLocal) != 0
                && (used & JoinFiring::kRowMail) != 0) {
                return true;
            }
            return false;
        }

        /// @brief Incremental scope, purity, level-mask, iteration, and request-gate summary at search depth `d`.
        struct DepthState {
            static constexpr int32_t kFastSecCap = 8;
            uint64_t levelMask = 0;
            int16_t nonIfScopeIdx = 0;
            uint8_t used = 0;
            uint8_t pure = 1;
            uint8_t hasLocalSet = 0;
            uint8_t levelOverflow = 0;
            uint8_t nonExemptScopes = 0;
            uint8_t commonIsOrint = 0;
            uint8_t secCount = 0;
            uint8_t secOverflow = 0;
            int32_t maxIteration = -1;
            NameId hypoValidityId = 0;
            NameId nonExemptValidityId = 0;
            NameId commonValidityId = 0;
            NameId sec[kFastSecCap]{};
        };
        DepthState depthState[FiringPremises::kMaxPremises + 1]{};

        /// @brief Initialize depth-0 state from the active rule and check its own scope filter.
        /// @details Seeds `nonIfScopeIdx`, clears per-rule lazy blob cache, and prunes closed rule scopes.
        /// @return True when the rule's own scope is not closed; false to prune immediately.
        bool initRuleDepthState() noexcept {
            DepthState s{};
            s.nonIfScopeIdx = rule->ruleNonIfScopeIdx;
            depthState[0] = s;
            cachedRuleData = nullptr;
            if (scopeTable != nullptr && !scopeTable->overflow
                && scopeTable->scopeFiltered[rule->ruleNonIfScopeIdx] != 0) {
                return false;
            }
            return true;
        }

        /// @brief Fold one candidate premise row onto @p in and test incremental pruning gates.
        /// @details Checks covered-pool pruning, purity (`requiresPure`), associative non-`_if_` scope
        ///          compatibility, closed-scope filters, goal-backtrack scope containment, `_hypo_`
        ///          rules, and distinct secondary witness caps before copying request-gate state.
        /// @param out Receives the updated state at depth `d + 1`.
        /// @param in  State at depth `d`.
        /// @param row Row index in `rows.rows`, or `kJoinReflexiveRow`.
        /// @return True when the branch survives purity, scope compatibility, filter, and request gates.
        bool foldRowIntoDepthState(DepthState& out, const DepthState& in, int32_t row) const noexcept {
            uint8_t nextUsed = in.used;
            uint8_t isPure = 1;
            uint8_t isHypo = 0;
            uint8_t isMainAnchor = 0;
            uint8_t inLocalSet = 0;
            uint8_t rowLvOver = 0;
            uint64_t rowLvMask = 0;
            NameId valId = NameMap::MAIN_ID;
            int16_t nonIfIdx = 0;
            uint8_t isOrint = 0;
            int32_t maxIter = -1;
            uint8_t rowSecCount = 0;
            const NameId* rowSec = nullptr;
            if (row != kJoinReflexiveRow) {
                nextUsed = static_cast<uint8_t>(nextUsed | rows.flags[row]);
                if (completedPoolsPrune(nextUsed)) return false;
                const JoinRowMeta& m = rowMeta[row];
                isPure = m.isPure;
                if (isPure == 0 && rule->requiresPure) return false;
                isHypo = m.isHypo;
                isMainAnchor = m.isMainAnchor;
                inLocalSet = m.inLocalSet;
                rowLvMask = m.levelMask;
                rowLvOver = m.levelOverflow;
                valId = m.validityId;
                nonIfIdx = m.nonIfScopeIdx;
                maxIter = m.maxIteration;
                rowSecCount = m.secCount;
                rowSec = m.sec;
                if (scopeTable != nullptr && !scopeTable->overflow) {
                    assert(m.scopeIdx >= 0 && "foldRowIntoDepthState: missing row scope index");
                    isOrint = scopeTable->scopeIsOrint[m.scopeIdx];
                } else if (requestLimits && valId != NameMap::MAIN_ID && maxSecOrint > maxSec) {
                    isOrint = containsSpan(body.nameMap.decodeView(valId), StrSpan("_orint_", 7)) ? 1 : 0;
                }
            }
            int16_t nextNonIf = in.nonIfScopeIdx;
            if (scopeTable != nullptr && !scopeTable->overflow) {
                assert(nonIfIdx >= 0 && nonIfIdx < scopeTable->scopeCount
                    && "foldRowIntoDepthState: nonIfIdx out of range");
                const int32_t S = scopeTable->scopeCount;
                if (S <= 64) {
                    if (((scopeTable->nonIfCompatMask[in.nonIfScopeIdx] >> nonIfIdx) & uint64_t{ 1 }) == 0)
                        return false;
                    nextNonIf = scopeTable->nonIfJoinMatrix[in.nonIfScopeIdx * S + nonIfIdx];
                    assert(nextNonIf >= 0 && scopeTable->scopeFiltered[nextNonIf] == 0
                        && "foldRowIntoDepthState: compat mask disagrees with join matrix");
                } else {
                    nextNonIf = scopeTable->nonIfJoinMatrix[in.nonIfScopeIdx * S + nonIfIdx];
                    if (nextNonIf < 0) return false;
                    if (scopeTable->scopeFiltered[nextNonIf] != 0) return false;
                }
                if (rule->isGoalBacktrack && nextNonIf != rule->ruleNonIfScopeIdx) return false;
            }
            out.levelMask = in.levelMask | rowLvMask;
            out.levelOverflow = static_cast<uint8_t>(in.levelOverflow | rowLvOver);
            out.nonIfScopeIdx = nextNonIf;
            out.used = nextUsed;
            out.pure = (isPure == 0) ? uint8_t{ 0 } : in.pure;
            out.hasLocalSet = static_cast<uint8_t>(in.hasLocalSet | inLocalSet);
            out.maxIteration = (maxIter > in.maxIteration) ? maxIter : in.maxIteration;
            if (!requestLimits) {
                out.secOverflow = 0;
                return true;
            }
            out.hypoValidityId = in.hypoValidityId;
            out.nonExemptValidityId = in.nonExemptValidityId;
            out.commonValidityId = in.commonValidityId;
            out.nonExemptScopes = in.nonExemptScopes;
            out.commonIsOrint = in.commonIsOrint;
            out.secCount = in.secCount;
            out.secOverflow = in.secOverflow;
            if (isHypo != 0) {
                if (rule->premiseCount > maxLenHypoKey) return false;
                if (out.hypoValidityId != 0 && out.hypoValidityId != valId) return false;
                if (out.nonExemptScopes > 1) return false;
                if (out.nonExemptScopes == 1 && out.nonExemptValidityId != valId) return false;
                out.hypoValidityId = valId;
            }
            if (isMainAnchor == 0) {
                if (out.hypoValidityId != 0 && valId != out.hypoValidityId) return false;
                if (out.nonExemptScopes == 0) {
                    out.nonExemptScopes = 1;
                    out.nonExemptValidityId = valId;
                } else if (out.nonExemptScopes == 1 && out.nonExemptValidityId != valId) {
                    out.nonExemptScopes = 2;
                }
            }
            if (out.commonValidityId == 0) {
                out.commonValidityId = valId;
                out.commonIsOrint = isOrint;
            } else if (out.commonValidityId != valId) {
                out.commonValidityId = -1;
                out.commonIsOrint = 0;
            }
            const int32_t activeCap = (out.commonIsOrint != 0 && maxSecOrint > maxSec) ? maxSecOrint : maxSec;
            for (uint8_t s = 0; s < in.secCount; ++s) out.sec[s] = in.sec[s];
            if (out.secOverflow == 0) {
                if (rowSecCount == uint8_t{ 0xFF }) {
                    if (activeCap <= 4) return false;
                    out.secOverflow = 1;
                } else {
                    for (uint8_t si = 0; si < rowSecCount; ++si) {
                        const NameId id = rowSec[si];
                        bool found = false;
                        for (uint8_t s = 0; s < out.secCount; ++s) {
                            if (out.sec[s] == id) { found = true; break; }
                        }
                        if (!found) {
                            if (static_cast<int32_t>(out.secCount) >= activeCap) return false;
                            if (out.secCount >= DepthState::kFastSecCap) {
                                out.secOverflow = 1;
                                break;
                            }
                            out.sec[out.secCount++] = id;
                        }
                    }
                }
            }
            if (static_cast<int32_t>(out.secCount) > activeCap) return false;
            if (out.secOverflow != 0 && activeCap <= 4) return false;
            return true;
        }

        /// @brief Whether a row may stand for a premise.
        ///
        /// @details
        /// A premise holding by reflexivity (`kJoinReflexiveRow`) is no row
        /// of any set, so it may stand everywhere.
        ///
        /// @param premise The premise's index in the rule.
        /// @param row     The row's index in the block rows, or
        ///                `kJoinReflexiveRow`.
        /// @param done    The premises matched before this one. In the
        ///                unseeded batch a first row (`done` 0) is one step
        ///                of the block's numbered work (`takeStep`).
        /// @return False for a premise before the seed premise and a row of
        ///         the seed set, for a first row of the unseeded batch
        ///         whose step this part does not fire, or when incremental
        ///         scope/purity/request-gate checks reject @p row.
        bool accept(int32_t premise, int32_t row, int32_t done) {
            if (done == 0) {
                assert(seedPremise < 0 && "BlockJoin::accept: only the unseeded batch descends from no premise");
                if (!takeStep()) return false;
                return foldRowIntoDepthState(depthState[1], depthState[0], row);
            }
            ++work;
            if (row != kJoinReflexiveRow && premise <= seedPremise && (rows.flags[row] & seedMask) != 0)
                return false;
            return foldRowIntoDepthState(depthState[done + 1], depthState[done], row);
        }

        /// @brief Pass over the steps before the chunk this part holds.
        ///
        /// @details
        /// The steps between the walk and the first step of the held chunk
        /// belong to chunks other parts hold. A run of seed rows is passed
        /// by counting, without a look at its rows, so a part's walk costs
        /// one range lookup per rule and premise, not one visit per row.
        ///
        /// @param available The steps the caller can pass now (the seed rows
        ///                  left in its range; `>= 1`).
        /// @return The steps passed and counted, at most @p available; 0
        ///         when the next step is in the held chunk or a claim is
        ///         due (`takeStep` decides it).
        int64_t passSteps(int64_t available) {
            assert(available >= 1 && "BlockJoin::passSteps: the caller holds a step to pass");
            if (wholeBlock || stopped || heldChunk < 0) return 0;
            const int64_t before = heldChunk * JoinFiring::kJoinChunkSteps - step;
            if (before <= 0) return 0;
            const int64_t passed = before < available ? before : available;
            step += passed;
            return passed;
        }

        /// @brief Whether the block's stop line lies before a chunk.
        ///
        /// @param chunk A chunk of the block's numbered work.
        /// @return True when a deactivating head fired in an earlier chunk:
        ///         the finalize leaves this chunk's records out.
        bool stopLineBefore(int64_t chunk) const {
            const int64_t line = doomLine.load(std::memory_order_relaxed);
            return line != kNoDoomLine && doomLinePosition(line) < chunk;
        }

        /// @brief Count one step of the block's numbered work and say
        ///        whether this part fires it.
        ///
        /// @details
        /// Every part of a block walks the same steps in the same order.
        /// A part holds one chunk at a time; when its walk leaves that
        /// chunk it claims the block's next free one, which is never behind
        /// its walk because claims are handed out in ascending order. It
        /// fires the steps of the chunk it holds and passes over the others,
        /// which other parts hold. A chunk after the stop line's ends the
        /// part: its claims only ascend.
        ///
        /// @return True when the step is fired by this part.
        /// @see passSteps — the walk's fast way over other parts' chunks.
        bool takeStep() {
            if (stopped) return false;
            const int64_t chunk = step++ / JoinFiring::kJoinChunkSteps;
            if (wholeBlock) {
                assert(chunk <= INT32_MAX && "BlockJoin::takeStep: the chunk number overflows the record field");
                firedChunk = chunk;
                ++work;
                return true;
            }
            if (chunk > heldChunk) {
                if (heldChunk >= 0 && onChunkAdvance != nullptr) {
                    onChunkAdvance(onChunkAdvanceCtx);
                    onChunkAdvance = nullptr;
                }
                heldChunk = chunkClaims->fetch_add(1, std::memory_order_relaxed);
                assert(heldChunk >= chunk && "BlockJoin::takeStep: a claimed chunk lies behind the walk");
            }
            if (chunk != heldChunk) return false;
            if (stopLineBefore(chunk)) {
                stopped = true;
                return false;
            }
            assert(chunk <= INT32_MAX && "BlockJoin::takeStep: the chunk number overflows the record field");
            firedChunk = chunk;
            ++work;
            return true;
        }

        /// @brief Fire one complete binding.
        ///
        /// @param binding The variables' values.
        /// @param rowOf   Per premise, its row's index in the block rows.
        /// @return False when a fired head deactivated the block.
        bool complete(const NameId* binding, const int32_t* rowOf);

        /// @brief Whether the current rule's head under a binding is a row
        ///        of the block at `main`.
        ///
        /// @param binding The variables' values (complete).
        /// @return True when some row has the head's content and its
        ///         statement's scope is `main`.
        bool headIsMainRow(const NameId* binding) const {
            const JoinRow probe = joinAtomRow(rule->head, binding);
            const std::pair<int32_t, int32_t> range = table.rowsLike(probe, probe.arity);
            for (int32_t r = range.first; r < range.second; ++r) {
                assert(rowMeta != nullptr && "BlockJoin::headIsMainRow: missing row metadata");
                if (rowMeta[r].hasUnchangeableArg == 0
                    && body.intEncodedStatements[rows.rows[r].source].validityId == NameMap::MAIN_ID) {
                    return true;
                }
            }
            return false;
        }

        /// @brief Assert that every non-equality, non-anchor premise predicate is marked used as a premise core.
        ///
        /// @details Checks the precomputed `rowPredMarks` bitmask (`0x08` negated / `0x04` positive)
        ///          first and falls back to `usedAsPremiseCore` only on misses.
        ///
        /// @param view         Rule view whose premises are verified.
        /// @param equalityName Block `NameId` for `"="`.
        /// @return Nothing.
        /// @invariant Diagnostic assertion helper; zero allocation.
        GL_FORCEINLINE void assertRulePremiseCoresUsed(const JoinRuleView& view, NameId equalityName) const {
            for (int32_t premiseIndex = 0; premiseIndex < view.premiseCount; ++premiseIndex) {
                const JoinAtom& atom = view.premises[premiseIndex];
                if (rowPredMarks != nullptr && atom.nameId > 0 && atom.nameId < rowPredMarkCount) {
                    const uint8_t coreBit = atom.negation != 0 ? uint8_t{ 0x08 } : uint8_t{ 0x04 };
                    if ((rowPredMarks[atom.nameId] & coreBit) != 0) continue;
                }
                if (atom.nameId == equalityName
                    || startsWithSpan(body.nameMap.decodeView(atom.nameId), "Anchor", 6)) continue;
                assert(usedAsPremiseCore(body, atom.nameId, atom.negation)
                    && "JoinFiring: a rule premise reads a core that is not used as a premise");
            }
        }

        /// @brief Finalize `ownRule`, join @p rule across @p seed, and mark @p visited.
        ///
        /// @details Shared dispatch tail for both the cached-metadata and fallback paths in `joinPool`:
        ///          computes `rule.ownRule` from pool membership, forwards prior pool visitation flags
        ///          via `completedPools`, invokes `joinRule`, and records `currentPool` in @p visited.
        ///
        /// @param rule      Prepared rule view to join.
        /// @param store     Source rule store owning @p record.
        /// @param record    Rule store record being dispatched.
        /// @param seed      Active seed set (`nullptr` for unseeded new-local batch).
        /// @param side      Theorem store side (`nullptr` for own block store).
        /// @param visited   Per-rule pool visitation bitmask array.
        /// @param ruleIndex Index of @p record inside @p store.
        /// @return Nothing.
        /// @invariant Preserves exact pool-visitation and `completedPools` ordering.
        GL_FORCEINLINE void dispatchPoolRule(JoinRuleView& rule, const JoinRuleStore& store,
                                             const JoinRuleRecord& record, const JoinSeeds* seed,
                                             const StoreSide* side, uint8_t* visited, int32_t ruleIndex);
    };

    bool BlockJoin::complete(const NameId* binding, const int32_t* rowOf) {
        const int32_t count = rule->premiseCount;
        // Unit facts alone fire nothing: a plain head rule or non-goal
        // admission marker that names no object but the anchor's is not fired
        // on a binding whose informative premises (neither the anchor nor a
        // typing) are two or more and are all unit facts. `ordis2Demand`,
        // `goalDemand`, and `goalBacktrack` records still fire
        // (D-1147).
        if (unitGate && JoinFiring::unitFactsAlone(*rule, rowOf, rows)) {
            if (ruleUniversal < 0) {
                const LmvBlobView ruleData(rule->data, rule->dataLength);
                ruleUniversal = JoinFiring::ruleNamesAnchorOnly(rule->premises, rule->premiseCount,
                    rule->ruleIn->decodeView(ruleData.valueId()), body.nameMap,
                    rows.unitAnchorArgs, rows.unitAnchorArgCount) ? 1 : 0;
            }
            if (ruleUniversal != 0) return true;
        }
        const DepthState& finalState = depthState[count];
        const uint8_t used = finalState.used;
        // The pools whose novelty condition this binding meets: the rules
        // mailed this burst need a local row, all rules a new local row or a
        // mail row with a local row, the local rules a mail row, the new
        // local rules any rows. The binding fires in the first pool of the
        // burst that meets it and is skipped in every later one, so one rule
        // in several pools fires each binding once
        // (D-873).
        int32_t eligible = JoinRuleStore::kPoolNewLocal;
        if ((used & JoinFiring::kRowLocal) != 0) eligible |= JoinRuleStore::kPoolMailed;
        if ((used & JoinFiring::kRowNewLocal) != 0
            || ((used & JoinFiring::kRowMail) != 0 && (used & JoinFiring::kRowLocal) != 0))
            eligible |= JoinRuleStore::kPoolAll;
        if ((used & JoinFiring::kRowMail) != 0) eligible |= JoinRuleStore::kPoolLocal;
        if ((eligible & currentPool) == 0) return true;
        if ((eligible & completedPools) != 0) return true;
        // A deactivating head of an earlier chunk ended the block's join
        // (another part's: a block fired as one part stops itself).
        if (!wholeBlock && stopLineBefore(firedChunk)) {
            stopped = true;
            return false;
        }

        NameId consensusValidityId = NameMap::MAIN_ID;
        NameId hitValidityId = NameMap::MAIN_ID;
        int16_t hitScopeIdx = 0;
        const bool fastScopes = (scopeTable != nullptr && !scopeTable->overflow);
        if (fastScopes) {
            const int32_t S = scopeTable->scopeCount;
            int16_t consensusScopeIdx = 0;
            if (!scopeTable->hasAnyIfScope && rule->ruleScopeIdx == 0) {
                consensusScopeIdx = finalState.nonIfScopeIdx;
                hitScopeIdx = consensusScopeIdx;
            } else {
                for (int32_t q = 0; q < count; ++q) {
                    const int16_t pIdx = (rowOf[q] == kJoinReflexiveRow)
                        ? int16_t{ 0 } : rowMeta[rowOf[q]].scopeIdx;
                    assert(pIdx >= 0 && pIdx < S && "BlockJoin::complete: premise scope index out of range");
                    consensusScopeIdx = scopeTable->joinMatrix[consensusScopeIdx * S + pIdx];
                    if (consensusScopeIdx < 0) return true;
                }
                hitScopeIdx = (rule->ruleScopeIdx == 0)
                    ? consensusScopeIdx
                    : scopeTable->joinMatrix[consensusScopeIdx * S + rule->ruleScopeIdx];
                if (hitScopeIdx < 0) return true;
            }
            if (scopeTable->scopeFiltered[consensusScopeIdx] != 0) return true;
            if (hitScopeIdx != consensusScopeIdx && scopeTable->scopeFiltered[hitScopeIdx] != 0) return true;
            if (rule->isGoalBacktrack && hitScopeIdx != rule->ruleScopeIdx) return true;
            consensusValidityId = scopeTable->scopes[consensusScopeIdx];
            hitValidityId = scopeTable->scopes[hitScopeIdx];
        }

        // Known-head and known-demand O(1) exact-row drop before formatting or copying LMV bytes.
        JoinRow headProbe{};
        std::pair<int32_t, int32_t> exactRange{ 0, 0 };
        bool haveHeadProbe = false;
        const bool headHasU = rule->headIsRow && headHasEmbeddedU(rule->head, binding);
        const bool headNoU = rule->headIsRow && headArgsVerifiedNoU(rule->head, binding);
        if (fastScopes && rule->headIsRow && !headHasU) {
            RT_SCOPE_HERE("JC_EXACT_DROP");
            if (rule->isDemandRule) {
                headProbe = joinAtomRow(rule->head, binding);
                exactRange = exactRowIndex.find(headProbe);
                haveHeadProbe = true;
                const int32_t S = scopeTable->scopeCount;
                const std::pair<int32_t, int32_t> range = exactRowIndex.find(headProbe);
                for (int32_t r = range.first; r < range.second; ++r) {
                    if (rowMeta[r].hasUnchangeableArg == 0
                        && scopeTable->isAncMatrix[rowMeta[r].scopeIdx * S + hitScopeIdx] != 0) {
                        return true;
                    }
                }
            } else {
                if (premises.skipKnownHead && rule->isHeadRule) {
                    headProbe = joinAtomRow(rule->head, binding);
                    haveHeadProbe = true;
                    const std::pair<int32_t, int32_t> range = exactRowIndex.find(headProbe);
                    for (int32_t r = range.first; r < range.second; ++r) {
                        if (rowMeta[r].hasUnchangeableArg == 0
                            && rowMeta[r].validityId == NameMap::MAIN_ID) return true;
                    }
                }
                if (premises.dropKnownHead && !compressorMode
                    && rule->isHeadRule && !rule->isInductionHypothesis && rule->gatedEntry < 0) {
                    if (!haveHeadProbe) {
                        headProbe = joinAtomRow(rule->head, binding);
                        haveHeadProbe = true;
                    }
                    const int32_t S = scopeTable->scopeCount;
                    const std::pair<int32_t, int32_t> range = exactRowIndex.find(headProbe);
                    for (int32_t r = range.first; r < range.second; ++r) {
                        if (rowMeta[r].hasUnchangeableArg != 0) continue;
                        if (scopeTable->isAncMatrix[rowMeta[r].scopeIdx * S + hitScopeIdx] == 0) continue;
                        if (hitValidityId != NameMap::MAIN_ID) return true;
                        uint8_t& dropState = mainKnownDropSafe[r];
                        if (dropState == 0) {
                            const NameId headId = rowMeta[r].originalId;
                            assert(headId != 0 && "BlockJoin::complete: known row carries zero originalId");
                            const bool kept = JoinFiring::mainKnownHeadMustBeKept(body, headId, StrSpan{}, coreId);
                            dropState = kept ? uint8_t{ 2 } : uint8_t{ 1 };
                        }
                        if (dropState == uint8_t{ 1 }) return true;
                        break;
                    }
                }
            }
        } else if (premises.skipKnownHead && rule->isHeadRule && rule->headIsRow && !headHasU
                   && headIsMainRow(binding)) {
            return true;
        }

        // Per-rule monotonic binding dedup for marker and demand rules before formatting or firing.
        const bool needDemandLvMask =
            rule->isDemandRule && !rule->isGoalNearMiss && !rule->isGoalBacktrack;
        const bool useRuleDedup = ruleDedupEligible && fastScopes
            && (!requestLimits || finalState.secOverflow == 0)
            && (!needDemandLvMask || (finalState.levelOverflow == 0 && !rule->ruleLevelOverflow));
        uint64_t ruleDedupHash = 0;
        uint64_t ruleDedupLvMask = 0;
        NameId ruleDedupVals[RuleBindingDedupSlot::kVarCap]{};
        if (useRuleDedup) {
            ruleDedupLvMask = needDemandLvMask ? (finalState.levelMask | rule->ruleLevelMask) : uint64_t{ 0 };
            for (int32_t vi = 0; vi < ruleUsedVarCount; ++vi) {
                ruleDedupVals[vi] = binding[ruleUsedVars[vi]];
            }
            ruleDedupHash = hashRuleBinding(hitValidityId, ruleDedupLvMask, ruleDedupVals, ruleUsedVarCount);
            if (hasRuleBinding(ruleDedupHash, hitValidityId, ruleDedupLvMask, ruleDedupVals, ruleUsedVarCount))
                return true;
        }

        const bool canEarlyDrop = rule->headIsRow && rule->isHeadRule && rule->gatedEntry < 0
            && (premises.skipKnownHead
                || (fastScopes && premises.dropKnownHead && !compressorMode
                    && !rule->isInductionHypothesis));
        JoinChunkDedup* const chunkDedup = premises.chunkDedup;
        const bool fastPlainEligible = chunkDedup != nullptr && fastCacheSlots != nullptr
            && fastScopes && !compressorMode
            && headNoU && rule->head.arity <= FastHeadCacheSlot::kArityCap
            && rule->isHeadRule && rule->gatedEntry < 0
            && !rule->isInductionHypothesis && !rule->isBracketRule;
        uint64_t fastHeadHash = 0;
        if (fastPlainEligible) {
            RT_SCOPE_HERE("JC_FAST_CHUNK_DEDUP");
            if (!haveHeadProbe) {
                headProbe = joinAtomRow(rule->head, binding);
                haveHeadProbe = true;
            }
            fastHeadHash = hashFastHead(hitValidityId, headProbe);
            const int32_t cachedIdx = findFastHead(fastHeadHash, hitValidityId, headProbe);
            if (cachedIdx == FastHeadCacheSlot::kDroppedKnownSentinel) {
                if (canEarlyDrop) return true;
            } else if (cachedIdx >= 0
                       && (!requestLimits || finalState.secOverflow == 0)
                       && finalState.levelOverflow == 0
                       && !rule->ruleLevelOverflow
                       && !(incubatorMode && body.primedForContradiction && !isAnchorBlock
                            && rule->ownRule && rule->disintegrationAllowed)) {
                ChunkHeadEntry e = chunkDedup->headEntries[cachedIdx];
                if (e.bestLevelMaskValid) {
                    const uint64_t totalMask = finalState.levelMask | rule->ruleLevelMask;
                    const int32_t iteration = finalState.maxIteration + 1;
                    bool dnd = !rule->disintegrationAllowed;
                    if (incubatorMode && !banDisintegration && !dnd) {
                        if (isAnchorBlock || !(rule->ownRule || finalState.hasLocalSet != 0)) {
                            dnd = true;
                        }
                    }
                    const bool aod = rule->allowOrDisintegration;
                    const bool betterLevels = HashRuleEvaluator::levelMaskLexLess(totalMask, e.bestLevelMask);
                    const bool betterIt = iteration >= 0 && (e.bestIteration < 0 || iteration < e.bestIteration);
                    const bool betterDnd = !dnd && e.bestDnd;
                    const bool betterAod = aod && !e.bestAod;
                    if (!betterLevels) {
                        if (betterIt || betterDnd || betterAod) {
                            const int32_t curChunk = static_cast<int32_t>(firedChunk);
                            chunkDedup->beginChunk(curChunk);
                            if (betterIt) e.bestIteration = iteration;
                            e.bestDnd = e.bestDnd && dnd;
                            e.bestAod = e.bestAod || aod;
                            assert(e.recordPtr != nullptr
                                && "BlockJoin::complete: fastHeadCache entry missing record pointer");
                            if (e.chunk == curChunk) {
                                chunkDedup->headEntries.setAt(cachedIdx, e);
                                e.recordPtr->doNotDisintegrate = e.bestDnd;
                                e.recordPtr->allowOrDisintegration = e.bestAod;
                                if (betterIt) e.recordPtr->iteration = e.bestIteration;
                            } else {
                                assert(e.chunk < curChunk
                                    && "BlockJoin::complete: fastHeadCache entry chunk ahead of firedChunk");
                                FiringRecord rec = *e.recordPtr;
                                rec.joinChunk = curChunk;
                                rec.doNotDisintegrate = e.bestDnd;
                                rec.allowOrDisintegration = e.bestAod;
                                rec.iteration = e.bestIteration;
                                FiringRecord& stored = sealedPages.appendRecordMutable(rec);
                                const FiringRecord* seen = cursor.next();
                                assert(seen == &stored && cursor.next() == nullptr
                                    && "BlockJoin::complete: cursor out of sync after cross-chunk clone");
                                (void)seen;
                                e.chunk = curChunk;
                                e.recordPtr = &stored;
                                chunkDedup->headEntries.setAt(cachedIdx, e);
                            }
                        }
                        return true;
                    }
                }
            }
        }

        ScratchArena& scratchArena = scratchArenas().forSlot(coreId);
        ScratchScope decimals(scratchArena);
        StrSpan prebuiltHead;
        const bool checkHeadU = headHasU || table.reflexiveNameId != 0;
        bool triedFormatHead = false;
        premises.prebuiltHeadId = 0;
        premises.prebuiltHeadIdKnown = false;
        premises.prebuiltHitValidityId = fastScopes ? hitValidityId : NameId{ 0 };
        premises.prebuiltKnownChecked = false;
        premises.prebuiltAlreadyKnown = false;
        if (canEarlyDrop) {
            RT_SCOPE_HERE("JC_FORMAT_DROP");
            triedFormatHead = true;
            if (tryFormatFlatHead(rule->head, binding, body.nameMap, scratchArena, prebuiltHead,
                                  checkHeadU)) {
                const NameId headId = body.nameMap.lookup(prebuiltHead);
                premises.prebuiltHeadId = headId;
                premises.prebuiltHeadIdKnown = true;
                bool checkedShared = false;
                bool inShared = false;
                if (premises.skipKnownHead) {
                    if (headId != 0
                        && gl::StatementKnowledge::ancestorKnown(body, headId, NameMap::MAIN_ID, true)) {
                        if (fastPlainEligible) {
                            storeFastHead(fastHeadHash, hitValidityId, headProbe,
                                          FastHeadCacheSlot::kDroppedKnownSentinel);
                        }
                        return true;
                    }
                    if (body.readsSharedFacts) {
                        checkedShared = true;
                        inShared = gl::sharedFactStore().factOfText(prebuiltHead) >= 0;
                        if (inShared) {
                            if (fastPlainEligible) {
                                storeFastHead(fastHeadHash, hitValidityId, headProbe,
                                              FastHeadCacheSlot::kDroppedKnownSentinel);
                            }
                            return true;
                        }
                    }
                }
                if (fastScopes && premises.dropKnownHead && !compressorMode
                    && !rule->isInductionHypothesis) {
                    bool alreadyKnown = false;
                    if (!(premises.skipKnownHead && hitValidityId == NameMap::MAIN_ID)) {
                        alreadyKnown = headId != 0
                            && gl::StatementKnowledge::ancestorKnown(body, headId, hitValidityId, true);
                        if (!alreadyKnown && body.readsSharedFacts) {
                            alreadyKnown = checkedShared
                                ? inShared
                                : (gl::sharedFactStore().factOfText(prebuiltHead) >= 0);
                        }
                    }
                    if (alreadyKnown) {
                        const bool kept = (hitValidityId == NameMap::MAIN_ID)
                            && JoinFiring::mainKnownHeadMustBeKept(body, headId, prebuiltHead, coreId);
                        if (!kept) {
                            if (fastPlainEligible) {
                                storeFastHead(fastHeadHash, hitValidityId, headProbe,
                                              FastHeadCacheSlot::kDroppedKnownSentinel);
                            }
                            return true;
                        }
                        premises.prebuiltKnownChecked = true;
                        premises.prebuiltAlreadyKnown = true;
                    } else {
                        premises.prebuiltKnownChecked = true;
                        premises.prebuiltAlreadyKnown = false;
                    }
                }
            }
        }

        const IntEncodedExpr* premiseRows[FiringPremises::kMaxPremises];
        IntEncodedExpr reflexive[FiringPremises::kMaxPremises];
        for (int32_t q = 0; q < count; ++q) {
            if (rowOf[q] != kJoinReflexiveRow) {
                premiseRows[q] = &body.intEncodedStatements[rows.rows[rowOf[q]].source];
                continue;
            }
            const JoinAtom& atom = rule->premises[q];
            const NameId value = atom.variable[0] >= 0 ? binding[atom.variable[0]] : atom.fixedId[0];
            JoinFiring::reflexivePremise(atom.nameId, value, reflexive[q]);
            premiseRows[q] = &reflexive[q];
        }
        // Only rare secondary-overflow candidates (> kFastSecCap) need the slow fallback gate pass.
        if (requestLimits && finalState.secOverflow != 0
            && !requestGates->requestGatesPass(premiseRows, static_cast<NameId>(count), body,
                                               NameMap::MAIN_ID)) return true;
        RT_SCOPE_HERE("JOIN_FIRE_BINDING");
        const ArenaOffset mark = genArena.cursor();
        citations.rowOf = rowOf;
        bool premisesReady = false;
        if (fastScopes) {
            HashRuleEvaluator::populateVerifiedFiringPremises(
                body, premiseRows, count, consensusValidityId,
                finalState.pure != 0, finalState.maxIteration, premises,
                finalState.levelMask, finalState.levelOverflow == 0);
            premisesReady = true;
        } else {
            premisesReady = evaluator.prepareFiringPremises(
                body, premiseRows, count, genArena, premises, /*eagerLevels=*/false);
        }
        premises.lastPlainHeadEntryIdx = -1;
        if (premisesReady) {
            const char* ruleData = rule->data;
            if (ruleData == nullptr) {
                if (cachedRuleData != nullptr) {
                    ruleData = cachedRuleData;
                } else if (rule->dataLength <= static_cast<int32_t>(sizeof(ruleDataBuf))) {
                    assert(rule->store != nullptr && "BlockJoin::complete: missing backing store");
                    rule->store->data.copyRunTo(rule->dataOffset, rule->dataLength, ruleDataBuf);
                    cachedRuleData = ruleDataBuf;
                    ruleData = ruleDataBuf;
                } else {
                    assert(rule->store != nullptr && "BlockJoin::complete: missing backing store");
                    char* tmp = JoinFiring::allocScratchArray<char>(genArena, rule->dataLength);
                    rule->store->data.copyRunTo(rule->dataOffset, rule->dataLength, tmp);
                    ruleData = tmp;
                }
            }
            if (!triedFormatHead && prebuiltHead.len == 0 && rule->headIsRow) {
                tryFormatFlatHead(rule->head, binding, body.nameMap, scratchArena, prebuiltHead,
                                  checkHeadU);
            }
            StrReplacement pairs[ExecutionParameters::MAX_KEY_SLOTS];
            if (prebuiltHead.len == 0) {
                const VarDecimalKeyTable& decKeys = varDecimalKeys();
                for (int32_t v = 0; v < rule->variableCount; ++v) {
                    assert(binding[v] != 0 && "JoinFiring: a complete binding leaves a variable unbound");
                    pairs[v].key = decKeys.keys[v];
                    pairs[v].value = body.nameMap.decodeView(binding[v]);
                }
            }
            const LmvBlobView lmv(ruleData, rule->dataLength);
            premises.joinChunk = static_cast<int32_t>(firedChunk);
            premises.gatedEntry = rule->gatedEntry;
            premises.isBracketRule = rule->isBracketRule;
            premises.ruleLevelMask = rule->ruleLevelMask;
            premises.ruleLevelMaskReady = !rule->ruleLevelOverflow;
            premises.hasLocalPremiseKnown = incubatorMode;
            premises.hasLocalPremise = (finalState.hasLocalSet != 0);
            evaluator.fireRuleRecord(body, premises, lmv, *rule->ruleIn, rule->fromStore, pairs,
                                     static_cast<NameId>(rule->variableCount), coreId, sealedPages,
                                     rule->ownRule, prebuiltHead);
        }
        genArena.popTo(mark);

        // A head that deactivates the block ends its join at once (markers
        // and demands never deactivate).
        while (const FiringRecord* fr = cursor.next()) {
            if (fr->isMarker || fr->isOrdis2Demand) continue;
            if (evaluator.burstDeactivates(body, *fr)) {
                lowerDoomLine(doomLine, packDoomLine(firedChunk, ordinal));
                stopped = true;
                return false;
            }
        }
        if (useRuleDedup) {
            storeRuleBinding(ruleDedupHash, hitValidityId, ruleDedupLvMask, ruleDedupVals, ruleUsedVarCount);
        }
        if (fastPlainEligible && premises.lastPlainHeadEntryIdx >= 0) {
            assert(chunkDedup->currentChunk == static_cast<int32_t>(firedChunk)
                && "BlockJoin::complete: chunkDedup out of sync with firedChunk");
            assert(chunkDedup->headEntries[premises.lastPlainHeadEntryIdx].recordPtr != nullptr
                && "BlockJoin::complete: fastHeadCache insert requires mutable record pointer");
            storeFastHead(fastHeadHash, hitValidityId, headProbe, premises.lastPlainHeadEntryIdx);
        }
        return true;
    }

    /// @brief Join one rule over the block rows: unseeded, or once per
    ///        premise with that premise on the seed rows.
    ///
    /// @details Zeros only `rule.variableCount` binding slots, deduplicates
    ///          `JoinDistinct::fixedNames` with a 64-bit Bloom prefilter, computes
    ///          the earliest all-seeded premise cutoff (`maxSeedPremise`), pre-binds
    ///          deterministic non-seed singleton premises on single-table rules with
    ///          `premiseCount` in `[2, kJoinDescendCacheCap]`, reuses `baseCandCache`
    ///          and `join.singleWs` across seed rows, and checks `joinBindAtom` before
    ///          `foldRowIntoDepthState`.
    ///
    /// @param join The block's join.
    /// @param rule The rule.
    /// @param seed The batch's seed rows and mask (nullptr: an unseeded join).
    /// @return Nothing.
    void joinRule(BlockJoin& join, const JoinRuleView& rule, const JoinSeeds* seed) {
        join.rule = &rule;
        join.ruleUniversal = -1;
        join.citations.rule = SealedExpressionWithValidity{};
        join.citations.remainingSealed = false;
        join.ruleDedupEligible = false;
        join.ruleUsedVarCount = 0;
        if (!join.initRuleDepthState()) return;
        assert(rule.variableCount >= 0 && rule.variableCount <= ExecutionParameters::MAX_KEY_SLOTS
            && "joinRule: variableCount outside MAX_KEY_SLOTS");
        if (join.ruleDedupSlots != nullptr && (rule.isMarkerRule || rule.isDemandRule)
            && rule.usedVarMaskValid) {
            uint64_t vm = rule.usedVarMask;
            int32_t vc = 0;
            bool fits = true;
            while (vm != 0) {
                if (vc >= RuleBindingDedupSlot::kVarCap) { fits = false; break; }
                join.ruleUsedVars[vc++] = ctz64(vm);
                vm &= (vm - 1);
            }
            if (fits) {
                join.ruleUsedVarCount = vc;
                join.ruleDedupEligible = true;
                join.beginRuleDedup();
            }
        }
        NameId binding[ExecutionParameters::MAX_KEY_SLOTS];
        if (rule.variableCount > 0) {
            std::memset(binding, 0, static_cast<std::size_t>(rule.variableCount) * sizeof(NameId));
        }
        bool matched[FiringPremises::kMaxPremises] = {};
        int32_t rowOf[FiringPremises::kMaxPremises];
        // The distinct-values rule of this rule: deduplicated fixed names of its
        // premises, their 64-bit Bloom mask, and its variable count.
        NameId fixedNames[ExecutionParameters::MAX_KEY_SLOTS];
        JoinDistinct distinctRule;
        const JoinDistinct* distinct = nullptr;
        if (join.distinctBinding) {
            int32_t fixedCount = 0;
            uint64_t fixedBloom = 0;
            for (int32_t p = 0; p < rule.premiseCount; ++p) {
                const JoinAtom& atom = rule.premises[p];
                for (int32_t a = 0; a < atom.arity; ++a) {
                    if (atom.variable[a] >= 0 || atom.fixedId[a] == 0) continue;
                    const NameId fid = atom.fixedId[a];
                    bool dup = false;
                    const uint64_t bit = JoinDistinct::bloomBit(fid);
                    if ((fixedBloom & bit) != 0) {
                        for (int32_t f = 0; f < fixedCount; ++f) {
                            if (fixedNames[f] == fid) { dup = true; break; }
                        }
                    }
                    if (dup) continue;
                    assert(fixedCount < ExecutionParameters::MAX_KEY_SLOTS
                        && "joinRule: a rule's premises fix more names than a key has slots");
                    fixedNames[fixedCount++] = fid;
                    fixedBloom |= bit;
                }
            }
            distinctRule = JoinDistinct{ fixedNames, fixedCount, rule.variableCount, fixedBloom };
            distinct = &distinctRule;
        }
        const bool haveTableSlices = (join.table.predSlices != nullptr
            && join.table.predSlices->slots != nullptr);
        const JoinPredSliceSlot* const* premSlicesPtr = haveTableSlices ? rule.premSlices : nullptr;
        const bool usePrecompMasks = (join.table.next == nullptr
            && rule.premiseCount >= 2 && rule.premiseCount <= kJoinDescendCacheCap);
        uint64_t premVarMask[kJoinDescendCacheCap];
        bool premHasHighVar[kJoinDescendCacheCap];
        if (usePrecompMasks) {
            joinBuildPremiseVarMasks(rule.premises, rule.premiseCount, premVarMask, premHasHighVar);
        }
        const uint64_t* const precompMaskPtr = usePrecompMasks ? premVarMask : nullptr;
        const bool* const precompHighPtr = usePrecompMasks ? premHasHighVar : nullptr;

        if (seed == nullptr) {
            join.seedPremise = -1;
            join.seedMask = 0;
            joinDescend(join.table, rule.premises, rule.premiseCount, 0, matched, binding, rowOf, join,
                        distinct, precompMaskPtr, precompHighPtr, join.singleWs,
                        nullptr, ~uint64_t{ 0 }, true, premSlicesPtr);
            return;
        }
        // The premises before the seed premise take rows outside the seed
        // set (`BlockJoin::accept`), so each binding is found once, at its
        // first premise on a seed row.
        join.seedMask = seed->mask;
        assert(join.seedMask != 0 && "joinRule: a seeded batch names its seed rows' flags");
        JoinRowTable seedTable;
        seedTable.rows = seed->rows;
        seedTable.rowCount = seed->count;
        seedTable.predSlices = &seed->predSlices;
        seedTable.arg0Index = &seed->arg0Index;
        const JoinPredSliceSlot* seedSl[FiringPremises::kMaxPremises];
        int32_t maxSeedPremise = rule.premiseCount - 1;
        bool foundAllSeeded = false;
        for (int32_t q = 0; q < rule.premiseCount; ++q) {
            const JoinAtom& atom = rule.premises[q];
            seedSl[q] = (seed->predSlices.slots != nullptr)
                ? seed->predSlices.find(atom.nameId, atom.negation, atom.arity) : nullptr;
            if (!foundAllSeeded && haveTableSlices && rule.premSlices[q] != nullptr
                && seedSl[q] != nullptr) {
                const bool canBeReflexive = (join.table.reflexiveNameId != 0
                    && atom.nameId == join.table.reflexiveNameId
                    && atom.negation == 0 && atom.arity == 2);
                if (!canBeReflexive
                    && (seedSl[q]->last - seedSl[q]->first)
                        == (rule.premSlices[q]->last - rule.premSlices[q]->first)) {
                    maxSeedPremise = q;
                    foundAllSeeded = true;
                }
            }
        }

        bool anyViableSeedPremise = false;
        for (int32_t q = 0; q <= maxSeedPremise; ++q) {
            if (seedSl[q] == nullptr) continue;
            const JoinAtom& atom = rule.premises[q];
            if (atom.arity >= 1 && atom.variable[0] < 0
                && seed->arg0Index.slots != nullptr) {
                const std::pair<int32_t, int32_t> r0 =
                    seed->arg0Index.find(seedSl[q]->sliceId, atom.fixedId[0]);
                if (r0.first >= r0.second) continue;
            }
            anyViableSeedPremise = true;
            break;
        }
        if (!anyViableSeedPremise) return;

        int32_t baseDone = 0;
        JoinPremiseCandCache baseCandCache[kJoinDescendCacheCap];
        const JoinPremiseCandCache* baseCachePtr = nullptr;
        if (usePrecompMasks) {
            for (int32_t k = 0; k < rule.premiseCount; ++k) {
                joinEvalPremiseCache(join.table, rule.premises[k], binding,
                                     haveTableSlices ? rule.premSlices[k] : nullptr,
                                     haveTableSlices, baseCandCache[k]);
                if (baseCandCache[k].range.first >= baseCandCache[k].range.last
                    && baseCandCache[k].reflexive == 0 && baseCandCache[k].open == 0) {
                    return;
                }
            }
            uint32_t seedSingletonMask = 0;
            while (baseDone < rule.premiseCount) {
                int32_t singletonQ = -1;
                for (int32_t q = 0; q < rule.premiseCount; ++q) {
                    if (matched[q] || (seedSingletonMask & (uint32_t{ 1 } << q)) != 0) continue;
                    const JoinPremiseCandCache& entry = baseCandCache[q];
                    if (entry.open == 0 && entry.reflexive == 0 && entry.range.size() == 1) {
                        singletonQ = q;
                        break;
                    }
                }
                if (singletonQ < 0) break;
                const int32_t rowQ = baseCandCache[singletonQ].range.row(
                    baseCandCache[singletonQ].range.first);
                if ((join.rows.flags[rowQ] & seed->mask) != 0) {
                    if (singletonQ < maxSeedPremise) maxSeedPremise = singletonQ;
                    seedSingletonMask |= (uint32_t{ 1 } << singletonQ);
                    continue;
                }
                if (distinct != nullptr
                    && joinRowTaken(rule.premiseCount, matched, rowOf, singletonQ, rowQ)) {
                    return;
                }
                int32_t preBound[ExecutionParameters::MAX_ARITY];
                int32_t preBoundCount = 0;
                if (!joinBindAtom(rule.premises[singletonQ], join.table.rows[rowQ],
                                  binding, preBound, preBoundCount, distinct)) {
                    return;
                }
                if (!join.foldRowIntoDepthState(join.depthState[baseDone + 1],
                                                join.depthState[baseDone], rowQ)) {
                    return;
                }
                matched[singletonQ] = true;
                rowOf[singletonQ] = rowQ;
                ++baseDone;
                if (baseDone == rule.premiseCount) return;
                if (preBoundCount > 0) {
                    uint64_t preDeltaMask = 0;
                    bool preDeltaHigh = false;
                    for (int32_t b = 0; b < preBoundCount; ++b) {
                        const int32_t bv = preBound[b];
                        if (bv < 64) preDeltaMask |= (uint64_t{ 1 } << bv);
                        else preDeltaHigh = true;
                    }
                    for (int32_t k = 0; k < rule.premiseCount; ++k) {
                        if (matched[k]) continue;
                        if ((premHasHighVar[k] && preDeltaHigh)
                            || (premVarMask[k] & preDeltaMask) != 0) {
                            joinEvalPremiseCache(join.table, rule.premises[k], binding,
                                                 haveTableSlices ? rule.premSlices[k] : nullptr,
                                                 haveTableSlices, baseCandCache[k]);
                            if (baseCandCache[k].range.first >= baseCandCache[k].range.last
                                && baseCandCache[k].reflexive == 0
                                && baseCandCache[k].open == 0) {
                                return;
                            }
                        }
                    }
                }
            }
            baseCachePtr = baseCandCache;
        }

        for (int32_t p = 0; p <= maxSeedPremise && !join.stopped; ++p) {
            if (matched[p] || seedSl[p] == nullptr) continue;
            join.seedPremise = p;
            const std::pair<int32_t, int32_t> range =
                seedTable.candidatesWithSlice(rule.premises[p], binding, seedSl[p]);
            for (int32_t r = range.first; r < range.second && !join.stopped; ++r) {
                // One seed row of one premise is one step of the block's
                // numbered work; this part fires the steps of its chunks and
                // passes over the run of steps before the chunk it holds.
                const int64_t passed = join.passSteps(range.second - r);
                if (passed > 0) {
                    r += static_cast<int32_t>(passed) - 1;
                    continue;
                }
                if (!join.takeStep()) continue;
                const int32_t sourceRow = seed->rows[r].source;
                int32_t bound[ExecutionParameters::MAX_ARITY];
                int32_t boundCount = 0;
                if (!joinBindAtom(rule.premises[p], seed->rows[r], binding, bound, boundCount, distinct))
                    continue;
                assert((distinct == nullptr
                        || !joinRowTaken(rule.premiseCount, matched, rowOf, p, sourceRow))
                    && "joinRule: seed row collides with pre-bound non-seed singleton");
                if (!join.foldRowIntoDepthState(join.depthState[baseDone + 1],
                                                join.depthState[baseDone], sourceRow)) {
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                    continue;
                }
                matched[p] = true;
                rowOf[p] = sourceRow;
                if (baseDone + 1 == rule.premiseCount) {
                    join.complete(binding, rowOf);
                } else {
                    uint64_t seedDeltaMask = 0;
                    bool seedDeltaHigh = false;
                    if (baseCachePtr != nullptr) {
                        for (int32_t b = 0; b < boundCount; ++b) {
                            const int32_t bv = bound[b];
                            if (bv < 64) seedDeltaMask |= (uint64_t{ 1 } << bv);
                            else seedDeltaHigh = true;
                        }
                    } else {
                        seedDeltaMask = ~uint64_t{ 0 };
                        seedDeltaHigh = true;
                    }
                    joinDescend(join.table, rule.premises, rule.premiseCount, baseDone + 1,
                                matched, binding, rowOf, join, distinct, precompMaskPtr,
                                precompHighPtr, join.singleWs, baseCachePtr, seedDeltaMask,
                                seedDeltaHigh, premSlicesPtr);
                }
                matched[p] = false;
                joinUnbindVariables(binding, bound, boundCount);
            }
        }
    }

    /// @brief Finalize `ownRule`, join @p rule across @p seed, and mark @p visited.
    ///
    /// @details Shared dispatch tail for both the cached-metadata and fallback paths in `joinPool`:
    ///          computes `rule.ownRule` from pool membership, forwards prior pool visitation flags
    ///          via `completedPools`, invokes `joinRule`, and records `currentPool` in @p visited.
    ///
    /// @param rule      Prepared rule view to join.
    /// @param store     Source rule store owning @p record.
    /// @param record    Rule store record being dispatched.
    /// @param seed      Active seed set (`nullptr` for unseeded new-local batch).
    /// @param side      Theorem store side (`nullptr` for own block store).
    /// @param visited   Per-rule pool visitation bitmask array.
    /// @param ruleIndex Index of @p record inside @p store.
    /// @return Nothing.
    /// @invariant Preserves exact pool-visitation and `completedPools` ordering.
    GL_FORCEINLINE void BlockJoin::dispatchPoolRule(JoinRuleView& rule, const JoinRuleStore& store,
                                                    const JoinRuleRecord& record, const JoinSeeds* seed,
                                                    const StoreSide* side, uint8_t* visited,
                                                    int32_t ruleIndex) {
        rule.ownRule = side == nullptr
            && (store.inPool(record, JoinRuleStore::kPoolLocal)
                || store.inPool(record, JoinRuleStore::kPoolNewLocal));
        completedPools = visited[ruleIndex];
        joinRule(*this, rule, seed);
        visited[ruleIndex] = static_cast<uint8_t>(visited[ruleIndex] | currentPool);
    }

    /// @brief Join every rule of one pool of a store.
    ///
    /// @param join       The block's join.
    /// @param store      The rule store (the block's or the theorem store's).
    /// @param pool       The pool bit.
    /// @param storeNames The theorem store's name map, nullptr for the
    ///                   block's own store.
    /// @param ruleIn     The interner of the records' data ids.
    /// @param side       The theorem store side (its own-theorem exclusion),
    ///                   nullptr for the block's own store.
    /// @param seed       The batch's seed rows and mask (nullptr: unseeded
    ///                   joins, the new local rules).
    /// @param visited    Per record of @p store, the logical pools it was
    ///                   already joined in during this burst of this block;
    ///                   the batch adds its own (nullptr only for a store
    ///                   without records).
    /// @param marks      The predicates of the batch's seed rows in the
    ///                   store's name space (`joinMarkSeedPredicates`).
    /// @param markCount  The length of @p marks.
    /// @param ruleIndex  Optional synchronized `OwnJoinRuleIndex` for indexed dispatch
    ///                   and cached `JoinRuleStaticMeta`.
    void joinPool(BlockJoin& join, const JoinRuleStore& store, int32_t pool,
                  const NameMap* storeNames, const ValueInterner& ruleIn, const StoreSide* side,
                  const JoinSeeds* seed, uint8_t* visited, const uint8_t* marks, int32_t markCount,
                  const OwnJoinRuleIndex* ruleIndex) {
        const bool useStoreBitset = (storeNames != nullptr && seed != nullptr
            && ruleIndex != nullptr && ruleIndex->hasBitsetsFor(store)
            && join.storeEligiblePresent != nullptr
            && (pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolMailed));
        assert(((seed == nullptr) == (marks == nullptr) || useStoreBitset)
            && "joinPool: a seeded batch brings its seed predicates or store bitsets, an unseeded one none");
        join.currentPool = seed == nullptr ? JoinRuleStore::kPoolNewLocal : seed->visitPool;
        JoinRuleView rule;
        const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
        const int32_t curGatedCount = gatedRegistry.count();
        const bool gatedCopies = curGatedCount > 0;
        const BracketLemmaRegistry& bracketRegistry = BracketLemmaRegistry::instance();
        const int32_t curBracketCount = bracketRegistry.count();
        const bool bracketLemmas = curBracketCount > 0;
        const NameId equalityName = join.body.nameMap.lookup(StrSpan("=", 1));
        const uint8_t* const predPresenceMarks =
            (storeNames != nullptr) ? join.storeRowPredMarks : join.rowPredMarks;
        const int32_t predPresenceMarkCount =
            (storeNames != nullptr) ? join.storeRowPredMarkCount : join.rowPredMarkCount;
        assert((predPresenceMarks != nullptr || useStoreBitset)
            && "joinPool: predicate presence marks or store bitsets required");
        const int32_t ruleCount = store.rules.size();
        const bool bloomReady = (ruleIndex != nullptr && ruleIndex->isSyncedWith(store));
        const uint64_t missingBloom =
            ~((storeNames != nullptr) ? join.storePresentBloom : join.ownPresentBloom);
        const bool useIndex = (seed != nullptr
            && (pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolLocal)
            && bloomReady);
        const bool useMeta = (ruleIndex != nullptr && ruleIndex->hasMetaFor(store));
        const bool gatedFresh = useMeta && (ruleIndex->indexedGatedCount() == curGatedCount);
        const bool bracketFresh = useMeta && (ruleIndex->indexedBracketCount() == curBracketCount);
        const bool fastScopes = (join.scopeTable != nullptr && !join.scopeTable->overflow);
        const JoinScopeTable* const scopeTable = join.scopeTable;

        const auto processRule = [&](int32_t i) {
            if (!useStoreBitset && bloomReady && (ruleIndex->predBloomAt(i) & missingBloom) != 0) return;
            const JoinRuleRecord record = store.rules[i];
            if (useStoreBitset) {
                if (pool == JoinRuleStore::kPoolMailed) {
                    if (!store.inPool(record, pool)) return;
                } else {
                    assert(store.inPool(record, pool) && "joinPool: poolAllWords out of sync with store");
                }
            } else {
                if (!store.inPool(record, pool)) return;
                if (!useIndex && marks != nullptr && !store.anyPremiseSeeded(record, marks, markCount)) return;

                for (int32_t p = 0; p < record.premiseCount; ++p) {
                    const JoinAtom& rawAtom = store.atoms[record.firstAtom + p];
                    assert(rawAtom.nameId > 0 && rawAtom.nameId < predPresenceMarkCount
                        && "joinPool: premise predicate id out of range");
                    const uint8_t rowBit = rawAtom.negation != 0 ? uint8_t{ 0x02 } : uint8_t{ 0x01 };
                    if ((predPresenceMarks[rawAtom.nameId] & rowBit) == 0) return;
                }
            }

            int16_t preRuleScopeIdx = 0;
            int16_t preRuleNonIfIdx = 0;
            const JoinRuleStaticMeta* metaPtr = nullptr;
            if (useMeta) {
                const JoinRuleStaticMeta& meta = ruleIndex->metaAt(i);
                metaPtr = &meta;
                if (side != nullptr && !side->allowsCopy(StoreRuleId{ meta.originalImplicationId }))
                    return;
                if (meta.requiresPure != 0 && !join.anyPureRow && join.table.reflexiveNameId == 0)
                    return;
                if (fastScopes && storeNames == nullptr) {
                    preRuleScopeIdx = scopeTable->findIdx(meta.lmvValidityId);
                    assert(preRuleScopeIdx >= 0 && "joinPool: alive own rule scope missing from scope table");
                    preRuleNonIfIdx = scopeTable->nonIfOf[preRuleScopeIdx];
                    if (scopeTable->scopeFiltered[preRuleNonIfIdx] != 0) return;
                }
            }

            ++join.rulesRead;
            assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
                && "JoinFiring::joinPool: premise count outside the firing bounds");
            store.copyPremises(record, rule.premises);
            rule.premiseCount = record.premiseCount;
            rule.variableCount = record.variableCount;
            rule.fromStore = storeNames != nullptr;
            rule.headIsRow = false;
            rule.headRule = false;
            rule.markerRule = false;

            bool canMatch = true;
            const uint64_t ruleAllowedMask = (fastScopes && scopeTable->scopeCount <= 64)
                ? scopeTable->nonIfCompatMask[preRuleNonIfIdx] : ~uint64_t{ 0 };
            {
                RT_SCOPE_HERE("JP_CAN_MATCH");
                for (int32_t p = 0; p < rule.premiseCount; ++p) {
                    JoinAtom& atom = rule.premises[p];
                    if (!JoinFiring::translateJoinAtomToBlock(
                            atom, storeNames, join.body.nameMap, join.storeToBlock, join.storeToBlockCount)) {
                        canMatch = false;
                        break;
                    }
                    const bool haveSlices = (join.table.predSlices != nullptr
                        && join.table.predSlices->slots != nullptr);
                    const JoinPredSliceSlot* sl = haveSlices
                        ? join.table.predSlices->find(atom.nameId, atom.negation, atom.arity)
                        : nullptr;
                    rule.premSlices[p] = sl;
                    const bool canBeReflexive = (join.table.reflexiveNameId != 0
                        && atom.nameId == join.table.reflexiveNameId
                        && atom.negation == 0 && atom.arity == 2
                        && (atom.variable[0] >= 0 || atom.variable[1] >= 0
                            || atom.fixedId[0] == atom.fixedId[1]));
                    if (!canBeReflexive && haveSlices) {
                        if (sl == nullptr || (sl->nonIfScopeMask & ruleAllowedMask) == 0) {
                            canMatch = false;
                            break;
                        }
                        if (atom.arity >= 1 && atom.variable[0] < 0
                            && join.table.arg0Index != nullptr && join.table.arg0Index->slots != nullptr) {
                            const JoinArgRangeSlot* slot0 =
                                join.table.arg0Index->findSlot(sl->sliceId, atom.fixedId[0]);
                            if (slot0 == nullptr || (slot0->nonIfScopeMask & ruleAllowedMask) == 0) {
                                canMatch = false;
                                break;
                            }
                        }
                    }
                }
                if (!canMatch) return;
            }
            if (metaPtr != nullptr) {
                const JoinRuleStaticMeta& meta = *metaPtr;
                rule.data = nullptr;
                rule.dataOffset = record.dataOffset;
                rule.dataLength = record.dataLength;
                rule.store = &store;
                rule.ruleIn = &ruleIn;
                rule.isHeadRule = meta.isHeadRule != 0;
                rule.isDemandRule = meta.isDemandRule != 0;
                rule.isMarkerRule = meta.isMarkerRule != 0;
                rule.isGoalNearMiss = meta.isGoalNearMiss != 0;
                rule.requiresPure = meta.requiresPure != 0;
                rule.isGoalBacktrack = meta.isGoalBacktrack != 0;
                rule.disintegrationAllowed = meta.disintegrationAllowed != 0;
                rule.allowOrDisintegration = meta.allowOrDisintegration != 0;
                rule.ruleLevelOverflow = meta.ruleLevelOverflow != 0;
                rule.ruleLevelMask = (static_cast<uint64_t>(meta.ruleLevelMaskHi) << 32)
                    | static_cast<uint64_t>(meta.ruleLevelMaskLo);
                rule.usedVarMaskValid = meta.usedVarMaskValid != 0;
                rule.usedVarMask = (static_cast<uint64_t>(meta.usedVarMaskHi) << 32)
                    | static_cast<uint64_t>(meta.usedVarMaskLo);
                rule.lmvValidityId = (storeNames != nullptr) ? NameMap::MAIN_ID : meta.lmvValidityId;
                rule.ruleScopeIdx = preRuleScopeIdx;
                rule.ruleNonIfScopeIdx = preRuleNonIfIdx;
                rule.isInductionHypothesis =
                    (!rule.fromStore) && join.body.isInductionHypothesisRule(meta.originalImplicationId);
                if (rule.isHeadRule) {
                    if (gatedFresh) rule.gatedEntry = meta.gatedEntry;
                    if (bracketFresh) rule.isBracketRule = meta.isBracketRule != 0;
                    if (!gatedFresh || !bracketFresh) {
                        const StrSpan origRuleText = ((!gatedFresh && gatedCopies) || (!bracketFresh && bracketLemmas))
                            ? ruleIn.decodeView(meta.originalImplicationId) : StrSpan();
                        if (!gatedFresh) rule.gatedEntry = gatedCopies ? gatedRegistry.find(origRuleText) : -1;
                        if (!bracketFresh) {
                            rule.isBracketRule = bracketLemmas && (bracketRegistry.find(origRuleText) >= 0);
                        }
                    }
                } else {
                    rule.gatedEntry = -1;
                    rule.isBracketRule = false;
                }
                if (rule.isHeadRule || rule.isDemandRule) {
                    if (meta.headParsed == 0) {
                        rule.headIsRow = false;
                    } else if (meta.headParsed == 1) {
                        rule.head = meta.headAtom;
                        rule.headIsRow = (storeNames == nullptr)
                            || JoinFiring::translateJoinAtomToBlock(
                                rule.head, storeNames, join.body.nameMap,
                                join.storeToBlock, join.storeToBlockCount);
                    } else {
                        rule.headIsRow = JoinFiring::readHeadAtom(
                            ruleIn.decodeView(meta.valueId), join.body.nameMap,
                            rule.variableCount, rule.head);
                    }
                } else {
                    rule.headIsRow = false;
                }
                join.assertRulePremiseCoresUsed(rule, equalityName);
                rule.ownRule = side == nullptr
                    && (store.inPool(record, JoinRuleStore::kPoolLocal)
                        || store.inPool(record, JoinRuleStore::kPoolNewLocal));
                join.completedPools = visited[i];
                {
                    RT_SCOPE_HERE("JP_JOIN_RULE_META");
                    joinRule(join, rule, seed);
                }
                visited[i] = static_cast<uint8_t>(visited[i] | join.currentPool);
                return;
            }

            const ArenaOffset mark = join.genArena.cursor();
            char* data = JoinFiring::allocScratchArray<char>(join.genArena, record.dataLength);
            store.copyData(record, data);
            rule.data = data;
            rule.dataOffset = record.dataOffset;
            rule.dataLength = record.dataLength;
            rule.store = &store;
            rule.ruleIn = &ruleIn;
            if (side == nullptr || side->allowsCopy(StoreRuleId{
                    LmvBlobView(rule.data, rule.dataLength).originalImplicationId() })) {
                join.assertRulePremiseCoresUsed(rule, equalityName);
                const LmvBlobView lmv(rule.data, rule.dataLength);
                const JoinRuleLmvFlags flags = JoinFiring::classifyJoinRuleLmv(lmv);
                const bool ordis2 = lmv.ordis2Demand();
                const bool marker = !ordis2 && lmv.isMarker();
                rule.headRule = flags.isHeadRule;
                rule.markerRule = flags.isNonGoalMarker;
                rule.isHeadRule = flags.isHeadRule;
                rule.isDemandRule = ordis2;
                rule.isMarkerRule = marker;
                rule.isGoalNearMiss = ordis2 && (lmv.justification() == RuleJustification::goalDemand);
                rule.isGoalBacktrack = flags.isGoalBacktrack;
                rule.requiresPure = flags.requiresPure;
                rule.disintegrationAllowed = lmv.disintegrationAllowed();
                rule.allowOrDisintegration = lmv.productOfDisintegration() && !lmv.subsetExclusion();
                uint64_t rLvMask = 0;
                bool rLvOver = false;
                const int32_t lvc = lmv.levelCount();
                assert(lvc >= 0 && "joinPool: negative LMV level count");
                for (int32_t li = 0; li < lvc; ++li) {
                    const int lv = lmv.levelAt(li);
                    assert(lv >= 0 && "joinPool: rule level set carries the non-derived tier");
                    if (lv < 64) rLvMask |= (uint64_t{ 1 } << lv);
                    else { rLvOver = true; break; }
                }
                rule.ruleLevelMask = rLvOver ? uint64_t{ 0 } : rLvMask;
                rule.ruleLevelOverflow = rLvOver;
                if (ordis2 || marker) {
                    assert(lmv.valueId() > 0
                        && "JoinFiring::joinPool: every demand or marker rule carries a positive valueId");
                    uint64_t usedMask = 0;
                    bool usedOk = collectTemplateUsedVars(ruleIn.decodeView(lmv.valueId()),
                                                          rule.variableCount, usedMask);
                    if (marker && usedOk) {
                        const int32_t kn = lmv.keyIdCount();
                        for (int32_t k = 0; k < kn && usedOk; ++k) {
                            const int32_t kid = lmv.keyIdAt(k);
                            assert(kid > 0
                                && "JoinFiring::joinPool: every marker keyId is positive");
                            usedOk = collectTemplateUsedVars(ruleIn.decodeView(kid),
                                                             rule.variableCount, usedMask);
                        }
                    }
                    rule.usedVarMaskValid = usedOk;
                    rule.usedVarMask = usedOk ? usedMask : uint64_t{ 0 };
                } else {
                    rule.usedVarMaskValid = false;
                    rule.usedVarMask = 0;
                }
                rule.lmvValidityId = (storeNames != nullptr) ? NameMap::MAIN_ID : lmv.validityId();
                if (fastScopes) {
                    rule.ruleScopeIdx =
                        (storeNames != nullptr) ? int16_t{ 0 } : scopeTable->findIdx(rule.lmvValidityId);
                    assert(rule.ruleScopeIdx >= 0 && "joinPool: fallback rule scope missing from scope table");
                    rule.ruleNonIfScopeIdx = scopeTable->nonIfOf[rule.ruleScopeIdx];
                } else {
                    rule.ruleScopeIdx = 0;
                    rule.ruleNonIfScopeIdx = 0;
                }
                rule.isInductionHypothesis =
                    (!rule.fromStore) && join.body.isInductionHypothesisRule(lmv.originalImplicationId());
                const StrSpan origRuleText = (flags.isHeadRule && (gatedCopies || bracketLemmas))
                    ? ruleIn.decodeView(lmv.originalImplicationId())
                    : StrSpan();
                rule.gatedEntry = (flags.isHeadRule && gatedCopies) ? gatedRegistry.find(origRuleText) : -1;
                rule.isBracketRule = (flags.isHeadRule && bracketLemmas)
                    ? (bracketRegistry.find(origRuleText) >= 0) : false;
                if (flags.isHeadRule || ordis2) {
                    rule.headIsRow = JoinFiring::readHeadAtom(
                        ruleIn.decodeView(lmv.valueId()), join.body.nameMap,
                        rule.variableCount, rule.head);
                }
                rule.ownRule = side == nullptr
                    && (store.inPool(record, JoinRuleStore::kPoolLocal)
                        || store.inPool(record, JoinRuleStore::kPoolNewLocal));
                join.completedPools = visited[i];
                {
                    RT_SCOPE_HERE("JP_JOIN_RULE_BLOB");
                    joinRule(join, rule, seed);
                }
                visited[i] = static_cast<uint8_t>(visited[i] | join.currentPool);
            }
            join.genArena.popTo(mark);
        };

        if (useStoreBitset) {
            if (ruleCount == 0 || seed->count == 0) return;
            int32_t stackSeedRows[64];
            int32_t* seedRows = stackSeedRows;
            int32_t seedRowCount = 0;
            bool usedArena = false;
            ArenaOffset seedMark{};
            for (int32_t r = 0; r < seed->count; ++r) {
                if (r > 0 && seed->rows[r].nameId == seed->rows[r - 1].nameId
                    && seed->rows[r].negation == seed->rows[r - 1].negation
                    && seed->rows[r].arity == seed->rows[r - 1].arity) continue;
                const NameId storePred = storeNames->lookup(
                    join.body.nameMap.decodeView(seed->rows[r].nameId));
                if (storePred == 0) continue;
                const int32_t row = ruleIndex->findBitsetRow(
                    storePred, seed->rows[r].negation, seed->rows[r].arity);
                if (row < 0) continue;
                if (!usedArena && seedRowCount == 64) {
                    seedMark = join.genArena.cursor();
                    int32_t* grown = reinterpret_cast<int32_t*>(join.genArena.resolve(join.genArena.alloc(
                        seed->count * static_cast<int32_t>(sizeof(int32_t)),
                        static_cast<int32_t>(alignof(int32_t)))));
                    std::memcpy(grown, stackSeedRows, static_cast<std::size_t>(seedRowCount) * sizeof(int32_t));
                    seedRows = grown;
                    usedArena = true;
                }
                seedRows[seedRowCount++] = row;
            }
            if (seedRowCount == 0) {
                if (usedArena) join.genArena.popTo(seedMark);
                return;
            }
            const int32_t startIdx = (pool == JoinRuleStore::kPoolMailed) ? store.workingGenerationStart : 0;
            assert(startIdx >= 0 && startIdx <= ruleCount
                && "joinPool: generation start watermark out of range");
            const int32_t startWord = startIdx >> 6;
            const int32_t wordCount = join.storeEligibleWordCount;
            assert(wordCount == ruleIndex->bitsetWordCount()
                && "joinPool: storeEligibleWordCount mismatch");
            for (int32_t w = startWord; w < wordCount && !join.stopped; ++w) {
                uint64_t elig = join.storeEligiblePresent[w];
                if (pool == JoinRuleStore::kPoolAll) elig &= ruleIndex->poolAllWord(w);
                if (elig == 0) continue;
                uint64_t word = 0;
                for (int32_t s = 0; s < seedRowCount; ++s) {
                    word |= ruleIndex->bitsetWordAt(seedRows[s], w);
                }
                word &= elig;
                while (word != 0 && !join.stopped) {
                    const int32_t bit = ctz64(word);
                    word &= (word - 1);
                    const int32_t ri = (w << 6) + bit;
                    if (ri < startIdx) continue;
                    assert(ri < ruleCount && "joinPool: bitset rule index out of bounds");
                    processRule(ri);
                }
            }
            if (usedArena) join.genArena.popTo(seedMark);
            return;
        }

        if (useIndex) {
            if (ruleCount == 0 || seed->count == 0) return;
            const ArenaOffset bitsMark = join.genArena.cursor();
            const int32_t wordCount = (ruleCount + 63) / 64;
            uint64_t* candBits = reinterpret_cast<uint64_t*>(join.genArena.resolve(join.genArena.alloc(
                wordCount * static_cast<int32_t>(sizeof(uint64_t)),
                static_cast<int32_t>(alignof(uint64_t)))));
            std::memset(candBits, 0, static_cast<std::size_t>(wordCount) * sizeof(uint64_t));
            {
                RT_SCOPE_HERE("JP_INDEX_COLLECT");
                for (int32_t r = 0; r < seed->count; ++r) {
                    if (r > 0 && seed->rows[r].nameId == seed->rows[r - 1].nameId
                        && seed->rows[r].negation == seed->rows[r - 1].negation) continue;
                    const NameId targetPred = (storeNames != nullptr)
                        ? storeNames->lookup(join.body.nameMap.decodeView(seed->rows[r].nameId))
                        : seed->rows[r].nameId;
                    if (targetPred == 0) continue;
                    const int64_t key = OwnJoinRuleIndex::packPredNeg(targetPred, seed->rows[r].negation);
                    ruleIndex->forEachRule(key, [candBits](int32_t ri) {
                        candBits[static_cast<std::size_t>(ri) >> 6] |= (uint64_t{ 1 } << (ri & 63));
                    });
                }
            }
            for (int32_t w = 0; w < wordCount && !join.stopped; ++w) {
                uint64_t word = candBits[w];
                while (word != 0 && !join.stopped) {
                    const int32_t bit = ctz64(word);
                    word &= (word - 1);
                    const int32_t ri = (w << 6) + bit;
                    assert(ri < ruleCount && "joinPool: indexed rule index out of bounds");
                    processRule(ri);
                }
            }
            join.genArena.popTo(bitsMark);
            return;
        }

        int32_t startIdx = 0;
        if (pool == JoinRuleStore::kPoolNewLocal) startIdx = store.deltaGenerationStart;
        else if (pool == JoinRuleStore::kPoolMailed) startIdx = store.workingGenerationStart;
        assert(startIdx >= 0 && startIdx <= ruleCount
            && "joinPool: generation start watermark out of range");
        for (int32_t i = startIdx; i < ruleCount && !join.stopped; ++i) {
            processRule(i);
        }
    }

} // namespace

/// @brief Bind the join to the prover's parameters and evaluator.
///
/// @details
/// The join keeps no state of its own between blocks; every block's rows
/// and bindings live in `fireBlock`.
///
/// @param parameters    The prover parameters (iteration cap).
/// @param evaluator     The evaluator whose firing gates and record half the
///                      join calls.
/// @param canonicalizer The door's representative rule, read by the
///                      canonical-row assert of `buildRows`.
/// @param requestGates  The hash engine's request generator, whose request
///                      gates a binding passes under `join_request_limits`.
JoinFiring::JoinFiring(const ProverParameters& parameters, HashRuleEvaluator& evaluator,
                       const Canonicalizer& canonicalizer, const HashRequestGenerator& requestGates)
    : parameters(parameters), evaluator(evaluator), canonicalizer(canonicalizer),
      requestGates(requestGates) {}

/// @brief Collect, sort and flag the rows of one block.
///
/// @details
/// A statement of `intEncodedStatements` becomes a row when it is registered
/// in `intKnownStatements`, its `maxIteration` is within the iteration cap
/// and no frozen OR branch holds its scope or an ancestor scope (I-206). The
/// join reads used rows only (`usedAsPremise`: a premise core of the block's
/// rules, an equality, a negated equality or an anchor). With
/// `join_canonical_rows` they are canonical: outside compressor mode every
/// used row other than an equality, a negated equality or an anchor is its
/// canonical form at its scope, asserted with the door's rule
/// (`Canonicalizer::representativeAt`, D-863); without it the join reads
/// every stored row. With `join_reflexivity` a row `(=[x,x])` is left out:
/// the join reads that premise by reflexivity (D-864). With
/// `join_request_limits` the rows end at `maxNumberFilteredStatements`
/// statements as the hash engine's request window. When `intEncodedStatements`
/// exceeds that window, a two-pass scan collects `NameMap::MAIN_ID` rows first
/// and non-`main` rows second (preserving statement order inside each tier) so
/// speculative sub-scopes cannot starve `main` facts. The
/// row's arguments are the statement's `argFullId`, the names the hash
/// engine's request key compared with a rule's fixed names; its source is
/// the statement's index. The rows are sorted by `JoinRowTable::rowLess`.
/// The flags mark the statements of the block's local, new local and mail
/// lists, matched by statement key through a set on the gen-scratch arena.
///
/// @param body     The block.
/// @param genArena The worker's gen-scratch arena (rows and flags).
/// @param out      Receives the rows.
void JoinFiring::buildRows(const Memory& body, ScratchArena& genArena, JoinBlockRows& out) const {
    out = JoinBlockRows{};
    const int32_t n = body.intEncodedStatements.size();
    if (n == 0) return;
    JoinRow* rows = JoinFiring::allocScratchArray<JoinRow>(genArena, n);
    int32_t count = 0;
    {
        RT_SCOPE_HERE("JOIN_ROWS_COLLECT");
        assert(!body.theoremStoreBlock
            && "JoinFiring::buildRows: a theorem store block keeps no premise cores of its own");
        const ArenaOffset canonTmpMark = genArena.cursor();
        const int32_t usedCoreMarkCount = body.nameMap.nameCount() + 2;
        uint8_t* usedCoreMarks = reinterpret_cast<uint8_t*>(
            genArena.resolve(genArena.alloc(usedCoreMarkCount, 1)));
        std::memset(usedCoreMarks, 0, static_cast<std::size_t>(usedCoreMarkCount));
        for (int32_t ci = 1; ci <= body.lbMemory.usedAsPremiseCorePairs.count(); ++ci) {
            const int64_t packed = body.lbMemory.usedAsPremiseCorePairs.keyAt(ci);
            const NameId coreId = static_cast<NameId>(
                static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32));
            const int32_t polarity = static_cast<int32_t>(packed);
            assert(coreId > 0 && coreId < usedCoreMarkCount
                && "JoinFiring::buildRows: used core id out of range");
            usedCoreMarks[coreId] = static_cast<uint8_t>(
                usedCoreMarks[coreId] | (polarity != 0 ? uint8_t{ 0x02 } : uint8_t{ 0x01 }));
        }
        const bool anyFrozen = !body.frozenOrBranches.empty();
        struct FrozenCacheSlot {
            NameId scope = 0;
            uint8_t state = 0;
        };
        FrozenCacheSlot frozenCache[64]{};
        const NameId equalityName = body.nameMap.lookup(StrSpan("=", 1));
        const bool checkCanon = parameters.join_canonical_rows && !parameters.compressor_mode
            && body.canonicalEquivalenceClassesMap.count() > 0;
        bool hasMainClasses = false;
        uint8_t* mainCanonChecked = nullptr;
        int32_t mainCanonCheckCap = 0;
        static constexpr int32_t kNonMainCanonCacheSize = 4096;
        int64_t* nonMainCanonChecked = nullptr;
        NameId noClassScopeCache[64]{};
        if (checkCanon) {
            const int32_t mainBucket = body.canonicalEquivalenceClassesMap.lookup(NameMap::MAIN_ID);
            hasMainClasses = (mainBucket != 0
                && body.canonicalEquivalenceClassesMap.runLen(mainBucket) > 0);
            if (hasMainClasses) {
                mainCanonCheckCap = body.nameMap.nameCount() + 1;
                mainCanonChecked = JoinFiring::allocZeroedScratchArray<uint8_t>(genArena, mainCanonCheckCap);
            }
            nonMainCanonChecked = reinterpret_cast<int64_t*>(genArena.resolve(genArena.alloc(
                kNonMainCanonCacheSize * static_cast<int32_t>(sizeof(int64_t)),
                static_cast<int32_t>(alignof(int64_t)))));
            std::memset(nonMainCanonChecked, 0,
                static_cast<std::size_t>(kNonMainCanonCacheSize) * sizeof(int64_t));
        }
        // The hash engine's request window: at most this many statements enter a
        // block's requests (0: no limit). When the statement vector exceeds the
        // window, keep main-scope rows first so speculative sub-scopes cannot
        // starve main facts, preserving statement order inside each tier.
        const int32_t rowLimit = parameters.join_request_limits ? parameters.maxNumberFilteredStatements : 0;
        assert(rowLimit >= 0 && "JoinFiring::buildRows: the request window is a count");
        const auto considerRow = [&](int32_t i) {
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.maxIteration > parameters.maxIterationNumberVariable) return;
            if (anyFrozen) {
                const int32_t fSlot = static_cast<int32_t>(
                    JoinPredSliceTable::mixKey(static_cast<uint64_t>(static_cast<uint32_t>(s.validityId))) & 63u);
                uint8_t fState = (frozenCache[fSlot].scope == s.validityId) ? frozenCache[fSlot].state : uint8_t{ 0 };
                if (fState == 0) {
                    bool frozen = false;
                    for (NameId scope = s.validityId; scope != 0 && !frozen; scope = body.nameMap.parentOf(scope))
                        frozen = body.frozenOrBranches.lookup(scope) != 0;
                    fState = frozen ? uint8_t{ 2 } : uint8_t{ 1 };
                    frozenCache[fSlot] = FrozenCacheSlot{ s.validityId, fState };
                }
                if (fState == uint8_t{ 2 }) return;
            }
            if (body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr) return;
            const bool used = (s.isAnchor != 0 || s.nameId == equalityName
                || (s.nameId >= 0 && s.nameId < usedCoreMarkCount
                    && (usedCoreMarks[s.nameId] & (s.negation != 0 ? uint8_t{ 0x02 } : uint8_t{ 0x01 })) != 0));
            if (!used) return;
            assert(s.arity >= 0 && s.arity <= ExecutionParameters::MAX_ARITY);
            // `(=[x,x])` is read by reflexivity, never from a row: the witness of
            // a `!(=[x,x])` or of a goal `x = x` (D-866)
            // would give the same binding a second time.
            if (parameters.join_reflexivity && equalityName != 0 && s.nameId == equalityName
                && s.negation == 0 && s.arity == 2 && s.argFullId[0] == s.argFullId[1]) return;
            if (checkCanon && s.isAnchor == 0
                && (equalityName == 0 || s.nameId != equalityName)) {
                if (s.validityId == NameMap::MAIN_ID) {
                    if (hasMainClasses) {
                        for (int32_t k = 0; k < s.arity; ++k) {
                            const NameId arg = s.argFullId[k];
                            assert(arg > 0 && arg < mainCanonCheckCap);
                            if (mainCanonChecked[arg] != 0) continue;
                            mainCanonChecked[arg] = 1;
                            const NameId representative =
                                canonicalizer.representativeAt(body, arg, NameMap::MAIN_ID, genArena);
                            assert((representative == 0 || representative == arg)
                                && "JoinFiring::buildRows: the join reads a row that is not canonical at its scope");
                            (void)representative;
                        }
                    }
                } else {
                    const int32_t scSlot = static_cast<int32_t>(
                        JoinPredSliceTable::mixKey(
                            static_cast<uint64_t>(static_cast<uint32_t>(s.validityId))) & 63u);
                    if (noClassScopeCache[scSlot] != s.validityId) {
                        const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(s.validityId);
                        if (bucket == 0 || body.canonicalEquivalenceClassesMap.runLen(bucket) == 0) {
                            noClassScopeCache[scSlot] = s.validityId;
                        } else {
                            for (int32_t k = 0; k < s.arity; ++k) {
                                const NameId arg = s.argFullId[k];
                                const int64_t key = packStatementKey(arg, s.validityId);
                                const int32_t cSlot = static_cast<int32_t>(
                                    hashInt64Key(key) & static_cast<uint64_t>(kNonMainCanonCacheSize - 1));
                                if (nonMainCanonChecked[cSlot] == key) continue;
                                nonMainCanonChecked[cSlot] = key;
                                const NameId representative =
                                    canonicalizer.representativeAt(body, arg, s.validityId, genArena);
                                assert((representative == 0 || representative == arg)
                                    && "JoinFiring::buildRows: the join reads a row that is not canonical at its scope");
                                (void)representative;
                            }
                        }
                    }
                }
            }
            JoinRow row;
            row.nameId = s.nameId;
            row.negation = s.negation;
            row.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) row.arg[k] = s.argFullId[k];
            row.source = i;
            rows[count++] = row;
        };
        if (rowLimit > 0 && n > rowLimit) {
            for (int32_t i = 0; i < n && count < rowLimit; ++i) {
                if (body.intEncodedStatements[i].validityId == NameMap::MAIN_ID) considerRow(i);
            }
            for (int32_t i = 0; i < n && count < rowLimit; ++i) {
                if (body.intEncodedStatements[i].validityId != NameMap::MAIN_ID) considerRow(i);
            }
        } else {
            for (int32_t i = 0; i < n; ++i) considerRow(i);
        }
        genArena.popTo(canonTmpMark);
        RT_NOTE_ITERATIONS_HERE(count);
    }
    {
        RT_SCOPE_HERE("JOIN_ROWS_SORT");
        std::sort(rows, rows + count, JoinRowTable::rowLess);
        RT_NOTE_ITERATIONS_HERE(count);
    }

    uint8_t* flags = nullptr;
    {
        RT_SCOPE_HERE("JOIN_ROWS_FLAGS");
        flags = JoinFiring::allocScratchArray<uint8_t>(genArena, count + 1);
        if (count > 0) {
            const ArenaOffset flagsTmpMark = genArena.cursor();
            struct FlagSlot {
                int64_t key;
                uint8_t bits;
                uint8_t used;
            };
            const int32_t cap = JoinFiring::nextHashTableCapacity(count);
            const int32_t mask = cap - 1;
            FlagSlot* slots = JoinFiring::allocZeroedScratchArray<FlagSlot>(genArena, cap);
            int32_t* rowSlot = JoinFiring::allocScratchArray<int32_t>(genArena, count);

            for (int32_t r = 0; r < count; ++r) {
                const IntEncodedExpr& s = body.intEncodedStatements[rows[r].source];
                const int64_t key = packStatementKey(s.originalId, s.validityId);
                int32_t slot = static_cast<int32_t>(
                    JoinPredSliceTable::mixKey(static_cast<uint64_t>(key)) & static_cast<uint64_t>(mask));
                while (slots[slot].used != 0 && slots[slot].key != key) {
                    slot = (slot + 1) & mask;
                }
                if (slots[slot].used == 0) {
                    slots[slot].used = 1;
                    slots[slot].key = key;
                }
                rowSlot[r] = slot;
            }
            const auto markList = [&](const SharedExpressionList& list, uint8_t bit) {
                if (list.size() <= 0) return;
                for (int32_t j = 0; j < list.size(); ++j) {
                    const int64_t key = packStatementKey(list[j].originalId, list[j].validityId);
                    int32_t slot = static_cast<int32_t>(
                        JoinPredSliceTable::mixKey(static_cast<uint64_t>(key)) & static_cast<uint64_t>(mask));
                    while (slots[slot].used != 0) {
                        if (slots[slot].key == key) {
                            slots[slot].bits = static_cast<uint8_t>(slots[slot].bits | bit);
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            };
            markList(body.intLocalEncodedStatements, kRowLocal);
            markList(body.intLocalEncodedStatementsDelta, kRowNewLocal);
            markList(body.intExternalStatements, kRowMail);
            for (int32_t r = 0; r < count; ++r) flags[r] = slots[rowSlot[r]].bits;
            genArena.popTo(flagsTmpMark);
        } else {
            flags[0] = 0;
        }
    }
    out.rows = rows;
    out.count = count;
    out.flags = flags;
}

/// @brief Read a rule as a unit law or as a rule that carries a unit law
///        over.
///
/// @details
/// See the declaration. The premises are read in three passes: the anchor
/// atoms bind their variables to an anchor row's arguments; the equalities
/// that fix a variable not bound so far to an anchor argument bind it; the
/// typings over an anchor argument mark their variable as typed. What is
/// left is informative. Bound variables are written as the anchor argument's
/// name (`JoinUnitFrame::anchorNames`), so one constant has one spelling in
/// every pattern of the block.
///
/// @param premises     The rule's premises, names in the block's ids.
/// @param premiseCount Their number (1 to `FiringPremises::kMaxPremises`).
/// @param head         The rule's head atom (`readHeadAtom`).
/// @param frame        The block's anchor rows.
/// @param out          Receives the rule as read.
/// @return True when the rule is read; false for every other rule.
/// @invariant Pure; reads its arguments only.
/// @see markUnitRows, unitPatternOfRule.
bool JoinFiring::readUnitRule(const JoinAtom* premises, int32_t premiseCount, const JoinAtom& head,
                              const JoinUnitFrame& frame, JoinUnitRule& out) {
    assert(premiseCount >= 1 && premiseCount <= FiringPremises::kMaxPremises
        && "JoinFiring::readUnitRule: premise count outside the firing bounds");
    // Per variable: the index of the anchor argument it is bound to, or -1.
    int32_t bound[ExecutionParameters::MAX_KEY_SLOTS];
    bool typed[ExecutionParameters::MAX_KEY_SLOTS];
    int32_t variableLimit = 0;
    for (int32_t p = 0; p < premiseCount; ++p) noteAtomVariableLimit(premises[p], variableLimit);
    noteAtomVariableLimit(head, variableLimit);
    assert(variableLimit <= ExecutionParameters::MAX_KEY_SLOTS
        && "JoinFiring::readUnitRule: a rule's variables fit the key slots");
    for (int32_t v = 0; v < variableLimit; ++v) {
        bound[v] = -1;
        typed[v] = false;
    }
    bool frameAtom[FiringPremises::kMaxPremises] = {};
    // The anchor atoms.
    for (int32_t p = 0; p < premiseCount; ++p) {
        const JoinAtom& atom = premises[p];
        if (atom.negation != 0) continue;
        const JoinRow* anchorRow = nullptr;
        for (int32_t r = 0; r < frame.anchorRowCount && anchorRow == nullptr; ++r)
            if (frame.anchorRows[r].nameId == atom.nameId && frame.anchorRows[r].arity == atom.arity)
                anchorRow = &frame.anchorRows[r];
        if (anchorRow == nullptr) continue;
        for (int32_t a = 0; a < atom.arity; ++a) {
            const int32_t index = frame.anchorArgIndex(anchorRow->arg[a]);
            assert(index >= 0 && "JoinFiring::readUnitRule: an anchor row's argument is an anchor argument");
            if (atom.variable[a] < 0) {
                const int32_t fixedIndex = frame.anchorArgIndex(atom.fixedId[a]);
                if (fixedIndex < 0 || frame.anchorNames[fixedIndex] != frame.anchorNames[index]) return false;
                continue;
            }
            const int32_t v = atom.variable[a];
            if (bound[v] >= 0 && frame.anchorNames[bound[v]] != frame.anchorNames[index]) return false;
            bound[v] = index;
        }
        frameAtom[p] = true;
    }
    // The anchor argument an argument position stands for, or -1.
    const auto anchorIndexAt = [&](const JoinAtom& atom, int32_t a) -> int32_t {
        if (atom.variable[a] >= 0) return bound[atom.variable[a]];
        return frame.anchorArgIndex(atom.fixedId[a]);
    };
    // The equalities that fix a variable to an anchor argument.
    for (int32_t p = 0; p < premiseCount; ++p) {
        const JoinAtom& atom = premises[p];
        if (frameAtom[p] || atom.negation != 0 || frame.equality == 0
            || atom.nameId != frame.equality || atom.arity != 2) continue;
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t other = 1 - side;
            if (atom.variable[side] < 0 || bound[atom.variable[side]] >= 0) continue;
            const int32_t index = anchorIndexAt(atom, other);
            if (index < 0) continue;
            bound[atom.variable[side]] = index;
            frameAtom[p] = true;
            break;
        }
    }
    // The typings over an anchor argument.
    for (int32_t p = 0; p < premiseCount; ++p) {
        const JoinAtom& atom = premises[p];
        if (frameAtom[p] || atom.negation != 0 || atom.nameId != frame.membership || atom.arity != 2) continue;
        if (atom.variable[0] < 0 || anchorIndexAt(atom, 1) < 0) continue;
        typed[atom.variable[0]] = true;
        frameAtom[p] = true;
    }
    int32_t informative = 0;
    int32_t informativeAt = -1;
    for (int32_t p = 0; p < premiseCount; ++p) {
        if (frameAtom[p]) continue;
        ++informative;
        informativeAt = p;
    }
    if (informative > 1) return false;
    // An atom over the rule's free variables and the anchor arguments' names.
    const auto resolve = [&](const JoinAtom& atom, JoinAtom& resolved) -> bool {
        resolved = JoinAtom{};
        resolved.nameId = atom.nameId;
        resolved.negation = atom.negation;
        resolved.arity = atom.arity;
        for (int32_t a = 0; a < atom.arity; ++a) {
            const int32_t index = anchorIndexAt(atom, a);
            if (index >= 0) {
                resolved.variable[a] = -1;
                resolved.fixedId[a] = frame.anchorNames[index];
                continue;
            }
            if (atom.variable[a] < 0) return false;
            resolved.variable[a] = atom.variable[a];
        }
        return true;
    };
    out = JoinUnitRule{};
    out.informative = informative;
    bool inPremise[ExecutionParameters::MAX_KEY_SLOTS];
    for (int32_t v = 0; v < variableLimit; ++v) inPremise[v] = false;
    if (informative == 1) {
        const JoinAtom& atom = premises[informativeAt];
        if (atom.negation != 0 || !resolve(atom, out.premise)) return false;
        for (int32_t a = 0; a < out.premise.arity; ++a)
            if (out.premise.variable[a] >= 0) inPremise[out.premise.variable[a]] = true;
    }
    if (head.negation != 0) return false;
    if (frame.equality != 0 && head.nameId == frame.equality) return false;
    if (head.nameId == frame.membership && head.arity == 2) return false;
    if (frame.isAnchorPredicate(head.nameId)) return false;
    if (!resolve(head, out.head)) return false;
    bool headHasVariable = false;
    for (int32_t a = 0; a < out.head.arity; ++a) {
        const int32_t v = out.head.variable[a];
        if (v < 0) continue;
        if (!typed[v] && !inPremise[v]) return false;
        headHasVariable = true;
    }
    // A law without a variable states a fact of the anchor's constants, not
    // a fact of every object.
    return informative == 1 || headHasVariable;
}

/// @brief Number a unit pattern's variables by their first occurrence.
///
/// @details
/// See the declaration. A fixed position keeps variable -1 and its name; a
/// variable position gets fixed name 0.
///
/// @param pattern The pattern; its variables are renumbered from 0.
/// @return Nothing.
/// @invariant Pure; writes @p pattern only.
void JoinFiring::canonicalUnitPattern(JoinAtom& pattern) {
    int32_t seen[ExecutionParameters::MAX_ARITY];
    int32_t seenCount = 0;
    for (int32_t a = 0; a < pattern.arity; ++a) {
        if (pattern.variable[a] < 0) continue;
        int32_t number = -1;
        for (int32_t k = 0; k < seenCount && number < 0; ++k)
            if (seen[k] == pattern.variable[a]) number = k;
        if (number < 0) {
            number = seenCount;
            seen[seenCount++] = pattern.variable[a];
        }
        pattern.variable[a] = number;
        pattern.fixedId[a] = 0;
    }
    pattern.negation = 0;
}

/// @brief The unit pattern a rule with one informative premise gives from a
///        unit pattern.
///
/// @details
/// See the declaration. A variable of the premise takes either a fixed name
/// of the pattern or a variable of the pattern; a head variable outside the
/// premise is numbered behind the pattern's variables before the result is
/// numbered anew.
///
/// @param pattern A unit pattern (numbered by `canonicalUnitPattern`).
/// @param rule    A rule read with one informative premise (asserted).
/// @param out     Receives the pattern of the rule's head.
/// @return True when the premise holds for every instance of @p pattern.
/// @invariant Pure; reads its arguments only.
/// @see readUnitRule, markUnitRows.
bool JoinFiring::unitPatternOfRule(const JoinAtom& pattern, const JoinUnitRule& rule, JoinAtom& out) {
    assert(rule.informative == 1 && "JoinFiring::unitPatternOfRule: the rule has one informative premise");
    const JoinAtom& premise = rule.premise;
    if (premise.nameId != pattern.nameId || premise.arity != pattern.arity) return false;
    // Per variable of the rule: 0 not assigned, 1 a fixed name, 2 a variable
    // of the pattern; and that name or variable.
    int8_t kind[ExecutionParameters::MAX_KEY_SLOTS];
    int32_t term[ExecutionParameters::MAX_KEY_SLOTS];
    int32_t variableLimit = 0;
    noteAtomVariableLimit(premise, variableLimit);
    noteAtomVariableLimit(rule.head, variableLimit);
    assert(variableLimit <= ExecutionParameters::MAX_KEY_SLOTS
        && "JoinFiring::unitPatternOfRule: a rule's variables fit the key slots");
    for (int32_t v = 0; v < variableLimit; ++v) kind[v] = 0;
    for (int32_t a = 0; a < premise.arity; ++a) {
        const bool patternFixed = pattern.variable[a] < 0;
        if (premise.variable[a] < 0) {
            if (!patternFixed || pattern.fixedId[a] != premise.fixedId[a]) return false;
            continue;
        }
        const int32_t v = premise.variable[a];
        const int8_t k = patternFixed ? int8_t{ 1 } : int8_t{ 2 };
        const int32_t t = patternFixed ? static_cast<int32_t>(pattern.fixedId[a]) : pattern.variable[a];
        if (kind[v] == 0) {
            kind[v] = k;
            term[v] = t;
        } else if (kind[v] != k || term[v] != t) {
            return false;
        }
    }
    out = JoinAtom{};
    out.nameId = rule.head.nameId;
    out.arity = rule.head.arity;
    for (int32_t a = 0; a < rule.head.arity; ++a) {
        const int32_t v = rule.head.variable[a];
        if (v < 0) {
            out.variable[a] = -1;
            out.fixedId[a] = rule.head.fixedId[a];
        } else if (kind[v] == 1) {
            out.variable[a] = -1;
            out.fixedId[a] = static_cast<NameId>(term[v]);
        } else if (kind[v] == 2) {
            out.variable[a] = term[v];
        } else {
            out.variable[a] = ExecutionParameters::MAX_ARITY + v;
        }
    }
    canonicalUnitPattern(out);
    return true;
}

/// @brief Whether a rule names no object but the anchor's.
///
/// @details
/// See the declaration.
///
/// @param premises       The rule's premise atoms in the block's names.
/// @param premiseCount   Their number.
/// @param headText       The rule's head as the rule data holds it.
/// @param names          The block's name map.
/// @param anchorArgs     The arguments of the block's anchor rows at `main`.
/// @param anchorArgCount Their number.
/// @return True when every fixed name of the premises, and every fixed name
///         of the head that the block holds, is an anchor argument.
/// @invariant Pure; reads its arguments only.
bool JoinFiring::ruleNamesAnchorOnly(const JoinAtom* premises, int32_t premiseCount, const StrSpan& headText,
                                     const NameMap& names, const NameId* anchorArgs, int32_t anchorArgCount) {
    const auto anchorName = [&](NameId id) {
        for (int32_t k = 0; k < anchorArgCount; ++k)
            if (anchorArgs[k] == id) return true;
        return false;
    };
    for (int32_t q = 0; q < premiseCount; ++q) {
        const JoinAtom& atom = premises[q];
        for (int32_t a = 0; a < atom.arity; ++a)
            if (atom.variable[a] < 0 && !anchorName(atom.fixedId[a])) return false;
    }
    // The head's argument tokens `u_<name>`, wherever they stand.
    for (int32_t i = 1; i + 2 < headText.len; ++i) {
        if (headText.ptr[i] != 'u' || headText.ptr[i + 1] != '_') continue;
        if (headText.ptr[i - 1] != '[' && headText.ptr[i - 1] != ',') continue;
        int32_t start = i + 2;
        while (start + 1 < headText.len && headText.ptr[start] == 'u' && headText.ptr[start + 1] == '_') start += 2;
        int32_t end = start;
        while (end < headText.len && headText.ptr[end] != ',' && headText.ptr[end] != ']') ++end;
        const NameId id = names.lookup(StrSpan(headText.ptr + start, end - start));
        if (id != 0 && !anchorName(id)) return false;
        i = end;
    }
    return true;
}

/// @brief Whether a complete binding of a head rule or non-goal marker
///        stands on unit facts alone.
///
/// @details
/// See the declaration.
///
/// @param rule  The rule being joined.
/// @param rowOf Per premise, its row's index in the block rows, or
///              `kJoinReflexiveRow`.
/// @param rows  The block's rows with their flags.
/// @return True when the binding stands on unit facts alone.
/// @invariant Pure; reads its arguments only.
/// @see D-1147.
bool JoinFiring::unitFactsAlone(const JoinRuleView& rule, const int32_t* rowOf, const JoinBlockRows& rows) {
    if (!rule.headRule && !rule.markerRule) return false;
    int32_t informative = 0;
    for (int32_t q = 0; q < rule.premiseCount; ++q) {
        if (rowOf[q] == kJoinReflexiveRow) continue;
        const uint8_t rowFlags = rows.flags[rowOf[q]];
        if ((rowFlags & kRowFrame) != 0) continue;
        if ((rowFlags & kRowUnit) == 0) return false;
        ++informative;
    }
    return informative >= 2;
}

/// @brief Whether a row is an instance of a unit pattern.
///
/// @details
/// See the declaration.
///
/// @param pattern   A unit pattern (numbered by `canonicalUnitPattern`).
/// @param arguments The row's arguments as representatives.
/// @param fixed     Per position of a fixed name of the pattern, that name's
///                  representative at the row's scope.
/// @return True when the row is an instance of the pattern.
/// @invariant Pure; reads its arguments only.
bool JoinFiring::rowIsUnitFact(const JoinAtom& pattern, const NameId* arguments, const NameId* fixed) {
    NameId taken[ExecutionParameters::MAX_ARITY];
    bool has[ExecutionParameters::MAX_ARITY] = {};
    for (int32_t a = 0; a < pattern.arity; ++a) {
        const int32_t v = pattern.variable[a];
        if (v < 0) {
            if (arguments[a] != fixed[a]) return false;
            continue;
        }
        assert(v < ExecutionParameters::MAX_ARITY
            && "JoinFiring::rowIsUnitFact: a pattern's variables are numbered by first occurrence");
        if (!has[v]) {
            has[v] = true;
            taken[v] = arguments[a];
        } else if (taken[v] != arguments[a]) {
            return false;
        }
    }
    return true;
}

/// @brief Flag the anchor rows, the typing rows and the unit facts of a
///        block's rows.
///
/// @details
/// See the declaration. An anchor row below `main` is flagged as a frame
/// row too; only the anchor rows at `main` make the frame the laws are read
/// against. The rules are read in two steps. First every live
/// record at `main` is classified by its premises alone, in place: a record
/// whose premises are all of a frame shape is read at once, a record with
/// one positive premise of another shape is kept as a candidate under that
/// premise's predicate, every other record is passed over. A candidate's
/// head is read only when a pattern of its predicate exists, and once.
///
/// @param body           The block (read-only, phase 2).
/// @param storeBlock     The block's store block, or nullptr.
/// @param cumulativeSide The store side of all theorems the block may fire.
/// @param arena          The owner's gen-scratch arena: the anchor arguments
///                       stay on it for the burst, the scratch is rewound
///                       before the return.
/// @param rows           The block's rows (`buildRows`); their flags,
///                       `unitRows` and the anchor arguments are written.
/// @return Nothing.
/// @see unitFactsAlone, D-1147.
void JoinFiring::markUnitRows(const Memory& body, const Memory* storeBlock, const StoreSide& cumulativeSide,
                              ScratchArena& arena, JoinBlockRows& rows) const {
    rows.unitRows = false;
    rows.unitAnchorArgs = nullptr;
    rows.unitAnchorArgCount = 0;
    if (!parameters.unit_facts_alone_fire_nothing || rows.count == 0) return;
    RT_SCOPE_HERE("JOIN_UNIT_ROWS");
    JoinUnitFrame frame;
    frame.membership = body.nameMap.lookup(StrSpan("in", 2));
    frame.equality = body.nameMap.lookup(StrSpan("=", 1));
    if (frame.membership == 0) return;
    // The anchor arguments outlive this call (the firing gate reads them);
    // everything after the mark is scratch.
    NameId* keptAnchorArgs = JoinFiring::allocScratchArray<NameId>(arena, JoinUnitFrame::kMaxAnchorArgs);
    const ArenaOffset mark = arena.cursor();
    const auto nameAt = [&](NameId id, NameId scope) -> NameId {
        const NameId representative = canonicalizer.representativeAt(body, id, scope, arena);
        return representative != 0 ? representative : id;
    };
    for (int32_t r = 0; r < rows.count; ++r) {
        const JoinRow& row = rows.rows[r];
        const IntEncodedExpr& statement = body.intEncodedStatements[row.source];
        if (row.negation != 0 || statement.isAnchor == 0) continue;
        rows.flags[r] = static_cast<uint8_t>(rows.flags[r] | kRowFrame);
        if (statement.validityId != NameMap::MAIN_ID) continue;
        assert(frame.anchorRowCount < JoinUnitFrame::kMaxAnchorRows
            && "JoinFiring::markUnitRows: more anchor rows than the frame holds");
        frame.anchorRows[frame.anchorRowCount++] = row;
        for (int32_t a = 0; a < row.arity; ++a) {
            if (frame.anchorArgIndex(row.arg[a]) >= 0) continue;
            assert(frame.anchorArgCount < JoinUnitFrame::kMaxAnchorArgs
                && "JoinFiring::markUnitRows: more anchor arguments than the frame holds");
            frame.anchorArgs[frame.anchorArgCount] = row.arg[a];
            frame.anchorNames[frame.anchorArgCount] = nameAt(row.arg[a], NameMap::MAIN_ID);
            ++frame.anchorArgCount;
        }
    }
    if (frame.anchorRowCount == 0) {
        arena.popTo(mark);
        return;
    }
    std::memcpy(keptAnchorArgs, frame.anchorArgs, static_cast<std::size_t>(frame.anchorArgCount) * sizeof(NameId));
    rows.unitAnchorArgs = keptAnchorArgs;
    rows.unitAnchorArgCount = frame.anchorArgCount;
    for (int32_t r = 0; r < rows.count; ++r) {
        const JoinRow& row = rows.rows[r];
        if (row.negation != 0 || row.nameId != frame.membership || row.arity != 2) continue;
        if (frame.anchorArgIndex(row.arg[1]) < 0) continue;
        rows.flags[r] = static_cast<uint8_t>(rows.flags[r] | kRowFrame);
    }

    JoinAtom patterns[kMaxUnitPatterns];
    int32_t patternCount = 0;
    const auto addPattern = [&](JoinAtom& pattern) {
        canonicalUnitPattern(pattern);
        for (int32_t j = 0; j < patternCount; ++j) {
            const JoinAtom& known = patterns[j];
            if (known.nameId != pattern.nameId || known.arity != pattern.arity) continue;
            bool equal = true;
            for (int32_t a = 0; a < pattern.arity && equal; ++a)
                equal = known.variable[a] == pattern.variable[a] && known.fixedId[a] == pattern.fixedId[a];
            if (equal) return;
        }
        assert(patternCount < kMaxUnitPatterns
            && "JoinFiring::markUnitRows: more unit patterns than a block holds");
        patterns[patternCount++] = pattern;
    };

    bool allAnchorsPrefixed = true;
    for (int32_t r = 0; r < frame.anchorRowCount && allAnchorsPrefixed; ++r) {
        allAnchorsPrefixed = startsWithSpan(
            body.nameMap.decodeView(frame.anchorRows[r].nameId), "Anchor", 6);
    }

    // One source of rules: the block's own store, or its theorem store.
    struct RuleSource {
        const JoinRuleStore* store;
        const OwnJoinRuleIndex* index;
        const NameMap* names;
        const ValueInterner* ruleIn;
        const StoreSide* side;
        int32_t* toBlock;
        int32_t toBlockCount;
    };
    RuleSource sources[2];
    int32_t sourceCount = 0;
    if (body.joinRules.rules.size() > 0) {
        sources[sourceCount++] = RuleSource{
            &body.joinRules, &body.lbMemory.ownJoinRuleIndex, nullptr, &body.ruleInterner, nullptr, nullptr, 0
        };
    }
    if (storeBlock != nullptr && cumulativeSide.active() && !cumulativeSide.shadow
            && storeBlock->joinRules.rules.size() > 0) {
        const OwnJoinRuleIndex& storeIndex = storeBlock->lbMemory.ownJoinRuleIndex;
        const bool skipEmptyStore = allAnchorsPrefixed
            && storeIndex.hasMetaFor(storeBlock->joinRules)
            && storeIndex.unitCandidateRules().empty();
        if (!skipEmptyStore) {
            int32_t toBlockCount = 0;
            int32_t* toBlock = JoinFiring::allocStoreToBlockCache(storeBlock->nameMap, arena, toBlockCount);
            sources[sourceCount++] = RuleSource{
                &storeBlock->joinRules, &storeIndex, &storeBlock->nameMap,
                &storeBlock->ruleInterner, &cumulativeSide, toBlock, toBlockCount
            };
        }
    }
    const auto blockName = [&](const RuleSource& source, NameId id) -> NameId {
        if (source.names == nullptr) return id;
        assert(id > 0 && id <= source.names->nameCount() && "JoinFiring::markUnitRows: store name id out of range");
        if (source.toBlock[id] < 0)
            source.toBlock[id] = body.nameMap.lookup(source.names->decodeView(id));
        return source.toBlock[id];
    };
    // A record read in full: its premises in the block's names, its head.
    const auto readRecord = [&](const RuleSource& source, int32_t index, JoinUnitRule& out) -> bool {
        const JoinRuleRecord record = source.store->rules[index];
        if (source.index != nullptr && source.index->hasMetaFor(*source.store)) {
            const JoinRuleStaticMeta& meta = source.index->metaAt(index);
            if (meta.isHeadRule == 0 || meta.headParsed == 0) return false;
            if (source.side != nullptr && !source.side->allowsCopy(StoreRuleId{ meta.originalImplicationId })) {
                return false;
            }
            JoinAtom premises[FiringPremises::kMaxPremises];
            source.store->copyPremises(record, premises);
            for (int32_t p = 0; p < record.premiseCount; ++p) {
                JoinAtom& atom = premises[p];
                atom.nameId = blockName(source, atom.nameId);
                if (atom.nameId == 0) return false;
                for (int32_t a = 0; a < atom.arity; ++a) {
                    if (atom.variable[a] >= 0) continue;
                    atom.fixedId[a] = blockName(source, atom.fixedId[a]);
                    if (atom.fixedId[a] == 0) return false;
                }
            }
            JoinAtom head;
            if (meta.headParsed == 1) {
                head = meta.headAtom;
                head.nameId = blockName(source, head.nameId);
                if (head.nameId == 0) return false;
                for (int32_t a = 0; a < head.arity; ++a) {
                    if (head.variable[a] >= 0) continue;
                    head.fixedId[a] = blockName(source, head.fixedId[a]);
                    if (head.fixedId[a] == 0) return false;
                }
            } else {
                if (!readHeadAtom(source.ruleIn->decodeView(meta.valueId), body.nameMap,
                                  record.variableCount, head)) {
                    return false;
                }
            }
            return readUnitRule(premises, record.premiseCount, head, frame, out);
        }
        JoinAtom premises[FiringPremises::kMaxPremises];
        source.store->copyPremises(record, premises);
        for (int32_t p = 0; p < record.premiseCount; ++p) {
            if (!JoinFiring::translateJoinAtomToBlock(
                    premises[p], source.names, body.nameMap, source.toBlock, source.toBlockCount)) {
                return false;
            }
        }
        const ArenaOffset dataMark = arena.cursor();
        char* data = JoinFiring::allocScratchArray<char>(arena, record.dataLength);
        source.store->copyData(record, data);
        const LmvBlobView lmv(data, record.dataLength);
        bool read = !lmv.ordis2Demand() && !lmv.isMarker()
            && (source.side == nullptr || source.side->allowsCopy(StoreRuleId{ lmv.originalImplicationId() }));
        JoinAtom head;
        read = read && readHeadAtom(source.ruleIn->decodeView(lmv.valueId()), body.nameMap,
                                    record.variableCount, head);
        read = read && readUnitRule(premises, record.premiseCount, head, frame, out);
        arena.popTo(dataMark);
        return read;
    };

    // The records with one premise of no frame shape, under its predicate.
    // `rule`: -1 not read, -2 no rule of this reading, else its index in
    // `carried`.
    struct Candidate {
        int32_t source;
        int32_t record;
        NameId predicate;
        int32_t rule;
    };
    int32_t recordTotal = 0;
    for (int32_t s = 0; s < sourceCount; ++s) {
        const RuleSource& source = sources[s];
        const bool fast = allAnchorsPrefixed && source.index != nullptr
            && source.index->hasMetaFor(*source.store);
        recordTotal += fast ? source.index->unitCandidateRules().size()
                            : source.store->rules.size();
    }
    Candidate* candidates = JoinFiring::allocScratchArray<Candidate>(arena, recordTotal + 1);
    int32_t candidateCount = 0;
    const auto inspectCandidateRecord = [&](int32_t s, const RuleSource& source, int32_t i) {
        const JoinRuleRecord record = source.store->rules[i];
        if (!source.store->alive(record) || record.validityId != NameMap::MAIN_ID) return;
        int32_t informative = 0;
        NameId predicate = 0;
        bool usable = true;
        for (int32_t p = 0; p < record.premiseCount && usable; ++p) {
            const JoinAtom& atom = source.store->atoms[record.firstAtom + p];
            const NameId name = blockName(source, atom.nameId);
            if (name == 0) {
                usable = false;
                break;
            }
            const bool frameShape = atom.negation == 0
                && (frame.isAnchorPredicate(name)
                    || (atom.arity == 2 && (name == frame.membership
                        || (frame.equality != 0 && name == frame.equality))));
            if (frameShape) continue;
            ++informative;
            predicate = name;
            usable = atom.negation == 0 && informative <= 1;
        }
        if (!usable) return;
        if (informative == 1) {
            candidates[candidateCount++] = Candidate{ s, i, predicate, -1 };
            return;
        }
        JoinUnitRule rule;
        if (!readRecord(source, i, rule)) return;
        if (rule.informative == 0) {
            addPattern(rule.head);
        } else {
            // An equality or a membership that is no frame premise is the
            // rule's one informative premise.
            candidates[candidateCount++] = Candidate{ s, i, rule.premise.nameId, -1 };
        }
    };
    for (int32_t s = 0; s < sourceCount; ++s) {
        const RuleSource& source = sources[s];
        const bool fast = allAnchorsPrefixed && source.index != nullptr
            && source.index->hasMetaFor(*source.store);
        if (fast) {
            const PagedVector<int32_t>& cands = source.index->unitCandidateRules();
            for (int32_t ci = 0; ci < cands.size(); ++ci) {
                inspectCandidateRecord(s, source, cands[ci]);
            }
        } else {
            for (int32_t i = 0; i < source.store->rules.size(); ++i) {
                inspectCandidateRecord(s, source, i);
            }
        }
    }
    // What the rules with one informative premise give from the patterns.
    JoinUnitRule* carried = JoinFiring::allocScratchArray<JoinUnitRule>(arena, candidateCount + 1);
    int32_t carriedCount = 0;
    int32_t frontier = 0;
    while (frontier < patternCount) {
        const int32_t end = patternCount;
        for (int32_t c = 0; c < candidateCount; ++c) {
            Candidate& candidate = candidates[c];
            if (candidate.rule == -2) continue;
            bool wanted = false;
            for (int32_t j = frontier; j < end && !wanted; ++j)
                wanted = patterns[j].nameId == candidate.predicate;
            if (!wanted) continue;
            if (candidate.rule == -1) {
                JoinUnitRule rule;
                if (readRecord(sources[candidate.source], candidate.record, rule) && rule.informative == 1) {
                    carried[carriedCount] = rule;
                    candidate.rule = carriedCount++;
                } else {
                    candidate.rule = -2;
                    continue;
                }
            }
            for (int32_t j = frontier; j < end; ++j) {
                JoinAtom derived;
                if (unitPatternOfRule(patterns[j], carried[candidate.rule], derived)) addPattern(derived);
            }
        }
        frontier = end;
    }

    // The rows that are instances of a pattern. A row's names and the
    // patterns' fixed names are read as class representatives at the row's
    // scope: a row in a case is judged by what the case knows. The patterns'
    // fixed names at a scope are kept for the last scopes seen.
    static constexpr int32_t kScopeSlots = 8;
    NameId slotScope[kScopeSlots] = {};
    NameId* slotFixed = nullptr;
    if (patternCount > 0) {
        slotFixed = JoinFiring::allocScratchArray<NameId>(
            arena, kScopeSlots * patternCount * ExecutionParameters::MAX_ARITY);
    }
    int32_t nextSlot = 0;
    for (int32_t r = 0; r < rows.count && patternCount > 0; ++r) {
        const JoinRow& row = rows.rows[r];
        if (row.negation != 0 || (rows.flags[r] & kRowFrame) != 0) continue;
        bool predicateKnown = false;
        for (int32_t j = 0; j < patternCount && !predicateKnown; ++j)
            predicateKnown = patterns[j].nameId == row.nameId && patterns[j].arity == row.arity;
        if (!predicateKnown) continue;
        const NameId scope = body.intEncodedStatements[row.source].validityId;
        int32_t slot = 0;
        while (slot < kScopeSlots && slotScope[slot] != scope) ++slot;
        if (slot == kScopeSlots) {
            slot = nextSlot;
            nextSlot = (nextSlot + 1) % kScopeSlots;
            slotScope[slot] = scope;
            for (int32_t j = 0; j < patternCount; ++j)
                for (int32_t a = 0; a < patterns[j].arity; ++a)
                    slotFixed[(slot * patternCount + j) * ExecutionParameters::MAX_ARITY + a] =
                        patterns[j].variable[a] < 0 ? nameAt(patterns[j].fixedId[a], scope) : 0;
        }
        NameId arguments[ExecutionParameters::MAX_ARITY];
        for (int32_t a = 0; a < row.arity; ++a) arguments[a] = nameAt(row.arg[a], scope);
        for (int32_t j = 0; j < patternCount; ++j) {
            const JoinAtom& pattern = patterns[j];
            if (pattern.nameId != row.nameId || pattern.arity != row.arity) continue;
            const NameId* fixed = slotFixed + (slot * patternCount + j) * ExecutionParameters::MAX_ARITY;
            if (!rowIsUnitFact(pattern, arguments, fixed)) continue;
            rows.flags[r] = static_cast<uint8_t>(rows.flags[r] | kRowUnit);
            rows.unitRows = true;
            break;
        }
    }
    arena.popTo(mark);
}

/// @brief Prepare the further sort orders of a block's rows: their memory
///        now, their sort when a premise first reads them.
///
/// @details
/// Counts the rows per arity, then, for each argument position p from 1 to
/// `kJoinBlockOrderPositions`, the rows whose arity is greater than p. The
/// count does not grow with p, so the positions with at least
/// `kJoinOrderMinimumRows` such rows are 1 to some last one; each gets an
/// index array of one entry per row and is marked not built. The first
/// premise that reads the order (`JoinRowTable::bestCandidates`) sorts the
/// array by predicate, negation, arity, the argument at p, then the row
/// number (`buildJoinRowOrder`). The arrays and the `JoinRowOrder` array are
/// taken from @p genArena's byte-bump tier before the join starts, since the
/// join rewinds the arena to a mark per binding (`BlockJoin::complete`); they
/// live until `fireBlock` rewinds the arena, as the rows do. A bound
/// variable or fixed name at a later position of a premise then narrows the
/// premise's candidates; every candidate set still holds all rows that fit,
/// so the bindings the join finds do not change (D-902).
///
/// @param rows     The block rows, sorted (`buildRows`); receives the orders
///                 and their count (0 orders: nullptr).
/// @param genArena The worker's gen-scratch arena.
/// @return Nothing.
void JoinFiring::prepareOrders(JoinBlockRows& rows, ScratchArena& genArena) {
    static_assert(kJoinBlockOrderPositions < ExecutionParameters::MAX_ARITY,
                  "JoinFiring::prepareOrders: every ordered position is an argument position");
    rows.orders = nullptr;
    rows.orderCount = 0;
    int32_t ofArity[ExecutionParameters::MAX_ARITY + 1] = {};
    for (int32_t r = 0; r < rows.count; ++r) {
        const int32_t arity = rows.rows[r].arity;
        assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
            && "JoinFiring::prepareOrders: a row's arity is within MAX_ARITY");
        ++ofArity[arity];
    }
    // The rows whose arity is greater than the position.
    int32_t reaching = rows.count - ofArity[0];
    int32_t reachingAt[kJoinBlockOrderPositions]{};
    int32_t orderCount = 0;
    for (int32_t position = 1; position <= kJoinBlockOrderPositions; ++position) {
        reaching -= ofArity[position];
        if (reaching < kJoinOrderMinimumRows) break;
        reachingAt[orderCount] = reaching;
        orderCount = position;
    }
    if (orderCount == 0) return;
    JoinRowOrder* orders = JoinFiring::allocScratchArray<JoinRowOrder>(genArena, orderCount);
    assert(rows.count <= INT32_MAX / static_cast<int32_t>(sizeof(int32_t))
        && "JoinFiring::prepareOrders: an index array fits one arena allocation");
    for (int32_t o = 0; o < orderCount; ++o) {
        int32_t* index = JoinFiring::allocScratchArray<int32_t>(genArena, rows.count);
        const int32_t argCap = JoinFiring::nextHashTableCapacity(reachingAt[o]);
        JoinArgRangeSlot* argSlots = JoinFiring::allocScratchArray<JoinArgRangeSlot>(genArena, argCap);
        orders[o] = JoinRowOrder{ o + 1, index, false, argSlots, argCap - 1 };
    }
    rows.orders = orders;
    rows.orderCount = orderCount;
}

/// @brief The rows whose flags meet a mask, as a table of their own.
///
/// @details
/// The block rows are walked in order and every row with one of the mask's
/// flags is copied, its `source` set to its index in the block rows; equal
/// contents keep ascending sources, so the copy is sorted by
/// `JoinRowTable::rowLess` like the block rows.
///
/// @param rows     The block rows.
/// @param mask     The flags a row needs one of.
/// @param genArena The worker's gen-scratch arena.
/// @param count    Receives how many rows the table holds.
/// @return The table's rows (nullptr when none).
JoinRow* JoinFiring::seedRows(const JoinBlockRows& rows, uint8_t mask, ScratchArena& genArena,
                              int32_t& count) {
    count = 0;
    for (int32_t r = 0; r < rows.count; ++r)
        if ((rows.flags[r] & mask) != 0) ++count;
    if (count == 0) return nullptr;
    JoinRow* out = JoinFiring::allocScratchArray<JoinRow>(genArena, count);
    int32_t w = 0;
    for (int32_t r = 0; r < rows.count; ++r) {
        if ((rows.flags[r] & mask) == 0) continue;
        out[w] = rows.rows[r];
        out[w].source = r;
        ++w;
    }
    return out;
}

/// @brief Read one record of a join rule store as the join reads it.
///
/// @details
/// The premises and the rule data are copied out of the store (the data
/// onto the gen-scratch arena). A theorem store's record is in the store's
/// names: its predicates and fixed names are looked up in the block's name
/// map without minting. A predicate the block does not know leaves the rule
/// unable to match any row, and the call answers false; a fixed name the
/// block does not know becomes id 0, which no row carries.
///
/// @param store      The store the record is in.
/// @param record     The record: a rule with premises (asserted).
/// @param body       The firing block.
/// @param storeNames The store's name map, nullptr for the block's own
///                   store.
/// @param ruleIn     The interner of the record's data ids.
/// @param genArena   The worker's gen-scratch arena (the data copy).
/// @param out        Receives the rule.
/// @return True when the rule can match a row of the block.
bool JoinFiring::readRule(const JoinRuleStore& store, const JoinRuleRecord& record,
                          const Memory& body, const NameMap* storeNames,
                          const ValueInterner& ruleIn, ScratchArena& genArena,
                          JoinRuleView& out) {
    assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
        && "JoinFiring::readRule: premise count outside the firing bounds");
    store.copyPremises(record, out.premises);
    out.premiseCount = record.premiseCount;
    out.variableCount = record.variableCount;
    char* data = JoinFiring::allocScratchArray<char>(genArena, record.dataLength);
    store.copyData(record, data);
    out.data = data;
    out.dataLength = record.dataLength;
    out.ruleIn = &ruleIn;
    out.fromStore = storeNames != nullptr;
    out.headIsRow = false;
    if (storeNames == nullptr) return true;
    for (int32_t p = 0; p < out.premiseCount; ++p) {
        JoinAtom& atom = out.premises[p];
        const NameId name = body.nameMap.lookup(storeNames->decodeView(atom.nameId));
        if (name == 0) return false;
        atom.nameId = name;
        for (int32_t a = 0; a < atom.arity; ++a)
            if (atom.variable[a] < 0)
                atom.fixedId[a] = body.nameMap.lookup(storeNames->decodeView(atom.fixedId[a]));
    }
    return true;
}

/// @brief Classify and pre-parse a candidate flat rule head against @p names.
///
/// @details Returns `0` when @p text is non-flat or a fixed token retains any `"u_"`
///          substring after stripping one leading `u_`, `1` when flat and every name
///          resolved in @p names (populating @p out), and `2` when structurally flat
///          but a predicate or fixed name is absent (resetting @p out).
///
/// @param text          Rule head template string.
/// @param names         Name map used for non-minting resolution.
/// @param variableCount Rule variable count.
/// @param out           Receives parsed `JoinAtom` when return value is `1`.
/// @return Parse status code (`0`, `1`, or `2`).
/// @invariant Pure; reads @p names only.
/// @see readHeadAtom, syncRuleIndexMeta.
uint8_t JoinFiring::classifyHeadAtom(const StrSpan& text, const NameMap& names,
                                     int32_t variableCount, JoinAtom& out) {
    out = JoinAtom{};
    int32_t negation = 0;
    int32_t argCount = 0;
    StrSpan name;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (!SharedFactStore::flatAtom(text, negation, name, args, argCount)) return 0;
    out.nameId = names.lookup(name);
    out.negation = negation;
    out.arity = argCount;
    bool missing = (out.nameId == 0);
    for (int32_t slot = 0; slot < argCount; ++slot) {
        const StrSpan token = args[slot];
        int32_t number = 0;
        bool decimal = token.len > 0 && token.len <= 9;
        for (int32_t index = 0; index < token.len && decimal; ++index) {
            decimal = token.ptr[index] >= '0' && token.ptr[index] <= '9';
            if (decimal) number = number * 10 + (token.ptr[index] - '0');
        }
        if (decimal && number >= 1 && number <= variableCount && token.ptr[0] != '0') {
            out.variable[slot] = number - 1;
            continue;
        }
        StrSpan fixed = token;
        if (startsWithSpan(fixed, "u_", 2)) fixed = StrSpan(fixed.ptr + 2, fixed.len - 2);
        if (fixed.len == 0 || containsSpan(fixed, StrSpan("u_", 2))) {
            out = JoinAtom{};
            return 0;
        }
        out.variable[slot] = -1;
        out.fixedId[slot] = names.lookup(fixed);
        if (out.fixedId[slot] == 0) missing = true;
    }
    if (missing) {
        out = JoinAtom{};
        return 2;
    }
    return 1;
}

/// @brief Read a rule's head template as an atom over the rule's variables.
///
/// @details
/// See the declaration: a flat atom whose tokens are variable decimals
/// (1 to @p variableCount) or fixed names, each fixed name looked up in
/// @p names after one `u_` prefix is removed.
///
/// @param text          The head template.
/// @param names         The firing block's name map.
/// @param variableCount How many variables the rule's premises number.
/// @param out           Receives the head atom.
/// @return True when the head can be a row of the block.
/// @invariant Pure; reads the name map only.
/// @see JoinRuleView::head, readRule.
bool JoinFiring::readHeadAtom(const StrSpan& text, const NameMap& names, int32_t variableCount,
                              JoinAtom& out) {
    return classifyHeadAtom(text, names, variableCount, out) == 1;
}

/// @brief The premise a binding holds by reflexivity, as the firing reads a
///        premise.
///
/// @details
/// A positive equality premise whose two sides take one name holds without a
/// row (`kJoinReflexiveRow`, D-864). Its
/// stand-in statement is `(=[v,v])` at `main`: no statement id (`originalId`
/// 0, the mark of a reflexive premise), no iteration, no level, no anchor;
/// both arguments are @p value. The firing seals its text from the arguments
/// (`HashRuleEvaluator::sealFiringPremises`).
///
/// @param equalityId The block's id of the predicate `=` (nonzero, asserted).
/// @param value      The name both sides take (nonzero, asserted).
/// @param out        Receives the stand-in statement.
/// @return Nothing.
/// @invariant Pure; writes @p out only.
/// @see joinReflexiveValue, HashRuleEvaluator::prepareFiringPremises.
void JoinFiring::reflexivePremise(NameId equalityId, NameId value, IntEncodedExpr& out) {
    assert(equalityId != 0 && value != 0 && "reflexivePremise: an equality over a known name");
    std::memset(&out, 0, sizeof(out));
    out.nameId = equalityId;
    out.negation = 0;
    out.arity = 2;
    out.maxIteration = -1;
    out.originalId = 0;
    out.validityId = NameMap::MAIN_ID;
    for (int32_t a = 0; a < ExecutionParameters::MAX_ARITY; ++a) out.argIteration[a] = -1;
    for (int32_t a = 0; a < 2; ++a) {
        out.argId[a] = value;
        out.argFullId[a] = value;
    }
}

/// @brief Prepare a block's sorted rows, order buffers, seed tables, and seeded-predicate masks.
/// @details Materializes `JoinBlockRows`, O(1) row/slice/exact indexes, `JoinScopeTable`, `JoinRowMeta`,
///          and seed predicate marks onto @p prepArena once per block burst so `firePreparedBlock` can
///          execute lock-free across helping workers.
/// @param body      Read-only logic block.
/// @param prepArena Owner's generation scratch arena.
/// @param out       Prepared snapshot initialized and filled onto @p prepArena.
/// @return Nothing.
void JoinFiring::prepareBlock(const Memory& body, ScratchArena& prepArena,
                              JoinPreparedBlock& out) const {
    out = JoinPreparedBlock{};
    {
        RT_SCOPE_HERE("JOIN_BUILD_ROWS");
        buildRows(body, prepArena, out.rows);
        RT_NOTE_ITERATIONS_HERE(out.rows.count);
    }
    {
        RT_SCOPE_HERE("JOIN_BUILD_ORDERS");
        prepareOrders(out.rows, prepArena);
        RT_NOTE_ITERATIONS_HERE(out.rows.orderCount);
    }
    buildScopeTable(body, out.rows, prepArena, out.scopeTable);

    const bool trackRowScopeMasks =
        !out.scopeTable.overflow && out.scopeTable.scopeCount > 1 && out.scopeTable.scopeCount <= 64;
    if (out.rows.count > 0) {
        auto* meta = reinterpret_cast<JoinRowMeta*>(prepArena.resolve(prepArena.alloc(
            out.rows.count * static_cast<int32_t>(sizeof(JoinRowMeta)),
            static_cast<int32_t>(alignof(JoinRowMeta)))));
        int16_t* rowNonIf = nullptr;
        if (trackRowScopeMasks) {
            rowNonIf = reinterpret_cast<int16_t*>(prepArena.resolve(prepArena.alloc(
                out.rows.count * static_cast<int32_t>(sizeof(int16_t)),
                static_cast<int32_t>(alignof(int16_t)))));
            out.rowNonIfIdx = rowNonIf;
        }
        const int32_t nameCap = body.nameMap.nameCount() + 2;
        uint8_t* argHasUState = reinterpret_cast<uint8_t*>(prepArena.resolve(prepArena.alloc(nameCap, 1)));
        std::memset(argHasUState, 0, static_cast<std::size_t>(nameCap));
        out.argHasU = argHasUState;
        out.argHasUCount = nameCap;
        const TypedColdSet<NameId>& prodRecIds = body.overallHashMemory.productsOfRecursionIds;
        const bool needSec = parameters.join_request_limits;
        const bool needLocalSet = parameters.incubator_mode;
        const bool hasStatementLevels = body.intStatementLevelsMap.count() > 0;
        for (int32_t r = 0; r < out.rows.count; ++r) {
            const IntEncodedExpr& s = body.intEncodedStatements[out.rows.rows[r].source];
            JoinRowMeta m{};
            m.validityId = s.validityId;
            m.originalId = s.originalId;
            m.scopeIdx = out.scopeTable.overflow ? int16_t{ -1 } : out.scopeTable.findIdx(s.validityId);
            assert((out.scopeTable.overflow || m.scopeIdx >= 0)
                && "JoinFiring::prepareBlock: row scope missing from scope table");
            m.nonIfScopeIdx = (m.scopeIdx >= 0) ? out.scopeTable.nonIfOf[m.scopeIdx] : int16_t{ -1 };
            if (rowNonIf != nullptr) rowNonIf[r] = m.nonIfScopeIdx;
            m.isHypo = s.isHypo;
            m.isAnchor = s.isAnchor;
            m.isMainAnchor = (s.validityId == NameMap::MAIN_ID && s.isAnchor != 0) ? uint8_t{ 1 } : uint8_t{ 0 };
            m.flags = out.rows.flags[r];
            m.maxIteration = s.maxIteration;
            m.hasUnchangeableArg = 0;
            const int64_t stmtKey = packStatementKey(s.originalId, s.validityId);
            m.inLocalSet = (needLocalSet && body.intLocalEncodedStatementsSet.contains(stmtKey))
                ? uint8_t{ 1 } : uint8_t{ 0 };
            uint64_t rowLvMask = 0;
            uint8_t rowLvOver = 0;
            if (hasStatementLevels && s.originalId != 0) {
                const int32_t lvId = body.intStatementLevelsMap.lookup(stmtKey);
                if (lvId != 0) {
                    const int32_t rl = body.intStatementLevelsMap.runLen(lvId);
                    for (int32_t j = 0; j < rl; ++j) {
                        const int lv = body.intStatementLevelsMap.valueAt(lvId, j);
                        if (lv < 0) continue;
                        if (lv < 64) rowLvMask |= (uint64_t{ 1 } << lv);
                        else { rowLvOver = 1; break; }
                    }
                }
            }
            m.levelMask = rowLvOver != 0 ? uint64_t{ 0 } : rowLvMask;
            m.levelOverflow = rowLvOver;
            uint8_t pure = 1;
            for (int32_t a = 0; a < s.arity; ++a) {
                const NameId arg = s.argFullId[a];
                if (s.argUnchangeable[a] != 0) m.hasUnchangeableArg = 1;
                assert(arg > 0 && arg < nameCap
                    && "JoinFiring::prepareBlock: argument id out of range");
                if (argHasUState[arg] == 0) {
                    argHasUState[arg] = containsSpan(body.nameMap.decodeView(arg), StrSpan("u_", 2))
                        ? uint8_t{ 2 } : uint8_t{ 1 };
                }
                if (argHasUState[arg] == uint8_t{ 2 }) out.anyRowArgHasEmbeddedU = true;
                if (s.argIteration[a] > -1 && !prodRecIds.contains(arg)) pure = 0;
                if (needSec && m.secCount != uint8_t{ 0xFF }) {
                    const NameId secId = unknownValueOf(arg, s.argIteration[a], s.validityId, body,
                                                        NamedValues::NotCounted);
                    if (secId != 0) {
                        bool dup = false;
                        for (uint8_t si = 0; si < m.secCount; ++si) {
                            if (m.sec[si] == secId) { dup = true; break; }
                        }
                        if (!dup) {
                            if (m.secCount < 4) m.sec[m.secCount++] = secId;
                            else m.secCount = uint8_t{ 0xFF };
                        }
                    }
                }
            }
            m.isPure = pure;
            if (pure != 0) out.anyPureRow = true;
            meta[r] = m;
        }
        out.rowMeta = meta;
    }

    const int32_t maskScopeCount = trackRowScopeMasks ? out.scopeTable.scopeCount : 0;
    out.predSlices = buildPredSliceTable(out.rows.rows, out.rows.count, prepArena,
                                         out.rowNonIfIdx, maskScopeCount);
    out.arg0Index = buildArg0Index(out.rows.rows, out.rows.count, out.predSlices, prepArena,
                                   out.rowNonIfIdx, maskScopeCount);
    out.exactRowIndex = buildExactRowTable(out.rows.rows, out.rows.count, prepArena);

    const auto makeSeeds = [&](uint8_t mask, int32_t visitPool) {
        JoinSeeds seeds;
        seeds.mask = mask;
        seeds.visitPool = visitPool;
        seeds.rows = seedRows(out.rows, mask, prepArena, seeds.count);
        seeds.predSlices = buildPredSliceTable(seeds.rows, seeds.count, prepArena);
        seeds.arg0Index = buildArg0Index(seeds.rows, seeds.count, seeds.predSlices, prepArena);
        return seeds;
    };
    out.localSeed = makeSeeds(kRowLocal, JoinRuleStore::kPoolMailed);
    out.freshSeed = makeSeeds(static_cast<uint8_t>(kRowNewLocal | kRowMail), JoinRuleStore::kPoolAll);
    out.mailSeed = makeSeeds(kRowMail, JoinRuleStore::kPoolLocal);

    out.storeBlock = (body.theoremStore != nullptr)
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    out.windowSide = (body.theoremStore != nullptr)
        ? body.theoremStore->windowSide(body) : StoreSide{};
    out.cumulativeSide = (body.theoremStore != nullptr)
        ? body.theoremStore->cumulativeSide(body) : StoreSide{};
    markUnitRows(body, out.storeBlock, out.cumulativeSide, prepArena, out.rows);

    const auto buildMarks = [&](const JoinSeeds& seeds, const NameMap* storeNames,
                                int32_t& markCountOut) -> const uint8_t* {
        markCountOut = (storeNames != nullptr ? storeNames->nameCount() : body.nameMap.nameCount()) + 2;
        uint8_t* marks = JoinFiring::allocZeroedScratchArray<uint8_t>(prepArena, markCountOut);
        joinMarkSeedPredicates(seeds.rows, seeds.count, [&](NameId predicate) -> NameId {
            return storeNames != nullptr ? storeNames->lookup(body.nameMap.decodeView(predicate))
                                         : predicate;
        }, marks, markCountOut);
        return marks;
    };
    const bool hasOwnRules = body.joinRules.rules.size() > 0;
    const bool hasStoreRules = out.storeBlock != nullptr && out.storeBlock->joinRules.rules.size() > 0;
    const bool buildStoreFilter = hasStoreRules
        && ((out.windowSide.active() && !out.windowSide.shadow)
            || (out.cumulativeSide.active() && !out.cumulativeSide.shadow));
    const bool useStoreBitsets = buildStoreFilter && out.rows.count > 0
        && out.storeBlock->lbMemory.ownJoinRuleIndex.hasBitsetsFor(out.storeBlock->joinRules);
    if (out.localSeed.count > 0) {
        if (hasOwnRules)
            out.ownLocalMarks = buildMarks(out.localSeed, nullptr, out.ownLocalMarkCount);
        if (!useStoreBitsets && out.windowSide.active() && !out.windowSide.shadow && hasStoreRules)
            out.storeWindowMarks = buildMarks(out.localSeed, &out.storeBlock->nameMap, out.storeWindowMarkCount);
    }
    if (out.freshSeed.count > 0) {
        if (hasOwnRules)
            out.ownFreshMarks = buildMarks(out.freshSeed, nullptr, out.ownFreshMarkCount);
        if (!useStoreBitsets && out.cumulativeSide.active() && !out.cumulativeSide.shadow && hasStoreRules)
            out.storeCumMarks = buildMarks(out.freshSeed, &out.storeBlock->nameMap, out.storeCumMarkCount);
    }
    if (out.mailSeed.count > 0 && hasOwnRules) {
        out.ownMailMarks = buildMarks(out.mailSeed, nullptr, out.ownMailMarkCount);
    }

    const int32_t predMarkCount = body.nameMap.nameCount() + 2;
    uint8_t* predMarks = JoinFiring::allocZeroedScratchArray<uint8_t>(prepArena, predMarkCount);
    const NameId blockEqId = body.nameMap.lookup(StrSpan("=", 1));
    if (blockEqId != 0) {
        assert(blockEqId > 0 && blockEqId < predMarkCount);
        predMarks[blockEqId] = static_cast<uint8_t>(predMarks[blockEqId] | uint8_t{ 0x0C });
    }
    uint8_t* storePredMarks = nullptr;
    int32_t storePredMarkCount = 0;
    if (buildStoreFilter && !useStoreBitsets) {
        storePredMarkCount = out.storeBlock->nameMap.nameCount() + 2;
        storePredMarks = JoinFiring::allocZeroedScratchArray<uint8_t>(prepArena, storePredMarkCount);
    }
    uint64_t ownPresentBloom = 0;
    uint64_t storePresentBloom = 0;
    NameId prevPred = 0;
    int32_t prevNeg = -1;
    for (int32_t r = 0; r < out.rows.count; ++r) {
        const NameId pred = out.rows.rows[r].nameId;
        const int32_t neg = out.rows.rows[r].negation;
        if (pred == prevPred && neg == prevNeg) continue;
        assert(pred > 0 && pred < predMarkCount && "JoinFiring::prepareBlock: row predicate id out of range");
        if (pred != prevPred && startsWithSpan(body.nameMap.decodeView(pred), "Anchor", 6)) {
            predMarks[pred] = static_cast<uint8_t>(predMarks[pred] | uint8_t{ 0x0C });
        }
        prevPred = pred;
        prevNeg = neg;
        JoinFiring::markPredicatePresence(pred, neg, predMarks, predMarkCount, ownPresentBloom);
        if (buildStoreFilter && !useStoreBitsets) {
            const NameId storePred = out.storeBlock->nameMap.lookup(body.nameMap.decodeView(pred));
            if (storePred != 0) {
                JoinFiring::markPredicatePresence(
                    storePred, neg, storePredMarks, storePredMarkCount, storePresentBloom);
            }
        }
    }
    if (parameters.join_reflexivity) {
        if (blockEqId != 0) {
            JoinFiring::markPredicatePresence(blockEqId, 0, predMarks, predMarkCount, ownPresentBloom);
        }
        if (buildStoreFilter && !useStoreBitsets) {
            const NameId storeEqualityName = out.storeBlock->nameMap.lookup(StrSpan("=", 1));
            if (storeEqualityName != 0) {
                JoinFiring::markPredicatePresence(
                    storeEqualityName, 0, storePredMarks, storePredMarkCount, storePresentBloom);
            }
        }
    }
    if (useStoreBitsets) {
        const OwnJoinRuleIndex& storeIdx = out.storeBlock->lbMemory.ownJoinRuleIndex;
        const int32_t wordCount = storeIdx.bitsetWordCount();
        assert(wordCount > 0 && "JoinFiring::prepareBlock: nonempty store must have positive bitset words");
        uint64_t* elig = reinterpret_cast<uint64_t*>(prepArena.resolve(prepArena.alloc(
            wordCount * static_cast<int32_t>(sizeof(uint64_t)),
            static_cast<int32_t>(alignof(uint64_t)))));
        std::fill_n(elig, wordCount, ~uint64_t{ 0 });
        const int32_t storeRuleCount = out.storeBlock->joinRules.rules.size();
        const int32_t remBits = storeRuleCount & 63;
        if (remBits != 0) {
            elig[wordCount - 1] = (uint64_t{ 1 } << remBits) - 1;
        }
        if (!out.anyPureRow && (!parameters.join_reflexivity || blockEqId == 0)) {
            for (int32_t w = 0; w < wordCount; ++w) {
                elig[w] &= ~storeIdx.requiresPureWord(w);
            }
        }
        const int32_t rowCount = storeIdx.bitsetRowCount();
        for (int32_t k = 0; k < rowCount; ++k) {
            const int64_t key = storeIdx.bitsetRowKey(k);
            const NameId storePred = OwnJoinRuleIndex::unpackBitsetPred(key);
            const int32_t neg = OwnJoinRuleIndex::unpackBitsetNeg(key);
            const int32_t arity = OwnJoinRuleIndex::unpackBitsetArity(key);
            const NameId blockPred = body.nameMap.lookup(out.storeBlock->nameMap.decodeView(storePred));
            const bool present = (blockPred != 0)
                && (out.predSlices.find(blockPred, neg, arity) != nullptr
                    || (parameters.join_reflexivity && neg == 0 && arity == 2 && blockPred == blockEqId));
            if (!present) {
                for (int32_t w = 0; w < wordCount; ++w) {
                    elig[w] &= ~storeIdx.bitsetWordAt(k, w);
                }
            }
        }
        out.storeEligiblePresent = elig;
        out.storeEligibleWordCount = wordCount;
    }
    for (int32_t ci = 1; ci <= body.lbMemory.usedAsPremiseCorePairs.count(); ++ci) {
        const int64_t packed = body.lbMemory.usedAsPremiseCorePairs.keyAt(ci);
        const NameId coreId = static_cast<NameId>(static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32));
        const int32_t polarity = static_cast<int32_t>(packed);
        assert(coreId > 0 && coreId < predMarkCount && "JoinFiring::prepareBlock: used core id out of range");
        predMarks[coreId] = static_cast<uint8_t>(
            predMarks[coreId] | (polarity != 0 ? uint8_t{ 0x08 } : uint8_t{ 0x04 }));
    }
    out.rowPredMarks = predMarks;
    out.rowPredMarkCount = predMarkCount;
    out.ownPresentBloom = ownPresentBloom;
    out.storeRowPredMarks = storePredMarks;
    out.storeRowPredMarkCount = storePredMarkCount;
    out.storePresentBloom = storePresentBloom;
}

/// @brief Synchronize structural postings, static metadata, unit-rule candidates, and
///        optional exact premise-triple bitsets on @p index from @p store under exclusive
///        block ownership.
///
/// @details
/// Calls `index.sync(store)`, refreshes `gatedEntry` and `isBracketRule` on
/// existing head rules when `GatedOrCopyRegistry::count()` or `BracketLemmaRegistry::count()`
/// changed (including shrinks in test fixtures), populates `JoinRuleStaticMeta` and
/// `index.unitCandidateRules()` for every newly appended record of @p store without
/// copying blobs into the derived index, and updates exact per-`(pred, neg, arity)`
/// rule bitsets via `index.syncBitsets(store)` when @p buildBitsets is true.
/// Must be called under exclusive block ownership (`WorkerOwned` claim in `Prover::performElemPhase1`)
/// or at the single-threaded pre-sweep seam (`TheoremStore::syncJoinRuleIndexes`).
///
/// @param index        Derived `OwnJoinRuleIndex` to synchronize.
/// @param store        Source `JoinRuleStore`.
/// @param names        `NameMap` of @p store's owning block.
/// @param ruleIn       `ValueInterner` of @p store's data ids.
/// @param buildBitsets True to build/refresh exact `(pred, neg, arity)` rule bitsets.
/// @return Nothing.
void JoinFiring::syncRuleIndexMeta(OwnJoinRuleIndex& index, const JoinRuleStore& store,
                                   const NameMap& names, const ValueInterner& ruleIn,
                                   bool buildBitsets) {
    index.sync(store);
    const int32_t ruleCount = store.rules.size();
    const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
    const BracketLemmaRegistry& bracketRegistry = BracketLemmaRegistry::instance();
    const int32_t curGated = gatedRegistry.count();
    const int32_t curBracket = bracketRegistry.count();
    if (index.metaCount() == ruleCount && index.indexedGatedCount() == curGated
        && index.indexedBracketCount() == curBracket
        && (!buildBitsets || index.hasBitsetsFor(store))) {
        return;
    }

    const bool gatedHasCopies = curGated > 0;
    const bool gatedChanged = (index.indexedGatedCount() != curGated);
    const bool bracketChanged = (index.indexedBracketCount() != curBracket);
    const bool gatedShrank = curGated < index.indexedGatedCount();
    const bool bracketShrank = curBracket < index.indexedBracketCount();
    if (index.metaCount() > 0 && (gatedChanged || bracketChanged)) {
        for (int32_t ri = 0; ri < index.metaCount(); ++ri) {
            const JoinRuleStaticMeta& cur = index.metaAt(ri);
            if (cur.isHeadRule == 0) continue;
            const bool needGated = gatedChanged
                && (gatedShrank || (gatedHasCopies && cur.gatedEntry < 0) || (!gatedHasCopies && cur.gatedEntry >= 0));
            const bool needBracket = bracketChanged
                && (bracketShrank || (curBracket > 0 && cur.isBracketRule == 0) || (curBracket == 0 && cur.isBracketRule != 0));
            if (!needGated && !needBracket) continue;
            JoinRuleStaticMeta updated = cur;
            bool dirty = false;
            const StrSpan origRuleText = ruleIn.decodeView(cur.originalImplicationId);
            if (needGated) {
                const int32_t g = gatedHasCopies ? gatedRegistry.find(origRuleText) : -1;
                if (g != updated.gatedEntry) { updated.gatedEntry = g; dirty = true; }
            }
            if (needBracket) {
                const uint8_t b = (curBracket > 0 && bracketRegistry.find(origRuleText) >= 0) ? 1 : 0;
                if (b != updated.isBracketRule) { updated.isBracketRule = b; dirty = true; }
            }
            if (dirty) index.setMetaAt(ri, updated);
        }
    }

    const NameId eqId = names.lookup(StrSpan("=", 1));
    const NameId inId = names.lookup(StrSpan("in", 2));

    for (int32_t ri = index.metaCount(); ri < ruleCount; ++ri) {
        const JoinRuleRecord rec = store.rules[ri];
        char stackBuf[4096];
        const char* blobPtr = stackBuf;
        ScratchArena* tmpArena = nullptr;
        ArenaOffset tmpMark{};
        if (rec.dataLength <= static_cast<int32_t>(sizeof(stackBuf))) {
            store.copyData(rec, stackBuf);
        } else {
            const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            tmpArena = &genScratchArenas().forSlot(slot);
            tmpMark = tmpArena->cursor();
            char* bigBuf = JoinFiring::allocScratchArray<char>(*tmpArena, rec.dataLength);
            store.copyData(rec, bigBuf);
            blobPtr = bigBuf;
        }
        const LmvBlobView lmv(blobPtr, rec.dataLength);
        assert(lmv.validityId() == rec.validityId
            && "JoinFiring::syncRuleIndexMeta: record scope disagrees with LMV scope");
        const JoinRuleLmvFlags flags = classifyJoinRuleLmv(lmv);

        JoinRuleStaticMeta meta{};
        meta.originalImplicationId = lmv.originalImplicationId();
        meta.valueId = lmv.valueId();
        meta.lmvValidityId = lmv.validityId();
        const RuleJustification j = lmv.justification();
        const bool ordis2 = lmv.ordis2Demand();
        const bool marker = !ordis2 && lmv.isMarker();
        meta.isHeadRule = flags.isHeadRule ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.isDemandRule = ordis2 ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.isMarkerRule = marker ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.isGoalNearMiss = (ordis2 && j == RuleJustification::goalDemand) ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.isGoalBacktrack = flags.isGoalBacktrack ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.requiresPure = flags.requiresPure ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.gatedEntry = -1;
        meta.isBracketRule = 0;
        meta.headParsed = 0;
        meta.disintegrationAllowed = lmv.disintegrationAllowed() ? uint8_t{ 1 } : uint8_t{ 0 };
        meta.allowOrDisintegration = (lmv.productOfDisintegration() && !lmv.subsetExclusion()) ? uint8_t{ 1 } : uint8_t{ 0 };
        uint64_t rLvMask = 0;
        uint8_t rLvOver = 0;
        const int32_t lvc = lmv.levelCount();
        assert(lvc >= 0 && "JoinFiring::syncRuleIndexMeta: negative LMV level count");
        for (int32_t li = 0; li < lvc; ++li) {
            const int lv = lmv.levelAt(li);
            assert(lv >= 0 && "JoinFiring::syncRuleIndexMeta: rule level set carries the non-derived tier");
            if (lv < 64) rLvMask |= (uint64_t{ 1 } << lv);
            else { rLvOver = 1; break; }
        }
        meta.ruleLevelMaskLo = rLvOver != 0 ? uint32_t{ 0 } : static_cast<uint32_t>(rLvMask & 0xFFFFFFFFULL);
        meta.ruleLevelMaskHi = rLvOver != 0 ? uint32_t{ 0 } : static_cast<uint32_t>(rLvMask >> 32);
        meta.ruleLevelOverflow = rLvOver;
        if (ordis2 || marker) {
            assert(meta.valueId > 0
                && "JoinFiring::syncRuleIndexMeta: every demand or marker rule carries a positive valueId");
            uint64_t usedMask = 0;
            bool usedOk = collectTemplateUsedVars(ruleIn.decodeView(meta.valueId),
                                                  rec.variableCount, usedMask);
            if (marker && usedOk) {
                const int32_t kn = lmv.keyIdCount();
                for (int32_t k = 0; k < kn && usedOk; ++k) {
                    const int32_t kid = lmv.keyIdAt(k);
                    assert(kid > 0
                        && "JoinFiring::syncRuleIndexMeta: every marker keyId is positive");
                    usedOk = collectTemplateUsedVars(ruleIn.decodeView(kid),
                                                     rec.variableCount, usedMask);
                }
            }
            meta.usedVarMaskValid = usedOk ? uint8_t{ 1 } : uint8_t{ 0 };
            meta.usedVarMaskLo = usedOk ? static_cast<uint32_t>(usedMask & 0xFFFFFFFFULL) : uint32_t{ 0 };
            meta.usedVarMaskHi = usedOk ? static_cast<uint32_t>(usedMask >> 32) : uint32_t{ 0 };
        }
        if (flags.isHeadRule || ordis2) {
            assert(meta.valueId > 0
                && "JoinFiring::syncRuleIndexMeta: every head or demand rule carries a positive valueId");
            if (flags.isHeadRule) {
                assert(meta.originalImplicationId > 0
                    && "JoinFiring::syncRuleIndexMeta: every head rule carries a positive originalImplicationId");
                if (gatedHasCopies || curBracket > 0) {
                    const StrSpan origRuleText = ruleIn.decodeView(meta.originalImplicationId);
                    if (gatedHasCopies) meta.gatedEntry = gatedRegistry.find(origRuleText);
                    if (curBracket > 0 && bracketRegistry.find(origRuleText) >= 0) meta.isBracketRule = 1;
                }
            }
            meta.headParsed = classifyHeadAtom(ruleIn.decodeView(meta.valueId), names,
                                               rec.variableCount, meta.headAtom);
        }
        if (tmpArena != nullptr) tmpArena->popTo(tmpMark);
        index.appendMeta(meta);

        const bool isStaticUnitCand = [&]() -> bool {
            if (rec.validityId != NameMap::MAIN_ID || meta.isHeadRule == 0 || meta.headParsed == 0) {
                return false;
            }
            if (meta.headParsed == 1) {
                if (meta.headAtom.negation != 0) return false;
                if (eqId != 0 && meta.headAtom.nameId == eqId) return false;
                if (inId != 0 && meta.headAtom.nameId == inId && meta.headAtom.arity == 2) return false;
            } else {
                const StrSpan hv = ruleIn.decodeView(meta.valueId);
                if (hv.len == 0 || hv.ptr[0] == '!') return false;
            }
            int32_t informative = 0;
            for (int32_t p = 0; p < rec.premiseCount; ++p) {
                const JoinAtom& atom = store.atoms[rec.firstAtom + p];
                if (atom.negation != 0) return false;
                const bool frameShape = (atom.arity == 2
                    && ((inId != 0 && atom.nameId == inId) || (eqId != 0 && atom.nameId == eqId)))
                    || startsWithSpan(names.decodeView(atom.nameId), "Anchor", 6);
                if (frameShape) continue;
                if (++informative > 1) return false;
            }
            return true;
        }();
        if (isStaticUnitCand) index.appendUnitCandidate(ri);
    }
    index.setMetaCounts(ruleCount, curGated, curBracket);
    if (buildBitsets && !index.hasBitsetsFor(store)) {
        index.syncBitsets(store);
    }
}

/// @brief Eagerly sort any unbuilt further row orders before helpers read @p prepared.
/// @details Ensures every `JoinRowOrder::built` flag is `true` before concurrent workers start.
/// @param prepared Prepared block snapshot to finalize in place.
/// @return Nothing.
void JoinFiring::prebuildOrders(JoinPreparedBlock& prepared) {
    if (prepared.ordersPrebuilt) return;
    const int32_t scopeCount = (!prepared.scopeTable.overflow && prepared.scopeTable.scopeCount > 1
        && prepared.scopeTable.scopeCount <= 64) ? prepared.scopeTable.scopeCount : 0;
    for (int32_t o = 0; o < prepared.rows.orderCount; ++o) {
        JoinRowOrder& order = prepared.rows.orders[o];
        if (!order.built) {
            RT_SCOPE_HERE("JOIN_SORT_ORDER");
            buildJoinRowOrder(prepared.rows.rows, prepared.rows.count, order.position, order.index,
                              &prepared.predSlices, order.argSlots, order.argMask,
                              prepared.rowNonIfIdx, scopeCount);
            order.built = true;
        }
    }
    prepared.ordersPrebuilt = true;
}

/// @brief Fire a block's rules using a prepared snapshot onto @p sealedPages.
/// @details Allocates per-worker citation cache and visited-rule bitsets on @p coreId's
/// scratch arena, executes the four join batches chunk by chunk, and pops scratch at exit.
/// @param body              Read-only logic block.
/// @param prepared          Prebuilt row/order/seed snapshot.
/// @param coreId            Worker's scratch slot.
/// @param sealedPages       Output `SealedPageSet` for emitted `FiringRecord`s.
/// @param doomLine          Shared atomic minimum `(chunk, ordinal)` termination line.
/// @param chunkClaims       Shared atomic next-chunk counter, or `nullptr` for whole-block.
/// @param ordinal           Part ordinal among workers on this block.
/// @param onChunkAdvance    Optional owner hook fired after advancing past chunk 0.
/// @param onChunkAdvanceCtx Opaque pointer passed to @p onChunkAdvance.
/// @return Number of binding rows tried by this part.
int64_t JoinFiring::firePreparedBlock(const Memory& body, const JoinPreparedBlock& prepared,
                                      unsigned coreId, SealedPageSet& sealedPages,
                                      std::atomic<int64_t>& doomLine,
                                      std::atomic<int64_t>* chunkClaims, int32_t ordinal,
                                      void (*onChunkAdvance)(void*), void* onChunkAdvanceCtx) {
    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();
    const JoinBlockRows& rows = prepared.rows;

    BlockJoin join{ body, evaluator, coreId, sealedPages, doomLine, genArena, rows,
                    JoinRowTable{}, SealedRecordCursor<FiringRecord>(sealedPages) };
    JoinSingleWorkspace singleWs;
    join.singleWs = &singleWs;
    join.table.rows = rows.rows;
    join.table.rowCount = rows.count;
    join.table.orders = rows.orders;
    join.table.orderCount = rows.orderCount;
    join.table.orderSkipRange = kJoinOrderSkipRange;
    join.table.predSlices = &prepared.predSlices;
    join.table.arg0Index = &prepared.arg0Index;
    join.table.rowNonIfIdx = prepared.rowNonIfIdx;
    join.table.scopeCount = (!prepared.scopeTable.overflow && prepared.scopeTable.scopeCount > 1
        && prepared.scopeTable.scopeCount <= 64) ? prepared.scopeTable.scopeCount : 0;
    join.premises.citations = &join.citations;
    join.premises.skipKnownHead = parameters.join_skip_known_heads;
    join.premises.dropKnownHead = parameters.join_drop_known_heads;
    join.chunkClaims = chunkClaims;
    join.wholeBlock = chunkClaims == nullptr;
    join.ordinal = ordinal;
    join.onChunkAdvance = onChunkAdvance;
    join.onChunkAdvanceCtx = onChunkAdvanceCtx;
    assert((chunkClaims != nullptr || ordinal == 0)
        && "JoinFiring::firePreparedBlock: a block fired as one part is part 0");
    join.requestGates = &requestGates;
    join.requestLimits = parameters.join_request_limits;
    join.distinctBinding = parameters.join_distinct_binding;
    join.rowPredMarks = prepared.rowPredMarks;
    join.rowPredMarkCount = prepared.rowPredMarkCount;
    join.unitGate = rows.unitRows;
    join.ownPresentBloom = prepared.ownPresentBloom;
    join.storeRowPredMarks = prepared.storeRowPredMarks;
    join.storeRowPredMarkCount = prepared.storeRowPredMarkCount;
    join.storePresentBloom = prepared.storePresentBloom;
    join.storeEligiblePresent = prepared.storeEligiblePresent;
    join.storeEligibleWordCount = prepared.storeEligibleWordCount;
    join.rowMeta = prepared.rowMeta;
    join.scopeTable = &prepared.scopeTable;
    join.exactRowIndex = prepared.exactRowIndex;
    join.maxLenHypoKey = parameters.maxLenHypoKey;
    join.maxSec = parameters.maxNumberSecondaryVariables;
    join.maxSecOrint = parameters.maxNumberSecondaryVariablesOrint;
    join.compressorMode = parameters.compressor_mode;
    join.incubatorMode = parameters.incubator_mode;
    join.banDisintegration = parameters.ban_disintegration;
    join.isAnchorBlock = evaluator.isAnchorBlock(body);
    join.anyPureRow = prepared.anyPureRow;
    join.anyRowArgHasEmbeddedU = prepared.anyRowArgHasEmbeddedU;
    join.argHasU = prepared.argHasU;
    join.argHasUCount = prepared.argHasUCount;
    assert(!(parameters.join_distinct_binding && parameters.join_reflexivity)
        && "JoinFiring::firePreparedBlock: distinct binding reads x = x from its rows, never by reflexivity");
    if (!parameters.compressor_mode && rows.count > 0) {
        const int32_t fastCap = (rows.count >= 64) ? 2048 : ((rows.count >= 16) ? 512 : 128);
        join.fastCacheSlots = reinterpret_cast<FastHeadCacheSlot*>(genArena.resolve(genArena.alloc(
            fastCap * static_cast<int32_t>(sizeof(FastHeadCacheSlot)),
            static_cast<int32_t>(alignof(FastHeadCacheSlot)))));
        std::memset(join.fastCacheSlots, 0, static_cast<std::size_t>(fastCap) * sizeof(FastHeadCacheSlot));
        join.fastCacheMask = fastCap - 1;
        const int32_t ruleDedupCap = (rows.count >= 64) ? 256 : 64;
        join.ruleDedupSlots = reinterpret_cast<RuleBindingDedupSlot*>(genArena.resolve(genArena.alloc(
            ruleDedupCap * static_cast<int32_t>(sizeof(RuleBindingDedupSlot)),
            static_cast<int32_t>(alignof(RuleBindingDedupSlot)))));
        std::memset(join.ruleDedupSlots, 0,
            static_cast<std::size_t>(ruleDedupCap) * sizeof(RuleBindingDedupSlot));
        join.ruleDedupMask = ruleDedupCap - 1;
        join.ruleDedupEpoch = 0;
    }
    if (join.premises.dropKnownHead && !parameters.compressor_mode && rows.count > 0) {
        join.mainKnownDropSafe = JoinFiring::allocZeroedScratchArray<uint8_t>(genArena, rows.count);
    }
    if (prepared.storeBlock != nullptr && prepared.storeBlock->nameMap.nameCount() > 0) {
        join.storeToBlock = JoinFiring::allocStoreToBlockCache(
            prepared.storeBlock->nameMap, genArena, join.storeToBlockCount);
    }
    if (rows.count > 0) {
        static_assert(std::is_trivially_destructible_v<SealedExpressionWithValidity>);
        assert(rows.count <= INT32_MAX / static_cast<int32_t>(sizeof(SealedExpressionWithValidity)));
        join.citations.rows = JoinFiring::allocScratchArray<SealedExpressionWithValidity>(genArena, rows.count);
        std::uninitialized_value_construct_n(join.citations.rows, rows.count);
    }
    join.table.reflexiveNameId = parameters.join_reflexivity ? body.nameMap.lookup(StrSpan("=", 1)) : 0;

    const Memory* const storeBlock = prepared.storeBlock;
    const StoreSide& windowSide = prepared.windowSide;
    const StoreSide& cumulativeSide = prepared.cumulativeSide;
    const auto visitedRules = [&](const JoinRuleStore& store) -> uint8_t* {
        const int32_t size = store.rules.size();
        if (size == 0) return nullptr;
        return JoinFiring::allocZeroedScratchArray<uint8_t>(genArena, size);
    };
    uint8_t* const localVisits = visitedRules(body.joinRules);
    uint8_t* const sharedVisits = storeBlock == nullptr ? nullptr : visitedRules(storeBlock->joinRules);

    const auto joinOwnPool = [&](int32_t pool, const JoinSeeds& seeds,
                                 const uint8_t* marks, int32_t markCount) {
        if (body.joinRules.rules.size() == 0) return;
        assert(marks != nullptr && "JoinFiring::firePreparedBlock: own seed marks required");
        RT_SCOPE_HERE("JOIN_OWN_RULES");
        join.rulesRead = 0;
        joinPool(join, body.joinRules, pool, nullptr, body.ruleInterner, nullptr, &seeds,
                 localVisits, marks, markCount, &body.lbMemory.ownJoinRuleIndex);
        RT_NOTE_ITERATIONS_HERE(join.rulesRead);
    };
    const auto joinStoreSide = [&](const StoreSide& side, const JoinSeeds& seeds,
                                   const uint8_t* marks, int32_t markCount) {
        if (!side.active() || side.shadow) return;
        assert(storeBlock != nullptr && side.cumulative->joinRules == &storeBlock->joinRules
            && (side.pool == JoinRuleStore::kPoolAll || side.pool == JoinRuleStore::kPoolMailed)
            && "JoinFiring: a store side reads a pool of the stream's store block");
        if (storeBlock->joinRules.rules.size() == 0) return;
        assert((marks != nullptr || prepared.storeEligiblePresent != nullptr)
            && "JoinFiring::firePreparedBlock: store seed marks or bitsets required");
        RT_SCOPE_HERE("JOIN_STORE_RULES");
        join.rulesRead = 0;
        joinPool(join, storeBlock->joinRules, side.pool, &storeBlock->nameMap,
                 storeBlock->ruleInterner, &side, &seeds, sharedVisits, marks, markCount,
                 &storeBlock->lbMemory.ownJoinRuleIndex);
        RT_NOTE_ITERATIONS_HERE(join.rulesRead);
    };

    {
        std::optional<JoinChunkDedup> chunkDedup;
        if (!parameters.compressor_mode) {
            chunkDedup.emplace(&genArena);
            join.premises.chunkDedup = &*chunkDedup;
        }
        if (prepared.localSeed.count > 0) {
            joinOwnPool(JoinRuleStore::kPoolMailed, prepared.localSeed,
                        prepared.ownLocalMarks, prepared.ownLocalMarkCount);
            if (!join.stopped) {
                RT_SCOPE_HERE("JOIN_STORE_WINDOW");
                joinStoreSide(windowSide, prepared.localSeed,
                              prepared.storeWindowMarks, prepared.storeWindowMarkCount);
            }
        }
        if (!join.stopped && prepared.freshSeed.count > 0) {
            joinOwnPool(JoinRuleStore::kPoolAll, prepared.freshSeed,
                        prepared.ownFreshMarks, prepared.ownFreshMarkCount);
            if (!join.stopped) {
                RT_SCOPE_HERE("JOIN_STORE_CUM");
                joinStoreSide(cumulativeSide, prepared.freshSeed,
                              prepared.storeCumMarks, prepared.storeCumMarkCount);
            }
        }
        if (!join.stopped && prepared.mailSeed.count > 0) {
            joinOwnPool(JoinRuleStore::kPoolLocal, prepared.mailSeed,
                        prepared.ownMailMarks, prepared.ownMailMarkCount);
        }
        if (!join.stopped) {
            RT_SCOPE_HERE("JOIN_NEW_LOCAL_RULES");
            join.rulesRead = 0;
            joinPool(join, body.joinRules, JoinRuleStore::kPoolNewLocal, nullptr, body.ruleInterner,
                     nullptr, nullptr, localVisits, nullptr, 0, &body.lbMemory.ownJoinRuleIndex);
            RT_NOTE_ITERATIONS_HERE(join.rulesRead);
        }
        join.premises.chunkDedup = nullptr;
    }
    genArena.popTo(mark);
    return join.work;
}

/// @brief Fire one block's rules on its rows for one burst.
///
/// @details
/// Builds the rows, prepares their further sort orders (`prepareOrders`;
/// each is sorted when a premise first reads it) and builds the three seed
/// tables (local rows; new local and mail rows; mail rows). Then runs the
/// four join batches (`kPoolMailed` + store window; `kPoolAll` + store
/// cumulative; `kPoolLocal`; `kPoolNewLocal`) via `prepareBlock` and
/// `firePreparedBlock`. A deactivating head ends the join (`BlockJoin::complete`).
///
/// @param body        The block (read-only, phase 2).
/// @param coreId      The worker's scratch slot.
/// @param sealedPages The task's page set.
/// @param doomLine    The block's doom line (`kNoDoomLine` at entry), packed
///                    from the deactivating chunk and @p ordinal.
/// @param chunkClaims The block's next free chunk, shared by its parts;
///                    nullptr for a block fired as one part.
/// @param ordinal     This part's place among the block's parts.
/// @return The rows this part's join tried.
int64_t JoinFiring::fireBlock(const Memory& body, unsigned coreId, SealedPageSet& sealedPages,
                              std::atomic<int64_t>& doomLine,
                              std::atomic<int64_t>* chunkClaims, int32_t ordinal) {
    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();
    JoinPreparedBlock prepared;
    prepareBlock(body, genArena, prepared);
    const int64_t work = firePreparedBlock(body, prepared, coreId, sealedPages,
                                           doomLine, chunkClaims, ordinal);
    genArena.popTo(mark);
    return work;
}

} // namespace gl
