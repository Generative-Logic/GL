/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "../parameters.hpp"
#include "str_ops.hpp"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>

namespace gl {

/// @brief Strip a leading `u_` prefix from an argument token when present.
/// @details Checks whether @p text begins with `"u_"` and returns the trailing slice when so, leaving unprefixed tokens intact.
/// @param text Argument token span, possibly `u_`-prefixed.
/// @return Tail slice after `u_`, or @p text unchanged.
/// @invariant Pure lexical read; allocates and mints nothing.
inline StrSpan stripUPrefixSpan(StrSpan text) noexcept {
    return startsWithSpan(text, "u_", 2) ? StrSpan(text.ptr + 2, text.len - 2) : text;
}

/// @brief Return whether @p text is a non-empty decimal digit sequence.
/// @details Rejects empty spans and verifies every byte satisfies `isDecimalDigitByte`.
/// @param text Token span to inspect.
/// @return True iff `text.len > 0` and every byte is an ASCII decimal digit.
/// @invariant Pure lexical read; allocates and mints nothing.
inline bool isDecimalSpan(StrSpan text) noexcept {
    if (text.len <= 0) return false;
    for (int32_t i = 0; i < text.len; ++i)
        if (!isDecimalDigitByte(text.ptr[i])) return false;
    return true;
}

/// @brief Return whether @p target equals any element of @p list[0..count).
/// @details Walks @p list sequentially comparing spans with `equalSpans`.
/// @param list   Candidate span array (nullable only when `count == 0`).
/// @param count  Element count in @p list (non-negative, asserted).
/// @param target Span to search for by exact byte equality.
/// @return True iff some entry compares equal to @p target under `equalSpans`.
/// @invariant Pure read; allocates and mints nothing.
inline bool spanListContains(const StrSpan* list, int32_t count, StrSpan target) {
    assert(count >= 0 && (count == 0 || list != nullptr));
    for (int32_t i = 0; i < count; ++i)
        if (equalSpans(list[i], target)) return true;
    return false;
}

/// @brief Return whether any replacement pair in @p pairs[0..pairN) has @p key.
/// @details Scans @p pairs sequentially checking `pairs[i].key` against @p key via `equalSpans`.
/// @param pairs Replacement array (nullable only when `pairN == 0`).
/// @param pairN Number of replacement pairs (non-negative, asserted).
/// @param key   Candidate key span.
/// @return True iff some entry's `key` equals @p key under `equalSpans`.
/// @invariant Pure read; allocates and mints nothing.
inline bool replacementPairsContainKey(const StrReplacement* pairs, int32_t pairN, StrSpan key) {
    assert(pairN >= 0 && (pairN == 0 || pairs != nullptr));
    for (int32_t i = 0; i < pairN; ++i)
        if (equalSpans(pairs[i].key, key)) return true;
    return false;
}

/// @brief Insert @p value into sorted-unique array @p out[0..count), asserting capacity on growth.
/// @details Finds the insertion slot in ascending `compareSpans` order, returns immediately on duplicates, checks capacity, shifts trailing entries right by one, and stores @p value.
/// @param out      Caller array of at least @p capacity spans.
/// @param count    Current element count; incremented on insertion.
/// @param capacity Maximum capacity allowed for @p out.
/// @param value    Candidate span to insert.
/// @param capMsg   Assertion message if insertion exceeds @p capacity.
/// @return Nothing.
/// @invariant Preserves ascending `compareSpans` order and duplicate freedom; allocates nothing.
inline void insertSortedUniqueSpan(StrSpan* out, int32_t& count, int32_t capacity,
        StrSpan value, const char* capMsg) {
    int32_t pos = 0;
    while (pos < count) {
        const int c = compareSpans(out[pos], value);
        if (c == 0) return;
        if (c > 0) break;
        ++pos;
    }
    assert(count < capacity && capMsg);
    (void)capMsg;
    for (int32_t j = count; j > pos; --j) out[j] = out[j - 1];
    out[pos] = value;
    ++count;
}

/// @brief Return whether @p value appears in the sorted `compareSpans` run @p sorted[0..count).
/// @details Executes `std::binary_search` over `[sorted, sorted + count)` under `compareSpans` ordering.
/// @param sorted Sorted `StrSpan` array.
/// @param count  Element count in @p sorted.
/// @param value  Target span to test.
/// @return True iff @p value compares equal to some entry in @p sorted.
/// @invariant Pure read; allocates and mints nothing.
inline bool sortedSpansContain(const StrSpan* sorted, int32_t count, StrSpan value) {
    return std::binary_search(sorted, sorted + count, value,
        [](const StrSpan& x, const StrSpan& y) { return compareSpans(x, y) < 0; });
}

/// @brief Sort @p arr[0..count) under `compareSpans` and deduplicate adjacent equals in place.
/// @details Returns immediately when `count <= 1`, otherwise sorts under `compareSpans` and compacts consecutive duplicates using `equalSpans`.
/// @param arr   Span array to sort and deduplicate (nullable only when `count == 0`).
/// @param count Input element count (non-negative, asserted).
/// @return Number of distinct sorted spans kept at the front of @p arr.
/// @invariant Zero heap allocation; preserves byte-lexicographic `compareSpans` order.
inline int32_t sortUniqueSpans(StrSpan* arr, int32_t count) {
    assert(count >= 0 && (count == 0 || arr != nullptr));
    if (count <= 1) return count;
    std::sort(arr, arr + count, [](const StrSpan& a, const StrSpan& b) {
        return compareSpans(a, b) < 0;
    });
    return static_cast<int32_t>(std::unique(arr, arr + count, [](const StrSpan& a, const StrSpan& b) {
        return equalSpans(a, b);
    }) - arr);
}

/// @brief Concatenate @p parts[0..count) into a single-allocation `ScratchString` on @p arena.
/// @details Sums byte lengths first, returns an empty `ScratchString` when total length is zero so zero-byte scratch allocation is avoided, otherwise allocates once and copies non-empty slices sequentially.
/// @param arena Scratch arena receiving the concatenated buffer.
/// @param parts Pointer to input `StrSpan` slices to concatenate in order.
/// @param count Number of elements in @p parts.
/// @return Wrapped `ScratchString` backed by @p arena (empty when total byte length is zero).
/// @invariant Zero heap; mints nothing; asserts exact byte write count.
inline ScratchString concatScratch(ScratchArena& arena, const StrSpan* parts, int32_t count) {
    assert(count >= 0 && (count == 0 || parts != nullptr));
    int32_t len = 0;
    for (int32_t i = 0; i < count; ++i) len += parts[i].len;
    if (len == 0) return ScratchString();
    char* bytes = arena.allocBytes(len);
    int32_t at = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (parts[i].len == 0) continue;
        std::memcpy(bytes + at, parts[i].ptr, static_cast<std::size_t>(parts[i].len));
        at += parts[i].len;
    }
    assert(at == len && "concatScratch: concatenated parts fill buffer exactly");
    return ScratchString::wrap(arena, bytes, len);
}

/// @brief Concatenate initializer-list @p parts into a single-allocation `ScratchString` on @p arena.
/// @details Forwards `(parts.begin(), parts.size())` directly to the pointer-plus-count overload.
/// @param arena Scratch arena receiving the concatenated buffer.
/// @param parts Sequence of input `StrSpan` slices to concatenate in order.
/// @return Wrapped `ScratchString` backed by @p arena (empty when total byte length is zero).
/// @invariant Zero heap; mints nothing; asserts exact byte write count.
inline ScratchString concatScratch(ScratchArena& arena, std::initializer_list<StrSpan> parts) {
    return concatScratch(arena, parts.begin(), static_cast<int32_t>(parts.size()));
}

/// @brief Prepend `"u_"` onto @p text in a single-allocation `ScratchString` on @p arena.
/// @details Delegates two-part concatenation to `concatScratch`.
/// @param arena Scratch arena receiving the prefixed buffer.
/// @param text  Base argument token span.
/// @return Prefixed `ScratchString` backed by @p arena.
/// @invariant Zero heap; mints nothing.
inline ScratchString uPrefixScratch(ScratchArena& arena, StrSpan text) {
    return concatScratch(arena, { StrSpan("u_", 2), text });
}

/// @brief Build a scratch atom or expression from @p prefix, comma-joined arguments, and @p suffix.
/// @details Computes exact output length in one pass, allocates once on @p arena, copies prefix,
///          arguments with commas and optional per-argument @p argPrefixes, and suffix, and asserts exact fill length.
/// @param arena       String-tier scratch arena receiving the built expression.
/// @param prefix      Leading text including predicate and opening `'['`.
/// @param arguments   Argument spans.
/// @param argN        Number of elements in @p arguments.
/// @param suffix      Trailing text appended after the final argument (for example `"]"` or `",4])"`).
/// @param argPrefixes Optional per-argument prefix array of length @p argN, or null.
/// @return Wrapped `ScratchString` allocated on @p arena.
/// @invariant Zero heap; mints nothing; asserts exact length agreement.
inline ScratchString buildAtomWithArgsScratch(ScratchArena& arena, StrSpan prefix,
        const StrSpan* arguments, int32_t argN, StrSpan suffix, const StrSpan* argPrefixes = nullptr) {
    assert(argN >= 0 && (argN == 0 || arguments != nullptr));
    int32_t len = prefix.len + suffix.len + (argN > 1 ? argN - 1 : 0);
    for (int32_t i = 0; i < argN; ++i) {
        if (argPrefixes != nullptr) len += argPrefixes[i].len;
        len += arguments[i].len;
    }
    if (len == 0) return ScratchString();
    char* buf = arena.allocBytes(len);
    int32_t at = 0;
    const auto put = [&](const char* p, int32_t n) {
        if (n > 0) {
            std::memcpy(buf + at, p, static_cast<size_t>(n));
            at += n;
        }
    };
    put(prefix.ptr, prefix.len);
    for (int32_t i = 0; i < argN; ++i) {
        if (i > 0) buf[at++] = ',';
        if (argPrefixes != nullptr) put(argPrefixes[i].ptr, argPrefixes[i].len);
        put(arguments[i].ptr, arguments[i].len);
    }
    put(suffix.ptr, suffix.len);
    assert(at == len && "buildAtomWithArgsScratch: length pass and fill pass disagree");
    return ScratchString::wrap(arena, buf, len);
}

/// @brief Allocate an aligned scratch array of @p count elements of type `T` on @p arena.
/// @details Allocates at least one slot when @p count is zero so callers always receive a valid
///          resolved base pointer without invoking the heap allocator; optionally zero-initializes
///          the allocated bytes when @p zero is true.
/// @tparam T Trivially copyable element type stored in the scratch array.
/// @param arena Scratch arena providing backing storage.
/// @param count Requested element count (non-negative, asserted; minimum one slot allocated).
/// @param zero  True to zero-fill the allocated slots via `std::memset`.
/// @return Aligned pointer resolved inside @p arena.
/// @invariant Zero heap allocations; lifetime bounded by caller's `ScratchScope` or `popTo`.
template <typename T>
inline T* allocScratchArray(ScratchArena& arena, int32_t count, bool zero = false) {
    static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 16,
        "allocScratchArray: element type must be trivially copyable with alignment <= 16");
    assert(count >= 0 && "allocScratchArray: expected non-negative count");
    const int32_t slots = count > 0 ? count : 1;
    assert(slots <= (std::numeric_limits<int32_t>::max)() / static_cast<int32_t>(sizeof(T))
        && "allocScratchArray: byte count overflows int32");
    const int32_t bytes = slots * static_cast<int32_t>(sizeof(T));
    T* ptr = static_cast<T*>(static_cast<void*>(arena.resolve(
        arena.alloc(bytes, static_cast<int32_t>(alignof(T))))));
    if (zero) std::memset(ptr, 0, static_cast<std::size_t>(bytes));
    return ptr;
}

/// @brief Replace every token-boundary occurrence of @p argument in @p expression with `"marker"` on @p arena.
/// @details Builds a single-entry `StrReplacement` mapping @p argument to `"marker"` and delegates to `replaceKeysScratch`, allocating only inside @p arena.
/// @param arena      String-tier scratch arena receiving the marked expression bytes.
/// @param expression Complete expression or key element span.
/// @param argument   Token to replace with `"marker"`.
/// @return Wrapped `ScratchString` allocated on @p arena with @p argument replaced by `"marker"`.
/// @invariant Zero heap; mints nothing.
/// @see replaceKeysScratch, exprHasExactArg.
inline ScratchString markArgScratch(ScratchArena& arena, StrSpan expression, StrSpan argument) {
    const StrReplacement pair[1] = { { argument, StrSpan("marker", 6) } };
    return replaceKeysScratch(arena, expression, pair, 1);
}

/// @brief Return whether @p expression has a flat top-level argument exactly equal to @p argument.
/// @details Extracts the top-level argument list via `getArgsSpans` and checks exact span membership via `spanListContains` without stripping `u_` prefixes.
/// @param expression Complete expression span to inspect.
/// @param argument   Exact argument token span to match without stripping prefixes.
/// @return True iff some top-level argument compares byte-identical to @p argument.
/// @invariant Pure lexical read; allocates and mints nothing.
/// @see namesArgument, spanListContains.
inline bool exprHasExactArg(StrSpan expression, StrSpan argument) {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY);
    return spanListContains(args, count, argument);
}

/// @brief Return whether @p expression is a demand text: one of its flat top-level arguments is a demand marker.
/// @details A demand marks the argument it asks for with `marker`; a two-marker demand writes `marker1` and
/// `marker2`. Such a text names no object at the marked place: it is a key under which statements are admitted,
/// never a statement. The argument list is read via `getArgsSpans`, on a positive or a negated expression alike,
/// and compared exactly, so a name that only contains the word (`marker_copy`) does not count.
/// @param expression Complete expression span to inspect.
/// @return True iff some top-level argument is `marker`, `marker1` or `marker2`.
/// @invariant Pure lexical read; allocates and mints nothing.
/// @see exprHasExactArg, markArgScratch.
inline bool exprHoldsMarker(StrSpan expression) {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY);
    for (int32_t a = 0; a < count; ++a) {
        if (equalSpans(args[a], StrSpan("marker", 6)) || equalSpans(args[a], StrSpan("marker1", 7))
            || equalSpans(args[a], StrSpan("marker2", 7)))
            return true;
    }
    return false;
}

/// @brief Semantic class of a permanent variable name.
/// @details The order is the canonical preference. Integration depth breaks
/// ties within Integration before the decoded lexical name is compared. A
/// test variable (`test_level_<level>_<serial>`) names the open output of an
/// induction hypothesis head inside the usefulness scope `is_useful` only;
/// it ranks last, so a class never chooses it over any other name.
enum class WitnessNameKind : uint8_t { Ordinary, Forced, Integration, Algebra, Test };

/// @brief Decoded fields of one permanent witness name.
/// @details Depth belongs only to Integration; generation belongs only to
/// Algebra. Forced and Test names carry location and identity without either
/// budget.
struct WitnessName {
    WitnessNameKind kind = WitnessNameKind::Ordinary;
    int depth = 0;
    int generation = 0;
    int level = 0;
    int serial = 0;
};

/// @brief Recognize a permanent witness starting at an expression offset.
///
/// @details The four spellings are disjoint. A lexical mismatch is a defined
/// non-witness result. Numeric overflow in a recognized field asserts because
/// producer counters and budgets must fit their integer representation. Pure
/// classification skips identity decoding; the complete digit runs still match.
/// @param text Stable input text.
/// @param start Candidate start, between zero and the input length inclusive.
/// @param result Receives the class and depth, plus identity fields when requested.
/// @param decodeIdentity Whether to decode generation, level and serial as integers.
/// @return Exclusive end of a match, or -1 for a lexical non-match.
/// @invariant No allocation, interner mutation or proof-history access.
inline int32_t matchWitnessNameAt(StrSpan text, int32_t start, WitnessName& result, bool decodeIdentity = true) {
    assert(start >= 0 && start <= text.len);
    int32_t at = start;
    WitnessName value;
    const auto literal = [&](const char* bytes, int32_t count) {
        if (count > text.len - at || std::memcmp(text.ptr + at, bytes, count) != 0)
            return false;
        at += count;
        return true;
    };
    StrSpan depthDigits, generationDigits, levelDigits, serialDigits;
    const auto digits = [&](StrSpan& run) {
        const int32_t begin = at;
        while (at < text.len && isDecimalDigitByte(text.ptr[at])) ++at;
        run = StrSpan(text.ptr + begin, at - begin);
        return at != begin;
    };
    if (literal("force_lev_", 10)) {
        value.kind = WitnessNameKind::Forced;
    } else if (literal("test_level_", 11)) {
        value.kind = WitnessNameKind::Test;
    } else if (literal("int_", 4)) {
        value.kind = WitnessNameKind::Integration;
        if (!digits(depthDigits) || !literal("_lev_", 5)) return -1;
    } else if (literal("it_", 3)) {
        value.kind = WitnessNameKind::Algebra;
        if (!digits(generationDigits) || !literal("_lev_", 5)) return -1;
    } else return -1;
    if (!digits(levelDigits) || !literal("_", 1) || !digits(serialDigits)) return -1;
    const auto number = [&](StrSpan run, int& target) {
        const bool fits = parseDigitRunToInt(run.ptr, run.len, target);
        assert(fits && "witness numeric field exceeds int representation");
    };
    if (value.kind == WitnessNameKind::Integration) number(depthDigits, value.depth);
    if (decodeIdentity) {
        if (value.kind == WitnessNameKind::Algebra) number(generationDigits, value.generation);
        number(levelDigits, value.level);
        number(serialDigits, value.serial);
    }
    result = value;
    return at;
}

/// @brief Classify a complete bare name and expose its witness fields.
///
/// @details Ordinary names and malformed witness-like strings remain ordinary.
/// Expression occurrence scanning is a separate operation; this door requires
/// a whole-name match and never strips prefixes from the caller's name.
/// @param name Complete bare variable name.
/// @param decodeIdentity Whether to decode identity fields; false leaves them zero.
/// @return Its witness fields, with Ordinary for a whole-name non-match.
/// @see matchWitnessNameAt, forEachWitnessName.
inline WitnessName classifyWitnessName(StrSpan name, bool decodeIdentity = true) {
    WitnessName result;
    if (matchWitnessNameAt(name, 0, result, decodeIdentity) != name.len) return WitnessName{};
    return result;
}

/// @brief Visit witness-name occurrences in source text without allocating.
///
/// @details The scan is left-to-right and non-overlapping. Prefixes such as
/// u_ remain outside the returned span, matching the existing occurrence-scan
/// convention used for scoped expressions and substitution products.
/// @param text Source expression or scope payload.
/// @param sink Synchronous consumer of the matched span and decoded fields.
/// @param decodeIdentity Whether callbacks need integer identity fields; depth is always decoded.
/// @return Void.
/// @invariant No view escapes the caller-owned text lifetime.
template<class Sink>
inline void forEachWitnessName(StrSpan text, Sink&& sink, bool decodeIdentity = true) {
    for (int32_t at = 0; at < text.len;) {
        WitnessName value;
        const int32_t end = matchWitnessNameAt(text, at, value, decodeIdentity);
        if (end < 0) { ++at; continue; }
        sink(StrSpan(text.ptr + at, end - at), value);
        at = end;
    }
}

/// @brief The iteration and the level a statement row stores for one
///        argument name.
///
/// @details
/// The two fields `IntEncodedExpr::argIteration` and
/// `IntEncodedExpr::argLevPlus1` of one argument, as
/// `argumentIterationOf` derives them from the argument's name. An iteration
/// above -1 marks an ordinary witness (`it_<iteration>_lev_<level>_<serial>`);
/// every other name has iteration -1 and level field 0.
///
/// @see argumentIterationOf.
struct ArgumentIteration {
    int iteration;
    int levelPlus1;
};

/// @brief Derive the iteration and the level field of one bare argument
///        name, exactly as the statement encoder stores them.
///
/// @details
/// The one parser of the encoder's argument fields: the span encoder
/// (`encodeExpression` over a statement text) calls it for every argument
/// after stripping a `u_` prefix, and the request gate
/// (`HashRequestGenerator::foldExprIntoRequestGates`) calls it on a class
/// representative to decide whether that representative is an ordinary
/// witness. A name that starts with `it_`, is at least seven bytes long, holds
/// `_lev_` after the `it_` and a further `_` after that, yields the leading
/// decimal value between `it_` and `_lev_` as the iteration and one more than
/// the leading decimal value between `_lev_` and the next `_` as the level
/// field. A decimal value is read from an optional sign and the digits that
/// follow it up to the first byte that is no digit; an empty run reads 0. Any
/// other name yields iteration -1 and level field 0 — a defined result, not a
/// failure. The range checks against the row's 16-bit fields stay with the
/// encoder.
///
/// @param name Complete bare argument name (without a `u_` prefix).
/// @return The iteration and the level field of @p name.
/// @invariant Pure lexical read; allocates and mints nothing.
/// @see encodeExpression, HashRequestGenerator::secondaryValueOf.
inline ArgumentIteration argumentIterationOf(StrSpan name) noexcept {
    const auto leadingValue = [](std::string_view digits) -> int {
        if (digits.empty()) return 0;
        std::size_t at = 0;
        bool negative = false;
        if (digits[0] == '-') {
            negative = true;
            at = 1;
        } else if (digits[0] == '+') {
            at = 1;
        }
        int value = 0;
        for (; at < digits.size(); ++at) {
            const char c = digits[at];
            if (c < '0' || c > '9') break;
            value = value * 10 + (c - '0');
        }
        return negative ? -value : value;
    };
    ArgumentIteration result{ -1, 0 };
    const std::string_view v(name.ptr, static_cast<std::size_t>(name.len));
    if (v.size() >= 7 && v[0] == 'i' && v[1] == 't' && v[2] == '_') {
        const std::size_t p = v.find("_lev_", 3);
        if (p != std::string_view::npos) {
            const std::size_t p2 = v.find('_', p + 5);
            if (p2 != std::string_view::npos) {
                result.iteration = leadingValue(v.substr(3, p - 3));
                result.levelPlus1 = leadingValue(v.substr(p + 5, p2 - (p + 5))) + 1;
            }
        }
    }
    return result;
}

/// @brief Assign one integration depth to an outer disintegration expansion,
///        counting the inner witnesses of a compound operator's integration
///        one level lower.
///
/// @details
/// Integration names alone contribute: no such name assigns zero; otherwise
/// the result is one plus their maximum depth. Structural nesting within the
/// expansion does not increment this assignment.
///
/// The witnesses of one compound operator's integration share one depth: one
/// plus the deepest integration name among the root's inputs
/// (D-886). An inner witness (the product t of
/// `mac[+,*,p,d,w,e]`, e = p + t) took that depth when it was named, so an
/// expansion whose source holds it counts it at its depth minus one: the sum
/// that names e gets t's depth again, not one more. @p isCompoundInternal
/// tells an inner witness by its name (the block records them at the route-3
/// commit, `AdmissionMemory::recordCompoundInternalWitness`); an inner
/// witness at depth zero then contributes nothing.
///
/// @param source             Original outer expression, including its
///                           concrete arguments.
/// @param isCompoundInternal Predicate on an integration name's text: true
///                           for an inner witness of a compound operator's
///                           integration.
/// @return Nonnegative depth to give every ordinary integration witness.
/// @invariant Pure read of @p source; the predicate is called once per
///            integration name. Overflow asserts before incrementing the
///            maximum.
/// @see AdmissionMemory::recordCompoundInternalWitness,
///      DisintegrationProcessor::disintegrateExpr2.
template<class IsCompoundInternal>
inline int assignedIntegrationDepth(StrSpan source, IsCompoundInternal&& isCompoundInternal) {
    int maximum = -1;
    forEachWitnessName(source, [&](StrSpan name, const WitnessName& value) {
        if (value.kind != WitnessNameKind::Integration) return;
        const int depth = isCompoundInternal(name) ? value.depth - 1 : value.depth;
        if (depth > maximum) maximum = depth;
    }, false);
    assert(maximum < INT_MAX && "integration depth increment overflows");
    return maximum + 1;
}

/// @brief Assign one integration depth to an outer disintegration expansion.
///
/// @details Integration names alone contribute: no such name assigns zero;
/// otherwise the result is one plus their maximum depth. Structural nesting
/// within the expansion does not increment this assignment. No name counts as
/// an inner witness of a compound operator's integration.
/// @param source Original outer expression, including its concrete arguments.
/// @return Nonnegative depth to give every ordinary integration witness.
/// @invariant Overflow asserts before incrementing the maximum.
inline int assignedIntegrationDepth(StrSpan source) {
    return assignedIntegrationDepth(source, [](StrSpan) { return false; });
}

/// @brief Test whether one argument token is a number, with a given name in
///        `rec`'s role.
///
/// @details The decimals and @p recRole are numbers, nothing else: a weak step
/// block's own integrations pass `rec`; a copy bound to the second premise of
/// a twin conjecture integrates that premise at `rec2`, the name of the twin
/// partner's predecessor, which takes `rec`'s role there, so it passes `rec2`,
/// and `rec` is then not a number (D-589). A preparation
/// `u_` prefix is stripped before the token is classified.
/// @param argument One complete argument token, possibly `u_`-prefixed.
/// @param recRole  The name in `rec`'s role (nonempty, no `u_` prefix).
/// @return True when the token is a decimal or @p recRole.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see isNumberArgument, hasOnlyNumberFreeArguments.
inline bool isNumberArgument(StrSpan argument, StrSpan recRole) {
    argument = stripUPrefixSpan(argument);
    assert(argument.len > 0 && "isNumberArgument: empty argument");
    assert(recRole.len > 0 && !startsWithSpan(recRole, "u_", 2)
        && "isNumberArgument: a bare name in rec's role");
    return equalSpans(argument, recRole) || isDecimalSpan(argument);
}

/// @brief Test whether one argument token is a number.
///
/// @details A number is a nonempty decimal token, the induction variable
/// `rec` or `rec2`: an original variable of the statement being proved, an
/// anchor slot included. `rec2` names the twin partner's predecessor in a twin
/// weak step block as `rec` names the induction variable's, through the
/// variable copy `(=[q,rec2])`, and has `rec`'s standing here
/// (D-581). Every other spelling is not a number:
/// the three witness classes (`int_`, `it_`, `force_lev_`), anchor-slot
/// copies such as `x2`, variable copies such as `2_copy`, replacement names
/// and the like. A preparation `u_` prefix is stripped before the token is
/// classified, as in the algebra-input gate of `disintegrateExpr2`, so `u_9`
/// is a number and `u_int_0_lev_1_2` is not.
///
/// It is the per-argument test of @ref hasOnlyNumberArguments (I-285, the
/// hidden-argument witnesses of I-292 and the subproof gate of I-293) and the
/// operator-parameter test of the standalone operator-input admission
/// `AdmissionPolicy::isAllowedAsOperatorInput`
/// (D-471).
/// @param argument One complete argument token, possibly `u_`-prefixed.
/// @return True when the token is a number.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see hasOnlyNumberArguments, AdmissionPolicy::isAllowedAsOperatorInput.
inline bool isNumberArgument(StrSpan argument) {
    return equalSpans(stripUPrefixSpan(argument), StrSpan("rec2", 4))
        || isNumberArgument(argument, StrSpan("rec", 3));
}

/// @brief Test whether every argument of an original expression is a number.
///
/// @details Each argument is classified by @ref isNumberArgument. The
/// arguments are the flat top-level list that `getArgsSpans` reads, so a
/// leading negation is transparent and an expression without arguments
/// passes. An induction admission serves a disintegration only when the
/// expression being disintegrated passes this test (I-285); it is the
/// stricter sibling of the integration depth read by
/// `assignedIntegrationDepth`.
/// @param expression Complete flat expression text.
/// @return True when every argument is a number.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see isNumberArgument, assignedIntegrationDepth, getArgsSpans.
inline bool hasOnlyNumberArguments(StrSpan expression) {
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t i = 0; i < count; ++i)
        if (!isNumberArgument(arguments[i])) return false;
    return true;
}

/// @brief Test whether every free argument of an expression is a number,
///        with a given name in `rec`'s role.
///
/// @details As @ref hasOnlyNumberFreeArguments, each free argument classified
/// by @ref isNumberArgument with @p recRole in `rec`'s role: the gate of a
/// copy bound to the second twin premise reads `rec2`, the name of the twin
/// partner's predecessor, as its `rec` (D-589).
/// @param expression Complete expression text.
/// @param recRole    The name in `rec`'s role (nonempty, no `u_` prefix).
/// @return True when every free argument is a decimal or @p recRole.
/// @invariant Pure lexical read; no allocation, interner or proof-state
///            access; at most 64 bound variables (asserted).
/// @see isNumberArgument, hasOnlyNumberFreeArguments.
inline bool hasOnlyNumberFreeArguments(StrSpan expression, StrSpan recRole) {
    constexpr int32_t kMaxBound = 64;
    StrSpan bound[kMaxBound];
    int32_t boundN = 0;
    // Calls sink(token) for every token of the argument list opening at
    // `open`, and returns the index of its closing bracket.
    const auto forEachToken = [&](int32_t open, auto sink) {
        int32_t close = open + 1;
        while (close < expression.len && expression.ptr[close] != ']') ++close;
        int32_t start = open + 1;
        for (int32_t p = open + 1; p <= close; ++p) {
            if (p != close && expression.ptr[p] != ',') continue;
            if (p > start) sink(StrSpan(expression.ptr + start, p - start));
            start = p + 1;
        }
        return close;
    };
    const auto isBinder = [&](int32_t open) { return open > 0 && expression.ptr[open - 1] == '>'; };
    for (int32_t i = 0; i < expression.len; ++i) {
        if (expression.ptr[i] != '[' || !isBinder(i)) continue;
        i = forEachToken(i, [&](StrSpan token) {
            assert(boundN < kMaxBound && "hasOnlyNumberFreeArguments: too many bound variables");
            bound[boundN++] = token;
        });
    }
    bool numbers = true;
    for (int32_t i = 0; i < expression.len && numbers; ++i) {
        if (expression.ptr[i] != '[' || isBinder(i)) continue;
        i = forEachToken(i, [&](StrSpan token) {
            for (int32_t b = 0; b < boundN; ++b)
                if (equalSpans(bound[b], token)) return;
            if (!isNumberArgument(token, recRole)) numbers = false;
        });
    }
    return numbers;
}

/// @brief Test whether every free argument of an expression is a number.
///
/// @details The free arguments are the tokens of every argument list
/// `[...]` of the expression except the binder lists (`>[...]`, the bound
/// variables of an implication or existence), with the tokens a binder of
/// the expression binds left out. Each is classified by the role form of
/// @ref isNumberArgument with `rec` in `rec`'s role (a decimal or `rec`, a
/// `u_` prefix stripped; `rec2` is no number for this gate, which belongs to
/// the copies integrating at `rec`). A flat expression `(name[args])` without
/// `rec2` has no binder, so the test equals @ref hasOnlyNumberArguments there;
/// an existence in binder form
/// `!(>[x](...)!(...))` is judged by the names its body takes from outside.
/// A premise-bound integration copy starts its int scope only from an
/// arriving expression that passes (D-578).
/// @param expression Complete expression text.
/// @return True when every free argument is a number.
/// @invariant Pure lexical read; no allocation, interner or proof-state
///            access; at most 64 bound variables (asserted).
/// @see isNumberArgument, hasOnlyNumberArguments.
inline bool hasOnlyNumberFreeArguments(StrSpan expression) {
    return hasOnlyNumberFreeArguments(expression, StrSpan("rec", 3));
}

/// @brief Test whether an original may serve the strong step block's
///        induction demand (D-502).
///
/// @details Every flat top-level argument, a preparation `u_` prefix
/// stripped, must be a decimal token whose value is not one of @p refused.
/// `rec`, the witness classes, anchor copies and every other spelling fail,
/// and so does a refused digit. A strong step block refuses the lemma's
/// element-valued numbers that fill no input slot of a non-anchor premise or
/// of the head (`ProofGridBuilder::inductionParameterDigits`), so only the
/// lemma's input values and its sets and operators pass. The stricter
/// sibling of @ref hasOnlyNumberArguments, which serves the recursion-owned
/// admission values (I-285).
/// @param expression Complete flat expression text.
/// @param refused Refused digit values (null when @p refusedCount is zero).
/// @param refusedCount Number of @p refused.
/// @return True when every argument passes.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see hasOnlyNumberArguments, parseDigitRunToInt.
inline bool hasOnlyInductionDigits(StrSpan expression, const int32_t* refused, int32_t refusedCount) {
    assert(refusedCount >= 0 && (refusedCount == 0 || refused != nullptr)
        && "hasOnlyInductionDigits: a refused list without storage");
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t i = 0; i < count; ++i) {
        const StrSpan argument = stripUPrefixSpan(arguments[i]);
        assert(argument.len > 0 && "hasOnlyInductionDigits: empty argument");
        int value = 0;
        if (!parseDigitRunToInt(argument.ptr, argument.len, value)) return false;
        for (int32_t r = 0; r < refusedCount; ++r)
            if (refused[r] == value) return false;
    }
    return true;
}

/// @brief The bit that stands for one member of a forbidden set.
///
/// @details A forbidden set of an integration instruction copy bound to one
/// premise holds decimal variables or logic-block levels
/// (D-579). It is a 64-bit mask in which
/// member v is bit v. The members are small: the variables of a conjecture
/// and the levels of its logic-block chain. A member outside [0, 64) cannot
/// be represented and asserts.
/// @param member The member.
/// @return The mask with only bit @p member set.
/// @invariant Pure; no allocation.
/// @see forbiddenSetHas, premiseForbiddenSets.
inline uint64_t forbiddenSetBit(int member) {
    assert(member >= 0 && member < 64 && "forbiddenSetBit: member outside [0, 64)");
    return uint64_t{1} << member;
}

/// @brief Test whether a value is a member of a forbidden set.
///
/// @details The set is a 64-bit mask built by @ref forbiddenSetBit, so only
/// values in [0, 64) can be members; any other value is not a member
/// (D-579).
/// @param set The mask.
/// @param value The value.
/// @return True when bit @p value of @p set is set.
/// @invariant Pure; no allocation.
/// @see forbiddenSetBit, argumentsHitForbiddenSets.
inline bool forbiddenSetHas(uint64_t set, int value) {
    return value >= 0 && value < 64 && ((set >> value) & 1u) != 0;
}

/// @brief Compute the two forbidden sets of the instruction copy bound to one
///        premise of an identical-goal group.
///
/// @details @p premises are the original premises whose hypothesis premises
/// prepare the group's identical integration goals, @p levels the levels of
/// their logic blocks. The copy bound to premise @p assigned forbids every
/// decimal variable of another premise that does not occur in premise
/// @p assigned, and the level of every other premise
/// (D-579). The premises are the keys of
/// ancestor logic blocks of an induction step block, so every top-level
/// argument is a decimal variable (asserted), and their levels are pairwise
/// distinct (asserted).
/// @param premises The group's original premises.
/// @param levels Their logic-block levels.
/// @param count Number of premises, at least two.
/// @param assigned Index of the premise the copy is bound to.
/// @param variablesOut Receives the forbidden variables as a mask.
/// @param levelsOut Receives the forbidden levels as a mask.
/// @return Void.
/// @invariant Pure; no allocation.
/// @see forbiddenSetBit, argumentsHitForbiddenSets.
inline void premiseForbiddenSets(const StrSpan* premises, const int32_t* levels, int32_t count,
                                 int32_t assigned, uint64_t& variablesOut, uint64_t& levelsOut) {
    assert(count >= 2 && assigned >= 0 && assigned < count
        && "premiseForbiddenSets: a group of at least two premises and one of them assigned");
    const auto variablesOf = [](StrSpan premise) {
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(premise, arguments, ExecutionParameters::MAX_ARITY);
        uint64_t set = 0;
        for (int32_t a = 0; a < n; ++a) {
            int value = 0;
            const bool decimal = parseDigitRunToInt(arguments[a].ptr, arguments[a].len, value);
            assert(decimal && "premiseForbiddenSets: a premise argument is not a decimal variable");
            set |= forbiddenSetBit(value);
        }
        return set;
    };
    const uint64_t own = variablesOf(premises[assigned]);
    uint64_t others = 0;
    uint64_t otherLevels = 0;
    for (int32_t p = 0; p < count; ++p) {
        if (p == assigned) continue;
        assert(levels[p] != levels[assigned] && "premiseForbiddenSets: two premises share a block level");
        others |= variablesOf(premises[p]);
        otherLevels |= forbiddenSetBit(levels[p]);
    }
    variablesOut = others & ~own;
    levelsOut = otherLevels;
}

/// @brief The decimal variables and the forced-witness levels an
///        expression's signature names, as masks.
///
/// @details The arguments are the flat top-level list that `getArgsSpans`
/// reads (the expression's signature), a preparation `u_` prefix stripped as
/// in @ref hasOnlyInductionDigits. A decimal argument v sets bit v of
/// @p variablesOut; a `force_lev_<L>_<n>` witness sets bit L of
/// @p levelsOut; every other spelling (`rec`, integration and algebra
/// witnesses, anchor copies) sets nothing. A value of 64 or more sets
/// nothing either: no forbidden set can hold it (@ref forbiddenSetBit), so
/// the masks answer every forbidden-set intersection exactly
/// (D-579).
/// @param expression Complete flat expression text (an existence or a statement).
/// @param variablesOut Receives the decimal variables as a mask.
/// @param levelsOut Receives the forced-witness levels as a mask.
/// @return Void.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see argumentsHitForbiddenSets, classifyWitnessName.
inline void signatureTokenSets(StrSpan expression, uint64_t& variablesOut, uint64_t& levelsOut) {
    variablesOut = 0;
    levelsOut = 0;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t i = 0; i < count; ++i) {
        const StrSpan argument = stripUPrefixSpan(arguments[i]);
        assert(argument.len > 0 && "signatureTokenSets: empty argument");
        int value = 0;
        if (parseDigitRunToInt(argument.ptr, argument.len, value)) {
            if (value < 64) variablesOut |= uint64_t{1} << value;
            continue;
        }
        const WitnessName name = classifyWitnessName(argument);
        if (name.kind == WitnessNameKind::Forced && name.level < 64) levelsOut |= uint64_t{1} << name.level;
    }
}

/// @brief Test whether an arriving expression names a forbidden variable or
///        a forced witness of a forbidden level.
///
/// @details The expression's signature tokens (@ref signatureTokenSets) are
/// intersected with the two sets: a decimal argument hits when its value is
/// in @p variables, a `force_lev_<L>_<n>` witness when L is in @p levels.
/// An integration instruction copy bound to one premise refuses an arriving
/// expression that hits its sets (D-579);
/// empty sets never refuse.
/// @param expression Complete flat expression text (an existence or a statement).
/// @param variables Forbidden decimal variables as a mask.
/// @param levels Forbidden logic-block levels of forced witnesses as a mask.
/// @return True when one argument hits a set.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see signatureTokenSets, premiseForbiddenSets.
inline bool argumentsHitForbiddenSets(StrSpan expression, uint64_t variables, uint64_t levels) {
    if (variables == 0 && levels == 0) return false;
    uint64_t named = 0;
    uint64_t namedLevels = 0;
    signatureTokenSets(expression, named, namedLevels);
    return (named & variables) != 0 || (namedLevels & levels) != 0;
}

/// @brief Test whether two arguments of an expression are spelled alike.
///
/// @details The arguments are the flat top-level list that `getArgsSpans`
/// reads, so a leading negation is transparent; a preparation `u_` prefix is
/// stripped before two arguments are compared, as in
/// @ref hasOnlyInductionDigits. An induction admission refuses an original
/// that repeats an argument, a set and an operator included: the original
/// names one object twice, as `(preorder[1,4,10,10])` does
/// (D-530).
/// @param expression Complete flat expression text.
/// @return True when two arguments are equal.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see hasOnlyNumberArguments, hasOnlyInductionDigits.
inline bool hasRepeatedArgument(StrSpan expression) {
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t i = 0; i < count; ++i) {
        arguments[i] = stripUPrefixSpan(arguments[i]);
        for (int32_t j = 0; j < i; ++j)
            if (equalSpans(arguments[i], arguments[j])) return true;
    }
    return false;
}

/// @brief Test whether an expression names a given argument.
///
/// @details The arguments are the flat top-level list that `getArgsSpans`
/// reads, so a leading negation is transparent; a preparation `u_` prefix is
/// stripped before an argument is compared, as in @ref hasRepeatedArgument.
/// The comparison is by whole argument, never by substring: the witness
/// `__gl_temporary_witness_0_1` is not named by an expression holding
/// `__gl_temporary_witness_0_12`. A witness constituent that names no witness
/// is a shot head of the existence's disintegration package (I-333); it is
/// published with the witness but is never an admission route or a park key
/// (D-793).
/// @param expression Complete flat expression text.
/// @param name Bare argument name (no `u_` prefix).
/// @return True when some argument equals @p name.
/// @invariant Pure lexical read; no allocation, interner or proof-state access.
/// @see hasRepeatedArgument.
inline bool namesArgument(StrSpan expression, StrSpan name) {
    assert(!startsWithSpan(name, "u_", 2) && "namesArgument: the name is bare");
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t i = 0; i < count; ++i) {
        const StrSpan argument = stripUPrefixSpan(arguments[i]);
        if (equalSpans(argument, name)) return true;
    }
    return false;
}

/// @brief Compare bare names by the prover's canonical preference.
///
/// @details Ordinary names precede forced witnesses, then integration witnesses
/// by numeric depth, then algebraic witnesses, then test variables. Decoded
/// lexical order resolves every remaining tie, independently of interner
/// identifiers.
/// @param left First complete bare name.
/// @param right Second complete bare name.
/// @return Negative, zero or positive according to canonical preference.
/// @see classifyWitnessName, compareRepresentativeNames.
inline int compareWitnessNames(StrSpan left, StrSpan right) {
    const WitnessName a = classifyWitnessName(left, false);
    const WitnessName b = classifyWitnessName(right, false);
    if (a.kind != b.kind) return a.kind < b.kind ? -1 : 1;
    if (a.kind == WitnessNameKind::Integration && a.depth != b.depth)
        return a.depth < b.depth ? -1 : 1;
    return compareSpans(left, right);
}

/// @brief Test whether a bare name is one of the batch anchor's own
///        variables.
///
/// @details
/// Every theorem of a batch names its anchor's slots with the numbers 1 to
/// the anchor's arity, in order, and every block under the anchor keeps
/// those names (the anchor block's key is `(Anchor<ID>[1,...,arity])`). A
/// name made of decimal digits whose value lies in that range is therefore
/// one of the anchor's own variables: a structure constant such as the 0 or
/// the 1 of the natural numbers (D-774). Any other
/// name, a theorem variable such as 9 included, is not.
///
/// @param name        Complete bare name.
/// @param anchorArity The batch anchor's arity (`AnchorInfo::arity`),
///                    positive.
/// @return True when @p name is a number from 1 to @p anchorArity.
/// @invariant Pure lexical read; no allocation, interner or proof-state
///            access. @p anchorArity is positive (asserted).
/// @see compareRepresentativeNames.
inline bool isAnchorVariableName(StrSpan name, int32_t anchorArity) {
    assert(anchorArity > 0 && "isAnchorVariableName: an anchor has at least one slot");
    int value = 0;
    return name.len <= 9 && parseDigitRunToInt(name.ptr, name.len, value) && value >= 1 && value <= anchorArity;
}

/// @brief Compare two class members for the class representative: the
///        anchor's own variables first, then the canonical preference of
///        @ref compareWitnessNames.
///
/// @details
/// A class that holds one of the anchor's variables (a structure constant,
/// @ref isAnchorVariableName) is represented by it, so canonical forms keep
/// the structure's 0 and 1 where definitions and rules name them, instead of
/// a theorem variable that happens to sort first ("10" before "2"). Two
/// anchor variables compare numerically, an anchor variable precedes every
/// other name, and all other pairs keep @ref compareWitnessNames
/// (D-774).
///
/// @param left        First complete bare name.
/// @param right       Second complete bare name.
/// @param anchorArity The batch anchor's arity (`AnchorInfo::arity`),
///                    positive.
/// @return Negative, zero or positive according to the preference.
/// @invariant Pure lexical read; a strict weak order for a fixed
///            @p anchorArity.
/// @see Canonicalizer::chooseCanonical, Canonicalizer::chooseCanonicalId.
inline int compareRepresentativeNames(StrSpan left, StrSpan right, int32_t anchorArity) {
    const bool leftAnchor = isAnchorVariableName(left, anchorArity);
    const bool rightAnchor = isAnchorVariableName(right, anchorArity);
    if (leftAnchor != rightAnchor) return leftAnchor ? -1 : 1;
    if (leftAnchor && left.len != right.len) return left.len < right.len ? -1 : 1;
    return compareWitnessNames(left, right);
}


/// @brief Test whether a bare name belongs to either disintegration witness class.
/// @details Forced and ordinary integration names share construction mechanics
/// while retaining separate mail and budget policies.
/// @param name Complete bare name.
/// @return True for Forced or Integration, false for the other classes.
inline bool isDisintegrationWitnessShape(StrSpan name) {
    const auto kind = classifyWitnessName(name, false).kind;
    return kind == WitnessNameKind::Forced || kind == WitnessNameKind::Integration;
}

/// @brief Decode location and identity of either disintegration witness class.
/// @details A whole-name match is required. Algebraic and ordinary names are
/// defined non-matches; recognized numeric overflow asserts in the parser.
/// @param name Complete bare name.
/// @param level Receives the owning block level on a match.
/// @param serial Receives the permanent identity on a match.
/// @return Whether the name is a forced or ordinary integration witness.
inline bool matchDisintegrationWitnessId(StrSpan name, int& level, int& serial) {
    const auto value = classifyWitnessName(name);
    if (value.kind != WitnessNameKind::Forced && value.kind != WitnessNameKind::Integration)
        return false;
    level = value.level; serial = value.serial;
    return true;
}

/// @brief Visit occurrences of both disintegration witness classes.
/// @details This supplies the shared special-token cache without collapsing
/// the separate name kinds. Algebraic names use the independent existing run.
/// @param text Source text whose lifetime covers the synchronous calls.
/// @param sink Consumer of each byte offset and token length.
/// @return Void.
template<class Sink>
inline void scanDisintegrationWitnessOccurrences(StrSpan text, Sink&& sink) {
    forEachWitnessName(text, [&](StrSpan token, const WitnessName& value) {
        if (value.kind == WitnessNameKind::Forced || value.kind == WitnessNameKind::Integration)
            sink(static_cast<int32_t>(token.ptr - text.ptr), token.len);
    }, false);
}

/// @brief Test whether expression text contains any ordinary integration witness.
/// @details Forced and algebraic names remain separate classes. This predicate
/// guards circulating fact/rule publication, including direct setup deposits.
/// @param expression Complete expression text, with any argument prefixes.
/// @return True when at least one ordinary integration witness occurs.
/// @invariant Pure lexical read; no permission or proof-history state.
inline bool containsIntegrationWitness(StrSpan expression) {
    bool found = false;
    forEachWitnessName(expression, [&](StrSpan, const WitnessName& value) {
        if (value.kind == WitnessNameKind::Integration) found = true;
    }, false);
    return found;
}

} // namespace gl
