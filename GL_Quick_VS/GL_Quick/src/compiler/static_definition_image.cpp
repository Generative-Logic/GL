/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "static_definition_image.hpp"
#include "compiled_definition_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace gl {

namespace {

/// @brief Compute the smallest power-of-two capacity `>= @p minCap` (at least 16).
/// @details Asserts no signed 32-bit overflow while doubling.
/// @param minCap Minimum required slot count (`>= 0`).
/// @return Power-of-two capacity `>= max(16, minCap)`.
int32_t nextPow2Cap(int64_t minCap) {
    int32_t cap = 16;
    while (static_cast<int64_t>(cap) < minCap) {
        assert(cap <= (std::numeric_limits<int32_t>::max() >> 1)
            && "StaticDefinitionImage: hash table capacity overflow");
        cap <<= 1;
    }
    return cap;
}

/// @brief Compute initial growable top-level array capacity with headroom.
/// @details Returns `0` for empty arrays; otherwise reserves at least `minHeadroom`
///          or 25% slack beyond @p count so initial incremental inserts avoid
///          immediately reallocating large arrays.
/// @param count Current element count (`>= 0`).
/// @param minHeadroom Minimum spare slots (`> 0`).
/// @return Checked `int32_t` capacity `>= count`.
int32_t initialArrayCap(int32_t count, int32_t minHeadroom) {
    if (count == 0) return 0;
    const int64_t extra = std::max<int64_t>(minHeadroom, count / 4);
    const int64_t cap64 = static_cast<int64_t>(count) + extra;
    return static_cast<int32_t>(std::min<int64_t>(cap64, std::numeric_limits<int32_t>::max()));
}

/// @brief Allocate @p count uninitialized elements of trivially-copyable @p T
///        from @p arena with 32-bit byte-size overflow checking.
/// @details Avoids redundant zero-fill for buffers whose entire live span is
///          immediately overwritten.
/// @tparam T Trivially-copyable element type with `alignof(T) <= 16`.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param count Number of elements to allocate (`>= 0`).
/// @return Pointer to allocated array, or `nullptr` if `count == 0`.
template <typename T>
T* allocImageArrayRaw(LbArena& arena, int32_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
        "allocImageArrayRaw elements must be trivially copyable");
    static_assert(alignof(T) <= 16,
        "allocImageArrayRaw alignment must fit LbArena::alloc");
    assert(count >= 0 && "allocImageArrayRaw: negative count");
    if (count == 0) return nullptr;
    const int64_t bytes64 = static_cast<int64_t>(count) * static_cast<int64_t>(sizeof(T));
    assert(bytes64 <= std::numeric_limits<int32_t>::max()
        && "allocImageArrayRaw: allocation exceeds int32 bytes");
    const ArenaOffset off = arena.alloc(
        static_cast<int32_t>(bytes64), static_cast<int32_t>(alignof(T)));
    return reinterpret_cast<T*>(arena.resolve(off));
}

/// @brief Allocate @p count zero-initialized elements of trivially-copyable @p T
///        from @p arena with 32-bit byte-size overflow checking.
/// @details Asserts non-negative count and 32-bit byte bounds, allocates aligned
///          storage via `LbArena::alloc`, resolves once, and zeroes bytes via
///          `std::memset`. Returns `nullptr` when `count == 0`.
/// @tparam T Trivially-copyable element type with `alignof(T) <= 16`.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param count Number of elements to allocate (`>= 0`).
/// @return Pointer to zeroed array, or `nullptr` if `count == 0`.
template <typename T>
T* allocImageArray(LbArena& arena, int32_t count) {
    T* const ptr = allocImageArrayRaw<T>(arena, count);
    if (ptr != nullptr) {
        const int64_t bytes64 = static_cast<int64_t>(count) * static_cast<int64_t>(sizeof(T));
        std::memset(ptr, 0, static_cast<std::size_t>(bytes64));
    }
    return ptr;
}

/// @brief Ensure a growable raw arena array has capacity for @p required elements.
/// @details Doubles capacity (minimum 16) when @p required exceeds @p cap,
///          copies live prefix `[0, count)`, and accounts abandoned bytes in
///          @p deadBytes. Existing elements are preserved verbatim.
/// @tparam T Trivially-copyable element type with `alignof(T) <= 16`.
/// @param arena Backing arena bound to `staticMemory()`.
/// @param ptr Current array pointer (updated on growth).
/// @param count Live element count (`0 <= count <= cap`).
/// @param cap Current capacity (updated on growth).
/// @param required Minimum required capacity (`>= count`).
/// @param deadBytes Running superseded-byte counter incremented on growth.
/// @return Nothing.
template <typename T>
void ensureArrayCap(LbArena& arena, T*& ptr, int32_t count, int32_t& cap,
                    int32_t required, int64_t& deadBytes) {
    if (required <= cap) return;
    int64_t newCap64 = cap > 0 ? static_cast<int64_t>(cap) * 2 : 16;
    if (newCap64 < required) newCap64 = required;
    assert(newCap64 <= std::numeric_limits<int32_t>::max()
        && "StaticDefinitionImage: growable array capacity overflow");
    const int32_t newCap = static_cast<int32_t>(newCap64);
    T* const next = allocImageArrayRaw<T>(arena, newCap);
    if (count > 0) {
        std::memcpy(next, ptr, static_cast<std::size_t>(count) * sizeof(T));
    }
    if (cap > 0) {
        deadBytes += static_cast<int64_t>(cap) * static_cast<int64_t>(sizeof(T));
    }
    ptr = next;
    cap = newCap;
}

/// @brief Checked addition into an `int64_t` byte or element counter.
/// @details Asserts non-negative @p add and guards against `int32_t` overflow at
///          the allocation boundary.
/// @param total Running total to increment.
/// @param add Non-negative delta to add.
/// @return Nothing.
void addChecked(int64_t& total, std::size_t add) {
    assert(add <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max())
        && "StaticDefinitionImage::rebuild: single contribution exceeds int32");
    assert(total <= std::numeric_limits<int32_t>::max() - static_cast<int64_t>(add)
        && "StaticDefinitionImage::rebuild: aggregate size exceeds int32");
    total += static_cast<int64_t>(add);
}

/// @brief Accumulate sizing counts for one `LogicalEntity` into the pass-1 totals.
/// @details Counts every string byte and every sub-array element owned by @p le so
///          pass 2 writes sequentially without resizing or heap allocation.
/// @param le Source entity.
/// @param charBytes Running `charPool` byte counter.
/// @param strListCount Running `StrSpan` pool counter.
/// @param intListCount Running `int32_t` pool counter.
/// @param integrationCount Running `StaticIntegrationImpl` pool counter.
/// @param contraCount Running `StaticContraposition` pool counter.
/// @param strPairCount Running `StaticStrPair` pool counter.
/// @param shotCount Running `StaticDisintegrationShot` pool counter.
/// @return Nothing.
void measureLogicalEntity(const LogicalEntity& le,
                          int64_t& charBytes,
                          int64_t& strListCount,
                          int64_t& intListCount,
                          int64_t& integrationCount,
                          int64_t& contraCount,
                          int64_t& strPairCount,
                          int64_t& shotCount) {
    addChecked(charBytes, le.category.size());
    addChecked(charBytes, le.signature.size());
    addChecked(charBytes, le.definedSet.size());
    addChecked(strListCount, le.elements.size());
    for (const std::string& s : le.elements) addChecked(charBytes, s.size());
    addChecked(strListCount, le.implications.size());
    for (const std::string& s : le.implications) addChecked(charBytes, s.size());
    addChecked(integrationCount, le.integrationImplications.size());
    for (const IntegrationImplication& impl : le.integrationImplications) {
        addChecked(charBytes, impl.compact.size());
    }
    addChecked(contraCount, le.contrapositives.size());
    for (const ContrapositionTemplate& ct : le.contrapositives) {
        addChecked(strListCount, ct.sources.size());
        for (const std::string& s : ct.sources) addChecked(charBytes, s.size());
        addChecked(charBytes, ct.sourceRule.size());
        addChecked(charBytes, ct.reverseRule.size());
    }
    addChecked(strPairCount, le.conjunctionRefutations.size());
    for (const auto& p : le.conjunctionRefutations) {
        addChecked(charBytes, p.first.size());
        addChecked(charBytes, p.second.size());
    }
    addChecked(strListCount, le.supportingImplications.size());
    for (const std::string& s : le.supportingImplications) addChecked(charBytes, s.size());
    addChecked(strListCount, le.composedSupportingImplications.size());
    for (const std::string& s : le.composedSupportingImplications) addChecked(charBytes, s.size());
    addChecked(strListCount, le.shotBinders.size());
    for (const std::string& s : le.shotBinders) addChecked(charBytes, s.size());
    addChecked(strListCount, le.shotPlaceholders.size());
    for (const std::string& s : le.shotPlaceholders) addChecked(charBytes, s.size());
    addChecked(shotCount, le.shots.size());
    for (const DisintegrationShot& shot : le.shots) {
        addChecked(charBytes, shot.universal.size());
        addChecked(strListCount, shot.premises.size());
        for (const std::string& s : shot.premises) addChecked(charBytes, s.size());
        addChecked(charBytes, shot.head.size());
    }
    addChecked(intListCount, le.singleValuedSlots.size());
}

/// @brief Copy a byte view directly into @p arena and return its frozen `StrSpan`.
/// @details Used by incremental patching where payloads are allocated directly
///          from `arena_` without a global pre-sizing pass. Empty views return
///          `StrSpan()` without consuming bytes.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param s Source character view to copy.
/// @return Span pointing into @p arena storage.
StrSpan putStrViewDirect(LbArena& arena, std::string_view s) {
    if (s.empty()) return StrSpan();
    assert(s.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max())
        && "putStrViewDirect: string exceeds int32 length");
    const int32_t len = static_cast<int32_t>(s.size());
    char* const dst = allocImageArrayRaw<char>(arena, len);
    std::memcpy(dst, s.data(), s.size());
    return StrSpan(dst, len);
}

/// @brief Copy a `std::string` directly into @p arena.
/// @details Forwards to `putStrViewDirect`.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param s Source string to copy.
/// @return Span pointing into @p arena storage.
StrSpan putStrDirect(LbArena& arena, const std::string& s) {
    return putStrViewDirect(arena, std::string_view(s.data(), s.size()));
}

/// @brief Copy a vector of strings directly into @p arena.
/// @details Empty vectors return an empty `StaticSpan<StrSpan>`.
/// @param arena Destination arena bound to `staticMemory()`.
/// @param vec Source strings.
/// @return Frozen slice of `StrSpan`.
StaticSpan<StrSpan> putStrVecDirect(LbArena& arena, const std::vector<std::string>& vec) {
    if (vec.empty()) return StaticSpan<StrSpan>{ nullptr, 0 };
    assert(vec.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    const int32_t count = static_cast<int32_t>(vec.size());
    StrSpan* const dst = allocImageArrayRaw<StrSpan>(arena, count);
    for (int32_t i = 0; i < count; ++i) {
        dst[i] = putStrDirect(arena, vec[static_cast<std::size_t>(i)]);
    }
    return StaticSpan<StrSpan>{ dst, count };
}

/// @brief Copy a vector of `int` or `int32_t` values directly into @p arena.
/// @details Empty vectors return an empty `StaticSpan<int32_t>`.
/// @tparam IntT Source integer type (`int` or `int32_t`).
/// @param arena Destination arena bound to `staticMemory()`.
/// @param vec Source integers.
/// @return Frozen slice of `int32_t`.
template <typename IntT>
StaticSpan<int32_t> putIntVecDirect(LbArena& arena, const std::vector<IntT>& vec) {
    if (vec.empty()) return StaticSpan<int32_t>{ nullptr, 0 };
    assert(vec.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    const int32_t count = static_cast<int32_t>(vec.size());
    int32_t* const dst = allocImageArrayRaw<int32_t>(arena, count);
    for (int32_t i = 0; i < count; ++i) {
        dst[i] = static_cast<int32_t>(vec[static_cast<std::size_t>(i)]);
    }
    return StaticSpan<int32_t>{ dst, count };
}

/// @brief Cursor bundle for pass-2 linear emission into pre-sized arena arrays.
/// @details Every sub-array pointer advances monotonically within the exact capacity
///          measured by pass 1; assertions verify bounds and exhaustion.
struct ImageWriter {
    char* charPool = nullptr;
    int32_t charPos = 0;
    int32_t charCap = 0;

    StrSpan* strPool = nullptr;
    int32_t strPos = 0;
    int32_t strCap = 0;

    int32_t* intPool = nullptr;
    int32_t intPos = 0;
    int32_t intCap = 0;

    StaticDefSetEntry* defSetPool = nullptr;
    int32_t defSetPos = 0;
    int32_t defSetCap = 0;

    StaticIntegrationImpl* integrationPool = nullptr;
    int32_t integrationPos = 0;
    int32_t integrationCap = 0;

    StaticContraposition* contraPool = nullptr;
    int32_t contraPos = 0;
    int32_t contraCap = 0;

    StaticStrPair* strPairPool = nullptr;
    int32_t strPairPos = 0;
    int32_t strPairCap = 0;

    StaticDisintegrationShot* shotPool = nullptr;
    int32_t shotPos = 0;
    int32_t shotCap = 0;

    StaticCompiledOrLeaf* orLeafPool = nullptr;
    int32_t orLeafPos = 0;
    int32_t orLeafCap = 0;

    StaticIntPair* intPairPool = nullptr;
    int32_t intPairPos = 0;
    int32_t intPairCap = 0;

    /// @brief Copy a byte view into `charPool` and return its frozen `StrSpan`.
    /// @details Empty views return `StrSpan()` without consuming bytes.
    /// @param s Source character view to copy.
    /// @return Span pointing into `charPool`.
    StrSpan putStrView(std::string_view s) {
        if (s.empty()) return StrSpan();
        const int32_t len = static_cast<int32_t>(s.size());
        assert(charPos <= charCap - len && "ImageWriter::putStrView: charPool overflow");
        char* const dst = charPool + charPos;
        std::memcpy(dst, s.data(), s.size());
        charPos += len;
        return StrSpan(dst, len);
    }

    /// @brief Copy a `std::string` into `charPool` and return its frozen `StrSpan`.
    /// @details Empty strings return `StrSpan()` without consuming bytes.
    /// @param s Source string to copy.
    /// @return Span pointing into `charPool`.
    StrSpan putStr(const std::string& s) {
        return putStrView(std::string_view(s.data(), s.size()));
    }

    /// @brief Copy a vector of strings into `strPool` and `charPool`.
    /// @details Empty vectors return an empty `StaticSpan<StrSpan>`.
    /// @param vec Source strings.
    /// @return Frozen slice of `StrSpan`.
    StaticSpan<StrSpan> putStrVec(const std::vector<std::string>& vec) {
        if (vec.empty()) return StaticSpan<StrSpan>{ nullptr, 0 };
        const int32_t count = static_cast<int32_t>(vec.size());
        assert(strPos <= strCap - count && "ImageWriter::putStrVec: strPool overflow");
        StrSpan* const dst = strPool + strPos;
        strPos += count;
        for (int32_t i = 0; i < count; ++i) {
            dst[i] = putStr(vec[static_cast<std::size_t>(i)]);
        }
        return StaticSpan<StrSpan>{ dst, count };
    }

    /// @brief Copy a vector of `int` or `int32_t` values into `intPool`.
    /// @details Empty vectors return an empty `StaticSpan<int32_t>`.
    /// @tparam IntT Source integer type (`int` or `int32_t`).
    /// @param vec Source integers.
    /// @return Frozen slice of `int32_t`.
    template <typename IntT>
    StaticSpan<int32_t> putIntVec(const std::vector<IntT>& vec) {
        if (vec.empty()) return StaticSpan<int32_t>{ nullptr, 0 };
        const int32_t count = static_cast<int32_t>(vec.size());
        assert(intPos <= intCap - count && "ImageWriter::putIntVec: intPool overflow");
        int32_t* const dst = intPool + intPos;
        intPos += count;
        for (int32_t i = 0; i < count; ++i) {
            dst[i] = static_cast<int32_t>(vec[static_cast<std::size_t>(i)]);
        }
        return StaticSpan<int32_t>{ dst, count };
    }
};

/// @brief Populate a `StaticCoreConfig` from a host `ce::CoreExpressionConfig` using @p w.
/// @details Resets @p dst before writing so uninitialized top-level slots stay clean.
/// @param dst Output frozen core-config record.
/// @param src Source host configuration.
/// @param w Pre-sized arena writer.
/// @return Nothing.
void writeCoreConfig(StaticCoreConfig& dst, const ce::CoreExpressionConfig& src, ImageWriter& w) {
    dst = StaticCoreConfig{};
    dst.arity = static_cast<int32_t>(src.arity);
    dst.signature = w.putStr(src.signature);
    if (!src.definitionSets.empty()) {
        const int32_t count = static_cast<int32_t>(src.definitionSets.size());
        assert(w.defSetPos <= w.defSetCap - count);
        StaticDefSetEntry* const out = w.defSetPool + w.defSetPos;
        w.defSetPos += count;
        int32_t di = 0;
        for (const auto& ds : src.definitionSets) {
            out[di++] = StaticDefSetEntry{ w.putStr(ds.first), w.putStr(ds.second.first), ds.second.second };
        }
        dst.definitionSets = StaticSpan<StaticDefSetEntry>{ out, count };
    }
    dst.inputArgs = w.putStrVec(src.inputArgs);
    dst.outputArgs = w.putStrVec(src.outputArgs);
    dst.uniquelyDefinableArgs = w.putStrVec(src.uniquelyDefinableArgs);
    dst.noInductionArgs = w.putStrVec(src.noInductionArgs);
    dst.inputIndices = w.putIntVec(src.inputIndices);
    dst.outputIndices = w.putIntVec(src.outputIndices);
    dst.uniquelyDefinableIndices = w.putIntVec(src.uniquelyDefinableIndices);
    dst.noInductionIndices = w.putIntVec(src.noInductionIndices);
    dst.fixedElementIndices = w.putIntVec(src.fixedElementIndices);
    dst.symmetric = src.symmetric;
    dst.typedThroughElements = src.typedThroughElements;
    dst.incubatorEqualityHead = src.incubatorEqualityHead;
    dst.incubatorBackReformulation = src.incubatorBackReformulation;
    dst.incubatorBroadcast = src.incubatorBroadcast;
    dst.incubatorNegatedHeadContradiction = src.incubatorNegatedHeadContradiction;
}

/// @brief Populate a `StaticCoreConfig` directly from @p arena for incremental patching.
/// @details Resets @p dst and allocates every owned string and sub-array directly
///          from @p arena.
/// @param dst Output frozen core-config record.
/// @param src Source host configuration.
/// @param arena Destination arena bound to `staticMemory()`.
/// @return Nothing.
void writeCoreConfigDirect(StaticCoreConfig& dst, const ce::CoreExpressionConfig& src, LbArena& arena) {
    dst = StaticCoreConfig{};
    dst.arity = static_cast<int32_t>(src.arity);
    dst.signature = putStrDirect(arena, src.signature);
    if (!src.definitionSets.empty()) {
        const int32_t count = static_cast<int32_t>(src.definitionSets.size());
        StaticDefSetEntry* const out = allocImageArrayRaw<StaticDefSetEntry>(arena, count);
        int32_t di = 0;
        for (const auto& ds : src.definitionSets) {
            out[di++] = StaticDefSetEntry{
                putStrDirect(arena, ds.first), putStrDirect(arena, ds.second.first), ds.second.second };
        }
        dst.definitionSets = StaticSpan<StaticDefSetEntry>{ out, count };
    }
    dst.inputArgs = putStrVecDirect(arena, src.inputArgs);
    dst.outputArgs = putStrVecDirect(arena, src.outputArgs);
    dst.uniquelyDefinableArgs = putStrVecDirect(arena, src.uniquelyDefinableArgs);
    dst.noInductionArgs = putStrVecDirect(arena, src.noInductionArgs);
    dst.inputIndices = putIntVecDirect(arena, src.inputIndices);
    dst.outputIndices = putIntVecDirect(arena, src.outputIndices);
    dst.uniquelyDefinableIndices = putIntVecDirect(arena, src.uniquelyDefinableIndices);
    dst.noInductionIndices = putIntVecDirect(arena, src.noInductionIndices);
    dst.fixedElementIndices = putIntVecDirect(arena, src.fixedElementIndices);
    dst.symmetric = src.symmetric;
    dst.typedThroughElements = src.typedThroughElements;
    dst.incubatorEqualityHead = src.incubatorEqualityHead;
    dst.incubatorBackReformulation = src.incubatorBackReformulation;
    dst.incubatorBroadcast = src.incubatorBroadcast;
    dst.incubatorNegatedHeadContradiction = src.incubatorNegatedHeadContradiction;
}

/// @brief Populate a `StaticLogicalEntity` from a host `LogicalEntity` using @p w.
/// @details Resets @p dst before copying all scalar fields, flags, strings, and
///          nested span lists verbatim so raw-allocated slots stay initialized.
/// @param dst Output frozen entity record.
/// @param src Source host entity.
/// @param w Pre-sized arena writer.
/// @return Nothing.
void writeLogicalEntity(StaticLogicalEntity& dst, const LogicalEntity& src, ImageWriter& w) {
    dst = StaticLogicalEntity{};
    dst.categoryText = w.putStr(src.category);
    dst.category = entityCategoryFromSpan(dst.categoryText);
    dst.elements = w.putStrVec(src.elements);
    dst.signature = w.putStr(src.signature);
    dst.arity = static_cast<int32_t>(src.arity);
    dst.definedSet = w.putStr(src.definedSet);
    dst.symmetricDigitSlots[0] = src.symmetricDigitSlots[0];
    dst.symmetricDigitSlots[1] = src.symmetricDigitSlots[1];
    dst.caseTable = src.caseTable;
    dst.implications = w.putStrVec(src.implications);

    if (!src.integrationImplications.empty()) {
        const int32_t count = static_cast<int32_t>(src.integrationImplications.size());
        assert(w.integrationPos <= w.integrationCap - count);
        StaticIntegrationImpl* const out = w.integrationPool + w.integrationPos;
        w.integrationPos += count;
        for (int32_t i = 0; i < count; ++i) {
            const IntegrationImplication& s = src.integrationImplications[static_cast<std::size_t>(i)];
            out[i] = StaticIntegrationImpl{ w.putStr(s.compact), s.kind, s.cites };
        }
        dst.integrationImplications = StaticSpan<StaticIntegrationImpl>{ out, count };
    }

    if (!src.contrapositives.empty()) {
        const int32_t count = static_cast<int32_t>(src.contrapositives.size());
        assert(w.contraPos <= w.contraCap - count);
        StaticContraposition* const out = w.contraPool + w.contraPos;
        w.contraPos += count;
        for (int32_t i = 0; i < count; ++i) {
            const ContrapositionTemplate& s = src.contrapositives[static_cast<std::size_t>(i)];
            out[i] = StaticContraposition{ w.putStrVec(s.sources), w.putStr(s.sourceRule), w.putStr(s.reverseRule) };
        }
        dst.contrapositives = StaticSpan<StaticContraposition>{ out, count };
    }
    dst.contrapositionPrepared = src.contrapositionPrepared;
    dst.contrapositionAuxiliary = src.contrapositionAuxiliary;

    if (!src.conjunctionRefutations.empty()) {
        const int32_t count = static_cast<int32_t>(src.conjunctionRefutations.size());
        assert(w.strPairPos <= w.strPairCap - count);
        StaticStrPair* const out = w.strPairPool + w.strPairPos;
        w.strPairPos += count;
        for (int32_t i = 0; i < count; ++i) {
            const auto& s = src.conjunctionRefutations[static_cast<std::size_t>(i)];
            out[i] = StaticStrPair{ w.putStr(s.first), w.putStr(s.second) };
        }
        dst.conjunctionRefutations = StaticSpan<StaticStrPair>{ out, count };
    }
    dst.conjunctionRefutationsPrepared = src.conjunctionRefutationsPrepared;

    dst.supportingImplications = w.putStrVec(src.supportingImplications);
    dst.composedSupportingImplications = w.putStrVec(src.composedSupportingImplications);
    dst.supportingImplicationsPrepared = src.supportingImplicationsPrepared;
    dst.supportingImplicationAuxiliary = src.supportingImplicationAuxiliary;

    dst.shotBinders = w.putStrVec(src.shotBinders);
    dst.shotPlaceholders = w.putStrVec(src.shotPlaceholders);
    if (!src.shots.empty()) {
        const int32_t count = static_cast<int32_t>(src.shots.size());
        assert(w.shotPos <= w.shotCap - count);
        StaticDisintegrationShot* const out = w.shotPool + w.shotPos;
        w.shotPos += count;
        for (int32_t i = 0; i < count; ++i) {
            const DisintegrationShot& s = src.shots[static_cast<std::size_t>(i)];
            out[i] = StaticDisintegrationShot{ w.putStr(s.universal), w.putStrVec(s.premises), w.putStr(s.head), s.binder };
        }
        dst.shots = StaticSpan<StaticDisintegrationShot>{ out, count };
    }
    dst.shotsPrepared = src.shotsPrepared;
    dst.singleValuedSlots = w.putIntVec(src.singleValuedSlots);
}

/// @brief Populate a `StaticLogicalEntity` directly from @p arena for incremental patching.
/// @details Resets @p dst and copies every field, string, and nested span list
///          directly into @p arena without scanning unrelated registry entries.
/// @param dst Output frozen entity record.
/// @param src Source host entity.
/// @param arena Destination arena bound to `staticMemory()`.
/// @return Nothing.
void writeLogicalEntityDirect(StaticLogicalEntity& dst, const LogicalEntity& src, LbArena& arena) {
    dst = StaticLogicalEntity{};
    dst.categoryText = putStrDirect(arena, src.category);
    dst.category = entityCategoryFromSpan(dst.categoryText);
    dst.elements = putStrVecDirect(arena, src.elements);
    dst.signature = putStrDirect(arena, src.signature);
    dst.arity = static_cast<int32_t>(src.arity);
    dst.definedSet = putStrDirect(arena, src.definedSet);
    dst.symmetricDigitSlots[0] = src.symmetricDigitSlots[0];
    dst.symmetricDigitSlots[1] = src.symmetricDigitSlots[1];
    dst.caseTable = src.caseTable;
    dst.implications = putStrVecDirect(arena, src.implications);

    if (!src.integrationImplications.empty()) {
        const int32_t count = static_cast<int32_t>(src.integrationImplications.size());
        StaticIntegrationImpl* const out = allocImageArrayRaw<StaticIntegrationImpl>(arena, count);
        for (int32_t i = 0; i < count; ++i) {
            const IntegrationImplication& s = src.integrationImplications[static_cast<std::size_t>(i)];
            out[i] = StaticIntegrationImpl{ putStrDirect(arena, s.compact), s.kind, s.cites };
        }
        dst.integrationImplications = StaticSpan<StaticIntegrationImpl>{ out, count };
    }

    if (!src.contrapositives.empty()) {
        const int32_t count = static_cast<int32_t>(src.contrapositives.size());
        StaticContraposition* const out = allocImageArrayRaw<StaticContraposition>(arena, count);
        for (int32_t i = 0; i < count; ++i) {
            const ContrapositionTemplate& s = src.contrapositives[static_cast<std::size_t>(i)];
            out[i] = StaticContraposition{
                putStrVecDirect(arena, s.sources),
                putStrDirect(arena, s.sourceRule),
                putStrDirect(arena, s.reverseRule) };
        }
        dst.contrapositives = StaticSpan<StaticContraposition>{ out, count };
    }
    dst.contrapositionPrepared = src.contrapositionPrepared;
    dst.contrapositionAuxiliary = src.contrapositionAuxiliary;

    if (!src.conjunctionRefutations.empty()) {
        const int32_t count = static_cast<int32_t>(src.conjunctionRefutations.size());
        StaticStrPair* const out = allocImageArrayRaw<StaticStrPair>(arena, count);
        for (int32_t i = 0; i < count; ++i) {
            const auto& s = src.conjunctionRefutations[static_cast<std::size_t>(i)];
            out[i] = StaticStrPair{ putStrDirect(arena, s.first), putStrDirect(arena, s.second) };
        }
        dst.conjunctionRefutations = StaticSpan<StaticStrPair>{ out, count };
    }
    dst.conjunctionRefutationsPrepared = src.conjunctionRefutationsPrepared;

    dst.supportingImplications = putStrVecDirect(arena, src.supportingImplications);
    dst.composedSupportingImplications = putStrVecDirect(arena, src.composedSupportingImplications);
    dst.supportingImplicationsPrepared = src.supportingImplicationsPrepared;
    dst.supportingImplicationAuxiliary = src.supportingImplicationAuxiliary;

    dst.shotBinders = putStrVecDirect(arena, src.shotBinders);
    dst.shotPlaceholders = putStrVecDirect(arena, src.shotPlaceholders);
    if (!src.shots.empty()) {
        const int32_t count = static_cast<int32_t>(src.shots.size());
        StaticDisintegrationShot* const out = allocImageArrayRaw<StaticDisintegrationShot>(arena, count);
        for (int32_t i = 0; i < count; ++i) {
            const DisintegrationShot& s = src.shots[static_cast<std::size_t>(i)];
            out[i] = StaticDisintegrationShot{
                putStrDirect(arena, s.universal),
                putStrVecDirect(arena, s.premises),
                putStrDirect(arena, s.head),
                s.binder };
        }
        dst.shots = StaticSpan<StaticDisintegrationShot>{ out, count };
    }
    dst.shotsPrepared = src.shotsPrepared;
    dst.singleValuedSlots = putIntVecDirect(arena, src.singleValuedSlots);
}

/// @brief Populate a `StaticCompiledOrEntry` using pre-sized writer @p w.
/// @details Resets @p dst before copying entry metadata and flattened leaves.
/// @param dst Output frozen compiled-OR entry.
/// @param src Source host entry.
/// @param w Pre-sized arena writer.
/// @return Nothing.
void writeCompiledOrEntry(StaticCompiledOrEntry& dst,
                          const CompiledDefinitionRegistry::CompiledOrEntry& src,
                          ImageWriter& w) {
    dst = StaticCompiledOrEntry{};
    dst.name = w.putStr(src.name);
    dst.sigArgs = w.putStrVec(src.sigArgs);
    dst.leafShapeSum = src.leafShapeSum;
    dst.arity = src.arity;
    dst.leafCount = src.leafCount;
    if (!src.leaves.empty()) {
        const int32_t count = static_cast<int32_t>(src.leaves.size());
        assert(w.orLeafPos <= w.orLeafCap - count);
        StaticCompiledOrLeaf* const out = w.orLeafPool + w.orLeafPos;
        w.orLeafPos += count;
        for (int32_t li = 0; li < count; ++li) {
            const auto& sl = src.leaves[static_cast<std::size_t>(li)];
            StaticCompiledOrLeaf& dl = out[li];
            dl.rawText = w.putStr(sl.rawText);
            dl.headPrefix = w.putStr(sl.headPrefix);
            dl.argTexts = w.putStrVec(sl.argTexts);
            for (int32_t a = 0; a < ExecutionParameters::MAX_ARITY; ++a) {
                dl.sigSlot[a] = sl.sigSlot[static_cast<std::size_t>(a)];
                dl.sigTokIdx[a] = sl.sigTokIdx[static_cast<std::size_t>(a)];
            }
            dl.shapeHash = sl.shapeHash;
            dl.arity = sl.arity;
            dl.negated = sl.negated;
            dl.hasBrackets = sl.hasBrackets;
            dl.simpleAtom = sl.simpleAtom;
        }
        dst.leaves = StaticSpan<StaticCompiledOrLeaf>{ out, count };
    }
}

/// @brief Populate a `StaticCompiledOrEntry` directly from @p arena.
/// @details Used when appending newly indexed compiled-OR entries incrementally.
/// @param dst Output frozen compiled-OR entry.
/// @param src Source host entry.
/// @param arena Destination arena bound to `staticMemory()`.
/// @return Nothing.
void writeCompiledOrEntryDirect(StaticCompiledOrEntry& dst,
                                const CompiledDefinitionRegistry::CompiledOrEntry& src,
                                LbArena& arena) {
    dst = StaticCompiledOrEntry{};
    dst.name = putStrDirect(arena, src.name);
    dst.sigArgs = putStrVecDirect(arena, src.sigArgs);
    dst.leafShapeSum = src.leafShapeSum;
    dst.arity = src.arity;
    dst.leafCount = src.leafCount;
    if (!src.leaves.empty()) {
        const int32_t count = static_cast<int32_t>(src.leaves.size());
        StaticCompiledOrLeaf* const out = allocImageArrayRaw<StaticCompiledOrLeaf>(arena, count);
        for (int32_t li = 0; li < count; ++li) {
            const auto& sl = src.leaves[static_cast<std::size_t>(li)];
            StaticCompiledOrLeaf& dl = out[li];
            dl.rawText = putStrDirect(arena, sl.rawText);
            dl.headPrefix = putStrDirect(arena, sl.headPrefix);
            dl.argTexts = putStrVecDirect(arena, sl.argTexts);
            for (int32_t a = 0; a < ExecutionParameters::MAX_ARITY; ++a) {
                dl.sigSlot[a] = sl.sigSlot[static_cast<std::size_t>(a)];
                dl.sigTokIdx[a] = sl.sigTokIdx[static_cast<std::size_t>(a)];
            }
            dl.shapeHash = sl.shapeHash;
            dl.arity = sl.arity;
            dl.negated = sl.negated;
            dl.hasBrackets = sl.hasBrackets;
            dl.simpleAtom = sl.simpleAtom;
        }
        dst.leaves = StaticSpan<StaticCompiledOrLeaf>{ out, count };
    }
}

/// @brief Populate a `StaticTableJoinEntry` using pre-sized writer @p w.
/// @details Resets @p dst before copying compact text, arity, and needed pairs.
/// @param dst Output frozen table-join entry.
/// @param src Source host table-join entry.
/// @param w Pre-sized arena writer.
/// @return Nothing.
void writeTableJoin(StaticTableJoinEntry& dst,
                    const CompiledDefinitionRegistry::TableJoinEntry& src,
                    ImageWriter& w) {
    dst = StaticTableJoinEntry{};
    dst.compact = w.putStr(src.compact);
    dst.arity = static_cast<int32_t>(src.arity);
    if (!src.needed.empty()) {
        const int32_t count = static_cast<int32_t>(src.needed.size());
        assert(w.intPairPos <= w.intPairCap - count);
        StaticIntPair* const out = w.intPairPool + w.intPairPos;
        w.intPairPos += count;
        for (int32_t pi = 0; pi < count; ++pi) {
            const auto& p = src.needed[static_cast<std::size_t>(pi)];
            out[pi] = StaticIntPair{ static_cast<int32_t>(p.first), static_cast<int32_t>(p.second) };
        }
        dst.needed = StaticSpan<StaticIntPair>{ out, count };
    }
}

/// @brief Populate a `StaticTableJoinEntry` directly from @p arena.
/// @details Used when inserting or overwriting a table-join entry incrementally.
/// @param dst Output frozen table-join entry.
/// @param src Source host table-join entry.
/// @param arena Destination arena bound to `staticMemory()`.
/// @return Nothing.
void writeTableJoinDirect(StaticTableJoinEntry& dst,
                          const CompiledDefinitionRegistry::TableJoinEntry& src,
                          LbArena& arena) {
    dst = StaticTableJoinEntry{};
    dst.compact = putStrDirect(arena, src.compact);
    dst.arity = static_cast<int32_t>(src.arity);
    if (!src.needed.empty()) {
        const int32_t count = static_cast<int32_t>(src.needed.size());
        StaticIntPair* const out = allocImageArrayRaw<StaticIntPair>(arena, count);
        for (int32_t pi = 0; pi < count; ++pi) {
            const auto& p = src.needed[static_cast<std::size_t>(pi)];
            out[pi] = StaticIntPair{ static_cast<int32_t>(p.first), static_cast<int32_t>(p.second) };
        }
        dst.needed = StaticSpan<StaticIntPair>{ out, count };
    }
}

/// @brief Evaluate whether a registered entity satisfies `CompiledDefinitionRegistry::isFiniteTable`.
/// @details Checks that @p table is an `"or"` entity with at least two alternatives,
///          each positive and either an equality `(=[...])` or a compiled `"and"`
///          entity with at least two equality members.
/// @param table Candidate entity.
/// @param entries Full host `CompiledExpressionMap` used to resolve `"and"` alternatives.
/// @return True iff @p table qualifies as a finite table.
bool entityIsFiniteTable(const LogicalEntity& table, const CompiledExpressionMap& entries) {
    if (table.category != "or" || table.elements.size() < 2) return false;
    for (const std::string& alternative : table.elements) {
        const StrSpan row(alternative);
        if (row.len < 3 || row[0] != '(') return false;
        if (startsWithSpan(row, "(=[", 3)) continue;
        const StrSpan conjName = extractExpressionSpan(row);
        const auto conjIt = entries.find(
            std::string_view(conjName.ptr, static_cast<std::size_t>(conjName.len)));
        if (conjIt == entries.end() || conjIt->second.category != "and"
            || conjIt->second.elements.size() < 2) {
            return false;
        }
        for (const std::string& member : conjIt->second.elements) {
            if (!startsWithSpan(StrSpan(member), "(=[", 3)) return false;
        }
    }
    return true;
}

} // anonymous namespace

/// @brief Release all held arena blocks and reset every table pointer to empty.
/// @details Zeroes all table pointers, capacities, element counts, `deadBytes_`,
///          and `synced_`, then calls `arena_.releaseAll()` so all blocks return
///          to `staticMemory()` / `runMemory()`.
/// @return Nothing.
void StaticDefinitionImage::clear() {
    synced_ = false;
    deadBytes_ = 0;
    smallSlots_ = nullptr;
    smallSlotMask_ = -1;
    smallCount_ = 0;
    entitySlots_ = nullptr;
    entitySlotMask_ = -1;

    coreConfigs_ = nullptr;
    coreConfigsCount_ = 0;
    coreConfigsCap_ = 0;
    entities_ = nullptr;
    entitiesCount_ = 0;
    entitiesCap_ = 0;
    compiledOrEntries_ = nullptr;
    compiledOrEntriesCount_ = 0;
    compiledOrEntriesCap_ = 0;
    compiledOrByShape_ = nullptr;
    compiledOrByShapeCount_ = 0;
    compiledOrByShapeCap_ = 0;
    tableJoins_ = nullptr;
    tableJoinsCount_ = 0;
    tableJoinsCap_ = 0;
    typedEqLabels_ = nullptr;
    typedEqEntities_ = nullptr;
    typedEqEntitiesCount_ = 0;
    typedEqCap_ = 0;
    singleValuedSlots_ = nullptr;
    singleValuedSlotsCount_ = 0;
    singleValuedSlotsCap_ = 0;

    arena_.releaseAll();
}

/// @brief Rebuild the complete flat definition snapshot from @p registry.
/// @details Clears any prior snapshot, precomputes finite-table membership once,
///          sizes every pool array in pass 1 with 32-bit overflow assertions,
///          allocates top-level arrays raw with growable headroom (zeroing only
///          `smallSlots_` and `entitySlots_`), inserts hot keys in a single probe
///          without sorting `smallNames`, writes all records, and increments
///          `rebuildCount_`.
/// @param registry Source host registry at a single-threaded seam.
/// @return Nothing.
void StaticDefinitionImage::rebuild(const CompiledDefinitionRegistry& registry) {
    clear();

    const auto& coreMap = registry.coreExpressionMap;
    const auto& compMap = registry.compiledExpressions;
    const auto& orEntries = registry.compiledOrEntries;
    const auto& orByName = registry.compiledOrByName;
    const auto& orByShape = registry.compiledOrByShape;
    const auto& operators = registry.operators;
    const auto& configured = registry.expressionsFromConfig;
    const auto& tableJoins = registry.tableJoins;
    const auto& typedEq = registry.typedEqualityEntities;
    const auto& singleSlots = registry.singleValuedSlots;

    // Precompute finite-table membership once per compiled entity and bound hot-key count.
    std::vector<uint8_t> finiteFlags(compMap.size(), 0);
    int64_t finiteCount = 0;
    int64_t maxSmallKeyBytes = 0;
    {
        std::size_t idx = 0;
        for (const auto& kv : compMap) {
            assert(!kv.first.empty() && "StaticDefinitionImage::rebuild: empty entity key in registry");
            if (entityIsFiniteTable(kv.second, compMap)) {
                finiteFlags[idx] = 1u;
                ++finiteCount;
                addChecked(maxSmallKeyBytes, kv.first.size());
            }
            ++idx;
        }
    }

    int64_t smallUpper64 = 0;
    addChecked(smallUpper64, coreMap.size());
    addChecked(smallUpper64, orByName.size());
    addChecked(smallUpper64, operators.size());
    addChecked(smallUpper64, configured.size());
    addChecked(smallUpper64, tableJoins.size());
    smallUpper64 += finiteCount;
    assert(smallUpper64 < std::numeric_limits<int32_t>::max()
        && "StaticDefinitionImage::rebuild: hot key count exceeds int32");
    assert(compMap.size() < static_cast<std::size_t>(std::numeric_limits<int32_t>::max())
        && "StaticDefinitionImage::rebuild: entity count exceeds int32");

    if (smallUpper64 == 0 && compMap.empty() && typedEq.empty() && singleSlots.empty()) {
        synced_ = true;
        ++rebuildCount_;
        return;
    }

    // Pass 1: upper-bound charPool (exact payload plus non-deduplicated hot keys)
    // and exact sizes of every flat sub-array.
    int64_t charBytes = maxSmallKeyBytes;
    int64_t strListCount = 0;
    int64_t intListCount = 0;
    int64_t defSetCount = 0;
    int64_t integrationCount = 0;
    int64_t contraCount = 0;
    int64_t strPairCount = 0;
    int64_t shotCount = 0;
    int64_t orLeafCount = 0;
    int64_t intPairCount = 0;

    for (const auto& kv : coreMap) {
        assert(!kv.first.empty() && kv.first.size() <= 65535u);
        addChecked(charBytes, kv.first.size());
        const ce::CoreExpressionConfig& cfg = kv.second;
        addChecked(charBytes, cfg.signature.size());
        addChecked(defSetCount, cfg.definitionSets.size());
        for (const auto& ds : cfg.definitionSets) {
            addChecked(charBytes, ds.first.size());
            addChecked(charBytes, ds.second.first.size());
        }
        addChecked(strListCount, cfg.inputArgs.size());
        for (const std::string& s : cfg.inputArgs) addChecked(charBytes, s.size());
        addChecked(strListCount, cfg.outputArgs.size());
        for (const std::string& s : cfg.outputArgs) addChecked(charBytes, s.size());
        addChecked(strListCount, cfg.uniquelyDefinableArgs.size());
        for (const std::string& s : cfg.uniquelyDefinableArgs) addChecked(charBytes, s.size());
        addChecked(strListCount, cfg.noInductionArgs.size());
        for (const std::string& s : cfg.noInductionArgs) addChecked(charBytes, s.size());
        addChecked(intListCount, cfg.inputIndices.size());
        addChecked(intListCount, cfg.outputIndices.size());
        addChecked(intListCount, cfg.uniquelyDefinableIndices.size());
        addChecked(intListCount, cfg.noInductionIndices.size());
        addChecked(intListCount, cfg.fixedElementIndices.size());
    }
    for (const auto& kv : orByName) {
        assert(!kv.first.empty() && kv.first.size() <= 65535u);
        addChecked(charBytes, kv.first.size());
    }
    for (const auto& s : operators) {
        assert(!s.empty() && s.size() <= 65535u);
        addChecked(charBytes, s.size());
    }
    for (const auto& s : configured) {
        assert(!s.empty() && s.size() <= 65535u);
        addChecked(charBytes, s.size());
    }
    for (const auto& kv : tableJoins) {
        assert(!kv.first.empty() && kv.first.size() <= 65535u);
        addChecked(charBytes, kv.first.size());
        addChecked(charBytes, kv.second.compact.size());
        addChecked(intPairCount, kv.second.needed.size());
    }

    for (const auto& kv : compMap) {
        addChecked(charBytes, kv.first.size());
        measureLogicalEntity(kv.second, charBytes, strListCount, intListCount,
            integrationCount, contraCount, strPairCount, shotCount);
    }

    for (const auto& entry : orEntries) {
        addChecked(charBytes, entry.name.size());
        addChecked(strListCount, entry.sigArgs.size());
        for (const std::string& s : entry.sigArgs) addChecked(charBytes, s.size());
        addChecked(orLeafCount, entry.leaves.size());
        for (const auto& leaf : entry.leaves) {
            addChecked(charBytes, leaf.rawText.size());
            addChecked(charBytes, leaf.headPrefix.size());
            addChecked(strListCount, leaf.argTexts.size());
            for (const std::string& s : leaf.argTexts) addChecked(charBytes, s.size());
        }
    }

    for (const auto& t : typedEq) {
        addChecked(charBytes, t.label.size());
        measureLogicalEntity(t.entity, charBytes, strListCount, intListCount,
            integrationCount, contraCount, strPairCount, shotCount);
    }
    for (const auto& sv : singleSlots) {
        addChecked(charBytes, sv.first.size());
    }

    if (smallUpper64 > 0) {
        const int32_t slotCap = nextPow2Cap(smallUpper64 * 2);
        smallSlots_ = allocImageArray<SmallSlot>(arena_, slotCap);
        smallSlotMask_ = slotCap - 1;
    }

    assert(coreMap.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(compMap.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(orEntries.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(orByShape.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(tableJoins.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(typedEq.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
    assert(singleSlots.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));

    coreConfigsCount_ = static_cast<int32_t>(coreMap.size());
    entitiesCount_ = static_cast<int32_t>(compMap.size());
    compiledOrEntriesCount_ = static_cast<int32_t>(orEntries.size());
    compiledOrByShapeCount_ = static_cast<int32_t>(orByShape.size());
    tableJoinsCount_ = static_cast<int32_t>(tableJoins.size());
    typedEqEntitiesCount_ = static_cast<int32_t>(typedEq.size());
    singleValuedSlotsCount_ = static_cast<int32_t>(singleSlots.size());

    if (entitiesCount_ > 0) {
        const int32_t slotCap = nextPow2Cap(static_cast<int64_t>(entitiesCount_) * 2);
        entitySlots_ = allocImageArray<EntitySlot>(arena_, slotCap);
        entitySlotMask_ = slotCap - 1;
    }

    coreConfigsCap_ = initialArrayCap(coreConfigsCount_, 32);
    entitiesCap_ = initialArrayCap(entitiesCount_, 128);
    compiledOrEntriesCap_ = initialArrayCap(compiledOrEntriesCount_, 64);
    compiledOrByShapeCap_ = initialArrayCap(compiledOrByShapeCount_, 64);
    tableJoinsCap_ = initialArrayCap(tableJoinsCount_, 32);
    typedEqCap_ = initialArrayCap(typedEqEntitiesCount_, 16);
    singleValuedSlotsCap_ = initialArrayCap(singleValuedSlotsCount_, 16);

    coreConfigs_ = allocImageArrayRaw<StaticCoreConfig>(arena_, coreConfigsCap_);
    entities_ = allocImageArrayRaw<StaticLogicalEntity>(arena_, entitiesCap_);
    compiledOrEntries_ = allocImageArrayRaw<StaticCompiledOrEntry>(arena_, compiledOrEntriesCap_);
    compiledOrByShape_ = allocImageArrayRaw<StaticCompiledOrShapeKey>(arena_, compiledOrByShapeCap_);
    tableJoins_ = allocImageArrayRaw<StaticTableJoinEntry>(arena_, tableJoinsCap_);
    typedEqLabels_ = allocImageArrayRaw<StrSpan>(arena_, typedEqCap_);
    typedEqEntities_ = allocImageArrayRaw<StaticLogicalEntity>(arena_, typedEqCap_);
    singleValuedSlots_ = allocImageArrayRaw<StaticSingleValuedSlot>(arena_, singleValuedSlotsCap_);

    ImageWriter w;
    w.charCap = static_cast<int32_t>(charBytes);
    w.charPool = allocImageArrayRaw<char>(arena_, w.charCap);
    w.strCap = static_cast<int32_t>(strListCount);
    w.strPool = allocImageArrayRaw<StrSpan>(arena_, w.strCap);
    w.intCap = static_cast<int32_t>(intListCount);
    w.intPool = allocImageArrayRaw<int32_t>(arena_, w.intCap);
    w.defSetCap = static_cast<int32_t>(defSetCount);
    w.defSetPool = allocImageArrayRaw<StaticDefSetEntry>(arena_, w.defSetCap);
    w.integrationCap = static_cast<int32_t>(integrationCount);
    w.integrationPool = allocImageArrayRaw<StaticIntegrationImpl>(arena_, w.integrationCap);
    w.contraCap = static_cast<int32_t>(contraCount);
    w.contraPool = allocImageArrayRaw<StaticContraposition>(arena_, w.contraCap);
    w.strPairCap = static_cast<int32_t>(strPairCount);
    w.strPairPool = allocImageArrayRaw<StaticStrPair>(arena_, w.strPairCap);
    w.shotCap = static_cast<int32_t>(shotCount);
    w.shotPool = allocImageArrayRaw<StaticDisintegrationShot>(arena_, w.shotCap);
    w.orLeafCap = static_cast<int32_t>(orLeafCount);
    w.orLeafPool = allocImageArrayRaw<StaticCompiledOrLeaf>(arena_, w.orLeafCap);
    w.intPairCap = static_cast<int32_t>(intPairCount);
    w.intPairPool = allocImageArrayRaw<StaticIntPair>(arena_, w.intPairCap);

    // Insert or find a hot-key slot in one probe without pre-sorting smallNames.
    const auto insertOrFindSmall = [this, &w](StrSpan key) -> SmallSlot* {
        assert(key.len > 0 && key.len <= 65535
            && "StaticDefinitionImage::rebuild: hot key length out of bounds");
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        const uint16_t kLen = static_cast<uint16_t>(key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(smallSlotMask_));
        for (;;) {
            SmallSlot& slot = smallSlots_[pos];
            if (slot.keyLen == 0) {
                const StrSpan copied = w.putStrView(std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
                slot = SmallSlot{ copied.ptr, h, -1, -1, -1, kLen, 0, 0 };
                ++smallCount_;
                return &slot;
            }
            if (slot.keyLen == kLen && slot.hash == h
                && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(kLen)) == 0) {
                return &slot;
            }
            pos = (pos + 1) & smallSlotMask_;
        }
    };

    const auto findSmallSlotMut = [this](StrSpan key) -> SmallSlot* {
        if (key.len <= 0 || key.len > 65535 || smallSlotMask_ < 0 || smallSlots_ == nullptr) return nullptr;
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        const uint16_t kLen = static_cast<uint16_t>(key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(smallSlotMask_));
        for (;;) {
            SmallSlot& slot = smallSlots_[pos];
            if (slot.keyLen == 0) return nullptr;
            if (slot.keyLen == kLen && slot.hash == h
                && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(kLen)) == 0) {
                return &slot;
            }
            pos = (pos + 1) & smallSlotMask_;
        }
    };

    for (const std::string& s : operators) insertOrFindSmall(StrSpan(s))->flags |= kFlagOperator;
    for (const std::string& s : configured) insertOrFindSmall(StrSpan(s))->flags |= kFlagConfigured;

    int32_t cfgIdx = 0;
    for (const auto& kv : coreMap) {
        insertOrFindSmall(StrSpan(kv.first))->coreConfigIdx = cfgIdx;
        writeCoreConfig(coreConfigs_[cfgIdx++], kv.second, w);
    }

    int32_t entIdx = 0;
    for (const auto& kv : compMap) {
        const StrSpan key = w.putStr(kv.first);
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(entitySlotMask_));
        while (entitySlots_[pos].keyLen != 0) pos = (pos + 1) & entitySlotMask_;
        entitySlots_[pos] = EntitySlot{ key.ptr, h, entIdx, key.len };

        StaticLogicalEntity& dst = entities_[entIdx];
        writeLogicalEntity(dst, kv.second, w);
        const bool isFinite = finiteFlags[static_cast<std::size_t>(entIdx)] != 0;
        SmallSlot* const target = isFinite ? insertOrFindSmall(key) : findSmallSlotMut(key);
        if (isFinite) {
            target->flags |= kFlagFiniteTable;
        }
        if (target != nullptr && (target->flags & kFlagConfigured) != 0) {
            if (dst.category == EntityCategory::Implication) target->flags |= kFlagConfiguredImpl;
            else if (dst.category == EntityCategory::Or) target->flags |= kFlagConfiguredOr;
        }
        ++entIdx;
    }

    for (int32_t oi = 0; oi < compiledOrEntriesCount_; ++oi) {
        writeCompiledOrEntry(compiledOrEntries_[oi], orEntries[static_cast<std::size_t>(oi)], w);
    }
    for (const auto& kv : orByName) {
        insertOrFindSmall(StrSpan(kv.first))->compiledOrIdx = kv.second;
    }
    for (int32_t si = 0; si < compiledOrByShapeCount_; ++si) {
        const auto& sk = orByShape[static_cast<std::size_t>(si)];
        compiledOrByShape_[si] = StaticCompiledOrShapeKey{ sk.leafCount, sk.leafShapeSum, sk.entryIdx };
    }

    int32_t tjIdx = 0;
    for (const auto& kv : tableJoins) {
        insertOrFindSmall(StrSpan(kv.first))->tableJoinIdx = tjIdx;
        writeTableJoin(tableJoins_[tjIdx++], kv.second, w);
    }

    for (int32_t ti = 0; ti < typedEqEntitiesCount_; ++ti) {
        const auto& t = typedEq[static_cast<std::size_t>(ti)];
        typedEqLabels_[ti] = w.putStr(t.label);
        writeLogicalEntity(typedEqEntities_[ti], t.entity, w);
    }

    for (int32_t si = 0; si < singleValuedSlotsCount_; ++si) {
        const auto& sv = singleSlots[static_cast<std::size_t>(si)];
        singleValuedSlots_[si] = StaticSingleValuedSlot{ w.putStr(sv.first), sv.second };
    }

    assert(w.charPos <= w.charCap && "StaticDefinitionImage::rebuild: charPool overflow");
    assert(w.strPos == w.strCap && "StaticDefinitionImage::rebuild: strPool sizing mismatch");
    assert(w.intPos == w.intCap && "StaticDefinitionImage::rebuild: intPool sizing mismatch");
    assert(w.defSetPos == w.defSetCap && "StaticDefinitionImage::rebuild: defSetPool sizing mismatch");
    assert(w.integrationPos == w.integrationCap && "StaticDefinitionImage::rebuild: integrationPool sizing mismatch");
    assert(w.contraPos == w.contraCap && "StaticDefinitionImage::rebuild: contraPool sizing mismatch");
    assert(w.strPairPos == w.strPairCap && "StaticDefinitionImage::rebuild: strPairPool sizing mismatch");
    assert(w.shotPos == w.shotCap && "StaticDefinitionImage::rebuild: shotPool sizing mismatch");
    assert(w.orLeafPos == w.orLeafCap && "StaticDefinitionImage::rebuild: orLeafPool sizing mismatch");
    assert(w.intPairPos == w.intPairCap && "StaticDefinitionImage::rebuild: intPairPool sizing mismatch");
    assert(cfgIdx == coreConfigsCount_);
    assert(entIdx == entitiesCount_);
    assert(tjIdx == tableJoinsCount_);

    deadBytes_ = 0;
    synced_ = true;
    ++rebuildCount_;
}

/// @brief Incrementally apply targeted registry mutations without full rebuild.
/// @details Patches only the named core configs, entities, appended compiled-OR
///          entries, table joins, appended typed-equality entities, and appended
///          single-valued slots directly inside `arena_`, growing hash tables and
///          top-level arrays only when capacity is reached. Increments `patchCount_`
///          without incrementing `rebuildCount_`.
/// @param registry Live source host registry at a single-threaded seam.
/// @param dirtyCoreConfigs Sorted unique core-config keys to insert or overwrite.
/// @param dirtyCoreCount Number of entries in @p dirtyCoreConfigs (`>= 0`).
/// @param dirtyEntities Sorted unique entity keys to insert or overwrite.
/// @param dirtyEntityCount Number of entries in @p dirtyEntities (`>= 0`).
/// @param dirtyOrIndex True when compiled-OR entries were appended via `indexCompiledOr`.
/// @param dirtyTableJoins Sorted unique table-join keys to insert or overwrite.
/// @param dirtyTableJoinCount Number of entries in @p dirtyTableJoins (`>= 0`).
/// @param dirtyTypedEq True when typed-equality entities were appended.
/// @param dirtySingleValuedSlots True when single-valued slot marks were appended.
/// @return Nothing.
void StaticDefinitionImage::applyIncremental(
    const CompiledDefinitionRegistry& registry,
    const StrSpan* dirtyCoreConfigs, int32_t dirtyCoreCount,
    const StrSpan* dirtyEntities, int32_t dirtyEntityCount,
    bool dirtyOrIndex,
    const StrSpan* dirtyTableJoins, int32_t dirtyTableJoinCount,
    bool dirtyTypedEq,
    bool dirtySingleValuedSlots) {
    assert(synced_ && "StaticDefinitionImage::applyIncremental: image must already be synced");
    assert(dirtyCoreCount >= 0 && dirtyEntityCount >= 0 && dirtyTableJoinCount >= 0);

    const auto& coreMap = registry.coreExpressionMap;
    const auto& compMap = registry.compiledExpressions;
    const auto& orEntries = registry.compiledOrEntries;
    const auto& orByShape = registry.compiledOrByShape;
    const auto& tableJoins = registry.tableJoins;
    const auto& typedEq = registry.typedEqualityEntities;
    const auto& singleSlots = registry.singleValuedSlots;

    const auto growSmallTable = [this](int32_t minCap) {
        const int32_t oldCap = smallSlotMask_ + 1;
        const int32_t newCap = nextPow2Cap(minCap);
        SmallSlot* const next = allocImageArray<SmallSlot>(arena_, newCap);
        const int32_t newMask = newCap - 1;
        for (int32_t i = 0; i < oldCap; ++i) {
            if (smallSlots_[i].keyLen == 0) continue;
            int32_t pos = static_cast<int32_t>(smallSlots_[i].hash & static_cast<uint64_t>(newMask));
            while (next[pos].keyLen != 0) pos = (pos + 1) & newMask;
            next[pos] = smallSlots_[i];
        }
        if (oldCap > 0) {
            deadBytes_ += static_cast<int64_t>(oldCap) * static_cast<int64_t>(sizeof(SmallSlot));
        }
        smallSlots_ = next;
        smallSlotMask_ = newMask;
    };

    const auto findSmallSlotMut = [this](StrSpan key) -> SmallSlot* {
        if (key.len <= 0 || key.len > 65535 || smallSlotMask_ < 0 || smallSlots_ == nullptr) return nullptr;
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        const uint16_t kLen = static_cast<uint16_t>(key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(smallSlotMask_));
        for (;;) {
            SmallSlot& slot = smallSlots_[pos];
            if (slot.keyLen == 0) return nullptr;
            if (slot.keyLen == kLen && slot.hash == h
                && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(kLen)) == 0) {
                return &slot;
            }
            pos = (pos + 1) & smallSlotMask_;
        }
    };

    const auto ensureSmallSlot = [this, &growSmallTable](StrSpan key, const char* stableKeyPtr) -> SmallSlot* {
        assert(key.len > 0 && key.len <= 65535
            && "StaticDefinitionImage::applyIncremental: hot key length out of bounds");
        if (smallSlots_ == nullptr || (static_cast<int64_t>(smallCount_) + 1) * 2 > smallSlotMask_ + 1) {
            const int32_t curCap = smallSlots_ == nullptr ? 0 : (smallSlotMask_ + 1);
            const int64_t target = std::max<int64_t>(16, std::max<int64_t>(curCap * 2,
                (static_cast<int64_t>(smallCount_) + 1) * 2));
            growSmallTable(static_cast<int32_t>(target));
        }
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        const uint16_t kLen = static_cast<uint16_t>(key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(smallSlotMask_));
        for (;;) {
            SmallSlot& slot = smallSlots_[pos];
            if (slot.keyLen == 0) {
                const char* ptr = stableKeyPtr;
                if (ptr == nullptr) {
                    ptr = putStrViewDirect(arena_,
                        std::string_view(key.ptr, static_cast<std::size_t>(key.len))).ptr;
                }
                slot = SmallSlot{ ptr, h, -1, -1, -1, kLen, 0, 0 };
                ++smallCount_;
                return &slot;
            }
            if (slot.keyLen == kLen && slot.hash == h
                && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(kLen)) == 0) {
                return &slot;
            }
            pos = (pos + 1) & smallSlotMask_;
        }
    };

    const auto growEntityTable = [this](int32_t minCap) {
        const int32_t oldCap = entitySlotMask_ + 1;
        const int32_t newCap = nextPow2Cap(minCap);
        EntitySlot* const next = allocImageArray<EntitySlot>(arena_, newCap);
        const int32_t newMask = newCap - 1;
        for (int32_t i = 0; i < oldCap; ++i) {
            if (entitySlots_[i].keyLen == 0) continue;
            int32_t pos = static_cast<int32_t>(entitySlots_[i].hash & static_cast<uint64_t>(newMask));
            while (next[pos].keyLen != 0) pos = (pos + 1) & newMask;
            next[pos] = entitySlots_[i];
        }
        if (oldCap > 0) {
            deadBytes_ += static_cast<int64_t>(oldCap) * static_cast<int64_t>(sizeof(EntitySlot));
        }
        entitySlots_ = next;
        entitySlotMask_ = newMask;
    };

    const auto findOrInsertEntitySlot = [this, &growEntityTable](StrSpan key, bool& inserted) -> EntitySlot* {
        assert(key.len > 0 && "StaticDefinitionImage::applyIncremental: empty entity key");
        if (entitySlots_ != nullptr) {
            const uint64_t h = fnvHashBytes(key.ptr, key.len);
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(entitySlotMask_));
            for (;;) {
                EntitySlot& slot = entitySlots_[pos];
                if (slot.keyLen == 0) break;
                if (slot.keyLen == key.len && slot.hash == h
                    && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(key.len)) == 0) {
                    inserted = false;
                    return &slot;
                }
                pos = (pos + 1) & entitySlotMask_;
            }
        }
        if (entitySlots_ == nullptr || (static_cast<int64_t>(entitiesCount_) + 1) * 2 > entitySlotMask_ + 1) {
            const int32_t curCap = entitySlots_ == nullptr ? 0 : (entitySlotMask_ + 1);
            const int64_t target = std::max<int64_t>(16, std::max<int64_t>(curCap * 2,
                (static_cast<int64_t>(entitiesCount_) + 1) * 2));
            growEntityTable(static_cast<int32_t>(target));
        }
        const uint64_t h = fnvHashBytes(key.ptr, key.len);
        int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(entitySlotMask_));
        while (entitySlots_[pos].keyLen != 0) pos = (pos + 1) & entitySlotMask_;
        const StrSpan copied = putStrViewDirect(arena_,
            std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
        ensureArrayCap(arena_, entities_, entitiesCount_, entitiesCap_, entitiesCount_ + 1, deadBytes_);
        entitySlots_[pos] = EntitySlot{ copied.ptr, h, entitiesCount_, key.len };
        ++entitiesCount_;
        inserted = true;
        return &entitySlots_[pos];
    };

    for (int32_t i = 0; i < dirtyCoreCount; ++i) {
        const StrSpan key = dirtyCoreConfigs[i];
        const auto it = coreMap.find(std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
        assert(it != coreMap.end() && "StaticDefinitionImage::applyIncremental: missing dirty core config");
        SmallSlot* const hot = ensureSmallSlot(key, nullptr);
        const bool existed = hot->coreConfigIdx >= 0;
        if (!existed) {
            ensureArrayCap(arena_, coreConfigs_, coreConfigsCount_, coreConfigsCap_,
                coreConfigsCount_ + 1, deadBytes_);
            hot->coreConfigIdx = coreConfigsCount_++;
        }
        const int64_t usedBefore = arena_.usedBytes();
        writeCoreConfigDirect(coreConfigs_[hot->coreConfigIdx], it->second, arena_);
        if (existed) {
            deadBytes_ += (arena_.usedBytes() - usedBefore);
        }
    }

    for (int32_t i = 0; i < dirtyEntityCount; ++i) {
        const StrSpan key = dirtyEntities[i];
        const auto it = compMap.find(std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
        assert(it != compMap.end() && "StaticDefinitionImage::applyIncremental: missing dirty entity");
        bool inserted = false;
        EntitySlot* const entSlot = findOrInsertEntitySlot(key, inserted);
        const char* const stableKeyPtr = entSlot->keyPtr;
        StaticLogicalEntity& dst = entities_[entSlot->entityIdx];
        const int64_t usedBefore = arena_.usedBytes();
        writeLogicalEntityDirect(dst, it->second, arena_);
        if (!inserted) {
            deadBytes_ += (arena_.usedBytes() - usedBefore);
        }
        const bool isFinite = entityIsFiniteTable(it->second, compMap);
        SmallSlot* hot = findSmallSlotMut(key);
        if (isFinite) {
            if (hot == nullptr) hot = ensureSmallSlot(key, stableKeyPtr);
            hot->flags |= kFlagFiniteTable;
        } else if (hot != nullptr) {
            hot->flags &= static_cast<uint8_t>(~kFlagFiniteTable);
        }
        if (hot != nullptr && (hot->flags & kFlagConfigured) != 0) {
            hot->flags &= static_cast<uint8_t>(~(kFlagConfiguredImpl | kFlagConfiguredOr));
            if (dst.category == EntityCategory::Implication) hot->flags |= kFlagConfiguredImpl;
            else if (dst.category == EntityCategory::Or) hot->flags |= kFlagConfiguredOr;
        }
    }

    if (dirtyOrIndex) {
        assert(orEntries.size() >= static_cast<std::size_t>(compiledOrEntriesCount_)
            && "StaticDefinitionImage::applyIncremental: compiledOrEntries shrank");
        const int32_t newOrCount = static_cast<int32_t>(orEntries.size());
        if (newOrCount > compiledOrEntriesCount_) {
            ensureArrayCap(arena_, compiledOrEntries_, compiledOrEntriesCount_,
                compiledOrEntriesCap_, newOrCount, deadBytes_);
            for (int32_t oi = compiledOrEntriesCount_; oi < newOrCount; ++oi) {
                const auto& src = orEntries[static_cast<std::size_t>(oi)];
                writeCompiledOrEntryDirect(compiledOrEntries_[oi], src, arena_);
                ensureSmallSlot(StrSpan(src.name), nullptr)->compiledOrIdx = oi;
            }
            compiledOrEntriesCount_ = newOrCount;
        }
        const int32_t newShapeCount = static_cast<int32_t>(orByShape.size());
        ensureArrayCap(arena_, compiledOrByShape_, 0, compiledOrByShapeCap_,
            newShapeCount, deadBytes_);
        for (int32_t si = 0; si < newShapeCount; ++si) {
            const auto& sk = orByShape[static_cast<std::size_t>(si)];
            compiledOrByShape_[si] = StaticCompiledOrShapeKey{
                sk.leafCount, sk.leafShapeSum, sk.entryIdx };
        }
        compiledOrByShapeCount_ = newShapeCount;
    }

    for (int32_t i = 0; i < dirtyTableJoinCount; ++i) {
        const StrSpan key = dirtyTableJoins[i];
        const auto it = tableJoins.find(std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
        assert(it != tableJoins.end() && "StaticDefinitionImage::applyIncremental: missing dirty table join");
        SmallSlot* const hot = ensureSmallSlot(key, nullptr);
        const bool existed = hot->tableJoinIdx >= 0;
        if (!existed) {
            ensureArrayCap(arena_, tableJoins_, tableJoinsCount_, tableJoinsCap_,
                tableJoinsCount_ + 1, deadBytes_);
            hot->tableJoinIdx = tableJoinsCount_++;
        }
        const int64_t usedBefore = arena_.usedBytes();
        writeTableJoinDirect(tableJoins_[hot->tableJoinIdx], it->second, arena_);
        if (existed) {
            deadBytes_ += (arena_.usedBytes() - usedBefore);
        }
    }

    if (dirtyTypedEq) {
        assert(typedEq.size() >= static_cast<std::size_t>(typedEqEntitiesCount_)
            && "StaticDefinitionImage::applyIncremental: typedEqualityEntities shrank");
        const int32_t newCount = static_cast<int32_t>(typedEq.size());
        if (newCount > typedEqEntitiesCount_) {
            int32_t labelsCap = typedEqCap_;
            ensureArrayCap(arena_, typedEqLabels_, typedEqEntitiesCount_, labelsCap,
                newCount, deadBytes_);
            ensureArrayCap(arena_, typedEqEntities_, typedEqEntitiesCount_, typedEqCap_,
                newCount, deadBytes_);
            assert(labelsCap == typedEqCap_
                && "StaticDefinitionImage::applyIncremental: typed-equality array capacities diverged");
            for (int32_t ti = typedEqEntitiesCount_; ti < newCount; ++ti) {
                const auto& t = typedEq[static_cast<std::size_t>(ti)];
                typedEqLabels_[ti] = putStrDirect(arena_, t.label);
                writeLogicalEntityDirect(typedEqEntities_[ti], t.entity, arena_);
            }
            typedEqEntitiesCount_ = newCount;
        }
    }

    if (dirtySingleValuedSlots) {
        assert(singleSlots.size() >= static_cast<std::size_t>(singleValuedSlotsCount_)
            && "StaticDefinitionImage::applyIncremental: singleValuedSlots shrank");
        const int32_t newCount = static_cast<int32_t>(singleSlots.size());
        if (newCount > singleValuedSlotsCount_) {
            ensureArrayCap(arena_, singleValuedSlots_, singleValuedSlotsCount_,
                singleValuedSlotsCap_, newCount, deadBytes_);
            for (int32_t si = singleValuedSlotsCount_; si < newCount; ++si) {
                const auto& sv = singleSlots[static_cast<std::size_t>(si)];
                singleValuedSlots_[si] = StaticSingleValuedSlot{
                    putStrDirect(arena_, sv.first), sv.second };
            }
            singleValuedSlotsCount_ = newCount;
        }
    }

    ++patchCount_;
}

} // namespace gl
