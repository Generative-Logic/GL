/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "cold_hash_map.hpp"
#include "paged_vector.hpp"
#include "str_ops.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>

namespace gl {

    /// @brief Hash index from the keys of one substitution pair set to the
    ///        first pair carrying each key.
    ///
    /// @details `replaceKeysScratch` replaces a key only where the previous
    /// byte is `[` or `,`, takes the longest matching key and requires `]` or
    /// `,` right after it. When no key contains `]` or `,` (asserted here), the
    /// only key that can be replaced at such a position is the whole token up
    /// to the next `]` or `,`, and the pair used is the first pair with that
    /// key. This index answers that lookup by hash instead of comparing every
    /// key. It lives on the caller's arena (page tier) for one pair set.
    /// @invariant No indexed key is empty or contains `]` or `,`.
    /// @see replaceKeysChangesIndexed, replaceKeysScratch, matchLongestKeyAt.
    class ReplacementKeyIndex {
    public:
        /// @brief Index the keys of @p pairs.
        ///
        /// @details Keys are minted in pair order; a key met again keeps its
        /// first pair, as `matchLongestKeyAt` does among equal keys.
        /// @param arena Arena holding the index (outlives it).
        /// @param pairs The substitution pairs (outlive the index).
        /// @param count Number of pairs.
        /// @return The index.
        ReplacementKeyIndex(LbArena* arena, const StrReplacement* pairs, int32_t count)
            : keys_(arena, &dirty_), firstPair_(arena, &dirty_) {
            for (int32_t k = 0; k < count; ++k) {
                const StrSpan& key = pairs[k].key;
                assert(key.len > 0 && "ReplacementKeyIndex: empty replacement key");
                for (int32_t i = 0; i < key.len; ++i)
                    assert(key.ptr[i] != ']' && key.ptr[i] != ','
                        && "ReplacementKeyIndex: a key holds a token delimiter");
                const int32_t id = keys_.mint(key);
                if (id > firstPair_.size()) firstPair_.push_back(k);
                assert(firstPair_.size() == keys_.count());
            }
        }
        ReplacementKeyIndex(const ReplacementKeyIndex&) = delete;
        ReplacementKeyIndex& operator=(const ReplacementKeyIndex&) = delete;

        /// @brief The first pair whose key is @p token.
        ///
        /// @details A hash probe; nothing is minted.
        /// @param token The candidate token.
        /// @return The pair index, or -1 when no key equals @p token.
        int32_t find(const StrSpan& token) const {
            if (token.len == 0) return -1;
            const int32_t id = keys_.lookup(token);
            return id == 0 ? -1 : firstPair_[id - 1];
        }

    private:
        DirtyState dirty_ = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> keys_;
        PagedVector<int32_t> firstPair_;
    };

    /// @brief `replaceKeysChanges` over an indexed pair set: whether
    ///        `replaceKeysScratch` would change a text, without building it.
    ///
    /// @details Walks @p source as `replaceKeysChanges` does. At a position
    /// after `[` or `,` the candidate is the token up to the next `]` or `,`;
    /// with a following delimiter and an indexed key equal to the token, the
    /// first pair with that key is applied, which is the pair
    /// `matchLongestKeyAt` selects (no key holds a delimiter, so a longer key
    /// cannot match and a shorter one fails the boundary). A token running to
    /// the end of the text is not replaced, as there. Each emitted piece is
    /// compared with the source at the same output position; the first
    /// difference answers true.
    /// @param source Source span.
    /// @param pairs  The pairs @p index was built from.
    /// @param index  The key index of @p pairs.
    /// @return `!equalSpans(source, replaceKeysScratch(arena, source, pairs, count))`.
    /// @invariant Never allocates.
    /// @see replaceKeysChanges, ReplacementKeyIndex.
    inline bool replaceKeysChangesIndexed(const StrSpan& source, const StrReplacement* pairs,
                                          const ReplacementKeyIndex& index) {
        int32_t out = 0;
        for (int32_t i = 0; i < source.len; ) {
            const char prev = (i == 0) ? '\0' : source.ptr[i - 1];
            if (prev == '[' || prev == ',') {
                int32_t end = i;
                while (end < source.len && source.ptr[end] != ']' && source.ptr[end] != ',') ++end;
                if (end < source.len) {
                    const int32_t k = index.find(StrSpan(source.ptr + i, end - i));
                    if (k >= 0) {
                        const StrSpan& value = pairs[k].value;
                        if (value.len > 0) {
                            if (out + value.len > source.len
                                || std::memcmp(source.ptr + out, value.ptr,
                                               static_cast<size_t>(value.len)) != 0)
                                return true;
                            out += value.len;
                        }
                        i = end;
                        continue;
                    }
                }
            }
            if (out >= source.len || source.ptr[out] != source.ptr[i]) return true;
            ++out;
            ++i;
        }
        return out != source.len;
    }

}
