/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "known_core_index.hpp"
#include <algorithm>
#include <cassert>
#include "../memory.hpp"

namespace gl {

/// @brief The 32-bit hash of a core name and a polarity.
///
/// @details
/// The deterministic 64-bit hash of the core name (`hashSpan`), with the
/// polarity mixed in as a fixed constant for a negated statement, folded to
/// 32 bits. Equal cores of equal polarity hash equal across runs, hosts and
/// compilers; different signed cores may collide, which the consumer's own
/// checks absorb.
///
/// @param core    The core name, a slice of a statement or premise text.
/// @param negated True for a negated statement or premise.
/// @return The signed core's 32-bit hash.
/// @invariant Heap-free and pure.
/// @see build, range.
uint32_t KnownCoreIndex::signedCoreHash(StrSpan core, bool negated) {
    uint64_t hash = hashSpan(core);
    if (negated) hash ^= 0x9E3779B97F4A7C15ull;
    return static_cast<uint32_t>(hash ^ (hash >> 32));
}

/// @brief Build the index of a block's present known statements.
///
/// @details
/// Allocates `knownN` entries on @p arena in one byte-bump allocation (none
/// for an empty block), walks the known statements by id, removes a
/// statement's negation sign, skips a statement shorter than three characters
/// or not starting with an opening parenthesis (exactly the rows a join
/// skips), and appends the entry of its signed core. The entries are then
/// sorted in place. Reads only; mints nothing.
///
/// @param mb    The block whose known statements are indexed.
/// @param arena The caller's scratch arena; the entries live until the
///              caller's scratch scope on it rewinds.
/// @return The index; `knownN` is the block's known-statement count.
/// @invariant Heap-free; within one signed core the ids ascend.
/// @see range, idAt.
KnownCoreIndex KnownCoreIndex::build(const Memory& mb, ScratchArena& arena) {
    KnownCoreIndex index;
    index.knownN = mb.intKnownStatements.count();
    if (index.knownN == 0) return index;
    assert(index.knownN <= INT32_MAX / static_cast<int32_t>(sizeof(uint64_t))
        && "KnownCoreIndex::build: the entry run fits one allocation");
    uint64_t* entries = reinterpret_cast<uint64_t*>(arena.resolve(arena.alloc(
        index.knownN * static_cast<int32_t>(sizeof(uint64_t)), static_cast<int32_t>(alignof(uint64_t)))));
    int32_t count = 0;
    for (int32_t id = 1; id <= index.knownN; ++id) {
        const StatementKey key = mb.intKnownStatements.decodeKey(id);
        StrSpan statement = mb.nameMap.decodeView(key.orig);
        const bool negated = statement.len > 0 && statement.ptr[0] == '!';
        if (negated) statement = StrSpan(statement.ptr + 1, statement.len - 1);
        if (statement.len < 3 || statement.ptr[0] != '(') continue;
        const StrSpan core = extractExpressionSpan(statement);
        entries[count++] = (static_cast<uint64_t>(signedCoreHash(core, negated)) << 32)
            | static_cast<uint64_t>(static_cast<uint32_t>(id));
    }
    std::sort(entries, entries + count);
    index.entries = entries;
    index.count = count;
    return index;
}

/// @brief The half-open entry range of one signed core.
///
/// @details
/// Binary search for the first entry whose hash is the signed core's and for
/// the first entry above that hash. The range holds every indexed statement
/// of that signed core and, on a hash collision, statements of other cores,
/// all in ascending id order.
///
/// @param core    The core name to read.
/// @param negated The polarity to read.
/// @param first   Out: the first entry of the range.
/// @param end     Out: one past the last entry of the range.
/// @return Nothing; an absent core gives an empty range.
/// @invariant Heap-free and read-only.
/// @see signedCoreHash, idAt.
void KnownCoreIndex::range(StrSpan core, bool negated, int32_t& first, int32_t& end) const {
    if (count == 0) {
        first = 0;
        end = 0;
        return;
    }
    const uint32_t hash = signedCoreHash(core, negated);
    const uint64_t* begin = entries;
    const uint64_t* stop = entries + count;
    const uint64_t* lower = std::lower_bound(begin, stop, static_cast<uint64_t>(hash) << 32);
    // The first entry above this hash; the largest hash has none above it.
    const uint64_t* upper = hash == UINT32_MAX
        ? stop : std::lower_bound(lower, stop, static_cast<uint64_t>(hash + 1u) << 32);
    first = static_cast<int32_t>(lower - begin);
    end = static_cast<int32_t>(upper - begin);
}

/// @brief The known-statement id of one entry.
///
/// @param i The entry, `0 <= i < count` (asserted).
/// @return The id in `Memory::intKnownStatements`.
/// @invariant Heap-free and read-only.
/// @see range.
int32_t KnownCoreIndex::idAt(int32_t i) const {
    assert(i >= 0 && i < count && "KnownCoreIndex::idAt: the entry is in the index");
    return static_cast<int32_t>(static_cast<uint32_t>(entries[i]));
}

}
