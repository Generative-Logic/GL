/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cstdint>
#include "../memory_infra/str_ops.hpp"
#include "../memory_infra/scratch_arena.hpp"

namespace gl {

struct Memory;

/// @brief A block's known statements ordered by signed core, for joins that
///        read one core at a time.
///
/// @details
/// A join that binds a premise against the block's known statements keeps
/// only the statements whose polarity and core name equal the premise's.
/// Walking every known statement for every premise of every join node costs
/// the whole statement count per node. This index holds, once per build, one
/// entry per known statement that is a parenthesised expression (after its
/// negation sign is removed): the 32-bit hash of its core name and polarity
/// (`signedCoreHash`) in the high half and its known-statement id in the low
/// half, sorted ascending. The entries of one signed core then form one
/// contiguous range (`range`), and within it the ids ascend, which is the
/// order of a walk over `Memory::intKnownStatements` by id.
///
/// Two cores whose hashes collide share a range. The consumer therefore keeps
/// every check it applies to a statement (polarity, core equality, arity):
/// an entry of another core is skipped exactly as the full walk skips it, so
/// the statements the consumer accepts, and their order, are those of the
/// full walk.
///
/// The index holds only ids, never spans of the name map, so a later mint
/// into the name map does not invalidate it. It describes the block's known
/// statements at build time (`knownN`); a consumer asserts that the count is
/// unchanged before it reads.
///
/// @invariant Heap-free: the entries are one byte-bump allocation on the
///            caller's scratch arena, released by the caller's scratch scope.
/// @invariant Within one signed core the ids ascend.
/// @invariant Ids only, never spans: name-map growth does not invalidate it.
struct KnownCoreIndex {
    /// Ascending entries, `(hash32 << 32) | known id`; null when empty.
    const uint64_t* entries = nullptr;
    /// Number of entries.
    int32_t count = 0;
    /// `Memory::intKnownStatements.count()` at build time.
    int32_t knownN = 0;

    /// @brief The 32-bit hash of a core name and a polarity.
    ///
    /// @details
    /// The deterministic 64-bit hash of the core name (`hashSpan`), with the
    /// polarity mixed in as a fixed constant for a negated statement, folded
    /// to 32 bits. Equal cores of equal polarity hash equal across runs,
    /// hosts and compilers; different signed cores may collide, which the
    /// consumer's own checks absorb.
    ///
    /// @param core    The core name, a slice of a statement or premise text.
    /// @param negated True for a negated statement or premise.
    /// @return The signed core's 32-bit hash.
    /// @invariant Heap-free and pure.
    /// @see build, range.
    static uint32_t signedCoreHash(StrSpan core, bool negated);

    /// @brief Build the index of a block's present known statements.
    ///
    /// @details
    /// Allocates `knownN` entries on @p arena in one byte-bump allocation
    /// (none for an empty block), walks the known statements by id, removes a
    /// statement's negation sign, skips a statement shorter than three
    /// characters or not starting with an opening parenthesis (exactly the
    /// rows a join skips), and appends the entry of its signed core. The
    /// entries are then sorted in place. Reads only; mints nothing.
    ///
    /// @param mb    The block whose known statements are indexed.
    /// @param arena The caller's scratch arena; the entries live until the
    ///              caller's scratch scope on it rewinds.
    /// @return The index; `knownN` is the block's known-statement count.
    /// @invariant Heap-free; within one signed core the ids ascend.
    /// @see range, idAt.
    static KnownCoreIndex build(const Memory& mb, ScratchArena& arena);

    /// @brief The half-open entry range of one signed core.
    ///
    /// @details
    /// Binary search for the first entry whose hash is the signed core's and
    /// for the first entry above that hash. The range holds every indexed
    /// statement of that signed core and, on a hash collision, statements of
    /// other cores, all in ascending id order.
    ///
    /// @param core    The core name to read.
    /// @param negated The polarity to read.
    /// @param first   Out: the first entry of the range.
    /// @param end     Out: one past the last entry of the range.
    /// @return Nothing; an absent core gives an empty range.
    /// @invariant Heap-free and read-only.
    /// @see signedCoreHash, idAt.
    void range(StrSpan core, bool negated, int32_t& first, int32_t& end) const;

    /// @brief The known-statement id of one entry.
    ///
    /// @param i The entry, `0 <= i < count` (asserted).
    /// @return The id in `Memory::intKnownStatements`.
    /// @invariant Heap-free and read-only.
    /// @see range.
    int32_t idAt(int32_t i) const;
};

}
