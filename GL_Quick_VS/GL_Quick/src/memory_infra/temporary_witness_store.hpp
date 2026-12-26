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
#include <climits>
#include <cstring>

namespace gl {

/// @brief The algebraic, integration and forced witness constructions supported by disintegration.
/// @details Kind and generation are metadata, independent of token spelling.
enum class TemporaryWitnessKind : uint8_t { Algebra, Integration, Forced };

/// @brief Admission budgets evaluated from expansion-local witness metadata.
/// @details Secondary count is an occurrence count, excluding known recursion
/// products exactly as for permanent names. Generation is independent of text.
struct WitnessAdmissionMetrics {
    int generation;
    int secondaryCount;
};

/// @brief One expansion-local witness slot and its admission state.
/// @details The parent is an earlier slot, or zero for a top-level existence.
/// `parentElement` is the index of the parent existence's element whose
/// expansion contains this slot, or -1 when it is not recorded (a top-level
/// slot). Permanent text is retained only within this expansion's scratch frame.
struct TemporaryWitnessSlot {
    TemporaryWitnessKind kind;
    int generation;
    int32_t parent;
    int32_t structuralPosition;
    int32_t tokenId;
    int32_t permanentId;
    int32_t sourceId;
    int32_t subtreeEnd;
    int32_t integrationDepth;
    int32_t parentElement;
};

/// @brief Own reusable witness placeholders for one disintegration expansion.
///
/// @details Storage lives on the supplied container scratch arena. A distinct
/// context number separates simultaneously active expansions; callers may reuse
/// the context after its frame ends. No operation touches an LB interner or
/// history. Only materialize advances the caller's permanent witness counter.
///
/// @invariant Slot identity and kind come from records, never permanent-name parsing.
/// @see TemporaryWitnessSlot, TemporaryWitnessKind.
class TemporaryWitnessStore {
    DirtyState dirty_ = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> strings_;
    PagedVector<TemporaryWitnessSlot> slots_;
    int32_t context_;

    /// @brief Append the canonical unsigned decimal digits of a nonnegative int32 to @p out.
    /// @details Writes digits most-significant first without a trailing NUL byte.
    /// @param value Nonnegative 32-bit integer value (asserted).
    /// @param out   Caller buffer with room for at least 10 bytes.
    /// @return Number of digits written.
    /// @invariant Pure except for writing @p out; allocates nothing.
    static int32_t writeDecimalInt32(int32_t value, char* out) {
        assert(value >= 0 && "TemporaryWitnessStore::writeDecimalInt32: nonnegative value required");
        char rev[12];
        int32_t n = 0;
        uint32_t u = static_cast<uint32_t>(value);
        do {
            rev[n++] = static_cast<char>('0' + (u % 10u));
            u /= 10u;
        } while (u > 0u);
        for (int32_t i = 0; i < n; ++i) out[i] = rev[n - 1 - i];
        return n;
    }

    /// @brief Parse a canonical nonnegative decimal integer from `[p, end)`.
    /// @details Rejects empty spans, non-digit bytes, leading zeros on multi-digit
    /// numbers, and values exceeding `INT_MAX`.
    /// @param p   Start of digit bytes.
    /// @param len Number of bytes to parse.
    /// @param out Receives the parsed nonnegative integer on success.
    /// @return True iff the bytes form a canonical nonnegative `int32_t`.
    /// @invariant Pure read; allocates nothing.
    static bool parseCanonicalNonNegativeInt32(const char* p, int32_t len, int32_t& out) {
        if (len <= 0 || len > 10) return false;
        if (len > 1 && p[0] == '0') return false;
        uint64_t v = 0;
        for (int32_t i = 0; i < len; ++i) {
            const unsigned char ch = static_cast<unsigned char>(p[i]);
            if (ch < '0' || ch > '9') return false;
            v = v * 10u + static_cast<uint64_t>(ch - '0');
            if (v > static_cast<uint64_t>(INT_MAX)) return false;
        }
        out = static_cast<int32_t>(v);
        return true;
    }

public:
    /// @brief Bind an empty expansion to container scratch storage.
    ///
    /// @details The arena outlives this store and may also hold nested stores.
    /// The context is unique among live expansions whose tokens can meet.
    /// @param arena Container scratch arena, never the string scratch arena.
    /// @param context Nonnegative live expansion identifier.
    /// @return A store with no allocated slots.
    TemporaryWitnessStore(LbArena& arena, int32_t context)
        : strings_(&arena, &dirty_),
          slots_(&arena, &dirty_), context_(context) {
        assert(context >= 0);
    }
    TemporaryWitnessStore(const TemporaryWitnessStore&) = delete;
    TemporaryWitnessStore& operator=(const TemporaryWitnessStore&) = delete;

    /// @brief Append a temporary slot without allocating a permanent witness.
    ///
    /// @details Append order is structural discovery order. The generated token
    /// is an opaque handle; its generation and kind are read from slot metadata.
    /// @param kind Algebra, integration or forced construction.
    /// @param generation Generation carried by the source firing.
    /// @param parent Enclosing slot identifier, or zero at the top level.
    /// @param structuralPosition Stable source traversal position.
    /// @param source Instantiated source existence, when supplied by disintegration.
    /// @param integrationDepth Shared outer-expansion integration assignment.
    /// @param parentElement Index of the parent existence's element whose
    ///        expansion contains the slot, or -1 when not recorded.
    /// @return The new one-based slot identifier.
    int32_t append(TemporaryWitnessKind kind, int generation,
                   int32_t parent, int32_t structuralPosition,
                   StrSpan source = StrSpan(), int32_t integrationDepth = 0,
                   int32_t parentElement = -1) {
        assert(generation >= 0 && structuralPosition >= 0 && integrationDepth >= 0);
        assert(parent >= 0 && parent <= slots_.size());
        assert(parentElement >= -1 && (parent != 0 || parentElement == -1));
        assert(slots_.size() < INT_MAX);
        const int32_t id = slots_.size() + 1;
        char bytes[96];
        std::memcpy(bytes, "__gl_temporary_witness_", 23);
        int32_t len = 23;
        len += writeDecimalInt32(context_, bytes + len);
        bytes[len++] = '_';
        len += writeDecimalInt32(id, bytes + len);
        assert(len > 25 && len < static_cast<int32_t>(sizeof(bytes)));
        const int32_t tokenId = strings_.mint(StrSpan(bytes, len));
        slots_.push_back(TemporaryWitnessSlot{
            kind, generation, parent, structuralPosition, tokenId, 0,
            source.empty() ? 0 : strings_.mint(source), id + 1, integrationDepth, parentElement});
        return id;
    }

    /// @brief Count the slots in structural discovery order.
    /// @details The count changes only when discovery appends a slot.
    /// @return Number of current expansion-local slots.
    int32_t count() const { return slots_.size(); }

    /// @brief Finish recording a witness's recursively expanded subtree.
    /// @details Publication skips an unadmitted subtree in one step using this
    /// exclusive endpoint; no instruction tree persists after the expansion.
    /// @param id One-based slot whose descendants have all been discovered.
    /// @return Void.
    void closeSubtree(int32_t id) {
        TemporaryWitnessSlot value = slot(id);
        value.subtreeEnd = slots_.size() + 1;
        slots_.setAt(id - 1, value);
    }

    /// @brief Read a witness's source existence.
    /// @details The returned view lives until the next mutation of this store.
    /// @param id One-based slot with a recorded disintegration source.
    /// @return The source expression, potentially containing outer temporary slots.
    StrSpan source(int32_t id) const {
        const TemporaryWitnessSlot value = slot(id);
        assert(value.sourceId != 0);
        return strings_.keyAt(value.sourceId);
    }

    /// @brief Read an already materialized witness name.
    /// @details This read allocates nothing and never advances the witness counter.
    /// @param id One-based admitted slot.
    /// @return Its permanent name, valid until the next store mutation.
    StrSpan permanent(int32_t id) const {
        const TemporaryWitnessSlot value = slot(id);
        assert(value.permanentId != 0);
        return strings_.keyAt(value.permanentId);
    }

    /// @brief Read metadata for an expansion-local slot.
    ///
    /// @details Returns a value copy so nested arena growth cannot invalidate it.
    /// @param id One-based slot identifier belonging to this expansion.
    /// @return The slot's complete metadata and materialization state.
    TemporaryWitnessSlot slot(int32_t id) const {
        assert(id > 0 && id <= slots_.size());
        return slots_[id - 1];
    }

    /// @brief Whether a slot below a slot is admitted already.
    ///
    /// @details
    /// A slot is admitted when it has a permanent name (`materialize`,
    /// `materializeAs`). The slots below @p id are the slots of its closed
    /// subtree other than @p id itself (`closeSubtree`): the witnesses of the
    /// existences nested in its source. The admission of such a slot names
    /// every enclosing slot that has no name yet, so an admitted slot below
    /// means that the source of @p id is being unfolded in this expansion. A
    /// refusal of @p id after that would leave an admitted slot below a
    /// refused one (D-1042).
    ///
    /// @param id One-based slot whose subtree has been closed.
    /// @return True iff some slot of the subtree of @p id other than @p id
    ///         has a permanent name.
    /// @invariant Pure read; allocates nothing and names nothing.
    /// @see closeSubtree, materialize, DisintegrationProcessor::disintegrateExpr2.
    bool admittedBelow(int32_t id) const {
        const int32_t end = slot(id).subtreeEnd;
        assert(end > id && end <= slots_.size() + 1 && "admittedBelow: the subtree of the slot is closed");
        for (int32_t below = id + 1; below < end; ++below)
            if (slots_[below - 1].permanentId != 0) return true;
        return false;
    }

    /// @brief Resolve an opaque token in this expansion without minting or hashing.
    ///
    /// @details Fast-rejects any token lacking the `"__gl_temporary_witness_"`
    /// prefix in O(1), then parses `<context>_<id>` directly and verifies both
    /// context equality and active slot bounds `[1, count()]`.
    /// @param token Complete argument token to look up.
    /// @return Its one-based slot identifier, or zero for a nonlocal token.
    /// @invariant Pure read; allocates nothing and performs zero hash probes.
    int32_t lookup(StrSpan token) const {
        if (token.len <= 25 || token.ptr[0] != '_' || token.ptr[1] != '_'
            || std::memcmp(token.ptr, "__gl_temporary_witness_", 23) != 0) {
            return 0;
        }
        int32_t sep = 23;
        while (sep < token.len && token.ptr[sep] != '_') ++sep;
        if (sep == 23 || sep >= token.len - 1) return 0;
        int32_t parsedCtx = -1;
        int32_t parsedId = -1;
        if (!parseCanonicalNonNegativeInt32(token.ptr + 23, sep - 23, parsedCtx)
            || parsedCtx != context_) {
            return 0;
        }
        if (!parseCanonicalNonNegativeInt32(token.ptr + sep + 1, token.len - sep - 1, parsedId)
            || parsedId < 1 || parsedId > slots_.size()) {
            return 0;
        }
        return parsedId;
    }

    /// @brief Read the temporary text used during structural expansion.
    ///
    /// @details The view is valid until this store is mutated or destroyed.
    /// @param id One-based slot identifier.
    /// @return The expansion-local placeholder token.
    StrSpan token(int32_t id) const {
        return strings_.keyAt(slot(id).tokenId);
    }

    /// @brief Allocate the permanent name of an admitted slot exactly once.
    ///
    /// @details Call only after admission and dependency closure authorize the
    /// slot. Repeated calls reuse its name within this expansion. Other scopes
    /// use their own expansion and therefore allocate their own fresh names.
    /// @param id One-based admitted slot identifier.
    /// @param level Owning logic-block level.
    /// @param nextPermanent The LB's monotonic permanent witness counter.
    /// @return The permanent name, valid until this store is mutated or destroyed.
    StrSpan materialize(int32_t id, int level, int& nextPermanent) {
        TemporaryWitnessSlot value = slot(id);
        assert(level >= 0 && nextPermanent >= 0);
        assert(value.parent == 0 || slot(value.parent).permanentId != 0);
        if (value.permanentId == 0) {
            assert(nextPermanent < INT_MAX);
            char bytes[96];
            int32_t len = 0;
            if (value.kind == TemporaryWitnessKind::Algebra) {
                std::memcpy(bytes, "it_", 3);
                len = 3;
                len += writeDecimalInt32(value.generation, bytes + len);
                std::memcpy(bytes + len, "_lev_", 5);
                len += 5;
                len += writeDecimalInt32(level, bytes + len);
                bytes[len++] = '_';
                len += writeDecimalInt32(nextPermanent, bytes + len);
            } else if (value.kind == TemporaryWitnessKind::Forced) {
                std::memcpy(bytes, "force_lev_", 10);
                len = 10;
                len += writeDecimalInt32(level, bytes + len);
                bytes[len++] = '_';
                len += writeDecimalInt32(nextPermanent, bytes + len);
            } else {
                std::memcpy(bytes, "int_", 4);
                len = 4;
                len += writeDecimalInt32(value.integrationDepth, bytes + len);
                std::memcpy(bytes + len, "_lev_", 5);
                len += 5;
                len += writeDecimalInt32(level, bytes + len);
                bytes[len++] = '_';
                len += writeDecimalInt32(nextPermanent, bytes + len);
            }
            assert(len > 0 && len < static_cast<int32_t>(sizeof(bytes)));
            value.permanentId = strings_.mint(StrSpan(bytes, len));
            slots_.setAt(id - 1, value);
            ++nextPermanent;
        }
        return strings_.keyAt(value.permanentId);
    }

    /// @brief Give a slot a permanent name minted earlier, without drawing a
    ///        new one (D-481).
    ///
    /// @details
    /// A passed integration trial admits at its parent scope the witnesses it
    /// minted when it opened, under the same names. The promotion expands the
    /// source again and hands each listed slot its recorded name here instead
    /// of `materialize`; the LB's permanent counter is untouched, because the
    /// name was counted when it was first minted.
    ///
    /// @param id   One-based slot identifier; its enclosing slot already has a
    ///             permanent name, it has none yet.
    /// @param name The recorded permanent name (non-empty).
    /// @return The permanent name, valid until this store is mutated or destroyed.
    /// @see materialize, DisintegrationProcessor::disintegrateExpr2.
    StrSpan materializeAs(int32_t id, StrSpan name) {
        TemporaryWitnessSlot value = slot(id);
        assert(name.len > 0 && "materializeAs: a recorded name is non-empty");
        assert(value.parent == 0 || slot(value.parent).permanentId != 0);
        assert(value.permanentId == 0 && "materializeAs: a slot is named once");
        value.permanentId = strings_.mint(name);
        slots_.setAt(id - 1, value);
        return strings_.keyAt(value.permanentId);
    }
};

} // namespace gl
