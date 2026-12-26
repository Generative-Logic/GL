/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include "../memory.hpp"

namespace gl {

/// @brief One finished integration-scope goal group queued for deferred promotion.
///
/// @details
/// Holds the `NameMap` id of the goal group (@p groupId) together with the decoded-lexicographically
/// sorted list of first-finished premise scope ids (@p finished[0..finishedN-1]) ready for
/// `StatementMemory::drainPendingIntScopeGroups` after the caller exits any in-flight
/// `addStatementNoPromote`, `applyEquivalenceClassToNegatedEqualityCore`, or
/// `expandCanonicalCompactNoPromote` pass.
struct PendingIntGroup {
    NameId groupId = 0;
    NameId finished[64]{};
    int32_t finishedN = 0;
};

/// @brief Fixed-capacity FIFO queue of finished integration-scope goal groups.
///
/// @details
/// Used to break the `addStatement <-> finishIntScope <-> promoteIntScope <-> expandCanonicalCompact`
/// mutual-recursion cycle without heap allocation. Enqueueing occurs inside `recordIntScopeFinish`;
/// draining occurs exclusively at top-level wrappers (`addStatement`,
/// `applyEquivalenceClassToNegatedEquality`, and `expandCanonicalCompact`).
///
/// @invariant Fixed inline storage (`kCap = 16`); overflow or underflow asserts immediately (Rule 19);
///            zero heap allocation (Rule 28).
struct PendingIntGroupQueue {
    static constexpr int32_t kCap = 16;
    PendingIntGroup items[kCap]{};
    int32_t head = 0;
    int32_t count = 0;

    /// @brief Return whether all queued groups have been popped.
    /// @details Checks whether zero finished integration-scope goal groups remain pending in the ring buffer.
    /// @return True iff `count == 0`.
    bool empty() const noexcept { return count == 0; }

    /// @brief Append a finished goal group to the tail of the circular queue.
    /// @details Asserts spare capacity (`count < kCap`) and valid premise count (`2..64`), writes @p group into `items[(head + count) % kCap]`, and increments `count`.
    /// @param group Finished group record (`group.finishedN >= 2` and `<= 64`).
    /// @return Void.
    /// @invariant Asserts queue capacity (`count < kCap`).
    void push(const PendingIntGroup& group) noexcept {
        assert(count < kCap && "PendingIntGroupQueue: queued group count exceeds kCap");
        assert(group.finishedN >= 2 && group.finishedN <= 64
            && "PendingIntGroupQueue: finished premise count out of bounds");
        items[(head + count) % kCap] = group;
        ++count;
    }

    /// @brief Pop and return the oldest queued goal group in FIFO order.
    /// @details Asserts a non-empty queue (`!empty()`), copies the front entry at `items[head]`, advances `head` modulo `kCap`, and decrements `count`.
    /// @return Copy of the front `PendingIntGroup`.
    /// @invariant Asserts `!empty()`.
    PendingIntGroup popFront() noexcept {
        assert(!empty() && "PendingIntGroupQueue: popFront on empty queue");
        const PendingIntGroup front = items[head];
        head = (head + 1) % kCap;
        --count;
        return front;
    }
};

/// @brief One negated-equality expansion scope emitted by `inductionGoalExit` during registration.
///
/// @details
/// When `addStatementForNegatedEquality` registers a negated equality inside a child frame pushed
/// by `inductionGoalExit`, that root scope is recorded here rather than re-entering
/// `applyEquivalenceClassToNegatedEqualityCore` recursively. The caller pushes these scopes onto its
/// explicit `Frame` stack in reverse order so depth-first expansion order matches recursion.
struct PendingNegEqExit {
    NameId exprId = 0;
    NameId scopeId = 0;
    int levels[256]{};
    int32_t levelCount = 0;
};

/// @brief Fixed-capacity LIFO-friendly list of `inductionGoalExit` scopes needing negated-equality expansion.
///
/// @details
/// Passed to `StatementMemory::addStatementForNegatedEquality` so `EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore`
/// captures both the primary frame's `negatedExpansionReady` flag and any exited root scopes without
/// static or dynamic cycle back edges.
///
/// @invariant Fixed inline storage (`kCap = 8`); overflow asserts immediately (Rule 19); zero heap allocation (Rule 28).
struct PendingNegEqExitQueue {
    static constexpr int32_t kCap = 8;
    PendingNegEqExit items[kCap]{};
    int32_t count = 0;

    /// @brief Record one exited expression/scope pair with its supporting derivation level run.
    /// @details Asserts capacity (`count < kCap`), non-zero @p exprId and @p scopeId, and valid level bounds (`0..256` with non-null @p lv when `lvCount > 0`), then copies the entry into `items[count++]`.
    /// @param exprId  Canonical expression `NameId` in `memoryBlock.nameMap`.
    /// @param scopeId Validity scope `NameId` where the negated equality was registered.
    /// @param lv      Supporting derivation levels array (nullable iff `lvCount == 0`).
    /// @param lvCount Number of entries in @p lv (`0..256`).
    /// @return Void.
    /// @invariant Asserts `count < kCap`, non-zero ids, `lvCount == 0 || lv != nullptr`, and `0 <= lvCount <= 256`.
    void push(NameId exprId, NameId scopeId, const int* lv, int32_t lvCount) noexcept {
        assert(count < kCap && "PendingNegEqExitQueue: exit nesting exceeds kCap");
        assert(exprId != 0 && "PendingNegEqExitQueue: exprId must be non-zero");
        assert(scopeId != 0 && "PendingNegEqExitQueue: scopeId must be non-zero");
        assert(lvCount >= 0 && lvCount <= 256 && "PendingNegEqExitQueue: levelCount out of bounds");
        assert((lvCount == 0 || lv != nullptr) && "PendingNegEqExitQueue: lv must be non-null when lvCount > 0");
        PendingNegEqExit& slot = items[count++];
        slot.exprId = exprId;
        slot.scopeId = scopeId;
        slot.levelCount = lvCount;
        if (lvCount > 0) std::copy(lv, lv + lvCount, slot.levels);
    }
};

} // namespace gl
