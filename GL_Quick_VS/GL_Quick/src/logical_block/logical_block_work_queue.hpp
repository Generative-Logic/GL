/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../proof/worker_context.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace gl {

class LogicalBlockWorkQueue;

/// @brief Maximum worker-slot count supported by the active work-queue slot table.
constexpr unsigned kMaxWorkQueueSlots = 256;

/// @brief Return the caller's per-worker work-queue scratch arena.
///
/// @details
/// Resolves `WorkerContext::coreId()` when running on a pooled prover worker,
/// or falls back to the reserved single-threaded slot
/// `workQueueScratchArenas().slotCount() - 1` when `coreId() < 0`. Requires
/// `workQueueScratchArenas()` to have been initialized alongside
/// `genScratchArenas()`.
///
/// @return Reference to the calling worker slot's dedicated `ScratchArena`.
/// @invariant `workQueueScratchArenas().initialized()` is true; returned arena
///            belongs exclusively to the calling thread.
/// @see workQueueScratchArenas, activeWorkQueueSlot, LogicalBlockWorkQueue.
inline ScratchArena& workerWorkQueueScratch() {
    assert(workQueueScratchArenas().initialized()
        && "workerWorkQueueScratch: workQueueScratchArenas not initialized");
    const int cid = gl::WorkerContext::coreId();
    const unsigned slot = cid >= 0
        ? static_cast<unsigned>(cid)
        : workQueueScratchArenas().slotCount() - 1;
    assert(slot < workQueueScratchArenas().slotCount()
        && "workerWorkQueueScratch: worker slot exceeds initialized registry");
    return workQueueScratchArenas().forSlot(slot);
}

/// @brief Return the caller's per-worker active work-queue pointer slot.
///
/// @details
/// Maintains one `LogicalBlockWorkQueue*` pointer per worker slot (plus the
/// reserved single-threaded slot) in a fixed-capacity static table with zero
/// heap allocation. Inner `NoDrain` routines push deferred tasks through this
/// slot without threading an extra parameter through non-SCC intermediate
/// helpers.
///
/// @return Mutable reference to the calling slot's active queue pointer.
/// @invariant Resolved slot index is strictly less than `kMaxWorkQueueSlots`.
/// @see ActiveWorkQueueGuard, LogicalBlockWorkQueue, StatementMemory::drainWorkQueue.
inline LogicalBlockWorkQueue*& activeWorkQueueSlot() {
    static LogicalBlockWorkQueue* slots[kMaxWorkQueueSlots] = {};
    const int cid = gl::WorkerContext::coreId();
    unsigned slot = kMaxWorkQueueSlots - 1;
    if (workQueueScratchArenas().initialized()) {
        slot = cid >= 0
            ? static_cast<unsigned>(cid)
            : workQueueScratchArenas().slotCount() - 1;
    } else if (cid >= 0) {
        slot = static_cast<unsigned>(cid);
    }
    assert(slot < kMaxWorkQueueSlots
        && "activeWorkQueueSlot: worker slot exceeds kMaxWorkQueueSlots");
    return slots[slot];
}

/// @brief Flat POD work item stored in `LogicalBlockWorkQueue`.
///
/// @details
/// Represents a deferred `StatementMemory::addExprToMemoryBlockNoDrain` task.
/// All referenced spans, integer runs, and origin dependency arrays live inside
/// the owning `LogicalBlockWorkQueue`'s dedicated `ScratchArena` until the queue
/// finishes draining.
struct LogicalBlockWorkItem {
    Memory* mb;
    StrSpan expr;
    int flag;
    int status;
    const int* levels;
    int32_t levelCount;
    TransientOrigin origin;
    int numToStop;
    int maxNumber;
    StrSpan validityName;
    bool doNotDisintegrate;
    bool allowOrDisintegration;
    bool integrationPremise;
    bool conjecturePremise;
};

static_assert(std::is_trivially_copyable<LogicalBlockWorkItem>::value,
    "LogicalBlockWorkItem must remain trivially copyable for PagedVector storage");

/// @brief Heap-free iterative LIFO worklist with exact DFS-preorder suffix reversal.
///
/// @details
/// Holds deferred `AddExpr` (`StatementMemory::addExprToMemoryBlockNoDrain`)
/// tasks pushed from inside Tier-2 `NoDrain` calls. Every payload (strings,
/// integer runs, and `OriginDep` arrays) is deep-copied onto a caller-bound
/// `ScratchArena` (defaulting to `workerWorkQueueScratch()`) and reclaimed when
/// the queue destructs.
///
/// To preserve exact depth-first execution order under an iterative loop, the
/// drainer snapshots `base = queue.size()` before running an item, appends child
/// pushes at `[base, queue.size())`, and calls `reverseSuffix(base)` before
/// popping the next item from the back of the `PagedVector`.
///
/// @invariant `items_.empty()` holds at destruction (asserted); zero prover heap.
/// @see ActiveWorkQueueGuard, StatementMemory::drainWorkQueue.
class LogicalBlockWorkQueue {
public:
    /// @brief Construct an empty worklist bound to a dedicated scratch arena.
    ///
    /// @details
    /// Captures the arena's current `Mark` so destruction restores the byte-bump
    /// cursor cleanly after clearing the `PagedVector`.
    ///
    /// @param arena Scratch arena hosting queued items and copied payloads.
    explicit LogicalBlockWorkQueue(ScratchArena& arena = workerWorkQueueScratch())
        : arena_(arena), mark_(arena_.mark()), items_(&arena_, &dirty_) {}

    LogicalBlockWorkQueue(const LogicalBlockWorkQueue&) = delete;
    LogicalBlockWorkQueue& operator=(const LogicalBlockWorkQueue&) = delete;

    /// @brief Verify all queued tasks were drained and reclaim arena storage.
    ///
    /// @details
    /// Asserts that `items_.empty()` so un-drained deferred work can never be
    /// silently dropped (Rule 19), frees `items_` pages, and rewinds the arena
    /// byte cursor to the construction mark.
    ~LogicalBlockWorkQueue() {
        assert(items_.empty() && "LogicalBlockWorkQueue destroyed with undrained items");
        items_.clear();
        arena_.rewind(mark_);
    }

    /// @brief Copy a `StrSpan` payload into queue-owned arena bytes.
    ///
    /// @details
    /// Empty spans preserve null vs empty pointer identity with zero allocation;
    /// non-empty spans allocate exact byte count from `arena_` and `memcpy`.
    ///
    /// @param src Source string view.
    /// @return Arena-backed `StrSpan` valid until this queue is destroyed.
    StrSpan copySpan(StrSpan src) {
        if (src.len == 0) {
            return src.ptr == nullptr ? StrSpan() : StrSpan("", 0);
        }
        assert(src.ptr != nullptr && "LogicalBlockWorkQueue::copySpan: non-empty span has null ptr");
        char* dst = arena_.allocBytes(src.len);
        std::memcpy(dst, src.ptr, static_cast<std::size_t>(src.len));
        return StrSpan(dst, src.len);
    }

    /// @brief Enqueue a deferred `StatementMemory::addExprToMemoryBlockNoDrain` task.
    ///
    /// @details
    /// Deep-copies `expr`, `levels`, `origin` (tag, flags, and dependency spans),
    /// and `validityName` onto the queue arena before appending the item.
    ///
    /// @param mb                    Target logic block.
    /// @param expr                  Expression text to admit.
    /// @param flag                  Legacy statement flag passed to door (`-1`).
    /// @param status                Admission status (`0` local/premise, `2` goal, etc.).
    /// @param levels                Derivation level array (nullable when `levelCount == 0`).
    /// @param levelCount            Number of entries in @p levels.
    /// @param origin                Origin carrier to record on emission.
    /// @param numToStop             Early-stop threshold passed to door (`-1`).
    /// @param maxNumber             Secondary-variable bound passed to door (`-1`).
    /// @param validityName          Target validity scope spelling.
    /// @param doNotDisintegrate     Disintegration suppression flag.
    /// @param allowOrDisintegration OR disintegration permission flag.
    /// @param integrationPremise    Whether the deposit is an integration premise.
    /// @param conjecturePremise     Whether the deposit is a conjecture premise.
    /// @return Nothing.
    void pushAddExpr(Memory* mb, StrSpan expr, int flag, int status,
                     const int* levels, int32_t levelCount, const TransientOrigin& origin,
                     int numToStop, int maxNumber, StrSpan validityName,
                     bool doNotDisintegrate, bool allowOrDisintegration = false,
                     bool integrationPremise = false, bool conjecturePremise = false) {
        assert(mb != nullptr && "LogicalBlockWorkQueue::pushAddExpr: null Memory");
        LogicalBlockWorkItem item{};
        item.mb = mb;
        item.expr = copySpan(expr);
        item.flag = flag;
        item.status = status;
        item.levels = copyIntArray(levels, levelCount);
        item.levelCount = levelCount;
        item.origin = copyOrigin(origin);
        item.numToStop = numToStop;
        item.maxNumber = maxNumber;
        item.validityName = copySpan(validityName);
        item.doNotDisintegrate = doNotDisintegrate;
        item.allowOrDisintegration = allowOrDisintegration;
        item.integrationPremise = integrationPremise;
        item.conjecturePremise = conjecturePremise;
        items_.push_back(item);
    }

    /// @brief Return the number of pending items currently in the worklist.
    ///
    /// @details
    /// Used by the iterative drainer to capture `base = q.size()` before running
    /// an item so newly appended child tasks can be reversed to DFS order.
    ///
    /// @return Number of queued `LogicalBlockWorkItem` entries.
    int32_t size() const { return items_.size(); }

    /// @brief Report whether the worklist contains no pending items.
    ///
    /// @details
    /// Checked by `drainWorkQueue` loop termination and `~LogicalBlockWorkQueue`.
    ///
    /// @return `true` iff `size() == 0`.
    bool empty() const { return items_.size() == 0; }

    /// @brief Reverse the appended suffix `[base, size())` in place.
    ///
    /// @details
    /// Since `pushAddExpr` appends pushed children in left-to-right execution order and
    /// `popBack` pops from the tail, reversing `[base, size())` after each step
    /// makes subsequent `popBack` calls visit children in exact left-to-right DFS
    /// preorder before any older sibling on the stack.
    ///
    /// @param base Start index of the newly pushed suffix (`0 <= base <= size()`).
    /// @return Nothing.
    void reverseSuffix(int32_t base) {
        assert(base >= 0 && base <= items_.size()
            && "LogicalBlockWorkQueue::reverseSuffix: invalid base index");
        int32_t lo = base;
        int32_t hi = items_.size() - 1;
        while (lo < hi) {
            const LogicalBlockWorkItem tmp = items_[lo];
            items_.setAt(lo, items_[hi]);
            items_.setAt(hi, tmp);
            ++lo;
            --hi;
        }
    }

    /// @brief Pop and return the next work item from the tail of the worklist.
    ///
    /// @details
    /// Reads the tail element by value and shrinks `items_` via `truncate`,
    /// preserving all arena-copied payload bytes referenced inside the returned
    /// `LogicalBlockWorkItem` until the queue destructs.
    ///
    /// @return Copy of the popped tail `LogicalBlockWorkItem`.
    /// @invariant Requires `!empty()` (asserted).
    LogicalBlockWorkItem popBack() {
        assert(!items_.empty() && "LogicalBlockWorkQueue::popBack on empty queue");
        const int32_t last = items_.size() - 1;
        const LogicalBlockWorkItem item = items_[last];
        items_.truncate(last);
        return item;
    }

private:
    /// @brief Copy an integer derivation-level run into queue-owned arena storage.
    ///
    /// @details
    /// Returns `nullptr` immediately when @p count is zero; otherwise asserts a
    /// non-null pointer and copies `count * sizeof(int)` aligned bytes onto `arena_`.
    ///
    /// @param src   Source integer array (nullable only when @p count is 0).
    /// @param count Non-negative element count.
    /// @return Arena-backed integer pointer valid until this queue is destroyed.
    /// @invariant `count >= 0` holds and positive counts require `src != nullptr` (asserted).
    const int* copyIntArray(const int* src, int32_t count) {
        assert(count >= 0 && "LogicalBlockWorkQueue::copyIntArray: negative count");
        if (count == 0) return nullptr;
        assert(src != nullptr && "LogicalBlockWorkQueue::copyIntArray: non-empty array has null ptr");
        const int32_t bytes = count * static_cast<int32_t>(sizeof(int));
        int* dst = reinterpret_cast<int*>(arena_.resolve(
            arena_.alloc(bytes, static_cast<int32_t>(alignof(int)))));
        std::memcpy(dst, src, static_cast<std::size_t>(bytes));
        return dst;
    }

    /// @brief Deep-copy a `TransientOrigin` descriptor and its dependency spans onto `arena_`.
    ///
    /// @details
    /// Preserves `present`, `tag`, and `alreadyStored`, clears `deps`/`depN` when
    /// inactive or empty, and copies every `(original, validity)` pair in
    /// `src.deps[0..src.depN)` into queue-owned storage.
    ///
    /// @param src Source origin record from caller scratch/stack frames.
    /// @return Isolated `TransientOrigin` valid until this queue is destroyed.
    /// @invariant `src.depN >= 0` holds and positive `depN` when present requires non-null `src.deps` (asserted).
    TransientOrigin copyOrigin(const TransientOrigin& src) {
        TransientOrigin out = src;
        assert(src.depN >= 0 && "LogicalBlockWorkQueue::copyOrigin: negative depN");
        if (!src.present || src.depN == 0) {
            out.deps = nullptr;
            out.depN = 0;
            return out;
        }
        assert(src.deps != nullptr && "LogicalBlockWorkQueue::copyOrigin: present origin with depN > 0 has null deps");
        const int32_t bytes = src.depN * static_cast<int32_t>(sizeof(OriginDep));
        OriginDep* dst = reinterpret_cast<OriginDep*>(arena_.resolve(
            arena_.alloc(bytes, static_cast<int32_t>(alignof(OriginDep)))));
        for (int32_t i = 0; i < src.depN; ++i) {
            dst[i].original = copySpan(src.deps[i].original);
            dst[i].validity = copySpan(src.deps[i].validity);
        }
        out.deps = dst;
        return out;
    }

    ScratchArena& arena_;
    LbArena::Mark mark_;
    DirtyState dirty_ = DirtyState::Clean;
    PagedVector<LogicalBlockWorkItem> items_;
};

/// @brief RAII scope guard binding a `LogicalBlockWorkQueue` to `activeWorkQueueSlot()`.
///
/// @details
/// Asserts that no work queue is already bound on the calling worker slot at
/// entry, preventing accidental nested Tier-4 re-entry that could drop or reorder
/// outer deferred work (Rule 19), and cleanly restores the slot to `nullptr` at
/// exit.
///
/// @invariant `activeWorkQueueSlot() == nullptr` before construction and after destruction.
/// @see activeWorkQueueSlot, LogicalBlockWorkQueue.
struct ActiveWorkQueueGuard {
    /// @brief Bind @p queue onto the calling worker's active work-queue slot.
    ///
    /// @details
    /// Requires the slot to be vacant (`nullptr`) so nested Tier-4 entry fails
    /// loudly at its origin.
    ///
    /// @param queue Queue instance that remains live for this guard's lifetime.
    explicit ActiveWorkQueueGuard(LogicalBlockWorkQueue& queue) {
        LogicalBlockWorkQueue*& slot = activeWorkQueueSlot();
        assert(slot == nullptr
            && "ActiveWorkQueueGuard: nested Tier-4 wrapper entered while a work queue is active");
        slot = &queue;
    }

    ActiveWorkQueueGuard(const ActiveWorkQueueGuard&) = delete;
    ActiveWorkQueueGuard& operator=(const ActiveWorkQueueGuard&) = delete;

    /// @brief Release the calling worker's active work-queue slot.
    ///
    /// @details
    /// Verifies the slot remained bound and clears it to `nullptr`.
    ~ActiveWorkQueueGuard() {
        LogicalBlockWorkQueue*& slot = activeWorkQueueSlot();
        assert(slot != nullptr && "ActiveWorkQueueGuard: slot cleared prematurely");
        slot = nullptr;
    }
};

} // namespace gl
