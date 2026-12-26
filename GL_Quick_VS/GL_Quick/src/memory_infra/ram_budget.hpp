/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace gl {

    /// @brief Pool identity used for the per-pool split of a `RamBudget`.
    ///
    /// @details
    /// Mirrors `PoolKind` (`global_memory_manager.hpp`) without including it,
    /// so the budget stays a leaf component. The numeric values match
    /// `PoolKind`'s declaration order; `GlobalMemoryManager` converts with a
    /// `static_cast` and a `static_assert` keeps the two in step.
    enum class RamBudgetPool : uint8_t { Main, Persistent, Mail, Lb, Run };

    /// @brief Number of `RamBudgetPool` values.
    constexpr int kRamBudgetPoolCount = 5;

    /// @brief One RAM limit shared by every static memory pool of a process.
    ///
    /// @details
    /// The run setting "RAM limit" bounds the bytes all five static pools
    /// (main, persistent, mail, LB-body, contiguous-run) hold
    /// committed at one time: granted blocks and returned blocks that keep
    /// their backing alike. Every pool reserves its own address space, large
    /// enough never to fill before the budget does, and charges each block
    /// here before it commits it (`tryReserve`); a decommit refunds it
    /// (`release`). A returned block that stays committed stays charged, and
    /// its re-grant needs no new charge. The budget is therefore the only RAM
    /// capacity a production pool has, and it bounds the memory the pools
    /// really hold.
    ///
    /// The working-set pager reads the budget (through
    /// `GlobalMemoryManager::freeBlocks`) as its free memory, so the growth of
    /// a never-deloaded pool makes it move logic blocks to SSD earlier.
    /// Relief before a charge lives here too (`relieveBeforeReserve`): every
    /// pool attaches an idle trimmer, which decommits the committed blocks
    /// nobody holds. A charge that does not fit first runs the other pools'
    /// trimmers; a charge that would leave less than the valve's floor free
    /// then runs the pressure valve, which evicts one idle logic block, whose
    /// blocks the trimmers then return.
    ///
    /// A charge that still finds no room is genuine RAM exhaustion: the caller
    /// asserts with the "RAM exhausted" message (Rule 19). No grant waits.
    ///
    /// Counters are atomics; `tryReserve` is a compare-and-swap loop, so the
    /// budget never passes its limit under concurrent charges. The valve is
    /// copied under a mutex and called outside it; the trimmers run under it
    /// and take only their own pool's mutex.
    ///
    /// @invariant `usedBytes() <= limitBytes()` at every instant.
    /// @invariant `usedBytes()` equals the sum of `usedBytes(pool)`.
    /// @invariant A production pool's charge equals its committed blocks.
    /// @see `GlobalMemoryManager::freeBlocks`, `ramBudget`,
    ///      `configuredRamLimitBytes`.
    class RamBudget {
    public:
        /// @brief Default RAM limit when no run setting is present: 16 GiB.
        static constexpr int64_t kDefaultLimitBytes = int64_t(16) << 30;

        /// @brief Build a budget with the default limit.
        ///
        /// @details
        /// The process instance starts at `kDefaultLimitBytes`; the `Prover`
        /// constructor configures the run's limit before any pool reserves.
        RamBudget();

        /// @brief Build a budget with an explicit limit.
        ///
        /// @details
        /// Unit tests build private budgets with small limits and attach them
        /// to private `GlobalMemoryManager` instances.
        ///
        /// @param limitBytes Positive byte limit.
        explicit RamBudget(int64_t limitBytes);

        RamBudget(const RamBudget&) = delete;
        RamBudget& operator=(const RamBudget&) = delete;

        /// @brief Set the limit of a budget that holds nothing yet, or confirm
        ///        the limit it already has.
        ///
        /// @details
        /// One process runs one batch with one limit. A repeated call with the
        /// same value is a defined no-op (a process may construct several
        /// `Prover`s); a different value asserts once anything is reserved.
        ///
        /// @param limitBytes Positive byte limit.
        void configure(int64_t limitBytes);

        /// @brief The configured limit.
        /// @details The run's RAM limit (`configure`); every charge is checked
        ///          against it.
        /// @return Bytes.
        int64_t limitBytes() const;

        /// @brief Bytes committed now across every pool.
        /// @return Bytes in `[0, limitBytes()]`.
        int64_t usedBytes() const;

        /// @brief Bytes committed now by one pool.
        /// @param pool The pool.
        /// @return Bytes.
        int64_t usedBytes(RamBudgetPool pool) const;

        /// @brief Highest `usedBytes()` seen.
        /// @return Bytes.
        int64_t peakUsedBytes() const;

        /// @brief Bytes still committable: `limitBytes() - usedBytes()`.
        /// @return Bytes, never negative.
        int64_t freeBytes() const;

        /// @brief Charge blocks about to be committed if they fit the limit.
        ///
        /// @details
        /// Compare-and-swap loop; on success the pool's share and the peak
        /// move too. A `false` return is the defined "no room" answer the
        /// caller turns into the "RAM exhausted" assert.
        ///
        /// @param bytes Positive bytes about to be committed.
        /// @param pool  The committing pool.
        /// @return `true` when charged, `false` when it would pass the limit.
        bool tryReserve(int64_t bytes, RamBudgetPool pool);

        /// @brief Refund decommitted blocks.
        /// @details Lowers the pool's share and the total; a pool never returns
        ///          more than it holds (asserted).
        /// @param bytes Positive bytes decommitted.
        /// @param pool  The pool that committed them.
        /// @return Nothing.
        void release(int64_t bytes, RamBudgetPool pool);

        /// @brief Install (or clear) the grant-time pressure valve.
        ///
        /// @details
        /// The valve evicts at most one idle logic block and reports whether
        /// it did. The floor is in bytes: a grant that would leave fewer free
        /// bytes than the floor runs the valve first.
        ///
        /// @param valve             Relief call; empty clears both valves.
        /// @param floorBytes        Free bytes a grant must leave; >= 1 with a valve.
        /// @param emergencyFallback Optional last-resort relief call invoked only
        ///                          when `room() < bytes` and `valve` has no
        ///                          more victims (never runs for floor-only
        ///                          deficits).
        void setPressureValve(std::function<bool()> valve, int64_t floorBytes,
                              std::function<bool()> emergencyFallback = nullptr);

        /// @brief Attach a pool's idle trimmer and its idle-bytes probe.
        ///
        /// @details
        /// The trimmer decommits the pool's committed blocks that nobody holds
        /// and refunds them here; it returns the bytes it decommitted. The
        /// probe reports those idle bytes without taking the pool's mutex (a
        /// relaxed copy the pool keeps current), for `idleBytesExcept` and the
        /// relief. A pool attaches once, when it is initialized with this
        /// budget, and must outlive every later charge on the budget.
        ///
        /// @param owner     The pool (identity only, compared in
        ///                  `relieveBeforeReserve` and `idleBytesExcept`).
        /// @param trimmer   The trim call.
        /// @param idleBytes The pool's idle committed bytes, lock-free.
        /// @return Nothing.
        void attachIdleTrimmer(const void* owner, std::function<int64_t()> trimmer,
                               std::function<int64_t()> idleBytes);

        /// @brief Idle committed bytes of every attached pool but one.
        ///
        /// @details
        /// Bytes that are charged but held by nobody: the next relief trims
        /// them before it evicts anything, so a pool's free-memory answer
        /// (`GlobalMemoryManager::freeBlocks`) counts them as free. Each
        /// pool's value is its probe's relaxed copy, so the sum is a hint, not
        /// a charge.
        ///
        /// @param requester The pool left out, or null for every pool.
        /// @return Bytes, never negative.
        int64_t idleBytesExcept(const void* requester) const;

        /// @brief Idle committed bytes of one attached pool.
        /// @details The probe of `owner`, read under `valveMutex_`; 0 for an
        ///          owner that attached no trimmer (null, or a pool without a
        ///          budget).
        /// @param owner The pool.
        /// @return Bytes, never negative.
        int64_t idleBytesOf(const void* owner) const;

        /// @brief Suppress the OOM emergency in-window fallback on the current
        ///        thread for the lifetime of this guard.
        ///
        /// @details
        /// Background steward prefetch loads run on executor threads and must
        /// never invoke `emergencyFallback` (`pickVictimInsideWindow`) to evict
        /// another in-window block to make room for a speculative reload.
        /// Nesting-safe via a thread-local depth counter; restores on scope exit.
        class SuppressEmergencyFallbackScope {
        public:
            /// @brief Increment the thread-local emergency-fallback suppression
            ///        depth on entry.
            ///
            /// @details Nested guards accumulate so inner suppression never
            ///          clears an outer guard prematurely.
            /// @return Nothing.
            SuppressEmergencyFallbackScope();

            /// @brief Restore the thread-local emergency-fallback suppression
            ///        depth on exit.
            ///
            /// @details Asserts the depth is positive before decrementing.
            /// @return Nothing.
            ~SuppressEmergencyFallbackScope();

            SuppressEmergencyFallbackScope(const SuppressEmergencyFallbackScope&) = delete;
            SuppressEmergencyFallbackScope& operator=(const SuppressEmergencyFallbackScope&) = delete;
        };

        /// @brief Whether the current thread suppresses `emergencyFallback`.
        ///
        /// @details Reads the thread-local depth maintained by
        ///          `SuppressEmergencyFallbackScope`.
        /// @return `true` inside at least one `SuppressEmergencyFallbackScope`.
        static bool isEmergencyFallbackSuppressed();

        /// @brief Whether the current thread is executing inside
        ///        `relieveBeforeReserve`.
        ///
        /// @details
        /// Reads the thread-local relief guard maintained by
        /// `relieveBeforeReserve`. Nested relief returns `false` without
        /// trimming other pools, so callers such as the steward's eviction path
        /// skip optional allocations on `lbMemory()` whenever this returns
        /// `true` and fall straight through to raw SSD eviction.
        ///
        /// @return `true` while `relieveBeforeReserve` is active on this thread.
        static bool inRelief();

        /// @brief Make room before a charge of `bytes`.
        ///
        /// @details
        /// Nothing runs while the charge leaves the valve's floor free (or,
        /// without a valve, while it fits) — returning `true` immediately so a
        /// caller whose `tryReserve` loses a concurrent race to another thread
        /// retries relief instead of assuming exhaustion. Otherwise the idle
        /// trimmers run first, except the requester's own when it names itself
        /// (a pool whose grants reuse its idle committed blocks before
        /// committing new ones gains nothing from trimming them). If the floor
        /// is still not met, the valve runs once (one relief per charge, the
        /// throttle that keeps growth at the eviction rate) and the trimmers
        /// return what it freed; while the charge does not fit at all, the
        /// valve keeps running as long as it frees memory. Memory the valve
        /// returns to the requester itself counts as room: an evicted logic
        /// block's blocks land in the main pool's recycle queue, committed and
        /// charged, where the requester's grant reuses them (its caller
        /// measures the grant again). A call made from inside the relief
        /// returns `false` at once (the valve's own grants are part of its
        /// relief and must not re-enter).
        ///
        /// @param bytes     Positive bytes about to be charged.
        /// @param requester The pool whose trimmer is skipped, or null to run
        ///                  every trimmer.
        /// @return `true` when free headroom already cleared the floor/need
        ///         without invoking relief, OR when trimming or the valve freed
        ///         at least one block/byte; `false` when nested in relief or
        ///         neither trimming nor the valve made any progress.
        bool relieveBeforeReserve(int64_t bytes, const void* requester);

    private:
        std::atomic<int64_t> limit_;
        std::atomic<int64_t> used_{ 0 };
        std::atomic<int64_t> peak_{ 0 };
        std::atomic<int64_t> perPool_[kRamBudgetPoolCount]{};
        /// @brief Run every attached trimmer except the requester's.
        /// @details Under `valveMutex_`; each trimmer takes only its own pool's
        ///          mutex.
        /// @param requester The pool to skip, or null.
        /// @return Bytes decommitted.
        int64_t trimIdle(const void* requester);

        /// @brief One attached idle trimmer.
        struct IdleTrimmer {
            const void* owner;
            std::function<int64_t()> trim;
            std::function<int64_t()> idleBytes;
        };

        mutable std::mutex valveMutex_;
        std::function<bool()> valve_;
        std::function<bool()> emergencyFallback_;
        std::atomic<int64_t> floorBytes_{ -1 };
        std::vector<IdleTrimmer> trimmers_;
    };

    /// @brief The process-wide budget every production pool charges.
    ///
    /// @details
    /// Function-local static; its limit is set by `Prover` construction from
    /// `configuredRamLimitBytes()` before the pools are initialized.
    ///
    /// @return The process budget.
    RamBudget& ramBudget();

    /// @brief Whether decimal text names a usable memory limit in bytes.
    ///
    /// @details
    /// Accepts only decimal digits forming a positive whole number of MiB no
    /// larger than 2^46 bytes (64 TiB), so every pool block size divides it
    /// and doubling it cannot overflow. Shared by the asserting environment
    /// readers and their rejection tests.
    ///
    /// @param text Decimal text; may be empty.
    /// @return `true` exactly for a valid limit.
    bool isValidMemoryLimitText(const char* text);

    /// @brief Parse a limit text that `isValidMemoryLimitText` accepted.
    /// @param text Valid decimal text (asserted).
    /// @return The limit in bytes.
    int64_t parseMemoryLimitText(const char* text);

    /// @brief The run's RAM limit: `GL_RAM_LIMIT_BYTES`, else the default.
    ///
    /// @details
    /// `main.py` exports the run setting "RAM limit" as a byte count. An
    /// absent variable selects `RamBudget::kDefaultLimitBytes` (unit tests,
    /// direct tool modes); a malformed value asserts.
    ///
    /// @return Bytes.
    int64_t configuredRamLimitBytes();

    /// @brief Read one memory-limit environment variable.
    ///
    /// @details
    /// The shared door of `configuredRamLimitBytes` and
    /// `configuredSsdDeloadLimitBytes`: an absent variable selects
    /// `defaultBytes`, a present one must pass `isValidMemoryLimitText`
    /// (asserted — a malformed run setting stops the batch at start).
    ///
    /// @param name         Environment variable name.
    /// @param defaultBytes Positive default.
    /// @return Bytes.
    int64_t memoryLimitFromEnvironment(const char* name, int64_t defaultBytes);

}
