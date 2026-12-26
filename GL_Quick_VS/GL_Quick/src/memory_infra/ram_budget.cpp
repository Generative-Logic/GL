/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "ram_budget.hpp"

#include "../project_paths.hpp"

#include <algorithm>
#include <cassert>
#include <string>

namespace gl {

    /// @brief Build a budget with the default limit.
    ///
    /// @details
    /// The process instance starts at `kDefaultLimitBytes`; the `Prover`
    /// constructor configures the run's limit before any pool reserves.
    RamBudget::RamBudget() : limit_(kDefaultLimitBytes) {}

    /// @brief Build a budget with an explicit limit.
    ///
    /// @details
    /// Unit tests build private budgets with small limits and attach them to
    /// private `GlobalMemoryManager` instances.
    ///
    /// @param limitBytes Positive byte limit.
    RamBudget::RamBudget(int64_t limitBytes) : limit_(limitBytes) {
        assert(limitBytes > 0);
    }

    /// @brief Set the limit of a budget that holds nothing yet, or confirm the
    ///        limit it already has.
    ///
    /// @details
    /// A repeated call with the same value is a defined no-op; a different
    /// value asserts once anything is reserved (one process, one limit).
    ///
    /// @param limitBytes Positive byte limit.
    void RamBudget::configure(int64_t limitBytes) {
        assert(limitBytes > 0);
        if (limit_.load(std::memory_order_relaxed) == limitBytes) return;
        assert(used_.load(std::memory_order_relaxed) == 0
            && peak_.load(std::memory_order_relaxed) == 0
            && "RamBudget::configure: the RAM limit changes after pools granted "
               "memory — one process, one RAM limit");
        limit_.store(limitBytes, std::memory_order_relaxed);
    }

    /// @brief The configured limit.
    /// @details The run's RAM limit (`configure`); every charge is checked
    ///          against it.
    /// @return Bytes.
    int64_t RamBudget::limitBytes() const {
        return limit_.load(std::memory_order_relaxed);
    }

    /// @brief Bytes granted now across every pool.
    /// @return Bytes in `[0, limitBytes()]`.
    int64_t RamBudget::usedBytes() const {
        return used_.load(std::memory_order_relaxed);
    }

    /// @brief Bytes granted now by one pool.
    /// @param pool The pool.
    /// @return Bytes.
    int64_t RamBudget::usedBytes(RamBudgetPool pool) const {
        const int p = static_cast<int>(pool);
        assert(p >= 0 && p < kRamBudgetPoolCount);
        return perPool_[p].load(std::memory_order_relaxed);
    }

    /// @brief Highest `usedBytes()` seen.
    /// @return Bytes.
    int64_t RamBudget::peakUsedBytes() const {
        return peak_.load(std::memory_order_relaxed);
    }

    /// @brief Bytes still grantable: `limitBytes() - usedBytes()`.
    /// @return Bytes, never negative.
    int64_t RamBudget::freeBytes() const {
        const int64_t free = limitBytes() - usedBytes();
        assert(free >= 0);
        return free;
    }

    /// @brief Charge a grant if it fits the limit.
    ///
    /// @details
    /// Compare-and-swap loop; on success the pool's share and the peak move
    /// too. A `false` return is the defined "no room" answer the caller turns
    /// into the "RAM exhausted" assert.
    ///
    /// @param bytes Positive bytes about to be granted.
    /// @param pool  The granting pool.
    /// @return `true` when charged, `false` when it would pass the limit.
    bool RamBudget::tryReserve(int64_t bytes, RamBudgetPool pool) {
        assert(bytes > 0);
        const int p = static_cast<int>(pool);
        assert(p >= 0 && p < kRamBudgetPoolCount);
        const int64_t limit = limitBytes();
        int64_t current = used_.load(std::memory_order_relaxed);
        do {
            if (current + bytes > limit) return false;
        } while (!used_.compare_exchange_weak(current, current + bytes,
                                              std::memory_order_relaxed));
        perPool_[p].fetch_add(bytes, std::memory_order_relaxed);
        const int64_t now = current + bytes;
        int64_t peak = peak_.load(std::memory_order_relaxed);
        while (now > peak
               && !peak_.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
        }
        return true;
    }

    /// @brief Refund a returned grant.
    /// @details Lowers the pool's share and the total; a pool never returns
    ///          more than it holds (asserted).
    /// @param bytes Positive bytes being returned.
    /// @param pool  The pool that granted them.
    /// @return Nothing.
    void RamBudget::release(int64_t bytes, RamBudgetPool pool) {
        assert(bytes > 0);
        const int p = static_cast<int>(pool);
        assert(p >= 0 && p < kRamBudgetPoolCount);
        const int64_t poolAfter =
            perPool_[p].fetch_sub(bytes, std::memory_order_relaxed) - bytes;
        assert(poolAfter >= 0 && "RamBudget::release: a pool returns more than it holds");
        const int64_t after = used_.fetch_sub(bytes, std::memory_order_relaxed) - bytes;
        assert(after >= 0);
        (void)poolAfter;
        (void)after;
    }

    /// @brief Install (or clear) the grant-time pressure valve.
    ///
    /// @param valve             Relief call; empty clears the valve.
    /// @param floorBytes        Free bytes a grant must leave; >= 1 with a valve.
    /// @param emergencyFallback Optional OOM-only fallback relief call; must be
    ///                          empty when `valve` is empty.
    void RamBudget::setPressureValve(std::function<bool()> valve, int64_t floorBytes,
                                     std::function<bool()> emergencyFallback) {
        std::lock_guard<std::mutex> lock(valveMutex_);
        assert(!valve || floorBytes >= 1);
        assert(valve || !emergencyFallback);
        floorBytes_.store(valve ? floorBytes : -1, std::memory_order_relaxed);
        valve_ = std::move(valve);
        emergencyFallback_ = std::move(emergencyFallback);
    }

    /// @brief Attach a pool's idle trimmer and its idle-bytes probe (see the
    ///        header).
    /// @details One entry per pool, kept for the budget's life.
    /// @param owner     The pool (identity only).
    /// @param trimmer   The trim call; returns the bytes it decommitted.
    /// @param idleBytes The pool's idle committed bytes, lock-free.
    /// @return Nothing.
    void RamBudget::attachIdleTrimmer(const void* owner, std::function<int64_t()> trimmer,
                                      std::function<int64_t()> idleBytes) {
        assert(owner != nullptr && trimmer && idleBytes);
        std::lock_guard<std::mutex> lock(valveMutex_);
        for (const IdleTrimmer& attached : trimmers_)
            assert(attached.owner != owner && "a pool attaches its trimmer once");
        trimmers_.push_back(IdleTrimmer{ owner, std::move(trimmer), std::move(idleBytes) });
    }

    /// @brief Idle committed bytes of every attached pool but one (see the
    ///        header).
    /// @details Sums the probes under `valveMutex_`.
    /// @param requester The pool left out, or null for every pool.
    /// @return Bytes, never negative.
    int64_t RamBudget::idleBytesExcept(const void* requester) const {
        std::lock_guard<std::mutex> lock(valveMutex_);
        int64_t idle = 0;
        for (const IdleTrimmer& trimmer : trimmers_) {
            if (trimmer.owner == requester) continue;
            const int64_t bytes = trimmer.idleBytes();
            assert(bytes >= 0);
            idle += bytes;
        }
        return idle;
    }

    /// @brief Idle committed bytes of one attached pool (see the header).
    /// @details 0 for an owner without an attached trimmer.
    /// @param owner The pool.
    /// @return Bytes, never negative.
    int64_t RamBudget::idleBytesOf(const void* owner) const {
        std::lock_guard<std::mutex> lock(valveMutex_);
        for (const IdleTrimmer& trimmer : trimmers_)
            if (trimmer.owner == owner) return trimmer.idleBytes();
        return 0;
    }

    /// @brief Run every attached trimmer except the requester's.
    /// @details Under `valveMutex_`; each trimmer takes only its own pool's
    ///          mutex.
    /// @param requester The pool to skip, or null.
    /// @return Bytes decommitted.
    int64_t RamBudget::trimIdle(const void* requester) {
        std::lock_guard<std::mutex> lock(valveMutex_);
        int64_t released = 0;
        for (const IdleTrimmer& trimmer : trimmers_)
            if (trimmer.owner != requester) released += trimmer.trim();
        return released;
    }

    namespace {
        thread_local int gSuppressEmergencyFallbackDepth = 0;
        thread_local bool gInRelief = false;
    } // anonymous namespace

    /// @brief Increment the thread-local emergency-fallback suppression depth on
    ///        entry (see the header).
    ///
    /// @details Nesting-safe guard preventing background prefetch loads from
    ///          triggering `emergencyFallback`.
    /// @return Nothing.
    RamBudget::SuppressEmergencyFallbackScope::SuppressEmergencyFallbackScope() {
        ++gSuppressEmergencyFallbackDepth;
    }

    /// @brief Restore the thread-local emergency-fallback suppression depth on
    ///        exit (see the header).
    ///
    /// @details Asserts positive depth so mismatched exits are caught immediately.
    /// @return Nothing.
    RamBudget::SuppressEmergencyFallbackScope::~SuppressEmergencyFallbackScope() {
        assert(gSuppressEmergencyFallbackDepth > 0
            && "SuppressEmergencyFallbackScope depth underflow");
        --gSuppressEmergencyFallbackDepth;
    }

    /// @brief Whether the current thread suppresses `emergencyFallback` (see
    ///        the header).
    ///
    /// @details Reads `gSuppressEmergencyFallbackDepth`.
    /// @return `true` when `gSuppressEmergencyFallbackDepth > 0`.
    bool RamBudget::isEmergencyFallbackSuppressed() {
        return gSuppressEmergencyFallbackDepth > 0;
    }

    /// @brief Whether the current thread is executing inside
    ///        `relieveBeforeReserve` (see the header).
    ///
    /// @details Reads `gInRelief`.
    /// @return `true` while `relieveBeforeReserve` is active on this thread.
    bool RamBudget::inRelief() {
        return gInRelief;
    }

    /// @brief Make room before a charge of `bytes` (see the header).
    ///
    /// @details
    /// Reports whether relief was either skipped because free headroom already
    /// existed or actually released memory (via idle trimmers or the pressure
    /// valve), allowing callers whose `tryReserve` races with concurrent grants
    /// to distinguish transient contention from true exhaustion.
    ///
    /// @param bytes     Positive bytes about to be charged.
    /// @param requester The pool whose trimmer is skipped, or null.
    /// @return `true` when headroom already existed or trimming / the valve
    ///         freed memory; `false` when nested in relief or nothing was freed.
    bool RamBudget::relieveBeforeReserve(int64_t bytes, const void* requester) {
        assert(bytes > 0);
        if (gInRelief) return false;
        const int64_t floor = floorBytes_.load(std::memory_order_relaxed);
        const int64_t wanted = floor > 0 ? bytes + floor : bytes;
        if (freeBytes() >= wanted) return true;
        struct InReliefGuard {
            InReliefGuard() { gInRelief = true; }
            ~InReliefGuard() { gInRelief = false; }
        } reliefGuard;
        bool progress = trimIdle(requester) > 0;
        // Room for the charge: the budget's free bytes, plus what the valve
        // returned to the requester itself (its grant reuses those blocks).
        const int64_t requesterIdleBefore = idleBytesOf(requester);
        const auto room = [&] {
            return freeBytes() + std::max<int64_t>(0, idleBytesOf(requester) - requesterIdleBefore);
        };
        if (room() < wanted) {
            std::function<bool()> valve;
            std::function<bool()> emergencyFallback;
            {
                std::lock_guard<std::mutex> lock(valveMutex_);
                valve = valve_;
                emergencyFallback = emergencyFallback_;
            }
            if (valve) {
                if (valve()) progress = true;
                if (trimIdle(requester) > 0) progress = true;
                while (room() < bytes && valve()) {
                    progress = true;
                    if (trimIdle(requester) > 0) progress = true;
                }
                while (room() < bytes && !isEmergencyFallbackSuppressed()
                       && emergencyFallback && emergencyFallback()) {
                    progress = true;
                    if (trimIdle(requester) > 0) progress = true;
                }
            }
        }
        return progress;
    }

    /// @brief The process-wide budget every production pool charges.
    /// @return The process budget.
    RamBudget& ramBudget() {
        static RamBudget budget;
        return budget;
    }

    /// @brief Whether decimal text names a usable memory limit in bytes.
    ///
    /// @details
    /// Only decimal digits, a positive whole number of MiB, at most 2^46
    /// bytes.
    ///
    /// @param text Decimal text; may be empty.
    /// @return `true` exactly for a valid limit.
    bool isValidMemoryLimitText(const char* text) {
        assert(text != nullptr);
        if (*text == '\0') return false;
        constexpr uint64_t kMax = uint64_t(1) << 46;
        uint64_t value = 0;
        for (const char* p = text; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') return false;
            value = value * 10 + static_cast<uint64_t>(*p - '0');
            if (value > kMax) return false;
        }
        return value > 0 && value % (uint64_t(1) << 20) == 0;
    }

    /// @brief Parse a limit text that `isValidMemoryLimitText` accepted.
    /// @param text Valid decimal text (asserted).
    /// @return The limit in bytes.
    int64_t parseMemoryLimitText(const char* text) {
        assert(isValidMemoryLimitText(text)
            && "a memory limit must be a positive whole number of MiB in bytes");
        int64_t value = 0;
        for (const char* p = text; *p != '\0'; ++p) value = value * 10 + (*p - '0');
        return value;
    }

    /// @brief Read one memory-limit environment variable.
    ///
    /// @param name         Environment variable name.
    /// @param defaultBytes Positive default.
    /// @return Bytes.
    int64_t memoryLimitFromEnvironment(const char* name, int64_t defaultBytes) {
        assert(defaultBytes > 0);
        const std::string text = environmentSetting(name);
        if (text.empty()) return defaultBytes;
        return parseMemoryLimitText(text.c_str());
    }

    /// @brief The run's RAM limit: `GL_RAM_LIMIT_BYTES`, else the default.
    /// @return Bytes.
    int64_t configuredRamLimitBytes() {
        return memoryLimitFromEnvironment("GL_RAM_LIMIT_BYTES",
                                          RamBudget::kDefaultLimitBytes);
    }

}
