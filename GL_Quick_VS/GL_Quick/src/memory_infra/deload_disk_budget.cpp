/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "deload_disk_budget.hpp"

#include "ram_budget.hpp"

#include <cassert>
#include <iostream>
#include <system_error>

namespace gl {

    /// @brief Build a budget with the default limit.
    DeloadDiskBudget::DeloadDiskBudget() : limit_(kDefaultLimitBytes) {}

    /// @brief Build a budget with an explicit limit (unit tests).
    /// @param limitBytes Positive byte limit.
    DeloadDiskBudget::DeloadDiskBudget(int64_t limitBytes) : limit_(limitBytes) {
        assert(limitBytes > 0);
    }

    /// @brief Set the limit while nothing is counted, or confirm the limit
    ///        already set.
    /// @param limitBytes Positive byte limit.
    void DeloadDiskBudget::configure(int64_t limitBytes) {
        assert(limitBytes > 0);
        if (limit_.load(std::memory_order_relaxed) == limitBytes) return;
        assert(used_.load(std::memory_order_relaxed) == 0
            && peak_.load(std::memory_order_relaxed) == 0
            && "DeloadDiskBudget::configure: the SSD deload limit changes after "
               "deload files exist — one process, one SSD deload limit");
        limit_.store(limitBytes, std::memory_order_relaxed);
    }

    /// @brief The configured limit.
    /// @return Bytes.
    int64_t DeloadDiskBudget::limitBytes() const {
        return limit_.load(std::memory_order_relaxed);
    }

    /// @brief Deload bytes on disk now.
    /// @return Bytes.
    int64_t DeloadDiskBudget::usedBytes() const {
        return used_.load(std::memory_order_relaxed);
    }

    /// @brief Highest `usedBytes()` seen in this process.
    /// @return Bytes.
    int64_t DeloadDiskBudget::peakUsedBytes() const {
        return peak_.load(std::memory_order_relaxed);
    }

    /// @brief Whether a deload total stays within the limit.
    /// @param bytes A total in bytes; >= 0.
    /// @return `true` iff `bytes <= limitBytes()`.
    bool DeloadDiskBudget::withinLimit(int64_t bytes) const {
        assert(bytes >= 0);
        return bytes <= limitBytes();
    }

    /// @brief Move the total by one positioned file's resize.
    ///
    /// @details
    /// A growth past the limit prints the "SSD exhausted" line and asserts.
    ///
    /// @param oldSize The file's size before; >= 0.
    /// @param newSize The file's size after; >= 0.
    /// @return The total after the move.
    int64_t DeloadDiskBudget::accountResize(int64_t oldSize, int64_t newSize) {
        assert(oldSize >= 0 && newSize >= 0);
        const int64_t delta = newSize - oldSize;
        const int64_t total = used_.fetch_add(delta, std::memory_order_relaxed) + delta;
        assert(total >= 0);
        if (delta > 0 && !withinLimit(total)) {
            std::cerr << "[SSD-EXHAUSTED] deload_bytes=" << total
                      << " limit_bytes=" << limitBytes()
                      << " growth_bytes=" << delta << std::endl;
            assert(false && "SSD exhausted: the deload files would pass the SSD "
                            "deload limit (run setting 'SSD deload limit')");
        }
        int64_t peak = peak_.load(std::memory_order_relaxed);
        while (total > peak
               && !peak_.compare_exchange_weak(peak, total, std::memory_order_relaxed)) {
        }
        return total;
    }

    /// @brief Count a named deload file about to be (re)written.
    ///
    /// @param path    The file path.
    /// @param newSize The size the file will have; >= 0.
    /// @param isData  `true` for logic-block state, `false` for the registry.
    void DeloadDiskBudget::accountFileWrite(const std::filesystem::path& path,
                                            int64_t newSize, bool isData) {
        assert(newSize >= 0);
        std::error_code ec;
        const bool exists = std::filesystem::exists(path, ec);
        assert(!ec && "deload file existence check failed");
        int64_t oldSize = 0;
        if (exists) {
            oldSize = static_cast<int64_t>(std::filesystem::file_size(path, ec));
            assert(!ec && "deload file size read failed");
        }
        named_.fetch_add(newSize - oldSize, std::memory_order_relaxed);
        accountResize(oldSize, newSize);
        if (isData) markDataWritten();
    }

    /// @brief Record that logic-block state reached SSD.
    void DeloadDiskBudget::markDataWritten() {
        dataWritten_.store(true, std::memory_order_relaxed);
    }

    /// @brief Whether any logic-block state reached SSD since the last purge.
    /// @return The flag.
    bool DeloadDiskBudget::dataWritten() const {
        return dataWritten_.load(std::memory_order_relaxed);
    }

    /// @brief Count one SSD deload made to stay within the RAM limit (see the
    ///        header).
    /// @details Relaxed; read by the System load writer.
    /// @return Nothing.
    void DeloadDiskBudget::notePressureDeload() {
        pressureDeloads_.fetch_add(1, std::memory_order_relaxed);
    }

    /// @brief SSD deloads made to stay within the RAM limit since the last
    ///        purge (see the header).
    /// @details A relaxed counter.
    /// @return The count, >= 0.
    int64_t DeloadDiskBudget::pressureDeloads() const {
        return pressureDeloads_.load(std::memory_order_relaxed);
    }

    /// @brief Forget the named files after the batch-start purge deleted them;
    ///        clear `dataWritten()`.
    void DeloadDiskBudget::resetAfterPurge() {
        const int64_t named = named_.exchange(0, std::memory_order_relaxed);
        const int64_t total = used_.fetch_sub(named, std::memory_order_relaxed) - named;
        assert(total >= 0);
        (void)total;
        dataWritten_.store(false, std::memory_order_relaxed);
        pressureDeloads_.store(0, std::memory_order_relaxed);
    }

    /// @brief The process-wide deload disk budget.
    /// @return The process instance.
    DeloadDiskBudget& deloadDiskBudget() {
        static DeloadDiskBudget budget;
        return budget;
    }

    /// @brief The run's SSD deload limit: `GL_SSD_DELOAD_LIMIT_BYTES`, else
    ///        `DeloadDiskBudget::kDefaultLimitBytes`.
    /// @return Bytes.
    int64_t configuredSsdDeloadLimitBytes() {
        return memoryLimitFromEnvironment("GL_SSD_DELOAD_LIMIT_BYTES",
                                          DeloadDiskBudget::kDefaultLimitBytes);
    }

}
