/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>

namespace gl {

    /// @brief The SSD space a process's deload files occupy, checked against
    ///        the run setting "SSD deload limit".
    ///
    /// @details
    /// Every byte of `.deload/` is counted where it is created: the open
    /// positioned file (the raw-eviction extent) through `accountResize`, and
    /// the named
    /// files (canonical discharge images, raw named images, the registry)
    /// through `accountFileWrite`. A growth that would pass the limit is the
    /// "SSD exhausted" failure: one stderr line with the numbers, then the
    /// assert (Rule 19) — the one memory failure a run may have besides
    /// genuine RAM exhaustion.
    ///
    /// `dataWritten()` turns true at the first byte of logic-block state
    /// written to SSD in the batch (a positioned-file write or a named data
    /// file); preallocating the extent writes no state and leaves it false.
    /// The GUI's "SSD deload started" popup follows `pressureDeloads()`
    /// instead, which counts only the deloads made to stay within the RAM
    /// limit. The batch-start purge of `.deload/` resets the named-file
    /// share, the flag and the count (`resetAfterPurge`).
    ///
    /// Pure accounting, never a proof input: which logic blocks deload, and
    /// when, is already invisible to the proof output (I-114).
    ///
    /// @invariant `usedBytes()` equals the open positioned files' sizes plus
    ///            the named files written since the last purge.
    /// @see `PositionedFile`, `lbdeload::purgeDeloadDirectory`,
    ///      `configuredSsdDeloadLimitBytes`.
    class DeloadDiskBudget {
    public:
        /// @brief Default SSD deload limit when no run setting is present:
        ///        50 GiB.
        static constexpr int64_t kDefaultLimitBytes = int64_t(50) << 30;

        /// @brief Build a budget with the default limit.
        DeloadDiskBudget();

        /// @brief Build a budget with an explicit limit (unit tests).
        /// @param limitBytes Positive byte limit.
        explicit DeloadDiskBudget(int64_t limitBytes);

        DeloadDiskBudget(const DeloadDiskBudget&) = delete;
        DeloadDiskBudget& operator=(const DeloadDiskBudget&) = delete;

        /// @brief Set the limit while nothing is counted, or confirm the limit
        ///        already set.
        ///
        /// @details
        /// A repeated call with the same value is a defined no-op; a different
        /// value asserts once anything is counted (one process, one limit).
        ///
        /// @param limitBytes Positive byte limit.
        void configure(int64_t limitBytes);

        /// @brief The configured limit.
        /// @return Bytes.
        int64_t limitBytes() const;

        /// @brief Deload bytes on disk now.
        /// @return Bytes.
        int64_t usedBytes() const;

        /// @brief Highest `usedBytes()` seen in this process.
        /// @return Bytes.
        int64_t peakUsedBytes() const;

        /// @brief Whether a deload total stays within the limit.
        /// @param bytes A total in bytes; >= 0.
        /// @return `true` iff `bytes <= limitBytes()`.
        bool withinLimit(int64_t bytes) const;

        /// @brief Move the total by one positioned file's resize.
        ///
        /// @details
        /// Adds `newSize - oldSize`. A growth past the limit prints the
        /// "SSD exhausted" line and asserts; a shrink never asserts.
        ///
        /// @param oldSize The file's size before; >= 0.
        /// @param newSize The file's size after; >= 0.
        /// @return The total after the move.
        int64_t accountResize(int64_t oldSize, int64_t newSize);

        /// @brief Count a named deload file about to be (re)written.
        ///
        /// @details
        /// The file's current size on disk (zero when absent) is replaced by
        /// `newSize` in the named share and the total, through the same limit
        /// check as `accountResize`. Called BEFORE the write, so the limit
        /// stops the run before the disk fills. A data file also marks
        /// `dataWritten()`.
        ///
        /// @param path    The file path.
        /// @param newSize The size the file will have; >= 0.
        /// @param isData  `true` for logic-block state, `false` for the
        ///                registry text.
        void accountFileWrite(const std::filesystem::path& path, int64_t newSize,
                              bool isData);

        /// @brief Record that logic-block state reached SSD.
        void markDataWritten();

        /// @brief Whether any logic-block state reached SSD since the last
        ///        purge.
        /// @return The flag.
        bool dataWritten() const;

        /// @brief Count one SSD deload made to stay within the RAM limit.
        ///
        /// @details
        /// The steward's evictions of live logic-block state to the SSD: by
        /// the working-set pager, by the grant-time valve or by a claim's
        /// emergency floor. The dumps of discharged logic blocks are not
        /// counted, neither a main batch's at every barrier (D-486) nor an
        /// incubator batch's when half the RAM limit or its grant trigger
        /// wakes the steward (D-551): discharged blocks never run again, and
        /// these dumps happen at the default limits too. The System load
        /// status reports whether the count is positive
        /// (`ssd_deload_started`), which opens the run page's deload popup.
        ///
        /// @return Nothing.
        void notePressureDeload();

        /// @brief SSD deloads made to stay within the RAM limit since the last
        ///        purge (`notePressureDeload`).
        /// @details A relaxed counter; tests compare it before and after.
        /// @return The count, >= 0.
        int64_t pressureDeloads() const;

        /// @brief Forget the named files after the batch-start purge deleted
        ///        them; clear `dataWritten()` and `pressureDeloads()`.
        ///
        /// @details
        /// The positioned files are closed before the purge, so after it the
        /// total holds only files still open (none in production).
        void resetAfterPurge();

    private:
        std::atomic<int64_t> limit_;
        std::atomic<int64_t> used_{ 0 };
        std::atomic<int64_t> named_{ 0 };
        std::atomic<int64_t> peak_{ 0 };
        std::atomic<bool> dataWritten_{ false };
        std::atomic<int64_t> pressureDeloads_{ 0 };
    };

    /// @brief The process-wide deload disk budget.
    /// @return The process instance.
    DeloadDiskBudget& deloadDiskBudget();

    /// @brief The run's SSD deload limit: `GL_SSD_DELOAD_LIMIT_BYTES`, else
    ///        `DeloadDiskBudget::kDefaultLimitBytes`.
    ///
    /// @details
    /// `main.py` exports the run setting "SSD deload limit" as a byte count;
    /// a malformed value asserts (`memoryLimitFromEnvironment`).
    ///
    /// @return Bytes.
    int64_t configuredSsdDeloadLimitBytes();

}
