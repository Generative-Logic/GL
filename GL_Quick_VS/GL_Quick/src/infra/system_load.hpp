/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

namespace gl {

    /// @brief One reading of the process's and the machine's CPU counters.
    ///
    /// @details
    /// `processNanos` is the CPU time of this process over all threads (user
    /// plus kernel). `machineBusy` and `machineTotal` are the machine's busy
    /// and total CPU time in one platform unit (ticks or 100 ns); only the
    /// ratio of their differences is meaningful.
    struct CpuReading {
        int64_t processNanos = 0;
        int64_t machineBusy = 0;
        int64_t machineTotal = 0;
    };

    /// @brief Read the process and machine CPU counters (Windows, Linux,
    ///        macOS).
    ///
    /// @details
    /// Windows: `GetProcessTimes` and `GetSystemTimes`. Linux: `getrusage`
    /// and the first line of `/proc/stat`. macOS: `getrusage` and
    /// `host_statistics(HOST_CPU_LOAD_INFO)`. A failing system call asserts.
    ///
    /// @return The reading.
    CpuReading readCpuCounters();

    /// @brief CPU load between two readings, in percent.
    ///
    /// @details
    /// `glCpu` is this process's CPU time as a share of the machine's whole
    /// capacity (`wall * logicalCpus`); `machineCpu` the machine's busy share.
    /// Each value is clamped to `[0, 100]` (counter granularity can overshoot
    /// a short interval by a tick).
    struct LoadPercent {
        double glCpu = 0.0;
        double machineCpu = 0.0;
    };

    /// @brief Turn two readings into load percentages (pure).
    ///
    /// @param before      The earlier CPU reading.
    /// @param after       The later CPU reading.
    /// @param wallNanos   Wall time between them; > 0.
    /// @param logicalCpus Logical processors of the machine; > 0.
    /// @return The percentages.
    LoadPercent computeLoadPercent(const CpuReading& before, const CpuReading& after,
                                   int64_t wallNanos, int logicalCpus);

    /// @brief Everything one memory status file reports.
    struct SystemLoadSample {
        std::string batch;
        int64_t pid = 0;
        int64_t ramLimitBytes = 0;
        int64_t ramUsedBytes = 0;
        int64_t ssdLimitBytes = 0;
        int64_t ssdUsedBytes = 0;
        int64_t ssdPeakBytes = 0;
        bool ssdDeloadStarted = false;
        int logicalCpus = 0;
        double cpuGlPercent = 0.0;
        double cpuMachinePercent = 0.0;
        bool final = false;
    };

    /// @brief Serialize a sample as the memory status file's JSON object
    ///        (pure).
    ///
    /// @details
    /// Schema 2, one line: `schema`, `batch`, `pid`, `ram_limit_bytes`,
    /// `ram_used_bytes`, `ssd_limit_bytes`, `ssd_used_bytes`,
    /// `ssd_peak_bytes`, `ssd_deload_started`, `logical_cpus`,
    /// `cpu_gl_percent`, `cpu_machine_percent`, `final`. Percentages carry one
    /// decimal.
    /// The batch tag is an ASCII config tag (asserted: no quote, backslash or
    /// control character), so it needs no escaping.
    ///
    /// @param sample The sample.
    /// @return The JSON text, ending in a newline.
    std::string formatSystemLoadJson(const SystemLoadSample& sample);

    /// @brief Replace a file's content atomically (write a sibling `.tmp`,
    ///        then rename over the target).
    ///
    /// @details
    /// A reader never sees half a file. On Windows the rename fails while a
    /// reader holds the target open; that is the defined `false` answer, and
    /// the caller retries at its next sample. Every other failure asserts.
    ///
    /// @param path    The target file.
    /// @param content The new content.
    /// @return `true` when the target now holds `content`, `false` when a
    ///         reader blocked the rename.
    bool replaceFileAtomically(const std::filesystem::path& path,
                               const std::string& content);

    /// @brief Background writer of the memory status file the GUI's "System
    ///        load" window reads.
    ///
    /// @details
    /// Started by `run_modes::fullRun` after the `Prover` (and with it the RAM
    /// and SSD budgets) exists, when `main.py` set `GL_MEMORY_STATUS_PATH`.
    /// About once per second its thread samples the RAM budget, the deload
    /// disk budget and the CPU counters, and replaces the file. The destructor stops the thread and writes the final sample
    /// (`final: true`), retrying a reader-blocked rename for up to five
    /// seconds before asserting. Telemetry only: the proof never reads it.
    class SystemLoadWriter {
    public:
        /// @brief Start the writer thread.
        /// @param path  The status file (`GL_MEMORY_STATUS_PATH`).
        /// @param batch The batch tag.
        SystemLoadWriter(std::filesystem::path path, std::string batch);

        /// @brief Stop the thread and write the final sample.
        ~SystemLoadWriter();

        SystemLoadWriter(const SystemLoadWriter&) = delete;
        SystemLoadWriter& operator=(const SystemLoadWriter&) = delete;

    private:
        /// @brief Take one sample relative to the previous one.
        /// @param final Whether this is the batch-end sample.
        /// @return The sample.
        SystemLoadSample sample(bool final);

        /// @brief The thread body: sample and write once per second.
        void run();

        std::filesystem::path path_;
        std::string batch_;
        std::mutex mutex_;
        std::condition_variable wake_;
        bool stop_ = false;
        CpuReading lastCpu_;
        LoadPercent lastLoad_;
        std::chrono::steady_clock::time_point lastWall_;
        std::thread thread_;
    };

}
