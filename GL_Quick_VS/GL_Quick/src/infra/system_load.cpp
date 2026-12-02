/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "system_load.hpp"

#include "../memory_infra/deload_disk_budget.hpp"
#include "../memory_infra/ram_budget.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#include <cstdio>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#endif

namespace gl {

#ifdef _WIN32
    namespace {
        /// @brief A FILETIME as a count of 100-nanosecond units.
        /// @param t The FILETIME.
        /// @return 100 ns units.
        int64_t fileTimeUnits(const FILETIME& t) {
            return (static_cast<int64_t>(t.dwHighDateTime) << 32)
                | static_cast<int64_t>(t.dwLowDateTime);
        }
    }
#endif

    /// @brief Read the process and machine CPU counters (Windows, Linux,
    ///        macOS).
    /// @return The reading.
    CpuReading readCpuCounters() {
        CpuReading r;
#ifdef _WIN32
        FILETIME created{}, exited{}, kernel{}, user{};
        const BOOL processOk = GetProcessTimes(GetCurrentProcess(), &created, &exited,
                                               &kernel, &user);
        assert(processOk && "GetProcessTimes failed");
        (void)processOk;
        r.processNanos = (fileTimeUnits(kernel) + fileTimeUnits(user)) * 100;
        FILETIME idle{}, systemKernel{}, systemUser{};
        const BOOL systemOk = GetSystemTimes(&idle, &systemKernel, &systemUser);
        assert(systemOk && "GetSystemTimes failed");
        (void)systemOk;
        // The kernel time of GetSystemTimes includes the idle time.
        r.machineTotal = fileTimeUnits(systemKernel) + fileTimeUnits(systemUser);
        r.machineBusy = r.machineTotal - fileTimeUnits(idle);
#else
        rusage usage{};
        const int rc = getrusage(RUSAGE_SELF, &usage);
        assert(rc == 0 && "getrusage failed");
        (void)rc;
        r.processNanos =
            (static_cast<int64_t>(usage.ru_utime.tv_sec) + usage.ru_stime.tv_sec) * 1000000000LL
            + (static_cast<int64_t>(usage.ru_utime.tv_usec) + usage.ru_stime.tv_usec) * 1000LL;
#if defined(__APPLE__)
        host_cpu_load_info_data_t info{};
        mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
        const kern_return_t kr = host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO,
                                                 reinterpret_cast<host_info_t>(&info), &count);
        assert(kr == KERN_SUCCESS && "host_statistics(HOST_CPU_LOAD_INFO) failed");
        (void)kr;
        const int64_t userTicks = info.cpu_ticks[CPU_STATE_USER];
        const int64_t systemTicks = info.cpu_ticks[CPU_STATE_SYSTEM];
        const int64_t niceTicks = info.cpu_ticks[CPU_STATE_NICE];
        const int64_t idleTicks = info.cpu_ticks[CPU_STATE_IDLE];
        r.machineTotal = userTicks + systemTicks + niceTicks + idleTicks;
        r.machineBusy = userTicks + systemTicks + niceTicks;
#else
        std::ifstream stat("/proc/stat");
        assert(stat && "/proc/stat is not readable");
        std::string label;
        int64_t fields[8] = {};
        stat >> label;
        assert(label == "cpu" && "/proc/stat does not start with the cpu line");
        for (int64_t& field : fields) stat >> field;
        assert(stat && "/proc/stat cpu line is short");
        // user nice system idle iowait irq softirq steal
        r.machineBusy = fields[0] + fields[1] + fields[2] + fields[5] + fields[6] + fields[7];
        r.machineTotal = r.machineBusy + fields[3] + fields[4];
#endif
#endif
        return r;
    }

    namespace {
        /// @brief Clamp a percentage to `[0, 100]`.
        /// @param value The raw percentage.
        /// @return The clamped percentage.
        double clampPercent(double value) {
            return std::min(100.0, std::max(0.0, value));
        }
    }

    /// @brief Turn two readings into load percentages (pure).
    ///
    /// @param before       The earlier CPU reading.
    /// @param after        The later CPU reading.
    /// @param wallNanos    Wall time between them; > 0.
    /// @param logicalCpus  Logical processors; > 0.
    /// @return The percentages.
    LoadPercent computeLoadPercent(const CpuReading& before, const CpuReading& after,
                                   int64_t wallNanos, int logicalCpus) {
        assert(wallNanos > 0 && logicalCpus > 0);
        assert(after.processNanos >= before.processNanos);
        LoadPercent load;
        load.glCpu = clampPercent(100.0 * static_cast<double>(after.processNanos - before.processNanos)
            / (static_cast<double>(wallNanos) * logicalCpus));
        // The machine counters are sums of operating-system tick counters;
        // Linux's iowait may step backwards, so a delta is read as at least
        // zero (the documented behavior of that counter, not a degrade path).
        const int64_t busyDelta = std::max<int64_t>(0, after.machineBusy - before.machineBusy);
        const int64_t totalDelta = std::max<int64_t>(0, after.machineTotal - before.machineTotal);
        load.machineCpu = totalDelta > 0
            ? clampPercent(100.0 * static_cast<double>(busyDelta)
                  / static_cast<double>(totalDelta))
            : 0.0;
        return load;
    }

    /// @brief Serialize a sample as the memory status file's JSON object
    ///        (pure).
    /// @param sample The sample.
    /// @return The JSON text, ending in a newline.
    std::string formatSystemLoadJson(const SystemLoadSample& sample) {
        for (const char ch : sample.batch)
            assert(ch != '"' && ch != '\\' && static_cast<unsigned char>(ch) >= 0x20
                && "a batch tag needs no JSON escaping");
        char buffer[1024];
        const int n = std::snprintf(buffer, sizeof(buffer),
            "{\"schema\": 2, \"batch\": \"%s\", \"pid\": %lld, "
            "\"ram_limit_bytes\": %lld, \"ram_used_bytes\": %lld, "
            "\"ssd_limit_bytes\": %lld, \"ssd_used_bytes\": %lld, "
            "\"ssd_peak_bytes\": %lld, \"ssd_deload_started\": %s, "
            "\"logical_cpus\": %d, \"cpu_gl_percent\": %.1f, "
            "\"cpu_machine_percent\": %.1f, "
            "\"final\": %s}\n",
            sample.batch.c_str(), static_cast<long long>(sample.pid),
            static_cast<long long>(sample.ramLimitBytes),
            static_cast<long long>(sample.ramUsedBytes),
            static_cast<long long>(sample.ssdLimitBytes),
            static_cast<long long>(sample.ssdUsedBytes),
            static_cast<long long>(sample.ssdPeakBytes),
            sample.ssdDeloadStarted ? "true" : "false",
            sample.logicalCpus, sample.cpuGlPercent, sample.cpuMachinePercent,
            sample.final ? "true" : "false");
        assert(n > 0 && n < static_cast<int>(sizeof(buffer)));
        return std::string(buffer, static_cast<std::size_t>(n));
    }

    /// @brief Replace a file's content atomically (see the declaration).
    ///
    /// @param path    The target file.
    /// @param content The new content.
    /// @return `true` when the target holds `content`, `false` when a reader
    ///         blocked the rename (Windows).
    bool replaceFileAtomically(const std::filesystem::path& path,
                               const std::string& content) {
        std::filesystem::path temporary = path;
        temporary += ".tmp";
        {
            // permanent instrument: system load status
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            assert(out.is_open() && "memory status temporary file not writable");
            out.write(content.data(), static_cast<std::streamsize>(content.size()));
            assert(out && "memory status temporary file write failed");
        }
#ifdef _WIN32
        if (MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
            return true;
        const DWORD error = GetLastError();
        assert((error == ERROR_ACCESS_DENIED || error == ERROR_SHARING_VIOLATION)
            && "memory status file rename failed for a reason other than a reader");
        (void)error;
        return false;
#else
        const int rc = std::rename(temporary.c_str(), path.c_str());
        assert(rc == 0 && "memory status file rename failed");
        (void)rc;
        return true;
#endif
    }

    namespace {
        /// @brief This process's identifier.
        /// @return The process id.
        int64_t currentProcessId() {
#ifdef _WIN32
            return static_cast<int64_t>(GetCurrentProcessId());
#else
            return static_cast<int64_t>(getpid());
#endif
        }

        /// @brief Shortest interval that yields a meaningful load reading.
        constexpr int64_t kMinLoadIntervalNanos = 100000000;   // 100 ms
    }

    /// @brief Start the writer thread.
    /// @param path  The status file.
    /// @param batch The batch tag.
    SystemLoadWriter::SystemLoadWriter(std::filesystem::path path, std::string batch)
        : path_(std::move(path)), batch_(std::move(batch)),
          lastCpu_(readCpuCounters()),
          lastWall_(std::chrono::steady_clock::now()) {
        assert(!path_.empty());
        thread_ = std::thread([this] { run(); });
    }

    /// @brief Stop the thread and write the final sample.
    SystemLoadWriter::~SystemLoadWriter() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
        const std::string text = formatSystemLoadJson(sample(true));
        for (int attempt = 0; attempt < 50; ++attempt) {
            if (replaceFileAtomically(path_, text)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        assert(false && "memory status file stayed blocked by a reader for five seconds");
    }

    /// @brief Take one sample relative to the previous one.
    /// @param final Whether this is the batch-end sample.
    /// @return The sample.
    SystemLoadSample SystemLoadWriter::sample(bool final) {
        const auto now = std::chrono::steady_clock::now();
        const CpuReading cpu = readCpuCounters();
        const int64_t wall =
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - lastWall_).count();
        const int logicalCpus = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        SystemLoadSample s;
        s.batch = batch_;
        s.pid = currentProcessId();
        s.ramLimitBytes = ramBudget().limitBytes();
        s.ramUsedBytes = ramBudget().usedBytes();
        s.ssdLimitBytes = deloadDiskBudget().limitBytes();
        s.ssdUsedBytes = deloadDiskBudget().usedBytes();
        // The two counters are read one after the other, and a growth raises
        // the used bytes before the peak: the sample's peak is the larger of the
        // two, since a peak is at least every used value it covers.
        s.ssdPeakBytes = std::max(deloadDiskBudget().peakUsedBytes(), s.ssdUsedBytes);
        s.ssdDeloadStarted = deloadDiskBudget().pressureDeloads() > 0;
        s.logicalCpus = logicalCpus;
        s.final = final;
        // A final sample right after the last periodic one has too short an
        // interval to measure; it repeats the last measured interval's load.
        if (wall >= kMinLoadIntervalNanos) {
            lastLoad_ = computeLoadPercent(lastCpu_, cpu, wall, logicalCpus);
            lastCpu_ = cpu;
            lastWall_ = now;
        }
        s.cpuGlPercent = lastLoad_.glCpu;
        s.cpuMachinePercent = lastLoad_.machineCpu;
        return s;
    }

    /// @brief The thread body: sample and write once per second.
    void SystemLoadWriter::run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait_for(lock, std::chrono::seconds(1), [this] { return stop_; });
            if (stop_) return;
            lock.unlock();
            // A rename a reader blocked is retried at the next second.
            replaceFileAtomically(path_, formatSystemLoadJson(sample(false)));
            lock.lock();
        }
    }

}
