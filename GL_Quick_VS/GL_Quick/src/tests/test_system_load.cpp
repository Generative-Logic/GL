/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "test_harness.hpp"

#include "../infra/system_load.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

namespace {
    /// @brief Read a whole file as text.
    std::string readText(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        return text.str();
    }

    /// @brief A fresh scratch directory under `.debug/`.
    std::filesystem::path freshDirectory(const std::string& name) {
        const std::filesystem::path dir = std::filesystem::path(".debug") / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        return dir;
    }
}

// GL's CPU share is process time over the machine's whole capacity; the
// machine share follows its deltas; each is clamped.
TEST(system_load, compute_load_percent) {
    const gl::CpuReading before{ 1000, 100, 400 };
    const gl::CpuReading after{ 1000 + 4000000000LL, 400, 800 };
    const gl::LoadPercent load = gl::computeLoadPercent(before, after, 1000000000LL, 8);
    ASSERT_TRUE(load.glCpu > 49.99 && load.glCpu < 50.01);
    ASSERT_TRUE(load.machineCpu > 74.99 && load.machineCpu < 75.01);
    const gl::LoadPercent over = gl::computeLoadPercent(before, after, 1000000000LL, 1);
    ASSERT_TRUE(over.glCpu == 100.0);
    const gl::CpuReading still{ 1000, 100, 400 };
    const gl::LoadPercent idle = gl::computeLoadPercent(before, still, 1000000000LL, 4);
    ASSERT_TRUE(idle.glCpu == 0.0 && idle.machineCpu == 0.0);
}

// The status JSON carries every field of the GUI contract.
TEST(system_load, format_json) {
    gl::SystemLoadSample s;
    s.batch = "FTA2";
    s.pid = 42;
    s.ramLimitBytes = int64_t(16) << 30;
    s.ramUsedBytes = int64_t(3) << 30;
    s.ssdLimitBytes = int64_t(50) << 30;
    s.ssdUsedBytes = 1024;
    s.ssdPeakBytes = 2048;
    s.ssdDeloadStarted = true;
    s.logicalCpus = 32;
    s.cpuGlPercent = 63.04;
    s.cpuMachinePercent = 71.24;
    s.final = false;
    ASSERT_EQ(gl::formatSystemLoadJson(s), std::string(
        "{\"schema\": 2, \"batch\": \"FTA2\", \"pid\": 42, "
        "\"ram_limit_bytes\": 17179869184, \"ram_used_bytes\": 3221225472, "
        "\"ssd_limit_bytes\": 53687091200, \"ssd_used_bytes\": 1024, "
        "\"ssd_peak_bytes\": 2048, \"ssd_deload_started\": true, "
        "\"logical_cpus\": 32, \"cpu_gl_percent\": 63.0, "
        "\"cpu_machine_percent\": 71.2, "
        "\"final\": false}\n"));
    s.final = true;
    ASSERT_TRUE(gl::formatSystemLoadJson(s).find("\"final\": true") != std::string::npos);
}

// The process counter never runs backwards; the machine counters are sane.
TEST(system_load, cpu_counters_are_monotonic) {
    const gl::CpuReading a = gl::readCpuCounters();
    volatile double sink = 0.0;
    for (int i = 0; i < 2000000; ++i) sink = sink + i * 0.5;
    const gl::CpuReading b = gl::readCpuCounters();
    ASSERT_GE(b.processNanos, a.processNanos);
    ASSERT_TRUE(b.machineTotal > 0 && b.machineBusy >= 0 && b.machineBusy <= b.machineTotal);
}

// An atomic replace leaves exactly the new content and no temporary file.
TEST(system_load, replace_file_atomically) {
    const std::filesystem::path dir = freshDirectory("system_load_test");
    const std::filesystem::path path = dir / "status.json";
    ASSERT_TRUE(gl::replaceFileAtomically(path, "first\n"));
    ASSERT_TRUE(gl::replaceFileAtomically(path, "second\n"));
    ASSERT_EQ(readText(path), std::string("second\n"));
    ASSERT_FALSE(std::filesystem::exists(dir / "status.json.tmp"));
}

// The writer writes a final sample when it stops.
TEST(system_load, writer_writes_a_final_sample) {
    const std::filesystem::path dir = freshDirectory("system_load_writer");
    const std::filesystem::path path = dir / "memory_status.json";
    {
        gl::SystemLoadWriter writer(path, "UnitBatch");
    }
    const std::string text = readText(path);
    ASSERT_TRUE(text.find("\"batch\": \"UnitBatch\"") != std::string::npos);
    ASSERT_TRUE(text.find("\"final\": true") != std::string::npos);
    ASSERT_TRUE(text.find("\"ram_limit_bytes\": ") != std::string::npos);
}
