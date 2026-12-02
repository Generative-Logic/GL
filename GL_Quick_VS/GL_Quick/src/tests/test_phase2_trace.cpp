/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "test_harness.hpp"
#include "../infra/phase2_trace.hpp"
#include <thread>

TEST(phase2_trace, enabled_and_disabled_ranges_preserve_nesting) {
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
    gl::Phase2TraceScope outer("test.outer", 123, true);
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(1));
    {
        gl::Phase2TraceScope disabled("test.disabled", 456, false);
        ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(1));
        gl::Phase2TraceScope inner("test.inner", 789, true);
        ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(2));
    }
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(1));
    outer.finish();
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
    outer.finish();
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
    ASSERT_EQ(gl::phase2TraceEnabled(), gl::phase2TraceEnabled());
}

TEST(phase2_trace, independent_thread_nesting) {
    uint32_t observed = 0;
    gl::Phase2TraceScope parent("test.parent", 0, true);
    std::thread worker([&] {
        gl::Phase2TraceScope first("test.worker", 0, true);
        observed = gl::phase2TraceDepth();
    });
    worker.join();
    ASSERT_EQ(observed, uint32_t(1));
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(1));
    parent.finish();
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
}


TEST(phase2_trace, current_thread_cpu_counters_are_monotonic) {
    const auto before = gl::readPhase2ThreadCpu();
    volatile uint64_t work = 1;
    {
        gl::Phase2TraceScope measured("test.cpu", 0, true, true);
        for (uint64_t i = 0; i < 100000; ++i) work = work * 3 + i;
    }
    const auto after = gl::readPhase2ThreadCpu();
    ASSERT_TRUE(after.userNanoseconds >= before.userNanoseconds);
    ASSERT_TRUE(after.systemNanoseconds >= before.systemNanoseconds);
    ASSERT_EQ(after.cyclesAvailable, before.cyclesAvailable);
    ASSERT_TRUE(after.cycles >= before.cycles);
    if (after.cyclesAvailable) ASSERT_TRUE(after.cycles > before.cycles);
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
    gl::Phase2TraceScope disabled("test.disabled.cpu", 0, false, true);
    ASSERT_EQ(gl::phase2TraceDepth(), uint32_t(0));
}
