/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"

#include <cstddef>
#include <vector>

TEST(unit_harness, the_gate_deals_every_worker_round_robin) {
    const std::vector<unsigned> expected = { 0, 1, 2, 0, 1, 2 };
    for (std::size_t ordinal = 0; ordinal < expected.size(); ++ordinal)
        ASSERT_EQ(gl::tests::assignedWorker(ordinal, 3), expected[ordinal]);
}

TEST(unit_harness, a_single_worker_runs_every_test) {
    ASSERT_EQ(gl::tests::assignedWorker(0, 1), 0u);
    ASSERT_EQ(gl::tests::assignedWorker(41, 1), 0u);
}

TEST(unit_harness, default_worker_count_is_half_the_threads_within_one_to_twelve) {
    ASSERT_EQ(gl::tests::defaultWorkerCount(0), 1u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(1), 1u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(2), 1u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(8), 4u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(24), 12u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(32), 12u);
    ASSERT_EQ(gl::tests::defaultWorkerCount(128), 12u);
}
