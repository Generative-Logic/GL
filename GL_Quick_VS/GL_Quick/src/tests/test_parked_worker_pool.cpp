/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Direct unit tests of `ParkedWorkerPool` and the fact join's
///        process-wide pool.
///
/// @details
/// The rounds are checked for exactly-once coverage of their items, the
/// worker slots of the helpers, a round without helpers, the wait for a
/// helper that joined, and many rounds in a row. The guarded preconditions
/// are reached by `parked_worker_pool.assertion_probe`, which
/// `.scripts/tests/test_parked_worker_pool.py` runs once per mode in a child
/// process and expects to assert.

#include "test_harness.hpp"
#include "../proof/parked_worker_pool.hpp"
#include "../proof/worker_context.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

namespace {

    // Items of a round, each taken once through the shared counter.
    struct CountingRound {
        std::atomic<std::size_t> next{ 0 };
        std::size_t count = 0;
        std::vector<int>* hits = nullptr;
        std::atomic<int> participants{ 0 };
    };

    // Takes items one at a time until none is left and counts each hit.
    void countItems(void* opaque) {
        CountingRound& round = *static_cast<CountingRound*>(opaque);
        round.participants.fetch_add(1, std::memory_order_relaxed);
        for (;;) {
            const std::size_t item = round.next.fetch_add(1, std::memory_order_relaxed);
            if (item >= round.count) return;
            ++(*round.hits)[item];
        }
    }

    // A round whose participants all wait for each other before they return,
    // so every seat is taken; slots records the worker slot of each.
    struct MeetingRound {
        int expected = 0;
        std::atomic<int> arrived{ 0 };
        std::atomic<int> slots[8];
        std::atomic<bool> timedOut{ false };
        MeetingRound() { for (std::atomic<int>& slot : slots) slot.store(-2); }
    };

    void meet(void* opaque) {
        MeetingRound& round = *static_cast<MeetingRound*>(opaque);
        const int position = round.arrived.fetch_add(1);
        if (position < 8) round.slots[position].store(gl::WorkerContext::coreId());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (round.arrived.load() < round.expected) {
            if (std::chrono::steady_clock::now() > deadline) {
                round.timedOut.store(true);
                return;
            }
            std::this_thread::yield();
        }
    }

    // A round in which the caller returns at once once a helper has joined,
    // while the helper still works for a while.
    struct SlowHelperRound {
        std::atomic<bool> helperIn{ false };
        std::atomic<bool> helperDone{ false };
        std::atomic<bool> timedOut{ false };
    };

    void slowHelper(void* opaque) {
        SlowHelperRound& round = *static_cast<SlowHelperRound*>(opaque);
        if (gl::WorkerContext::coreId() >= 0) {
            round.helperIn.store(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            round.helperDone.store(true);
            return;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!round.helperIn.load()) {
            if (std::chrono::steady_clock::now() > deadline) {
                round.timedOut.store(true);
                return;
            }
            std::this_thread::yield();
        }
    }

    // Records the thread that ran it.
    struct CallerRound {
        std::thread::id ranOn;
        int calls = 0;
    };

    void recordCaller(void* opaque) {
        CallerRound& round = *static_cast<CallerRound*>(opaque);
        round.ranOn = std::this_thread::get_id();
        ++round.calls;
    }

    // Calls the pool's run from inside a job: the probe's nested round.
    gl::ParkedWorkerPool* nestedPool = nullptr;
    void callRunAgain(void* opaque) {
        if (gl::WorkerContext::coreId() >= 0) return;
        CallerRound inner;
        nestedPool->run(0, &recordCaller, &inner);
        static_cast<void>(opaque);
    }

}  // namespace

// A pool reports its workers once started; a pool of no workers runs its
// rounds on the caller.
TEST(parked_worker_pool, start_reports_the_workers) {
    gl::ParkedWorkerPool pool;
    ASSERT_FALSE(pool.started());
    ASSERT_EQ(pool.workerCount(), 0u);
    pool.start(3);
    ASSERT_TRUE(pool.started());
    ASSERT_EQ(pool.workerCount(), 3u);

    gl::ParkedWorkerPool empty;
    empty.start(0);
    ASSERT_TRUE(empty.started());
    CallerRound round;
    empty.run(0, &recordCaller, &round);
    ASSERT_EQ(round.calls, 1);
    ASSERT_TRUE(round.ranOn == std::this_thread::get_id());
}

// Every item of a round is taken exactly once, with any number of helpers,
// over many rounds in a row.
TEST(parked_worker_pool, rounds_take_every_item_once) {
    gl::ParkedWorkerPool pool;
    pool.start(4);
    std::vector<int> hits;
    for (unsigned round = 0; round < 400; ++round) {
        const unsigned helpers = round % 5;
        const std::size_t count = 1 + (round * 37) % 3000;
        hits.assign(count, 0);
        CountingRound work;
        work.count = count;
        work.hits = &hits;
        pool.run(helpers, &countItems, &work);
        for (std::size_t i = 0; i < count; ++i) ASSERT_EQ(hits[i], 1);
        ASSERT_TRUE(work.participants.load() >= 1);
        ASSERT_TRUE(work.participants.load() <= static_cast<int>(helpers) + 1);
    }
}

// The helpers of a round run on their own worker slots, distinct and below
// the worker count; the caller keeps its slot.
TEST(parked_worker_pool, helpers_run_on_their_own_slots) {
    gl::ParkedWorkerPool pool;
    pool.start(4);
    for (unsigned helpers = 1; helpers <= 4; ++helpers) {
        MeetingRound round;
        round.expected = static_cast<int>(helpers) + 1;
        pool.run(helpers, &meet, &round);
        ASSERT_FALSE(round.timedOut.load());
        ASSERT_EQ(round.arrived.load(), static_cast<int>(helpers) + 1);
        std::vector<int> seen;
        for (int i = 0; i < round.expected; ++i) seen.push_back(round.slots[i].load());
        std::sort(seen.begin(), seen.end());
        ASSERT_EQ(seen[0], gl::WorkerContext::coreId());
        for (int i = 1; i < round.expected; ++i) {
            ASSERT_TRUE(seen[static_cast<std::size_t>(i)] >= 0 && seen[static_cast<std::size_t>(i)] < 4);
            ASSERT_TRUE(seen[static_cast<std::size_t>(i)] != seen[static_cast<std::size_t>(i - 1)]);
        }
    }
}

// A round of no helpers runs once on the caller and wakes no worker.
TEST(parked_worker_pool, round_without_helpers_runs_on_the_caller) {
    gl::ParkedWorkerPool pool;
    pool.start(2);
    CallerRound round;
    pool.run(0, &recordCaller, &round);
    ASSERT_EQ(round.calls, 1);
    ASSERT_TRUE(round.ranOn == std::this_thread::get_id());
}

// A round returns only after a helper that joined it has returned, although
// the caller's own part ended long before.
TEST(parked_worker_pool, round_waits_for_a_joined_helper) {
    gl::ParkedWorkerPool pool;
    pool.start(1);
    for (int repeat = 0; repeat < 3; ++repeat) {
        SlowHelperRound round;
        pool.run(1, &slowHelper, &round);
        ASSERT_FALSE(round.timedOut.load());
        ASSERT_TRUE(round.helperIn.load());
        ASSERT_TRUE(round.helperDone.load());
    }
}

// The fact join's pool starts once per process with one worker per further
// logical core; a second start finds it running.
TEST(parked_worker_pool, ce_join_pool_starts_once) {
    const unsigned cores = (std::max)(1u, std::thread::hardware_concurrency());
    gl::startCeJoinWorkerPool(cores);
    gl::startCeJoinWorkerPool(cores);
    ASSERT_TRUE(gl::ceJoinWorkerPool().started());
    ASSERT_EQ(gl::ceJoinWorkerPool().workerCount(),
              (std::min)(cores - 1, gl::ParkedWorkerPool::kMaxWorkers));
    const unsigned ensured = gl::ensureCeJoinWorkerPoolStarted();
    ASSERT_EQ(ensured, gl::ceJoinWorkerPool().workerCount());
    std::vector<int> hits(1000, 0);
    CountingRound work;
    work.count = hits.size();
    work.hits = &hits;
    gl::ceJoinWorkerPool().run(gl::ceJoinWorkerPool().workerCount(), &countItems, &work);
    for (int hit : hits) ASSERT_EQ(hit, 1);
}

TEST(parked_worker_pool, run_indexed_assigns_dense_slots_and_restores_core_id) {
    gl::ParkedWorkerPool pool;
    pool.start(4);
    gl::WorkerContext::setCoreId(77);

    struct IndexedRound {
        std::atomic<std::size_t> next{ 0 };
        std::size_t count = 1000;
        int seenCore[5] = { -2, -2, -2, -2, -2 };
        std::atomic<int> countParticipants{ 0 };
        std::vector<int> hits;
    };

    const gl::ParkedWorkerPool::IndexedJob job = [](unsigned participant, void* opaque) {
        IndexedRound& r = *static_cast<IndexedRound*>(opaque);
        ASSERT_EQ(gl::WorkerContext::coreId(), static_cast<int>(participant));
        r.seenCore[participant] = gl::WorkerContext::coreId();
        r.countParticipants.fetch_add(1, std::memory_order_relaxed);
        for (;;) {
            const std::size_t idx = r.next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= r.count) return;
            ++r.hits[idx];
        }
    };

    {
        IndexedRound zero;
        zero.count = 64;
        zero.hits.assign(zero.count, 0);
        pool.runIndexed(0, job, &zero);
        ASSERT_EQ(zero.countParticipants.load(), 1);
        ASSERT_EQ(zero.seenCore[0], 0);
        ASSERT_EQ(gl::WorkerContext::coreId(), 77);
        for (int h : zero.hits) ASSERT_EQ(h, 1);
    }

    {
        IndexedRound partial;
        partial.count = 1000;
        partial.hits.assign(partial.count, 0);
        pool.runIndexed(2, job, &partial);
        ASSERT_EQ(partial.seenCore[2], 2);
        ASSERT_TRUE(partial.countParticipants.load() >= 1 && partial.countParticipants.load() <= 3);
        ASSERT_EQ(gl::WorkerContext::coreId(), 77);
        for (int h : partial.hits) ASSERT_EQ(h, 1);
    }

    gl::WorkerContext::setCoreId(-1);
}

// The guarded preconditions, one per mode of GL_TEST_PARKED_POOL_PROBE;
// `.scripts/tests/test_parked_worker_pool.py` runs each mode alone and
// expects its assert. Without the variable the test does nothing.
TEST(parked_worker_pool, assertion_probe) {
    const std::string mode = gl::tests::testEnvironment("GL_TEST_PARKED_POOL_PROBE").value_or("");
    if (mode.empty()) return;
    gl::ParkedWorkerPool pool;
    CallerRound round;
    if (mode == "start_twice") {
        pool.start(1);
        pool.start(1);
    } else if (mode == "run_before_start") {
        pool.run(0, &recordCaller, &round);
    } else if (mode == "too_many_helpers") {
        pool.start(2);
        pool.run(3, &recordCaller, &round);
    } else if (mode == "nested_round") {
        pool.start(1);
        nestedPool = &pool;
        pool.run(1, &callRunAgain, &round);
    } else if (mode == "too_many_workers") {
        pool.start(gl::ParkedWorkerPool::kMaxWorkers + 1);
    } else if (mode == "no_job") {
        pool.start(1);
        pool.run(1, nullptr, &round);
    } else if (mode == "no_cores") {
        gl::startCeJoinWorkerPool(0);
    } else if (mode == "run_indexed_no_job") {
        pool.start(1);
        pool.runIndexed(1, nullptr, &round);
    }
    ASSERT_TRUE(false);
}
