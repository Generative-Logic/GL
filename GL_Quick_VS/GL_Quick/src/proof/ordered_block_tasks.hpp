/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "worker_context.hpp"

#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gl {

/// @brief One recorded piece of grid-build seed work and the blocks it writes.
///
/// @details
/// `first` is the block the work writes; `second` is a further block it may
/// write (a goal seed's admission block, `AdmissionMemory::goalAdmissionBlock`),
/// or `nullptr`. The blocks serve only as ordering keys: the runner never
/// dereferences them.
struct BlockTask {
    const void* first = nullptr;
    const void* second = nullptr;
    std::function<void()> work;
};

/// @brief Run recorded block tasks on worker threads, every block's tasks in
///        their recorded order.
///
/// @details
/// Each block (every distinct `first` / `second` key) has a queue of the tasks
/// that write it, in recorded order. A task runs when it heads the queue of
/// each of its blocks, so two tasks that share a block never overlap and run
/// in their recorded order, while tasks on different blocks run at the same
/// time. The lowest unfinished task always heads all its queues, so the sweep
/// cannot stall. A worker binds its slot (`WorkerContext::setCoreId`) for the
/// whole sweep and the task's blocks (`WorkerContext::setSeedTaskBlocks`)
/// around each task, then calls @p afterTask with its slot (the grid build
/// releases the slot's scratch there). Returns after every task ran; their
/// writes are visible to the caller.
///
/// @param tasks       The tasks in recorded order; consumed (each `work` runs
///                    exactly once).
/// @param workerCount Number of worker threads, at least 1; worker `s` uses
///                    slot `s`.
/// @param afterTask   Called on the worker thread after each task, with the
///                    worker's slot.
/// @return Nothing.
/// @invariant Tasks sharing a block run one at a time, in recorded order.
/// @see ProofGridBuilder::prepareBatch, WorkerContext::seedTaskMayWrite.
inline void runBlockTasksInOrder(std::vector<BlockTask>& tasks, unsigned workerCount,
                                 const std::function<void(unsigned)>& afterTask) {
    assert(workerCount >= 1 && "runBlockTasksInOrder: no worker");
    if (tasks.empty()) return;
    const std::size_t taskN = tasks.size();
    // Per block: the indices of the tasks that write it, in recorded order,
    // and the position of the block's next unfinished task.
    struct BlockQueue {
        std::vector<uint32_t> tasks;
        std::size_t next = 0;
    };
    std::unordered_map<const void*, BlockQueue> queues;
    queues.reserve(taskN);
    for (std::size_t i = 0; i < taskN; ++i) {
        assert(tasks[i].first != nullptr && tasks[i].work
            && "runBlockTasksInOrder: a task without its block or its work");
        assert(tasks[i].second != tasks[i].first
            && "runBlockTasksInOrder: a task names its block twice");
        queues[tasks[i].first].tasks.push_back(static_cast<uint32_t>(i));
        if (tasks[i].second != nullptr)
            queues[tasks[i].second].tasks.push_back(static_cast<uint32_t>(i));
    }
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<uint32_t> ready;
    std::vector<uint8_t> queued(taskN, 0);
    std::size_t finished = 0;
    // Under the mutex: whether task i heads the queue of each of its blocks.
    const auto heads = [&](uint32_t i) {
        const BlockQueue& a = queues.at(tasks[i].first);
        if (a.tasks[a.next] != i) return false;
        if (tasks[i].second == nullptr) return true;
        const BlockQueue& b = queues.at(tasks[i].second);
        return b.tasks[b.next] == i;
    };
    const auto offer = [&](uint32_t i) {
        if (queued[i] == 0 && heads(i)) {
            queued[i] = 1;
            ready.push_back(i);
        }
    };
    for (std::size_t i = 0; i < taskN; ++i) offer(static_cast<uint32_t>(i));
    assert(!ready.empty() && "runBlockTasksInOrder: the first task is not ready");

    const auto worker = [&](unsigned slot) {
        WorkerContext::setCoreId(static_cast<int>(slot));
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            wake.wait(lock, [&] { return !ready.empty() || finished == taskN; });
            if (ready.empty()) break;
            const uint32_t i = ready.front();
            ready.pop_front();
            lock.unlock();
            WorkerContext::setSeedTaskBlocks(tasks[i].first, tasks[i].second);
            tasks[i].work();
            WorkerContext::setSeedTaskBlocks(nullptr, nullptr);
            afterTask(slot);
            lock.lock();
            ++finished;
            for (const void* block : { tasks[i].first, tasks[i].second }) {
                if (block == nullptr) continue;
                BlockQueue& q = queues.at(block);
                assert(q.tasks[q.next] == i && "runBlockTasksInOrder: a task ran out of its block's order");
                ++q.next;
                if (q.next < q.tasks.size()) offer(q.tasks[q.next]);
            }
            wake.notify_all();
        }
        lock.unlock();
        WorkerContext::setCoreId(-1);
    };
    const unsigned threadN = static_cast<unsigned>(std::min<std::size_t>(workerCount, taskN));
    std::vector<std::thread> pool;
    pool.reserve(threadN);
    for (unsigned s = 0; s < threadN; ++s) pool.emplace_back(worker, s);
    for (std::thread& t : pool) t.join();
    assert(finished == taskN && "runBlockTasksInOrder: a task did not run");
}

}  // namespace gl
