/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "parked_worker_pool.hpp"

#include "worker_context.hpp"

#include <algorithm>
#include <cassert>

namespace gl {

    /// @brief Stop and join every worker.
    ///
    /// @details See the declaration.
    ///
    /// @return Nothing.
    /// @invariant No round runs (asserted).
    ParkedWorkerPool::~ParkedWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            assert(!roundOpen_ && active_ == 0 && "a parked worker pool is destroyed during a round");
            stopping_ = true;
        }
        wake_.notify_all();
        for (unsigned k = 0; k < workers_; ++k) threads_[k].join();
    }

    /// @brief Create the workers and wait until every one of them waits for
    ///        work.
    ///
    /// @details See the declaration. The workers are created while the
    /// mutex is held; each one counts itself parked under the mutex, which
    /// the wait below releases.
    ///
    /// @param workers Number of workers, at most `kMaxWorkers`.
    /// @return Nothing.
    /// @invariant Called once per pool (asserted).
    void ParkedWorkerPool::start(unsigned workers) {
        assert(workers <= kMaxWorkers && "a parked worker pool holds at most kMaxWorkers workers");
        std::unique_lock<std::mutex> lock(mutex_);
        assert(!started_ && "a parked worker pool starts once");
        started_ = true;
        workers_ = workers;
        for (unsigned k = 0; k < workers; ++k) threads_[k] = std::thread(&ParkedWorkerPool::work, this, k);
        settled_.wait(lock, [this] { return parked_ == workers_; });
    }

    /// @brief Whether `start` has run.
    ///
    /// @details See the declaration.
    ///
    /// @return True once the pool was started.
    bool ParkedWorkerPool::started() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return started_;
    }

    /// @brief The number of workers `start` created.
    ///
    /// @details See the declaration.
    ///
    /// @return The worker count.
    unsigned ParkedWorkerPool::workerCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return workers_;
    }

    /// @brief Run one round: the calling thread and up to @p helpers workers
    ///        each call @p job once with @p context.
    ///
    /// @details See the declaration. The round is published under the
    /// mutex and the workers are woken after it is released; the caller
    /// closes the round for new workers as soon as its own call of the job
    /// has returned, since every work item has been taken by then.
    ///
    /// @param helpers Workers that may join; at most `workerCount()`.
    /// @param job     The round's job; not null.
    /// @param context The job's argument, valid until `run` returns.
    /// @return Once every participant has returned from @p job.
    /// @invariant The pool was started and no other round runs, also not a
    ///            round whose job makes this call (asserted).
    void ParkedWorkerPool::run(unsigned helpers, Job job, void* context) {
        assert(job != nullptr && "a round of a parked worker pool needs a job");
        {
            std::lock_guard<std::mutex> lock(mutex_);
            assert(started_ && "a round runs on a started parked worker pool");
            assert(helpers <= workers_ && "a round asks for at most every worker of the pool");
            assert(!roundOpen_ && active_ == 0 && "a parked worker pool runs one round at a time");
            if (helpers != 0) {
                job_ = job;
                indexedJob_ = nullptr;
                context_ = context;
                seats_ = helpers;
                roundOpen_ = true;
                ++round_;
            }
        }
        if (helpers == 0) {
            job(context);
            return;
        }
        wake_.notify_all();
        job(context);
        std::unique_lock<std::mutex> lock(mutex_);
        roundOpen_ = false;
        seats_ = 0;
        settled_.wait(lock, [this] { return active_ == 0; });
        job_ = nullptr;
        indexedJob_ = nullptr;
        context_ = nullptr;
    }

    /// @brief Dispatch an indexed job across @p helpers pool threads plus caller slot `helpers`.
    /// @details Synchronizes round open/close with `mutex_` and `settled_`. Runs synchronously on
    /// slot `0` when `helpers == 0`.
    /// @param helpers Number of background pool threads to wake (`0..workerCount()`).
    /// @param job     Worker entry receiving its slot ordinal `[0..helpers]` and @p context.
    /// @param context Opaque caller context passed through to @p job.
    /// @return Nothing (joins all active workers before return).
    void ParkedWorkerPool::runIndexed(unsigned helpers, IndexedJob job, void* context) {
        assert(job != nullptr && "an indexed round of a parked worker pool needs a job");
        {
            std::lock_guard<std::mutex> lock(mutex_);
            assert(started_ && "an indexed round runs on a started parked worker pool");
            assert(helpers <= workers_ && "an indexed round asks for at most every worker of the pool");
            assert(!roundOpen_ && active_ == 0 && "a parked worker pool runs one round at a time");
            if (helpers != 0) {
                job_ = nullptr;
                indexedJob_ = job;
                context_ = context;
                seats_ = helpers;
                roundOpen_ = true;
                ++round_;
            }
        }
        const int previousCore = WorkerContext::coreId();
        if (helpers == 0) {
            WorkerContext::setCoreId(0);
            job(0, context);
            WorkerContext::setCoreId(previousCore);
            return;
        }
        wake_.notify_all();
        WorkerContext::setCoreId(static_cast<int>(helpers));
        job(helpers, context);
        WorkerContext::setCoreId(previousCore);
        std::unique_lock<std::mutex> lock(mutex_);
        roundOpen_ = false;
        seats_ = 0;
        settled_.wait(lock, [this] { return active_ == 0; });
        job_ = nullptr;
        indexedJob_ = nullptr;
        context_ = nullptr;
    }

    /// @brief The body of worker @p slot: park, join rounds with a free seat,
    ///        stop on request.
    ///
    /// @details See the declaration.
    ///
    /// @param slot The worker's slot.
    /// @return When the pool stops.
    void ParkedWorkerPool::work(unsigned slot) {
        WorkerContext::setCoreId(static_cast<int>(slot));
        std::unique_lock<std::mutex> lock(mutex_);
        ++parked_;
        settled_.notify_all();
        uint64_t seen = round_;
        for (;;) {
            wake_.wait(lock, [&] { return stopping_ || round_ != seen; });
            if (stopping_) return;
            seen = round_;
            if (!roundOpen_ || seats_ == 0) continue;
            const unsigned seat = --seats_;
            ++active_;
            const IndexedJob indexedJob = indexedJob_;
            const Job job = job_;
            void* const context = context_;
            lock.unlock();
            if (indexedJob != nullptr) {
                WorkerContext::setCoreId(static_cast<int>(seat));
                indexedJob(seat, context);
                WorkerContext::setCoreId(static_cast<int>(slot));
            } else {
                job(context);
            }
            lock.lock();
            assert(active_ > 0);
            if (--active_ == 0) settled_.notify_all();
        }
    }

    /// @brief The process's pool for the counterexample filter's fact join.
    ///
    /// @details See the declaration.
    ///
    /// @return The pool.
    ParkedWorkerPool& ceJoinWorkerPool() {
        static ParkedWorkerPool pool;
        return pool;
    }

    /// @brief Start the fact join's pool with one worker per logical core
    ///        beside the calling thread, once per process.
    ///
    /// @details See the declaration.
    ///
    /// @param logicalCores The machine's logical cores; at least one.
    /// @return Nothing.
    void startCeJoinWorkerPool(unsigned logicalCores) {
        assert(logicalCores >= 1 && "the fact join's pool needs the logical core count");
        const unsigned workers = (std::min)(logicalCores - 1, ParkedWorkerPool::kMaxWorkers);
        ParkedWorkerPool& pool = ceJoinWorkerPool();
        if (pool.started()) {
            assert(pool.workerCount() == workers && "the fact join's pool is started with one worker count");
            return;
        }
        pool.start(workers);
    }

    /// @brief Lazily start `ceJoinWorkerPool()` using hardware concurrency and return worker count.
    /// @details Calls `startCeJoinWorkerPool` if not yet started.
    /// @return Active worker count in `ceJoinWorkerPool()`.
    unsigned ensureCeJoinWorkerPoolStarted() {
        ParkedWorkerPool& pool = ceJoinWorkerPool();
        if (!pool.started()) {
            const unsigned cores = (std::max)(1u, std::thread::hardware_concurrency());
            startCeJoinWorkerPool(cores);
        }
        return pool.workerCount();
    }

}  // namespace gl
