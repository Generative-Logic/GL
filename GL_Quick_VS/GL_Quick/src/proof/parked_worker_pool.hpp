/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace gl {

    /// @brief A fixed set of worker threads, created once and parked between
    ///        jobs, that runs short parallel jobs without creating a thread.
    ///
    /// @details
    /// `start` creates the workers and returns when every one of them waits
    /// for work. `run` lets the calling thread and up to the requested number
    /// of workers run one job, a round; it returns when every participant
    /// has returned from the job. The job takes its work items from state its
    /// context shares (an atomic counter), so it returns only when no item is
    /// left; once the caller's own call has returned, no further worker joins
    /// the round.
    ///
    /// The pool exists because a thread created while another thread loads a
    /// library begins to run only when that load has ended. A parked worker is
    /// woken by a condition variable, which needs no loader work, so the pool
    /// serves every round at once, and a round pays no thread start.
    ///
    /// Worker `k` runs with worker slot `k` (`WorkerContext::setCoreId`), so
    /// the per-slot scratch arenas of slot `k` are its own; the calling
    /// thread keeps its own slot. One round at a time (asserted); `run`
    /// allocates nothing.
    ///
    /// @invariant Every worker waits for a round or runs the current round's
    ///            job; `run` returns only after every worker that joined the
    ///            round has returned from the job.
    /// @see ceJoinWorkerPool, Prover::runCeFactJoinRound.
    class ParkedWorkerPool {
    public:
        /// The job of a round, called once by each participant with the
        /// round's context.
        using Job = void (*)(void* context);
        /// The job of an indexed round, called once by each participant with
        /// its dense 0-based participant index (`0..helpers`) and context.
        using IndexedJob = void (*)(unsigned participant, void* context);

        /// The most workers a pool holds.
        static constexpr unsigned kMaxWorkers = 512;

        /// @brief Construct a pool without workers.
        ///
        /// @details No thread exists until `start`.
        ///
        /// @return Nothing.
        ParkedWorkerPool() = default;

        /// @brief Stop and join every worker.
        ///
        /// @details Wakes the parked workers with the stop request and joins
        /// them; a pool never started has nothing to join.
        ///
        /// @return Nothing.
        /// @invariant No round runs (asserted).
        ~ParkedWorkerPool();

        ParkedWorkerPool(const ParkedWorkerPool&) = delete;
        ParkedWorkerPool& operator=(const ParkedWorkerPool&) = delete;

        /// @brief Create the workers and wait until every one of them waits
        ///        for work.
        ///
        /// @details
        /// Worker `k` (0 <= k < @p workers) takes worker slot `k`. The call
        /// returns once each worker has run its first statement and parked,
        /// so the loader's start of every worker thread has ended before the
        /// caller goes on. Zero workers is a pool whose rounds run on the
        /// caller alone.
        ///
        /// @param workers Number of workers, at most `kMaxWorkers`.
        /// @return Nothing.
        /// @invariant Called once per pool (asserted).
        void start(unsigned workers);

        /// @brief Whether `start` has run.
        ///
        /// @details True from the start of `start` on.
        ///
        /// @return True once the pool was started.
        bool started() const;

        /// @brief The number of workers `start` created.
        ///
        /// @details Zero before `start`.
        ///
        /// @return The worker count.
        unsigned workerCount() const;

        /// @brief Run one round: the calling thread and up to @p helpers
        ///        workers each call @p job once with @p context.
        ///
        /// @details
        /// The round opens with @p helpers seats; the parked workers are
        /// woken, and each worker that finds a free seat runs the job. The
        /// caller runs the job itself, then closes the round, so a worker
        /// that wakes later finds it closed and parks again, and waits until
        /// every worker that joined has returned. With zero helpers the job
        /// runs on the caller alone and no worker is woken. The job must
        /// return only when no work item of the round is left.
        ///
        /// @param helpers Workers that may join; at most `workerCount()`.
        /// @param job     The round's job; not null.
        /// @param context The job's argument, valid until `run` returns.
        /// @return Once every participant has returned from @p job.
        /// @invariant The pool was started and no other round runs, also not
        ///            a round whose job makes this call (asserted).
        void run(unsigned helpers, Job job, void* context);

        /// @brief Run one indexed round: the calling thread (`participant =
        ///        @p helpers`) and up to @p helpers parked workers (`participant`
        ///        in `0..helpers-1`) each call @p job once with @p context.
        ///
        /// @details
        /// Each participant runs with `WorkerContext::coreId()` equal to its
        /// dense `participant` index (`0..helpers`) and restores the thread's
        /// prior `coreId()` on return. With zero helpers, runs on the caller
        /// alone as participant `0`.
        ///
        /// @param helpers Workers that may join; at most `workerCount()`.
        /// @param job     The round's indexed job; not null.
        /// @param context The job's argument, valid until `runIndexed` returns.
        /// @return Once every participant has returned from @p job.
        void runIndexed(unsigned helpers, IndexedJob job, void* context);

    private:
        /// @brief The body of worker @p slot: park, join rounds with a free
        ///        seat, stop on request.
        ///
        /// @details Sets the worker slot, counts itself parked for `start`,
        /// then waits for a new round or the stop request; it runs the job of
        /// every round it finds open with a seat left and signals the caller
        /// when it was the last participant to return.
        ///
        /// @param slot The worker's slot.
        /// @return When the pool stops.
        void work(unsigned slot);

        mutable std::mutex mutex_;
        // Parked workers wait here for a new round or the stop request.
        std::condition_variable wake_;
        // `start` waits here until every worker is parked; `run` until every
        // worker that joined has returned.
        std::condition_variable settled_;
        std::thread threads_[kMaxWorkers];
        unsigned workers_ = 0;
        unsigned parked_ = 0;
        bool started_ = false;
        bool stopping_ = false;
        // Rounds opened so far; a worker joins a round it has not seen.
        uint64_t round_ = 0;
        // Workers may still join the current round.
        bool roundOpen_ = false;
        // Seats of the current round still free.
        unsigned seats_ = 0;
        // Workers running the current round's job.
        unsigned active_ = 0;
        Job job_ = nullptr;
        IndexedJob indexedJob_ = nullptr;
        void* context_ = nullptr;
    };

    /// @brief The process's pool for the counterexample filter's fact join.
    ///
    /// @details One pool per process, started by `startCeJoinWorkerPool`
    /// at the parameter load; joined at process exit.
    ///
    /// @return The pool.
    /// @see startCeJoinWorkerPool, Prover::runCeFactJoinRound.
    ParkedWorkerPool& ceJoinWorkerPool();

    /// @brief Start the fact join's pool with one worker per logical core
    ///        beside the calling thread, once per process.
    ///
    /// @details
    /// The first call starts `ceJoinWorkerPool()` with `logicalCores - 1`
    /// workers, at most `ParkedWorkerPool::kMaxWorkers`; the calling thread
    /// is the round's other participant. A later call finds the pool
    /// started and asserts the same worker count. `ProverInitialization`
    /// calls it at the parameter load.
    ///
    /// @param logicalCores The machine's logical cores; at least one.
    /// @return Nothing.
    /// @see ceJoinWorkerPool, ProverInitialization::initialize.
    void startCeJoinWorkerPool(unsigned logicalCores);

    /// @brief Start `ceJoinWorkerPool()` if not yet started and return its
    ///        worker count (`hardware_concurrency() - 1`).
    /// @details Uses `std::thread::hardware_concurrency()` when starting lazily; safe across repeated calls.
    /// @return Pool worker count (excluding calling main/coordinator thread).
    unsigned ensureCeJoinWorkerPoolStarted();

}  // namespace gl
