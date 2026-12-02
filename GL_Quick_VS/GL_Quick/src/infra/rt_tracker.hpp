/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "parameters.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace gl {

    struct Memory;

    /// @brief Permanent off-by-default runtime-measurement infrastructure.
    ///
    /// @details
    /// Owns one stack-local `RTTracker` per `RT_TRACKER_DECL` scope. The
    /// tracker homes are the phase helpers `performElemPhase1` and
    /// `performElemPhase3` (one logical block each), the processor executor
    /// `performElem2` (one executor part) and the finalize
    /// `Phase2Executor::performElemPhase2` (one logical block; root section
    /// `PH2_FINALIZE`), so one tracker measures one call — see
    /// `docs/agentic_swdd/_meta/rt_measurement.md`.
    /// The tracker walks the LB chain to the root sentinel in its
    /// constructor, records `t_start`, and from that point on attributes
    /// elapsed wall-clock time to labelled sections opened by
    /// `RTScope` RAII helpers. Once the call has been running longer
    /// than `RTMeasurementParameters::RT_TIME_TRIGGER_SECONDS` without
    /// returning, the tracker writes a per-LB textual table to
    /// `.rt/<sanitized-chain>.log` via atomic write-to-tmp + rename,
    /// and refreshes the file on every subsequent scope boundary so a
    /// reader inspecting `.rt/` mid-call sees the latest state.
    ///
    /// @par Lifecycle
    /// One tracker per elementary step. Nothing is
    /// shared with other calls, other threads, or other outer iterations
    /// of `Prover::prove`. Per `I-59`.
    ///
    /// @par Relationship to the hashburst dump
    /// Separate file (`.debug/hashburst_trace.txt` vs `.rt/<chain>.log`),
    /// separate gate (`hashburst_dump::isTargetLB` is a hard-coded chain
    /// match; this infrastructure is a wall-clock-threshold trigger),
    /// separate code path. The hashburst dump is protected by Rule 14;
    /// edits here do not.
    ///
    /// @par Compile-time gate
    /// All RT call sites in the elementary step's phase helpers are guarded by
    /// `#if RT_MEASUREMENT`. When the macro is `0`, every call site is
    /// stripped at preprocess time and the binary is byte-identical to
    /// one that never had the infrastructure. The class definition itself
    /// is compiled unconditionally so unit tests in `src/tests/` can
    /// exercise it regardless of the gate.
    ///
    /// @see docs/_meta/rt_measurement.md
    /// @see D-95
    /// @see I-59
    namespace rt_tracker {

        class RTTracker;

        /// @brief RAII helper that opens a labelled section on construction
        ///        and closes it on destruction.
        ///
        /// @details
        /// Sections nest. The enclosing `RTTracker` keeps a stack of
        /// currently-open scopes; on every open/close, the wall-clock
        /// delta since the previous event is attributed to the
        /// top-of-stack section (exclusive self-time model). Time spent
        /// inside a nested scope is attributed to that nested row, not
        /// to its parent — so the parent's row reflects only its own
        /// code, and percentages do not double-count.
        ///
        /// @par Lifetime
        /// Must not outlive its `RTTracker`. The class is non-copyable
        /// and non-movable; only stack construction is supported.
        ///
        /// @see RTTracker
        /// @see RT_SCOPE
        class RTScope {
        public:
            /// @brief Open a labelled section.
            ///
            /// Appends a fresh `{label, 0, 0, 0}` row to the tracker's
            /// sections array (or finds an existing row with the same
            /// label pointer and increments its `hits` counter), then
            /// pushes the row's index onto the tracker's open-scope
            /// stack. Asserts (per Rule 19) if the array is full.
            ///
            /// @param tracker The owning tracker.
            /// @param label   String literal — the tracker stores the
            ///                pointer, so the storage must outlive the
            ///                tracker. The `RT_SCOPE` macro enforces
            ///                this by accepting only literals.
            RTScope(RTTracker& tracker, const char* label);

            /// @brief Close the section, attributing remaining self-time.
            ~RTScope();

            RTScope(const RTScope&)            = delete;
            RTScope& operator=(const RTScope&) = delete;

        private:
            RTTracker* tracker_;
            int        section_index_;
        };

        /// @brief Per-call timing tracker for the elementary step.
        ///
        /// @details
        /// Construct one stack-local instance per call. Open `RTScope`
        /// RAII blocks around the function's existing phases (mail
        /// absorb, request-generation batches, the fixpoint loop,
        /// post-fixpoint flush, hypo reaction, end-of-burst sanitize).
        /// Inside long inner loops, call `refreshIfTriggered()` every
        /// N iterations so the on-disk table keeps up with the
        /// in-flight call even when no scope is closing.
        ///
        /// @par Storage
        /// The tracker allocates on the heap per call: the row block of
        /// `RT_MAX_SECTIONS` rows, the row cache and the chain strings at
        /// construction, the path strings and aggregate rows of the fold at
        /// destruction, and the streams of the triggered snapshot and the
        /// audit rows. It is debug infrastructure, exempt from Rule 28
        /// (maintainer, 2026-11-21); with `RT_MEASUREMENT` at 0 no home
        /// constructs one.
        ///
        /// @par Filename
        /// The constructor walks `body.parentMemory` to the root
        /// sentinel (empty `exprKey` + `nullptr` parent, per Rule 12),
        /// joins exprKeys with `__` in root → leaf order, replaces
        /// every filesystem-unsafe character (`/ \\ : * ? " < > | ( ) [
        /// ] , space`) with `_`, and caps the final path so that
        /// `.rt/<sanitized>.log` fits within `MAX_PATH`. When the
        /// human-readable chain is too long, the suffix is replaced
        /// by a short hash so two different chains never collide on
        /// the same filename.
        ///
        /// @par Atomic rewrite
        /// `refreshIfTriggered()` first writes the table to
        /// `.rt/<chain>.log.tmp`, then `std::filesystem::rename`s the
        /// temporary file over the live one. A reader inspecting
        /// `.rt/<chain>.log` mid-call therefore sees either the previous
        /// complete snapshot or the new complete snapshot — never a
        /// half-written file.
        ///
        /// @see RTScope
        /// @see I-59
        class RTTracker {
        public:
            using Clock = std::chrono::steady_clock;

            /// @brief Construct a tracker on the production thresholds.
            ///
            /// Uses `RTMeasurementParameters::RT_TIME_TRIGGER_SECONDS`
            /// and `RTMeasurementParameters::RT_MIN_PERCENTAGE`. Walks
            /// the LB chain, builds the human-readable and filename
            /// forms, records `t_start`. Does not open a file.
            ///
            /// @param body The LB the enclosing
            ///        elementary step is processing.
            ///        The reference is borrowed for the constructor body
            ///        only; the tracker does not retain it.
            explicit RTTracker(const Memory& body);

            /// @brief Construct a tracker on caller-supplied thresholds.
            ///
            /// Test-only entry. Production code uses the one-argument
            /// constructor exclusively.
            ///
            /// @param body              See the production constructor.
            /// @param triggerSeconds    Override for
            ///                          `RT_TIME_TRIGGER_SECONDS`.
            /// @param minPercentage     Override for
            ///                          `RT_MIN_PERCENTAGE`.
            RTTracker(const Memory& body, int triggerSeconds, int minPercentage);

            /// @brief Close any still-open scope and stop measuring.
            ///
            /// Does not perform a final dump: the most recent
            /// `refreshIfTriggered()` (whether from a scope close or an
            /// inner-loop refresh) has already written the latest
            /// snapshot, and a call that finishes under the threshold
            /// leaves no artefact by design.
            ~RTTracker();

            RTTracker(const RTTracker&)            = delete;
            RTTracker& operator=(const RTTracker&) = delete;

            /// @brief Stamp the currently-open scope with an iteration
            ///        count.
            ///
            /// Adds `n` to the top-of-stack section's `iterations` field.
            /// Used by inner loops (the fixpoint loop in particular) to
            /// expose an average-per-iteration figure on the dumped
            /// table. Asserts (per Rule 19) if no scope is currently
            /// open.
            ///
            /// @param n Number of inner-loop iterations to accumulate.
            void noteIterations(int64_t n);

            /// @brief Refresh the on-disk table if the trigger has fired.
            ///
            /// Called automatically on every scope close with the close's
            /// own timestamp, so a scope costs two clock reads (open and
            /// close). Also called manually inside long inner loops every N
            /// iterations so the on-disk table tracks an in-flight call even
            /// when no scope is closing. A no-op if the call has not yet been
            /// running longer than the trigger threshold at @p now.
            ///
            /// @param now The time to test against the trigger; the default
            ///        reads the clock.
            /// @return Nothing.
            void refreshIfTriggered(Clock::time_point now = Clock::now());

            /// @brief Human-readable LB chain (root → leaf).
            ///
            /// Test accessor; the production caller never reads this.
            const std::string& chainHuman() const { return chain_human_; }

            /// @brief Sanitized chain used to derive the filename.
            ///
            /// Test accessor; the production caller never reads this.
            const std::string& chainFilename() const { return chain_filename_; }

            /// @brief Whether a selected audit chain names this tracker's block.
            ///
            /// @details
            /// `GL_RT_AUDIT_CHAIN` selects one block for the per-call section
            /// audit without the hashburst dump or any temporary matcher. The
            /// selection is the block's complete chain in either printed
            /// orientation: root to leaf with ` -> ` separators (the audit's own
            /// `chain=` field) or leaf to root with ` <- ` separators ending in
            /// `(root)` (the `[RT-LB]` rows of `.rt/burst_phases.log`). Only an
            /// exact match of every element selects (full chain, Rule 12); an
            /// empty selection selects nothing.
            ///
            /// @param chainHuman The tracker's root-to-leaf chain (`chainHuman()`).
            /// @param selected The selection text, possibly empty.
            /// @return True exactly when @p selected names the same chain.
            /// @see chainHuman, RTTracker::~RTTracker (the `.debug/rt_audit.log` writer).
            static bool auditChainSelects(const std::string& chainHuman,
                                          const std::string& selected);

        private:
            bool audit_target_{false};
            bool chain_audit_{false};
            friend class RTScope;
            friend class RTScopeHere;
            friend class RTRecordKinds;

            /// Push a new open scope onto the stack; return the section
            /// index. Allocates the row at the array's tail if no
            /// prior row carries the same `label` pointer (label
            /// pointer equality, not string equality — the macro
            /// guarantees identical string literals share an address).
            /// One clock read (`chargeElapsedToTop_` then `pushSection_`).
            int  openSection_(const char* label);

            /// Pop the top-of-stack open scope, attributing remaining
            /// self-time to the section at `sectionIndex`. Asserts on
            /// stack mismatch (per Rule 19). One clock read, shared with
            /// the trigger check.
            void closeSection_(int sectionIndex);

            /// @brief Close the open section @p openIndex and open @p label
            ///        in its place, sharing one clock read.
            ///
            /// @details
            /// The record-loop accumulator (`RTRecordKinds`) calls this at
            /// every record boundary: the time since the last event goes to
            /// the closing section, the trigger is checked with the same
            /// timestamp, and @p label opens under the same parent.
            ///
            /// @param openIndex The innermost open section (asserted), -1 for
            ///        a depth-saturated one, or -2 when nothing is open yet.
            /// @param label String literal of the section to open.
            /// @return The opened section's index, -1 when depth-saturated.
            int  switchSection_(int openIndex, const char* label);

            /// @brief Find or create the row (@p label, innermost open
            ///        section) and push it, without reading the clock.
            ///
            /// @details
            /// The push half of `openSection_` and `switchSection_`: depth
            /// saturation (a virtual scope beyond `RT_MAX_OPEN_DEPTH`),
            /// recursion collapsing onto a live section of the same label,
            /// the row cache, the row allocation and the hit count.
            ///
            /// @param label String literal of the section.
            /// @return The pushed section's index, -1 when depth-saturated.
            int  pushSection_(const char* label);

            /// Add the wall-clock delta from the last event to @p now to the
            /// top-of-stack section's `self_ns`, then start the next window
            /// at @p now. Called from every open / close / switch boundary
            /// with that boundary's single clock read.
            void chargeElapsedToTop_(Clock::time_point now);

            /// Write the latest table to `.rt/<chain>.log.tmp`, then
            /// `std::filesystem::rename` over the live file. Creates
            /// `.rt/` if absent.
            ///
            /// @param finished When true, header reads
            ///        `Total elapsed in this call : X.XX s   (finished)`
            ///        instead of `(still running)`. Called once from the
            ///        destructor for any tracker that ever crossed the
            ///        trigger.
            void writeSnapshot_(bool finished = false);

            /// Fold this call's sections into the process-wide aggregate
            /// (see `resetRtAggregate` / `dumpRtAggregate`). Called once
            /// from the destructor, after the final self-time charge,
            /// for EVERY tracker — trigger-independent.
            void accumulateAggregate_();

            /// Build the root → leaf chain string of `body.exprKey`s.
            static std::string buildChainHuman_(const Memory& body);

            /// Convert the human-readable chain into a filesystem-safe
            /// filename (no extension). Caps length and appends a short
            /// hash on overflow.
            static std::string sanitizeForFilename_(const std::string& chain);

            struct Section {
                const char* label;
                int64_t     self_ns;
                int         hits;
                int64_t     iterations;   // byte / entry tallies overflow int32 per burst
                /// Index of the section that was innermost-open when this
                /// one first opened, or -1 at tracker top level. Sections
                /// are keyed by (label, parentIdx), so one label opened
                /// under two different parents yields two rows — the
                /// per-parent attribution the REQGEN batch split needs.
                int         parentIdx;
            };

            /// Row storage — `RT_MAX_SECTIONS` rows on the heap, allocated
            /// once per tracker (a cold per-burst allocation, never on the
            /// per-scope path): at a few thousand rows the array no longer
            /// fits a worker's stack frame beside the door recursion.
            std::unique_ptr<Section[]> sections_;
            int              section_count_;
            /// Direct-mapped (label pointer, parent index) -> row index cache
            /// in front of the linear row scan, so a scope open stays O(1)
            /// when a tracker carries thousands of rows. A miss falls back to
            /// the scan and refills the slot; -1 = empty.
            static constexpr int kRowCacheSize = 4096;   // power of two
            std::unique_ptr<int[]> row_cache_;
            int              open_stack_[RTMeasurementParameters::RT_MAX_OPEN_DEPTH];
            int              open_depth_;
            /// Count of currently-open VIRTUAL scopes — opens that arrived
            /// with the stack at RT_MAX_OPEN_DEPTH and were saturated (not
            /// pushed; their time folds into the innermost tracked section).
            int              virtual_depth_;
            /// Deepest nesting this call ever reached, virtual frames
            /// included — the evidence row for how deep a re-entrant
            /// production chain went.
            int              peak_open_depth_;
            Clock::time_point t_start_;
            Clock::time_point t_last_event_;
            Clock::time_point t_last_refresh_;
            std::string      chain_human_;
            std::string      chain_filename_;
            int              trigger_seconds_;
            int              min_percentage_;
            int              hashburst_index_;
            bool             ever_dumped_;
        };

        /// @brief Hashburst index for the current `prove()` outer iteration.
        ///
        /// Set by `prove()` immediately before each `proveKernel` call so
        /// every `RTTracker` constructed during that burst captures the
        /// same index. Worker threads read it during their
        /// elementary-step phase sweeps; main thread writes it
        /// between bursts (no concurrent write while workers run).
        /// Initialised to `-1` so any read before `prove()` first sets it
        /// is identifiably "not in a burst".
        extern int g_currentHashburstIndex;

        /// @brief Thread-local pointer to the currently-active tracker.
        ///
        /// Set by `RTTracker`'s constructor, cleared by its destructor.
        /// Lets the `RT_SCOPE_HERE` / `RT_REFRESH_HERE` macros (used by
        /// inner request-generation functions called from
        /// the elementary step's phase helpers) find the per-call tracker
        /// without threading it through every function signature.
        /// `nullptr` when no tracker is active on this thread — the
        /// "here" macros tolerate the null pointer and no-op.
        extern thread_local RTTracker* g_currentThreadTracker;

        /// @brief RAII helper that opens a labelled section on the
        ///        currently-active thread tracker, if any.
        ///
        /// @details Symmetric to `RTScope` but reads the tracker from
        /// `g_currentThreadTracker` instead of taking it by reference.
        /// When no tracker is active on this thread (e.g. called outside
        /// any `RT_TRACKER_DECL` scope), construction is a no-op.
        class RTScopeHere {
        public:
            explicit RTScopeHere(const char* label);
            ~RTScopeHere();
            RTScopeHere(const RTScopeHere&) = delete;
            RTScopeHere& operator=(const RTScopeHere&) = delete;
        private:
            RTTracker* tracker_;
            int        section_index_;
        };

        /// @brief Per-kind accumulator over a record loop on the thread's
        ///        tracker: one clock read per record boundary.
        ///
        /// @details
        /// A loop over many small records would pay two clock reads per
        /// scope per record with `RT_SCOPE_HERE` leaf scopes. Instead, each
        /// record calls `next` with the label of its kind once, where its
        /// kind is known: the time since the previous boundary goes to the
        /// previous record's kind section and the new kind's section opens
        /// under the same parent, sharing one clock read. The kind sections
        /// are ordinary rows (hits = records of the kind, `iter` as noted
        /// while the kind is innermost), and scopes opened during a record
        /// nest under its kind. The destructor closes the last kind. Without
        /// a tracker on the thread every call is a no-op.
        ///
        /// @par Lifetime
        /// Stack-only, inside the scope that holds the loop, and destroyed
        /// before that scope closes (declare it after that scope).
        ///
        /// @see RT_RECORD_KINDS, RT_RECORD_KIND, RTTracker
        class RTRecordKinds {
        public:
            /// @brief Bind the thread's tracker; no kind is open yet.
            ///
            /// @details
            /// Reads `g_currentThreadTracker` once and reads no clock; the
            /// first `next` opens the first kind. With no tracker on the
            /// thread the accumulator stays inert.
            ///
            /// @return The accumulator, before its first record.
            RTRecordKinds();

            /// @brief Close the open kind section, if any.
            ///
            /// @details
            /// One clock read when a kind is open: the last record's time
            /// goes to its kind, then the section pops, so the enclosing
            /// loop scope can close in order.
            ///
            /// @return Nothing.
            ~RTRecordKinds();

            RTRecordKinds(const RTRecordKinds&) = delete;
            RTRecordKinds& operator=(const RTRecordKinds&) = delete;

            /// @brief Record boundary: close the open kind (if any) and open
            ///        @p label, with one clock read.
            ///
            /// @details
            /// Calls `RTTracker::switchSection_`: the time since the last
            /// event goes to the open kind (or, before the first record, to
            /// the enclosing section), the trigger is checked, and @p label
            /// opens under the enclosing section with one more hit.
            ///
            /// @param label String literal naming the record's kind.
            /// @return Nothing.
            void next(const char* label);

        private:
            RTTracker* tracker_;
            /// Open kind's section index, -1 when depth-saturated, -2 before
            /// the first `next`.
            int        open_;
        };

        /// @brief Reset the process-wide RT aggregate to empty.
        ///
        /// @details
        /// The aggregate is the cross-burst sink: every `RTTracker`
        /// destructor folds its per-call sections into a process-wide
        /// table keyed by the full open-scope path (root → leaf labels
        /// joined with " > "), regardless of whether
        /// the call ever crossed the dump trigger — so the aggregate
        /// covers EVERY burst, while the per-LB `.rt/<chain>.log` files
        /// remain trigger-gated per-call snapshots. This is the one
        /// documented exception to I-59's per-call scope: the aggregate
        /// is additive-only, mutex-guarded on the cold destructor path,
        /// read by nothing in the prover — a dump-only telemetry sink,
        /// never a proof input (Rule 16 discipline).
        ///
        /// Test-and-startup entry; production code calls it never (the
        /// aggregate lives for the process, one batch per process).
        void resetRtAggregate();

        /// @brief Write the process-wide RT aggregate table to @p path.
        ///
        /// @details
        /// Renders every full-path row with cumulative seconds,
        /// hits, and iteration counts, sorted by descending seconds,
        /// plus a header carrying the number of contributing tracker
        /// calls (bursts) and their summed lifetimes ("burst-seconds" —
        /// bursts run in parallel, so the sum exceeds wall-clock), and one
        /// attributed / wall line per tree — phase 1, phase 3, phase 2 and
        /// the finalize (root section `PH2_FINALIZE`; see
        /// `addRtFinalizeWallSeconds`).
        /// Percentages are of total attributed nanoseconds. Atomic
        /// write-to-tmp + rename like the per-call snapshot; failures
        /// retry then return silently (instrumentation never crashes
        /// the prover).
        ///
        /// @param path Destination file path (caller chooses folder).
        void dumpRtAggregate(const std::string& path);

        /// @brief Accumulate one iteration's phase wall-clock into the
        ///        aggregate (single-timeline seconds, NOT worker-seconds).
        ///
        /// @details
        /// Called from `proveKernel` once per iteration for phase 1 and
        /// phase 3 with that iteration's barrier-to-barrier wall time.
        /// `dumpRtAggregate` divides each phase tree's attributed
        /// worker-seconds by this wall sum to print the effective
        /// parallelism, so the table defines exactly what its seconds
        /// mean against the run's single timeline.
        ///
        /// @param phase   1, 2 or 3 — the three barriered phases.
        /// @param seconds Wall-clock seconds of that phase's sweep this
        ///                iteration.
        void addRtPhaseWallSeconds(int phase, double seconds);

        /// @brief Accumulate one finalize pool's elapsed time into the
        ///        aggregate (single-timeline seconds, NOT worker-seconds).
        ///
        /// @details
        /// The finalize tree of the aggregate holds every finalize call (the
        /// trackers of `Phase2Executor::performElemPhase2`, root section
        /// `PH2_FINALIZE`). Its wall is the summed elapsed time of the
        /// finalize pools: `Phase2Executor::execute` calls this once per pool
        /// with the time from starting the pool's threads to joining them.
        /// `dumpRtAggregate` divides the attributed worker-seconds of the
        /// finalize calls run on pool threads (`setRtFinalizePoolThread`) by
        /// this sum to print the pools' effective parallelism, and scales the
        /// finalize rows' `wall~s` column by it. A join batch finalizes each
        /// block beside its firing; it has no pool, so it registers no
        /// wall.
        ///
        /// @param seconds Elapsed seconds of one finalize pool (>= 0).
        /// @return Nothing.
        /// @see setRtFinalizePoolThread, dumpRtAggregate, addRtPhaseWallSeconds.
        void addRtFinalizeWallSeconds(double seconds);

        /// @brief Mark whether the calling thread is a worker of a finalize
        ///        pool whose elapsed time is registered as the finalize wall.
        ///
        /// @details
        /// Thread-local. A finalize tracker (root section `PH2_FINALIZE`)
        /// destroyed on an unmarked thread ran outside every finalize pool:
        /// its sections still count in the finalize tree, and the aggregate
        /// also reports their sum apart, outside the pools' parallelism ratio,
        /// because no wall covers them. The pool worker of
        /// `Phase2Executor::execute` sets the mark before its first finalize
        /// call and clears it after its last; every other thread keeps the
        /// default, unmarked.
        ///
        /// @param inPool True on entry to a finalize-pool worker, false on
        ///        its exit.
        /// @return Nothing.
        /// @invariant Each call changes the mark (asserted): marked once on
        ///            entry, cleared once on exit.
        /// @see addRtFinalizeWallSeconds, dumpRtAggregate.
        void setRtFinalizePoolThread(bool inPool);

        /// @brief Refresh the on-disk snapshot via the thread tracker.
        ///
        /// Reads `g_currentThreadTracker`; no-op when null. Used inside
        /// inner request-generation loops where threading a tracker
        /// reference through every function signature would be costly.
        inline void rtRefreshHere() {
            if (g_currentThreadTracker) {
                g_currentThreadTracker->refreshIfTriggered();
            }
        }

        /// @brief Annotate the currently-active thread tracker's open scope
        ///        with an iteration count (no-op when no tracker is active).
        ///
        /// @details Symmetric to `rtRefreshHere` but for `noteIterations`.
        /// Used by the fixpoint loop after the performElem phase-split moved it
        /// out of the function that owns the named `_rtTracker_` local into a
        /// phase helper; the helper reads the tracker from
        /// `g_currentThreadTracker` (set by the orchestrator's
        /// `RT_TRACKER_DECL`) instead.
        ///
        /// @param n Number of inner-loop iterations to accumulate.
        inline void rtNoteIterationsHere(int64_t n) {
            if (g_currentThreadTracker) {
                g_currentThreadTracker->noteIterations(n);
            }
        }

    } // namespace rt_tracker

} // namespace gl

// ---------------------------------------------------------------------------
// Call-site macros — strip to nothing when RT_MEASUREMENT == 0.
// ---------------------------------------------------------------------------
//
// Convention: callers declare the tracker once per function with
// `RT_TRACKER_DECL(body)`, which introduces a local variable named
// `_rtTracker_`. All other macros expand to references to that name.
// When `RT_MEASUREMENT` is 0, every macro expands to `((void)0)` so
// the local variable is never declared and the caller's function body
// is byte-identical to a build that never had the infrastructure.

#define GL_RT_CONCAT2(a, b) a##b
#define GL_RT_CONCAT(a, b)  GL_RT_CONCAT2(a, b)

#if RT_MEASUREMENT

    /// Declare the per-call tracker. Place once at the top of the instrumented
    /// function (the tracker homes `performElemPhase1`, `performElem2`,
    /// `performElemPhase2` and `performElemPhase3` — see
    /// `docs/agentic_swdd/_meta/rt_measurement.md`).
    /// Subsequent `RT_SCOPE` / `RT_REFRESH` /
    /// `RT_NOTE_ITERATIONS` references resolve to this variable.
    #define RT_TRACKER_DECL(body) \
        ::gl::rt_tracker::RTTracker _rtTracker_((body))

    /// Bracket a labelled section. Place inside a `{ }` block to
    /// control the section's lifetime; the RAII destructor closes the
    /// section at the closing brace. The label must be a string
    /// literal so the underlying pointer survives the call.
    #define RT_SCOPE(label) \
        ::gl::rt_tracker::RTScope GL_RT_CONCAT(_rt_scope_, __LINE__)(_rtTracker_, (label))

    /// Refresh the on-disk table if the trigger has fired. Use inside
    /// long inner loops at a sample rate (e.g. every 64 iterations).
    #define RT_REFRESH() _rtTracker_.refreshIfTriggered()

    /// Annotate the currently-open scope with an iteration count.
    #define RT_NOTE_ITERATIONS(n) _rtTracker_.noteIterations((n))

    /// Bracket a labelled section using the thread-local tracker
    /// (no-op if no tracker is active on this thread). Use in inner
    /// functions that don't have access to the named `_rtTracker_`
    /// local — they get the tracker from `g_currentThreadTracker`.
    #define RT_SCOPE_HERE(label) \
        ::gl::rt_tracker::RTScopeHere GL_RT_CONCAT(_rt_scope_here_, __LINE__)((label))

    /// Refresh the on-disk snapshot via the thread-local tracker
    /// (no-op if no tracker is active on this thread). Use inside
    /// inner request-generation loops at a "per new seed" cadence.
    #define RT_REFRESH_HERE() ::gl::rt_tracker::rtRefreshHere()

    /// Annotate the open scope with an iteration count via the
    /// thread-local tracker (no-op if none active). The `_HERE` form of
    /// `RT_NOTE_ITERATIONS` for phase helpers that don't own `_rtTracker_`.
    #define RT_NOTE_ITERATIONS_HERE(n) ::gl::rt_tracker::rtNoteIterationsHere((n))

    /// Declare a per-kind record-loop accumulator on the thread's tracker
    /// (`RTRecordKinds`), after the scope that holds the loop.
    #define RT_RECORD_KINDS(name) ::gl::rt_tracker::RTRecordKinds name

    /// Record boundary of an `RT_RECORD_KINDS` accumulator: the record is of
    /// kind `label` (a string literal); one clock read.
    #define RT_RECORD_KIND(name, label) (name).next((label))

#else

    #define RT_TRACKER_DECL(body) ((void)0)
    #define RT_SCOPE(label)       ((void)0)
    #define RT_REFRESH()          ((void)0)
    #define RT_NOTE_ITERATIONS(n) ((void)0)
    #define RT_SCOPE_HERE(label)  ((void)0)
    #define RT_REFRESH_HERE()     ((void)0)
    #define RT_NOTE_ITERATIONS_HERE(n) ((void)0)
    #define RT_RECORD_KINDS(name)      ((void)0)
    #define RT_RECORD_KIND(name, label) ((void)0)

#endif
