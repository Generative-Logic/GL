/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschr�nkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

// ---------------------------------------------------------------------------
// RT measurement compile-time gate (permanent instrumentation; releases set 0)
// ---------------------------------------------------------------------------
// When 1, every tracker home opens an RAII timing tracker for the duration of
// one call: the phase helpers `performElemPhase1` and `performElemPhase3` and
// the finalize `performElemPhase2` (one logical block each) and the processor
// executor `performElem2` (one executor part). If a call exceeds
// `RT_TIME_TRIGGER_SECONDS`, a per-LB textual table is rewritten under
// `.rt/<sanitized-LB-chain>.log` online (atomic write-tmp + rename) until the
// call returns. Only sections whose self-time share is at least
// `RT_MIN_PERCENTAGE` of total elapsed appear in the table. Each tracker
// measures **one** call; across calls only the documented aggregate
// (`.rt/_aggregate_<tag>.log`) sums. The tracker allocates on the heap per
// call; it is debug infrastructure, exempt from Rule 28 (maintainer,
// 2026-11-21). When 0, every call site compiles to nothing and the tracker
// class itself is untouched (it still compiles unconditionally so unit tests
// can exercise it). See `docs/agentic_swdd/_meta/rt_measurement.md` for the
// full design.
//
// Mirrors the `GL_DISINT_PROFILE` convention used in `compiler.hpp`.
#define RT_MEASUREMENT 0

// Diagnostic-only Phase 1 / Phase 3 internal attribution. Each phase worker
// writes elapsed nanoseconds into its own cache line-free row; the barrier
// folds and prints those rows after the join. The resulting category totals
// are summed worker wall time, deliberately kept separate from the complete
// phase barrier wall. No prover decision reads these measurements. Off by
// default; enable only for a dedicated timing investigation.
#define PHASE13_DEEP_TIMING 0

// Optional live C++ heap counting and allocation-site sampling. Default builds
// keep the ordinary allocation operators; peak scan/capture does not need these
// hooks. Enable this independently when investigating heap allocation sites.
#define HEAP_MEASUREMENT 0



#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>

// Subset of parameters needed for quick mode scaffold.
// Values mirror GL/python/parameters.py (quick defaults).
namespace gl {

    /// @brief The prover's per-LB `NameMap` id type — a signed 32-bit integer.
    ///
    /// @details
    /// Every NameMap id (statement originals, validity-scope names, argument
    /// names, the packed-key halves, the validity-forest parent/own-sub ids, the
    /// `IntEncodedExpr` / `EqClassKey` id fields) is a `NameId`. It was `int16_t`
    /// until the id space outgrew the ~32k int16 ceiling (FTA rung-2 mints
    /// >32679 ids); widening to a signed 32-bit alias raises the wall to ~2.1e9
    /// while keeping the ids signed (a `-1` never reaches a NameMap id — the
    /// sentinel-bearing `IntEncodedExpr` fields such as `maxIteration` /
    /// `argIteration` stay a plain `int32_t`, deliberately NOT `NameId`, so the
    /// two roles never blur). The alias is the single knob: retyping it flips
    /// every id field, packer, codec, and stack buffer in lockstep, and the
    /// compiler rejects any narrowing seam a partial migration would leave.
    ///
    /// @invariant `NameId` is a signed, at-least-32-bit integer; the id ceiling
    ///            `ExecutionParameters::MAX_NAME_IDS` is a `NameId` and every mint
    ///            site asserts `id < MAX_NAME_IDS`.
    /// @see `ExecutionParameters::MAX_NAME_IDS`, `NameMap`, `IntEncodedExpr`.
    using NameId = std::int32_t;

    /// @brief The inference engine a batch's phase 2 runs.
    ///
    /// @details
    /// `hash` keeps the hash engine's forms in phases 1 and 3; its phase 2
    /// matches by the join in the restricted setting. `join` is the join
    /// engine: every rule's premises are joined over the block's sorted
    /// canonical rows. No config key selects it: an
    /// incubator batch (`incubator_mode`) runs the join, every other batch
    /// the hash engine (D-862).
    /// @see ProverParameters::inference_engine, gl::join_mode.
    enum class InferenceEngine : std::int32_t { hash = 0, join = 1 };

    struct ProverParameters {
        // Defaults from parameters.py / old parameters.hpp
        int sizeAllBinariesAna = 10;
        int maxIterationNumberProof = 30;
        int maxSizeDefSetMapping = 5;
        int maxSizeTargetSetMapping = 12;
        int maxNumberSecondaryVariables = 2;
        // Scoped widening of the distinct-secondary cap: applies ONLY to a
        // request whose premises ALL sit at ONE shared validity scope that is
        // an _orint_ branch. Default equal to the standard cap = no widening;
        // a batch config may raise it (rung-2 needs 3 for the second
        // predecessor level's successor-addition firing inside the _orint_
        // branch). Consumed by requestGatesPass.
        int maxNumberSecondaryVariablesOrint = 2;
        int minNumOperatorsKey = 2;
        int maxIterationNumberVariable = 1;
        int maxIntegrationDepth = 1;
        int standardMaxSecondaryNumber = 1;

        // Eligible statements retained per request-filter call, before sorting.
        // The positive limit must fit the uint16_t position-code representation.
        int maxNumberFilteredStatements = 16384;

        // --- LB-split disable (diagnostic / RT measurement) ---
        // When true, proveKernel forces one phase-2 part per LB (N = 1) instead
        // of the adaptive numberOfParts, and skips the adaptive escalation /
        // fall-back entirely. With one part per LB, the per-call RTTracker homed
        // in performElem2 measures the LB's whole hashburst -- the only mode in
        // which RT measurement records anything (the split parallel path declares
        // no tracker, so RT is otherwise inert). Default false leaves the
        // production parallel path untouched. See D-110,
        // D-111.
        bool disable_lb_split = false;

        // --- LB-split master switch (config-tunable) ---
        // When false, proveKernel excludes every LB of this batch from the
        // statistics-driven split: the end-of-iteration straggler pass never
        // raises numberOfParts and no producer task is dispatched, so each LB
        // runs one phase-2 part. The flag replaces the former hard incubator
        // exclusion (the gate no longer consults incubator_mode): a batch opts
        // out per config instead. Every production incubator config enables
        // the split so a heavy LB can use the same statistics-driven straggler
        // policy as a main batch; the trigger leaves balanced small LBs
        // unsplit. Distinct from disable_lb_split, which stays the diagnostic /
        // RT-profiling switch. Config key: lb_split.
        bool lb_split = true;

        // --- LB-split setup break-even floor (config-tunable) ---
        // The straggler trigger's floor (isStraggler): an LB splits into parts
        // next iteration only if its total work this iteration exceeds BOTH the
        // idle-core fair-share (T / logicalCores) AND this floor (raised to
        // JoinFiring::kSplitMinimumWork for the join's work figure, the rows it
        // tried). It is the per-part setup break-even: below the point where a
        // part's share of the work exceeds its fixed setup, splitting cannot pay
        // off. Config key: min_split_work.
        int min_split_work = 5000;

        // --- Quiescent-burst skip (D-194) ---
        // When true, proveKernel's single-threaded active-build excludes from the
        // Inference engine of phase 2 (InferenceEngine), derived at the
        // parameter load and never read from a config: an incubator batch
        // runs the join, its only engine; every other batch the hash engine.
        // A join batch writes join rule records at the install doors
        // (gl::join_mode), and its phases 1 and 3 keep canonical forms
        // only, copy no variable, anchor or rule and read x = x by
        // reflexivity (D-863).
        InferenceEngine inference_engine = InferenceEngine::hash;

        // Derived at the parameter load, never read from the configuration:
        // an incubator batch that bans disintegration keeps the facts of its
        // anchor block in one shared store. The anchor block does not mail
        // them; a block below it takes a fact in only when its own rows need
        // it (SharedFactStore, SharedFactIntake;
        // D-868). An incubator batch that
        // disintegrates keeps the anchor's mail as it is.
        bool shared_anchor_facts = false;

        // Derived at the parameter load, never read from the configuration:
        // a batch that runs the join engine does not record a binding whose
        // head the block already knows at `main`. Such a binding is one more
        // derivation of a known fact: it adds no statement and no
        // disintegration signal, only one more history line of the fact
        // (D-872). The hash engine records it.
        bool join_skip_known_heads = false;

        // The setting of the join (JoinFiring), derived at the parameter
        // load, never read from the configuration. The defaults are the
        // incubators' join. A batch whose phases 1 and 3 stay a hash batch's
        // runs the restricted join: distinct binding and request limits on,
        // reflexivity and canonical rows off.
        // Distinct binding: every variable of a rule takes a value no other
        // variable of the rule holds and that is no fixed name of the rule's
        // premises, and no row fills two premises (JoinDistinct). These are
        // the bindings the hash engine's request keys meet; rule copies,
        // variable copies and anchor copies supply the rest.
        bool join_distinct_binding = false;
        // Reflexivity: a positive equality premise whose two sides take one
        // name holds without a row, and a row `(=[x,x])` is not read. Off:
        // the premise needs a row like any other.
        bool join_reflexivity = true;
        // Canonical rows: every row the join reads other than an equality, a
        // negated equality or an anchor is its canonical form at its scope
        // (asserted). Off: the join reads every stored row, spellings and
        // copies included.
        bool join_canonical_rows = true;
        // Unit facts alone fire nothing: a unit fact is a statement that
        // holds for every typed object of the block, an instance of a rule
        // whose premises are the anchor, typings and equalities that fix a
        // variable to an anchor argument, or of what such a law gives
        // through a rule with one further premise (JoinFiring::markUnitRows).
        // The join does not fire the head of a rule that names no object
        // but the anchor's on a binding that has two or more informative
        // premises (neither the anchor nor a typing) which are all unit
        // facts: such a firing gives an instance of a law again
        // (JoinFiring::unitFactsAlone). A marker, a demand and a rule that
        // names an object of the block fire. False: every complete binding
        // is fired. Not a config field.
        bool unit_facts_alone_fire_nothing = true;
        // Request limits: the hash engine's request gates apply to every
        // complete binding (one hypothesis scope, the cap on distinct
        // secondary values), and a block's rows end at
        // `maxNumberFilteredStatements`.
        bool join_request_limits = false;
        // Block split: a block the work statistic of the last burst flags
        // (Phase2Executor::isStraggler) is fired by one part per core. The
        // parts pull numbered chunks of seed rows from one shared counter,
        // every record carries its chunk number, and the finalize takes the
        // records up to the stop line's chunk, so the merged records equal
        // the unsplit block's. Off: every block fires as one part.
        bool join_block_split = false;
        // Known heads: a binding whose head the block knows at the head's
        // scope or an ancestor is not recorded (D-796), apart from the kept
        // heads (HashRuleEvaluator::knownHeadKept). Off: such a binding leaves one
        // more history line of the known fact. Never on in a compressor
        // batch, which keeps every derivation.
        bool join_drop_known_heads = false;

        // Per-batch permission for the working-set steward to write LB images
        // to SSD. A config may set
        // false to pin a batch resident; counterexample-filter clones always
        // run resident-only. Config key: allow_ssd_deload.
        bool allow_ssd_deload = true;

        bool trackHistory = true;

        // Anchor positions (1-based, ascending) of the operators the batch
        // declares commutative (config `parameters.commutative_operators`,
        // resolved against the anchor's `short_mpl` at prover initialization
        // by `ce::resolveOperatorAnchorPositions`, the conjecturer's
        // resolution). The algebra demand drain files a demand for a missing
        // input of an atom over one of them in both input orders
        // (`gl::commutedDemandAtomScratch`, D-681).
        // Count 0: every demand files once. A fixed array keeps the struct
        // free of heap members.
        static constexpr int32_t kMaxCommutativeAnchorPositions = 21;
        int16_t commutativeAnchorPositions[kMaxCommutativeAnchorPositions] = {};
        int32_t commutativeAnchorPositionCount = 0;

        // Anchor positions (1-based, ascending) of the operators the batch
        // declares cancellative (config `parameters.cancellative_operators`,
        // resolved like the commutative ones): the output and one input of
        // such an operator determine the other input. An existence's witness
        // in an input slot of an atom over one of them is looked up among
        // the known statements before it is minted
        // (`AdmissionMemory::witnessValueKnownAtScope`,
        // D-680). Count 0: only result slots
        // (`uniquely_definable`) are looked up.
        int16_t cancellativeAnchorPositions[kMaxCommutativeAnchorPositions] = {};
        int32_t cancellativeAnchorPositionCount = 0;

        // Anchor positions (1-based, ascending) of the declared commutative
        // operators whose law is in force in every block: the batch was not
        // supplied the law (`ce::commutativeLawText`), so an earlier batch
        // proved it (I-369). The law is then a line of `theorems.txt`, which
        // the broadcast installs in every block, or the compressor removed it
        // as derivable from the kept theorems the broadcast installs (when a
        // compressing batch removed the AnchorFTA laws, Peano's kept laws hold,
        // since AnchorFTA contains AnchorPeano's conjuncts with + and * at
        // positions 4 and 5). The list rests on exact text equality with the law rows
        // the run compile supplied (D-735); the `[INIT] commutative laws in
        // force` line is the only sign of a drift.
        // `Prover::analyzeExpressions` clears them at its start and
        // fills them once, single-threaded, right after the broadcast
        // (`ce::commutativePositionsWithoutSuppliedLaw`), so they are empty
        // during grid seeding, the counterexample filter and the warm-up, in
        // the batch supplied the laws and in a batch that declares no
        // commutative operator. The known witness value check also accepts a
        // known statement that holds the value with the two inputs of such an
        // operator exchanged (`AdmissionMemory::witnessValueKnownAtScope`,
        // D-804). Every listed position is a
        // declared commutative position (asserted at the fill).
        int16_t commutativeLawPositions[kMaxCommutativeAnchorPositions] = {};
        int32_t commutativeLawPositionCount = 0;

        // Induction kinds scheduled per digit argument of a conjecture
        // (D-500). Weak: the step hypothesis is the
        // conjecture at the predecessor `rec` of the induction variable n.
        // Strong: the step hypothesis is the conjecture at every m<n, with
        // every non-anchor variable except n universal. Each enabled kind
        // schedules its own step and zero blocks. Config keys:
        // weak_induction, strong_induction.
        bool weak_induction = true;
        bool strong_induction = false;

        int inductionMaxAdmissionDepth = 1;
        int inductionMaxSecondaryNumber = 2;
        int minLenLongKey = 5;
        int maxLenHypoKey = 2;
        bool debug = false;

        // --- Compressor Parameters ---
        bool compressor_mode = false;
        bool ban_disintegration = false;
        int max_origin_per_expr = 1;                 // cap used during normal prover runs
        int compressor_max_origins_per_expr = 30;    // cap used during compressor Phase 1 hash bursts
        int compressor_hash_bursts = 15;
        int compression_min_threshold = 50;
        // Hash bursts of the conjecture filter's check blocks
        // (D-757): after the counterexample filter,
        // check blocks with the earlier batches' theorems as rules drop every
        // survivor with a premise its other premises derive and every
        // survivor whose premises make two variables equal. 0: no conjecture
        // filter.
        int redundancy_filter_hash_bursts = 0;

        // --- Incubator Parameters ---
        bool try_contradiction = false;
        // Complement of try_contradiction: every registered conjecture also
        // gets an LB that ASSUMES the negation of its head and, on
        // contradiction, emits the conjecture itself as proved (reductio).
        bool try_contradiction_negated_head = false;
        bool skip_ce_filter = false;
        // Mirror-refutation heuristic (D-229):
        // a CE-refuted operator-only conjecture also refutes its pool mirror
        // via mirror_pairs.txt. Gates ONLY the CE-filter flip pass — never a
        // proof step (I-81 / D-112 untouched).
        bool mirror_refutation = true;

        // Never-fired filter (D-714): the definition
        // sets (configuration labels such as "(1)") the counterexample facts
        // cover. A filter survivor whose variables other than the anchor's
        // arguments all lie in one of them, and whose rule fired no
        // conclusion in any pass of the filter, is dropped
        // (`neverFiredJudgeable`, `Prover::runCeFilterOnly`). Count 0: no
        // survivor is judged. Config key: never_fired_definition_sets. Fixed
        // arrays keep the struct free of heap members.
        static constexpr int32_t kMaxNeverFiredDefinitionSets = 8;
        static constexpr int32_t kMaxDefinitionSetLabelBytes = 32;
        char neverFiredDefinitionSets[kMaxNeverFiredDefinitionSets][kMaxDefinitionSetLabelBytes] = {};
        int32_t neverFiredDefinitionSetCount = 0;

        /// @brief Add one definition set to the never-fired filter's list.
        ///
        /// @details
        /// The run configurator writes the batch's chosen definition sets as
        /// `prover_parameters.never_fired_definition_sets`; prover
        /// initialization adds each label here in the configured order. The
        /// list lives in a fixed array so the parameters stay a plain value
        /// type copied into every logic block.
        ///
        /// @param label A definition-set label of the configuration, such as "(1)".
        /// @return None.
        /// @invariant An empty label, a label of `kMaxDefinitionSetLabelBytes`
        ///            bytes or more, a repeated label, or more than
        ///            `kMaxNeverFiredDefinitionSets` labels assert.
        void addNeverFiredDefinitionSet(const std::string& label) {
            assert(!label.empty() && "a never-fired definition set has a label");
            assert(static_cast<int32_t>(label.size()) < kMaxDefinitionSetLabelBytes
                && "a never-fired definition-set label exceeds kMaxDefinitionSetLabelBytes");
            assert(neverFiredDefinitionSetCount < kMaxNeverFiredDefinitionSets
                && "more never-fired definition sets than kMaxNeverFiredDefinitionSets");
            assert(!judgesNeverFired(label) && "a never-fired definition set is listed twice");
            std::memcpy(neverFiredDefinitionSets[neverFiredDefinitionSetCount], label.data(), label.size());
            neverFiredDefinitionSets[neverFiredDefinitionSetCount][label.size()] = '\0';
            ++neverFiredDefinitionSetCount;
        }

        /// @brief Whether the never-fired filter covers variables of a definition set.
        ///
        /// @details
        /// A linear scan of the configured labels; the list holds at most
        /// `kMaxNeverFiredDefinitionSets` entries.
        ///
        /// @param label A definition-set label, such as "(1)".
        /// @return True when the batch lists the label.
        bool judgesNeverFired(const std::string& label) const {
            for (int32_t i = 0; i < neverFiredDefinitionSetCount; ++i)
                if (label == neverFiredDefinitionSets[i]) return true;
            return false;
        }

        bool skip_eq_classes = false;
        bool incubator_mode = false;

        // --- Axed-anchor deposit exception ---
        // When true, a POSITIVE anchor-category statement carrying an axed
        // x-copy name passes the axed-variable deposit filter in
        // addExprToMemoryBlock (D-234), so an
        // anchor-bridge rule firing on the x-copied batch anchor lands the
        // external anchor's x-form as a live statement. Default false: the
        // x-form deposit stays filtered — a live x-anchor opens the whole
        // external anchor's rule universe at x-arguments, which explodes
        // the batch runtime. Config key: axed_anchor_exception.
        bool axed_anchor_exception = false;

        // --- OR expression handling ---
        int max_or_depth = 1;   // max nesting depth of OR scopes (1 = no nested ORs)

        // --- Statification: static memory geometry ---
        // Five static pools (main, persistent, mail, LB-body, contiguous-run) share
        // ONE RAM budget, the run setting "RAM limit" (GL_RAM_LIMIT_BYTES,
        // default 16 GiB, RamBudget): every grant is charged to it, the
        // working-set pager deloads logic blocks when it runs short, and a
        // grant that still finds no room is the "RAM exhausted" failure. Each
        // pool's reservation is address space sized from the limit (the RAM
        // limit, the contiguous-run pool twice it), committed block by block, so no
        // single pool fills before the shared budget (initBudgetedPools).
        // Only the geometry below is compile-time, identical for every batch
        // and never read from a config (D-139): each pool carves its
        // reservation into blocks (the grant unit), each LB arena carves its
        // blocks into pages (the unit the paged containers allocate). The
        // geometry must satisfy isValidStaticMemoryConfig (the RAM limit a
        // whole multiple of every block, each block a power of two) and
        // isValidStaticPageConfig (block a whole multiple of page, page a
        // power of two); initBudgetedPools asserts both.
        int32_t static_block_bytes = 262144;      // 256 KiB, main pool
        int32_t static_page_bytes = 2048;         // 2 KiB (D-411)

        // Persistent pool: never deloaded; backs Memory::intToBeProved so the
        // deactivation survey reads the goal registry regardless of the main
        // arena's deload state. Small blocks: each active LB pins at least one
        // for its whole active life (reclaimed at discharge).
        int32_t static_persistent_block_bytes = 32768;       // 32 KiB (16 pages)

        // Mail pool: never deloaded; backs the pull-model mail log, the global
        // mail interner and the per-LB incoming mailboxes. Large blocks keep
        // grant traffic low for the bulky mail content.
        int32_t static_mail_block_bytes = 262144;            // 256 KiB

        // LB-body pool: never deloaded; backs the LbStore slots that hold the
        // Memory shells. A block holds three shells (a slot never straddles a
        // block; LbMemory::kPageTableDirectEntries sizes the shell for it).
        int32_t static_lb_block_bytes = 524288;              // 512 KiB
    };

    /// @brief Pure validity predicate for a pool's reservation and block
    ///        size (the RAM limit and one pool's block bytes).
    ///
    /// @details
    /// The static-memory machinery carves one program-start reservation of
    /// `poolBytes` into equal blocks of `blockBytes`, and each LB's bump arena
    /// bump-allocates within its blocks. The pool carves into whole blocks
    /// only when `poolBytes % blockBytes == 0`, and the arena resolves an
    /// offset to a physical address with a shift/mask that requires
    /// `blockBytes` to be a power of two; both with strictly positive values.
    ///
    /// Deliberately a pure predicate rather than an asserting routine: call
    /// sites assert on its result (a bad pair is a misconfiguration that must
    /// stop the run at config load, not at first allocation — I-19), while
    /// unit tests exercise the rejecting branches directly without aborting
    /// the harness.
    ///
    /// @param poolBytes  Total bytes of the one program-start reservation.
    /// @param blockBytes Bytes per block, the grant unit handed to each LB's
    ///                   arena; must be a power of two.
    /// @return `true` when both values are strictly positive, the pool divides
    ///         into whole blocks, and the block size is a power of two;
    ///         `false` otherwise.
    /// @invariant Pure function of its arguments — no state, no side effects.
    /// @see `ProverParameters::static_block_bytes` and its sibling block
    ///      sizes, `initBudgetedPools`.
    [[nodiscard]] constexpr bool isValidStaticMemoryConfig(
        int64_t poolBytes, int32_t blockBytes) noexcept
    {
        return poolBytes > 0 && blockBytes > 0
            && poolBytes % blockBytes == 0
            && (blockBytes & (blockBytes - 1)) == 0;
    }

    /// @brief Pure validity predicate for the page tier of the statification
    ///        memory hierarchy (`static_block_bytes`, `static_page_bytes`).
    ///
    /// @details
    /// Each LB manager carves a granted block into equal pages of `pageBytes`;
    /// the carve produces no partial page only when `blockBytes % pageBytes ==
    /// 0`, and a power-of-two `pageBytes` keeps the paged container's
    /// within-page index a shift/mask. Both values strictly positive.
    ///
    /// Kept separate from `isValidStaticMemoryConfig` (the pool/block pair) so
    /// that predicate's existing two-argument call sites stay unchanged; the
    /// Prover constructor asserts both. Deliberately a pure predicate asserted
    /// at the call site (a bad page size is a misconfiguration that must stop
    /// the run at config load, not at first allocation — I-19), so unit tests
    /// exercise the rejecting branches without aborting the harness.
    ///
    /// @param blockBytes Bytes per block, the grant unit; must be a whole
    ///                   multiple of `pageBytes`.
    /// @param pageBytes  Bytes per page, the per-LB allocation unit; must be a
    ///                   power of two and divide `blockBytes`.
    /// @return `true` when both values are strictly positive, the block divides
    ///         into whole pages, and the page size is a power of two; `false`
    ///         otherwise.
    /// @invariant Pure function of its arguments — no state, no side effects.
    /// @see `ProverParameters::static_page_bytes`, `isValidStaticMemoryConfig`.
    [[nodiscard]] constexpr bool isValidStaticPageConfig(
        int32_t blockBytes, int32_t pageBytes) noexcept
    {
        return blockBytes > 0 && pageBytes > 0
            && blockBytes % pageBytes == 0
            && (pageBytes & (pageBytes - 1)) == 0;
    }

    // Static hot path sizing constants — config-independent, compile-time.
    struct ExecutionParameters {
        /// @brief Largest nonzero code for a retained statement position.
        /// @details Zero denotes an absent stump position; positions use code-1.
        static constexpr uint32_t MAX_FILTERED_POSITION_CODE = UINT16_MAX;

        static constexpr int16_t MAX_KEY_SLOTS   = 256;    // max NameId values in a normalized key
        static constexpr NameId  MAX_NAME_IDS    = (1 << 30) - 1; // NameMap id ceiling: bit 30 stays free for canonical-member record packing (kCanonicalRecordLocalBit); mint-time tripwire at every mint site
        static constexpr int32_t KEY_ARENA_CHUNK = 16384;  // NameId slots per arena chunk (unused knob)
        static constexpr int16_t MAX_EXPRESSIONS = 8;      // max premises of an extended flat integration variant, one that replaces a configured compound by its definition (forEachFlatIntegrationVariant, D-805); every other rule, a definition's own flat rule included, holds up to MAX_ADMISSION_KEY_ELEMENTS
        static constexpr int16_t MAX_ARITY       = 21;     // max arguments per expression (AnchorIncubator15 has 21)
        static constexpr int32_t MAX_SCOPE_DEPTH = 64;     // max validity ancestor-chain length incl. self; assert tripwire, see strictAncestorSpans

        // Max bytes of an eqClassSttmntIndexMapMap packed key: a NameId LE
        // validity id then up to MAX_ARITY*MAX_KEY_SLOTS member ids (the
        // reduceEqClassIds class-member ceiling), each sizeof(NameId) bytes.
        // Sizes the stack key buffers in encodeEqClassKeyFromViewInto /
        // …AccumInto (loud widen-on-STOP assert = Rule-19 tripwire).
        static constexpr int32_t kMaxEqClassKeyBytes =
            static_cast<int32_t>(sizeof(NameId))
            * (static_cast<int32_t>(MAX_ARITY)
                 * static_cast<int32_t>(MAX_KEY_SLOTS) + 1);


        /// @brief Chunk size of `applyFiringRecords`' pointer-index sort — the
        ///        `int32_t` index one arena block holds.
        ///
        /// @details
        /// One pool block (`ProverParameters::static_block_bytes`, default
        /// 256 KiB) divided by `sizeof(int32_t)`: 65,536 slots. The index is cut
        /// into chunks of this size, each `std::sort`ed on its own, and the
        /// chunks are consumed merged; at or below this many records there is
        /// exactly ONE chunk, a single `std::sort` over one contiguous index. A
        /// byte-bump allocation larger than a block is legal on a transient
        /// arena (one contiguous run, `LbArena::allocLarge`), so the chunk size
        /// keeps each sort inside one block; it is not a capacity.
        ///
        /// It was formerly a hard ceiling (`kMaxFiringRecordsPerLbBurst`) with an
        /// assert. The stump split pushed a Peano induction LB past it: its
        /// rule-parts stopped truncating at the submatch cap, so the burst ran to
        /// completion and produced 80,147 records. The ceiling was a property of
        /// the allocation, never of the merge, so it became a chunk size rather
        /// than being raised. Anyone retuning `static_block_bytes` must retune
        /// this in step.
        ///
        /// @see `applyFiringRecords` — the original user;
        ///      `ChunkSortedOrdinals` — the reusable generalization (the
        ///      default chunk size of the mail-absorb row indexes).
        static constexpr int32_t kFiringRecordSortChunk = 262144 / 4;

        /// @brief Size of one pool block's worth of run bytes: up to it a
        ///        merged run fits one contiguous concatenation.
        ///
        /// @details
        /// The run-write tests cross this size: a run of at most this many
        /// bytes fits one byte-bump allocation, a larger one straddles a
        /// block. The blob-sorted splices (`insertColdBlobsSorted`) always use
        /// the generated write (D-208) and need no threshold. One pool block
        /// (`ProverParameters::static_block_bytes`, default 256 KiB) is the
        /// value; it is not a capacity.
        ///
        /// @see `insertColdBlobsSorted`.
        static constexpr int32_t kMaxAdmissionRunBytes = 262144;

        /// @brief Ceiling on the element count of one admission-map KEY chain
        ///        — sizes the fixed `StrSpan` / `SealedString` run buffers the
        ///        admission gates carry a key through (`renamingChainScratch`,
        ///        `updateAdmissionMap`, the deferred-admission drain,
        ///        `isAdmitted`).
        ///
        /// @details
        /// An admission key is a normalized-key chain of expressions. The
        /// constant is also the storage cap of a rule: every installed rule,
        /// a supplied or proved theorem of any premise count up to it, gets
        /// its join record and fires, and the buffers holding the premises of
        /// one fired rule are sized by it. The rules GL builds by itself have
        /// the same cap, except the extended flat integration variants, which
        /// keep `MAX_EXPRESSIONS` premises. The named asserts at each run's fill site make a scale overrun
        /// read as the designed capacity bound it is (Rule 19), never a silent
        /// truncation; if one ever fires the documented widening path is a
        /// page-tier `PagedVector` run in place of the contiguous stack array.
        ///
        /// @see `renamingChainScratch`, `updateAdmissionMap`,
        ///      `drainDeferredAncestorAdmissions`, `isAdmitted`.
        static constexpr int32_t MAX_ADMISSION_KEY_ELEMENTS = 64;

        /// @brief Ceiling on the elements of one rule's chain: its premises
        ///        and its head.
        ///
        /// @details
        /// A rule holds at most `MAX_ADMISSION_KEY_ELEMENTS` premises, so its
        /// chain holds one element more. Sizes every buffer that holds a
        /// rule's whole chain (the chain readers of the integration and
        /// demand passes, `ImplicationBuilder::reconstructImplicationFullBind`)
        /// and, through `MAX_INSTRUCTION_ELEMENTS` and `kMaxOriginDeps`, the
        /// implication entity of such a rule and the history line of its
        /// firing. One number, so these buffers stop no rule below the storage
        /// cap. A rule's text must still fit one interner page, a gated OR copy
        /// adds a premise, and the demand-built analysis holds 16 bound
        /// variables (D-1107, Consequences).
        static constexpr int32_t MAX_RULE_CHAIN_ELEMENTS = MAX_ADMISSION_KEY_ELEMENTS + 1;

        /// @brief Ceiling on one origin history line's dependency count —
        ///        sizes the per-blob stack buffers of the origin RMWs
        ///        (`addMailOriginRecord`, the cold `addOriginId`) and their
        ///        serializers (`serializeMailOriginTo`, `serializeOriginTo`).
        ///
        /// @details
        /// The longest history line is the firing of a rule at the storage
        /// cap: the rule and its `MAX_ADMISSION_KEY_ELEMENTS` premises, one
        /// dependency per element of its chain, so this is
        /// `MAX_RULE_CHAIN_ELEMENTS`. The blob is length-prefixed
        /// (`kMaxOriginBlobBytes`), so the constant sizes buffers, never a
        /// stored format. The named asserts at the serializer fill sites are
        /// Rule-19 tripwires: an overrun reads as the designed capacity bound,
        /// never a silent clamp.
        ///
        /// @see `serializeMailOriginTo`, `serializeOriginTo`,
        ///      `addMailOriginRecord`, `addOriginId` — the guarded sites.
        static constexpr int32_t kMaxOriginDeps = MAX_RULE_CHAIN_ELEMENTS;

        /// @brief Byte size of one origin history line's serialized blob at
        ///        the `kMaxOriginDeps` ceiling — the per-blob stack buffer
        ///        size of the origin RMWs.
        ///
        /// @details
        /// The `Codec<IntMailOrigin>` / `Codec<IdOrigin>` closed-form frame:
        /// `uint8 tag` + `int32 depCount` + `depCount x int64 dep` =
        /// `5 + 8 * depCount` bytes.
        ///
        /// @see `kMaxOriginDeps`, `serializeMailOriginTo`, `serializeOriginTo`.
        static constexpr int32_t kMaxOriginBlobBytes = 5 + 8 * kMaxOriginDeps;

        /// @brief Ceiling on one origin key's RUN length (blob count) at the
        ///        cap-full rebuild — sizes the whole-run stack buffer of the
        ///        origin RMWs' D-49 convenience-replace branch.
        ///
        /// @details
        /// Origin runs are config-capped (`max_origin_per_expr`, default 1;
        /// `compressor_max_origins_per_expr`, 30), so 40 is headroom above
        /// every production cap. The rebuild branch asserts the ACTUAL run
        /// length against this constant (a run written under a larger past
        /// cap, or an uncapped mail fold reaching a finite-cap rebuild, would
        /// fire it loudly — Rule 19, widen with evidence, never soften).
        ///
        /// @see `addMailOriginRecord`, `addOriginId` — the rebuild sites.
        static constexpr int32_t kMaxOriginRunBlobs = 40;

        /// @brief Byte size of the origin RMWs' whole-run rebuild stack
        ///        buffer — `kMaxOriginRunBlobs` blobs at `kMaxOriginBlobBytes`
        ///        each.
        ///
        /// @see `kMaxOriginRunBlobs`, `kMaxOriginBlobBytes`.
        static constexpr int32_t kMaxOriginRunBytes =
            kMaxOriginRunBlobs * kMaxOriginBlobBytes;

        /// @brief Ceiling on the count of an admission key's remaining-argument
        ///        run (the sorted-unique `u_`-stripped argument set) and of
        ///        `renamingChainScratch`'s distinct-argument working sets.
        ///
        /// @details
        /// The remaining-args set is a subset of the distinct `u_` arguments
        /// present across the key chain, the fixed names of a rule; its size
        /// does not follow from a premise count. The named asserts at each
        /// fill site are Rule-19 tripwires (widen with evidence, never soften).
        ///
        /// @see `renamingChainScratch`, `updateAdmissionMap`,
        ///      `drainDeferredAncestorAdmissions`, `isAdmitted`.
        static constexpr int32_t MAX_ADMISSION_REM_ARGS = 256;

        /// @brief Ceiling on the distinct names of one definition-set
        ///        inference (`VarTypeTable`) and on the open variables of one
        ///        source rule's other premises
        ///        (`CaseProcessor::goalRuleDemandedAt`).
        ///
        /// @details
        /// One inference covers the flat leaves of a theorem (premise chain
        /// plus head), of an LB's key chain, or of one compiled entity's
        /// elements. The ceiling is `MAX_RULE_CHAIN_ELEMENTS * MAX_ARITY`
        /// (1,365): every name a rule of the storage cap's premise count and
        /// its head can spell, whoever built the rule; a theorem stays far
        /// below it. One table is about 48 KiB; `ScopeTypeResolver::typeLeafInto`
        /// holds one per descent level it reaches, on the gen scratch arena.
        /// The table is a fixed stack array, so its add path asserts at this
        /// ceiling (a Rule-19 tripwire: widen with evidence, never truncate).
        ///
        /// @see `VarTypeTable`, `ScopeTypeResolver::typeLeafInto`,
        ///      `CaseProcessor::goalRuleDemandedAt`.
        static constexpr int32_t MAX_TYPED_VARIABLES = MAX_RULE_CHAIN_ELEMENTS * MAX_ARITY;

        /// @brief Minimum argument count for an expression to enter the
        ///        ordis2 demand/park key language
        ///        (D-267).
        ///
        /// @details
        /// Filters equalities (2 args) and `in2`-style membership facts
        /// (3 args) out of both halves of the pair — demand for equalities
        /// would be minted by half the pool and sweep constantly. The
        /// order compacts `preorder` / `strictOrder` (4 args) pass. Shared
        /// by the demand slot filter and the park-side disjunct filing so
        /// the two key populations can never diverge.
        ///
        /// @see `AdmissionPolicy::ordis2KeyEligible` — the one consumer.
        static constexpr int32_t kOrdis2DemandMinArity = 4;

        /// @brief Minimum NON-anchor premise count (qualifying slot
        ///        included) for a rule to install ordis2 demand variants
        ///        (D-267, maintainer-set
        ///        2026-08-10).
        ///
        /// @details
        /// Without it, every rule with any qualifying ≥4-arg compound slot
        /// installs demand-marker families across all LBs — the first
        /// post-fix acceptance run's RT explosion. 4 admits exactly the
        /// premise-rich consumer shape B8 needs (B5: strictOrder slot +
        /// preorder guard + two products) and excludes the short rules
        /// whose demand traffic is pure fan-out.
        ///
        /// @see `AdmissionPolicy::ordis2DemandSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kOrdis2DemandMinPremises = 4;

        /// @brief Minimum NON-anchor premise count (qualifying slot
        ///        included) for an INTEGRATION-justified rule to install
        ///        ordis2 demand variants.
        ///
        /// @details
        /// Integration-justified installs (a goal's flat integration-rule
        /// variants and its per-level conjunct rules, justification
        /// `"integration"`) join the ordis2 demand route with their own
        /// floor: 6 is the D1 division-with-remainder closure rule — three
        /// witness typings, `q·d=t`, `t+s(r)=a` and the one missing ground
        /// compound premise `s(r)<d` — and the maintainer-set value
        /// (2026-08-24): the shorter per-level chain rules (2–3 premises)
        /// and the narrow flat variants mint no demand variants, which
        /// keeps the demand-variant record population bounded. General rules keep `kOrdis2DemandMinPremises`.
        /// The compound-only key language (`ordis2KeyEligible`) and the
        /// non-anchor subset test still gate every slot, so equality /
        /// typing conjuncts mint nothing at any floor.
        ///
        /// @see `AdmissionPolicy::ordis2DemandSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kOrdis2DemandMinPremisesIntegration = 6;

        /// @brief Minimum number of present premises of a goal-driven demand
        ///        (D-574).
        ///
        /// @details
        /// The maintainer's floor for both goal-driven steps. A goal's flat
        /// integration rule reports its one missing compound premise only
        /// when at least this many other NON-anchor premises hold; the rule
        /// search installs a marked-head implication for an operator premise
        /// only when at least this many positive NON-anchor premises without
        /// its output fix its other arguments. Four keeps both steps to
        /// premise-rich rules: I4's flat rule (in, sequence, primeseq, fold
        /// beside the missing ordered) and FTA2 row 8 (successor, sequence,
        /// ordered, append beside the missing entry).
        ///
        /// @see `AdmissionPolicy::goalNearMissSlotQualifies`,
        ///      `IntegrationProcessor::forEachGoalDemandVariant`.
        static constexpr int32_t kGoalDemandMinPresentPremises = 4;

        /// @brief The step limit of goal back tracking: a wanted statement is
        ///        searched only while its step is below this value.
        ///
        /// @details
        /// An open goal is a wanted statement of step 0; an equality that a
        /// served catcher of a step-n statement raises is a wanted statement
        /// of step n + 1. Steps 0, 1 and 2 are searched for rules that
        /// conclude them; a wanted statement of step 3 is recorded and not
        /// searched, so the back tracking reaches at most three steps below a
        /// goal.
        ///
        /// @see `GoalBacktrack::searchWanted`, `GoalBacktrack::serveMissingPremise`.
        static constexpr int32_t kGoalBacktrackMaxSteps = 3;

        /// @brief Minimum NON-anchor constructive core premises required by the
        ///        multi-implication goal near-miss pass (when two or more named
        ///        positive implication premises are omitted together).
        ///
        /// @details
        /// Guards the multi-implication near-miss sub-pass against firing on
        /// tiny or ungrounded rule cores: after setting aside all named
        /// positive implication premises (`>= 2`), the remaining constructive
        /// core must still hold at least this many NON-anchor premises (at
        /// least one a positive compound premise) fixing every argument of
        /// the omitted premise that is no fixed name. On `I4`'s 5-premise flat goal integration rule (`in`,
        /// `sequence`, `primeseq`, `ordered`, `fold`), setting aside `primeseq`
        /// and `ordered` leaves 3 core premises (`in`, `sequence`, `fold`),
        /// matching this exact floor.
        ///
        /// @see `AdmissionPolicy::goalMultiImplicationNearMissSlotQualifies`,
        ///      `AdmissionMarkerBuilder::makeNormalizedKeysForAdmission`.
        static constexpr int32_t kGoalMultiImplicationMinCorePremises = 3;

        /// @brief Minimum NON-anchor premise count for a rule to install
        ///        UNTAGGED input-slot demand variants
        ///        (D-288).
        ///
        /// @details
        /// The algebra twin of `kOrdis2DemandMinPremises`, guarding the
        /// input-slot demand pass against the same fan-out the ordis2 gate
        /// was set for: without it every short rule with a head-linked
        /// confined input slot installs marker families across all LBs. 4
        /// admits the premise-rich witness-consumer shape C8 needs (the
        /// difference-transport rule: three product/sum premises binding
        /// the slot's other args, the slot itself carrying the witness)
        /// and excludes the short introduction rules.
        ///
        /// @see `AdmissionPolicy::inputSlotDemandSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kInputSlotDemandMinPremises = 4;

        /// @brief Minimum number of NON-marker arguments of the marked
        ///        operator premise that a relation premise must bind for a
        ///        received theorem rule to install an UNTAGGED input-slot
        ///        demand variant through the theorem-relation route
        ///        (D-370).
        ///
        /// @details
        /// The fan-out gate of the fifth qualification pass. The route has
        /// no premise-count floor (the D2 consumer `a<b ∧ a+k=b → k≠0` has
        /// two non-anchor premises); instead the marked premise must have
        /// at least this many other arguments bound by the relation
        /// premises. 2 admits the binary-operator shapes (an `in3` premise
        /// whose two remaining arguments are the relation's arguments) and
        /// excludes the successor-witness shapes (`in2[p,x,3] ∧ x≤y → …`,
        /// one bound argument), which would demand a predecessor for every
        /// ordered term. The maintainer set the value on 2026-09-11 with the
        /// explicit note that it can be relaxed later.
        ///
        /// @see `AdmissionPolicy::theoremRelationDemandSlotQualifies` —
        ///      the one consumer.
        static constexpr int32_t kTheoremRelationDemandMinBoundArgs = 2;

        /// @brief Minimum positive non-anchor premises on a theorem/rule
        ///        before a rule-demanded atomic-bodied existence premise is
        ///        prepared via `IntegrationProcessor::prepareWitnessedAtomicExistences`.
        /// @details Counts all positive non-anchor premises on the rule's
        ///          original key (including the existence premise itself).
        ///          Requires at least two companion non-anchor premises
        ///          alongside the existence premise so unary or 2-premise rules
        ///          never eagerly materialize existences.
        /// @invariant Must be >= 2 (`>= 1` witnessing relation + `1` existence
        ///            premise); changing requires validating `FTA2`/`ENT2` RT
        ///            and non-vacuity.
        /// @see `AdmissionPolicy::witnessedExistenceSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kWitnessedExistenceMinPremises = 3;

        /// @brief Exact number of positive operator premises (a configuration
        ///        with an output slot) of a rule on the compound-operator
        ///        admission route
        ///        (D-569).
        ///
        /// @details
        /// The rule shape the maintainer set for FTA2 row 16 (the fold of an
        /// appended sequence): its premises `in2`, `appendToSequence`, `fold`
        /// and `in3` are four operators. An exact count, not a minimum,
        /// keeps the route to that shape.
        ///
        /// @see `AdmissionPolicy::compoundOperatorSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kCompoundOperatorRoutePremises = 4;

        /// @brief Maximum number of compound operators (compiled non-atomic
        ///        entities, lower bound 1) among the operator premises of a rule
        ///        on the compound-operator admission route
        ///        (D-569, extended by D-1165).
        ///
        /// @details
        /// Accepts 1 (`SQ_gcd` with `gcd`) up to 2 (Row 16's `appendToSequence`
        /// and `fold`) compound operator premises among `kCompoundOperatorRoutePremises`.
        ///
        /// @see `AdmissionPolicy::compoundOperatorSlotQualifies` — the one
        ///      consumer.
        static constexpr int32_t kCompoundOperatorRouteCompounds = 2;

        /// @brief Ceiling on one registered or-operator's FLATTENED leaf
        ///        count for the reduced-or pre-mint closure.
        ///
        /// @details
        /// `preMintReducedOrs` registers the single-elimination closure of
        /// every registered pool or (k reduced (k-1)-ary operators per
        /// k-ary or, recursively). The closure size grows combinatorially
        /// in k, so a runaway leaf count must fail loudly at the pre-mint
        /// seam, not silently flood the registry. The current pool tops
        /// out at k = 3 (trichotomy); 8 leaves headroom above that. A
        /// firing assert names this constant — widen with evidence, never
        /// soften (Rule 19).
        ///
        /// @see `OrRuleCompiler::preMintReducedOrs` — the consumer.
        static constexpr int32_t kMaxReducedOrLeaves = 8;

        /// @brief Rule-19 tripwire on the subset-exclusion detector's
        ///        per-registry-entry embed search.
        ///
        /// @details
        /// `isSubsetExclusionInstall` matches one registry or's flattened
        /// leaf list against the head's leaves plus the premise negations
        /// by a backtracking embed walk. The true worst case at
        /// `kMaxReducedOrLeaves = 8` is orders of magnitude below this
        /// cap; a firing assert means a contract break (runaway
        /// unification, an oversized flat entity), never a tuning knob.
        ///
        /// @see `HashRuleClassifier::isSubsetExclusionInstall` — the consumer.
        static constexpr int32_t kSubsetExclusionEmbedCap = 4096;

        /// @brief Ceiling on the ELEMENT count of one integration-template
        ///        logical entity — sizes the fixed `ScratchString[]` /
        ///        `StrSpan[]` element runs the integration cores carry a
        ///        rewritten entity through (`prepareIntegrationCore`'s
        ///        `newElems` recursion run, `prepareIntegrationCore2`'s
        ///        per-entity `leElements` run).
        ///
        /// @details
        /// A compiled integration template's logical entity (`existence` / `and`
        /// / `or`) carries a handful of defining elements; an implication
        /// entity carries its whole chain, premises and head. The constant is
        /// `MAX_RULE_CHAIN_ELEMENTS`, so the implication of a rule at the
        /// storage cap fits. The named asserts at each fill site are Rule-19
        /// tripwires; if one ever fires the documented widening path is a
        /// page-tier `PagedVector<ScratchString>` run in place of the contiguous
        /// stack array. Widen only with evidence.
        ///
        /// @see `prepareIntegrationCore`, `prepareIntegrationCore2`.
        static constexpr int32_t MAX_INSTRUCTION_ELEMENTS = MAX_RULE_CHAIN_ELEMENTS;
        static_assert(kMaxOriginDeps >= MAX_RULE_CHAIN_ELEMENTS && MAX_INSTRUCTION_ELEMENTS >= MAX_RULE_CHAIN_ELEMENTS,
            "a rule at the storage cap: its firing's history line and its implication entity hold its whole chain");

        /// @brief Ceiling on the ENTITY count of one integration instruction —
        ///        sizes the stack tables indexed by entity: the OR-root marks and
        ///        the held-consumer flags of `prepareIntegrationCore2`, the walk
        ///        tables of `IntegrationProcessor::holdConsumersOfUnprovedOutputs`
        ///        and those of `AdmissionMemory::integrationTrialGates` /
        ///        `integrationEnclosingFill`.
        ///
        /// @details
        /// An instruction holds the whole definition tree of its goal: every
        /// configured definition inside it is unfolded, while implications stay
        /// single entities. A goal over several deep definitions has many
        /// entities: HWD row 1.6's `adderSpec` (three `placeVal` subtrees of 29
        /// entities each and its `adderEq` chain) has 104. The bound is separate
        /// from `MAX_INSTRUCTION_ELEMENTS`, which bounds one entity's elements
        /// (D-812). Every table it sizes is a `bool`
        /// or `int32_t` run, at most 1 KiB on the stack.
        static constexpr int32_t MAX_INSTRUCTION_ENTITIES = 256;

        /// @brief Ceiling on the names in one integration instruction's path
        ///        list (D-529).
        ///
        /// @details The list holds the integration goal's fixed arguments (at
        /// most `MAX_ARITY`) plus one value per marker fill along the path;
        /// every fill prunes an entity, so a path has at most
        /// `MAX_INSTRUCTION_ELEMENTS` fills. Sizes the stack runs that parse
        /// and rebuild a list; the asserts at those sites are Rule-19
        /// tripwires.
        ///
        /// @see `buildPathListScratch`, `extendPathListScratch`.
        static constexpr int32_t MAX_PATH_VARIABLES = MAX_ARITY + MAX_INSTRUCTION_ELEMENTS;

        /// @brief Ceiling on the count of DISTINCT bracketed tokens collected from
        ///        one expression by `collectExprTokens` — sizes the fixed token /
        ///        `StrReplacement` stack runs in `stripUPrefixASTScratch` (and the
        ///        integration builders that reuse it).
        ///
        /// @details
        /// The `stripUPrefixAST` twin walks every `[...]` token of an expanded
        /// implication and keeps the DISTINCT `u_`-prefixed ones for a `u_`-strip
        /// rewrite; the distinct-token count is bounded by the expression's
        /// variable population, which stays well under this generous headroom
        /// bound. The retired heap `std::set<std::string> tokens` had no ceiling.
        /// The named asserts at the fill sites are Rule-19 tripwires; the widening
        /// path is a page-tier `PagedVector<StrSpan>` token run in place of the
        /// contiguous stack array. Widen only with evidence.
        ///
        /// @see `stripUPrefixASTScratch`, `expandSignatureForIntegrationScratch`.
        static constexpr int32_t MAX_EXPR_TOKENS = 512;
    };

    // A commutative operator is an anchor argument, so the anchor arity
    // bounds the declared positions.
    static_assert(ProverParameters::kMaxCommutativeAnchorPositions == ExecutionParameters::MAX_ARITY,
                  "commutative anchor positions are bounded by the anchor arity");

    // RT measurement tunables — only consulted when RT_MEASUREMENT == 1.
    // See `docs/_meta/rt_measurement.md` and the `#define RT_MEASUREMENT`
    // block at the top of this file.
    struct RTMeasurementParameters {
        // Online dump fires once a single call of a tracker home has been
        // running this many wall-clock seconds without returning.
        static constexpr int RT_TIME_TRIGGER_SECONDS = 360000;

        // Section rows below this share of the call's total elapsed
        // self-time are folded into the trailing "other sections each
        // < N % of total" line instead of appearing as their own row.
        // Set to 0 so every scope (including small parent scopes
        // shrunken by exclusive-time attribution to nested children)
        // is visible — the user wants the full picture, not a filtered
        // top-N view.
        static constexpr int RT_MIN_PERCENTAGE = 0;

        // Maximum number of distinct (label, parent) section rows per call of
        // any tracker home (phase 1, the executor, the finalize, phase 3).
        // The rows are one heap block per tracker: the tracker is debug
        // infrastructure, exempt from Rule 28 (maintainer, 2026-11-21). Sized
        // for the phase-1/3 atomic split: the standardProcessing absorb and
        // the deposit-door tree open one row per (label, parent) pair, and
        // the external/internal absorb parents double the door rows; the
        // hash-memory install scopes (HM_*) open under every install caller
        // (the door's pools, the integration prepare, the compact re-expands),
        // which is what pushed the row count past 192; the atomic install
        // dissection (per-permutation key build / the cold-writer
        // interiors / the CSR store) multiplies those rows by
        // the install's pools and the admission passes, hence
        // 4096.
        static constexpr int RT_MAX_SECTIONS = 4096;

        // Capacity of the open-scope stack — the DYNAMIC nesting depth,
        // distinct from the distinct-row cap above. Re-entrant call chains
        // (the deposit door re-entering itself through class-update
        // products) push one frame per nested scope even though recursion
        // collapsing re-uses the section rows, so this is sized for deep
        // recursion. Exceeding it trips a Rule-19 assert.
        static constexpr int RT_MAX_OPEN_DEPTH = 1024;
    };

}
