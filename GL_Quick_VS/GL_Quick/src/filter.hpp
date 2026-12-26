/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/// @file
/// @brief Counterexample (CE) filter — declarations shared with the prover
/// translation unit.
///
/// @details
/// `CounterexampleFilter` in `proof/counterexample_filter.hpp` owns filter
/// setup and publication; `filter.cpp` retains the Prover phase loop. This header
/// is the home for CE-only types and free helpers that should not pollute
/// `prover.hpp` / `memory.hpp`.
///
/// The CE filter is the *peek-and-prune* stage of the pipeline: every
/// candidate conjecture that is a chain of atoms is judged by a join of its
/// premises over the rows of a fact table
/// (`files/simple_facts/simple_facts_<anchor>_<n>.txt`, `CeFactJoin`). A
/// counterexample marks the conjecture `successful` (i.e. *refuted*) in
/// `contradictionTable[i]`; the filter then DROPS it — only rows with
/// `successful == false` survive into `filtered_conjectures.txt` for the
/// main prover stage.
///
/// @see [`docs/agentic_swdd/10_pipeline/03_ce_filter.md`](../../docs/agentic_swdd/10_pipeline/03_ce_filter.md)
///      for the full pipeline-stage chapter.

#include "compiler.hpp"
#include "parameters.hpp"
#include "memory.hpp"
#include "inference/ce_fact_join.hpp"

namespace gl {

    /// @brief One row of the CE-filter contradiction table.
    ///
    /// @details
    /// `Prover` holds a `std::vector<ContradictionItem>`
    /// (`contradictionTable`) keyed by conjecture index. Per-row `successful`
    /// is set `true` when the fact join finds a counterexample to the
    /// conjecture — `successful == true` means REFUTED; the filter keeps only
    /// `!successful` rows. `firings` counts the assignments the join visited
    /// that make every premise a fact row (`Prover::runCeFactJoinRound`), zero
    /// exactly when there is none. CE-only — referenced from `filter.cpp`.
    ///
    /// @see `prover.hpp::contradictionTable`.
    struct ContradictionItem {
        std::string expr;
        bool successful;
        int64_t firings = 0;
        ContradictionItem()
            : expr(),
            successful(false){
        }
        ContradictionItem(const std::string& expr_,
            int successful_)
            : expr(expr_),
            successful(successful_) {
        }
    };

    /// @brief Required positive domain premise paired with a partial-predicate premise.
    ///
    /// @details
    /// Authored by the run configurator (`required_premises` in compiled config
    /// JSON); when a conjecture contains a positive premise atom of `premise`,
    /// a positive premise atom of `requires` agreeing on every 1-based
    /// `[pSlot, rSlot]` pair in `sharedSlots` is treated as a required domain
    /// premise by `isRequiredDomainPremise` / `dropUnneededPremiseConjectures`.
    struct RequiredPremiseRule {
        /// @brief Partial-predicate MPL whose premise presence triggers protection.
        std::string premise;

        /// @brief Required domain-predicate MPL name.
        std::string requires;

        /// @brief Matching `[1-based premise slot, 1-based requires slot]` pairs.
        std::vector<std::pair<int, int>> sharedSlots;
    };

    /// @brief Symmetric mirror-partner index: pool conjecture string → its
    ///        mirror partner strings, both directions inserted.
    using MirrorPartnerMap =
        std::unordered_map<std::string, std::vector<std::string>>;

    /// @brief Load `mirror_pairs.txt` into a symmetric partner map.
    ///
    /// @details
    /// Reads the conjecturer-written pairs artifact (one
    /// `source<TAB>mirror` row per operator-only conjecture whose mirror
    /// entered the pool; both columns byte-identical to `conjectures.txt`
    /// lines) and inserts BOTH directions — `source → mirror` and
    /// `mirror → source` — with per-key duplicate suppression, so the CE
    /// filter's flip pass can follow the relation from whichever member a
    /// counterexample refutes. Rows are read in file order (source-sorted by
    /// the writer), keeping each key's partner vector deterministic.
    /// Trailing `\r` is stripped; empty lines are skipped (an empty file is
    /// a defined result: no pairs, no flips).
    ///
    /// The file's existence is part of the pipeline contract: the
    /// conjecturer writes it unconditionally whenever `conjectures.txt` is
    /// written, so absence means the pipeline was invoked out of order —
    /// asserted, not tolerated.
    ///
    /// @param path Full path to the batch's `mirror_pairs.txt` in the
    ///             counterexample filter's folder (the batch's theorems folder
    ///             below the output root; the shortcut tree in shortcut mode).
    /// @return Symmetric partner map; empty when the file has no rows.
    /// @see [D-229](../../docs/agentic_swdd/40_decisions.md#d-229)
    MirrorPartnerMap loadMirrorPairs(const std::filesystem::path& path);

    /// @brief Flip the mirror partners of CE-refuted conjectures to refuted.
    ///
    /// @details
    /// The mirror-refutation heuristic's flip pass. Snapshots which slots the
    /// CE bursts refuted (`table[i].successful` seeds), then sweeps them in
    /// ascending index order: for every seeded conjecture, each partner from
    /// `partners` that is present in this batch has its slot's `successful`
    /// set `true`. Only CE-confirmed refutations seed — a flipped slot never
    /// seeds further flips (no cascading) — so the outcome is a pure function
    /// of the CE verdicts plus the pairs file, independent of sweep order. A
    /// partner absent from `conjectures` is a defined case (refuted or
    /// flipped in an earlier fact-file pass, or deduplicated at generation),
    /// not a failure.
    ///
    /// Refutation-side only: this marks conjectures as dropped pre-prover; no
    /// mirror ever re-enters as a proof step
    /// ([I-81](../../docs/agentic_swdd/30_invariants.md#i-81) / D-112).
    ///
    /// @param table       The CE contradiction table, one slot per
    ///                    conjecture; flipped in place.
    /// @param conjectures The batch's conjecture strings, index-aligned with
    ///                    `table`.
    /// @param partners    Symmetric partner map from `loadMirrorPairs`.
    /// @return Number of slots flipped by this pass.
    /// @see loadMirrorPairs — builds `partners`.
    int applyMirrorRefutations(std::vector<ContradictionItem>& table,
        const std::vector<std::string>& conjectures,
        const MirrorPartnerMap& partners);

    /// @brief Whether the never-fired filter may judge a counterexample-filter survivor.
    ///
    /// @details
    /// A survivor whose rule fired no conclusion in any pass has no fact
    /// instance of its premises (D-714). That shows
    /// its premises never hold together only when every variable ranges over
    /// values the facts cover; the facts name numbers only, so a variable of
    /// another definition set (a set of numbers, a function) leaves the
    /// survivor unjudged. The batch lists the covered definition sets
    /// (`ProverParameters::judgesNeverFired`). The survivor qualifies when
    /// its premises after the anchor and its conclusion are atoms or negated
    /// atoms, the conclusion is not the anchor, and every variable that is
    /// not an anchor argument has a listed definition set: the set of its
    /// slot in an atom other than an equality, or, for a variable that only
    /// equalities mention, the equality's.
    ///
    /// @param conjecture The survivor,
    ///        `(>[anchor arguments](Anchor[...])(>[...](premise)...(conclusion)))`.
    /// @param parameters The batch's prover parameters (its never-fired definition sets).
    /// @param configurations The batch's compiled expression configurations.
    /// @return True when the never-fired filter may judge the survivor.
    /// @invariant An atom whose expression has no configuration, a slot
    ///            without a definition set, or a variable that two atoms other
    ///            than equalities give two definition sets asserts.
    bool neverFiredJudgeable(const std::string& conjecture, const ProverParameters& parameters,
                             const ce::CoreExpressionMap& configurations);

    /// @brief Drop the survivors whose rule never fired, among those the filter may judge.
    ///
    /// @details
    /// The never-fired filter (D-714) runs after the
    /// last counterexample pass. A survivor is dropped when its rule fired
    /// no conclusion in any pass, the fact join judged it, and
    /// `neverFiredJudgeable` holds; every other survivor is kept. A survivor
    /// the join held out is a conjecture the join does not read: its zero
    /// firings show nothing about its premises, so it is kept. Both lists keep
    /// the survivors' order.
    ///
    /// @param survivors The counterexample filter's survivors, in file order.
    /// @param firings Conclusions fired per conjecture over every pass
    ///        (`Prover::ceFiringsByConjecture`).
    /// @param heldOut The conjectures the fact join held out
    ///        (`Prover::ceHeldOutConjectures`).
    /// @param parameters The batch's prover parameters.
    /// @param configurations The batch's compiled expression configurations.
    /// @param dropped Out: the dropped survivors are appended, in file order.
    /// @return The kept survivors, in file order.
    /// @invariant A survivor without a firing count asserts: every survivor
    ///            ran a clone in every pass; a held-out survivor fired nothing
    ///            (asserted).
    std::vector<std::string> dropNeverFiredSurvivors(const std::vector<std::string>& survivors,
        const std::unordered_map<std::string, int64_t>& firings,
        const std::unordered_set<std::string>& heldOut, const ProverParameters& parameters,
        const ce::CoreExpressionMap& configurations, std::vector<std::string>& dropped);

    /// @brief What the fact join found for one conjecture over every fact
    ///        file of a batch.
    ///
    /// @details
    /// One record per conjecture that `judgeByFactJoin` judged.
    /// `passesRead` counts the fact files whose join read the conjecture
    /// (`ceReadJoinRule`); `refuted` is true when the join of some fact file
    /// refuted it (`CeFactJoin::judge`); `firings` sums, over the fact files,
    /// the assignments the join visited that make every premise a fact row.
    /// A conjecture the join does not read adds nothing in that file.
    struct CeFactJoinTally {
        int32_t passesRead = 0;
        bool refuted = false;
        int64_t firings = 0;
    };

    /// @brief Judge a list of conjectures by the fact join on every fact
    ///        file, outside the counterexample passes.
    ///
    /// @details
    /// The conjecture filter's test that every premise is needed
    /// (`dropUnneededPremiseConjectures`) judges conjectures that are not
    /// the batch's own: each survivor without one of its premises. They must
    /// leave no trace in the batch's filter state, so they do not go through
    /// the counterexample rounds (`Prover::runCeFactJoinRound`), which write
    /// the contradiction table, the `[CE-CLONE]` census lines and the
    /// batch's firing and held-out records, and they get no mirror
    /// refutation. For each fact file in order this function builds the
    /// join's rows once (`CeFactJoin::build`), reads (`ceReadJoinRule`) and
    /// judges (`CeFactJoin::judge`) every eligible conjecture across worker
    /// threads (sequentially below 128 conjectures), adds each outcome to the
    /// conjecture's tally and releases the rows (`CeFactJoin::reset`). When
    /// @p skipDecided is true, conjectures already refuted or not read in an
    /// earlier fact file are skipped on subsequent passes. With no fact file
    /// every tally stays zero.
    ///
    /// The join itself is used as the counterexample passes use it: its
    /// rows and names on its own arena, a stack rule per worker. The
    /// tallies are the still-heap caller's vector, with disjoint indices per
    /// worker chunk.
    ///
    /// @param join The batch's fact join (`Prover::ceFactJoin`), not active.
    /// @param factFiles The lines of every fact file of the batch
    ///        (`CounterexampleFilter::readSimpleFacts`), in pass order.
    /// @param conjectures The conjectures to judge.
    /// @param skipDecided When true, skip conjectures already refuted or
    ///        missed by an earlier fact file on subsequent passes.
    /// @return One tally per conjecture, in the order of @p conjectures.
    /// @invariant The join is not active on entry (asserted by
    ///            `CeFactJoin::build`) and not active on return.
    /// @see dropUnneededPremiseConjectures, CeFactJoin, ceReadJoinRule.
    std::vector<CeFactJoinTally> judgeByFactJoin(CeFactJoin& join,
        const std::vector<std::vector<std::string>>& factFiles,
        const std::vector<std::string>& conjectures,
        bool skipDecided = false);

    /// @brief The verdict of one conjecture of a counterexample pass.
    ///
    /// @details
    /// One record per conjecture a round of the fact join handled, read or
    /// not, written as one `[CE-CLONE]` line of the run diagnostics log.
    /// `refuted` is the join's verdict; mirror flips come after the pass.
    /// `firings` is the conjecture's count in the contradiction table after
    /// the round (`ContradictionItem::firings`). Observation only (the I-44
    /// discipline).
    struct CeCloneCensus {
        std::size_t index = 0;
        bool refuted = false;
        int64_t firings = 0;
    };

    /// @brief Wall times and outcome of one counterexample filter pass (one
    ///        fact file).
    ///
    /// @details
    /// Written as one `[CE-PASS]` diagnostics line at the pass end. `facts`
    /// counts the fact rows without repeats, `loadSeconds` covers reading and
    /// sorting them (`CeFactJoin::build`), `mainSeconds` the join's rounds
    /// (the `overall` of the run-log line), `releaseSeconds` the rows'
    /// release, `mirrorSeconds` the mirror flip pass and `collectSeconds` the
    /// survivor collection; `totalSeconds` spans the whole pass.
    /// `refutedByFilter` counts the join's refutations, `mirrorFlipped` the
    /// flips, `deferred` the mirror partners held for the second round and
    /// `skipped` those never judged because their partner was refuted
    /// (`planMirrorRounds`). Observation only.
    struct CePassCensus {
        std::string batch;
        int pass = 0;
        std::size_t conjectures = 0;
        int32_t facts = 0;
        int refutedByFilter = 0;
        int mirrorFlipped = 0;
        std::size_t deferred = 0;
        std::size_t skipped = 0;
        std::size_t survivors = 0;
        double loadSeconds = 0.0;
        double mainSeconds = 0.0;
        double releaseSeconds = 0.0;
        double mirrorSeconds = 0.0;
        double collectSeconds = 0.0;
        double totalSeconds = 0.0;
        // The conjectures judged by the fact join (`CeFactJoin`) and the wall
        // time of its rounds.
        std::size_t joined = 0;
        double joinSeconds = 0.0;
        // The conjectures the join did not read (a nested expression): kept,
        // not judged.
        std::size_t unread = 0;
        // The join rounds judged on the pass's own thread alone (one chunk).
        std::size_t inlineRounds = 0;
        // The join rounds judged with workers of the fact join's pool.
        std::size_t poolRounds = 0;
    };

    /// @brief The two clone rounds of a counterexample pass under mirror
    ///        refutation.
    ///
    /// @details
    /// `first` holds the conjecture indices run in the first round, in
    /// ascending order. `deferred` holds, for every one-to-one mirror pair
    /// of the pass, the higher index with its partner, the lower index (also
    /// ascending by the deferred index); the deferred conjecture runs in the
    /// second round only when its partner survived the first.
    struct MirrorRoundPlan {
        std::vector<std::size_t> first;
        std::vector<std::pair<std::size_t, std::size_t>> deferred;
    };

    /// @brief Split a counterexample pass into the mirror rounds.
    ///
    /// @details
    /// A conjecture's verdict after the mirror pass is its own refutation or
    /// the refutation of a partner (`applyMirrorRefutations`). For a pair
    /// whose two members are each other's only partner present in the pass,
    /// a refuted lower member therefore decides the higher one, and the
    /// higher one cannot flip anything its partner did not already decide,
    /// so running it is waste: the higher index is deferred and runs only if
    /// the lower survived. Conjectures with several partners present, a
    /// partner absent from the pass, or themselves as partner stay in the
    /// first round, which keeps the final verdicts identical to running
    /// every conjecture. The first occurrence of a repeated conjecture
    /// string is its slot, as in `applyMirrorRefutations`.
    ///
    /// @param conjectures The pass's conjecture strings, index-aligned with
    ///                    the contradiction table.
    /// @param partners    Symmetric partner map from `loadMirrorPairs`.
    /// @return The first-round indices and the deferred pairs.
    /// @see applyMirrorRefutations, Prover::filterConjecturesWithCE.
    MirrorRoundPlan planMirrorRounds(const std::vector<std::string>& conjectures,
        const MirrorPartnerMap& partners);

    /// @brief Write the `[CE-CLONE]` diagnostics line of one conjecture into
    ///        a caller buffer.
    ///
    /// @details The fields of `formatCeCloneLine`, without a heap string.
    ///
    /// @param line     The buffer.
    /// @param capacity Its size in bytes; a line that does not fit asserts.
    /// @param batch    The batch (anchor) name.
    /// @param pass     The pass number within the process, from 1.
    /// @param clone    The conjecture's census.
    /// @return The line's length, without a terminator.
    int formatCeCloneLineTo(char* line, int capacity, const std::string& batch, int pass,
        const CeCloneCensus& clone);

    /// @brief Format the `[CE-CLONE]` diagnostics line of one conjecture.
    ///
    /// @details
    /// `key=value` fields in a fixed order: batch, pass, conjecture index,
    /// verdict and firing count. No trailing newline.
    ///
    /// @param batch The batch (anchor) name.
    /// @param pass  The pass number within the process, from 1.
    /// @param clone The conjecture's census.
    /// @return The complete line without a line terminator.
    /// @see CeCloneCensus, Prover::filterConjecturesWithCE.
    std::string formatCeCloneLine(const std::string& batch, int pass,
        const CeCloneCensus& clone);

    /// @brief Format the `[CE-PASS]` diagnostics line of one filter pass.
    ///
    /// @details
    /// `key=value` fields in a fixed order: batch, pass, the workload and
    /// outcome counts (mirror rounds included), the stage walls, then the fact
    /// join's counts, wall and rounds. Seconds with six decimals; no trailing
    /// newline.
    ///
    /// @param pass The pass census.
    /// @return The complete line without a line terminator.
    /// @see CePassCensus, Prover::filterConjecturesWithCE.
    std::string formatCePassLine(const CePassCensus& pass);
} // namespace gl
