/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <filesystem>
#include <cstdint>
#include <unordered_map>
#include "../logical_block/admission_memory.hpp"
#include "../logical_block/integration_processor.hpp"
#include "../logical_block/implication_subproofs.hpp"
#include "../logical_block/rejected_source_replay.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../logical_block/compact_rule_processor.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/equivalence_processor.hpp"
#include "../logical_block/equality_propagation.hpp"
#include "../logical_block/equivalence_admission_rewriter.hpp"
#include "../logical_block/watch_processor.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../logical_block/or_implication_processor.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/unary_integration_processor.hpp"
#include "../logical_block/goal_processor.hpp"
#include "../logical_block/scope_lifecycle.hpp"
#include "../logical_block/logic_block_operations.hpp"
#include "../logical_block/block_mail_processor.hpp"
#include "../logical_block/anchor_scope_queries.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/block_key_reader.hpp"
#include "../logical_block/phase13_timing_slot.hpp"
#include "../logical_block/watch_ledger.hpp"
#include "../project_paths.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory.hpp"
#include "../filter.hpp"
#include "../compilation_state.hpp"
#include "../compiler/expression_parser.hpp"
#include "../compiler/compilation_normalizer.hpp"
#include "../compiler/compilation_persistence.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_key_builder.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../inference/hash_request_generator.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../inference/burst_stop_line.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/deferred_ancestor_admission.hpp"
#include "../logical_block/update_global_single_chapter_record.hpp"
#include "../logical_block/or_implication_refuter.hpp"
#include "../logical_block/or_implication_selection.hpp"
#include "../logical_block/watch_bridge.hpp"
#include "../logical_block/canonical_form_cache.hpp"
#include "../logical_block/compact_canon_pair.hpp"
#include "../logical_block/numeric_less.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../logical_block/unary_rule_memory.hpp"
#include "../logical_block/admission_marker_builder.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/or_rule_compiler.hpp"
#include "../compiler/structural_compiler.hpp"
#include "../compiler/supporting_rule_compiler.hpp"
#include "../compiler/compilation_reuse.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory_infra/steward.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../mail_log.hpp"
#include "../simple_map_store.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
namespace tests { struct TheoremPublisherFixture; }
/// @brief Theorem Publisher operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class TheoremPublisher {
friend struct tests::TheoremPublisherFixture;
public:
/// @brief Bind the theorem publisher operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param anchorScopeQueries Borrowed AnchorScopeQueries interface or state; must outlive this component.
/// @param body Borrowed Memory interface or state; must outlive this component.
/// @param definitionExpansion Borrowed DefinitionExpansion interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param dependenciesMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param fullTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalDependencies Borrowed Dependencies interface or state; must outlive this component.
/// @param globalTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremProducers Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremStrings Borrowed std::vector interface or state; must outlive this component.
/// @param orInRunScannedRows Borrowed std::vector interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param pendingCompactionMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param pendingCompactionQueue Borrowed std::vector interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param retractedVacuousTheorems Borrowed std::vector interface or state; must outlive this component.
/// @param scopeLifecycle Borrowed ScopeLifecycle interface or state; must outlive this component.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param steward Borrowed std::vector interface or state; must outlive this component.
/// @param structuralCompiler Borrowed StructuralCompiler interface or state; must outlive this component.
/// @param theoremListMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param updateGlobalSingleChapterPages Borrowed std::vector interface or state; must outlive this component.
/// @param orInRunCompanions Existing shared state or operation interface, borrowed for this component lifetime.
/// @return None; construction binds the supplied references.
TheoremPublisher(AnchorScopeQueries& anchorScopeQueries, Memory& body, DefinitionExpansion& definitionExpansion, const CompiledDefinitionRegistry& definitions, std::mutex& dependenciesMutex, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList, Dependencies& globalDependencies, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList, std::vector<const Memory*>& globalTheoremProducers, std::unordered_set<std::string>& globalTheoremStrings, std::unordered_set<std::string>& orInRunScannedRows, const ProverParameters& parameters, std::mutex& pendingCompactionMutex, std::vector<std::tuple<std::string, int, int>>& pendingCompactionQueue, ProofHistory& proofHistory, std::vector<std::tuple<std::string, std::string, std::string, std::string>>& retractedVacuousTheorems, ScopeLifecycle& scopeLifecycle, SimpleMapStore& simpleMapStore, std::unique_ptr<MemorySteward>& steward, StructuralCompiler& structuralCompiler, std::mutex& theoremListMutex, std::optional<SealedPageSet>& updateGlobalSingleChapterPages, std::unordered_set<std::string>& orInRunCompanions);

public:
/// @brief Retire the logic blocks of a head-switched companion that an
        /// in-run or theorem subsumes.
        ///
        /// @details
        /// The companion follows from the or theorem, and a later proof of
        /// it is withheld (`orInRunCompanions`), so its own conjecture grid
        /// has no work left. The retirement gives the companion the lifecycle
        /// of a proved conjecture whose proof closed elsewhere:
        ///
        /// - its goal block (the last block of its premise chain) receives the
        ///   seed a firing complement twin would deposit, `negate(head)`, in
        ///   the settled-goal inbox, and wakes. The block's own end-of-burst
        ///   `drainDisprovedGoals` then closes the companion's goal with
        ///   success semantics and an opposite-head goal as disproved (D-279);
        /// - `deactivateUnnecessary` retires both contradiction twins and the
        ///   induction blocks of the companion and of its opposite-head
        ///   conjecture, as `updateGlobalSingleChapter` does for a proved
        ///   theorem, and deactivates every chain block left without an active
        ///   child or a `main` goal.
        ///
        /// A companion that was never scheduled as a conjecture has no goal
        /// block: the retirement is then a defined no-op. An inactive goal
        /// block has no goal left to settle and receives no seed. The walks
        /// set `deactivationSweepOwed`; the calling seam settles it.
        ///
        /// @param companion The head-switched companion of a registered
        ///        in-run or theorem, as recorded in `orInRunCompanions`.
        /// @return Nothing.
        /// @invariant Single-threaded phase-4 barrier seam only: it writes
        ///            other blocks' `isActive`, inbox and `hasWork` (I-28).
        /// @see `constructOrTheoremsInRun` — the only production caller.
        /// @see `deactivateUnnecessary`, `drainDisprovedGoals`,
        ///      `Memory::pendingDisprovedGoals`.
void retireSubsumedCompanion(const std::string& companion);

/// @brief Is a registered conjecture still open at a compression seam?
///
/// @details
/// Pass 2 of the conjecture filter (D-758)
/// judges only the conjectures the batch still works on. A conjecture is
/// open when all three hold:
///
/// - its goal block (the last block of its premise chain) is active;
/// - no settlement of its head waits in the block's settled-goal inbox
///   (`Memory::pendingDisprovedGoals` holds neither the head nor its
///   negation, D-279): a fired twin, an or companion and a retirement all
///   close the goal through that inbox at the block's next drain;
/// - the head's goal row at `main` is still in `intToBeProved`.
///
/// The goal registry and the inbox are persistent and readable while the
/// block's main arena is cold (I-108), but the head's name id lives in the
/// cold `NameMap`. A cold block is therefore reloaded for the lookup and
/// released again (`ensureLoaded`, then `releaseStaticBlocksDispatch`): the
/// lookup changes nothing, so the image on disk stays valid and the block
/// leaves exactly as cold as it came. This is a bare reload, legal only on
/// this post-prove, steward-free seam (I-111).
///
/// A retired conjecture is never open: its closure waits in the inbox until
/// the block's drain, which then erases the goal row.
///
/// @param conjecture The conjecture as the grid registered it (its
///        canonical spelling).
/// @return True iff the conjecture is open.
/// @invariant Every block of the conjecture's premise chain exists (the grid
///            creates them at seeding) and the head is a name of its goal
///            block (asserted); no steward is alive (asserted).
/// @invariant Single-threaded seam between `prove` calls only (I-28).
/// @see `Prover::runIntermittentConjectureFilter` — the only production
///      caller; `retireUselessConjecture`;
///      `GoalProcessor::drainDisprovedGoals` — the inbox's drain.
bool conjectureOpen(const std::string& conjecture);

/// @brief Retire a conjecture the intermittent conjecture filter found
///        useless, without a theorem of its own.
///
/// @details
/// Pass 2 of the conjecture filter (D-758)
/// runs at a compression seam and finds an open conjecture redundant (a
/// premise its other premises derive) or self-cancelling (premises that make
/// two of its variables equal, or contradict each other). Such a conjecture
/// says nothing new, so the batch stops working on it:
///
/// - the conjecture enters `retiredConjectures` in its registered spelling
///   and in the full-bind spelling the induction promotion registers, so
///   `updateGlobalSingleChapter` and `updateGlobal` assert that it is never
///   published;
/// - its head enters the goal block's `retiredGoalHeads`, so
///   `GoalProcessor::dischargeToBeProved` never closes the goal in the
///   bursts before the drain below: a retired conjecture is never proved
///   (D-767);
/// - its goal closes exactly as the goal of a subsumed or companion closes
///   (`retireSubsumedCompanion`): the negated head goes into the goal block's
///   settled-goal inbox, whose drain at the block's next burst erases the
///   head's goal row with the success-path scope wipes and closes the
///   opposite-head goal (D-279); both contradiction twins and the induction
///   blocks of the conjecture and of its opposite-head conjecture switch off
///   at once (`ScopeLifecycle::deactivateUnnecessary`).
///
/// Nothing is published: the drain only closes goals. The inbox and the
/// flags are persistent or never-deloaded state (I-108, I-153), so no reload
/// is needed. The walks set `deactivationSweepOwed`; the calling seam
/// settles it before the next burst.
///
/// @param conjecture The conjecture as the grid registered it (its
///        canonical spelling).
/// @return Nothing.
/// @invariant The conjecture's goal block exists and is active, and the
///            conjecture was not retired before (asserted); no steward is
///            alive (asserted).
/// @invariant Single-threaded seam between `prove` calls only (I-28).
/// @see `Prover::runIntermittentConjectureFilter` — the only production
///      caller; `conjectureOpen`; `retireSubsumedCompanion` — the shared
///      goal closure.
void retireUselessConjecture(const std::string& conjecture);

/// The conjectures pass 2 of the conjecture filter retired
/// (`retireUselessConjecture`), in their registered and full-bind spellings;
/// publication asserts that none of them is published. Written and read
/// single-threaded (the seam writes, the barrier drains read).
std::unordered_set<std::string> retiredConjectures;

/// The spellings of the lemmas the equivalence merge added to the batch's
/// conjectures only as bridges (no conjecture of the batch states them) and
/// of their head-switched mirrors, in their registered and full-bind forms
/// (D-770). Such a lemma is proved without broadcast: a
/// single-chapter proof is registered in the proved-not-broadcast tier
/// (`updateGlobalSingleChapter`, and `publishDirectProof` for a direct proof
/// at the grid build), an induction proof only closes its goal and is
/// recorded in `bridgeOnlyInductionProofs` (`updateGlobal`); either serves
/// the equivalence merge (`Prover::publishedProvedRows`), and the pre-split
/// merge never takes such a row as a guard variant
/// (`OrEliminationBuilder::constructOrEliminationInRun`). Written by
/// `Prover::recordSurvivorSpellings` before the grid build, read by the
/// grid build's publication and the single-threaded barrier drains.
std::unordered_set<std::string> bridgeOnlyConjectures;

/// The bridge-only lemmas an induction proved, in the full-bind spelling and
/// publication order, each once: closed goals without a registration
/// (D-770). Written by the single-threaded drain of
/// `updateGlobal`.
std::vector<std::string> bridgeOnlyInductionProofs;

/// @brief Publish a conjecture the grid build proved directly.
///
/// @details
/// The grid build (`ProofGridBuilder::runRecordedSeeding`) proves a
/// conjecture directly when its goal block already knew the head when its
/// goal step ran. Such a proof registers first-class as a `single chapter
/// proof`. A lemma added only as a bridge (`bridgeOnlyConjectures`) is proved
/// without broadcast instead: it lands in the proved-not-broadcast tier
/// (I-198), with its `fullTheoremList` mirror and one `Proved, not broadcast
/// (bridge only): <theorem>` line in the run log, as a single-chapter proof
/// of it does in `updateGlobalSingleChapter` (D-770). Its
/// chapter is the ordinary single-chapter walk of the producing block under
/// the tier's chapter kind.
///
/// @param theorem The directly proved conjecture, registered spelling.
/// @param producer The conjecture's goal block.
/// @return Whether a first-class row was appended (a tier row and a
///         duplicate return false).
/// @invariant Single-threaded, at the grid build; a bridge-only set exists
///            only outside compressor mode (asserted).
/// @see appendGlobalTheorem, updateGlobalSingleChapter.
bool publishDirectProof(const std::string& theorem, const Memory* producer);

/// @brief Refresh proof verdicts for the checkers of waiting weak steps.
///
/// @details Require an attributed first-class publication and a consistent
/// premise chain. Preview the batch's premise-pair vacuity certificates once
/// when at least one required checker is published.
///
/// @param proofBurstNumber Completed proof burst, or zero during setup.
/// @return Nothing.
/// @invariant Runs single-threaded after ordinary publication and retraction.
///            Updates checker verdicts without mutating theorem publication.
/// @see classifyVacuousPremisePairs, ScopeLifecycle::settleWeakTransfers.
void refreshTransferProofs(int proofBurstNumber);

private:
/// Publication position of every theorem `appendGlobalTheorem` appended and
/// of the canonical spelling of every compact the barrier broadcast, which
/// the blocks' `theorem` lines cite (`recordBroadcast`), in
/// publication order: the position a theorem had when it became available
/// to later proofs. An upgraded proved-not-broadcast row takes the position
/// of its upgrade; a retraction keeps the position (the row rejoins the
/// proof-graph list). The chapter export cites only theorems published
/// before the chapter's own (D-769).
std::unordered_map<std::string, int64_t> publicationOrder;
/// The position the next published theorem receives.
int64_t nextPublication = 0;
private:
/// @brief Look up an LB by its global key (the deepest-first chain of
/// `exprKey` values from the LB up to root).
///
/// @details
/// Companion to `getGlobalKey`: round-trip
/// `accessMemory(getGlobalKey(mb), root)` returns a pointer equal to
/// `&mb` for any LB still alive. Walks the LB tree from `bodyOfProves1`
/// step by step, taking the `SimpleMapStore` edge that matches each chain
/// element. Returns `nullptr` if any step doesn't have a matching
/// child — typically because the target LB has been torn down between
/// iterations.
///
/// @param theoremKey     Global key of the target LB (deepest first).
/// @param bodyOfProves1  Root sentinel from which to walk: `body`, the
///                       root of the main LB tree.
/// @return Pointer to the matching LB, or `nullptr` on miss.
/// @see `getGlobalKey` — produces the matching key.
Memory* accessMemory(const std::vector<std::string>& theoremKey,
            Memory& bodyOfProves1);

private:
/// @brief Try to back-reformulate a theorem's head from its disintegrated
/// form into a higher-level operator head.
///
/// @details
/// Back-reformulation inspects an incubator theorem of the shape
/// `anchor -> ... -> (op[..., X] -> [!]=[X, target])` and rewrites it to the
/// direct operator conclusion `anchor -> ... -> [!][op[..., target]]` when
/// `op` is a configured single-output operator with both
/// `cfg->incubatorEqualityHead` and `cfg->incubatorBackReformulation` enabled,
/// `X != target`, and `X` is freshly bound in the `op` premise (absent from
/// outer premises and other argument positions of `op`).
///
/// Returns `true` iff the back-reformulation succeeded (i.e. the theorem
/// matches an eligible positive equality-head operator premise); `backReformulated`
/// is populated with the rewritten form. Returns `false` if no operator matches
/// (including when `cfg->incubatorEqualityHead` or
/// `cfg->incubatorBackReformulation` is `false`, when the operator premise is
/// negated, or when removing that premise would leave `a_out` or a non-output
/// argument of the operator unbound per I-4), in which case `backReformulated`
/// stays unchanged. The function gates on `parameters.incubator_mode`,
/// per-operator `cfg->incubatorEqualityHead`, and
/// `cfg->incubatorBackReformulation` — non-incubator runs early-exit `false`
/// because back-reformulation is for incubator ground tables only; incubator
/// artefacts are tagged separately as `incubator back reformulation` and
/// never promoted to the main theorem list.
///
/// @param theorem           Source theorem text.
/// @param backReformulated  Reformulated form on success; untouched on
///                          failure.
/// @return True iff back-reformulation succeeded.
/// @invariant Gated by `parameters.incubator_mode`, `cfg->incubatorEqualityHead`,
///            and `cfg->incubatorBackReformulation`.
bool tryBackReformulateOperatorHead(
            const std::string& theorem,
            std::string& backReformulated);

public:
// analyze_expressions.cpp
// Thread-safe: locks globalTheoremList only when mutating it.
/// @brief Append a theorem tuple to `globalTheoremList` unless the
///        theorem string is already present — the sink dedup, with one
///        sanctioned exception: a first-class arrival UPGRADES an
///        existing proved-not-broadcast row in place.
///
/// @details
/// The single door for every `globalTheoremList` insertion. Locks
/// `theoremListMutex`, probes the companion `globalTheoremStrings`
/// membership set, and appends the `(theorem, method, aux2, aux3)`
/// tuple on first sight of the theorem string. First emission
/// wins between first-class methods: a theorem proved through two
/// first-class paths (e.g. a contradiction-LB
/// discharge and the ordinary goal closure of the same conjecture)
/// keeps the first-drained row and its method label; the later
/// arrival is dropped, so the proved-theorem artifacts and the
/// chapter export see each theorem exactly once. The
/// proved-not-broadcast tier is subordinate on BOTH sides of the
/// dedup: an incoming tier row never lands on an existing row of any
/// method, and an incoming first-class row REPLACES an existing tier
/// row in place (method, aux columns, recorded producer; the tier's
/// `fullTheoremList` mirror row leaves — the upgraded row re-mirrors
/// through the first-class path). The tier records a closure that
/// never circulated, so a circulating derivation of the same theorem
/// supersedes it. All callers are
/// single-threaded seams (post-join drains, registration, the
/// orchestrator, the export rebuild); the lock keeps the historical
/// guard of the raw `emplace_back` sites.
///
/// @param theorem  The theorem string (the dedup key).
/// @param method   Emission-path label (`single chapter proof`, `induction`, ...).
/// @param aux2     Method-specific third column.
/// @param aux3     Method-specific fourth column.
/// @param producer The grid LB whose discharge/promotion emitted the
///                 row (recorded in `globalTheoremProducers` for the
///                 vacuous-reversion sweep), or `nullptr` for
///                 producer-less paths.
/// @return `true` when the tuple was appended or an existing tier row
///         was upgraded in place, `false` when the
///         theorem string was already present (duplicate dropped).
/// @see `globalTheoremStrings`, `revertVacuousGlobalTheorems`; the
///      export rebuild in `visualizer.cpp` clears all three
///      containers together.
bool appendGlobalTheorem(const std::string& theorem,
            const std::string& method, const std::string& aux2,
            const std::string& aux3, const Memory* producer = nullptr);

public:
/// @brief Retract every global-theorem row whose producer LB turned
///        out unintentionally contradictory.
///
/// @details
/// The emission gates (`hasContradictedAncestor` at
/// `drainUpdateGlobalSingleChapter` and the induction promotion) suppress a
/// vacuous theorem at submission time — but an LB can emit theorems
/// in earlier iterations and only later derive its main-scope
/// statement/negation pair (the vacuous-premise flag,
/// `Memory::mainContradiction`). Those already-submitted rows are
/// retracted here: every `globalTheoremList` row whose recorded
/// producer has a contradicted self-or-ancestor leaves the list, its
/// string leaves the `globalTheoremStrings` dedup set (a later
/// legitimate prover of the same statement may re-append), its
/// producer slot leaves `globalTheoremProducers`, and matching
/// `fullTheoremList` rows leave too. The whole row is kept in
/// `retractedVacuousTheorems`: `fullRun` adds it to the proof-graph list
/// after the proved-theorem save (`appendVacuousRowsToProofGraph`), so the
/// theorem keeps its chapter while it never reaches `theorems.txt` or a
/// later batch (D-668). Runs at the post-join seam right
/// after `drainUpdateGlobalSingleChapter`, once per iteration — the flags
/// set by this iteration's worker phases are all visible, and the
/// list is only consumed post-prove. Primed `__contradiction__` LBs
/// never carry the flag (their contradiction is the intended
/// reductio), so disproof theorems are never retracted.
///
/// The theorem's earlier broadcast as a hash rule into other LBs stays:
/// within its batch a vacuous theorem remains usable, and every proof
/// that used it keeps its place in the pool.
///
/// @return Nothing.
/// @invariant Deterministic: the sweep order is list order; the
///            verdict is a pure function of producer flags.
/// @see appendGlobalTheorem, hasContradictedAncestor,
///      `Memory::mainContradiction`.
void revertVacuousGlobalTheorems();

public:
/// @brief Post-prove vacuity certificate: same-premise-chain theorems
///        with contradictory heads certify the chain unsatisfiable —
///        every theorem on that chain is a vacuous truth and leaves
///        the pool.
///
/// @details
/// Two proved theorems whose premise chains are the same multiset and
/// whose heads are `X` and `negate(X)` jointly refute their shared
/// premise set: with unsatisfiable premises both implications — and
/// every other theorem on the same chain — hold vacuously (ex falso)
/// and carry no mathematical content. No single LB need ever hold the
/// contradiction internally (the two heads can close in separate
/// conjecture LBs), so the vacuous-premise flag cannot catch this
/// class; the pair itself is the certificate — refutation-based
/// inconsistency detection of the hypothesis set, the vacuity-
/// detection judgment of model checking applied to the proved pool.
///
/// Runs single-threaded in `fullRun` after the prove pass and BEFORE
/// compression and every proved-theorem save, so a vacuous theorem
/// never reaches `theorems.txt` / `compiled_theorems.txt` and never
/// feeds a later batch. Classified theorems leave `globalTheoremList`
/// (+ the aligned producer vector, the dedup string set, and
/// `fullTheoremList`) and are returned whole: `fullRun` lists them in
/// the `vacuous_theorems.txt` artifact and adds them to the proof-graph
/// list after the save (`appendVacuousRowsToProofGraph`), so they keep
/// their chapters for every proof that cites them
/// (D-668).
///
/// @param removeRows Whether to retire the classified rows; false previews the
/// same certificate for a compression snapshot without mutating published history.
/// @return The classified rows (theorem, method, both auxiliary
///         columns), in pool order.
/// @invariant Deterministic: grouping keys are sorted premise chains;
///            removal order is pool order.
/// @see revertVacuousGlobalTheorems — the producer-flag certificate;
///      the two sets feed the same artifact and the same proof-graph
///      addition.
std::vector<std::tuple<std::string, std::string, std::string, std::string>> classifyVacuousPremisePairs(bool removeRows = true);

public:
/// @brief Add a batch's vacuous rows to the list its raw proof graph is
///        written from.
///
/// @details
/// A vacuous theorem leaves the published list (the retraction sweep or
/// the premise-pair classification) so that it never reaches
/// `theorems.txt` or a later batch, but within its batch it was a proved
/// theorem: its rule was broadcast, and other proofs may cite it. Its
/// chapter therefore stays in the proof graph. `fullRun` calls this after
/// the proved-theorem save, right before the raw proof graph is written:
/// every vacuous row is appended to `graphList` in its recorded order,
/// except a row whose theorem string is already in `graphList` (a later
/// non-vacuous proof of the same theorem, which carries the chapter) or
/// was appended by an earlier row of `vacuousRows` (the same theorem
/// retracted twice). Proof processing keeps only the chapters the
/// pool's theorems reach, so an uncited vacuous chapter is pruned there.
///
/// @param vacuousRows Rows that left the published list as vacuous, in
///        record order (retractions first, then premise pairs).
/// @param graphList The rows the raw proof graph is written from; the
///        vacuous rows are appended at its end.
/// @return The number of rows appended.
/// @invariant Deterministic: input order is kept; the existing rows of
///            `graphList` are not reordered.
/// @see revertVacuousGlobalTheorems, classifyVacuousPremisePairs.
static std::size_t appendVacuousRowsToProofGraph(
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& vacuousRows,
    std::vector<std::tuple<std::string, std::string, std::string, std::string>>& graphList);

private:
/// @brief Complete a tier row's provenance: deposit the `theorem`
/// history line for every registered theorem its LB chain cites
/// without one.
///
/// @details
/// A proved-theorem citation terminates a chapter walk through a
/// `theorem`-tagged origin row, which normally arrives with the
/// theorem's broadcast two iterations after registration. A
/// proved-not-broadcast closure characteristically kills its LB in
/// the same window BOTH its goals close (the pre-split twin
/// pattern), so the sibling theorem's broadcast never lands and the
/// tier chapter's walk would find a dangling citation — the
/// `no origin found` assert. Per Rule 16, the missing history line
/// is exactly that: missing documentation of a state the run
/// reached — this seam completes it at tier registration.
///
/// Walks the producer's LB chain to root; in each LB, scans the
/// decoded origin map for dependency expressions at `main` that are
/// registered theorems (`globalTheoremStrings`) with no origin row
/// of their own in that LB, and deposits `("theorem", [])` for
/// each. Runs on the single-threaded phase-4 drain; each LB is made
/// resident through the claim door when the steward is live (the
/// unit-test harness runs steward-less with resident LBs — both
/// contexts are defined, not a fallback).
///
/// @param producer The tier row's producing (leaf) LB.
/// @return Nothing.
/// @invariant Deposits only the `theorem` tag with zero
///            dependencies, only at `main`, only for
///            already-registered theorem strings — pure provenance
///            completion, never a proof input (I-44).
/// @see `updateGlobalSingleChapter` — sole caller (the tier branch).
void repairTierCitationOrigins(Memory* producer);

public:
/// @brief Record the typings known at `main` of a theorem's goal block
/// while the block is still readable.
///
/// @details
/// The goal block of a theorem is the logic block at the end of its
/// premise chain (`accessMemory(chainKeys, body)`): its `main` holds the
/// conjecture's premises and what was derived from them, the knowledge the
/// or-elimination license consults (D-684). The
/// license runs later, when the block may be discharged, and a discharged
/// block is never reloaded kernel-side (I-112). So the theorem drains
/// record, each time they register a row, the typings `(in[x,X])` the goal
/// block knows at `main` over the theorem's own names
/// (`goalBlockMainTypings`) in `goalBlockTypings`; a later registration of
/// the same row (a tier row upgraded) replaces the record with the block's
/// larger knowledge. A null goal block (the theorem's chain has no block)
/// and a discharged one record nothing: their knowledge is not readable,
/// the verdict of a row without a goal block. The block is read through
/// the claim door when the steward is live (`ensureLoadedForRead` in the
/// steward-less unit-test context, as `repairTierCitationOrigins` does);
/// the caller must not hold its claim.
///
/// @param theorem   The registered theorem row (asserted).
/// @param goalBlock The theorem's goal block, or `nullptr` when its chain
///                  has none.
/// @return Nothing.
/// @invariant Single-threaded phase-4 drain only; creates no statement,
///            history line or name in the block.
/// @see `typingKnownAtGoalBlock` — the reader; `updateGlobalSingleChapter`,
///      `updateGlobal` — the callers.
void recordGoalBlockTypings(const std::string& theorem, Memory* goalBlock);

/// @brief The typings a resident goal block knows at `main` over a
/// theorem's names, sorted.
///
/// @details
/// The theorem's names are the tokens of its bracket lists, binders and
/// arguments alike. For every ordered pair `(a, X)` of them the membership
/// `(in[a,X])` is probed at `main` (`lookupStatementFlags`, non-minting):
/// presence at `main`, the predicate of
/// `ScopeLifecycle::inductionTypingKnown`. A typing of a block-local name,
/// such as an existence witness, is never asked for: the license needs
/// typings of the theorem's own variables only. The probe count is the
/// square of the theorem's name count, independent of the block's size.
///
/// @param goalBlock A resident goal block (residency asserted).
/// @param theorem   The theorem whose names select the typings.
/// @return The known typings, sorted and unique.
/// @invariant Pure read of the block's registries; mints nothing.
/// @see `recordGoalBlockTypings` — the caller.
static std::vector<std::string> goalBlockMainTypings(const Memory& goalBlock, const std::string& theorem);

/// @brief Whether a theorem's goal block knew a typing at `main` when the
/// theorem registered.
///
/// @details
/// Reads the record `recordGoalBlockTypings` made. A row without a record
/// knows nothing there, the defined `false` verdict: a row a seam derived
/// (an or theorem, an or-elimination merge), a reformulated or
/// back-reformulated row, a row published at grid build, a row whose goal
/// block was not readable when it registered.
///
/// @param theorem A registered theorem row (asserted).
/// @param typing  The typing in the theorem's own naming.
/// @return True iff the record holds @p typing.
/// @invariant Reads RAM only; never touches a logic block (I-112).
/// @see `OrEliminationBuilder::findOrEliminationLicense` — sole caller.
bool typingKnownAtGoalBlock(const std::string& theorem, const std::string& typing);

private:
/// @brief Settle a directly-proved theorem: run the goal-lifecycle
        ///        walks (chain deactivation, twin and auxiliary retirement),
        ///        then — only when `registerGlobally` — register the theorem
        ///        globally (reformulation, `appendGlobalTheorem`, broadcast,
        ///        compaction staging).
        ///
        /// @details
        /// The lifecycle section is level-free by contract
        /// (D-278): a proved goal must close
        /// and release its LB chain regardless of premise-level coverage.
        /// `registerGlobally` carries the sealed `allLevelsInvolved` verdict
        /// from the discharge site; when false, nothing circulates (an
        /// emitted implication must have consumed every premise level), and
        /// the closure, a sound proof, is recorded in the proved-not-broadcast
        /// tier with its own chapter (D-278). A lemma the equivalence merge
        /// added only as a bridge (`bridgeOnlyConjectures`) takes the same
        /// tier whatever its verdict: it is proved for the merge and never
        /// circulates (D-770).
        ///
        /// @param theorem          The proven theorem's full-bind text.
        /// @param coreId           Sealing core (drain replay determinism).
        /// @param producer         The sealing LB (vacuity gate upstream).
        /// @param registerGlobally Sealed level verdict; false = lifecycle
        ///                         and the proved-not-broadcast tier only.
        /// @return Nothing.
        /// @see drainUpdateGlobalSingleChapter — the sole caller;
        ///      appendGlobalTheorem — the registration door.
void updateGlobalSingleChapter(const std::string& theorem, int coreId,
            const Memory* producer, bool registerGlobally);

public:
// analyze_expressions.cpp
// Thread-safe: locks globalDependencies briefly, and locks globalTheoremList only when pushing.
/// @brief Drain the per-thread `updateGlobalTuples` queue into the
/// global theorem list / dependency tracker.
///
/// @details
/// Post-`pool.join()` collector for the indirect (auxy-indexed) path.
/// During the parallel hash burst, workers cannot write to
/// `globalTheoremList` directly per
/// [I-28](../../docs/agentic_swdd/30_invariants.md#i-28); they enqueue tuples
/// `(auxyIndex, levelsMask, coreId)` instead. This function
/// is the single drain point that locks `theoremListMutex` /
/// `dependenciesMutex` once and folds every queued tuple into the
/// global side-tables.
///
/// The level verdict of an induction is a union: the triad promotes once
/// both its step and base closures are in and their levels, together with
/// the levels of the typing fact the induction consumes, cover every
/// premise level of the conjecture
/// (`ScopeLifecycle::inductionPremiseLevels`,
/// D-516). Only a triad that passes every gate
/// switches the conjecture's other blocks off (`deactivateUnnecessary`).
///
/// A winning triad stopped only by the missing typing fact is recorded on
/// its step win, and the barrier re-queues it once the fact arrives
/// (D-517).
///
/// A lemma the equivalence merge added only as a bridge
/// (`bridgeOnlyConjectures`) closes its goal and is recorded in
/// `bridgeOnlyInductionProofs` without a registration: it is proved for the
/// merge and never circulates, and the proved-not-broadcast tier has no
/// induction form (D-770).
///
/// @param auxyIndex   Auxiliary index identifying the theorem.
/// @param levelsMask  The levels the closure's proof used, one bit per
///                    level; 0 for a re-queued promotion.
/// @param coreId      Producing thread id (purely informational).
/// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — drain runs
///            only after `pool.join()`.
/// @see `updateGlobalSingleChapter` — direct (non-auxy) counterpart.
void updateGlobal(int auxyIndex, uint64_t levelsMask, int coreId);

public:
/// @brief Deterministic total order over two producer LBs — byte
        ///        lexicographic over the leaf-to-root `exprKey` chain.
        ///
        /// @details
        /// Walks both `parentMemory` chains in lockstep comparing the interned
        /// `exprKeyView` bytes level by level; the first differing level
        /// decides, a chain that is a strict prefix of the other sorts first,
        /// and the walk short-circuits to equal when the chains converge on a
        /// shared node. The chain bytes are a pure function of proof state —
        /// unlike a worker slot or an allocation address — so any drain that
        /// orders records by producer stays byte-identical across runs. The
        /// spans alias the never-deloaded skeleton interner, so the compare is
        /// legal for cold and discharged LBs and allocates nothing.
        ///
        /// @param a First producer LB (may be `nullptr` for producer-less rows).
        /// @param b Second producer LB (may be `nullptr`).
        /// @return Negative when `a` sorts before `b`, 0 when equal, positive
        ///         otherwise.
        /// @invariant Two DISTINCT LBs never share a byte-equal full chain —
        ///            asserted, the full-chain identity contract.
        /// @see updateGlobalSingleChapterLess — the consumer;
        ///      ProofBarrier::settleStepWins — orders the closed step blocks;
        ///      `Memory::exprKeyView`.
static int compareProducerChains(const Memory* a, const Memory* b);

private:
/// @brief Total order over `UpdateGlobalSingleChapterRec`: theorem bytes,
        ///        then level verdict (true first), then producer chain.
        ///
        /// @details
        /// Every key is a pure function of proof state, so the drain replays
        /// `updateGlobalSingleChapter` in a byte-identical order across runs. The
        /// verdict ranks BEFORE any producer identity because the sink's
        /// string dedup makes the first-drained record's method the
        /// registration: when one theorem seals from both a level-complete
        /// and a level-poor route in the same iteration, the level-complete
        /// record must win, else the theorem lands in the
        /// proved-not-broadcast tier although a full-level proof closed. The
        /// dispatch `coreId` is banned from the order — it is a scheduling
        /// race outcome, and ordering same-theorem records by it made the
        /// registration method (and, for a level-poor pair, the tier
        /// chapter's producer) flip run to run. Static — reads only the two
        /// records.
        ///
        /// @param a Left record.
        /// @param b Right record.
        /// @return Negative when `a` sorts before `b`, 0 when equal, positive
        ///         otherwise.
        /// @see drainUpdateGlobalSingleChapter — the replay; updateGlobalSingleChapter — the
        ///      sink; compareProducerChains — the producer tiebreak.
static int updateGlobalSingleChapterLess(const UpdateGlobalSingleChapterRec& a,
                                          const UpdateGlobalSingleChapterRec& b);

public:
/// @brief Drain the staged proven single-chapter theorems into
        ///        `updateGlobalSingleChapter`, sorted, after `pool.join()`.
        ///
        /// @details
        /// The single post-join replay of `updateGlobalSingleChapterPages`: gather the
        /// record pointers, index-sort on `updateGlobalSingleChapterLess` (theorem
        /// bytes, level verdict true-first, producer chain — every key a pure
        /// function of proof state), materialize each
        /// theorem's `std::string` at the still-heap `updateGlobalSingleChapter` edge and
        /// replay, then `seal` / `freePages` / `reset` the optional. Runs
        /// single-threaded; `updateGlobalSingleChapterPages` must be `emplace`d by
        /// `proveKernel`.
        ///
        /// @see updateGlobalSingleChapterLess; drainDeferredAncestorAdmissions — the
        ///      sibling sealed-page drain.
void drainUpdateGlobalSingleChapter();

private:
/// @brief Produce reformulated variants of a theorem — alternative
/// equivalent expressions that may be easier for the prover to absorb.
///
/// @details
/// Walks the theorem looking for reformulation opportunities:
/// - swap commutative-operator argument order,
/// - apply known operator-equivalences from `coreExpressionMap`,
/// - extract sub-implications that are independently reformulable.
///
/// Each successful reformulation becomes a `(tag, expression)` pair
/// in `outTheorems`. The tag distinguishes the reformulation type
/// (`reformulated from`, `mirrored from`, `incubator back reformulation`,
/// etc.). The tag is load-bearing: `reformulated from` is the
/// real-math (sound) provenance, while `incubator back reformulation`
/// is an incubator-only artefact that is unsound and must NEVER be
/// folded into a `reformulated from`. Downstream consumers must
/// preserve this distinction.
///
/// @param theorem      Source theorem text.
/// @param outTheorems  Output vector. Each pair is
///                     `(reformulation tag, reformulated text)`.
/// @return True iff at least one reformulation was produced.
bool reformulateTheorem(const std::string& theorem, std::vector<std::pair<std::string, std::string>>& outTheorems);

public:
/// @brief Record a mail-broadcast implication for deferred, single-threaded
/// compaction (D-76, Option A).
///
/// @details
/// The eight `updateGlobalSingleChapter` / `updateGlobal` broadcast sites call this
/// instead of compiling inline. Compiling inline is unsound: the
/// contradiction path reaches `updateGlobalSingleChapter` via the parallel
/// `addExprToMemoryBlock(... coreId ...)` worker call, and
/// `compileImplicationToCompact` mutates process-global `implCounter` /
/// `compiledExpressions` / `compilationReuse.entries()` with no lock — a data
/// race that made the compaction non-injective and the run
/// non-deterministic (violates I-28). This call only appends to
/// `pendingCompactionQueue` under `pendingCompactionMutex` (cheap,
/// parallel-safe — no global compile state touched). A single-threaded pass
/// after `pool.join()` sorts and drains the queue, performing the actual
/// compile + mail deposit deterministically.
///
/// @param original The original expanded implication string as it enters the
///        mail channel at the call site.
/// @param kySize `ky.size()` at the call site (0 for premise-chain-less
///        callers); participates only in the drain's deterministic sort —
///        the deposited level set is always empty (see the drain's
///        level-set comment).
/// @param coreId The broadcasting core id (no longer routes anything; the
///        deferred pass merges the compact deposit into the root's mailOut).
/// @return void.
/// @invariant Touches only `pendingCompactionQueue` (under
///            `pendingCompactionMutex`); never the global name-allocation
///            state.
/// @see compileImplicationToCompact, excludeRepetitions
void recordPendingCompaction(const std::string& original, int kySize, int coreId);

private:
// Appends a newly proved theorem to the persistent file storage.
void saveProvedTheorems();

public:
/// @brief Rewrite the batch's proved-theorem pool with the compression survivors.
///
/// @details
/// The sole cross-batch propagation path of a compressing batch: only the
/// essential theorems are inherited by subsequent batches. Truncates and
/// rewrites `theorems.txt` (expanded base form) and `compiled_theorems.txt`
/// (compiled form, for proof-graph pruning) in the batch's configured
/// theorems folder — `files/theorems` in a full run, the shortcut tree in
/// shortcut mode. Surviving external theorems are not written.
///
/// @param essentialTheorems The compression survivors.
/// @param externalTheorems The surviving external theorems, left out.
/// @param theoremsDir The batch's configured theorems folder; must exist.
/// @return Nothing.
/// @invariant Both files open and are written completely (asserted).
void saveProvedTheoremsFiltered(const std::vector<std::string>& essentialTheorems,
                                const std::unordered_set<std::string>& externalTheorems,
                                const std::filesystem::path& theoremsDir);

public:
/// @brief Merge an in-run seam's theorem-origin documentation mail into the
/// root's mailOut.
///
/// @details
/// The in-run construction seams broadcast through the deferred-compaction
/// drain, whose compilation/expansion records form a two-node cycle with no
/// leaf. Their `("theorem", [])` origins at `main` travel in one documentation
/// `Mail` merged here into the root's mailOut, shipped by the next commit
/// barrier together with the drain's compacts: the documentation every other
/// proved theorem's broadcast carries (`updateGlobalSingleChapter`).
///
/// The root's mailOut is deloadable: the claim handshake reloads it when the
/// steward is live, `ensureLoadedForRead` in the steward-less unit-test context
/// (the `repairTierCitationOrigins` precedent). A mail without origin lines
/// documents nothing this window and leaves the root untouched.
///
/// @param documentation Origin lines only; statements are asserted absent.
/// @return Nothing.
/// @invariant Single-threaded phase-4 barrier seam only.
/// @see `constructOrTheoremsInRun`, `constructOrEliminationInRun`.
void mergeTheoremOriginMailIntoRoot(const Mail& documentation);
private:
std::unordered_set<std::string>& orInRunCompanions;
// Typings at `main` of each registered row's goal block, recorded when
// the row registers (`recordGoalBlockTypings`), sorted.
std::unordered_map<std::string, std::vector<std::string>> goalBlockTypings;

AnchorScopeQueries& anchorScopeQueries;
Memory& body;
DefinitionExpansion& definitionExpansion;
const CompiledDefinitionRegistry& definitions;
std::mutex& dependenciesMutex;
std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList;
Dependencies& globalDependencies;
std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList;
std::vector<const Memory*>& globalTheoremProducers;
std::unordered_set<std::string>& globalTheoremStrings;
std::unordered_set<std::string>& orInRunScannedRows;
const ProverParameters& parameters;
std::mutex& pendingCompactionMutex;
std::vector<std::tuple<std::string, int, int>>& pendingCompactionQueue;
ProofHistory& proofHistory;
std::vector<std::tuple<std::string, std::string, std::string, std::string>>& retractedVacuousTheorems;
ScopeLifecycle& scopeLifecycle;
SimpleMapStore& simpleMapStore;
std::unique_ptr<MemorySteward>& steward;
StructuralCompiler& structuralCompiler;
std::mutex& theoremListMutex;
std::optional<SealedPageSet>& updateGlobalSingleChapterPages;
uint64_t globalTheoremNonAppendEpoch_ = 0;

public:
/// @brief Read the published theorem records.
/// @details Returns the existing collection without permitting external mutation.
/// @return Read-only records, valid for the lifetime of the publisher owner.
const auto& published() const { return globalTheoremList; }
/// @brief Read the monotonic counter bumped on every non-append mutation of `globalTheoremList`.
/// @details Plain appends leave this epoch unchanged; upgrades, vacuous retractions, and compression filtering advance it.
/// @return Current non-append mutation epoch.
uint64_t nonAppendMutationEpoch() const { return globalTheoremNonAppendEpoch_; }
/// @brief Read the publication positions of the batch's theorems.
///
/// @details
/// `appendGlobalTheorem` gives every theorem it appends the next position
/// and moves an upgraded proved-not-broadcast row to the position of its
/// upgrade, the moment it became available to later proofs; a retraction
/// keeps the position. The sorted proof-graph list loses this order, so
/// the chapter export reads it here to cite only theorems published before
/// the chapter's own (D-769).
///
/// @return Read-only map from theorem string to publication position,
///         valid for the lifetime of the publisher.
/// @see appendGlobalTheorem, TheoremUsageGraph::setPublicationOrder.
const std::unordered_map<std::string, int64_t>& publicationPositions() const { return publicationOrder; }
/// @brief Give the spelling that blocks cite for a broadcast theorem its
///        publication position.
///
/// @details
/// A block that installs a broadcast theorem's rule expands the theorem's
/// compact from the compact's stored elements, and its `theorem` line
/// (`CompactRuleProcessor::installExpandedImplication`, D-750) cites that
/// expansion: the compact's canonical reconstruction, which the barrier's
/// compaction drain builds for the compact's `compilation` row and hands
/// here. It can differ from the string `appendGlobalTheorem` listed: a
/// reformulation numbers its bound variables in another order, and
/// alpha-equivalent statements share the body compiled first. A spelling
/// without a position takes the next one; a spelling already positioned
/// (the listed string itself) keeps its own. The drain is single-threaded
/// and sorted, so the positions are deterministic, and a spelling broadcast
/// in one barrier lies before every theorem published in a later one
/// (D-769).
///
/// @param spelling The canonical reconstruction of the broadcast compact.
/// @return No value.
/// @see publicationPositions, appendGlobalTheorem, ProofBarrier::finish.
void recordBroadcast(const std::string& spelling);
/// @brief Read the retained complete theorem records.
/// @details Returns the existing collection without permitting external mutation.
/// @return Read-only records, valid for the lifetime of the publisher owner.
const auto& archived() const { return fullTheoremList; }
/// @brief Read the rows retracted for vacuous premises.
/// @details Returns the existing collection, whole rows (theorem, method,
/// both auxiliary columns) in retraction order, without permitting external
/// mutation.
/// @return Read-only records, valid for the lifetime of the publisher owner.
const auto& retractions() const { return retractedVacuousTheorems; }
/// @brief Sort published theorem records for postprocessing.
/// @details Uses tuple comparison and the original post-proof sort boundary.
/// @return No value.
void sortPublished() { std::sort(globalTheoremList.begin(), globalTheoremList.end()); }
/// @brief Retain one theorem record for later proof export.
/// @details Appends in the caller-selected order to the existing complete result collection.
/// @param record The theorem record selected by postprocessing.
/// @return No value.
void archive(const std::tuple<std::string, std::string, std::string, std::string>& record) { fullTheoremList.push_back(record); }
/// @brief Select and sort the theorem records for proof-graph export.
/// @details Uses the complete archived list when populated and the published list otherwise, preserving the original selection and tuple sort at the export boundary.
/// @return Read-only view of the selected, sorted records.
const auto& sortedForProofGraph() {
    auto& listForGraph = fullTheoremList.empty() ? globalTheoremList : fullTheoremList;
    std::sort(listForGraph.begin(), listForGraph.end());
    return listForGraph;
}
/// @brief Retain the original compression survivors and graph-support rows.
/// @details Uses the existing predicate: keep proved-not-broadcast rows and merge variants, then retain ordinary rows exactly when they survived compression.
/// @param survivorSet Theorem strings retained by compression.
/// @param mergeVariantRows Graph-support variants excluded from the compression probe.
/// @return No value.
void retainCompressionSurvivors(const std::unordered_set<std::string>& survivorSet, const std::set<std::string>& mergeVariantRows) {
                auto& gtl = globalTheoremList;
                const std::size_t before = gtl.size();
                gtl.erase(std::remove_if(gtl.begin(), gtl.end(),
                    [&](const std::tuple<std::string, std::string, std::string, std::string>& t) {
                        // Tier rows and merge variants never entered the
                        // probe, so absence from the survivor set says
                        // nothing about them — keep (graph support).
                        if (std::get<1>(t) == "proved not broadcast") return false;
                        if (mergeVariantRows.count(std::get<0>(t))) return false;
                        return survivorSet.find(std::get<0>(t)) == survivorSet.end();
                    }), gtl.end());
                if (gtl.size() != before) ++this->globalTheoremNonAppendEpoch_;
}
};
}
