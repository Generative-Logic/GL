/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory_infra/static_stage_vector.hpp"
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
#include "phase13_timing_slot.hpp"
#include "watch_ledger.hpp"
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
class BlockKeyReader;
class CaseProcessor;
class ImplicationSubproofs;
class ProofHistory;
class ScopeLifecycle;
class StatementMemory;
namespace tests { struct GoalProcessorFixture; }
/// @brief Goal Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class GoalProcessor {
friend struct tests::GoalProcessorFixture;
public:
/// @brief Bind inputs for goal processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param inductionMemoryBlocks Borrowed StaticStageVector interface or state; must outlive this component.
/// @param inductionMemoryBlocksMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param updateGlobalMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param updateGlobalSingleChapterMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param updateGlobalSingleChapterPages Borrowed std::vector interface or state; must outlive this component.
/// @param updateGlobalTuples Borrowed StaticStageVector interface or state; must outlive this component.
/// @param blockKeyReader Borrowed BlockKeyReader interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param scopeLifecycle Borrowed ScopeLifecycle interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
GoalProcessor(Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, StaticStageVector<Memory*>& inductionMemoryBlocks, std::mutex& inductionMemoryBlocksMutex, const ProverParameters& parameters, std::mutex& updateGlobalMutex, std::mutex& updateGlobalSingleChapterMutex, std::optional<SealedPageSet>& updateGlobalSingleChapterPages, StaticStageVector<UpdateGlobalTuple>& updateGlobalTuples, BlockKeyReader& blockKeyReader, CaseProcessor& caseProcessor, ImplicationSubproofs& implicationSubproofs, ProofHistory& proofHistory, ScopeLifecycle& scopeLifecycle, StatementMemory& statementMemory);

private:
/// @brief Parse a `contradiction_`-marked scope payload into its
        ///        product — the expression the scope proves.
        ///
        /// @details
        /// A contradiction scope's payload is `contradiction_P` with P a
        /// negated form `!(X[args])` (`prepareNegatedCompoundContradiction`)
        /// or a positive form `(X[args])`, produced by
        /// `preparePositiveCompoundContradiction` and by the step-head
        /// reductio `prepareStepHeadContradiction`
        /// (D-1014); the scope assumes the negation of
        /// P. This parser delegates validation to
        /// `gl::ScopeSyntax::isContradictionScopePayload` and returns the
        /// product P as a zero-copy slice of @p payload, or the empty span
        /// when the payload is not contradiction-marked (wrong prefix, or the
        /// tail starts with neither `!(` nor `(`) — the empty span is a
        /// defined "not this scope kind" verdict, mirroring
        /// `splitSubproofPayload`'s false verdict, not a failure fallback.
        ///
        /// @param payload A scope node's payload (the `decodeSubView` of its
        ///                `stackBack`).
        /// @return The product slice, or the empty span when unmarked.
        /// @invariant Pure; allocates nothing; the result aliases @p payload.
        /// @see prepareNegatedCompoundContradiction,
        ///      preparePositiveCompoundContradiction,
        ///      prepareStepHeadContradiction, dischargeContradictionScopes,
        ///      ScopeSyntax::isContradictionScopePayload.
static StrSpan contradictionScopeProductView(StrSpan payload);

public:
/// @brief Single per-elementary-step sweep that detects an in-scope
        ///        contradiction across the LB's whole `intEncodedStatements`
        ///        set and fires the matching discharge reaction.
        ///
        /// @details
        /// Handles the incubator and vacuous-truth contradiction reactions
        /// (whose fired heads DO enter `intEncodedStatements`, so a post-burst
        /// sweep can see them). It consolidates two of the three reactions
        /// that formerly sat as the per-insertion "Site G" block inside
        /// `addExprToMemoryBlock` (`logical_block/goal_processor.hpp`). Site G fired only at
        /// insertion time on the incoming expression, so it missed a
        /// contradiction when the shallower (ancestor-scope) negation was
        /// added AFTER the deeper positive — neither insertion's ancestor scan
        /// saw the other. This sweep re-checks every statement each step, so
        /// detection is order-independent.
        ///
        /// For the first contradicting statement found — a positive `expr`
        /// at exact `main` whose negation is also proved at `main` —
        /// exactly one of four mutually-exclusive LB roles reacts, the LB
        /// is deactivated, and the sweep returns (fire-once):
        ///   1a. `primedForContradiction` with `contradictionTheoremId != 0`
        ///      (incubator) — record a `contradiction` origin for `!`+cleanOp
        ///      @ "main" (cleanOp is `exprKey` with the `__contradiction__`
        ///      prefix stripped) and broadcast the contradiction theorem via
        ///      `updateGlobalSingleChapter`, then clear the theorem. D-51: the
        ///      record stays local to this LB — no ancestor propagation, no
        ///      `mailOut`.
        ///   1b. `primedForContradiction` with `stepReductioAuxyIndex >= 0`
        ///      (strong-step complement reductio, mutually exclusive with
        ///      `contradictionTheoremId != 0`) — record a `contradiction` origin
        ///      for `head` at `main` (skipping self-loop overwrite when `expr`
        ///      or `negation` directly equals `head` whose derivation origin
        ///      already exists), build `levelsMask` excluding this child's tier,
        ///      settle `stepReductioAuxyIndex` via `updateGlobalTuples`, queue
        ///      `parentMemory` in `inductionMemoryBlocks`, and clear
        ///      `stepReductioAuxyIndex`.
        ///   2. `isPartOfRecursion` at validity "main" (vacuous truth) —
        ///      record a `vacuous truth` origin for the first main goal of
        ///      `toBeProved` (deps: expr, negation, the recursion hypothesis)
        ///      and close that goal directly through `closeRecursionGoal`,
        ///      with every level of the block. The goal is not deposited as a
        ///      statement: the deposit door respells it under the block's
        ///      classes (a zero block's own premise `(=[n,0])` respells n),
        ///      where `dischargeToBeProved`'s exact-key match would miss it
        ///      (D-573).
        ///   3. No role (a NORMAL premise LB) — the pair was derived from
        ///      the premises alone, so the premise set is inconsistent and
        ///      everything at or below this LB is vacuous: set
        ///      `mainContradiction` (read by the post-join emission gates
        ///      via `hasContradictedAncestor`) and stage the subtree for
        ///      the post-join deactivation drain. At the batch root or an
        ///      anchor premise LB this state asserts — the axioms are
        ///      consistent, so it can only mean a broken definition set.
        ///
        /// Wired into `standardProcessing` directly before
        /// `dischargeToBeProved`. `standardProcessing` is driven in both the
        /// pre-burst (`performElemPhase1`) and post-burst
        /// (`performElemPhase3`) phases, and `proveKernel` does not
        /// re-filter the post-burst sweep by `isActive`; the leading
        /// `!isActive` early return makes the second pass over an LB this
        /// sweep already closed a no-op (no double theorem / double head /
        /// double origin row). That early return is contracted control flow
        /// — an inactive LB has no contradiction to discharge — not a banned
        /// defensive fallback (I-19).
        ///
        /// @param memoryBlock The LB under inspection. On a hit it is
        ///        deactivated and one of: `exprOriginMap` +
        ///        `contradictionTheoremId` (incubator); `exprOriginMap` +
        ///        `updateGlobalTuples` / `inductionMemoryBlocks` on
        ///        `parentMemory` (strong-step complement reductio);
        ///        `exprOriginMap` + closed goal (vacuous); or
        ///        `mainContradiction` (normal premise LB) is mutated.
        /// @param coreId Worker core id, forwarded to `updateGlobalSingleChapter`
        ///        and carried by the vacuous/reductio closure's induction tuples.
        /// @invariant Fires at most once per call and is a no-op when
        ///            `!memoryBlock.isActive`. Runs in the serial
        ///            `standardProcessing` phase, so `nameMap.encode` minting
        ///            is safe. Handles four LB roles: incubator
        ///            (`primedForContradiction && contradictionTheoremId != 0`),
        ///            strong-step complement reductio
        ///            (`primedForContradiction && stepReductioAuxyIndex >= 0`),
        ///            vacuous-truth (`isPartOfRecursion`), and the normal-LB
        ///            vacuous-premise branch (no role).
        /// @see `closeRecursionGoal` — the induction closure the vacuous-truth
        ///      branch shares with `dischargeToBeProved`.
        /// @see `burstDeactivates` — the read-only phase-2 mirror that stops a
        ///      doomed LB's hashburst early (incubator / vacuous).
inline void dischargeContradiction(Memory& memoryBlock, int coreId);

public:
/// @brief Discharge `contradiction_`-marked scopes: when a per-step
        ///        delta statement at/below such a scope has its negation known
        ///        at a comparable scope, emit the scope's product at the
        ///        scope's parent and wipe the scope.
        ///
        /// @details
        /// The discharge half of contradiction-based integration
        /// (`prepareNegatedCompoundContradiction` and
        /// `prepareStepHeadContradiction` are the priming halves). The
        /// walk mirrors `dischargeToBeProved`'s delta snapshot: for every new
        /// local statement whose scope chain carries a `contradiction_`
        /// payload node, the statement's negation is probed (known-bit) at
        /// every scope on the statement's chain up to and including `"main"`.
        /// A hit refutes the scope's assumption: the product
        /// (`contradictionScopeProductView` of the marked node's payload,
        /// negated or positive — the negation of the scope's assumption) is
        /// emitted as an internal-mail statement at the marked node's PARENT
        /// with a `contradiction` history row citing the two opposing
        /// expressions, and the scope subtree is queued for the end-of-burst
        /// wipe (`intValidityNamesToFilter` + `pendingWipeScopes` — the
        /// scoped-goal-closure cleanup pair). `pendingWipeScopes` membership
        /// doubles as the once-per-step guard.
        ///
        /// An `_if_` scope whose parent is the contradiction scope or one of
        /// its ancestors counts as seen by the scope, in both arrival orders:
        /// the negation of a statement at the scope may be known there, and a
        /// new statement in such an `_if_` scope refutes the scope
        /// (experiment D-732; an `_if_` scope carries no assumption, D-723).
        /// When the `_if_` scope's parent is the contradiction scope itself,
        /// the new statement holds under the scope's assumption, and its
        /// negation known at the scope or at any ancestor up to and including
        /// `"main"` refutes the scope, cited at the scope where it was found.
        /// When the parent is a strict ancestor of the contradiction scope,
        /// only the negation known at the contradiction scope itself refutes
        /// it: a negation above the scope would contradict the ancestors, not
        /// the scope's assumption (D-1014). In every
        /// branch the `contradiction` row cites the statement at the
        /// contradiction scope first and the opposing statement, at that
        /// scope or an ancestor, second.
        ///
        /// Deliberate scoped relaxation of the main/main contradiction
        /// contract ([I-78](../../docs/agentic_swdd/30_invariants.md#i-78)):
        /// it fires ONLY for scopes carrying the `contradiction_` marker,
        /// never for the LB-level discharge; precedent is the
        /// refuted-disjunct retirement (D-242).
        ///
        /// @param memoryBlock     The LB whose statement delta is scanned.
        /// @param internalMailOut The step's internal-mail channel — the
        ///                        emission rides the standard absorb, which
        ///                        sets the product's `registered` bit.
        /// @invariant Heap-free; probes non-minting; single-threaded (the
        ///            phase-3 seam, like `dischargeToBeProved`).
        /// @see prepareNegatedCompoundContradiction, dischargeToBeProved,
        ///      contradictionScopeProductView.
inline void dischargeContradictionScopes(Memory& memoryBlock,
                                                 ColdMail& internalMailOut);

public:
/// @brief Prove an ordinary implication goal from contradictory visible facts.
        ///
        /// @details
        /// Inspect unresolved positive implication scopes in decoded order. One
        /// opposing fact must belong to the exact goal scope; its partner may
        /// belong to that scope or an ancestor. Record the scoped head with both
        /// actual dependencies and their combined levels. Normal goal discharge
        /// then records the compact implication and schedules its scope cleanup.
        /// The known registry covers both fact arrival orders without consulting
        /// proof-history containers.
        ///
        /// @param memoryBlock Active logical block containing unresolved goals.
        /// @return Nothing; proven heads enter the ordinary local statement delta.
        /// @invariant No main, sibling, descendant-only, OR, or reductio closure.
        /// @invariant Heap-free; copied strings survive NameMap mints.
        /// @see dischargeToBeProved, dischargeContradiction, materializeWatchHits.
inline void dischargeVacuousImplicationScopes(Memory& memoryBlock);

public:

/// @brief The scope of the class that holds both sides of an open equality
///        goal, with the levels of that pair.
///
/// @details
/// A hash batch writes the equality of two names of one class as a spelling
/// its rules read; a join batch stages no other spelling
/// (D-863), so there such a goal is true at the scope of the class although
/// no statement has its text (D-919).
/// `dischargeToBeProved` writes the equality there. The classes registered at the
/// scope of the goal and at its ancestors are read, the root first, so that
/// the shallowest class supplies the source, as for a known fact
/// (`dischargeToBeProved`). A goal that is no positive equality, or whose
/// sides are one name (its registration wrote the witness,
/// D-866), has no such class.
///
/// @param memoryBlock The block (name map and classes, read only).
/// @param goal        The key of the goal: its expression and its scope.
/// @param arena       Scratch arena for the class peeks; rewound per class.
/// @param levels      [out] The levels of the pair, ascending as stored; the
///                    non-derived run {-1} when the pair has none. Room for
///                    64 values.
/// @param levelCount  [out] Their number; 0 when the result is 0.
/// @return The scope of the class, or 0 when no class at the scope of the
///         goal or at an ancestor holds both sides.
/// @invariant Reads only; mints nothing.
/// @see dischargeToBeProved, EquivalenceClassView.
inline NameId classScopeOfEqualityGoal(const Memory& memoryBlock, StatementKey goal,
                                       ScratchArena& arena, int* levels, int32_t& levelCount) const;

/// @brief Whether every premise a reductio left unused is the only premise
///        that names a variable of the refuted conclusion.
///
/// @details
/// A lemma is registered globally only when its proof rests on every premise
/// (D-278): an unused premise makes the lemma weaker than what was proved. A
/// premise that is the only one to name a variable of the conclusion is
/// different: without it the lemma cannot be stated, because its conclusion
/// would hold a variable that no premise introduces. A reductio leaves such a
/// premise unused whenever the assumed conclusion is refuted for every value
/// of that variable (D-914). A variable that a
/// second premise names does not count: the lemma without the unused premise
/// can be stated, and stays the conjecturer's to restate (I-192). The theorem
/// is read as it is written: one layer per premise, level by level, each with
/// the variables it binds; the conclusion is the text after the last premise;
/// a text mentions a variable when the name is one of its arguments. An unused
/// level 0 (the anchor) is accepted, as for the anchor-free reductio of D-278.
///
/// @param theorem        The theorem a reductio block proves: its premise chain
///                       and its conclusion.
/// @param usedLevels     The premise levels the reductio used, ascending.
/// @param usedLevelCount Their number.
/// @param premiseCount   The number of premises of the theorem (the level of
///                       the reductio block).
/// @return True when every unused level above 0 introduces a variable that the
///         conclusion mentions and no other premise does; true also when no
///         level above 0 is unused.
/// @invariant Reads only; heap-free (stack arrays; every span aliases
///            @p theorem).
/// @see dischargeContradiction.
static inline bool unusedPremisesIntroduceConclusionVariables(StrSpan theorem,
    const int* usedLevels, int32_t usedLevelCount, int32_t premiseCount);

inline void dischargeToBeProved(Memory& memoryBlock, int coreId,
                                        ColdMail& internalMailOut);

public:
/// @brief Close one main goal of an induction block: report its induction
///        tuples, erase it and switch the block off
///        (D-573).
///
/// @details
/// The induction closure shared by `dischargeToBeProved` (a new statement at
/// the goal's exact key) and the vacuous-truth branch of
/// `dischargeContradiction` (a contradiction at main). Every auxy of the
/// goal's run, in its stored ascending order, is reported to the induction
/// promotion as `(auxy, levelsMask, coreId)` in `updateGlobalTuples`; the goal
/// is erased from `intToBeProved` and the block deactivated. A step block
/// (key `(in2[rec`) is queued in `inductionMemoryBlocks` for the step-win
/// seam (`ProofBarrier::settleStepWins`).
///
/// @param memoryBlock The induction block (`isPartOfRecursion`).
/// @param goalKey     The goal's packed key: an open goal at `main`.
/// @param levelsMask  The levels the closure used, one bit per level, none
///                    above the block's level.
/// @param coreId      Worker core id carried by the tuples.
/// @return Nothing.
/// @invariant Not in compressor mode; each push runs under its mutex.
/// @see dischargeToBeProved, dischargeContradiction,
///      ScopeLifecycle::settleStepClosure.
inline void closeRecursionGoal(Memory& memoryBlock, int64_t goalKey,
                                       uint64_t levelsMask, int coreId);

private:
/// @brief Does an integration-gate template denote @p goal — verbatim
        ///        or as one of its marker forms?
        ///
        /// @details
        /// `prepareIntegration` keys its `integrationPrepared` /
        /// `integrationPreparedMarker` rows by the
        /// prepared expression and by its MARKER form (each changeable
        /// argument replaced by the literal `marker`; with zero changeable
        /// arguments the marker form is the expression verbatim). The disproof
        /// cleanup cannot re-derive the exact unchangeable-argument set the
        /// original preparation used, but it does not need to: a template
        /// matches the goal iff the (optionally `!`-negated) core names agree,
        /// the arities agree, and every template argument equals the goal's
        /// argument at that slot or the literal `marker`. That covers the
        /// verbatim key and every possible marker variant, and nothing else —
        /// a template of a DIFFERENT expression differs in core, arity, or a
        /// non-`marker` argument.
        ///
        /// @param tmpl The gate template (decoded `templateInterner` text).
        /// @param goal The goal expression (verbatim).
        /// @return `true` iff @p tmpl is the goal or one of its marker forms.
        /// @see drainDisprovedGoals — the sole production consumer.
static inline bool templateMatchesGoalWithMarkers(StrSpan tmpl,
                                                          StrSpan goal);

private:
/// @brief Whether an expression is "proved" — carries no unresolved
        ///        iteration lexeme and no `c<digit>` marker.
        ///
        /// @details
        /// The regex-free twin of the former two `regex_search` existence
        /// tests (`it_\d+_lev_\d+_` and `c\d+`): an expression is proved iff
        /// NEITHER pattern occurs. Uses the `str_ops` existence scanners
        /// `containsItLevPrefixShape` / `containsCDigit`, byte-identical verdicts
        /// to the regex form; the regex machinery survives only as the in-test
        /// oracle (`test_memory.cpp::is_proved_matches_regex_oracle`).
        ///
        /// @param s Expression view to test.
        /// @return `true` iff neither the `it_\d+_lev_\d+_` nor the `c\d+`
        ///         pattern occurs.
        /// @see `str_ops::containsItLevPrefixShape`, `str_ops::containsCDigit`.
inline bool isProved(StrSpan s);

public:
/// @brief End-of-burst drain of the settled-goal inbox — close the
///        MAIN goal a contradiction twin settled: a disproved goal
///        loses its whole integration machinery, a proved goal closes
///        with the ordinary success-path semantics.
///
/// @details
/// The post-join theorem drain deposits the contradiction seed of every
/// emitting primed `__contradiction__` LB onto its parent's
/// `Memory::pendingDisprovedGoals` (the theorem head is `negate(seed)`
/// by I-165). This drain — running single-threaded at the end of the
/// parent's own burst, immediately BEFORE the `pendingWipeScopes`
/// drain so the wipes land in the same burst — probes each seed
/// against the MAIN goals in `intToBeProved`, in both directions.
///
/// PROOF direction (D-279): when
/// `negate(seed)` is a registered MAIN goal, the emitted theorem's
/// head IS that goal — the goal succeeded. The drain erases the goal
/// row and queues the goal-embedding MAIN scope roots (the same three
/// shapes as below) on `pendingWipeScopes` +
/// `intValidityNamesToFilter`, and does nothing else: no origin
/// erase (Rule 16 / I-44 — a proved goal's history stays), no
/// gate/cohort erase, no closed-subproof exception. Emission and twin
/// retirement already happened at the deposit seam. Closing the row
/// lets the I-48 sweeps retire the goal's LB chain even when the
/// level-gated local discharge could never fire (a
/// contradiction-scope proof may legitimately carry a narrow level
/// run).
///
/// DISPROOF direction: when the seed itself is a registered MAIN
/// goal, the verbatim twin fired — the goal is disproved and the
/// cleanup below triggers. A double miss is a defined no-op (a goal
/// already closed):
///
/// 1. the goal row leaves `intToBeProved`;
/// 2. every MAIN-level scope whose payload embeds the goal — the
///    `<goal>_subproof_<bare>` subproof/orint scopes
///    (I-170) — is queued on `pendingWipeScopes` (+ the synchronous
///    `intValidityNamesToFilter` insert, D-73), so the existing
///    radical subtree wipe removes the whole nested machinery.
///    EXCEPTION: a subproof root whose product (the bare compact /
///    OR signature) is a REGISTERED statement at main is skipped
///    whole — that subproof CLOSED before the disproof, its scope was
///    already wiped by the success path, its product is a legitimate
///    proven fact, and its preserved history is what the chapter
///    walker reads;
/// 3. the goal-template gates leave `integrationPrepared` /
///    `integrationPreparedMarker` (MAIN rows matching the goal, its
///    marker forms, or a goal-prefixed template);
/// 4. `exprOriginMap` rows keyed in the wiped subtrees, plus MAIN rows
///    whose key CONTAINS the goal text — excepting the disproof
///    products `negate(goal)` and the anchor-rooted theorem rows —
///    are erased (the maintainer-approved deviation from the
///    wipeSubtree I-44 preserve rule — the disproof's own record
///    lives in the `__contradiction__` LB per D-51);
/// 5. internal-mail origin runs at wiped scopes are erased
///    (`ColdMail::filterOrigins`; the statements are filtered by the
///    subtree wipe itself) so no orphaned history rows outlive their
///    statements;
/// 6. OR cohort bookkeeping (`orDisjunctCount` / `orBookkeeping`)
///    whose cohort parent validity lies in a wiped subtree is erased —
///    a dead parent scope means the cohort can never act again.
///
/// Known limitation (flagged, not silent): the seed is matched
/// verbatim in both directions; a MAIN goal rewritten by equivalence
/// classes between spawn and settlement would miss the
/// `intToBeProved` probe. Incubator batches run with classes skipped,
/// so the contradiction pipeline never hits this; see the chapter
/// Weaknesses entry.
///
/// @param memoryBlock The LB whose inbox is drained (its containers
///                    are resident — the drain runs inside the LB's
///                    own burst).
/// @invariant Deterministic: seeds process in byte-lex order; every
///            erase predicate is a pure function of container content.
/// @see Memory::pendingDisprovedGoals, Memory::wipeSubtree,
///      splitSubproofPayload, templateMatchesGoalWithMarkers.
void drainDisprovedGoals(Memory& memoryBlock);
private:

Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
StaticStageVector<Memory*>& inductionMemoryBlocks;
std::mutex& inductionMemoryBlocksMutex;
const ProverParameters& parameters;
std::mutex& updateGlobalMutex;
std::mutex& updateGlobalSingleChapterMutex;
std::optional<SealedPageSet>& updateGlobalSingleChapterPages;
StaticStageVector<UpdateGlobalTuple>& updateGlobalTuples;
BlockKeyReader& blockKeyReader;
CaseProcessor& caseProcessor;
ImplicationSubproofs& implicationSubproofs;
ProofHistory& proofHistory;
ScopeLifecycle& scopeLifecycle;
StatementMemory& statementMemory;
};
}
#include "../logical_block/block_key_reader.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/implication_subproofs.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/scope_lifecycle.hpp"
#include "../logical_block/statement_memory.hpp"
namespace gl {

/// @brief Parse a `contradiction_`-marked scope payload into its
        ///        product — the expression the scope proves.
        ///
        /// @details
        /// A contradiction scope's payload is `contradiction_P` with P a
        /// negated form `!(X[args])` (`prepareNegatedCompoundContradiction`)
        /// or a positive form `(X[args])`, produced by
        /// `preparePositiveCompoundContradiction` and by the step-head
        /// reductio `prepareStepHeadContradiction`
        /// (D-1014); the scope assumes the negation of
        /// P. This parser delegates validation to
        /// `gl::ScopeSyntax::isContradictionScopePayload` and returns the
        /// product P as a zero-copy slice of @p payload, or the empty span
        /// when the payload is not contradiction-marked (wrong prefix, or the
        /// tail starts with neither `!(` nor `(`) — the empty span is a
        /// defined "not this scope kind" verdict, mirroring
        /// `splitSubproofPayload`'s false verdict, not a failure fallback.
        ///
        /// @param payload A scope node's payload (the `decodeSubView` of its
        ///                `stackBack`).
        /// @return The product slice, or the empty span when unmarked.
        /// @invariant Pure; allocates nothing; the result aliases @p payload.
        /// @see prepareNegatedCompoundContradiction,
        ///      preparePositiveCompoundContradiction,
        ///      prepareStepHeadContradiction, dischargeContradictionScopes,
        ///      ScopeSyntax::isContradictionScopePayload.
inline StrSpan GoalProcessor::contradictionScopeProductView(StrSpan payload) {
            if (!gl::ScopeSyntax::isContradictionScopePayload(payload)) return StrSpan();
            const int32_t pfxLen =
                static_cast<int32_t>(sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1);
            return StrSpan(payload.ptr + pfxLen, payload.len - pfxLen);
        }

/// @brief Single per-elementary-step sweep that detects an in-scope
        ///        contradiction across the LB's whole `intEncodedStatements`
        ///        set and fires the matching discharge reaction.
        ///
        /// @details
        /// Handles the incubator and vacuous-truth contradiction reactions
        /// (whose fired heads DO enter `intEncodedStatements`, so a post-burst
        /// sweep can see them). It consolidates two of the three reactions
        /// that formerly sat as the per-insertion "Site G" block inside
        /// `addExprToMemoryBlock` (`logical_block/goal_processor.hpp`). Site G fired only at
        /// insertion time on the incoming expression, so it missed a
        /// contradiction when the shallower (ancestor-scope) negation was
        /// added AFTER the deeper positive — neither insertion's ancestor scan
        /// saw the other. This sweep re-checks every statement each step, so
        /// detection is order-independent.
        ///
        /// For the first contradicting statement found — a positive `expr`
        /// at exact `main` whose negation is also proved at `main` —
        /// exactly one of four mutually-exclusive LB roles reacts, the LB
        /// is deactivated, and the sweep returns (fire-once):
        ///   1a. `primedForContradiction` with `contradictionTheoremId != 0`
        ///      (incubator) — record a `contradiction` origin for `!`+cleanOp
        ///      @ "main" (cleanOp is `exprKey` with the `__contradiction__`
        ///      prefix stripped) and broadcast the contradiction theorem via
        ///      `updateGlobalSingleChapter`, then clear the theorem. D-51: the
        ///      record stays local to this LB — no ancestor propagation, no
        ///      `mailOut`.
        ///   1b. `primedForContradiction` with `stepReductioAuxyIndex >= 0`
        ///      (strong-step complement reductio, mutually exclusive with
        ///      `contradictionTheoremId != 0`) — record a `contradiction` origin
        ///      for `head` at `main` (skipping self-loop overwrite when `expr`
        ///      or `negation` directly equals `head` whose derivation origin
        ///      already exists), build `levelsMask` excluding this child's tier,
        ///      settle `stepReductioAuxyIndex` via `updateGlobalTuples`, queue
        ///      `parentMemory` in `inductionMemoryBlocks`, and clear
        ///      `stepReductioAuxyIndex`.
        ///   2. `isPartOfRecursion` at validity "main" (vacuous truth) —
        ///      record a `vacuous truth` origin for the first main goal of
        ///      `toBeProved` (deps: expr, negation, the recursion hypothesis)
        ///      and close that goal directly through `closeRecursionGoal`,
        ///      with every level of the block. The goal is not deposited as a
        ///      statement: the deposit door respells it under the block's
        ///      classes (a zero block's own premise `(=[n,0])` respells n),
        ///      where `dischargeToBeProved`'s exact-key match would miss it
        ///      (D-573).
        ///   3. No role (a NORMAL premise LB) — the pair was derived from
        ///      the premises alone, so the premise set is inconsistent and
        ///      everything at or below this LB is vacuous: set
        ///      `mainContradiction` (read by the post-join emission gates
        ///      via `hasContradictedAncestor`) and stage the subtree for
        ///      the post-join deactivation drain. At the batch root or an
        ///      anchor premise LB this state asserts — the axioms are
        ///      consistent, so it can only mean a broken definition set.
        ///
        /// Wired into `standardProcessing` directly before
        /// `dischargeToBeProved`. `standardProcessing` is driven in both the
        /// pre-burst (`performElemPhase1`) and post-burst
        /// (`performElemPhase3`) phases, and `proveKernel` does not
        /// re-filter the post-burst sweep by `isActive`; the leading
        /// `!isActive` early return makes the second pass over an LB this
        /// sweep already closed a no-op (no double theorem / double head /
        /// double origin row). That early return is contracted control flow
        /// — an inactive LB has no contradiction to discharge — not a banned
        /// defensive fallback (I-19).
        ///
        /// @param memoryBlock The LB under inspection. On a hit it is
        ///        deactivated and one of: `exprOriginMap` +
        ///        `contradictionTheoremId` (incubator); `exprOriginMap` +
        ///        `updateGlobalTuples` / `inductionMemoryBlocks` on
        ///        `parentMemory` (strong-step complement reductio);
        ///        `exprOriginMap` + closed goal (vacuous); or
        ///        `mainContradiction` (normal premise LB) is mutated.
        /// @param coreId Worker core id, forwarded to `updateGlobalSingleChapter`
        ///        and carried by the vacuous/reductio closure's induction tuples.
        /// @invariant Fires at most once per call and is a no-op when
        ///            `!memoryBlock.isActive`. Runs in the serial
        ///            `standardProcessing` phase, so `nameMap.encode` minting
        ///            is safe. Handles four LB roles: incubator
        ///            (`primedForContradiction && contradictionTheoremId != 0`),
        ///            strong-step complement reductio
        ///            (`primedForContradiction && stepReductioAuxyIndex >= 0`),
        ///            vacuous-truth (`isPartOfRecursion`), and the normal-LB
        ///            vacuous-premise branch (no role).
        /// @see `closeRecursionGoal` — the induction closure the vacuous-truth
        ///      branch shares with `dischargeToBeProved`.
        /// @see `burstDeactivates` — the read-only phase-2 mirror that stops a
        ///      doomed LB's hashburst early (incubator / vacuous).
inline void GoalProcessor::dischargeContradiction(Memory& memoryBlock, int coreId) {
            // Idempotency across the phase-1 / phase-3 double-run: phase 3 is
            // not re-filtered by isActive, so an LB this sweep closed in
            // phase 1 is re-entered in phase 3. An inactive LB has nothing to
            // discharge.
            if (!memoryBlock.isActive) return;

            const int maxOrig = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr
                : parameters.max_origin_per_expr;

            // Whole-set sweep, insertion-ordered (deterministic in the serial
            // phase). Fire on the first contradiction, react, deactivate,
            // return: one reaction per call. No reaction deposits a statement
            // (the vacuous-truth reaction closes its goal directly, D-573), so
            // the registry this index loop walks does not grow under it.
            //
            // Fast paths preserve the exact earliest insertion-order pair on
            // hit: O(1) exit when neither `intEncodedStatements` nor
            // `intKnownStatements` changed since the last clean sweep, and an
            // O(delta) pre-check over `[mainContraScanned .. n - 1]` when no
            // erasure occurred and every new known key matches a newly appended
            // row; any delta hit falls through to the full `0 .. n - 1` sweep.
            const int32_t n = memoryBlock.intEncodedStatements.size();
            const uint32_t eEpoch = memoryBlock.intEncodedStatements.eraseEpoch();
            const uint32_t kEpoch = memoryBlock.intKnownStatements.inner().insertEpoch();
            const int32_t knownN = memoryBlock.intKnownStatements.count();
            const uint64_t knownErase = memoryBlock.intKnownStatements.inner().eraseEpoch();
            Memory::DischargeSweepCache& cache = memoryBlock.dischargeSweepCache;
            if (memoryBlock.mainContraScanned == n
                && memoryBlock.mainContraEraseEpoch == eEpoch
                && memoryBlock.mainContraKnownEpoch == kEpoch) {
                return;
            }
            const unsigned slot = (coreId >= 0)
                ? static_cast<unsigned>(coreId)
                : scratchArenas().slotCount() - 1;
            ScratchArena& sArena = scratchArenas().forSlot(slot);
            if (memoryBlock.mainContraScanned >= 0
                && cache.mainContraKnownCount >= 0
                && cache.mainContraKnownEraseEpoch == knownErase
                && cache.mainContraKnownCount <= knownN) {
                bool deltaHit = false;
                for (int32_t id = cache.mainContraKnownCount + 1; id <= knownN; ++id) {
                    const StatementKey sk = memoryBlock.intKnownStatements.decodeKey(id);
                    if (sk.validity != NameMap::MAIN_ID) continue;
                    ScratchScope probeScope(sArena);
                    const StrSpan exprView = memoryBlock.nameMap.decodeView(sk.orig);
                    const StrSpan negSpan =
                        gl::DefinitionExpansion::negateScratch(sArena, exprView);
                    const NameId negOrigId = memoryBlock.nameMap.lookup(negSpan);
                    if (negOrigId != 0
                        && memoryBlock.intKnownStatements.find(
                               StatementKey{ negOrigId, NameMap::MAIN_ID }) != nullptr) {
                        deltaHit = true;
                        break;
                    }
                }
                if (!deltaHit
                    && memoryBlock.mainContraEraseEpoch == eEpoch
                    && memoryBlock.mainContraScanned <= n) {
                    for (int32_t si = memoryBlock.mainContraScanned; si < n; ++si) {
                        const IntEncodedExpr& ie = memoryBlock.intEncodedStatements[si];
                        if (ie.validityId != NameMap::MAIN_ID) continue;
                        ScratchScope probeScope(sArena);
                        const StrSpan exprView = memoryBlock.nameMap.decodeView(ie.originalId);
                        const StrSpan negSpan =
                            gl::DefinitionExpansion::negateScratch(sArena, exprView);
                        const NameId negOrigId = memoryBlock.nameMap.lookup(negSpan);
                        if (negOrigId != 0
                            && memoryBlock.intKnownStatements.find(
                                   StatementKey{ negOrigId, NameMap::MAIN_ID }) != nullptr) {
                            deltaHit = true;
                            break;
                        }
                    }
                } else if (!deltaHit
                           && memoryBlock.mainContraEraseEpoch != eEpoch
                           && knownN == cache.mainContraKnownCount
                           && n > memoryBlock.mainContraScanned) {
                    // Synthetic erase + direct encoded-list push without touching intKnownStatements.
                    deltaHit = true;
                }
                if (!deltaHit) {
                    memoryBlock.mainContraScanned = n;
                    memoryBlock.mainContraEraseEpoch = eEpoch;
                    memoryBlock.mainContraKnownEpoch = kEpoch;
                    cache.mainContraKnownCount = knownN;
                    cache.mainContraKnownEraseEpoch = knownErase;
                    return;
                }
            }
            for (int32_t si = 0; si < n; ++si) {
                const IntEncodedExpr& ie = memoryBlock.intEncodedStatements[si];

                // D-222: a full LB contradiction
                // requires BOTH sides at the shallowest scope, `main`. A
                // branch-local copy is conditional and cannot discharge the
                // LB; if the same expression also exists at `main`, its own
                // main row is encountered separately by this sweep.
                if (ie.validityId != NameMap::MAIN_ID) continue;

                // Per-iteration string window on the string-scratch tier. Every
                // decoded / fresh name below rides sArena and dies at this
                // scope's close, so the sweep visits every statement without
                // unbounded arena growth (the heap version freed each iteration
                // via RAII; here both the no-contradiction `continue` and every
                // discharge `return` rewind iterScope). LOAD-BEARING.
                ScratchScope iterScope(sArena);

                const StrSpan exprView = memoryBlock.nameMap.decodeView(ie.originalId);
                const StrSpan probeNeg =
                    gl::DefinitionExpansion::negateScratch(sArena, exprView);
                const NameId negOrigId = memoryBlock.nameMap.lookup(probeNeg);
                if (negOrigId == 0) continue;
                const StatementFlags* mainNegation =
                    memoryBlock.intKnownStatements.find(
                        StatementKey{ negOrigId, NameMap::MAIN_ID });
                if (mainNegation == nullptr) continue;

                // Copies onto the string tier, not decodeView spans: anything
                // below may mint NameMap and reallocate its id-to-name store
                // (I-3); a raw span would dangle. sArena is disjoint from
                // NameMap, so copies survive the mint.
                const ScratchString expr =
                    ScratchString::copyFrom(sArena, exprView.ptr, exprView.len);
                const StrSpan validityView = memoryBlock.nameMap.decodeView(ie.validityId);
                const ScratchString validityName =
                    ScratchString::copyFrom(sArena, validityView.ptr, validityView.len);
                // negation rides sArena (negateScratch over ScratchString `expr`,
                // NOT the NameMap), so the bare span survives every NameMap mint
                // below; nothing rewinds sArena between here and its last use
                // (the vacuous branch's dcRowScope marks ABOVE it). LOAD-BEARING.
                const StrSpan negation =
                    gl::DefinitionExpansion::negateScratch(sArena, StrSpan(expr));

                // ---- Incubator contradiction & strong-step complement reductio ----
                if (memoryBlock.primedForContradiction) {
                    const NameId theoremId = memoryBlock.contradictionTheoremId;
                    const int stepAuxy = memoryBlock.stepReductioAuxyIndex;
                    assert(!(theoremId != 0 && stepAuxy >= 0)
                        && "dischargeContradiction: primed block holds both theoremId and stepReductioAuxyIndex");
                    memoryBlock.contradictionTheoremId = 0;
                    memoryBlock.stepReductioAuxyIndex = -1;
                    memoryBlock.isActive = false;

                    // Extract `cleanOp` from `exprKey` ("__contradiction__<seed>")
                    // and `negCleanOp = gl::DefinitionExpansion::negate(cleanOp)`.
                    // Both decode / slice helper spans safely (no NameMap mints before read).
                    const auto recordContradictionOriginForClean = [&](bool suppressSelfLoop) {
                        const StrSpan prefix("__contradiction__", 17);
                        const StrSpan mbKey = memoryBlock.exprKeyView();
                        StrSpan cleanOp(mbKey.ptr, 0);
                        if (mbKey.len >= prefix.len
                            && equalSpans(StrSpan(mbKey.ptr, prefix.len), prefix)) {
                            cleanOp = StrSpan(mbKey.ptr + prefix.len,
                                              mbKey.len - prefix.len);
                        }
                        assert(!cleanOp.empty()
                            && "dischargeContradiction: primed LB exprKey must carry __contradiction__ seed");
                        const StrSpan negCleanOp = gl::DefinitionExpansion::negateScratch(sArena, cleanOp);
                        const StrSpan cMain("main", 4);
                        if (suppressSelfLoop
                            && (equalSpans(StrSpan(expr), negCleanOp)
                                || equalSpans(negation, negCleanOp))) {
                            // `head` itself was derived at `main` and collided with
                            // the seed `!head`: do NOT overwrite/cycle its origin;
                            // verify its derivation origin is already present.
                            int64_t existingPk = 0;
                            assert(lookupOriginKey(memoryBlock.originInterner, negCleanOp, cMain, existingPk)
                                && memoryBlock.exprOriginMap.lookup(existingPk) != 0
                                && "dischargeContradiction: direct step-reductio collision missing derivation origin");
                            return;
                        }
                        const OriginDep cDeps[3] = {
                            { StrSpan(expr), StrSpan(validityName) },
                            { StrSpan(negation), StrSpan(validityName) },
                            { cleanOp, cMain } };
                        addOriginEncoded(memoryBlock.exprOriginMap,
                            memoryBlock.originInterner, negCleanOp,
                            cMain, OriginTag::contradiction, cDeps, 3,
                            maxOrig);
                    };

                    if (theoremId != 0) {
                        // The conjecture is settled by this fire — retire the
                        // polarity sibling (staged, drained post-join; I-28).
                        scopeLifecycle.stageContradictionSiblingTwin(memoryBlock, sArena);
                        const StrSpan theorem =
                            memoryBlock.nameMap.decodeView(theoremId);
                        if (parameters.trackHistory) {
                            recordContradictionOriginForClean(/*suppressSelfLoop=*/false);
                        }
                        bool twinAllLevels = false;
                        {
                            const int32_t posId =
                                memoryBlock.intStatementLevelsMap.lookup(
                                    packStatementKey(ie.originalId,
                                                     NameMap::MAIN_ID));
                            const int32_t negId =
                                memoryBlock.intStatementLevelsMap.lookup(
                                    packStatementKey(negOrigId,
                                                     NameMap::MAIN_ID));
                            assert(posId != 0
                                && memoryBlock.intStatementLevelsMap.runLen(posId) > 0
                                && "dischargeContradiction: colliding statement "
                                   "without a non-empty level row");
                            assert(negId != 0
                                && memoryBlock.intStatementLevelsMap.runLen(negId) > 0
                                && "dischargeContradiction: collision partner "
                                   "without a non-empty level row");
                            int lvRun[256];
                            int32_t lvN = 0;
                            int run[256];
                            const int32_t nPos = coldIntRunNonNegAt(
                                memoryBlock.intStatementLevelsMap, posId,
                                run, 256);
                            for (int32_t j = 0; j < nPos; ++j)
                                if (run[j] != memoryBlock.level)
                                    lvN = insertLevelSorted(lvRun, lvN,
                                                            run[j], 256);
                            const int32_t nNeg = coldIntRunNonNegAt(
                                memoryBlock.intStatementLevelsMap, negId,
                                run, 256);
                            for (int32_t j = 0; j < nNeg; ++j)
                                if (run[j] != memoryBlock.level)
                                    lvN = insertLevelSorted(lvRun, lvN,
                                                            run[j], 256);
                            assert(lvN <= memoryBlock.level
                                && "dischargeContradiction: collision level "
                                   "union wider than the twin's premise chain");
                            const bool has0 = lvN > 0 && lvRun[0] == 0;
                            twinAllLevels = (lvN == memoryBlock.level)
                                || (lvN == memoryBlock.level - 1 && !has0);
                            if (!twinAllLevels)
                                twinAllLevels = unusedPremisesIntroduceConclusionVariables(
                                    theorem, lvRun, lvN, memoryBlock.level);
                            if (parameters.incubator_mode) twinAllLevels = true;
                        }
                        {
                            std::lock_guard<std::mutex> lock(this->updateGlobalSingleChapterMutex);
                            assert(this->updateGlobalSingleChapterPages
                                && "dischargeContradiction: updateGlobalSingleChapterPages not emplaced by proveKernel");
                            SealedPageSet& ps = *this->updateGlobalSingleChapterPages;
                            ps.appendRecord(UpdateGlobalSingleChapterRec{
                                SealedString::copyFrom(ps, theorem.ptr,
                                    theorem.len),
                                coreId, &memoryBlock, twinAllLevels });
                        }
                    } else if (stepAuxy >= 0) {
                        assert(memoryBlock.parentMemory != nullptr
                            && memoryBlock.parentMemory->strongStepBlock
                            && memoryBlock.parentMemory->isPartOfRecursion
                            && "dischargeContradiction: step reductio child must sit under a strong step block");
                        assert(!parameters.compressor_mode
                            && "dischargeContradiction: no step reductio closure in compressor mode");
                        if (parameters.trackHistory) {
                            recordContradictionOriginForClean(/*suppressSelfLoop=*/true);
                        }
                        uint64_t levelsMask = 0;
                        {
                            const int32_t posId =
                                memoryBlock.intStatementLevelsMap.lookup(
                                    packStatementKey(ie.originalId, NameMap::MAIN_ID));
                            const int32_t negId =
                                memoryBlock.intStatementLevelsMap.lookup(
                                    packStatementKey(negOrigId, NameMap::MAIN_ID));
                            assert(posId != 0
                                && memoryBlock.intStatementLevelsMap.runLen(posId) > 0
                                && "dischargeContradiction: step reductio colliding statement without levels");
                            assert(negId != 0
                                && memoryBlock.intStatementLevelsMap.runLen(negId) > 0
                                && "dischargeContradiction: step reductio collision partner without levels");
                            assert(memoryBlock.level >= 1 && memoryBlock.level <= 63
                                && "dischargeContradiction: step reductio level out of uint64_t bitmask range");
                            int run[256];
                            const auto accumMask = [&](int32_t rowId) {
                                const int32_t n = coldIntRunNonNegAt(
                                    memoryBlock.intStatementLevelsMap, rowId, run, 256);
                                for (int32_t j = 0; j < n; ++j) {
                                    assert(run[j] <= memoryBlock.level
                                        && "dischargeContradiction: step reductio level exceeds child LB level");
                                    if (run[j] >= 0 && run[j] < memoryBlock.level) {
                                        levelsMask |= (uint64_t(1) << run[j]);
                                    }
                                }
                            };
                            accumMask(posId);
                            accumMask(negId);
                        }
                        {
                            std::lock_guard<std::mutex> lock(this->updateGlobalMutex);
                            this->updateGlobalTuples.push_back(
                                UpdateGlobalTuple(stepAuxy, levelsMask, coreId));
                        }
                        {
                            std::lock_guard<std::mutex> lock(this->inductionMemoryBlocksMutex);
                            this->inductionMemoryBlocks.push_back(memoryBlock.parentMemory);
                        }
                    } else {
                        // A retired/cleared primed LB still stages its sibling twin if any.
                        scopeLifecycle.stageContradictionSiblingTwin(memoryBlock, sArena);
                    }
                    return;
                }

                // ---- Vacuous truth in induction steps ----
                // Confined to contradicting pairs at validity "main": a
                // hypo-scope contradiction must not justify a main-scope
                // conclusion. There is deliberately no mb.level gate — for
                // theorems whose premise is itself impossible
                // (chapter101-style lemmas) the contradiction is necessarily
                // rooted in the theorem's outer premise, not the recursion
                // step's hypothesis, and an mb.level gate would reject those
                // legitimate vacuous-truth cases. Soundness rests on axiom
                // consistency.
                if (memoryBlock.isPartOfRecursion
                    && equalSpans(StrSpan(validityName), StrSpan("main", 4))) {
                    // The LB's concrete recursion hypothesis is the 3rd
                    // ingredient so the verifier's chapter-local trace can
                    // reach it (derivation chains use this form, not exprKey).
                    // copyFrom onto sArena: the history line below cites it in
                    // its deps; the copy covers BOTH source branches uniformly.
                    const StrSpan rpView = memoryBlock.recursionHypothesisId != 0
                        ? memoryBlock.nameMap.decodeView(memoryBlock.recursionHypothesisId)
                        : memoryBlock.exprKeyView();
                    const ScratchString recursionPremise =
                        ScratchString::copyFrom(sArena, rpView.ptr, rpView.len);

                    // Decoded-lex key INDEX over intToBeProved — the former
                    // decodeToBeProvedSorted heap snapshot. Reproduces its
                    // (original, validityName) lex order byte-for-byte
                    // (compareSpans == std::string::compare, decoded pairs unique
                    // -> tie-free), so the FIRST main-scope row here is the same
                    // goal the former walk picked. The key snapshot (tbpKeys)
                    // isolates the walk from consumer inserts/erases; the sort is
                    // mint-free; only the ONE consumed row's original is copied.
                    const unsigned dcSlot = (gl::WorkerContext::coreId() >= 0)
                        ? static_cast<unsigned>(gl::WorkerContext::coreId())
                        : genScratchArenas().slotCount() - 1;
                    ScratchArena& dcG = genScratchArenas().forSlot(dcSlot);
                    ScratchArena& dcS = scratchArenas().forSlot(dcSlot);
                    DirtyState dcKeyDirty = DirtyState::Clean;
                    PagedVector<int64_t> tbpKeys(&dcG, &dcKeyDirty);
                    const int32_t tbpN = memoryBlock.intToBeProved.count();
                    for (int32_t id = 1; id <= tbpN; ++id)
                        tbpKeys.push_back(memoryBlock.intToBeProved.keyAt(id));
                    ScratchScope dcIdxScope(dcG);
                    int32_t* tbpOrder = tbpN
                        ? reinterpret_cast<int32_t*>(dcG.resolve(dcG.alloc(
                              tbpN * static_cast<int32_t>(sizeof(int32_t)),
                              static_cast<int32_t>(alignof(int32_t)))))
                        : nullptr;
                    for (int32_t i = 0; i < tbpN; ++i) tbpOrder[i] = i;
                    std::sort(tbpOrder, tbpOrder + tbpN, [&](int32_t a, int32_t b) {
                        const NameId oa = Codec<StatementKey>::decode(tbpKeys[a]).orig;
                        const NameId ob = Codec<StatementKey>::decode(tbpKeys[b]).orig;
                        const int c = compareSpans(memoryBlock.nameMap.decodeView(oa),
                                                   memoryBlock.nameMap.decodeView(ob));
                        if (c != 0) return c < 0;
                        const NameId va = Codec<StatementKey>::decode(tbpKeys[a]).validity;
                        const NameId vb = Codec<StatementKey>::decode(tbpKeys[b]).validity;
                        return compareSpans(memoryBlock.nameMap.decodeView(va),
                                            memoryBlock.nameMap.decodeView(vb)) < 0;
                    });
                    for (int32_t oi = 0; oi < tbpN; ++oi) {
                        const int64_t rowKey = tbpKeys[tbpOrder[oi]];
                        if (Codec<StatementKey>::decode(rowKey).validity
                            == NameMap::MAIN_ID) {
                            // Copy the consumed row's original onto the string tier
                            // for its history line.
                            const NameId rowOrigId =
                                Codec<StatementKey>::decode(rowKey).orig;
                            ScratchScope dcRowScope(dcS);
                            const StrSpan rowOrigView =
                                memoryBlock.nameMap.decodeView(rowOrigId);
                            const ScratchString rowOrig = ScratchString::copyFrom(
                                dcS, rowOrigView.ptr, rowOrigView.len);
                            if (parameters.trackHistory) {
                                // The vacuous-truth RECORD antecedents are all
                                // in-hand spans (expr / negation / recursionPremise
                                // on sArena; rowOrig on dcS; "main" a literal); the
                                // door mints originInterner, never these arenas, so
                                // no span dangles across the mint (I-3).
                                const StrSpan vtMain("main", 4);
                                const OriginDep vtDeps[3] = {
                                    { StrSpan(expr), StrSpan(validityName) },
                                    { StrSpan(negation), StrSpan(validityName) },
                                    { StrSpan(recursionPremise), vtMain } };
                                addOriginEncoded(memoryBlock.exprOriginMap,
                                    memoryBlock.originInterner,
                                    StrSpan(rowOrig), vtMain,
                                    OriginTag::vacuousTruth, vtDeps, 3, maxOrig);
                            }
                            // The contradiction proves the goal at every level
                            // of the block. The branch closes it itself: a
                            // deposited head would be respelled under the
                            // block's classes, and the exact-key discharge
                            // would not find it (D-573).
                            assert(memoryBlock.level >= 0 && memoryBlock.level < 64
                                && "an induction block deeper than the level mask");
                            uint64_t levelsMask = 0;
                            for (int l = 0; l <= memoryBlock.level; ++l)
                                levelsMask |= uint64_t(1) << l;
                            if (!parameters.compressor_mode)
                                closeRecursionGoal(memoryBlock, rowKey, levelsMask, coreId);
                            break;
                        }
                    }
                    memoryBlock.isActive = false;
                    return;
                }
                // ---- Normal LB: the premise set itself is contradictory ----
                // No special role applies, so the E / !E pair at exact
                // `main` was derived from the LB's premises alone — the
                // premise set is inconsistent and every theorem provable at
                // or below this LB is vacuous (ex falso). Flag the LB for
                // the post-join emission gates (`hasContradictedAncestor`
                // at drainUpdateGlobalSingleChapter / the induction promotion),
                // deactivate it, and stage its subtree for the post-join
                // deactivation drain. A contradiction at the batch root or
                // an anchor premise LB would mean the definition set itself
                // is inconsistent — a configuration bug, never a defined
                // state.
                {
                    const StrSpan mbKey = memoryBlock.exprKeyView();
                    assert(mbKey.len != 0
                        && "definition-set inconsistency: contradiction at the batch root");
                    assert(!startsWithSpan(mbKey, "(Anchor", 7)
                        && "definition-set inconsistency: contradiction at an anchor premise LB");
                    memoryBlock.mainContradiction = true;
                    memoryBlock.isActive = false;
                    scopeLifecycle.stageSubtreeDeactivation(&memoryBlock);
                    return;
                }
            }
            memoryBlock.mainContraScanned = n;
            memoryBlock.mainContraEraseEpoch = eEpoch;
            memoryBlock.mainContraKnownEpoch = kEpoch;
            cache.mainContraKnownCount = knownN;
            cache.mainContraKnownEraseEpoch = knownErase;
        }

/// @brief Discharge `contradiction_`-marked scopes: when a per-step
        ///        delta statement at/below such a scope has its negation known
        ///        at a comparable scope, emit the scope's product at the
        ///        scope's parent and wipe the scope.
        ///
        /// @details
        /// The discharge half of contradiction-based integration
        /// (`prepareNegatedCompoundContradiction` and
        /// `prepareStepHeadContradiction` are the priming halves). The
        /// walk mirrors `dischargeToBeProved`'s delta snapshot: for every new
        /// local statement whose scope chain carries a `contradiction_`
        /// payload node, the statement's negation is probed (known-bit) at
        /// every scope on the statement's chain up to and including `"main"`.
        /// A hit refutes the scope's assumption: the product
        /// (`contradictionScopeProductView` of the marked node's payload,
        /// negated or positive — the negation of the scope's assumption) is
        /// emitted as an internal-mail statement at the marked node's PARENT
        /// with a `contradiction` history row citing the two opposing
        /// expressions, and the scope subtree is queued for the end-of-burst
        /// wipe (`intValidityNamesToFilter` + `pendingWipeScopes` — the
        /// scoped-goal-closure cleanup pair). `pendingWipeScopes` membership
        /// doubles as the once-per-step guard.
        ///
        /// An `_if_` scope whose parent is the contradiction scope or one of
        /// its ancestors counts as seen by the scope, in both arrival orders:
        /// the negation of a statement at the scope may be known there, and a
        /// new statement in such an `_if_` scope refutes the scope
        /// (experiment D-732; an `_if_` scope carries no assumption, D-723).
        /// When the `_if_` scope's parent is the contradiction scope itself,
        /// the new statement holds under the scope's assumption, and its
        /// negation known at the scope or at any ancestor up to and including
        /// `"main"` refutes the scope, cited at the scope where it was found.
        /// When the parent is a strict ancestor of the contradiction scope,
        /// only the negation known at the contradiction scope itself refutes
        /// it: a negation above the scope would contradict the ancestors, not
        /// the scope's assumption (D-1014). In every
        /// branch the `contradiction` row cites the statement at the
        /// contradiction scope first and the opposing statement, at that
        /// scope or an ancestor, second.
        ///
        /// Deliberate scoped relaxation of the main/main contradiction
        /// contract ([I-78](../../docs/agentic_swdd/30_invariants.md#i-78)):
        /// it fires ONLY for scopes carrying the `contradiction_` marker,
        /// never for the LB-level discharge; precedent is the
        /// refuted-disjunct retirement (D-242).
        ///
        /// @param memoryBlock     The LB whose statement delta is scanned.
        /// @param internalMailOut The step's internal-mail channel — the
        ///                        emission rides the standard absorb, which
        ///                        sets the product's `registered` bit.
        /// @invariant Heap-free; probes non-minting; single-threaded (the
        ///            phase-3 seam, like `dischargeToBeProved`).
        /// @see prepareNegatedCompoundContradiction, dischargeToBeProved,
        ///      contradictionScopeProductView.
inline void GoalProcessor::dischargeContradictionScopes(Memory& memoryBlock,
                                                 ColdMail& internalMailOut) {
            if (memoryBlock.intLocalEncodedStatementsDelta.empty()) return;
            const unsigned dcsGenSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& gArena = genScratchArenas().forSlot(dcsGenSlot);
            ScratchScope gScope(gArena);
            DirtyState snapDirty = DirtyState::Clean;
            PagedVector<IntEncodedExpr> deltaSnapshot(&gArena, &snapDirty);
            const bool hasContraScopes = !memoryBlock.lbMemory.contradictionScopes.empty();
            for (int32_t di = 0;
                 di < memoryBlock.intLocalEncodedStatementsDelta.size();
                 ++di) {
                const IntEncodedExpr& ie = memoryBlock.intLocalEncodedStatementsDelta[di];
                if (memoryBlock.phase3IgnoresScope(ie.validityId)) continue;
                if (ie.validityId == NameMap::MAIN_ID) continue;
                if (gl::ScopeSyntax::isIfScope(memoryBlock.nameMap, ie.validityId)) {
                    if (!hasContraScopes) continue;
                } else {
                    const StrSpan ownPl = memoryBlock.nameMap.decodeSubView(
                        memoryBlock.nameMap.stackBack(ie.validityId));
                    if (contradictionScopeProductView(ownPl).empty()) continue;
                    if (memoryBlock.pendingWipeScopes.contains(ie.validityId)) continue;
                }
                deltaSnapshot.push_back(ie);
            }
            if (deltaSnapshot.empty()) return;

            const unsigned dcsStrSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& sArena = scratchArenas().forSlot(dcsStrSlot);

            // The negation of a statement: strip or prefix `!` (fresh bytes on
            // sArena).
            const auto negationOf = [&](StrSpan stmt) -> StrSpan {
                if (stmt.len > 0 && stmt.ptr[0] == '!')
                    return StrSpan(stmt.ptr + 1, stmt.len - 1);
                char* nb = sArena.allocBytes(1 + stmt.len);
                nb[0] = '!';
                std::memcpy(nb + 1, stmt.ptr, static_cast<size_t>(stmt.len));
                return StrSpan(nb, 1 + stmt.len);
            };

            // One refutation of a contradiction scope: its product (the
            // negated assumption) at the scope's parent on internal mail with a
            // `contradiction` row citing both opposing statements in argument
            // order, and the
            // scope queued for the end-of-burst wipe. Every span argument is
            // an owned copy (I-3).
            const auto refute = [&](NameId contraId, StrSpan stmt, StrSpan stmtScope,
                                    StrSpan negStmt, StrSpan hitScope) {
                const StrSpan productView = contradictionScopeProductView(
                    memoryBlock.nameMap.decodeSubView(memoryBlock.nameMap.stackBack(contraId)));
                assert(!productView.empty()
                    && "dischargeContradictionScopes: a refuted scope is a contradiction scope");
                const ScratchString productS = ScratchString::copyFrom(
                    sArena, productView.ptr, productView.len);
                const NameId parentId = memoryBlock.nameMap.parentOf(contraId);
                const StrSpan parentView = memoryBlock.nameMap.decodeView(parentId);
                const ScratchString parentScope = ScratchString::copyFrom(
                    sArena, parentView.ptr, parentView.len);

                // Levels: the delta statement's own level row (contract-backed
                // by the addStatement post-loop invariant), UNIONED with the
                // ambient collision partner's levels — the product's
                // derivation used BOTH antecedents, so its level set carries
                // both sides. The {-1} non-derived tier is transparent to the
                // union (an all-non-derived product re-enters as {-1} at the
                // addStatement door).
                int lvRun[256];
                const int32_t lvlsId = lookupStatementLevels(
                    memoryBlock.intStatementLevelsMap, memoryBlock.nameMap,
                    stmt, stmtScope);
                assert(lvlsId != 0
                    && memoryBlock.intStatementLevelsMap.runLen(lvlsId) > 0
                    && "dischargeContradictionScopes: delta statement without "
                       "a non-empty level row");
                int32_t lvN = coldIntRunNonNegAt(
                    memoryBlock.intStatementLevelsMap, lvlsId, lvRun, 256);
                {
                    const int32_t negLvlsId = lookupStatementLevels(
                        memoryBlock.intStatementLevelsMap, memoryBlock.nameMap,
                        negStmt, hitScope);
                    assert(negLvlsId != 0
                        && memoryBlock.intStatementLevelsMap.runLen(negLvlsId) > 0
                        && "dischargeContradictionScopes: known collision "
                           "partner without a non-empty level row");
                    int negRun[256];
                    const int32_t negN = coldIntRunAt(
                        memoryBlock.intStatementLevelsMap, negLvlsId,
                        negRun, 256);
                    for (int32_t j = 0; j < negN; ++j)
                        lvN = insertLevelSorted(lvRun, lvN, negRun[j], 256);
                }

                RT_SCOPE_HERE("DISCHARGE_CONTRA_SCOPE_HIT");
                insertInternalStatement(internalMailOut, memoryBlock.nameMap,
                    StrSpan(productS), StrSpan(parentScope), lvRun, lvN);
                if (parameters.trackHistory) {
                    const int cap = parameters.compressor_mode
                        ? parameters.compressor_max_origins_per_expr
                        : parameters.max_origin_per_expr;
                    const OriginDep deps[2] = {
                        { stmt, stmtScope },
                        { negStmt, hitScope } };
                    addInternalMailOrigin(internalMailOut,
                        memoryBlock.originInterner, StrSpan(productS),
                        StrSpan(parentScope), OriginTag::contradiction,
                        deps, 2, cap);
                }

                memoryBlock.intValidityNamesToFilter.mint(contraId);
                memoryBlock.pendingWipeScopes.mint(contraId);
            };

            // Lazy per-call index of known statements in non-ignored `_if_` scopes,
            // built in reverse row order so head-to-tail traversal visits exact
            // ascending `intEncodedStatements` order (experiment D-732).
            struct IfRowNode {
                NameId scopeId;
                NameId parentId;
                int32_t next;
            };
            bool ifIndexBuilt = false;
            ColdHashMap<PodKeyStore<NameId>, int32_t> ifHead(&gArena, &snapDirty);
            ifHead.resetToFresh();
            PagedVector<IfRowNode> ifNodes(&gArena, &snapDirty);
            const auto ifScopeHolding = [&](NameId negOrigId, NameId contraId) -> NameId {
                if (!ifIndexBuilt) {
                    ifIndexBuilt = true;
                    for (int32_t si = memoryBlock.intEncodedStatements.size() - 1; si >= 0; --si) {
                        const IntEncodedExpr& row = memoryBlock.intEncodedStatements[si];
                        if (!gl::ScopeSyntax::isIfScope(memoryBlock.nameMap, row.validityId)) continue;
                        if (memoryBlock.phase3IgnoresScope(row.validityId)) continue;
                        if (memoryBlock.intKnownStatements.find(
                                StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
                        const int32_t slotIdx = ifHead.lookup(row.originalId);
                        const int32_t prev = (slotIdx != 0) ? ifHead.valueAt(slotIdx) : -1;
                        const int32_t nodeIdx = ifNodes.size();
                        ifNodes.push_back(IfRowNode{
                            row.validityId, memoryBlock.nameMap.parentOf(row.validityId), prev });
                        if (slotIdx != 0) ifHead.setValueAt(slotIdx, nodeIdx);
                        else ifHead.insert(row.originalId, nodeIdx);
                    }
                }
                const int32_t* headPtr = ifHead.find(negOrigId);
                if (headPtr == nullptr) return 0;
                for (int32_t idx = *headPtr; idx >= 0; idx = ifNodes[idx].next) {
                    const IfRowNode& node = ifNodes[idx];
                    if (node.parentId == contraId
                        || memoryBlock.nameMap.isStrictAncestor(node.parentId, contraId)) {
                        return node.scopeId;
                    }
                }
                return 0;
            };

            for (int32_t di = 0; di < deltaSnapshot.size(); ++di) {
                const IntEncodedExpr ie = deltaSnapshot[di];

                // A new statement in an `_if_` scope holds at the scope's
                // parent, so it refutes every contradiction scope at or below
                // that parent that sees its negation
                // (experiment D-732).
                if (gl::ScopeSyntax::isIfScope(memoryBlock.nameMap, ie.validityId)) {
                    const NameId firing = memoryBlock.nameMap.parentOf(ie.validityId);
                    NameId negOrigId = 0;
                    {
                        ScratchScope lookupScope(sArena);
                        const StrSpan stmtView = memoryBlock.nameMap.decodeView(ie.originalId);
                        negOrigId = memoryBlock.nameMap.lookup(negationOf(stmtView));
                    }
                    if (negOrigId == 0) continue;
                    auto& scopes = memoryBlock.lbMemory.contradictionScopes;
                    for (int32_t id = 1; id <= scopes.count(); ++id) {
                        const NameId contraId = static_cast<NameId>(scopes.decodeKey(id));
                        if (contraId != firing && !memoryBlock.nameMap.isStrictAncestor(firing, contraId))
                            continue;
                        if (memoryBlock.pendingWipeScopes.contains(contraId)
                            || memoryBlock.phase3IgnoresScope(contraId)) continue;
                        NameId hitScopeId = 0;
                        for (NameId w = contraId;;) {
                            if (memoryBlock.intKnownStatements.find(
                                    StatementKey{ negOrigId, w }) != nullptr) {
                                hitScopeId = w;
                                break;
                            }
                            if (contraId != firing || w == NameMap::MAIN_ID) break;
                            w = memoryBlock.nameMap.parentOf(w);
                            if (w == 0) break;
                        }
                        if (hitScopeId == 0) continue;
                        // Owned copies (I-3): refute mints into NameMap.
                        ScratchScope hitScopeFrame(sArena);
                        const StrSpan stmtView = memoryBlock.nameMap.decodeView(ie.originalId);
                        const ScratchString stmt = ScratchString::copyFrom(
                            sArena, stmtView.ptr, stmtView.len);
                        const StrSpan stmtScopeView = memoryBlock.nameMap.decodeView(ie.validityId);
                        const ScratchString stmtScope = ScratchString::copyFrom(
                            sArena, stmtScopeView.ptr, stmtScopeView.len);
                        const StrSpan negView = memoryBlock.nameMap.decodeView(negOrigId);
                        const ScratchString negStmtCopy = ScratchString::copyFrom(
                            sArena, negView.ptr, negView.len);
                        const StrSpan hitView = memoryBlock.nameMap.decodeView(hitScopeId);
                        const ScratchString hitScope = ScratchString::copyFrom(
                            sArena, hitView.ptr, hitView.len);
                        if (contraId == firing)
                            refute(contraId, StrSpan(stmt), StrSpan(stmtScope),
                                   StrSpan(negStmtCopy), StrSpan(hitScope));
                        else
                            refute(contraId, StrSpan(negStmtCopy), StrSpan(hitScope),
                                   StrSpan(stmt), StrSpan(stmtScope));
                    }
                    continue;
                }

                // The statement must sit EXACTLY at a contradiction-marked
                // scope (pre-filtered above); re-check pendingWipeScopes in case
                // an earlier row in this delta snapshot already refuted it.
                const NameId contraId = ie.validityId;
                if (memoryBlock.pendingWipeScopes.contains(contraId)) continue;

                NameId negOrigId = 0;
                {
                    ScratchScope lookupScope(sArena);
                    const StrSpan stmtView = memoryBlock.nameMap.decodeView(ie.originalId);
                    negOrigId = memoryBlock.nameMap.lookup(negationOf(stmtView));
                }
                if (negOrigId == 0) continue;

                // Probe the negation (known-bit) at every scope on the chain
                // from the statement's scope up to and including main, and
                // failing that in an `_if_` scope whose parent lies on that
                // chain (experiment D-732).
                NameId hitScopeId = 0;
                for (NameId w = ie.validityId;;) {
                    if (memoryBlock.intKnownStatements.find(
                            StatementKey{ negOrigId, w }) != nullptr) {
                        hitScopeId = w;
                        break;
                    }
                    if (w == NameMap::MAIN_ID) break;
                    w = memoryBlock.nameMap.parentOf(w);
                    if (w == 0) break;
                }
                if (hitScopeId == 0) hitScopeId = ifScopeHolding(negOrigId, contraId);
                if (hitScopeId == 0) continue;

                // Owned copies (I-3): refute mints into NameMap.
                ScratchScope entryScope(sArena);
                const StrSpan stmtView = memoryBlock.nameMap.decodeView(ie.originalId);
                const ScratchString stmt = ScratchString::copyFrom(
                    sArena, stmtView.ptr, stmtView.len);
                const StrSpan stmtScopeView = memoryBlock.nameMap.decodeView(ie.validityId);
                const ScratchString stmtScope = ScratchString::copyFrom(
                    sArena, stmtScopeView.ptr, stmtScopeView.len);
                const StrSpan negView = memoryBlock.nameMap.decodeView(negOrigId);
                const ScratchString negStmtCopy = ScratchString::copyFrom(
                    sArena, negView.ptr, negView.len);
                const StrSpan hitScopeView = memoryBlock.nameMap.decodeView(hitScopeId);
                const ScratchString hitScope = ScratchString::copyFrom(
                    sArena, hitScopeView.ptr, hitScopeView.len);
                refute(contraId, StrSpan(stmt), StrSpan(stmtScope),
                       StrSpan(negStmtCopy), StrSpan(hitScope));
            }
        }

/// @brief Prove an ordinary implication goal from contradictory visible facts.
        ///
        /// @details
        /// Inspect unresolved positive implication scopes in decoded order. One
        /// opposing fact must belong to the exact goal scope; its partner may
        /// belong to that scope or an ancestor. Record the scoped head with both
        /// actual dependencies and their combined levels. Normal goal discharge
        /// then records the compact implication and schedules its scope cleanup.
        /// The known registry covers both fact arrival orders without consulting
        /// proof-history containers.
        ///
        /// @param memoryBlock Active logical block containing unresolved goals.
        /// @return Nothing; proven heads enter the ordinary local statement delta.
        /// @invariant No main, sibling, descendant-only, OR, or reductio closure.
        /// @invariant Heap-free; copied strings survive NameMap mints.
        /// @see dischargeToBeProved, dischargeContradiction, materializeWatchHits.
inline void GoalProcessor::dischargeVacuousImplicationScopes(Memory& memoryBlock) {
            if (!memoryBlock.isActive) return;
            const int32_t tbpN = memoryBlock.intToBeProved.count();
            if (tbpN == 0) return;

            const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& gArena = genScratchArenas().forSlot(slot);
            ScratchArena& sArena = scratchArenas().forSlot(slot);
            ScratchScope gScope(gArena);
            DirtyState dirty = DirtyState::Clean;

            struct QualGoal {
                StatementKey key;
                int32_t scopeIdx;
            };
            PagedVector<QualGoal> qualGoals(&gArena, &dirty);
            PagedVector<NameId> uniqueScopes(&gArena, &dirty);
            for (int32_t id = 1; id <= tbpN; ++id) {
                const StatementKey goal = Codec<StatementKey>::decode(
                    memoryBlock.intToBeProved.keyAt(id));
                if (goal.validity == NameMap::MAIN_ID
                    || memoryBlock.phase3IgnoresScope(goal.validity)) continue;
                const StrSpan compact = gl::ScopeSyntax::stripSubproofPrefixView(
                    memoryBlock.nameMap.decodeSubView(
                        memoryBlock.nameMap.stackBack(goal.validity)));
                if (compact.empty() || compact.ptr[0] != '(') continue;
                const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(
                    extractExpressionUniversalSpan(compact));
                if (entity == nullptr || entity->category != EntityCategory::Implication) continue;
                const int32_t ancestorCount = memoryBlock.nameMap.ancLen(goal.validity);
                bool alreadyClosing = false;
                for (int32_t ai = 0; ai < ancestorCount; ++ai) {
                    const NameId ancestor = memoryBlock.nameMap.ancAt(goal.validity, ai);
                    if (memoryBlock.pendingWipeScopes.contains(ancestor)
                        || memoryBlock.intValidityNamesToFilter.contains(ancestor)
                        || memoryBlock.intKnownStatements.find(
                            StatementKey{ goal.orig, ancestor }) != nullptr) {
                        alreadyClosing = true;
                        break;
                    }
                }
                if (alreadyClosing) continue;
                int32_t sIdx = -1;
                for (int32_t u = 0; u < uniqueScopes.size(); ++u) {
                    if (uniqueScopes[u] == goal.validity) {
                        sIdx = u;
                        break;
                    }
                }
                if (sIdx < 0) {
                    sIdx = uniqueScopes.size();
                    uniqueScopes.push_back(goal.validity);
                }
                qualGoals.push_back(QualGoal{ goal, sIdx });
            }
            if (qualGoals.empty()) return;

            const int32_t scopeN = uniqueScopes.size();
            const uint64_t tbpWriteEpoch = memoryBlock.intToBeProved.inner().writeEpoch();
            const uint64_t wipeEpoch = memoryBlock.pendingWipeScopes.writeEpoch();
            const uint64_t filterEpoch = memoryBlock.intValidityNamesToFilter.writeEpoch();
            const int32_t knownN = memoryBlock.intKnownStatements.count();
            const uint64_t knownErase = memoryBlock.intKnownStatements.inner().eraseEpoch();
            const int32_t encN = memoryBlock.intEncodedStatements.size();
            const uint32_t encErase = memoryBlock.intEncodedStatements.eraseEpoch();
            Memory::DischargeSweepCache& cache = memoryBlock.dischargeSweepCache;

            const bool canUseDelta = cache.vacImpCleanAllScopes
                && cache.vacImpGoalsWriteEpoch == tbpWriteEpoch
                && cache.vacImpPendingWipeEpoch == wipeEpoch
                && cache.vacImpFilterEpoch == filterEpoch
                && cache.vacImpKnownEraseEpoch == knownErase
                && cache.vacImpKnownCount >= 0
                && cache.vacImpKnownCount <= knownN
                && !(cache.vacImpEncodedEraseEpoch != encErase
                     && knownN == cache.vacImpKnownCount
                     && encN > cache.vacImpEncodedSize);

            PagedVector<uint8_t> scopeNeedsScan(&gArena, &dirty);
            for (int32_t u = 0; u < scopeN; ++u) scopeNeedsScan.push_back(canUseDelta ? 0 : 1);
            if (canUseDelta) {
                ColdHashSet<PodKeyStore<NameId>> relevantScopes(&gArena, &dirty);
                relevantScopes.resetToFresh();
                for (int32_t u = 0; u < scopeN; ++u) {
                    const int32_t ancN = memoryBlock.nameMap.ancLen(uniqueScopes[u]);
                    for (int32_t ai = 0; ai < ancN; ++ai) {
                        relevantScopes.mint(memoryBlock.nameMap.ancAt(uniqueScopes[u], ai));
                    }
                }
                for (int32_t id = cache.vacImpKnownCount + 1; id <= knownN; ++id) {
                    const StatementKey sk = memoryBlock.intKnownStatements.decodeKey(id);
                    if (!relevantScopes.contains(sk.validity)) continue;
                    ScratchScope probeScope(sArena);
                    const StrSpan opposite = gl::DefinitionExpansion::negateScratch(
                        sArena, memoryBlock.nameMap.decodeView(sk.orig));
                    const NameId negOrigId = memoryBlock.nameMap.lookup(opposite);
                    if (negOrigId == 0) continue;
                    for (int32_t u = 0; u < scopeN; ++u) {
                        if (scopeNeedsScan[u] != 0) continue;
                        const NameId gs = uniqueScopes[u];
                        if (sk.validity == gs) {
                            const int32_t ancN = memoryBlock.nameMap.ancLen(gs);
                            for (int32_t ai = 0; ai < ancN; ++ai) {
                                if (memoryBlock.intKnownStatements.find(
                                        StatementKey{ negOrigId, memoryBlock.nameMap.ancAt(gs, ai) }) != nullptr) {
                                    scopeNeedsScan.setAt(u, 1);
                                    break;
                                }
                            }
                        } else if (memoryBlock.nameMap.isStrictAncestor(sk.validity, gs)) {
                            if (memoryBlock.intKnownStatements.find(
                                    StatementKey{ negOrigId, gs }) != nullptr) {
                                scopeNeedsScan.setAt(u, 1);
                            }
                        }
                    }
                }
                if (cache.vacImpEncodedEraseEpoch == encErase
                    && cache.vacImpEncodedSize >= 0
                    && cache.vacImpEncodedSize < encN) {
                    for (int32_t si = cache.vacImpEncodedSize; si < encN; ++si) {
                        const IntEncodedExpr& row = memoryBlock.intEncodedStatements[si];
                        int32_t matchedU = -1;
                        for (int32_t u = 0; u < scopeN; ++u) {
                            if (uniqueScopes[u] == row.validityId) {
                                matchedU = u;
                                break;
                            }
                        }
                        if (matchedU < 0 || scopeNeedsScan[matchedU] != 0) continue;
                        if (memoryBlock.intKnownStatements.find(
                                StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
                        ScratchScope probeScope(sArena);
                        const StrSpan opposite = gl::DefinitionExpansion::negateScratch(
                            sArena, memoryBlock.nameMap.decodeView(row.originalId));
                        const NameId negOrigId = memoryBlock.nameMap.lookup(opposite);
                        if (negOrigId == 0) continue;
                        const int32_t ancN = memoryBlock.nameMap.ancLen(row.validityId);
                        for (int32_t ai = 0; ai < ancN; ++ai) {
                            if (memoryBlock.intKnownStatements.find(
                                    StatementKey{ negOrigId, memoryBlock.nameMap.ancAt(row.validityId, ai) }) != nullptr) {
                                scopeNeedsScan.setAt(matchedU, 1);
                                break;
                            }
                        }
                    }
                }
                bool anyNeedScan = false;
                for (int32_t u = 0; u < scopeN; ++u) {
                    if (scopeNeedsScan[u] != 0) {
                        anyNeedScan = true;
                        break;
                    }
                }
                if (!anyNeedScan) {
                    if (memoryBlock.phase3IgnoredOrRoots == nullptr) {
                        cache.vacImpKnownCount = knownN;
                        cache.vacImpEncodedSize = encN;
                        cache.vacImpEncodedEraseEpoch = encErase;
                    }
                    return;
                }
            }

            // Single pass over intEncodedStatements for every scope requiring a scan.
            struct ScopeHit {
                NameId selectedFact = 0;
                NameId selectedOpposite = 0;
                NameId selectedScope = 0;
            };
            PagedVector<ScopeHit> scopeHits(&gArena, &dirty);
            for (int32_t u = 0; u < scopeN; ++u) scopeHits.push_back(ScopeHit{});
            const bool useScopeMap = (scopeN > 4);
            ColdHashMap<PodKeyStore<NameId>, int32_t> scopeToIdx(&gArena, &dirty);
            if (useScopeMap) {
                scopeToIdx.resetToFresh();
                for (int32_t u = 0; u < scopeN; ++u) {
                    if (scopeNeedsScan[u] != 0) scopeToIdx.insert(uniqueScopes[u], u);
                }
            }
            for (int32_t si = 0; si < encN; ++si) {
                const IntEncodedExpr row = memoryBlock.intEncodedStatements[si];
                int32_t u = -1;
                if (useScopeMap) {
                    const int32_t* found = scopeToIdx.find(row.validityId);
                    if (found != nullptr) u = *found;
                } else {
                    for (int32_t k = 0; k < scopeN; ++k) {
                        if (scopeNeedsScan[k] != 0 && uniqueScopes[k] == row.validityId) {
                            u = k;
                            break;
                        }
                    }
                }
                if (u < 0) continue;
                if (memoryBlock.intKnownStatements.find(
                        StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
                const StrSpan fact = memoryBlock.nameMap.decodeView(row.originalId);
                ScopeHit cur = scopeHits[u];
                if (cur.selectedFact != 0
                    && compareSpans(fact, memoryBlock.nameMap.decodeView(cur.selectedFact)) >= 0) {
                    continue;
                }
                ScratchScope probeScope(sArena);
                const StrSpan opposite = gl::DefinitionExpansion::negateScratch(sArena, fact);
                const NameId oppositeId = memoryBlock.nameMap.lookup(opposite);
                if (oppositeId == 0) continue;
                const int32_t ancestorCount = memoryBlock.nameMap.ancLen(row.validityId);
                for (int32_t ai = 0; ai < ancestorCount; ++ai) {
                    const NameId ancestor = memoryBlock.nameMap.ancAt(row.validityId, ai);
                    if (memoryBlock.intKnownStatements.find(
                            StatementKey{ oppositeId, ancestor }) != nullptr) {
                        scopeHits.setAt(u, ScopeHit{ row.originalId, oppositeId, ancestor });
                        break;
                    }
                }
            }

            bool anyHit = false;
            for (int32_t u = 0; u < scopeN; ++u) {
                if (scopeHits[u].selectedFact != 0) {
                    anyHit = true;
                    break;
                }
            }
            if (!anyHit) {
                if (memoryBlock.phase3IgnoredOrRoots == nullptr) {
                    cache.vacImpCleanAllScopes = true;
                    cache.vacImpGoalsWriteEpoch = tbpWriteEpoch;
                    cache.vacImpPendingWipeEpoch = wipeEpoch;
                    cache.vacImpFilterEpoch = filterEpoch;
                    cache.vacImpKnownCount = knownN;
                    cache.vacImpKnownEraseEpoch = knownErase;
                    cache.vacImpEncodedSize = encN;
                    cache.vacImpEncodedEraseEpoch = encErase;
                }
                return;
            }
            cache.vacImpCleanAllScopes = false;

            const int32_t qn = qualGoals.size();
            int32_t* order = allocScratchArray<int32_t>(gArena, qn);
            for (int32_t i = 0; i < qn; ++i) order[i] = i;
            std::sort(order, order + qn, [&](int32_t a, int32_t b) {
                const StatementKey ka = qualGoals[a].key;
                const StatementKey kb = qualGoals[b].key;
                const int c = compareSpans(memoryBlock.nameMap.decodeView(ka.orig),
                                           memoryBlock.nameMap.decodeView(kb.orig));
                if (c != 0) return c < 0;
                return compareSpans(memoryBlock.nameMap.decodeView(ka.validity),
                                    memoryBlock.nameMap.decodeView(kb.validity)) < 0;
            });

            PagedVector<IntEncodedExpr> output(&gArena, &dirty);
            bool emittedFirst = false;
            for (int32_t oi = 0; oi < qn; ++oi) {
                const QualGoal qg = qualGoals[order[oi]];
                const StatementKey goal = qg.key;
                NameId selectedFact = 0;
                NameId selectedOpposite = 0;
                NameId selectedScope = 0;
                if (!emittedFirst) {
                    const ScopeHit h = scopeHits[qg.scopeIdx];
                    if (h.selectedFact == 0) continue;
                    selectedFact = h.selectedFact;
                    selectedOpposite = h.selectedOpposite;
                    selectedScope = h.selectedScope;
                } else {
                    const int32_t ancestorCount = memoryBlock.nameMap.ancLen(goal.validity);
                    bool alreadyClosing = false;
                    for (int32_t ai = 0; ai < ancestorCount; ++ai) {
                        const NameId ancestor = memoryBlock.nameMap.ancAt(goal.validity, ai);
                        if (memoryBlock.pendingWipeScopes.contains(ancestor)
                            || memoryBlock.intValidityNamesToFilter.contains(ancestor)
                            || memoryBlock.intKnownStatements.find(
                                StatementKey{ goal.orig, ancestor }) != nullptr) {
                            alreadyClosing = true;
                            break;
                        }
                    }
                    if (alreadyClosing) continue;
                    for (int32_t si = 0; si < memoryBlock.intEncodedStatements.size(); ++si) {
                        const IntEncodedExpr row = memoryBlock.intEncodedStatements[si];
                        if (row.validityId != goal.validity
                            || memoryBlock.intKnownStatements.find(
                                StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
                        const StrSpan fact = memoryBlock.nameMap.decodeView(row.originalId);
                        if (selectedFact != 0 && compareSpans(fact,
                                memoryBlock.nameMap.decodeView(selectedFact)) >= 0) continue;
                        ScratchScope probeScope(sArena);
                        const StrSpan opposite = gl::DefinitionExpansion::negateScratch(sArena, fact);
                        const NameId oppositeId = memoryBlock.nameMap.lookup(opposite);
                        if (oppositeId == 0) continue;
                        for (int32_t ai = 0; ai < ancestorCount; ++ai) {
                            const NameId ancestor = memoryBlock.nameMap.ancAt(goal.validity, ai);
                            if (memoryBlock.intKnownStatements.find(
                                    StatementKey{ oppositeId, ancestor }) != nullptr) {
                                selectedFact = row.originalId;
                                selectedOpposite = oppositeId;
                                selectedScope = ancestor;
                                break;
                            }
                        }
                    }
                    if (selectedFact == 0) continue;
                }
                emittedFirst = true;
                int levels[256];
                int32_t levelCount = 0;
                const StatementKey sources[2] = {
                    { selectedFact, goal.validity }, { selectedOpposite, selectedScope } };
                for (const StatementKey& source : sources) {
                    const int32_t levelRow = memoryBlock.intStatementLevelsMap.lookup(
                        packStatementKey(source.orig, source.validity));
                    assert(levelRow != 0
                        && memoryBlock.intStatementLevelsMap.runLen(levelRow) > 0
                        && "known contradiction fact requires a non-empty level row");
                    int sourceLevels[256];
                    const int32_t sourceCount = coldIntRunNonNegAt(
                        memoryBlock.intStatementLevelsMap, levelRow, sourceLevels, 256);
                    for (int32_t li = 0; li < sourceCount; ++li)
                        levelCount = insertLevelSorted(levels, levelCount, sourceLevels[li], 256);
                }
                ScratchScope emissionScope(sArena);
                const auto copyName = [&](NameId id) {
                    const StrSpan view = memoryBlock.nameMap.decodeView(id);
                    return ScratchString::copyFrom(sArena, view.ptr, view.len);
                };
                const ScratchString head = copyName(goal.orig);
                const ScratchString scope = copyName(goal.validity);
                const ScratchString fact = copyName(selectedFact);
                const ScratchString opposite = copyName(selectedOpposite);
                const ScratchString oppositeScope = copyName(selectedScope);
                const OriginDep dependencies[2] = {
                    { StrSpan(fact), StrSpan(scope) },
                    { StrSpan(opposite), StrSpan(oppositeScope) } };
                const TransientOrigin origin{ true, OriginTag::vacuousTruth, dependencies, 2 };
                statementMemory.addStatement(StrSpan(head), memoryBlock, true, levels, levelCount,
                    origin, StrSpan(scope), output);
            }
        }


/// @brief Close one main goal of an induction block: report its induction
///        tuples, erase it and switch the block off
///        (D-573).
///
/// @details
/// The induction closure shared by `dischargeToBeProved` (a new statement at
/// the goal's exact key) and the vacuous-truth branch of
/// `dischargeContradiction` (a contradiction at main). Every auxy of the
/// goal's run, in its stored ascending order, is reported to the induction
/// promotion as `(auxy, levelsMask, coreId)` in `updateGlobalTuples`; the goal
/// is erased from `intToBeProved` and the block deactivated. A step block
/// (key `(in2[rec`) is queued in `inductionMemoryBlocks` for the step-win
/// seam (`ProofBarrier::settleStepWins`).
///
/// @param memoryBlock The induction block (`isPartOfRecursion`).
/// @param goalKey     The goal's packed key: an open goal at `main`.
/// @param levelsMask  The levels the closure used, one bit per level, none
///                    above the block's level.
/// @param coreId      Worker core id carried by the tuples.
/// @return Nothing.
/// @invariant Not in compressor mode; each push runs under its mutex.
/// @see dischargeToBeProved, dischargeContradiction,
///      ScopeLifecycle::settleStepClosure.
inline void GoalProcessor::closeRecursionGoal(Memory& memoryBlock, int64_t goalKey,
                                              uint64_t levelsMask, int coreId) {
            assert(memoryBlock.isPartOfRecursion && "closeRecursionGoal: an induction block");
            assert(!parameters.compressor_mode
                && "closeRecursionGoal: no induction closure in compressor mode");
            assert(Codec<StatementKey>::decode(goalKey).validity == NameMap::MAIN_ID
                && "closeRecursionGoal: a main goal");
            assert(memoryBlock.level >= 0 && memoryBlock.level < 64
                && (memoryBlock.level == 63 || (levelsMask >> (memoryBlock.level + 1)) == 0)
                && "closeRecursionGoal: a level above the block's level");
            const int32_t goalId = memoryBlock.intToBeProved.lookup(goalKey);
            assert(goalId != 0 && "closeRecursionGoal: an open goal");
            // The goal registry's run is stored ascending-unique, so the
            // valueAt walk is the former set order (I-138); it completes
            // before the eraseSet below.
            {
                std::lock_guard<std::mutex> lock(this->updateGlobalMutex);
                const int32_t auxN = memoryBlock.intToBeProved.runLen(goalId);
                for (int32_t aj = 0; aj < auxN; ++aj) {
                    this->updateGlobalTuples.push_back(UpdateGlobalTuple(
                        memoryBlock.intToBeProved.valueAt(goalId, aj), levelsMask, coreId));
                }
            }
            memoryBlock.intToBeProved.eraseSet(goalKey);
            memoryBlock.isActive = false;
            if (startsWithSpan(memoryBlock.exprKeyView(), "(in2[rec", 8)) {
                std::lock_guard<std::mutex> lock(this->inductionMemoryBlocksMutex);
                this->inductionMemoryBlocks.push_back(&memoryBlock);
            }
        }

/// @brief Whether every premise a reductio left unused is the only premise
///        that names a variable of the refuted conclusion.
///
/// @details
/// A lemma is registered globally only when its proof rests on every premise
/// (D-278): an unused premise makes the lemma weaker than what was proved. A
/// premise that is the only one to name a variable of the conclusion is
/// different: without it the lemma cannot be stated, because its conclusion
/// would hold a variable that no premise introduces. A reductio leaves such a
/// premise unused whenever the assumed conclusion is refuted for every value
/// of that variable (D-914). A variable that a
/// second premise names does not count: the lemma without the unused premise
/// can be stated, and stays the conjecturer's to restate (I-192). The theorem
/// is read as it is written: one layer per premise, level by level, each with
/// the variables it binds; the conclusion is the text after the last premise;
/// a text mentions a variable when the name is one of its arguments. An unused
/// level 0 (the anchor) is accepted, as for the anchor-free reductio of D-278.
///
/// @param theorem        The theorem a reductio block proves: its premise chain
///                       and its conclusion.
/// @param usedLevels     The premise levels the reductio used, ascending.
/// @param usedLevelCount Their number.
/// @param premiseCount   The number of premises of the theorem (the level of
///                       the reductio block).
/// @return True when every unused level above 0 introduces a variable that the
///         conclusion mentions and no other premise does; true also when no
///         level above 0 is unused.
/// @invariant Reads only; heap-free (stack arrays; every span aliases
///            @p theorem).
/// @see dischargeContradiction.
inline bool GoalProcessor::unusedPremisesIntroduceConclusionVariables(StrSpan theorem,
    const int* usedLevels, int32_t usedLevelCount, int32_t premiseCount) {
    constexpr int32_t kMaxLayers = 64;
    constexpr int32_t kMaxVariables = 1024;
    assert(premiseCount >= 0 && premiseCount <= kMaxLayers
        && "unusedPremisesIntroduceConclusionVariables: more premises than layers");
    StrSpan variables[kMaxVariables];
    StrSpan premises[kMaxLayers];
    int32_t layerEnd[kMaxLayers];
    int32_t layerN = 0;
    int32_t variableN = 0;
    // The conclusion starts behind the last premise; a conclusion that is
    // itself an implication is peeled further and stays part of it.
    const char* conclusionStart = theorem.ptr;
    StrSpan residual;
    ce::disintegrateImplicationSpans(theorem, residual,
        [&](StrSpan premise, const StrSpan* bound, int32_t boundN) {
            if (layerN >= premiseCount) return;
            for (int32_t i = 0; i < boundN; ++i) {
                assert(variableN < kMaxVariables
                    && "unusedPremisesIntroduceConclusionVariables: more bound variables than room");
                variables[variableN++] = bound[i];
            }
            premises[layerN] = premise;
            layerEnd[layerN++] = variableN;
            conclusionStart = premise.ptr + premise.len;
        });
    assert(layerN == premiseCount
        && "unusedPremisesIntroduceConclusionVariables: the theorem has one layer per premise level");
    const StrSpan conclusion(conclusionStart,
        static_cast<int32_t>(theorem.ptr + theorem.len - conclusionStart));
    const auto mentions = [](StrSpan text, StrSpan name) {
        for (int32_t i = 0; i < text.len; ++i) {
            if (text[i] != '[' && text[i] != ',') continue;
            int32_t end = i + 1;
            while (end < text.len && text[end] != ',' && text[end] != ']') ++end;
            if (equalSpans(StrSpan(text.ptr + i + 1, end - i - 1), name)) return true;
        }
        return false;
    };
    // A variable is first named by the premise that binds it, so only
    // the later premises can name it too.
    const auto onlyPremiseOf = [&](int32_t level, StrSpan name) {
        for (int32_t other = level + 1; other < premiseCount; ++other)
            if (mentions(premises[other], name)) return false;
        return true;
    };
    int32_t used = 0;
    for (int32_t level = 1; level < premiseCount; ++level) {
        while (used < usedLevelCount && usedLevels[used] < level) ++used;
        if (used < usedLevelCount && usedLevels[used] == level) continue;
        bool typing = false;
        for (int32_t v = layerEnd[level - 1]; v < layerEnd[level] && !typing; ++v)
            typing = mentions(conclusion, variables[v]) && onlyPremiseOf(level, variables[v]);
        if (!typing) return false;
    }
    return true;
}

/// @brief The scope of the class that holds both sides of an open equality
///        goal, with the levels of that pair.
///
/// @details
/// A hash batch writes the equality of two names of one class as a spelling
/// its rules read; a join batch stages no other spelling
/// (D-863), so there such a goal is true at the scope of the class although
/// no statement has its text (D-919).
/// `dischargeToBeProved` writes the equality there. The classes registered at the
/// scope of the goal and at its ancestors are read, the root first, so that
/// the shallowest class supplies the source, as for a known fact
/// (`dischargeToBeProved`). A goal that is no positive equality, or whose
/// sides are one name (its registration wrote the witness,
/// D-866), has no such class.
///
/// @param memoryBlock The block (name map and classes, read only).
/// @param goal        The key of the goal: its expression and its scope.
/// @param arena       Scratch arena for the class peeks; rewound per class.
/// @param levels      [out] The levels of the pair, ascending as stored; the
///                    non-derived run {-1} when the pair has none. Room for
///                    64 values.
/// @param levelCount  [out] Their number; 0 when the result is 0.
/// @return The scope of the class, or 0 when no class at the scope of the
///         goal or at an ancestor holds both sides.
/// @invariant Reads only; mints nothing.
/// @see dischargeToBeProved, EquivalenceClassView.
inline NameId GoalProcessor::classScopeOfEqualityGoal(const Memory& memoryBlock, StatementKey goal,
                                                      ScratchArena& arena, int* levels,
                                                      int32_t& levelCount) const {
            levelCount = 0;
            const StrSpan text = memoryBlock.nameMap.decodeView(goal.orig);
            if (text.len < 4 || text.ptr[0] != '(' || text.ptr[1] != '=' || text.ptr[2] != '[') return 0;
            StrSpan sides[2];
            const int32_t sideN = getArgsSpans(text, sides, 2);
            assert(sideN == 2 && "classScopeOfEqualityGoal: an equality has two sides");
            (void)sideN;
            if (equalSpans(sides[0], sides[1])) return 0;
            const NameId left = memoryBlock.nameMap.lookup(sides[0]);
            const NameId right = memoryBlock.nameMap.lookup(sides[1]);
            assert(left != 0 && right != 0
                && "classScopeOfEqualityGoal: the sides of a registered goal are interned");
            const int32_t ancestorCount = memoryBlock.nameMap.ancLen(goal.validity);
            for (int32_t ancestorIndex = 0; ancestorIndex < ancestorCount; ++ancestorIndex) {
                const NameId scope = memoryBlock.nameMap.ancAt(goal.validity, ancestorIndex);
                const int32_t bucket = memoryBlock.equivalenceClassesMap.lookup(scope);
                if (bucket == 0) continue;
                const int32_t classCount = memoryBlock.equivalenceClassesMap.runLen(bucket);
                for (int32_t classIndex = 0; classIndex < classCount; ++classIndex) {
                    ScratchScope peek(arena);
                    int32_t length = 0;
                    const char* bytes = memoryBlock.equivalenceClassesMap.inner().peekBlobContiguous(
                        bucket, classIndex, length, arena);
                    const EquivalenceClassView view{bytes, length};
                    if (!classHasMember(view, left) || !classHasMember(view, right)) continue;
                    view.forEachLevel(packEqPairKey(left, right), [&](int level) {
                        assert(levelCount < 64 && "classScopeOfEqualityGoal: a pair run exceeds 64");
                        levels[levelCount++] = level;
                    });
                    if (levelCount == 0) {
                        levels[0] = -1;
                        levelCount = 1;
                    }
                    return scope;
                }
            }
            return 0;
        }

inline void GoalProcessor::dischargeToBeProved(Memory& memoryBlock, int coreId,
                                        ColdMail& internalMailOut) {
            // Iterate the local-statement delta (int registry) — the per-step
            // delta of new local statements. For each entry, run
            // the three toBeProved cases:
            //   1. Induction-recursion proof  — record proved tuples,
            //      mark LB inactive, queue induction-LB cleanup.
            //   2. Non-recursion proof — check `isProved`, reconstruct
            //      implication, emit via `updateGlobalSingleChapterPages`,
            //      stage scope wipe.
            //   3. OR-integration / NotOrScope — classify OR scope,
            //      emit wrapping OR expression at parent scope via
            //      recursive addExprToMemoryBlock.
            //
            // Snapshot the delta so the OR-integration / closure
            // paths (which may grow the statement registry or
            // sameIterationInternalMail) don't drive a runaway loop over the
            // freshly-added entries. Element-by-element copy off the paged
            // container; the transient snapshot rides the per-slot gen-scratch
            // PAGE tier (I-138), freed by
            // ~PagedVector at scope exit. Recursion-safe: a nested
            // dischargeToBeProved frame builds its own PagedVector on the same
            // slot with its own page vids, and page-tier pages survive every
            // nested byte-bump ScratchScope on that arena.
            const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& gArena = genScratchArenas().forSlot(slot);
            DirtyState snapDirty = DirtyState::Clean;
            PagedVector<IntEncodedExpr> deltaSnapshot(&gArena, &snapDirty);
            for (int32_t di = 0;
                 di < memoryBlock.intLocalEncodedStatementsDelta.size();
                 ++di) {
                deltaSnapshot.push_back(
                    memoryBlock.intLocalEncodedStatementsDelta[di]);
            }

            const unsigned dtpSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& sArena = scratchArenas().forSlot(dtpSlot);

            // Close one non-main goal from a statement visible at that goal.
            // The proof source and exact goal scope are deliberately separate:
            // an ancestor supplies the fact and levels, while classification,
            // emission, and cleanup remain anchored to the goal that closes.
            const auto closeScopedGoal = [&](NameId expressionId,
                                             NameId sourceValidityId,
                                             NameId goalValidityId,
                                             const int* levels,
                                             int32_t levelCount) {
                assert(goalValidityId != NameMap::MAIN_ID
                       && "scoped-goal closure requires a non-main goal");
                assert(memoryBlock.intToBeProved.lookup(
                           packStatementKey(expressionId, goalValidityId)) != 0
                       && "scoped-goal closure requires an unresolved exact goal");

                ScratchScope closureScope(sArena);
                const StrSpan expressionView =
                    memoryBlock.nameMap.decodeView(expressionId);
                const ScratchString expression =
                    ScratchString::copyFrom(
                        sArena, expressionView.ptr, expressionView.len);
                const StrSpan sourceValidityView =
                    memoryBlock.nameMap.decodeView(sourceValidityId);
                const ScratchString sourceValidity =
                    ScratchString::copyFrom(
                        sArena, sourceValidityView.ptr, sourceValidityView.len);
                const StrSpan goalValidityView =
                    memoryBlock.nameMap.decodeView(goalValidityId);
                const ScratchString goalValidity =
                    ScratchString::copyFrom(
                        sArena, goalValidityView.ptr, goalValidityView.len);

                StrSpan orExprView;
                StrSpan orBranchBodyView;
                const OrScopeKind orKind = gl::ScopeSyntax::classifyOrScopeView(
                    memoryBlock.nameMap, goalValidityId,
                    orExprView, orBranchBodyView);

                if (orKind == OrScopeKind::Integration) {
                    const NameId orParentValidityId =
                        memoryBlock.nameMap.parentOf(goalValidityId);
                    assert(orParentValidityId != 0
                           && "OR integration scope requires a direct parent");

                    const ScratchString orExpr =
                        ScratchString::copyFrom(
                            sArena, orExprView.ptr, orExprView.len);
                    const StrSpan goalValiditySpan(goalValidity);
                    const int32_t lastBoundary = rfindSpanBefore(
                        goalValiditySpan,
                        StrSpan(NameMap::BOUNDARY_STR,
                                static_cast<int32_t>(NameMap::BOUNDARY_LEN)),
                        goalValiditySpan.len);
                    const StrSpan orEmitScope =
                        (lastBoundary < 0)
                            ? StrSpan("main", 4)
                            : StrSpan(goalValiditySpan.ptr, lastBoundary);
                    // The or-branch-proven row cites its leaf at the branch
                    // scope. A leaf closed from a strict ancestor's fact
                    // (I-164) is first restated there by a zoom-in history
                    // row; the fact itself is not inserted at the branch
                    // scope (D-791).
                    const OriginDep branchProvenDeps[1] = {
                        { StrSpan(expression), StrSpan(goalValidity) } };

                    const int maxOrigins = parameters.compressor_mode
                        ? parameters.compressor_max_origins_per_expr
                        : parameters.max_origin_per_expr;
                    if (parameters.trackHistory && sourceValidityId != goalValidityId) {
                        const OriginDep zoomDeps[1] = {
                            { StrSpan(expression), StrSpan(sourceValidity) } };
                        addInternalMailOrigin(
                            internalMailOut, memoryBlock.originInterner,
                            StrSpan(expression), StrSpan(goalValidity),
                            OriginTag::zoomIn, zoomDeps, 1, maxOrigins);
                        // Doc-only zoom-in bridge never enters the statement delta `fillMailOut`
                        // walks, while `orExpr` rides it to descendants that hit the `orint_`
                        // lift barrier (I-64 exception 7, D-791).
                        memoryBlock.addMailOutOrigin(
                            StrSpan(expression), StrSpan(goalValidity),
                            OriginTag::zoomIn, zoomDeps, 1, maxOrigins);
                    }
                    insertInternalStatement(
                        internalMailOut, memoryBlock.nameMap,
                        StrSpan(orExpr), orEmitScope, levels, levelCount);
                    if (parameters.trackHistory) {
                        addInternalMailOrigin(
                            internalMailOut, memoryBlock.originInterner,
                            StrSpan(orExpr), orEmitScope,
                            OriginTag::orBranchProven,
                            branchProvenDeps, 1, maxOrigins);
                    }

                    caseProcessor.cleanUpOrIntegrationBranches(
                        StrSpan(orExpr), orParentValidityId, memoryBlock);
                }
                else if (orKind == OrScopeKind::NotOrScope) {
                    assert(!memoryBlock.nameMap.stackEmpty(goalValidityId)
                           && "NotOrScope branch requires non-empty stack");
                    // The subproof deposits its BARE compact at the scope that
                    // opened it, the subproof scope's parent: its proof may use
                    // every fact of that scope, so the compact holds there and
                    // below, not above. A goal-carrying payload exists only on
                    // main, so it lands at main; its goal prefix is ownership
                    // metadata, never part of the proven statement
                    // (D-562).
                    const StrSpan bareSigView = gl::ScopeSyntax::stripSubproofPrefixView(
                        memoryBlock.nameMap.decodeSubView(
                            memoryBlock.nameMap.stackBack(goalValidityId)));
                    const ScratchString bareSig =
                        ScratchString::copyFrom(
                            sArena, bareSigView.ptr, bareSigView.len);
                    const NameId openingScopeId = memoryBlock.nameMap.parentOf(goalValidityId);
                    assert(openingScopeId != 0
                           && "subproof scope requires a direct parent");
                    const StrSpan openingScopeView = memoryBlock.nameMap.decodeView(openingScopeId);
                    const ScratchString openingScope =
                        ScratchString::copyFrom(
                            sArena, openingScopeView.ptr, openingScopeView.len);
                    // The closing row cites the subproof's own goal. A class
                    // rewrite of its open goal (sanitizeToBeProved) closes
                    // it in another spelling, from which one equality step
                    // leads back (D-557).
                    StrSpan citedGoal(expression);
                    StrSpan citedScope(sourceValidity);
                    // The subproof's own goal is recorded only with history
                    // (it serves the citation alone).
                    const int64_t* ownGoal = parameters.trackHistory
                        ? memoryBlock.subproofGoals.find(static_cast<int64_t>(goalValidityId))
                        : nullptr;
                    if (ownGoal != nullptr
                        && static_cast<NameId>(*ownGoal) != expressionId) {
                        const StrSpan ownView = memoryBlock.nameMap.decodeView(
                            static_cast<NameId>(*ownGoal));
                        citedGoal = StrSpan(ScratchString::copyFrom(
                            sArena, ownView.ptr, ownView.len));
                        citedScope = StrSpan(goalValidity);
                        if (parameters.trackHistory) {
                            proofHistory.writeEqualityBridge(memoryBlock, citedGoal,
                                goalValidityId, StrSpan(expression),
                                StrSpan(sourceValidity));
                        }
                    }
                    const OriginDep validityNameDeps[1] = {
                        { citedGoal, citedScope } };

                    const int maxOrigins = parameters.compressor_mode
                        ? parameters.compressor_max_origins_per_expr
                        : parameters.max_origin_per_expr;
                    insertInternalStatement(
                        internalMailOut, memoryBlock.nameMap,
                        StrSpan(bareSig), StrSpan(openingScope),
                        levels, levelCount);
                    if (parameters.trackHistory) {
                        addInternalMailOrigin(
                            internalMailOut, memoryBlock.originInterner,
                            StrSpan(bareSig), StrSpan(openingScope),
                            OriginTag::validityName,
                            validityNameDeps, 1, maxOrigins);
                    }

                    memoryBlock.intValidityNamesToFilter.mint(goalValidityId);
                    memoryBlock.pendingWipeScopes.mint(goalValidityId);
                }
            };

            RT_NOTE_ITERATIONS_HERE(static_cast<int>(deltaSnapshot.size()));
            for (int32_t k = 0; k < deltaSnapshot.size(); ++k) {
                RT_SCOPE_HERE("DTP_DELTA_ROW");
                const IntEncodedExpr& ie = deltaSnapshot[k];
                if (memoryBlock.phase3IgnoresScope(ie.validityId)) continue;
                // The decoded original is COPIED onto the string arena
                // (per-entry entryScope): the main-goal reaction paths below mint
                // NameMap, which would dangle a raw decodeView span, but a copy on
                // the string tier survives every NameMap mint (I-3). Scoped-goal
                // closure makes its own source/goal copies inside closeScopedGoal.
                // No EncodedExpression / parseArgument reconstruction is needed
                // (that machinery only recomputed arity/negation/maxIteration for
                // asserts this caller never reads).
                ScratchScope entryScope(sArena);
                const StrSpan addExprView = memoryBlock.nameMap.decodeView(ie.originalId);
                const ScratchString addExpression =
                    ScratchString::copyFrom(sArena, addExprView.ptr, addExprView.len);

                // Packed probe via the delta row's ids; the value reference
                // stays valid under rehash (only iterators invalidate), so
                // it survives the inserts the reaction paths below commit.
                // The {-1} non-derived tier is transparent to the level
                // arithmetic: the filtered read makes a {-1} row gate exactly
                // like the former empty run.
                const int32_t sitId = memoryBlock.intStatementLevelsMap.lookup(
                    packStatementKey(ie.originalId, ie.validityId));
                assert(sitId != 0
                       && memoryBlock.intStatementLevelsMap.runLen(sitId) > 0
                       && "intLocalEncodedStatementsDelta / intStatementLevelsMap invariant violated");
                int lvRun[256];
                const int32_t lvN = coldIntRunNonNegAt(
                    memoryBlock.intStatementLevelsMap, sitId, lvRun, 256);

                bool has0 = false;
                for (int32_t j = 0; j < lvN; ++j)
                    if (lvRun[j] == 0) { has0 = true; break; }
                bool allLevelsInvolved = (lvN == memoryBlock.level + 1);
                if (lvN == memoryBlock.level && !has0)
                {
                    allLevelsInvolved = true;
                }
                // An incubator batch registers every lemma it settles; the
                // level verdict is the main batches'
                // (D-915).
                if (parameters.incubator_mode) allLevelsInvolved = true;

                if (memoryBlock.isPartOfRecursion) {
                    // An induction closure reports the levels its proof used,
                    // one bit per level. The induction promotion judges the
                    // union of the step and base closures and the typing
                    // fact against the conjecture's premise levels
                    // (ScopeLifecycle::inductionPremiseLevels,
                    // D-516).
                    assert(memoryBlock.level < 64
                        && "an induction block deeper than the level mask");
                    uint64_t levelsMask = 0;
                    for (int32_t j = 0; j < lvN; ++j) {
                        assert(lvRun[j] <= memoryBlock.level
                            && "a statement level outside its block's level universe");
                        levelsMask |= uint64_t(1) << lvRun[j];
                    }
                    // Packed probe — the delta row's ids ARE the goal key;
                    // "main" is the pre-registered NameMap::MAIN_ID.
                    const int64_t pkProof =
                        packStatementKey(ie.originalId, ie.validityId);
                    if (memoryBlock.intToBeProved.lookup(pkProof) != 0
                        && ie.validityId == NameMap::MAIN_ID
                        && !parameters.compressor_mode)
                        closeRecursionGoal(memoryBlock, pkProof, levelsMask, coreId);
                }
                else {
                    // There is no `status != 0` predicate here — delta
                    // entries do not carry per-entry status, and there
                    // is no per-expression `statementPublishable`
                    // tracking. The `toBeProved.find` gate below
                    // preserves the effective behaviour for current
                    // proof sets; rare status-0 false-publish cases
                    // are an accepted residual semantic widening.
                    // Closure is level-free: a MAIN goal whose head is
                    // proved at the exact goal key closes here (goal
                    // erase, scope wipes, twin retirement) regardless of
                    // level coverage — a level-poor head must not hold
                    // the LB chain active. The level verdict rides the
                    // sealed record instead and gates ONLY the global
                    // registration at drainUpdateGlobalSingleChapter
                    // (D-278).
                    // A goal the conjecture filter retired is never proved:
                    // it keeps its row until this block's end-of-burst
                    // drainDisprovedGoals closes it without a theorem
                    // (D-767).
                    if (this->isProved(StrSpan(addExpression))
                        && ie.validityId == NameMap::MAIN_ID
                        && memoryBlock.retiredGoalHeads.lookup(StrSpan(addExpression)) == 0)
                    {
                        // The proven theorem's bytes as a span: the contradiction
                        // form aliases NameMap (no NameMap mint before the sealed
                        // copy below), the reconstruct form rides sArena (held in
                        // theoremHold). Part B seals it onto the shared page set.
                        StrSpan theoremSpan;
                        ScratchString theoremHold;
                        if (memoryBlock.primedForContradiction
                            && memoryBlock.contradictionTheoremId != 0) {
                            theoremSpan = memoryBlock.nameMap.decodeView(
                                memoryBlock.contradictionTheoremId);
                        } else {
                            // reconstructImplication is a D-75 forwarder to
                            // reconstructImplicationFullBind; call the byte-identical
                            // scratch twin directly. The global-key spans alias the
                            // never-deloaded skeletonInterner (frozen in the parallel
                            // phase, no mint here) so they stay valid to their last
                            // use.
                            StrSpan gkSpans[64];
                            const int32_t gkN = blockKeyReader.getGlobalKey(memoryBlock, gkSpans, 64);
                            theoremHold = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                                sArena, gkSpans, gkN, StrSpan(addExpression));
                            theoremSpan = StrSpan(theoremHold);
                        }

                        const int64_t pkTBP2 =
                            packStatementKey(ie.originalId, ie.validityId);
                        const int32_t itTBP2Id = memoryBlock.intToBeProved.lookup(pkTBP2);
                        if (itTBP2Id != 0) {
                            if (!parameters.compressor_mode) {
                                {
                                    // Seal the theorem bytes onto the shared page
                                    // set (crosses the parallel -> join boundary;
                                    // the LB deloads after its burst). Not
                                    // internally thread-safe -> under the mutex.
                                    std::lock_guard<std::mutex> lock(this->updateGlobalSingleChapterMutex);
                                    assert(this->updateGlobalSingleChapterPages
                                        && "dischargeToBeProved: updateGlobalSingleChapterPages not emplaced by proveKernel");
                                    SealedPageSet& ps = *this->updateGlobalSingleChapterPages;
                                    ps.appendRecord(UpdateGlobalSingleChapterRec{
                                        SealedString::copyFrom(ps, theoremSpan.ptr,
                                                               theoremSpan.len),
                                        coreId, &memoryBlock, allLevelsInvolved });
                                }
                                memoryBlock.intToBeProved.eraseSet(pkTBP2);
                                NameId addExprScopeId =
                                    memoryBlock.nameMap.encodePush(NameMap::MAIN_ID, StrSpan(addExpression));
                                canonicalizer.initializeCanonicalScope(memoryBlock, addExprScopeId);
                                const StrSpan addExprRootedScope =
                                    memoryBlock.nameMap.decodeView(addExprScopeId);
                                {
                                    // Non-minting: a closing scope was
                                    // opened via encodePush — pre-interned.
                                    const NameId wipeVid =
                                        memoryBlock.nameMap.lookup(addExprRootedScope);
                                    assert(wipeVid != 0);
                                    memoryBlock.pendingWipeScopes.mint(wipeVid);
                                }
                                // The conjecture is settled — retire its
                                // contradiction twins (staged, drained
                                // post-join; I-28). A primed closer retires
                                // its polarity sibling instead.
                                if (memoryBlock.primedForContradiction) {
                                    scopeLifecycle.stageContradictionSiblingTwin(
                                        memoryBlock, sArena);
                                } else {
                                    scopeLifecycle.stageContradictionTwinsOfHead(
                                        memoryBlock, StrSpan(addExpression),
                                        sArena);
                                }
                            }
                        }
                    }
                }

                // Packed read-only probe; this path never erases the goal —
                // it emits at the parent scope and schedules scope wipes.
                const bool tbpGoalPresent = memoryBlock.intToBeProved.lookup(
                    packStatementKey(ie.originalId, ie.validityId)) != 0;

                if (ie.validityId != NameMap::MAIN_ID && tbpGoalPresent) {
                    closeScopedGoal(
                        ie.originalId, ie.validityId, ie.validityId,
                        lvRun, lvN);
                }
            }

            // A fact stored at an ancestor is visible to every descendant
            // scope. Snapshot unresolved goals in decoded lexical order, then
            // scan each ancestry chain root-to-goal so the shallowest visible
            // fact supplies the canonical proof source and level row.
            ScratchScope inheritedGoalScope(gArena);
            RT_SCOPE_HERE("DTP_ANCESTOR_GOAL_SCAN");
            int32_t goalCount = 0;
            int64_t* goalKeys = sortToBeProvedKeys(
                memoryBlock.intToBeProved,
                memoryBlock.nameMap, gArena, goalCount);
            for (int32_t goalIndex = 0;
                 goalIndex < goalCount; ++goalIndex) {
                const StatementKey goalKey =
                    Codec<StatementKey>::decode(goalKeys[goalIndex]);
                if (memoryBlock.phase3IgnoresScope(goalKey.validity)) continue;
                if (goalKey.validity == NameMap::MAIN_ID) continue;

                const int64_t packedGoal =
                    packStatementKey(goalKey.orig, goalKey.validity);
                if (memoryBlock.intToBeProved.lookup(packedGoal) == 0)
                    continue;

                bool removalScheduled = false;
                const int32_t ancestorCount =
                    memoryBlock.nameMap.ancLen(goalKey.validity);
                for (int32_t ancestorIndex = 0;
                     ancestorIndex < ancestorCount; ++ancestorIndex) {
                    const NameId ancestorValidityId =
                        memoryBlock.nameMap.ancAt(
                            goalKey.validity, ancestorIndex);
                    if (memoryBlock.intValidityNamesToFilter.contains(
                            ancestorValidityId)) {
                        removalScheduled = true;
                        break;
                    }
                }
                if (removalScheduled) continue;

                NameId sourceValidityId = 0;
                for (int32_t ancestorIndex = 0;
                     ancestorIndex < ancestorCount; ++ancestorIndex) {
                    const NameId ancestorValidityId =
                        memoryBlock.nameMap.ancAt(
                            goalKey.validity, ancestorIndex);
                    const StatementFlags* sourceFlags =
                        memoryBlock.intKnownStatements.find(
                            StatementKey{
                                goalKey.orig, ancestorValidityId });
                    if (sourceFlags != nullptr) {
                        sourceValidityId = ancestorValidityId;
                        break;
                    }
                }
                if (sourceValidityId == 0) {
                    // In a join batch the class application writes no other
                    // spelling (D-863), so two names of one class have no row
                    // that states their equality. When an open goal states
                    // it, the equality is written at the scope of the class,
                    // with the levels of the pair; its history line is the
                    // line of the pair, written when the classes merged. The
                    // goal then closes as from any known fact
                    // (D-919).
                    if (parameters.inference_engine != InferenceEngine::join) continue;
                    int pairLevels[64];
                    int32_t pairLevelCount = 0;
                    const NameId classScopeId = classScopeOfEqualityGoal(
                        memoryBlock, goalKey, gArena, pairLevels, pairLevelCount);
                    if (classScopeId == 0) continue;
                    if (parameters.trackHistory) {
                        int64_t originKey = 0;
                        const bool cited = lookupOriginKey(memoryBlock.originInterner,
                                memoryBlock.nameMap.decodeView(goalKey.orig),
                                memoryBlock.nameMap.decodeView(classScopeId), originKey)
                            && memoryBlock.exprOriginMap.lookup(originKey) != 0;
                        assert(cited
                            && "dischargeToBeProved: the class pair an equality goal states has no history line at the scope of the class");
                        (void)cited;
                    }
                    {
                        // Copies before the door mints (I-3).
                        ScratchScope emissionScope(sArena);
                        const StrSpan goalView = memoryBlock.nameMap.decodeView(goalKey.orig);
                        const ScratchString equality =
                            ScratchString::copyFrom(sArena, goalView.ptr, goalView.len);
                        const StrSpan classScopeView = memoryBlock.nameMap.decodeView(classScopeId);
                        const ScratchString classScope =
                            ScratchString::copyFrom(sArena, classScopeView.ptr, classScopeView.len);
                        DirtyState emittedDirty = DirtyState::Clean;
                        PagedVector<IntEncodedExpr> emitted(&gArena, &emittedDirty);
                        statementMemory.addStatement(StrSpan(equality), memoryBlock, /*local=*/true,
                            pairLevels, pairLevelCount, TransientOrigin{}, StrSpan(classScope), emitted);
                    }
                    // The door has its own refusals (an axed name, a scope the
                    // phase ignores): a row it did not register closes nothing.
                    if (memoryBlock.intKnownStatements.find(
                            StatementKey{ goalKey.orig, classScopeId }) == nullptr) continue;
                    sourceValidityId = classScopeId;
                }

                const int32_t levelRowId =
                    memoryBlock.intStatementLevelsMap.lookup(
                        packStatementKey(
                            goalKey.orig, sourceValidityId));
                assert(levelRowId != 0
                       && memoryBlock.intStatementLevelsMap.runLen(levelRowId) > 0
                       && "known ancestor statement requires a non-empty level row");
                int sourceLevels[256];
                const int32_t sourceLevelCount = coldIntRunAt(
                    memoryBlock.intStatementLevelsMap,
                    levelRowId, sourceLevels, 256);
                closeScopedGoal(
                    goalKey.orig, sourceValidityId, goalKey.validity,
                    sourceLevels, sourceLevelCount);
            }
        }

/// @brief Does an integration-gate template denote @p goal — verbatim
        ///        or as one of its marker forms?
        ///
        /// @details
        /// `prepareIntegration` keys its `integrationPrepared` /
        /// `integrationPreparedMarker` rows by the
        /// prepared expression and by its MARKER form (each changeable
        /// argument replaced by the literal `marker`; with zero changeable
        /// arguments the marker form is the expression verbatim). The disproof
        /// cleanup cannot re-derive the exact unchangeable-argument set the
        /// original preparation used, but it does not need to: a template
        /// matches the goal iff the (optionally `!`-negated) core names agree,
        /// the arities agree, and every template argument equals the goal's
        /// argument at that slot or the literal `marker`. That covers the
        /// verbatim key and every possible marker variant, and nothing else —
        /// a template of a DIFFERENT expression differs in core, arity, or a
        /// non-`marker` argument.
        ///
        /// @param tmpl The gate template (decoded `templateInterner` text).
        /// @param goal The goal expression (verbatim).
        /// @return `true` iff @p tmpl is the goal or one of its marker forms.
        /// @see drainDisprovedGoals — the sole production consumer.
inline bool GoalProcessor::templateMatchesGoalWithMarkers(StrSpan tmpl,
                                                          StrSpan goal) {
            if (equalSpans(tmpl, goal)) return true;
            const bool tNeg = tmpl.len > 0 && tmpl.ptr[0] == '!';
            const bool gNeg = goal.len > 0 && goal.ptr[0] == '!';
            if (tNeg != gNeg) return false;
            const StrSpan t = tNeg ? StrSpan(tmpl.ptr + 1, tmpl.len - 1) : tmpl;
            const StrSpan g = gNeg ? StrSpan(goal.ptr + 1, goal.len - 1) : goal;
            if (!equalSpans(extractExpressionSpan(t), extractExpressionSpan(g)))
                return false;
            StrSpan tArgs[ExecutionParameters::MAX_ARITY];
            const int32_t tN = getArgsSpans(t, tArgs,
                                            ExecutionParameters::MAX_ARITY);
            StrSpan gArgs[ExecutionParameters::MAX_ARITY];
            const int32_t gN = getArgsSpans(g, gArgs,
                                            ExecutionParameters::MAX_ARITY);
            if (tN != gN || tN == 0) return false;
            for (int32_t i = 0; i < tN; ++i) {
                if (!equalSpans(tArgs[i], gArgs[i])
                    && !equalSpans(tArgs[i], StrSpan("marker", 6)))
                    return false;
            }
            return true;
        }

/// @brief Whether an expression is "proved" — carries no unresolved
        ///        iteration lexeme and no `c<digit>` marker.
        ///
        /// @details
        /// The regex-free twin of the former two `regex_search` existence
        /// tests (`it_\d+_lev_\d+_` and `c\d+`): an expression is proved iff
        /// NEITHER pattern occurs. Uses the `str_ops` existence scanners
        /// `containsItLevPrefixShape` / `containsCDigit`, byte-identical verdicts
        /// to the regex form; the regex machinery survives only as the in-test
        /// oracle (`test_memory.cpp::is_proved_matches_regex_oracle`).
        ///
        /// @param s Expression view to test.
        /// @return `true` iff neither the `it_\d+_lev_\d+_` nor the `c\d+`
        ///         pattern occurs.
        /// @see `str_ops::containsItLevPrefixShape`, `str_ops::containsCDigit`.
inline bool GoalProcessor::isProved(StrSpan s) {
            return !containsItLevPrefixShape(s) && !containsCDigit(s);
        }
}
