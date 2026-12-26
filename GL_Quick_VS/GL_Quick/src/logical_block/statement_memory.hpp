/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/logical_block_work_queue.hpp"
#include "../logical_block/pending_int_group_queue.hpp"
#include "../logical_block/statement_registry_operations.hpp"
#include "../logical_block/scope_syntax.hpp"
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
#include "../compiler/compact_expression_syntax.hpp"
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
class AdmissionMemory;
class BracketOpeningProcessor;
class CaseLedger;
class CaseProcessor;
class CompactRuleProcessor;
class DisintegrationProcessor;
class EqualityPropagation;
class EquivalenceProcessor;
class EquivalenceQueries;
class IntegrationProcessor;
class OrImplicationProcessor;
class ProofHistory;
class UnaryIntegrationProcessor;
class WatchProcessor;
namespace tests { struct StatementMemoryFixture; }
/// @brief Statement Memory operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class StatementMemory {
friend class TheoremStore;
friend struct tests::StatementMemoryFixture;
public:
/// @brief Bind inputs for statement memory.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param compactRuleProcessor Borrowed CompactRuleProcessor interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param equalityPropagation Borrowed EqualityPropagation interface or state; must outlive this component.
/// @param equivalenceProcessor Borrowed EquivalenceProcessor interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param integrationProcessor Dis value used by this operation.
/// @param orImplicationProcessor Borrowed OrImplicationProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param unaryIntegrationProcessor Borrowed UnaryIntegrationProcessor interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param bracketOpening Borrowed BracketOpeningProcessor (the door's record of the witnesses a forced bracket head mints); must outlive this component.
/// @return None; construction binds the supplied references.
StatementMemory(AdmissionPolicy& admissionPolicy, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, AdmissionMemory& admissionMemory, CaseLedger& caseLedger, CaseProcessor& caseProcessor, CompactRuleProcessor& compactRuleProcessor, DisintegrationProcessor& disintegrationProcessor, EqualityPropagation& equalityPropagation, EquivalenceProcessor& equivalenceProcessor, EquivalenceQueries& equivalenceQueries, IntegrationProcessor& integrationProcessor, OrImplicationProcessor& orImplicationProcessor, ProofHistory& proofHistory, UnaryIntegrationProcessor& unaryIntegrationProcessor, WatchProcessor& watchProcessor, BracketOpeningProcessor& bracketOpening);

public:


public:


public:
//#pragma optimize("", off)

        /// @brief Admit a finalized statement and its paired known/level state.
        /// @details Applies the existing scope, variable, canonicalization and
        /// shape gates. OR source intent activates only after successful
        /// registration, including an already-known nonlocal statement. A
        /// fresh non-equality row, local or mailed, records its output when it
        /// names the value of a compound operator or of a given function at a
        /// named index at `main`
        /// (`IntegrationProcessor::recordNamedValue`,
        /// D-1038,
        /// D-1039).
        /// @param expr Expression bytes to admit.
        /// @param memoryBlock Owning logic block.
        /// @param local Whether this block owns the derivation.
        /// @param levels Sorted derivation-level run.
        /// @param levelCount Number of levels; zero means non-derived input.
        /// @param origin Optional history row for the admitted form.
        /// @param validityName Source validity scope.
        /// @param newStatements Output rows for subsequent local processing.
        /// @param activateOrSource Whether final disintegration admitted an OR source.
        /// @param publicationMail Current phase output, or same-iteration mail for ordinary callers.
        /// @param negatedExpansionReady Optional inequality continuation output: true only when
        /// registration reaches expansion. The caller completes that depth-first
        /// expansion before its post-return publication; ordinary callers leave it null.
        /// @param preEncoded Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
        /// @param scopeInitialized Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
        /// @param alreadyCanonical Whether `expr` has already been canonicalized at this scope with unchanged classes.
        /// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
        /// @return Void.
inline void
            addStatement(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool activateOrSource = false, ColdMail* publicationMail = nullptr,
                bool* negatedExpansionReady = nullptr,
                const IntEncodedExpr* preEncoded = nullptr,
                bool scopeInitialized = false,
                bool alreadyCanonical = false,
                bool alreadyCheckedAncestor = false);

public:
        /// @brief Tier-2 inner twin of @ref addStatement that executes statement admission without allocating a top-level work queue.
        /// @details Runs `addStatementNoPromote` followed by `drainPendingIntScopeGroups` while sharing the caller's active `LogicalBlockWorkQueue`.
        /// @param expr                   Expression bytes to admit.
        /// @param memoryBlock            Owning logic block.
        /// @param local                  Whether this block owns the derivation.
        /// @param levels                 Sorted derivation-level run.
        /// @param levelCount             Number of levels; zero means non-derived input.
        /// @param origin                 Optional history row for the admitted form.
        /// @param validityName           Source validity scope.
        /// @param newStatements          Output rows for subsequent local processing.
        /// @param activateOrSource       Whether final disintegration admitted an OR source.
        /// @param publicationMail        Current phase output, or same-iteration mail for ordinary callers.
        /// @param negatedExpansionReady  Optional inequality continuation output flag.
        /// @param preEncoded             Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
        /// @param scopeInitialized       Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
        /// @param alreadyCanonical       Whether `expr` has already been canonicalized at this scope with unchanged classes.
        /// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
        /// @return Void.
        /// @invariant Never allocates or enters a nested `LogicalBlockWorkQueue`.
        /// @see addStatement, addStatementNoPromote, drainWorkQueue.
inline void
            addStatementNoDrain(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool activateOrSource = false, ColdMail* publicationMail = nullptr,
                bool* negatedExpansionReady = nullptr,
                const IntEncodedExpr* preEncoded = nullptr,
                bool scopeInitialized = false,
                bool alreadyCanonical = false,
                bool alreadyCheckedAncestor = false);

public:
        /// @brief Admit a negated-equality statement from `EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore` without re-entering negated-equality expansion or promoting int scopes.
        /// @details Runs statement admission and any `inductionGoalExit` child frames via `processStatementDeposit`, records `@p negatedExpansionReady` for the primary frame and appends any exited scope/expression pairs into `@p exitExpansions`, and defers finished int-scope groups into `@p pendingGroups`.
        /// @param expr                   Expression bytes to admit.
        /// @param memoryBlock            Owning logic block.
        /// @param local                  Whether this block owns the derivation.
        /// @param levels                 Sorted derivation-level run.
        /// @param levelCount             Number of levels; zero means non-derived input.
        /// @param origin                 Optional history row for the admitted form.
        /// @param validityName           Source validity scope.
        /// @param newStatements          Output rows for subsequent local processing.
        /// @param negatedExpansionReady  Output flag set true iff the primary frame reaches negated-equality expansion.
        /// @param exitExpansions         Output queue receiving exited scopes reaching negated-equality expansion.
        /// @param pendingGroups          Output queue receiving finished integration-scope goal groups.
        /// @return Void.
        /// @invariant Never calls `applyEquivalenceClassToNegatedEquality*` or `promoteIntScope*`.
        /// @see addStatementNoPromote, drainPendingIntScopeGroups, EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore.
inline void
            addStatementForNegatedEquality(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool& negatedExpansionReady,
                PendingNegEqExitQueue& exitExpansions,
                PendingIntGroupQueue& pendingGroups);

public:
        /// @brief Admit a finalized statement while appending finished integration-scope groups to @p pendingGroups without inline promotion.
        /// @details Executes the full statement deposit, equivalence-class negated-equality expansion (`applyEquivalenceClassToNegatedEqualityCore`), OR source registration, `inductionGoalExit`, and twin goal/demand filing, deferring any completed int-scope groups to @p pendingGroups.
        /// @param expr                   Expression bytes to admit.
        /// @param memoryBlock            Owning logic block.
        /// @param local                  Whether this block owns the derivation.
        /// @param levels                 Sorted derivation-level run.
        /// @param levelCount             Number of levels; zero means non-derived input.
        /// @param origin                 Optional history row for the admitted form.
        /// @param validityName           Source validity scope.
        /// @param newStatements          Output rows for subsequent local processing.
        /// @param pendingGroups          FIFO queue receiving finished integration-scope goal groups.
        /// @param activateOrSource       Whether final disintegration admitted an OR source.
        /// @param publicationMail        Current phase output, or same-iteration mail for ordinary callers.
        /// @param negatedExpansionReady  Optional inequality continuation output flag.
        /// @param preEncoded             Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
        /// @param scopeInitialized       Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
        /// @param alreadyCanonical       Whether `expr` has already been canonicalized at this scope with unchanged classes.
        /// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
        /// @return Void.
        /// @invariant Never invokes `promoteIntScope*` or `drainPendingIntScopeGroups`.
        /// @see addStatement, addStatementForNegatedEquality, drainPendingIntScopeGroups.
inline void
            addStatementNoPromote(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                PendingIntGroupQueue& pendingGroups,
                bool activateOrSource = false, ColdMail* publicationMail = nullptr,
                bool* negatedExpansionReady = nullptr,
                const IntEncodedExpr* preEncoded = nullptr,
                bool scopeInitialized = false,
                bool alreadyCanonical = false,
                bool alreadyCheckedAncestor = false);

public:
        /// @brief Iteratively drain @p pendingGroups, promoting each group's finished int scopes and queueing its scopes for wiping.
        /// @details Pops completed groups in FIFO order, promotes each group's `finished` scopes in decoded-name order through `promoteIntScopeNoRecurse` (appending any newly finished outer groups back into @p pendingGroups), and then marks every int scope in that group on `pendingWipeScopes`.
        /// @param memoryBlock     Owning logic block (single-threaded seam).
        /// @param pendingGroups   FIFO queue populated by `recordIntScopeFinish`.
        /// @param newStatements   Output channel receiving promoted rows.
        /// @param publicationMail Optional phase publication channel.
        /// @return Void.
        /// @invariant Heap-free; terminates cleanly because each group's promoted mark prevents re-enqueueing.
        /// @see recordIntScopeFinish, promoteIntScopeNoRecurse.
inline void
            drainPendingIntScopeGroups(Memory& memoryBlock,
                PendingIntGroupQueue& pendingGroups,
                PagedVector<IntEncodedExpr>& newStatements,
                ColdMail* publicationMail = nullptr);

public:
// Turn optimizations OFF for just this section
//#pragma optimize("", off)
/// @brief Public entry to install an expression into an LB — the main
/// kernel of the prover.
///
/// @details
/// Every expression that lands in any LB goes through this function:
/// fresh statements from the prover loop, mail-in deposits from the
/// hash burst, head emissions of the firing records
/// (`HashRuleEvaluator::applyFiringRecords`),
/// and disintegration products from `disintegrateExpr2`. The function
/// dispatches by expression shape:
///
/// 1. **Atomic predicate** (e.g. `(p[a])`) — installs as a statement
///    via the kernel; updates `intEncodedStatements`,
///    `intEncodedStatements`, `intLocalEncodedStatementsSet`, and
///    `intKnownStatements`.
/// 2. **Equality** (e.g. `(=[a,b])`) — routes through `addEquality`
///    so the equivalence-class machinery can absorb it
///    (with mirror per [I-9](../../docs/agentic_swdd/30_invariants.md#i-9)).
/// 3. **Negated equality** (e.g. `!(=[a,b])`) — routes through
///    `addNegatedEquality` for the one-sided expansion per
///    [I-12](../../docs/agentic_swdd/30_invariants.md#i-12).
/// 4. **Implication** (e.g. `(>[v](p[v])(q[v]))`) — installed as a
///    hash rule via `addToHashMemory` (after disintegration when
///    appropriate).
///
/// Anchor slot typing is NOT dispatched here: the x-prefixed anchor
/// variants are installed grid-wide by the `prehandleAnchor` pre-pass
/// before the iteration loop runs.
///
/// The `status` mode selector controls the deposit path; the full
/// table lives in [`docs/agentic_swdd/10_pipeline/04_prover.md`](../../docs/agentic_swdd/10_pipeline/04_prover.md)
/// (`addExprToMemoryBlock — status parameter reference`). Statuses
/// 0/1 disintegrate via `disintegrateExpr2`. **status 3** (external-mail
/// absorb, ASIC 0.1 reshuffle) is admitted to `disintegrateExpr2` ONLY
/// when the expression is a compact implication `(implication<N>...)`
/// (gate at the call site, OUTSIDE disintegrateExpr2); a plain mail
/// statement is absorbed as a statement, never disintegrated. Recovered
/// implications install through the usual persistent 3-way
/// `addToHashMemory` path.
///
/// The split is forced (`disintegrateExpr2`'s `forceDeep`) for a status-0
/// deposit, for a fired induction hypothesis head (@p recursionHead) and, in a
/// strong step block, for a fresh (`replayKinds == 0`) existence that is an
/// instance of the strong hypothesis's or its multiplication catcher's head at
/// a bound value where that rule may stand
/// (`HypothesisFiringGate::headInstanceStands`, D-1025).
///
/// **Per [I-27](../../docs/agentic_swdd/30_invariants.md#i-27)**, ancestor-scan
/// dedupe runs at this entry (Site F / Site H): if the expression
/// already exists in any ancestor scope, the deposit is skipped.
/// This is what keeps cross-LB writes during the parallel phase
/// from causing duplicate-deposit storms
/// ([I-28](../../docs/agentic_swdd/30_invariants.md#i-28)).
///
/// @param expr           Canonical MPL expression text.
/// @param memoryBlock    Target LB.
/// @param iteration      Witness generation carried by the arrival.
/// @param status         Deposit route selecting the processing contract.
/// @param involvedLevels Ascending-unique level run — LB levels at which
///                       the expression is admissible (caller-owned per
///                       the levels-run chain contract).
/// @param involvedLevelCount The level count (`>= 0`).
/// @param origin         Recorded derivation of the deposit.
/// @param coreId         Worker slot; -1 selects the setup slot.
/// @param auxyIndex      Auxiliary goal registration index.
/// @param validityName   Scope in which the expression is offered.
/// @param doNotDisintegrate Suppress disintegration for this offer.
/// @param allowOrDisintegration Permit rule-product OR cohort opening.
/// @param registeredOut  Optional encoded registration result.
/// @param recursionHead  Force-disintegrate the induction implication's head.
/// @param convergenceMailOut Explicit convergence output during input absorption;
///                       nullptr selects same-iteration mail for ordinary callers.
/// @param replayKinds    Queued construction replay bits (bit 8 selects the
///                       flag-5 relay route).
/// @param replayIntegrationDepth Original assigned depth of a replayed source,
///                       or -1.
/// @param integrationPremise The offer is a premise of an implication being
///                       integrated: an OR compact opens its case split, a
///                       negated conjunction splits into its complemented
///                       conjuncts (D-460).
/// @param conjecturePremise The offer is a conjecture's non-anchor premise
///                       seeded into its block: every OR it unfolds into,
///                       through existence unfolding, opens its case split
///                       this block has proof work (D-495), and an OR
///                       published at main is staged for the flag-6
///                       unconditional-ordis mail to every descendant
///                       (D-528).
/// @param impliedRefusableOrigin When `trackHistory` is false, marks an
///                       internal-mail offer carrying `implication` or
///                       `compilation` origin semantics for `D-771`
///                       implied-compact refusal.
/// @return Nothing; writes the expression through the ordinary deposit doors.
/// @invariant [I-9](../../docs/agentic_swdd/30_invariants.md#i-9) — addEquality
///            mirror guard.
/// @invariant [I-12](../../docs/agentic_swdd/30_invariants.md#i-12) — !(=[a,b])
///            one-sided expansion.
/// @invariant [I-27](../../docs/agentic_swdd/30_invariants.md#i-27) — Site F / H
///            ancestor-scan dedupe at entry.
/// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — cross-LB
///            writes deferred to post-`pool.join()` collectors.
/// @see `disintegrateExpr2` — structural disintegration.
/// @see `addToHashMemory` (memory.cpp) — implication branch.
/// @see `addEquality`, `addNegatedEquality` — shape-specific branches.
void addExprToMemoryBlock(StrSpan expr,
            Memory& memoryBlock,
            int iteration,
            int status,
            const int* involvedLevels, int32_t involvedLevelCount,
            const TransientOrigin& origin,
            int coreId,
            int auxyIndex,
            StrSpan validityName,
            bool doNotDisintegrate,
            bool allowOrDisintegration = false,
            IntEncodedExpr* registeredOut = nullptr,
            bool recursionHead = false,
            ColdMail* convergenceMailOut = nullptr,
            int32_t replayKinds = 0, int32_t replayIntegrationDepth = -1,
            bool integrationPremise = false,
            bool conjecturePremise = false,
            bool impliedRefusableOrigin = false,
            NameId hintOrigId = 0,
            NameId hintValId = 0);

public:
/// @brief Tier-2 inner twin of @ref addExprToMemoryBlock that defers back-edge deposits onto the active `LogicalBlockWorkQueue`.
/// @details Executes the full expression admission, disintegration, rule installation, and goal/demand hooks while keeping any back-edge pushes queued in @ref activeWorkQueueSlot() for iterative draining by `drainWorkQueue`.
/// @param expr                   Expression bytes to install.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Deposit flag/iteration index or `-1`.
/// @param status                 Deposit route (`0`, `1`, `2`, `3`, or `5`).
/// @param involvedLevels         Derivation-level array.
/// @param involvedLevelCount     Length of @p involvedLevels.
/// @param origin                 Producer origin carrier.
/// @param coreId                 Worker identifier or `-1`.
/// @param auxyIndex              Induction auxiliary rule index or `-1`.
/// @param validityName           Target validity scope spelling.
/// @param doNotDisintegrate      Disintegration suppression flag.
/// @param allowOrDisintegration  OR disintegration permission flag.
/// @param registeredOut          Optional canonical statement output.
/// @param recursionHead          Recursion-head marker flag.
/// @param convergenceMailOut     Optional mail channel for convergence deposits.
/// @param replayKinds            Replay mask bits.
/// @param replayIntegrationDepth Replay integration depth or `-1`.
/// @param integrationPremise     Integration premise marker flag.
/// @param conjecturePremise      Conjecture premise marker flag.
/// @param impliedRefusableOrigin Implied-compact refusal flag when history is off.
/// @param hintOrigId             Optional pre-encoded original id.
/// @param hintValId              Optional pre-encoded validity id.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see addExprToMemoryBlock, drainWorkQueue.
void addExprToMemoryBlockNoDrain(StrSpan expr,
            Memory& memoryBlock,
            int iteration,
            int status,
            const int* involvedLevels, int32_t involvedLevelCount,
            const TransientOrigin& origin,
            int coreId,
            int auxyIndex,
            StrSpan validityName,
            bool doNotDisintegrate,
            bool allowOrDisintegration = false,
            IntEncodedExpr* registeredOut = nullptr,
            bool recursionHead = false,
            ColdMail* convergenceMailOut = nullptr,
            int32_t replayKinds = 0, int32_t replayIntegrationDepth = -1,
            bool integrationPremise = false,
            bool conjecturePremise = false,
            bool impliedRefusableOrigin = false,
            NameId hintOrigId = 0,
            NameId hintValId = 0);

public:
/// @brief Drain deferred `AddExpr` worklist entries iteratively in exact DFS preorder.
/// @details Reverses pushed suffixes at each step (`reverseSuffix`) and dispatches each popped `LogicalBlockWorkItem` directly to `addExprToMemoryBlockNoDrain` until @p q is empty.
/// @param q Worklist bound via `ActiveWorkQueueGuard` to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` at entry and `q.empty()` on return (asserted).
/// @see LogicalBlockWorkQueue, ActiveWorkQueueGuard, addExprToMemoryBlockNoDrain.
void drainWorkQueue(LogicalBlockWorkQueue& q);

public:


public:



public:
/// @brief End-of-burst ancestor-known sweep: drop statement-LIST rows at
///        non-main scopes whose text a strict ancestor knows
///        (I-187).
///
/// @details
/// Detection first, mutation second: one read-only pass over
/// `intEncodedStatements` collects the packed `(originalId, validityId)`
/// keys of every non-main row whose text `ancestorKnown` reports at a
/// strict ancestor; the hits then drop in decoded-lex
/// `(original, validity)` order (I-84) through
/// `gl::StatementRegistryOperations::removeExpressionFromMemoryBlock(state=0)` — the statement lists only,
/// registry rows surviving as tombstones. The decodeView spans handed to
/// the removal door stay valid because the door only does non-minting
/// lookups and `PagedVector` erases — no NameMap mint (I-3). Scratch
/// (hit list on the page tier, sort index on the byte-bump tier) rides
/// the per-slot gen-scratch arena, reclaimed before return. Full
/// contract at the declaration.
///
/// @param body Owning LB; statement lists and waterlines mutated in place
///             through the removal door.
/// @invariant Registry rows are never erased here (I-58 / I-85).
/// @see sweepAncestorKnownRows (decl) — placement and tombstone rationale.
void sweepAncestorKnownRows(Memory& body);

public:

public:
/// @brief Whether a span is a positive instance of a configured
        ///        definition whose compiled category is `implication`.
        ///
        /// @details
        /// A configured definition whose whole body is one implication
        /// (`primeseq`) is itself the compact form of its rule: the public
        /// name replaces any numbered equivalent, so the block that expands
        /// it has no separate `implication<N>` compact to mail. An inherited
        /// statement of this shape is therefore a rule carrier like
        /// `(implication<N>[…])`, and the deposit door expands it
        /// (D-467). "Configured" is
        /// `expressionsFromConfig` membership, filled before generated
        /// compacts extend `coreExpressionMap`; numbered compacts are matched
        /// by `isCompactImplicationSpan`. Zero allocation: the name is a span
        /// of the input, both probes are transparent lookups.
        ///
        /// @param s The deposited expression.
        /// @return `true` exactly for `(name[…])` with `name` configured and
        ///         compiled as category `implication`; an atomic configured
        ///         operator has no compiled entity and is no carrier.
        /// @see `isCompactImplicationSpan`, `addExprToMemoryBlock`.
        bool isConfiguredImplicationCarrier(StrSpan s) const;

/// @brief Record an int scope's finish when a statement registered there matches its integration goal and enqueue the completed group when every premise has finished.
        /// @details Records the first finish per `(groupId, premiseLevel)` in `intScopeFirstFinish`, and once every premise level in `intScopeGroups` has finished, marks the group promoted, sorts the winning scope ids in decoded-name order, and appends one `PendingIntGroup` to @p pendingGroups without immediately promoting or wiping.
        /// @param memoryBlock   Owning logic block (single-threaded seam).
        /// @param originalId    The registered statement's id.
        /// @param scopeId       Its scope.
        /// @param pendingGroups Output queue receiving completed groups ready for promotion.
        /// @return Void.
        /// @invariant Mints nothing into `NameMap` directly; promotion and `pendingWipeScopes` marking are deferred to `drainPendingIntScopeGroups`.
        /// @see drainPendingIntScopeGroups, promoteIntScopeNoRecurse, AdmissionMemory::openIntScope.
private:
inline void recordIntScopeFinish(Memory& memoryBlock, NameId originalId, NameId scopeId,
            PendingIntGroupQueue& pendingGroups);

/// @brief Non-recursive worker of `drainPendingIntScopeGroups` promoting one finished int scope to its parent.
        /// @details Copies statements at @p scopeId not known at @p parentId via `addStatementNoPromote`, expands promoted compact implications at @p parentId via `CompactRuleProcessor::expandCanonicalCompactNoPromote`, and calls `IntegrationProcessor::promoteIntScopeRejectedParks`, deferring any newly finished outer groups into @p pendingGroups.
        /// @param memoryBlock     Owning logic block (single-threaded seam).
        /// @param scopeId         An open int scope (asserted).
        /// @param newStatements   The registration's output rows.
        /// @param publicationMail The registration's output channel.
        /// @param pendingGroups   FIFO queue receiving any outer groups completed by the promoted rows.
        /// @return Void.
        /// @invariant Heap-free; never calls `drainPendingIntScopeGroups` or re-enters `promoteIntScopeNoRecurse`.
        /// @see drainPendingIntScopeGroups, recordIntScopeFinish, OriginTag::intScope.
inline void promoteIntScopeNoRecurse(Memory& memoryBlock, NameId scopeId,
            PagedVector<IntEncodedExpr>& newStatements, ColdMail* publicationMail,
            PendingIntGroupQueue& pendingGroups);

public:
/// @brief Retire every int scope whose own goal is served at its own
        ///        parent, without promotion.
        ///
        /// @details
        /// An int scope (`LbMemory::intScopes`, D-578) works to bring its
        /// group's integration goal to its parent. When the scope's own goal
        /// (the group's goal; for a scope of the second twin premise the goal
        /// with the twin partner's predecessor for `rec`, as `finishIntScope`
        /// reads it) is already served at the scope's parent
        /// (`AdmissionMemory::instructionGoalServed`: one open position,
        /// uniquely definable, a version known there or at an ancestor), the
        /// scope has nothing left to bring and is queued on
        /// `pendingWipeScopes`. Each scope is decided at its own parent: a
        /// scope of the same group under a parent that does not know the
        /// value stays and works as before. Nothing is promoted and the
        /// group's record is not touched: no further scope opens at a parent
        /// that knows the value, because the served gate refuses every fill
        /// there, and the wipe removes the first finish of a retired scope
        /// while its group is not promoted (I-343). A goal with two open
        /// positions is never served. A scope of a promoted group is skipped:
        /// the promotion queued it already. Scopes are decided in `intScopes`
        /// order; nothing is derived.
        ///
        /// Runs in `standardProcessing` before the wipe drain, beside the
        /// other end-of-burst retirements.
        ///
        /// @param memoryBlock Owning logic block (single-threaded seam).
        /// @return Void.
        /// @invariant Heap-free: the goal texts ride the string-scratch tier;
        ///            mints nothing into the NameMap.
        /// @see finishIntScope, AdmissionMemory::openIntScope,
        ///      AdmissionMemory::instructionGoalServed, Memory::wipeSubtrees.
inline void retireServedIntScopes(Memory& memoryBlock);

private:
        struct StmtFrame {
            StrSpan expr;
            const int* levels;
            int32_t levelCount;
            TransientOrigin origin;
            StrSpan validityName;
            bool activateOrSource;
            bool* negatedExpansionReady;
            const IntEncodedExpr* preEncoded;
            bool scopeInitialized;
            bool alreadyCanonical;
            bool alreadyCheckedAncestor;
            bool resumed = false;
            IntEncodedExpr ieStmt{};
            bool stmtKnown = false;
            ScratchArena* canonicalArena = nullptr;
            LbArena::Mark canonicalMark{};
            bool hasCanonicalMark = false;
            int canonicalLevels[256]{};
            OriginDep exitDep{};
            ScratchArena* exitArena = nullptr;
            LbArena::Mark exitMark{};
            bool hasExitMark = false;
        };

        struct StmtDepositOutcome {
            bool skipFrame = false;
            bool isEq = false;
            bool isNegEq = false;
        };

        struct StmtStackGuard {
            StmtFrame* frames;
            int32_t& sp;
            ~StmtStackGuard() {
                while (sp >= 0) {
                    if (frames[sp].hasExitMark && frames[sp].exitArena != nullptr) {
                        frames[sp].exitArena->rewind(frames[sp].exitMark);
                        frames[sp].hasExitMark = false;
                    }
                    if (frames[sp].hasCanonicalMark && frames[sp].canonicalArena != nullptr) {
                        frames[sp].canonicalArena->rewind(frames[sp].canonicalMark);
                        frames[sp].hasCanonicalMark = false;
                    }
                    --sp;
                }
            }
        };

        /// @brief Unwind and pop the top `StmtFrame` on the explicit statement stack.
        /// @details Asserts `sp >= 0`, rewinds active `exitArena` and `canonicalArena` marks in LIFO order on the current frame, clears their active flags, and decrements @p sp.
        /// @param frames Explicit statement stack array.
        /// @param sp     Current top stack index (`>= 0`).
        /// @return Void.
        /// @invariant Maintains strict LIFO rewinding across `exitArena` and `canonicalArena`.
        static inline void popStmtFrame(StmtFrame* frames, int32_t& sp) noexcept {
            assert(sp >= 0);
            StmtFrame& cf = frames[sp];
            if (cf.hasExitMark && cf.exitArena != nullptr) {
                cf.exitArena->rewind(cf.exitMark);
                cf.hasExitMark = false;
            }
            if (cf.hasCanonicalMark && cf.canonicalArena != nullptr) {
                cf.canonicalArena->rewind(cf.canonicalMark);
                cf.hasCanonicalMark = false;
            }
            --sp;
        }

        /// @brief Run core statement validation, canonicalization, registry insertion, and equality/class updates for one `StmtFrame`.
        /// @details Executes all steps prior to negated-equality expansion; callers handle negated-equality dispatch and frame completion separately so `addStatementForNegatedEquality` carries zero edges into `applyEquivalenceClassToNegatedEquality*`. A fresh non-equality row, local or mailed, records its output when it names the value of a compound operator or of a given function at a named index at `main` (`IntegrationProcessor::recordNamedValue`, D-1038, D-1039).
        /// @param f           Active frame whose fields may be canonicalized and whose `ieStmt`/marks are populated.
        /// @param memoryBlock Owning logic block.
        /// @param local       Whether this block owns the derivation; promoted to `true` in place if a local equality rewrites an unused deposit under `canonicalizeUnusedDeposit`.
        /// @param newStatements Output rows for subsequent local processing.
        /// @return `StmtDepositOutcome` indicating whether the frame was filtered (`skipFrame`) and its equality polarity.
        /// @invariant Zero heap allocation; never calls `applyEquivalenceClassToNegatedEquality*` or `finishIntScope`/`promoteIntScope*`.
        /// @see addStatementNoPromote, addStatementForNegatedEquality.
        inline StmtDepositOutcome processStatementDeposit(StmtFrame& f,
            Memory& memoryBlock,
            bool& local,
            PagedVector<IntEncodedExpr>& newStatements);

        /// @brief Attempt to push a child `inductionGoalExit` frame onto the explicit `StmtFrame` stack.
        /// @details Checks whether @p f represents a known induction goal inside an induction scope whose root does not yet know `originalId`, snapshots `exitMark` and `exitDep`, sets `f.resumed = true`, and pushes the root frame.
        /// @param frames      Caller's stack array of size @p maxDepth.
        /// @param sp          Current top frame index (incremented on push).
        /// @param maxDepth    Fixed capacity of @p frames.
        /// @param memoryBlock Owning logic block.
        /// @return True iff a child frame was pushed (caller should `continue` the loop).
        /// @invariant Asserts `sp + 1 < maxDepth` on push; zero heap allocation.
        /// @see popStmtFrame, processStatementDeposit.
        static inline bool tryPushInductionExitFrame(StmtFrame* frames,
            int32_t& sp,
            int32_t maxDepth,
            Memory& memoryBlock);

        /// @brief Run post-deposit scope finishing (`recordIntScopeFinish`) and twin goal/demand hooks for one `StmtFrame`.
        /// @details Records completion of finished integration scopes into @p pendingGroups and triggers twin second-goal and twin value-demand filings when @p ieStmt matches `in2` on an active twin step block.
        /// @param memoryBlock   Owning logic block.
        /// @param ieStmt        Encoded statement metadata for the current frame.
        /// @param stmtKnown     Whether (`ieStmt.originalId`, `ieStmt.validityId`) is known in `intKnownStatements`.
        /// @param pendingGroups FIFO queue receiving any completed int-scope goal groups.
        /// @return Void.
        /// @invariant Never calls `promoteIntScope*`.
        /// @see recordIntScopeFinish, drainPendingIntScopeGroups.
        inline void completeStmtFrameScope(Memory& memoryBlock,
            const IntEncodedExpr& ieStmt,
            bool stmtKnown,
            PendingIntGroupQueue& pendingGroups);
private:
/// @brief Carrier-free store-only arrival fast path inside `addExprToMemoryBlock`.
/// @details Elides per-block carrier, rule, and expanded-implication storage when
///          `trackHistory` is off in Join mode for usable multi-premise store compacts
///          that carry no admission demand, whose owning `StaticLogicalEntity` has not
///          gained auxiliary supporting or contrapositive rules since
///          `TheoremStore::install`, and whose core and compact text are absent
///          from @p memoryBlock. Returns `true` immediately as a duplicate no-op when
///          `plan->segment <= memoryBlock.theoremStoreCursorBefore`; otherwise mints
///          premise cores, applies active integration triggers, refreshes
///          `usedAsPremise` if un-armed, and rescans open goals only when needed.
/// @param expr               Closed compact expression text `(implication<N>[])`.
/// @param memoryBlock        Receiving reader logic block.
/// @param involvedLevels     Arrival level run (must be empty or `[-1]`).
/// @param involvedLevelCount Length of @p involvedLevels.
/// @return True iff the pure store-only arrival handled @p expr completely.
bool tryApplyPureStoreArrival(StrSpan expr, Memory& memoryBlock,
            const int* involvedLevels, int32_t involvedLevelCount);

/// @brief Fast-path closed-theorem store-arrival handler inside `addExprToMemoryBlock`.
/// @details Replays the stream store's precompiled `CompactArrivalPlan` in both Join and Hash
///          modes when eligible (excluding `maxNumberSecondaryVariables < 0`, compressor mode,
///          shadow mode, excluded stores, and plans whose owning `StaticLogicalEntity` gained
///          auxiliary supporting or contrapositive rules after `TheoremStore::install`), skipping
///          repeated disintegration, multiplication, normalization, and 0-arg checks.
/// @return True when handled by the precompiled arrival path; false to use the full door path.
bool tryApplyPrecompiledStoreArrival(StrSpan expr, NameId origId, Memory& memoryBlock,
            int status, const int* involvedLevels, int32_t involvedLevelCount,
            const TransientOrigin& origin, bool doNotDisintegrate, int32_t replayKinds,
            IntEncodedExpr* registeredOut);

AdmissionPolicy& admissionPolicy;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
AdmissionMemory& admissionMemory;
CaseLedger& caseLedger;
CaseProcessor& caseProcessor;
CompactRuleProcessor& compactRuleProcessor;
DisintegrationProcessor& disintegrationProcessor;
EqualityPropagation& equalityPropagation;
EquivalenceProcessor& equivalenceProcessor;
EquivalenceQueries& equivalenceQueries;
IntegrationProcessor& integrationProcessor;
OrImplicationProcessor& orImplicationProcessor;
ProofHistory& proofHistory;
UnaryIntegrationProcessor& unaryIntegrationProcessor;
WatchProcessor& watchProcessor;
BracketOpeningProcessor& bracketOpening;
};
}
#include "../logical_block/admission_memory.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/compact_rule_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../logical_block/equality_propagation.hpp"
#include "../logical_block/equivalence_processor.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/integration_processor.hpp"
#include "../logical_block/or_implication_processor.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/unary_integration_processor.hpp"
#include "../logical_block/watch_processor.hpp"
namespace gl {





//#pragma optimize("", off)

/// @brief Run core statement validation, canonicalization, registry insertion, and equality/class updates for one `StmtFrame`.
/// @details Executes all steps prior to negated-equality expansion; callers handle negated-equality dispatch and frame completion separately so `addStatementForNegatedEquality` carries zero edges into `applyEquivalenceClassToNegatedEquality*`. A fresh non-equality row, local or mailed, records its output when it names the value of a compound operator or of a given function at a named index at `main` (`IntegrationProcessor::recordNamedValue`, D-1038, D-1039).
/// @param f           Active frame whose fields may be canonicalized and whose `ieStmt`/marks are populated.
/// @param memoryBlock Owning logic block.
/// @param local       Whether this block owns the derivation; promoted to `true` in place if a local equality rewrites an unused deposit under `canonicalizeUnusedDeposit`.
/// @param newStatements Output rows for subsequent local processing.
/// @return `StmtDepositOutcome` indicating whether the frame was filtered (`skipFrame`) and its equality polarity.
/// @invariant Zero heap allocation; never calls `applyEquivalenceClassToNegatedEquality*` or `finishIntScope`/`promoteIntScope*`.
/// @see addStatementNoPromote, addStatementForNegatedEquality.
inline StatementMemory::StmtDepositOutcome
            StatementMemory::processStatementDeposit(StmtFrame& f,
                Memory& memoryBlock,
                bool& local,
                PagedVector<IntEncodedExpr>& newStatements) {
            bool isEq = canonicalizer.isEquality(f.expr);
            bool isNegEq = !isEq && canonicalizer.isNegatedEquality(f.expr);
            if (f.negatedExpansionReady != nullptr) {
                assert(isNegEq && !f.activateOrSource);
                *f.negatedExpansionReady = false;
            }
            assert(!(parameters.inference_engine == InferenceEngine::join && isReflexiveEquality(f.expr))
                && "addStatement: no statement of a join batch states x = x");

            static const int kNonDerivedRun[1] = { -1 };
            if (f.levelCount == 0) {
                f.levels = kNonDerivedRun;
                f.levelCount = 1;
            }
            assert(((f.levelCount == 1 && f.levels[0] == -1) || f.levels[0] >= 0)
                && "statement level run mixes the non-derived tier with real levels");

            f.ieStmt = f.preEncoded != nullptr
                ? *f.preEncoded
                : encodeExpression(f.expr, StrSpan(f.validityName), memoryBlock.nameMap);
            if (memoryBlock.phase3IgnoresScope(f.ieStmt.validityId)) {
                return StmtDepositOutcome{ true, isEq, isNegEq };
            }
            if (!f.scopeInitialized) canonicalizer.initializeCanonicalScope(memoryBlock, f.ieStmt.validityId);
            if (!(parameters.axed_anchor_exception && f.ieStmt.isAnchor
                  && !f.ieStmt.negation)) {
                bool axed = false;
                for (NameId a = 0; a < f.ieStmt.arity; ++a) {
                    if (memoryBlock.intAxedVariables.contains(f.ieStmt.argFullId[a])) {
                        axed = true;
                        break;
                    }
                }
                if (axed) {
                    return StmtDepositOutcome{ true, isEq, isNegEq };
                }
            }

            if (!f.alreadyCheckedAncestor && !parameters.compressor_mode
                && gl::StatementKnowledge::ancestorKnown(memoryBlock, f.ieStmt.originalId,
                                 f.ieStmt.validityId, /*includeSelf=*/false)) {
                caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock,
                    f.ieStmt.originalId, f.ieStmt.validityId);
                return StmtDepositOutcome{ true, isEq, isNegEq };
            }
            const int32_t ieBucketId = parameters.skip_eq_classes ? 0
                : memoryBlock.canonicalEquivalenceClassesMap.lookup(f.ieStmt.validityId);
            const bool hasCanonClasses = ieBucketId != 0
                && memoryBlock.canonicalEquivalenceClassesMap.runLen(ieBucketId) > 0;
            const unsigned canonicalSlot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
            ScratchArena& canonicalArena = scratchArenas().forSlot(canonicalSlot);
            TransientOrigin registeredOrigin = f.origin;
            if (!f.alreadyCanonical && hasCanonClasses && !memoryBlock.theoremStoreBlock) {
                f.canonicalArena = &canonicalArena;
                f.canonicalMark = canonicalArena.mark();
                f.hasCanonicalMark = true;
                assert(f.levelCount <= 256);
                std::copy(f.levels, f.levels + f.levelCount, f.canonicalLevels);
                int32_t canonicalLevelCount = f.levelCount;
                const CanonicalForm unusedForm = equalityPropagation.canonicalizeUnusedDeposit(f.ieStmt,
                    f.expr, f.validityName, memoryBlock, local, f.canonicalLevels,
                    canonicalLevelCount, f.origin, canonicalArena);
                if (unusedForm.changed) {
                    f.expr = unusedForm.text;
                    isEq = canonicalizer.isEquality(f.expr);
                    isNegEq = !isEq && canonicalizer.isNegatedEquality(f.expr);
                    f.levels = f.canonicalLevels;
                    f.levelCount = canonicalLevelCount;
                    registeredOrigin = TransientOrigin{};
                    f.ieStmt = encodeExpression(f.expr, f.validityName, memoryBlock.nameMap);
                    bool axedChanged = false;
                    for (NameId argument = 0; argument < f.ieStmt.arity; ++argument) {
                        if (memoryBlock.intAxedVariables.contains(f.ieStmt.argFullId[argument])) {
                            axedChanged = true;
                            break;
                        }
                    }
                    if (axedChanged) {
                        return StmtDepositOutcome{ true, isEq, isNegEq };
                    }
                    if (!parameters.compressor_mode && gl::StatementKnowledge::ancestorKnown(memoryBlock,
                            f.ieStmt.originalId, f.ieStmt.validityId, false)) {
                        caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock,
                            f.ieStmt.originalId, f.ieStmt.validityId);
                        return StmtDepositOutcome{ true, isEq, isNegEq };
                    }
                } else {
                    f.canonicalArena->rewind(f.canonicalMark);
                    f.hasCanonicalMark = false;
                }
            }

            if (isEq && local) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int argN = getArgsSpans(f.expr, args, ExecutionParameters::MAX_ARITY);
                assert(argN == 2);
                const unsigned mSlot = (gl::WorkerContext::coreId() >= 0)
                    ? static_cast<unsigned>(gl::WorkerContext::coreId())
                    : scratchArenas().slotCount() - 1;
                ScratchArena& mArena = scratchArenas().forSlot(mSlot);
                ScratchScope mScope(mArena);
                const int32_t mirrorLen = 3 + args[1].len + 1 + args[0].len + 2;
                char* mBuf = mArena.allocBytes(mirrorLen);
                int32_t mAt = 0;
                mBuf[mAt++] = '('; mBuf[mAt++] = '='; mBuf[mAt++] = '[';
                std::memcpy(mBuf + mAt, args[1].ptr, static_cast<std::size_t>(args[1].len));
                mAt += args[1].len;
                mBuf[mAt++] = ',';
                std::memcpy(mBuf + mAt, args[0].ptr, static_cast<std::size_t>(args[0].len));
                mAt += args[0].len;
                mBuf[mAt++] = ']'; mBuf[mAt++] = ')';
                assert(mAt == mirrorLen);
                newStatements.push_back(encodeExpression(
                    StrSpan(mBuf, mirrorLen), StrSpan(f.validityName), memoryBlock.nameMap));
            }

            if (isEq) {
                RT_SCOPE_HERE("ADDSTMT_ADD_EQUALITY");
                equivalenceProcessor.addEquality(f.expr, memoryBlock, local, f.levels, f.levelCount, f.origin, f.validityName);
            }
            else if (isNegEq) {
                RT_SCOPE_HERE("ADDSTMT_ADD_NEGATED_EQUALITY");
                equivalenceProcessor.addNegatedEquality(f.expr, memoryBlock, local, f.levels, f.levelCount, f.origin, f.validityName);
            }

            if (std::string_view(f.expr.ptr, static_cast<std::size_t>(f.expr.len)).find("it_")
                != std::string_view::npos) {
                const int maxIteration = admissionPolicy.extractMaxIterationNumber(f.expr);
                if (maxIteration != -1 && maxIteration > parameters.maxIterationNumberVariable) {
                    return StmtDepositOutcome{ true, isEq, isNegEq };
                }

                {
                    // The occurrences of unknowns in the statement at its own
                    // scope; whether a name is an unknown is decided as in the
                    // request gate (D-1040).
                    RT_SCOPE_HERE("ADDSTMT_COUNT_PATTERNS");
                    if (admissionPolicy.countPatternOccurrences(f.expr, memoryBlock, f.ieStmt.validityId) >
                        parameters.maxNumberSecondaryVariables) {
                        return StmtDepositOutcome{ true, isEq, isNegEq };
                    }
                }
            } else if (parameters.maxNumberSecondaryVariables < 0) {
                return StmtDepositOutcome{ true, isEq, isNegEq };
            }

            if (!isEq || parameters.skip_eq_classes) {
                if (memoryBlock.intStatementLevelsMap.lookup(
                        packStatementKey(f.ieStmt.originalId, f.ieStmt.validityId)) == 0) {
                    bool anyFilteredOut = false;
                    if (hasCanonClasses) {
                        const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                            ? static_cast<unsigned>(gl::WorkerContext::coreId())
                            : genScratchArenas().slotCount() - 1;
                        ScratchArena& gArena = genScratchArenas().forSlot(slot);
                        const ArenaOffset filterMark = gArena.cursor();
                        const SpecialTokenScanView scan = memoryBlock.eqClassNameCaches.tokensViewOf(
                            f.ieStmt.originalId, memoryBlock.nameMap, gArena);
                        const auto hasForbiddenSpecial = [&](SpecialTokenScanView::TokenCursor cursor, bool intRun) -> bool {
                            StrSpan token;
                            while (cursor.next(token)) {
                                const NameId tokenId = memoryBlock.nameMap.lookup(token);
                                if (tokenId == 0) continue;
                                const int64_t* recorded = memoryBlock.lbMemory.canonicalMemberRepresentatives.find(
                                    packStatementKey(tokenId, f.ieStmt.validityId));
                                if (recorded == nullptr) continue;
                                const NameId special = canonicalRecordSpecial(*recorded);
                                if (special == 0) continue;
                                const NameKind tier = intRun ? classifyName(token) : NameKind::ItLev;
                                assert(memoryBlock.eqClassNameCaches.kindOf(tokenId, memoryBlock.nameMap) == tier
                                    || (tier == NameKind::IntLev
                                        && memoryBlock.eqClassNameCaches.kindOf(tokenId, memoryBlock.nameMap) == NameKind::Forced));
                                (void)tier;
                                if (tokenId != special) return true;
                            }
                            return false;
                        };
                        if (hasForbiddenSpecial(scan.intTokens(), true)
                            || hasForbiddenSpecial(scan.itTokens(), false)) {
                            anyFilteredOut = true;
                        }
                        gArena.popTo(filterMark);
                    }

                    if (!anyFilteredOut) {
                        memoryBlock.intStatementLevelsMap.assignSet(
                            packStatementKey(f.ieStmt.originalId, f.ieStmt.validityId),
                            f.levels, f.levelCount);
                        ++memoryBlock.lbMemory.statementLevelsMutEpoch;
                        upsertStatementKey(memoryBlock.intKnownStatements,
                            packStatementKey(f.ieStmt.originalId, f.ieStmt.validityId),
                            local);
                        // A row known at main may name the value of a compound
                        // operator (D-1038).
                        integrationProcessor.recordNamedValue(memoryBlock, f.ieStmt);
                        watchProcessor.recordNegationWatchFor(memoryBlock, f.ieStmt);
                        watchProcessor.stageWatchArrival(memoryBlock, f.ieStmt);

                        if (parameters.trackHistory && registeredOrigin.present) {
                            assert(!registeredOrigin.alreadyStored
                                && "addStatement: origin sink received alreadyStored carrier");
                            assert(registeredOrigin.tag != OriginTag::COUNT);
                            addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner, f.expr, StrSpan(f.validityName), registeredOrigin.tag, registeredOrigin.deps, registeredOrigin.depN, (parameters.compressor_mode ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr));
                        }

                        {
                            const IntEncodedExpr& ie = f.ieStmt;
                            memoryBlock.intEncodedStatements.push_back(ie);
                            if (local) {
                                memoryBlock.intLocalEncodedStatementsSet.mint(
                                    packStatementKey(ie.originalId, ie.validityId));
                                memoryBlock.intLocalEncodedStatements.push_back(ie);
                                memoryBlock.intLocalEncodedStatementsDelta.push_back(ie);
                                newStatements.push_back(ie);
                            }
                        }
                    }
                }
            } else {
                RT_SCOPE_HERE("ADDSTMT_UPDATE_EQUI_CLASSES");
                equivalenceProcessor.updateEquivalenceClasses(memoryBlock, f.expr, f.levels, f.levelCount, f.origin, newStatements, f.validityName);
                newStatements.push_back(f.ieStmt);
            }
            return StmtDepositOutcome{ false, isEq, isNegEq };
        }

/// @brief Attempt to push a child `inductionGoalExit` frame onto the explicit `StmtFrame` stack.
/// @details Checks whether `frames[sp]` represents a known induction goal inside an induction scope whose root does not yet know `originalId`, snapshots `exitMark` and `exitDep`, sets `f.resumed = true`, and pushes the root frame.
/// @param frames      Caller's stack array of size @p maxDepth.
/// @param sp          Current top frame index (incremented on push).
/// @param maxDepth    Fixed capacity of @p frames.
/// @param memoryBlock Owning logic block.
/// @return True iff a child frame was pushed (caller should `continue` the loop).
/// @invariant Asserts `sp + 1 < maxDepth` on push; zero heap allocation.
/// @see popStmtFrame, processStatementDeposit.
inline bool StatementMemory::tryPushInductionExitFrame(StmtFrame* frames,
            int32_t& sp,
            int32_t maxDepth,
            Memory& memoryBlock) {
            StmtFrame& f = frames[sp];
            NameId exitRoot = 0;
            if (f.stmtKnown
                && gl::ScopeSyntax::inductionGoalExit(memoryBlock, f.ieStmt.originalId,
                    f.ieStmt.validityId, exitRoot)
                && memoryBlock.intKnownStatements.find(
                    StatementKey{ f.ieStmt.originalId, exitRoot }) == nullptr) {
                assert(sp + 1 < maxDepth && "addStatement: induction goal exit nesting exceeds cap");
                const unsigned exitSlot = gl::WorkerContext::coreId() >= 0
                    ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
                ScratchArena& exitArena = scratchArenas().forSlot(exitSlot);
                f.exitArena = &exitArena;
                f.exitMark = exitArena.mark();
                f.hasExitMark = true;
                const StrSpan rootView = memoryBlock.nameMap.decodeView(exitRoot);
                const ScratchString rootValidity =
                    ScratchString::copyFrom(exitArena, rootView.ptr, rootView.len);
                f.exitDep = OriginDep{ f.expr, f.validityName };
                const TransientOrigin exitOrigin{ true, OriginTag::inductionScope, &f.exitDep, 1 };
                f.resumed = true;
                ++sp;
                frames[sp] = StmtFrame{
                    f.expr, f.levels, f.levelCount, exitOrigin,
                    StrSpan(rootValidity), false, nullptr, nullptr, false, false, false
                };
                return true;
            }
            return false;
        }

/// @brief Run post-deposit scope finishing (`recordIntScopeFinish`) and twin goal/demand hooks for one `StmtFrame`.
/// @details Records completion of finished integration scopes into @p pendingGroups and triggers twin second-goal and twin value-demand filings when @p ieStmt matches `in2` on an active twin step block.
/// @param memoryBlock   Owning logic block.
/// @param ieStmt        Encoded statement metadata for the current frame.
/// @param stmtKnown     Whether (`ieStmt.originalId`, `ieStmt.validityId`) is known in `intKnownStatements`.
/// @param pendingGroups FIFO queue receiving any completed int-scope goal groups.
/// @return Void.
/// @invariant Never calls `promoteIntScope*`.
/// @see recordIntScopeFinish, drainPendingIntScopeGroups.
inline void StatementMemory::completeStmtFrameScope(Memory& memoryBlock,
            const IntEncodedExpr& ieStmt,
            bool stmtKnown,
            PendingIntGroupQueue& pendingGroups) {
            if (memoryBlock.lbMemory.intScopes.count() != 0 && stmtKnown)
                recordIntScopeFinish(memoryBlock, ieStmt.originalId, ieStmt.validityId, pendingGroups);

            if (memoryBlock.twinFirstGoalId != 0 && memoryBlock.twinPredecessorId == 0
                && (ieStmt.validityId == NameMap::MAIN_ID
                    || (memoryBlock.twinCaseScopeId != 0 && ieStmt.validityId == memoryBlock.twinCaseScopeId))
                && ieStmt.negation == 0 && ieStmt.arity == 3
                && ieStmt.argFullId[1] == memoryBlock.twinPartnerId
                && ieStmt.argFullId[2] == memoryBlock.twinSuccessorId
                && ieStmt.argFullId[0] != memoryBlock.twinPartnerId
                && equalSpans(memoryBlock.nameMap.decodeView(ieStmt.nameId), StrSpan("in2", 3))
                && stmtKnown)
                admissionMemory.fileTwinSecondGoal(memoryBlock, ieStmt.argFullId[0], ieStmt.validityId);

            if (memoryBlock.twinExperiment == TwinExperiment::successorCase && !memoryBlock.twinValueDemandsFiled
                && memoryBlock.twinCaseScopeId != 0 && ieStmt.validityId == memoryBlock.twinCaseScopeId
                && ieStmt.negation == 0 && ieStmt.arity == 3
                && ieStmt.argFullId[1] == memoryBlock.twinPartnerId
                && ieStmt.argFullId[2] == memoryBlock.twinSuccessorId
                && ieStmt.argFullId[0] != memoryBlock.twinPartnerId
                && equalSpans(memoryBlock.nameMap.decodeView(ieStmt.nameId), StrSpan("in2", 3))
                && memoryBlock.intKnownStatements.find(
                    StatementKey{ ieStmt.originalId, ieStmt.validityId }) != nullptr)
                admissionMemory.fileTwinValueDemandsNoDrain(memoryBlock, ieStmt.validityId);
        }

/// @brief Admit a negated-equality statement from `EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore` without re-entering negated-equality expansion or promoting int scopes.
/// @details Runs statement admission and any `inductionGoalExit` child frames via `processStatementDeposit`, records @p negatedExpansionReady for the primary frame and appends any exited scope/expression pairs into @p exitExpansions, and defers finished int-scope groups into @p pendingGroups.
/// @param expr                   Expression bytes to admit.
/// @param memoryBlock            Owning logic block.
/// @param local                  Whether this block owns the derivation.
/// @param levels                 Sorted derivation-level run.
/// @param levelCount             Number of levels; zero means non-derived input.
/// @param origin                 Optional history row for the admitted form.
/// @param validityName           Source validity scope.
/// @param newStatements          Output rows for subsequent local processing.
/// @param negatedExpansionReady  Output flag set true iff the primary frame reaches negated-equality expansion.
/// @param exitExpansions         Output queue receiving exited scopes reaching negated-equality expansion.
/// @param pendingGroups          Output queue receiving finished integration-scope goal groups.
/// @return Void.
/// @invariant Never calls `applyEquivalenceClassToNegatedEquality*` or `promoteIntScope*`.
/// @see addStatementNoPromote, drainPendingIntScopeGroups, EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore.
inline void
            StatementMemory::addStatementForNegatedEquality(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool& negatedExpansionReady,
                PendingNegEqExitQueue& exitExpansions,
                PendingIntGroupQueue& pendingGroups) {
            constexpr int32_t kMaxStmtDepth = 8;
            StmtFrame frames[kMaxStmtDepth];
            int32_t sp = 0;
            negatedExpansionReady = false;
            frames[0] = StmtFrame{
                expr, levels, levelCount, origin, validityName, false,
                &negatedExpansionReady, nullptr, false, false, false
            };
            StmtStackGuard guard{ frames, sp };

            while (sp >= 0) {
                StmtFrame& f = frames[sp];
                if (!f.resumed) {
                    const StmtDepositOutcome deposit = processStatementDeposit(f, memoryBlock, local, newStatements);
                    if (deposit.skipFrame) {
                        popStmtFrame(frames, sp);
                        continue;
                    }
                    if (!parameters.skip_eq_classes && deposit.isNegEq) {
                        RT_SCOPE_HERE("ADDSTMT_APPLY_TO_NEGEQ");
                        if (sp == 0) {
                            negatedExpansionReady = true;
                        } else {
                            assert(f.ieStmt.originalId != 0 && f.ieStmt.validityId != 0
                                && "addStatementForNegatedEquality: exited statement must be encoded");
                            exitExpansions.push(f.ieStmt.originalId, f.ieStmt.validityId, f.levels, f.levelCount);
                        }
                    }
                    f.stmtKnown = memoryBlock.intKnownStatements.find(
                        StatementKey{ f.ieStmt.originalId, f.ieStmt.validityId }) != nullptr;
                    if (tryPushInductionExitFrame(frames, sp, kMaxStmtDepth, memoryBlock)) {
                        continue;
                    }
                } else {
                    if (f.hasExitMark && f.exitArena != nullptr) {
                        f.exitArena->rewind(f.exitMark);
                        f.hasExitMark = false;
                    }
                }
                completeStmtFrameScope(memoryBlock, f.ieStmt, f.stmtKnown, pendingGroups);
                popStmtFrame(frames, sp);
            }
        }

/// @brief Admit a finalized statement while appending finished integration-scope groups to @p pendingGroups without inline promotion.
/// @details Executes the full statement deposit, equivalence-class negated-equality expansion (`applyEquivalenceClassToNegatedEqualityCore`), OR source registration, `inductionGoalExit`, and twin goal/demand filing, deferring any completed int-scope groups to @p pendingGroups.
/// @param expr                   Expression bytes to admit.
/// @param memoryBlock            Owning logic block.
/// @param local                  Whether this block owns the derivation.
/// @param levels                 Sorted derivation-level run.
/// @param levelCount             Number of levels; zero means non-derived input.
/// @param origin                 Optional history row for the admitted form.
/// @param validityName           Source validity scope.
/// @param newStatements          Output rows for subsequent local processing.
/// @param pendingGroups          FIFO queue receiving finished integration-scope goal groups.
/// @param activateOrSource       Whether final disintegration admitted an OR source.
/// @param publicationMail        Current phase output, or same-iteration mail for ordinary callers.
/// @param negatedExpansionReady  Optional inequality continuation output flag.
/// @param preEncoded             Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
/// @param scopeInitialized       Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
/// @param alreadyCanonical       Whether `expr` has already been canonicalized at this scope with unchanged classes.
/// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
/// @return Void.
/// @invariant Never invokes `promoteIntScope*` or `drainPendingIntScopeGroups`.
/// @see addStatement, addStatementForNegatedEquality, drainPendingIntScopeGroups.
inline void
            StatementMemory::addStatementNoPromote(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                PendingIntGroupQueue& pendingGroups,
                bool activateOrSource, ColdMail* publicationMail,
                bool* negatedExpansionReady,
                const IntEncodedExpr* preEncoded,
                bool scopeInitialized,
                bool alreadyCanonical,
                bool alreadyCheckedAncestor) {
            constexpr int32_t kMaxStmtDepth = 8;
            StmtFrame frames[kMaxStmtDepth];
            int32_t sp = 0;
            frames[0] = StmtFrame{
                expr, levels, levelCount, origin, validityName, activateOrSource,
                negatedExpansionReady, preEncoded, scopeInitialized,
                alreadyCanonical, alreadyCheckedAncestor
            };
            StmtStackGuard guard{ frames, sp };

            while (sp >= 0) {
                StmtFrame& f = frames[sp];
                if (!f.resumed) {
                    const StmtDepositOutcome deposit = processStatementDeposit(f, memoryBlock, local, newStatements);
                    if (deposit.skipFrame) {
                        popStmtFrame(frames, sp);
                        continue;
                    }
                    if (!parameters.skip_eq_classes && deposit.isNegEq) {
                        RT_SCOPE_HERE("ADDSTMT_APPLY_TO_NEGEQ");
                        if (f.negatedExpansionReady != nullptr) {
                            *f.negatedExpansionReady = true;
                        } else {
                            equalityPropagation.applyEquivalenceClassToNegatedEqualityCore(f.expr,
                                memoryBlock, local, f.levels, f.levelCount,
                                newStatements, f.validityName, pendingGroups);
                        }
                    }

                    f.stmtKnown = memoryBlock.intKnownStatements.find(
                        StatementKey{ f.ieStmt.originalId, f.ieStmt.validityId }) != nullptr;

                    if (f.activateOrSource && f.stmtKnown) {
                        orImplicationProcessor.registerOrImplicationSource(memoryBlock, f.ieStmt, publicationMail);
                    }

                    if (tryPushInductionExitFrame(frames, sp, kMaxStmtDepth, memoryBlock)) {
                        continue;
                    }
                } else {
                    if (f.hasExitMark && f.exitArena != nullptr) {
                        f.exitArena->rewind(f.exitMark);
                        f.hasExitMark = false;
                    }
                }

                completeStmtFrameScope(memoryBlock, f.ieStmt, f.stmtKnown, pendingGroups);
                popStmtFrame(frames, sp);
            }
        }

/// @brief Iteratively drain @p pendingGroups, promoting each group's finished int scopes and queueing its scopes for wiping.
/// @details Pops completed groups in FIFO order, promotes each group's `finished` scopes in decoded-name order through `promoteIntScopeNoRecurse` (appending any newly finished outer groups back into @p pendingGroups), and then marks every int scope in that group on `pendingWipeScopes`.
/// @param memoryBlock     Owning logic block (single-threaded seam).
/// @param pendingGroups   FIFO queue populated by `recordIntScopeFinish`.
/// @param newStatements   Output channel receiving promoted rows.
/// @param publicationMail Optional phase publication channel.
/// @return Void.
/// @invariant Heap-free; terminates cleanly because each group's promoted mark prevents re-enqueueing.
/// @see recordIntScopeFinish, promoteIntScopeNoRecurse.
inline void
            StatementMemory::drainPendingIntScopeGroups(Memory& memoryBlock,
                PendingIntGroupQueue& pendingGroups,
                PagedVector<IntEncodedExpr>& newStatements,
                ColdMail* publicationMail) {
            while (!pendingGroups.empty()) {
                const PendingIntGroup group = pendingGroups.popFront();
                for (int32_t i = 0; i < group.finishedN; ++i)
                    promoteIntScopeNoRecurse(memoryBlock, group.finished[i], newStatements,
                        publicationMail, pendingGroups);
                // The promotion closes the group: every int scope of the group, the
                // promoted ones and those that never finished first, is queued for
                // the wipe, since nothing in the others can reach the parent any
                // more (D-582). The drain orders by name.
                const int32_t scopeCount = memoryBlock.lbMemory.intScopes.count();
                for (int32_t id = 1; id <= scopeCount; ++id) {
                    const int64_t scopeRecord = memoryBlock.lbMemory.intScopes.valueAt(id);
                    const NameId scopeGroup = static_cast<NameId>(
                        static_cast<int32_t>(static_cast<uint64_t>(scopeRecord) >> 32));
                    if (scopeGroup == group.groupId)
                        memoryBlock.pendingWipeScopes.mint(
                            static_cast<NameId>(memoryBlock.lbMemory.intScopes.decodeKey(id)));
                }
            }
        }

        /// @brief Admit a finalized statement and its paired known/level state.
        /// @details Applies the existing scope, variable, canonicalization and
        /// shape gates, delegates registration to `addStatementNoPromote`, and drains any finished integration-scope goal groups iteratively on exit. OR source intent activates only after successful
        /// registration, including an already-known nonlocal statement. A
        /// fresh non-equality row, local or mailed, records its output when it
        /// names the value of a compound operator or of a given function at a
        /// named index at `main`
        /// (`IntegrationProcessor::recordNamedValue`,
        /// D-1038,
        /// D-1039).
        /// @param expr Expression bytes to admit.
        /// @param memoryBlock Owning logic block.
        /// @param local Whether this block owns the derivation.
        /// @param levels Sorted derivation-level run.
        /// @param levelCount Number of levels; zero means non-derived input.
        /// @param origin Optional history row for the admitted form.
        /// @param validityName Source validity scope.
        /// @param newStatements Output rows for subsequent local processing.
        /// @param activateOrSource Whether final disintegration admitted an OR source.
        /// @param publicationMail Current phase output, or same-iteration mail for ordinary callers.
        /// @param negatedExpansionReady Optional inequality continuation output: true only when
        /// registration reaches expansion. The caller completes that depth-first
        /// expansion before its post-return publication; ordinary callers leave it null.
        /// @param preEncoded Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
        /// @param scopeInitialized Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
        /// @param alreadyCanonical Whether `expr` has already been canonicalized at this scope with unchanged classes.
        /// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
        /// @return Void.
inline void
            StatementMemory::addStatement(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool activateOrSource, ColdMail* publicationMail,
                bool* negatedExpansionReady,
                const IntEncodedExpr* preEncoded,
                bool scopeInitialized,
                bool alreadyCanonical,
                bool alreadyCheckedAncestor) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            addStatementNoDrain(expr, memoryBlock, local, levels, levelCount, origin,
                validityName, newStatements, activateOrSource, publicationMail,
                negatedExpansionReady, preEncoded, scopeInitialized,
                alreadyCanonical, alreadyCheckedAncestor);
            drainWorkQueue(workQueue);
        }

        /// @brief Tier-2 inner twin of @ref addStatement that executes statement admission without allocating a top-level work queue.
        /// @details Runs `addStatementNoPromote` followed by `drainPendingIntScopeGroups` while sharing the caller's active `LogicalBlockWorkQueue`.
        /// @param expr                   Expression bytes to admit.
        /// @param memoryBlock            Owning logic block.
        /// @param local                  Whether this block owns the derivation.
        /// @param levels                 Sorted derivation-level run.
        /// @param levelCount             Number of levels; zero means non-derived input.
        /// @param origin                 Optional history row for the admitted form.
        /// @param validityName           Source validity scope.
        /// @param newStatements          Output rows for subsequent local processing.
        /// @param activateOrSource       Whether final disintegration admitted an OR source.
        /// @param publicationMail        Current phase output, or same-iteration mail for ordinary callers.
        /// @param negatedExpansionReady  Optional inequality continuation output flag.
        /// @param preEncoded             Optional caller-encoded `IntEncodedExpr` for (`expr`, `validityName`).
        /// @param scopeInitialized       Whether `canonicalizer.initializeCanonicalScope` has already run for `validityName`.
        /// @param alreadyCanonical       Whether `expr` has already been canonicalized at this scope with unchanged classes.
        /// @param alreadyCheckedAncestor Whether strict-ancestor membership was already verified with unchanged classes and known rows.
        /// @return Void.
        /// @invariant Never allocates or enters a nested `LogicalBlockWorkQueue`.
        /// @see addStatement, addStatementNoPromote, drainWorkQueue.
inline void
            StatementMemory::addStatementNoDrain(StrSpan expr,
                Memory& memoryBlock,
                bool local,
                const int* levels, int32_t levelCount,
                const TransientOrigin& origin,
                StrSpan validityName,
                PagedVector<IntEncodedExpr>& newStatements,
                bool activateOrSource, ColdMail* publicationMail,
                bool* negatedExpansionReady,
                const IntEncodedExpr* preEncoded,
                bool scopeInitialized,
                bool alreadyCanonical,
                bool alreadyCheckedAncestor) {
            PendingIntGroupQueue pendingGroups;
            addStatementNoPromote(expr, memoryBlock, local, levels, levelCount, origin,
                validityName, newStatements, pendingGroups, activateOrSource, publicationMail,
                negatedExpansionReady, preEncoded, scopeInitialized,
                alreadyCanonical, alreadyCheckedAncestor);
            if (!pendingGroups.empty()) {
                drainPendingIntScopeGroups(memoryBlock, pendingGroups, newStatements, publicationMail);
            }
        }

/// @brief Record an int scope's finish when a statement registered there matches its integration goal and enqueue the completed group when every premise has finished.
/// @details Records the first finish per `(groupId, premiseLevel)` in `intScopeFirstFinish`, and once every premise level in `intScopeGroups` has finished, marks the group promoted, sorts the winning scope ids in decoded-name order, and appends one `PendingIntGroup` to @p pendingGroups without immediately promoting or wiping.
/// @param memoryBlock   Owning logic block (single-threaded seam).
/// @param originalId    The registered statement's id.
/// @param scopeId       Its scope.
/// @param pendingGroups Output queue receiving completed groups ready for promotion.
/// @return Void.
/// @invariant Mints nothing into `NameMap` directly; promotion and `pendingWipeScopes` marking are deferred to `drainPendingIntScopeGroups`.
/// @see drainPendingIntScopeGroups, promoteIntScopeNoRecurse, AdmissionMemory::openIntScope.
inline void StatementMemory::recordIntScopeFinish(Memory& memoryBlock, NameId originalId, NameId scopeId,
            PendingIntGroupQueue& pendingGroups) {
            const int64_t* record = memoryBlock.lbMemory.intScopes.find(static_cast<int64_t>(scopeId));
            if (record == nullptr) return;
            const NameId groupId = static_cast<NameId>(static_cast<int32_t>(static_cast<uint64_t>(*record) >> 32));
            const int32_t premiseLevel = static_cast<int32_t>(static_cast<uint32_t>(*record));
            const int64_t finishKey = packInt32Pair(static_cast<int32_t>(groupId), premiseLevel);
            if (memoryBlock.lbMemory.intScopeFirstFinish.find(finishKey) != nullptr) return;
            {
                const unsigned slot = gl::WorkerContext::coreId() >= 0
                    ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
                ScratchArena& strings = scratchArenas().forSlot(slot);
                ScratchScope frame(strings);
                // Nothing below mints the NameMap, so the views stay valid
                // (I-3).
                int32_t noLevels = 0;
                // A scope of the second twin premise finishes on the group's
                // goal with `rec2` for `rec` (D-589).
                StrSpan groupGoal = memoryBlock.nameMap.decodeView(groupId);
                ScratchString secondGoal;
                if (premiseLevel == memoryBlock.twinSecondLevel) {
                    assert(memoryBlock.twinPredecessorId != 0
                        && "finishIntScope: a second-twin scope exists once its predecessor is recorded");
                    const StrReplacement recToPredecessor{ StrSpan("rec", 3),
                        memoryBlock.nameMap.decodeView(memoryBlock.twinPredecessorId) };
                    secondGoal = replaceKeysScratch(strings, groupGoal, &recToPredecessor, 1);
                    groupGoal = StrSpan(secondGoal);
                }
                const CanonicalForm goal = canonicalizer.canonicalFormAtScope(
                    groupGoal, memoryBlock.nameMap.decodeView(scopeId),
                    memoryBlock, strings, nullptr, noLevels, 0, false, false, false);
                if (!gl::ScopeSyntax::intScopeGoalMatches(goal.text, memoryBlock.nameMap.decodeView(originalId)))
                    return;
            }
            memoryBlock.lbMemory.intScopeFirstFinish.insert(finishKey, static_cast<int64_t>(scopeId));
            const int64_t* groupRecord = memoryBlock.lbMemory.intScopeGroups.find(static_cast<int64_t>(groupId));
            assert(groupRecord != nullptr && (*groupRecord & kIntScopeGroupPromoted) == 0
                && "finishIntScope: an open group records its premise levels");
            const int64_t groupLevels = *groupRecord;
            PendingIntGroup group;
            group.groupId = groupId;
            group.finishedN = 0;
            for (int32_t level = 0; level < 62; ++level) {
                if ((groupLevels & (int64_t{1} << level)) == 0) continue;
                const int64_t* first = memoryBlock.lbMemory.intScopeFirstFinish.find(
                    packInt32Pair(static_cast<int32_t>(groupId), level));
                if (first == nullptr) return;
                group.finished[group.finishedN++] = static_cast<NameId>(*first);
            }
            assert(group.finishedN >= 2 && "finishIntScope: a group has two premises or more");
            memoryBlock.lbMemory.intScopeGroups.upsert(static_cast<int64_t>(groupId),
                groupLevels | kIntScopeGroupPromoted);
            // Promote in decoded-name order: id order is mint order.
            for (int32_t i = 1; i < group.finishedN; ++i)
                for (int32_t j = i; j > 0 && compareSpans(memoryBlock.nameMap.decodeView(group.finished[j]),
                        memoryBlock.nameMap.decodeView(group.finished[j - 1])) < 0; --j) {
                    const NameId swap = group.finished[j];
                    group.finished[j] = group.finished[j - 1];
                    group.finished[j - 1] = swap;
                }
            pendingGroups.push(group);
        }

/// @brief Non-recursive worker of `drainPendingIntScopeGroups` promoting one finished int scope to its parent.
/// @details Copies statements at @p scopeId not known at @p parentId via `addStatementNoPromote`, expands promoted compact implications at @p parentId via `CompactRuleProcessor::expandCanonicalCompactNoPromote`, and calls `IntegrationProcessor::promoteIntScopeRejectedParks`, deferring any newly finished outer groups into @p pendingGroups. A promoted compact whose records at @p scopeId hold `LocalNoDemand` installs its rules with a negated head at @p parentId without admission demand (D-1111).
/// @param memoryBlock     Owning logic block (single-threaded seam).
/// @param scopeId         An open int scope (asserted).
/// @param newStatements   The registration's output rows.
/// @param publicationMail The registration's output channel.
/// @param pendingGroups   FIFO queue receiving any outer groups completed by the promoted rows.
/// @return Void.
/// @invariant Heap-free; never calls `drainPendingIntScopeGroups` or re-enters `promoteIntScopeNoRecurse`.
/// @see drainPendingIntScopeGroups, recordIntScopeFinish, OriginTag::intScope.
inline void StatementMemory::promoteIntScopeNoRecurse(Memory& memoryBlock, NameId scopeId,
            PagedVector<IntEncodedExpr>& newStatements, ColdMail* publicationMail,
            PendingIntGroupQueue& pendingGroups) {
            assert(gl::ScopeSyntax::isIntScope(memoryBlock.nameMap, scopeId)
                && memoryBlock.lbMemory.intValidityNamesToFilter.lookup(scopeId) == 0
                && "promoteIntScope: an open int scope");
            const NameId parentId = memoryBlock.nameMap.parentOf(scopeId);
            assert(parentId != 0 && "promoteIntScope: an int scope has a parent");
            const unsigned genSlot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
            const unsigned strSlot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
            ScratchArena& rowsArena = genScratchArenas().forSlot(genSlot);
            ScratchArena& strings = scratchArenas().forSlot(strSlot);
            ScratchScope rowsFrame(rowsArena);
            ScratchScope stringsFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<NameId> rows(&rowsArena, &dirty);
            for (int32_t r = 0; r < memoryBlock.intEncodedStatements.size(); ++r) {
                const IntEncodedExpr& row = memoryBlock.intEncodedStatements[r];
                if (row.validityId != scopeId) continue;
                if (memoryBlock.intKnownStatements.find(StatementKey{row.originalId, scopeId}) == nullptr) continue;
                rows.push_back(row.originalId);
            }
            uint8_t* promoteCompact = rows.size() > 0
                ? allocScratchArray<uint8_t>(rowsArena, rows.size(), /*zero=*/true)
                : nullptr;
            // Owned copies of both names: the registrations mint the NameMap
            // (I-3).
            const StrSpan parentView = memoryBlock.nameMap.decodeView(parentId);
            const ScratchString parentName = ScratchString::copyFrom(strings, parentView.ptr, parentView.len);
            const StrSpan scopeView = memoryBlock.nameMap.decodeView(scopeId);
            const ScratchString scopeName = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            for (int32_t i = 0; i < rows.size(); ++i) {
                const NameId originalId = rows[i];
                if (memoryBlock.intKnownStatements.find(StatementKey{originalId, parentId}) != nullptr) continue;
                ScratchScope rowFrame(strings);
                const StrSpan textView = memoryBlock.nameMap.decodeView(originalId);
                const ScratchString text = ScratchString::copyFrom(strings, textView.ptr, textView.len);
                const StatementFlags* flags = memoryBlock.intKnownStatements.find(StatementKey{originalId, scopeId});
                assert(flags != nullptr && "promoteIntScope: a snapshot row stays known");
                const bool local = flags->local;
                const int32_t levelsId = memoryBlock.intStatementLevelsMap.lookup(packStatementKey(originalId, scopeId));
                assert(levelsId != 0 && "promoteIntScope: a known statement has its levels row");
                int levels[256];
                const int32_t levelCount = coldIntRunAt(memoryBlock.intStatementLevelsMap, levelsId, levels, 256);
                if (gl::CompactExpressionSyntax::isCompactImplicationSpan(StrSpan(text))) {
                    const CompactRuleProcessor::CarrierKinds kinds =
                        CompactRuleProcessor::carrierKinds(memoryBlock, packStatementKey(originalId, scopeId));
                    if (kinds.statement
                        && (parameters.compressor_mode
                            || !gl::StatementKnowledge::ancestorKnown(
                                memoryBlock, originalId, parentId, /*includeSelf=*/false))) {
                        // 2: the carrier's records hold `LocalNoDemand`, so the
                        // promoted rules with a negated head ask for nothing
                        // either (D-1111).
                        promoteCompact[i] = kinds.localNoDemand ? 2 : 1;
                    }
                }
                const OriginDep leafDeps[1] = { { StrSpan(text), StrSpan(scopeName) } };
                const TransientOrigin promotedOrigin{ true, OriginTag::intScope, leafDeps, 1 };
                addStatementNoPromote(StrSpan(text), memoryBlock, local, levels, levelCount, promotedOrigin,
                    StrSpan(parentName), newStatements, pendingGroups, false, publicationMail);
            }
            for (int32_t i = 0; i < rows.size(); ++i) {
                if (promoteCompact[i] == 0) continue;
                if (memoryBlock.phase3IgnoresScope(parentId)) break;
                const NameId originalId = rows[i];
                ScratchScope rowFrame(strings);
                const StrSpan textView = memoryBlock.nameMap.decodeView(originalId);
                const ScratchString text = ScratchString::copyFrom(strings, textView.ptr, textView.len);
                const int32_t scopeLvId = memoryBlock.intStatementLevelsMap.lookup(packStatementKey(originalId, scopeId));
                assert(scopeLvId != 0 && "promoteIntScope: a promoted compact implication has its levels row");
                int levels[256];
                int32_t levelCount = coldIntRunAt(memoryBlock.intStatementLevelsMap, scopeLvId, levels, 256);
                if (levelCount == 1 && levels[0] == -1) levelCount = 0;
                ScratchString kstar;
                CompactCanonPair pairs[ExecutionParameters::MAX_ARITY];
                int32_t pairN = 0;
                const bool changed = !parameters.skip_eq_classes
                    && compactRuleProcessor.canonicalizeCompact(memoryBlock, StrSpan(text), StrSpan(parentName),
                        strings, rowsArena, kstar, pairs, pairN, levels, levelCount, 256);
                const StrSpan targetSpan = changed ? StrSpan(kstar) : StrSpan(text);
                const NameId targetId = changed ? memoryBlock.nameMap.lookup(targetSpan) : originalId;
                const bool knownTarget = targetId != 0
                    && memoryBlock.intKnownStatements.find(StatementKey{targetId, parentId}) != nullptr;
                const bool knownOriginal = changed
                    && memoryBlock.intKnownStatements.find(StatementKey{originalId, parentId}) != nullptr;
                if (!knownTarget && !knownOriginal) continue;
                if (changed) {
                    bool hasAxed = false;
                    for (int32_t p = 0; p < pairN && !hasAxed; ++p)
                        hasAxed = memoryBlock.intAxedVariables.contains(pairs[p].toId);
                    if (hasAxed) continue;
                    if (containsSpan(targetSpan, StrSpan("it_", 3))) {
                        const int maxIter = AdmissionPolicy::extractMaxIterationNumber(targetSpan);
                        if (maxIter != -1 && maxIter > parameters.maxIterationNumberVariable) continue;
                        // The promoted compact lives at the parent scope, where
                        // its canonical form was made; its unknowns are counted
                        // there (D-1040).
                        if (AdmissionPolicy::countPatternOccurrences(targetSpan, memoryBlock, parentId)
                            > parameters.maxNumberSecondaryVariables) {
                            continue;
                        }
                    } else if (parameters.maxNumberSecondaryVariables < 0) {
                        continue;
                    }
                }
                if (targetId != 0
                    && (CompactRuleProcessor::carrierKinds(memoryBlock, packStatementKey(targetId, parentId)).statement
                        || gl::StatementKnowledge::ancestorKnown(memoryBlock, targetId, parentId, /*includeSelf=*/false))) {
                    continue;
                }
                if (changed && parameters.trackHistory
                    && !proofHistory.originRowExists(memoryBlock, StrSpan(text), StrSpan(parentName))) {
                    const int cap = parameters.compressor_mode
                        ? parameters.compressor_max_origins_per_expr
                        : parameters.max_origin_per_expr;
                    const OriginDep leafDeps[1] = { { StrSpan(text), StrSpan(scopeName) } };
                    addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
                        StrSpan(text), StrSpan(parentName), OriginTag::intScope, leafDeps, 1, cap);
                    const StatementFlags* scopeFlags = memoryBlock.intKnownStatements.find(
                        StatementKey{originalId, scopeId});
                    assert(scopeFlags != nullptr && "promoteIntScope: a promoted compact stays known at scopeId");
                    if (scopeFlags->local)
                        proofHistory.copyOriginRowsToMailOut(memoryBlock, StrSpan(text), StrSpan(parentName), cap);
                }
                compactRuleProcessor.expandCanonicalCompactNoPromote(memoryBlock,
                    targetSpan, StrSpan(text), StrSpan(parentName),
                    pairs, pairN, levels, levelCount, /*status=*/1, /*iteration=*/-1,
                    /*negatedHeadsAskNothing=*/promoteCompact[i] == 2, pendingGroups);
            }
            integrationProcessor.promoteIntScopeRejectedParks(memoryBlock, scopeId, parentId);
        }

/// @brief Retire every int scope whose own goal is served at its own
        ///        parent, without promotion.
        ///
        /// @details
        /// An int scope (`LbMemory::intScopes`, D-578) works to bring its
        /// group's integration goal to its parent. When the scope's own goal
        /// (the group's goal; for a scope of the second twin premise the goal
        /// with the twin partner's predecessor for `rec`, as `finishIntScope`
        /// reads it) is already served at the scope's parent
        /// (`AdmissionMemory::instructionGoalServed`: one open position,
        /// uniquely definable, a version known there or at an ancestor), the
        /// scope has nothing left to bring and is queued on
        /// `pendingWipeScopes`. Each scope is decided at its own parent: a
        /// scope of the same group under a parent that does not know the
        /// value stays and works as before. Nothing is promoted and the
        /// group's record is not touched: no further scope opens at a parent
        /// that knows the value, because the served gate refuses every fill
        /// there, and the wipe removes the first finish of a retired scope
        /// while its group is not promoted (I-343). A goal with two open
        /// positions is never served. A scope of a promoted group is skipped:
        /// the promotion queued it already. Scopes are decided in `intScopes`
        /// order; nothing is derived.
        ///
        /// Runs in `standardProcessing` before the wipe drain, beside the
        /// other end-of-burst retirements.
        ///
        /// @param memoryBlock Owning logic block (single-threaded seam).
        /// @return Void.
        /// @invariant Heap-free: the goal texts ride the string-scratch tier;
        ///            mints nothing into the NameMap.
        /// @see finishIntScope, AdmissionMemory::openIntScope,
        ///      AdmissionMemory::instructionGoalServed, Memory::wipeSubtrees.
inline void StatementMemory::retireServedIntScopes(Memory& memoryBlock) {
            auto& scopes = memoryBlock.lbMemory.intScopes;
            if (scopes.count() == 0) return;
            RT_SCOPE_HERE("RETIRE_SERVED_INT_SCOPES");
            ScratchArena& strings = workerStringScratch();
            const int32_t scopeCount = scopes.count();
            for (int32_t id = 1; id <= scopeCount; ++id) {
                const NameId scopeId = static_cast<NameId>(scopes.decodeKey(id));
                const int64_t record = scopes.valueAt(id);
                const NameId groupId = static_cast<NameId>(static_cast<int32_t>(static_cast<uint64_t>(record) >> 32));
                const int32_t premiseLevel = static_cast<int32_t>(static_cast<uint32_t>(record));
                const int64_t* groupRecord = memoryBlock.lbMemory.intScopeGroups.find(static_cast<int64_t>(groupId));
                assert(groupRecord != nullptr && "retireServedIntScopes: an int scope's group is recorded");
                if ((*groupRecord & kIntScopeGroupPromoted) != 0) continue;
                const NameId parent = memoryBlock.nameMap.parentOf(scopeId);
                assert(parent != 0 && "retireServedIntScopes: an int scope has a parent");
                ScratchScope goalFrame(strings);
                // A scope of the second twin premise reads its group's goal
                // with the twin partner's predecessor for `rec` (D-589).
                const StrSpan groupGoal = memoryBlock.nameMap.decodeView(groupId);
                ScratchString goal = ScratchString::copyFrom(strings, groupGoal.ptr, groupGoal.len);
                if (premiseLevel == memoryBlock.twinSecondLevel) {
                    assert(memoryBlock.twinPredecessorId != 0
                        && "retireServedIntScopes: a second-twin scope exists once its predecessor is recorded");
                    const StrReplacement recToPredecessor{ StrSpan("rec", 3),
                        memoryBlock.nameMap.decodeView(memoryBlock.twinPredecessorId) };
                    goal = replaceKeysScratch(strings, StrSpan(goal), &recToPredecessor, 1);
                }
                if (!admissionMemory.instructionGoalServed(memoryBlock, StrSpan(goal), parent)) continue;
                RT_SCOPE_HERE("RETIRE_SERVED_INT_SCOPE_HIT");
                memoryBlock.pendingWipeScopes.mint(scopeId);
            }
        }

}
